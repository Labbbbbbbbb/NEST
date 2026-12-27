"""TAPO 的轨迹优势计算与 token 级策略损失。

对照 Sunrepe/TAPO (040a38e) 的 TAPOLoss 与 playdata_conv.py：
- 组内二元成功结果做总体标准化；
- 比率 πθ / (πref + 1e-8)；
- 普通 clip，不使用 dual-clip；
- 熵严格大于阈值的 token 才进入 TAPO 损失；
- 先对单条完整对话内的选中 token 平均，再对有效样本等权平均。
参考策略是冻结的初始策略。没有预先 SFT 时，初始策略就是 Instruct 权重。
"""
from collections import defaultdict
import json
import os
import warnings

import torch


@torch.no_grad()
def trajectory_advantages(group_ids, trajectory_ids, successes):
    """按组对轨迹的二元成功结果做总体标准化，再映射回各训练行。

    group_ids、trajectory_ids、successes 是逐训练行对齐的等长序列。
    同组通常对应同一任务的多次采样；successes 必须是整条轨迹最终的
    成功标签（成功为 1，失败为 0），同一轨迹的所有回合必须使用同一标签。

    每条轨迹只参与一次组内统计。全成功或全失败的组没有相对优劣，优势全部置零。
    返回逐行的一维 CPU 张量，同一轨迹的各行得到相同优势。
    """
    groups = defaultdict(dict)
    for group, trajectory, success in zip(group_ids, trajectory_ids, successes):
        score = float(success)
        if score not in (0.0, 1.0):
            raise ValueError("TAPO requires binary per-trajectory success labels")
        previous = groups[group].get(trajectory, score)
        if previous != score:
            raise ValueError("Inconsistent success labels within a trajectory")
        groups[group][trajectory] = score
    normalized = {}
    for group, trajectories in groups.items():
        scores = torch.tensor(list(trajectories.values()), dtype=torch.float32)
        std = scores.std(unbiased=False)
        values = (scores - scores.mean()) / std if std > 1e-8 else torch.zeros_like(scores)
        normalized.update({(group, trajectory): value.item()
                           for trajectory, value in zip(trajectories, values)})
    return torch.tensor([normalized[group, trajectory]
                         for group, trajectory in zip(group_ids, trajectory_ids)])


def sample_mean(values, mask):
    """先计算每行被选 token 的均值，再对有效行等权平均。"""
    means, valid = row_means(values, mask)
    valid_f = valid.to(values.dtype)
    return (means * valid_f).sum() / valid_f.sum().clamp_min(1)


def row_means(values, mask):
    """计算每行被选 token 的均值，并返回该行是否有效。"""
    mask = mask.to(values.dtype)
    counts = mask.sum(-1)
    means = (values * mask).sum(-1) / counts.clamp_min(1)
    valid = counts > 0
    return means, valid


def connected_zero(values):
    """返回与输入计算图相连的零标量，便于空批次继续 backward。"""
    return values.float().sum() * 0


def tapo_ratio(log_prob, ref_log_prob):
    """计算冻结参考策略上的重要性比率 πθ / (πref + 1e-8)。"""
    log_prob = log_prob.float()
    ref_log_prob = ref_log_prob.detach().float()
    denominator = torch.logaddexp(ref_log_prob, ref_log_prob.new_tensor(1e-8).log())
    return (log_prob - denominator).exp()


def tapo_selected_mask(response_mask, entropy, entropy_threshold):
    """响应位置中熵严格大于阈值的 token。"""
    return response_mask.bool() & (entropy.detach() > entropy_threshold)


def clip_objective(ratio, advantages, epsilon=0.2):
    """原文 TAPO 裁剪目标：min(r*A, clip(r, 1-ε, 1+ε)*A)。"""
    if not 0 <= epsilon < 1:
        raise ValueError("Require 0 <= epsilon < 1")
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon) * advantages
    return torch.minimum(unclipped, clipped)


def tapo_clip_flags(ratio, advantages, selected, epsilon=0.2):
    """返回选中 token 上普通 clip 是否生效。"""
    pg_unclipped = -advantages * ratio
    pg_clipped = -advantages * ratio.clamp(1 - epsilon, 1 + epsilon)
    clip_used = selected & (pg_clipped > pg_unclipped)
    return clip_used


def ratio_quantile_metrics(ratios):
    """统计选中 token 比率的分位数；没有选中 token 时记为 0。"""
    if ratios.numel() == 0:
        zero = 0.0
        return {
            "actor/tapo_ratio_p50": zero,
            "actor/tapo_ratio_p90": zero,
            "actor/tapo_ratio_p99": zero,
            "actor/tapo_ratio_max": zero,
        }
    values = ratios.detach().float().reshape(-1)
    quantiles = torch.quantile(values, values.new_tensor([0.5, 0.9, 0.99]))
    return {
        "actor/tapo_ratio_p50": quantiles[0].item(),
        "actor/tapo_ratio_p90": quantiles[1].item(),
        "actor/tapo_ratio_p99": quantiles[2].item(),
        "actor/tapo_ratio_max": values.max().item(),
    }


def compute_tapo_token_terms(log_prob, ref_log_prob, advantages, response_mask, entropy,
                             epsilon=0.2, entropy_threshold=0.01, clip_ratio_c=None):
    """计算 TAPO 的 token 级比率、筛选掩膜和普通 clip 目标。

    clip_ratio_c 仅为兼容旧调用保留，原文损失不使用 dual-clip。
    """
    if entropy_threshold < 0:
        raise ValueError("Require entropy_threshold >= 0")
    ratio = tapo_ratio(log_prob, ref_log_prob)
    selected = tapo_selected_mask(response_mask, entropy, entropy_threshold)
    objective = clip_objective(ratio, advantages, epsilon=epsilon)
    clip_used = tapo_clip_flags(ratio, advantages, selected, epsilon=epsilon)
    dual_used = torch.zeros_like(selected)
    return {
        "ratio": ratio,
        "selected": selected,
        "objective": objective,
        "clip_used": clip_used,
        "dual_used": dual_used,
    }


def compute_tapo_loss(log_prob, ref_log_prob, advantages, response_mask,
                      entropy, epsilon=0.2, entropy_threshold=0.01, clip_ratio_c=None):
    """用熵筛选 token，并计算普通 clip 后的 TAPO 策略损失及监控指标。"""
    terms = compute_tapo_token_terms(
        log_prob, ref_log_prob, advantages, response_mask, entropy,
        epsilon=epsilon, entropy_threshold=entropy_threshold, clip_ratio_c=clip_ratio_c,
    )
    selected = terms["selected"]
    loss = -sample_mean(terms["objective"], selected)
    selected_count = selected.sum().clamp_min(1)
    metrics = {
        "actor/tapo_loss": loss.detach().item(),
        "actor/tapo_selected_fraction": (selected.sum() / response_mask.sum().clamp_min(1)).item(),
        "actor/tapo_positive_tokens": (selected & (advantages > 0)).sum().item(),
        "actor/tapo_negative_tokens": (selected & (advantages < 0)).sum().item(),
        "actor/pg_clipfrac": (terms["clip_used"].sum() / selected_count).item(),
        "actor/pg_clipfrac_lower": 0.0,
    }
    metrics.update(ratio_quantile_metrics(terms["ratio"][selected]))
    return loss, metrics


def dist_ready():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def dp_world_size():
    return torch.distributed.get_world_size() if dist_ready() else 1


def distributed_sum(value, device):
    """对标量或张量做数据和；单进程时原样返回。"""
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if dist_ready():
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor


def append_micro_batch_rows(records):
    """把本卡各 micro-batch 的有效行数追加到 TENSORBOARD_DIR 下的 JSONL 文件。"""
    log_dir = os.environ.get("TENSORBOARD_DIR")
    if not log_dir or not records:
        return
    rank = torch.distributed.get_rank() if dist_ready() else 0
    try:
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, f"micro_batch_rows.rank{rank}.jsonl"), "a") as handle:
            handle.writelines(json.dumps({"rank": rank, **record}) + "\n" for record in records)
    except OSError as error:
        warnings.warn(f"Failed to write micro-batch row counts: {error}", RuntimeWarning)


def local_traj_valid_counts(traj_uids, valid_mask):
    """统计本卡有效行对应的轨迹及其有效样本数。"""
    counts = {}
    valid_list = valid_mask.detach().reshape(-1).to("cpu").tolist()
    for uid, valid in zip(list(traj_uids), valid_list):
        if valid:
            key = str(uid)
            counts[key] = counts.get(key, 0) + 1
    return counts


def allgather_traj_valid_counts(traj_uids, valid_mask):
    """汇总各数据并行卡上的轨迹有效样本数。"""
    local = local_traj_valid_counts(traj_uids, valid_mask)
    if not dist_ready():
        return local
    gathered = [None] * dp_world_size()
    torch.distributed.all_gather_object(gathered, local)
    merged = {}
    for part in gathered:
        for key, value in part.items():
            merged[key] = merged.get(key, 0) + int(value)
    return merged


def trajectory_loss_weights(traj_uids, valid_mask, global_counts, device, dtype):
    """把有效样本损失映射成样本等权平均所需的行权重。

    打包后一条轨迹通常只对应一行；若并行补齐复制了同一轨迹，则这些复制行共享权重。
    """
    weights = torch.zeros(valid_mask.shape[0], device=device, dtype=dtype)
    if not global_counts:
        return weights
    n_traj = float(len(global_counts))
    valid_list = valid_mask.detach().reshape(-1).to("cpu").tolist()
    for index, (uid, valid) in enumerate(zip(list(traj_uids), valid_list)):
        if valid:
            weights[index] = 1.0 / (global_counts[str(uid)] * n_traj)
    return weights


def weighted_row_loss(row_values, weights):
    """按预先计算的行权重求和；无有效权重时返回可微零。"""
    if weights.sum() == 0:
        return connected_zero(row_values)
    return (row_values * weights.to(row_values.dtype)).sum()
