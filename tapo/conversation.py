"""Pack online ALFWorld turns into official TAPO conversation samples.

Official TAPO trains one complete multi-turn conversation as one sample.
Assistant token spans carry the trajectory advantage; user/system tokens do not.
"""
from collections import defaultdict

import numpy as np
import torch

from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask


TAPO_ALFWORLD_SYSTEM = (
    "Imagine you are an intelligent agent in a household environment and your target "
    "is to perform actions to complete the task goal. At the beginning of your "
    "interactions, you will be given the detailed description of the current "
    "environment and your goal to accomplish. For each of your turn, you will be "
    "given the observation of the last turn. You should first think about the current "
    "condition and plan for your future actions, and then output your action in this "
    "turn. Your reasoning must be enclosed within <think> </think> tags, and the "
    "admissible action must be enclosed within <action> </action> tags."
)


def tapo_conversation_enabled(config):
    return (
        config.algorithm.adv_estimator == "tapo"
        and bool(config.env.get("tapo_conversation", False))
    )


def conversation_token_ids(tokenizer, messages, add_generation_prompt=False):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def assistant_token_spans(tokenizer, messages):
    """Return [start, end) token spans of each assistant message."""
    spans = []
    for idx, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        prefix = messages[:idx]
        start = 0
        if prefix:
            start = len(conversation_token_ids(tokenizer, prefix, add_generation_prompt=True))
        end = len(conversation_token_ids(tokenizer, messages[: idx + 1], add_generation_prompt=False))
        spans.append((start, end))
    return spans


def pack_conversation_tensors(tokenizer, messages, max_length, pad_token_id):
    """Tokenize one conversation and mark assistant tokens.

    Returns None when the conversation is empty, has no assistant tokens, or
    exceeds max_length. Official TAPO drops such overlong trajectories.
    """
    if not messages or not any(msg.get("role") == "assistant" for msg in messages):
        return None
    input_ids = conversation_token_ids(tokenizer, messages, add_generation_prompt=False)
    if len(input_ids) == 0 or len(input_ids) > max_length:
        return None
    spans = assistant_token_spans(tokenizer, messages)
    if not spans:
        return None
    first_assistant = spans[0][0]
    if first_assistant <= 0 or first_assistant >= len(input_ids):
        return None
    prompt_ids = input_ids[:first_assistant]
    response_ids = input_ids[first_assistant:]
    response_mask = [0] * len(response_ids)
    for start, end in spans:
        for pos in range(max(start, first_assistant), min(end, len(input_ids))):
            response_mask[pos - first_assistant] = 1
    if sum(response_mask) == 0:
        return None
    return {
        "prompt_ids": prompt_ids,
        "response_ids": response_ids,
        "response_mask": response_mask,
        "pad_token_id": pad_token_id,
    }


def _left_pad(ids, length, pad_id):
    ids = list(ids)
    if len(ids) > length:
        raise ValueError("prompt longer than packed prompt width")
    pad = length - len(ids)
    return [pad_id] * pad + ids, [0] * pad + [1] * len(ids)


def _right_pad(ids, length, pad_id):
    ids = list(ids)
    if len(ids) > length:
        raise ValueError("response longer than packed response width")
    pad = length - len(ids)
    return ids + [pad_id] * pad, [1] * len(ids) + [0] * pad


def _as_messages(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return value


def select_trajectory_rows(batch: DataProto):
    """Keep one representative row per trajectory from turn-expanded rollout data."""
    traj_uids = batch.non_tensor_batch["traj_uid"]
    chosen = {}
    for idx, traj_uid in enumerate(traj_uids):
        key = str(traj_uid)
        prev = chosen.get(key)
        if prev is None:
            chosen[key] = idx
            continue
        # Prefer the latest stored conversation state.
        prev_msgs = _as_messages(batch.non_tensor_batch.get("tapo_messages", [None] * len(batch))[prev])
        cur_msgs = _as_messages(batch.non_tensor_batch.get("tapo_messages", [None] * len(batch))[idx])
        prev_len = len(prev_msgs) if prev_msgs is not None else 0
        cur_len = len(cur_msgs) if cur_msgs is not None else 0
        if cur_len >= prev_len:
            chosen[key] = idx
    return [chosen[key] for key in chosen]


def pack_tapo_conversations(batch: DataProto, tokenizer, max_length):
    """Convert turn rows into one packed conversation sample per kept trajectory."""
    if "tapo_messages" not in batch.non_tensor_batch:
        raise ValueError("TAPO conversation packing requires tapo_messages")
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    packed_rows = []
    dropped_overlong = 0
    dropped_invalid = 0
    for idx in select_trajectory_rows(batch):
        overlong = batch.non_tensor_batch.get("tapo_overlong")
        if overlong is not None and bool(overlong[idx]):
            dropped_overlong += 1
            continue
        messages = _as_messages(batch.non_tensor_batch["tapo_messages"][idx])
        packed = pack_conversation_tensors(tokenizer, messages, max_length, pad_token_id)
        if packed is None:
            if messages and len(conversation_token_ids(tokenizer, messages)) > max_length:
                dropped_overlong += 1
            else:
                dropped_invalid += 1
            continue
        row = {
            "prompt_ids": packed["prompt_ids"],
            "response_ids": packed["response_ids"],
            "response_mask": packed["response_mask"],
        }
        for key, values in batch.non_tensor_batch.items():
            if key in ("tapo_messages",):
                continue
            row[key] = values[idx]
        packed_rows.append(row)

    metrics = {
        "tapo/packed_trajectories": float(len(packed_rows)),
        "tapo/dropped_overlong": float(dropped_overlong),
        "tapo/dropped_invalid": float(dropped_invalid),
    }
    if not packed_rows:
        return None, metrics

    prompt_width = max(len(row["prompt_ids"]) for row in packed_rows)
    response_width = max(len(row["response_ids"]) for row in packed_rows)
    samples = []
    for row in packed_rows:
        prompt_ids, prompt_mask = _left_pad(row["prompt_ids"], prompt_width, pad_token_id)
        response_ids, response_attn = _right_pad(row["response_ids"], response_width, pad_token_id)
        response_mask = list(row["response_mask"]) + [0] * (response_width - len(row["response_mask"]))
        attention = prompt_mask + response_attn
        input_ids = prompt_ids + response_ids
        loss_mask = [0] * prompt_width + response_mask
        sample = {
            "prompts": torch.tensor(prompt_ids, dtype=torch.long),
            "responses": torch.tensor(response_ids, dtype=torch.long),
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "position_ids": compute_position_id_with_mask(torch.tensor(attention, dtype=torch.long)),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.long),
            "response_mask": torch.tensor(response_mask, dtype=torch.long),
        }
        for key, value in row.items():
            if key in ("prompt_ids", "response_ids", "response_mask"):
                continue
            sample[key] = value
        samples.append(sample)

    packed_batch = DataProto.from_single_dict(collate_fn(samples), meta_info=dict(batch.meta_info))
    return packed_batch, metrics


def drop_all_fail_groups(batch: DataProto):
    """Drop groups whose trajectories all failed, matching official TAPO filtering."""
    successes = batch.non_tensor_batch["tapo_success"]
    groups = batch.non_tensor_batch["uid"]
    group_success = defaultdict(float)
    for group, success in zip(groups, successes):
        group_success[str(group)] += float(success)
    keep = np.array([group_success[str(group)] > 0 for group in groups], dtype=bool)
    dropped = int((~keep).sum())
    if keep.all():
        return batch, dropped
    if not keep.any():
        return None, dropped
    keep_tensor = torch.tensor(keep, dtype=torch.bool, device=batch.batch["input_ids"].device)
    tensor_data = batch.batch[keep_tensor]
    non_tensor = {key: value[keep] for key, value in batch.non_tensor_batch.items()}
    filtered = DataProto(batch=tensor_data, non_tensor_batch=non_tensor, meta_info=batch.meta_info)
    return filtered, dropped
