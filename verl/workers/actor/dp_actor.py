# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import itertools
import time
import logging
import os
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from tapo.core_tapo import (
    allgather_traj_valid_counts,
    append_micro_batch_rows,
    compute_tapo_token_terms,
    connected_zero,
    distributed_sum,
    dp_world_size,
    ratio_quantile_metrics,
    row_means,
    trajectory_loss_weights,
    weighted_row_loss,
)
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, compute_policy_loss_gspo, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs, ulysses_pad
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)
                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        tapo_mode = self.config.policy_loss.get("loss_mode", "vanilla") == "tapo"
        if tapo_mode:
            select_keys.append("tapo_advantage")
            select_keys.append("tapo_success")
            if self.config.entropy_coeff != 0:
                raise ValueError("TAPO uses entropy filtering; set entropy_coeff=0")
            if "traj_uid" not in data.non_tensor_batch:
                raise ValueError("TAPO requires traj_uid for trajectory-level loss aggregation")
            if self.config.use_dynamic_bsz:
                raise ValueError("TAPO trajectory aggregation requires use_dynamic_bsz=False")
        if self.config.use_kl_loss or tapo_mode:
            select_keys.append("ref_log_prob")
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if tapo_mode:
            non_tensor_select_keys = ["traj_uid"]
            if has_multi_modal_inputs:
                non_tensor_select_keys.append("multi_modal_inputs")
            tapo_data = data.select(select_keys, non_tensor_select_keys)
            # 与 TensorDict.split 一样按固定长度切分；多轮展开后的行数不必整除 mini-batch。
            dataloader = [
                tapo_data[start:start + self.config.ppo_mini_batch_size]
                for start in range(0, len(tapo_data), self.config.ppo_mini_batch_size)
            ]
        elif has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            batch = data.select(batch_keys=select_keys).batch
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        def _to_device_batch(micro_batch):
            if isinstance(micro_batch, DataProto):
                return {**micro_batch.batch.to(get_torch_device().current_device()), **micro_batch.non_tensor_batch}
            return micro_batch.to(get_torch_device().current_device())

        def _response_mask(batch_dict):
            response_length = batch_dict["responses"].size(1)
            if multi_turn:
                return batch_dict["loss_mask"][:, -response_length:]
            return batch_dict["attention_mask"][:, -response_length:]

        def _log_grad_norm(grad_norm):
            value = grad_norm.detach().item() if torch.is_tensor(grad_norm) else float(grad_norm)
            append_to_dict(metrics, {
                "actor/grad_norm": value,
                "actor/grad_norm_pre_clip": value,
            })

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                mini_batch = data
                if tapo_mode:
                    micro_bsz = self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = [
                        mini_batch[start:start + micro_bsz]
                        for start in range(0, len(mini_batch), micro_bsz)
                    ]
                    tapo_config = self.config.policy_loss
                    epsilon = tapo_config.get("tapo_epsilon", 0.2)
                    entropy_threshold = tapo_config.get("tapo_entropy_threshold", 0.01)
                    tapo_coef = tapo_config.get("tapo_loss_coef", 0.8)
                    ce_coef = tapo_config.get("tapo_ce_coef", 0.2)
                    kl_coef = self.config.kl_loss_coef if self.config.use_kl_loss else 0.0

                    # 先扫一遍 mini-batch，得到 TAPO / CE / KL 各自的全局有效轨迹计数。
                    traj_uids = []
                    tapo_valid_chunks, ce_valid_chunks, kl_valid_chunks = [], [], []
                    with torch.no_grad():
                        for micro_batch in micro_batches:
                            batch_dict = _to_device_batch(micro_batch)
                            response_mask = _response_mask(batch_dict)
                            entropy, log_prob = self._forward_micro_batch(
                                micro_batch=batch_dict, temperature=temperature, calculate_entropy=True
                            )
                            tapo_response_mask = response_mask * (batch_dict["tapo_advantage"] != 0).unsqueeze(-1)
                            terms = compute_tapo_token_terms(
                                log_prob, batch_dict["ref_log_prob"], batch_dict["advantages"],
                                tapo_response_mask, entropy, epsilon=epsilon,
                                entropy_threshold=entropy_threshold,
                            )
                            _, tapo_valid = row_means(-terms["objective"], terms["selected"])
                            ce_mask = response_mask * (batch_dict["tapo_success"] > 0.5).unsqueeze(-1)
                            tapo_valid_chunks.append(tapo_valid)
                            ce_valid_chunks.append(ce_mask.sum(-1) > 0)
                            if self.config.use_kl_loss:
                                kl_mask = response_mask * (batch_dict["tapo_advantage"] != 0).unsqueeze(-1)
                                kl_valid_chunks.append(kl_mask.sum(-1) > 0)
                            traj_uids.extend([str(uid) for uid in micro_batch.non_tensor_batch["traj_uid"]])

                    tapo_valid = torch.cat(tapo_valid_chunks, dim=0)
                    ce_valid = torch.cat(ce_valid_chunks, dim=0)
                    tapo_counts = allgather_traj_valid_counts(traj_uids, tapo_valid)
                    ce_counts = allgather_traj_valid_counts(traj_uids, ce_valid)
                    kl_counts = {}
                    if self.config.use_kl_loss:
                        kl_valid = torch.cat(kl_valid_chunks, dim=0)
                        kl_counts = allgather_traj_valid_counts(traj_uids, kl_valid)

                    self.actor_optimizer.zero_grad()
                    local_tapo = local_ce = local_kl = 0.0
                    selected_tokens = response_tokens = clip_tokens = dual_tokens = 0.0
                    positive_tokens = negative_tokens = 0.0
                    ppo_kl_sum = 0.0
                    selected_ratios = []
                    device = None
                    row_offset = 0

                    for micro_batch in micro_batches:
                        batch_dict = _to_device_batch(micro_batch)
                        device = batch_dict["responses"].device
                        response_mask = _response_mask(batch_dict)
                        entropy, log_prob = self._forward_micro_batch(
                            micro_batch=batch_dict, temperature=temperature, calculate_entropy=True
                        )
                        advantages = batch_dict["advantages"]
                        micro_uids = traj_uids[row_offset:row_offset + log_prob.size(0)]
                        tapo_response_mask = response_mask * (batch_dict["tapo_advantage"] != 0).unsqueeze(-1)
                        terms = compute_tapo_token_terms(
                            log_prob, batch_dict["ref_log_prob"], advantages,
                            tapo_response_mask, entropy, epsilon=epsilon,
                            entropy_threshold=entropy_threshold,
                        )
                        tapo_row_loss, tapo_row_valid = row_means(-terms["objective"], terms["selected"])
                        tapo_weights = trajectory_loss_weights(
                            micro_uids, tapo_row_valid, tapo_counts, log_prob.device, log_prob.dtype
                        )
                        tapo_loss = weighted_row_loss(tapo_row_loss, tapo_weights)

                        ce_mask = response_mask * (batch_dict["tapo_success"] > 0.5).unsqueeze(-1)
                        ce_row_loss, ce_row_valid = row_means(-log_prob, ce_mask)
                        ce_weights = trajectory_loss_weights(
                            micro_uids, ce_row_valid, ce_counts, log_prob.device, log_prob.dtype
                        )
                        ce_loss = weighted_row_loss(ce_row_loss, ce_weights)

                        kl_loss = connected_zero(log_prob)
                        if self.config.use_kl_loss:
                            kld = kl_penalty(
                                logprob=log_prob, ref_logprob=batch_dict["ref_log_prob"],
                                kl_penalty=self.config.kl_loss_type,
                            )
                            kl_mask = response_mask * (batch_dict["tapo_advantage"] != 0).unsqueeze(-1)
                            kl_row_loss, kl_row_valid = row_means(kld, kl_mask)
                            kl_weights = trajectory_loss_weights(
                                micro_uids, kl_row_valid, kl_counts, log_prob.device, log_prob.dtype
                            )
                            kl_loss = weighted_row_loss(kl_row_loss, kl_weights)

                        policy_loss = tapo_coef * tapo_loss + ce_coef * ce_loss + kl_coef * kl_loss
                        # FSDP 会对各卡梯度取平均；这里乘 world size，使全局轨迹均值保持不变。
                        (policy_loss * dp_world_size()).backward()

                        selected = terms["selected"]
                        selected_tokens += selected.sum().detach().item()
                        response_tokens += response_mask.sum().detach().item()
                        clip_tokens += terms["clip_used"].sum().detach().item()
                        dual_tokens += terms["dual_used"].sum().detach().item()
                        positive_tokens += (selected & (advantages > 0)).sum().detach().item()
                        negative_tokens += (selected & (advantages < 0)).sum().detach().item()
                        ppo_kl_sum += ((batch_dict["ref_log_prob"] - log_prob) * selected).sum().detach().item()
                        if selected.any():
                            selected_ratios.append(terms["ratio"][selected].detach())
                        local_tapo += tapo_loss.detach().item()
                        local_ce += ce_loss.detach().item()
                        local_kl += kl_loss.detach().item()
                        row_offset += log_prob.size(0)

                    selected_total = distributed_sum(selected_tokens, device).clamp_min(1)
                    response_total = distributed_sum(response_tokens, device).clamp_min(1)
                    clipfrac = (distributed_sum(clip_tokens, device) / selected_total).item()
                    clipfrac_lower = (distributed_sum(dual_tokens, device) / selected_total).item()
                    ppo_kl = (distributed_sum(ppo_kl_sum, device) / selected_total).item()
                    tapo_loss_value = distributed_sum(local_tapo, device).item()
                    ce_loss_value = distributed_sum(local_ce, device).item()
                    kl_loss_value = distributed_sum(local_kl, device).item()
                    pg_loss_value = tapo_coef * tapo_loss_value + ce_coef * ce_loss_value
                    ratio_tensor = torch.cat(selected_ratios) if selected_ratios else log_prob.new_zeros((0,))
                    tapo_metrics = {
                        "actor/tapo_loss": tapo_loss_value,
                        "actor/tapo_ce_loss": ce_loss_value,
                        "actor/pg_loss": pg_loss_value,
                        "actor/tapo_selected_fraction": (distributed_sum(selected_tokens, device) / response_total).item(),
                        "actor/tapo_positive_tokens": distributed_sum(positive_tokens, device).item(),
                        "actor/tapo_negative_tokens": distributed_sum(negative_tokens, device).item(),
                        "actor/pg_clipfrac": clipfrac,
                        "actor/pg_clipfrac_lower": clipfrac_lower,
                        "actor/ppo_kl": ppo_kl,
                        "actor/tapo_valid_trajectories": float(len(tapo_counts)),
                        "actor/tapo_ce_valid_trajectories": float(len(ce_counts)),
                    }
                    tapo_metrics.update(ratio_quantile_metrics(ratio_tensor))
                    if self.config.use_kl_loss:
                        tapo_metrics["actor/kl_loss"] = kl_loss_value
                        tapo_metrics["actor/kl_coef"] = self.config.kl_loss_coef
                        tapo_metrics["actor/tapo_kl_valid_trajectories"] = float(len(kl_counts))
                    append_to_dict(metrics, tapo_metrics)

                    grad_norm = self._optimizer_step()
                    _log_grad_norm(grad_norm)
                    continue

                # split batch into micro_batches
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    # Support all hardwares
                    data = _to_device_batch(data)
                    responses = data["responses"]
                    response_mask = _response_mask(data)

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = entropy_coeff != 0
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                _log_grad_norm(grad_norm)
        self.actor_optimizer.zero_grad()
        return metrics
