# TAPO 原文算法的 NEST 在线实现

本实现对照 [Sunrepe/TAPO](https://github.com/Sunrepe/TAPO) 的
`040a38e27f0ea4bfa161c76b92aaf24533e33a70`：

- `openrlhf/datasets/playdata_conv.py`：完整多轮对话、组内优势、丢弃全失败组、过滤超长样本。
- `openrlhf/datasets/tapo_dataset.py`：只在 assistant token 上放置标签和优势。
- `openrlhf/trainer/tapo_trainer.py`：普通 clip、样本均值、成功样本 CE，默认关闭 KL。
- `examples/scripts/train_tapo.sh`：batch 128、micro batch 1、`max_len` 约 4200、默认 3 个 epoch、学习率 `1e-5`。

本分支按用户要求**不做预先 SFT**。参考策略是训练开始时的 Instruct 权重，之后保持冻结。

## 采样策略

原文用 SFT 后的参考策略采集一次轨迹，再离线训练多个 epoch。当前机器上：

- 没有可直接用于 TAPO 的 LLM 专家对话。ALFWorld `traj_data.json` 是 PDDL / 底层演示，不是 observation-think-action 对话。
- 已有 TEMPO / ARPO checkpoint 只有 2 卡 FSDP 分片，而且是在 `history_length=2` 的截断提示上训练的。即使用它们重新采集，轨迹也不来自当前冻结参考策略，比值分母会和原文假设不一致。

因此采样不改成“只用参考模型采一次”。每一轮仍用**当前 actor** 与环境交互，得到新轨迹后再更新。同一批新轨迹会按 `ppo_epochs=3` 更新，对应官方默认 epoch 数。

## 运行

```bash
sbatch scripts/train_tapo.sh
```

本地硬件按 1.5B、2 GPU 设置：完整对话最长 4096，micro batch 1，梯度检查点开启，参考模型参数卸载。官方 `max_len=4200`、7B/更大 micro batch 更容易在完整对话训练时占满显存。

## 算法

每个任务采样 K 条完整轨迹。成功为 1，失败为 0：

```text
A = (s - μ) / σ
M_t = assistant_mask_t * 1[H > 0.01]
r_t = πθ / (πref + 1e-8)
obj_t = min(r_t*A, clip(r_t, 1-ε, 1+ε)*A)
L = 0.8 * L_TAPO + 0.2 * L_CE_success
```

一条训练样本是一整段多轮对话，不再把每个回合拆成独立行。损失只作用在 assistant token 上。全失败组丢弃；全成功组优势为 0，但仍可计算成功样本 CE。超长对话丢弃。

验证命令：

```bash
python3 -m unittest discover -s tests/tapo -v
bash -n scripts/train_tapo.sh examples/tapo_trainer/run_alfworld.sh
```
