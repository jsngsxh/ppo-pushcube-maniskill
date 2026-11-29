# 基于 PPO 的机械臂推块策略训练

<p align="center">
  <img src="results/replays/ppo-push-demo.gif" alt="Panda 机械臂把蓝色方块推入红色目标区，并保持到仿真回合结束" width="480">
</p>
<p align="center">推进奖励策略实录 · ManiSkill PushCube-v1</p>

在 ManiSkill 的 `PushCube-v1` 中训练 Panda 机械臂，把方块推到桌面目标区。本项目使用仿真器的 35 维状态向量和 8 维连续动作，在本机 RTX 5060 Laptop 上运行。

PPO 训练代码基于 [WeiHanTu/robotic-manipulation-rl](https://github.com/WeiHanTu/robotic-manipulation-rl/tree/e9743dd4b3fed69dfe09e7403f443e4b4a57a021)，原始许可证见 `LICENSE`。本项目采用 ManiSkill 自带的单方块任务，修正了并行评测里对已完成回合的计数，并区分成功终止与步数截断的价值估计。最终对照使用单独的配对评测脚本。

推进奖励在 3 个训练种子上将平均末步成功率从 **17.3%** 提高到 **48.0%**。每个种子使用同一批 50 个留出仿真场景。曾成功推入目标区的比例在其中一个种子下降，详细结果见下文。

[成功推块回放](results/replays/successful-push.mp4) · [推进但未成功](results/replays/progress-without-success.mp4) · [进入目标后又偏离](results/replays/left-target.mp4)

## 环境与操作

项目使用 Python 3.12、PyTorch 2.8.0 + CUDA 12.8 和 ManiSkill 3.0.1。依赖记录在 `requirements-linux-cu128.txt`。在 Linux 上创建环境后，可以用以下命令安装锁定版本并验证仿真。

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python \
  --index https://download.pytorch.org/whl/cu128 requirements-linux-cu128.txt
.venv/bin/python check_environment.py
```

用 `.venv/bin/python play_pushcube.py` 打开交互窗口。按住 I/K、J/L、U/O 移动机械臂末端，按 R 重置。

## 复现实验

两组均使用训练随机种子 1、256 个并行环境、每批 4,096 步和总计 1,048,576 步交互。训练阶段每 65,536 步在固定的 16 局上记录一次成功率。两组之间唯一调整的参数是 PPO 熵系数。

```bash
for setting in baseline:0.0 entropy:0.01; do
  label=${setting%:*}
  entropy=${setting#*:}
  .venv/bin/python train_pushcube.py \
    --exp-name "ppo-$label" --seed 1 --eval-seed 10001 \
    --num-envs 256 --num-steps 16 --total-timesteps 1048576 \
    --num-minibatches 8 --num-eval-envs 16 --eval-freq 16 \
    --ent-coef "$entropy" --no-capture-video
done

.venv/bin/python evaluate_pushcube.py \
  runs/ppo-baseline/final_ckpt.pt runs/ppo-entropy/final_ckpt.pt \
  --output runs/ppo-comparison

.venv/bin/python plot_pushcube_comparison.py \
  runs/ppo-baseline runs/ppo-entropy \
  runs/ppo-comparison/evaluation.json runs/ppo-comparison/comparison.png
```

最终评测另取 50 个初始场景，逐场景验证两组起始观测一致。每局最多 50 步，局内至少一次达到环境成功条件便计为成功。评测采用确定性策略动作。

## 本地实验结果

| 权重选择 | 熵系数 0 | 熵系数 0.01 |
|---|---:|---:|
| 最终权重（每组 1,048,576 步） | 0/50 | 12/50 |
| 按训练监控成功率选择的最佳检查点 | 32/50（196,608 步） | 30/50（131,072 步） |

最佳检查点只按训练期间固定 16 局的成功率选取，同分取最早保存的一份。两种选择方式都在同一批 50 个独立场景上评测。本次只有一个训练种子，结果用于描述这两次训练和检查点表现。

查看[熵系数对照图](results/figures/entropy-ablation.png)、[最终权重逐局结果](results/evaluations/entropy-final.json)与[入选检查点逐局结果](results/evaluations/entropy-selected-checkpoint.json)。成功回放来自基线的第 49 号检查点，在评测场景 26 的第 22 步首次满足成功条件。

## 进阶实验 失败诊断与奖励消融

评测逐局记录三个信号：末端到推点的最小距离、方块到目标的最大距离缩减、最终一步是否仍满足成功条件。沿用原环境的 1 厘米推点门槛，并把距离缩短至少 2 厘米标为有明显推进。几何信号只能表示接近与位移。

原始基线的最终权重有 49/50 局出现明显推进，但成功 0/50。最佳基线检查点有 32/50 局至少一次进入目标区，其中 12 局在最后一步仍满足成功条件。

奖励变体 `PushCubeProgressReward-v1` 只调整推点门槛外的奖励。方块向目标前进后，按目标距离缩短量逐渐补回原有的到目标与高度奖励。场景、观测、动作、成功判定和成功奖励保持原任务的定义。

两种奖励分别用训练种子 1、2、3 训练。每次 262,144 步、256 个并行环境、熵系数固定为 0。最终权重在同一批 50 个留出场景上评测，使用单独的评测种子 30001，并且两组均用原始环境判定结果。

```bash
for seed in 1 2 3; do
  for setting in original:PushCube-v1 progress:PushCubeProgressReward-v1; do
    label=${setting%:*}
    environment=${setting#*:}
    .venv/bin/python train_pushcube.py \
      --env-id "$environment" --exp-name "reward-$label-seed$seed" \
      --seed "$seed" --eval-seed 10001 \
      --num-envs 256 --num-steps 16 --total-timesteps 262144 \
      --num-minibatches 8 --num-eval-envs 16 --eval-freq 8 \
      --ent-coef 0.0 --no-capture-video
  done
  .venv/bin/python evaluate_pushcube.py \
    "runs/reward-original-seed$seed/final_ckpt.pt" \
    "runs/reward-progress-seed$seed/final_ckpt.pt" \
    --output "runs/reward-comparison-seed$seed" --seed 30001 --no-video
done

.venv/bin/python plot_pushcube_rewards.py runs runs/reward-summary
```

### 三个训练种子的最终结果

![三种子奖励对照图](results/figures/reward-ablation.png)

| 训练种子 | 曾进入目标区（原奖励 → 推进奖励） | 最后一步仍在目标区（原奖励 → 推进奖励） |
|---|---:|---:|
| 1 | 14/50 → 24/50 | 2/50 → 24/50 |
| 2 | 32/50 → 16/50 | 11/50 → 16/50 |
| 3 | 14/50 → 39/50 | 13/50 → 32/50 |
| 平均 | 40.0% → 52.7% | 17.3% → 48.0% |

末步成功率在三个种子中均提高，曾进入目标区的比例在种子 2 上下降。训练期间固定 16 局的监控曲线也未显示推进奖励带来更快的学习。50 个场景在三组训练种子之间复用，因此以上比例是按训练种子计算的描述性结果。

仓库内包含[奖励实验汇总](results/evaluations/reward-summary.json)、[训练监控曲线数据](results/evaluations/monitor-success-curves.json)和[逐局评测与诊断记录](results/evaluations/)。

### 直接评测已训练权重

仓库包含训练种子 3 在两种奖励下的最终权重。安装依赖后，可直接复评，无需重新训练。

```bash
.venv/bin/python evaluate_pushcube.py \
  checkpoints/original-seed3.pt checkpoints/progress-seed3.pt \
  --output runs/reward-checkpoint-demo --seed 30001
```
