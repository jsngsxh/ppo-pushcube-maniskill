# ManiSkill PushCube · PPO 奖励对照

在 ManiSkill 的 PushCube-v1 仿真中训练 Panda 机械臂把方块推到目标区。仓库实现了 PyTorch 策略网络、连续动作采样、向量化采样、GAE、PPO 更新、配对评测与回放。仿真任务和成功判定由 ManiSkill 提供。

<p align="center">
  <img src="results/pushcube.gif" alt="新训练的 PPO 策略在 ManiSkill 中把方块推入目标圈" width="352">
</p>

动图来自推进奖励策略的单环境回放，种子为 30011。

## 实验结果

| 训练奖励 | 局内曾成功 | 第 50 步成功 |
| --- | ---: | ---: |
| 环境的归一化稠密奖励 | 7/50 | 5/50 |
| 稠密奖励加上方块到目标的距离缩短量 | 10/50 | 7/50 |

每组训练 262,144 步，128 个并行环境，训练种子为 1。评测用种子 30001 生成 50 个场景，比较两组策略时逐项校验起始观测，执行策略均值对应的动作。以上是单个训练种子的结果。[逐局评测](results/paired.json) · [基础奖励训练日志](results/baseline-training.jsonl) · [推进奖励训练日志](results/progress-training.jsonl)

## 实现

策略和值函数共用两层 MLP，策略输出高斯分布的均值和可学习标准差。采样后用 `tanh` 约束动作，PPO 概率比对同一个采样变量计算，变换的雅可比在比值中相消。时间上限触发时使用结束前的观测估计下一状态价值，并在 GAE 递推中切断跨回合传播。

推进对照将 `4 × clip(上一步距离 - 当前距离, -0.03, 0.03)` 加到训练奖励。自动重置的边界跳过该项。两组使用同样的仿真观测、动作约束和成功判定。

## 运行

使用 Linux、Python 3.12、NVIDIA GPU。实测使用 RTX 5060 Laptop 和 PyTorch CUDA 12.8。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python ppo.py train --output runs/baseline
.venv/bin/python ppo.py train --progress 4 --output runs/progress
.venv/bin/python ppo.py evaluate weights/baseline.pt weights/progress.pt --output runs/paired.json
.venv/bin/python replay.py weights/progress.pt runs/pushcube.gif
```

训练脚本生成 `runs/baseline/policy.pt` 与 `runs/progress/policy.pt`，可代入评测命令。仓库内两份权重来自上述本地训练。

算法与仿真的参考资料 [PPO 论文](https://arxiv.org/abs/1707.06347) · [ManiSkill 官方文档](https://maniskill.readthedocs.io/en/latest/user_guide/reinforcement_learning/setup.html)
