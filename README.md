# ManiSkill PushCube · PPO 机械臂推块

在 ManiSkill 的 `PushCube-v1` 中，让 Panda 机械臂从不同初始位置把方块推入目标圈。项目用 PyTorch 实现连续动作 PPO，比较加入**基于方块位移的推进奖励**后，策略能否在更多场景完成任务。训练和评测均在 RTX 5060 Laptop 上运行。

<p align="center">
  <img src="results/pushcube.gif" alt="Panda 机械臂推动方块进入桌面目标圈" width="420">
</p>

动图来自推进奖励策略在种子 `30011` 下的成功回放。下面的结果来自另一个批量评测过程。

## 结果展示

| 训练奖励 | 局内曾成功 | 第 50 步成功 |
| --- | ---: | ---: |
| ManiSkill 归一化稠密奖励 | 7/50（14%） | 5/50（10%） |
| 稠密奖励 + 推进奖励 | 10/50（20%） | 7/50（14%） |

![PPO 奖励对照。左侧为两种成功指标，右侧为 50 个场景的第 50 步成功状态。](results/reward-comparison.png)

**逐场景看**，第 08、11、27、50 个场景只有推进奖励策略在第 50 步成功，第 12、22 个场景只有基础奖励策略成功，另有 3 局两边都成功。推进奖励策略有 3 局曾满足成功条件、到第 50 步时未满足。两个指标一起看，可以区分是否曾到达目标与到回合结束时是否仍满足任务条件。

两组使用相同的 50 个评测场景，起始观测逐项核对。两组各训练一次，训练种子均为 1。末步成功净增加 2 局，且有 41 局两组都失败，结论限于本轮设置。

[查看逐局评测](results/paired.json) · [基础奖励训练日志](results/baseline-training.jsonl) · [推进奖励训练日志](results/progress-training.jsonl)

## 策略如何训练

```mermaid
flowchart LR
    A["ManiSkill · 128 个并行场景"] -->|"35 维状态"| B["共享两层 MLP"]
    B --> C["高斯策略"]
    B --> D["状态价值"]
    C -->|"采样并经 tanh 压缩"| A
    A -->|"采样轨迹"| E["广义优势估计 GAE"]
    D --> E
    E --> F["PPO 裁剪更新"]
    F --> B
```

- **动作与更新**。策略输出 8 维动作的高斯分布，训练时采样后经 `tanh` 限幅，评测时使用压缩后的均值。时限截断时用重置前的观测估计价值，同时在 GAE 递推中切断跨回合传播。
- **推进奖励**。把 `4 × clip(上一步距离 - 当前距离, -0.03, 0.03)` 加到原稠密奖励。方块靠近目标时得到额外正反馈，远离时得到负反馈，自动重置的边界跳过该项。场景、控制模式和成功标准均由同一套仿真环境提供。

| 训练配置 | 设置 |
| --- | --- |
| 策略与价值网络 | 共享两层 MLP，22,289 个参数 |
| 仿真交互量 | 128 个环境 × 每轮 32 步 × 64 轮，共 262,144 步/组 |
| PPO 更新 | Adam，学习率 0.0003，裁剪范围 0.2，每批更新 4 轮 |
| 配对评测 | 种子 30001，50 个场景，每局 50 步 |

## 运行与复现

环境为 Linux、Python 3.12、PyTorch 2.8.0 CUDA 12.8、ManiSkill 3.0.1。安装后可直接用仓库权重复评或录制回放。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python ppo.py evaluate weights/baseline.pt weights/progress.pt --output runs/paired.json
.venv/bin/python replay.py weights/progress.pt runs/pushcube.gif --seed-start 30011 --attempts 1
```

重新训练两组策略后，可把 `runs/baseline/policy.pt` 和 `runs/progress/policy.pt` 传入同一个评测命令。

```bash
.venv/bin/python ppo.py train --output runs/baseline
.venv/bin/python ppo.py train --progress 4 --output runs/progress
```

代码入口 [训练与配对评测](ppo.py) · [回放录制](replay.py)。算法与仿真参考 [PPO 论文](https://arxiv.org/abs/1707.06347) · [ManiSkill 官方文档](https://maniskill.readthedocs.io/en/latest/user_guide/reinforcement_learning/setup.html)。
