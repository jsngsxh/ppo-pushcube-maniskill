"""Verify GPU stepping and rendering for the PPO project's simulation."""

from importlib.metadata import version

import gymnasium as gym
import mani_skill.envs
import torch


def main():
    print(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"ManiSkill {version('mani-skill')}, SAPIEN {version('sapien')}")
    assert torch.cuda.is_available(), "PyTorch cannot see a CUDA device"
    print(torch.cuda.get_device_name(0))
    print(f"CUDA tensor result: {(torch.ones(4, device='cuda') * 2).sum().item()}")

    env = gym.make(
        "PushCube-v1",
        num_envs=2,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        sim_backend="physx_cuda",
        render_mode="rgb_array",
    )
    try:
        env.action_space.seed(42)
        obs, _ = env.reset(seed=42)
        assert obs.is_cuda
        print(f"State: {tuple(obs.shape)} on {obs.device}")
        print(f"Action per arm: {env.unwrapped.single_action_space.shape}")
        start_joints = env.unwrapped.agent.robot.get_qpos().clone()
        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert obs.is_cuda and torch.isfinite(obs).all().item()
            assert reward.is_cuda and torch.isfinite(reward).all().item()
        motion = (env.unwrapped.agent.robot.get_qpos() - start_joints).abs().max().item()
        assert motion > 0, "The simulated robot did not move"
        print(f"20 parallel simulation steps passed; max joint change {motion:.3f}")
        print(f"Success field: {info['success'].tolist()}")
        frame = env.render()
        assert frame is not None and len(frame.shape) >= 3 and frame.shape[-1] >= 3
        print(f"RGB render passed: {tuple(frame.shape)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
