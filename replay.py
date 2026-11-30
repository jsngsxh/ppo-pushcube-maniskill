"""Record a successful rollout of a saved policy as a looping GIF."""
import argparse
from pathlib import Path

import gymnasium as gym
from PIL import Image
import torch

from ppo import Policy


@torch.inference_mode()
def replay(policy, output, seed_start, attempts):
    env = gym.make("PushCube-v1", num_envs=1, obs_mode="state", render_mode="rgb_array",
                   control_mode="pd_joint_delta_pos", sim_backend="cpu",
                   human_render_camera_configs=dict(width=352, height=256))
    try:
        state, _ = env.reset(seed=seed_start)
        model = Policy(state.shape[-1], env.unwrapped.single_action_space.shape[0])
        model.load_state_dict(torch.load(policy, weights_only=True, map_location="cpu")["model"])
        found = None
        for seed in range(seed_start, seed_start + attempts):
            state, _ = env.reset(seed=seed)
            for _ in range(50):
                dist, _ = model(state)
                state, _, _, _, info = env.step(dist.mean.tanh())
                if bool(info["success"].item()):
                    found = seed
                    break
            if found is not None:
                break
        if found is None:
            raise RuntimeError(f"No success across {attempts} replay seeds")
        frames = []
        state, _ = env.reset(seed=found)
        for _ in range(50):
            image = env.render()[0].cpu().numpy()
            frames.append(Image.fromarray(image))
            dist, _ = model(state)
            state, _, _, _, info = env.step(dist.mean.tanh())
            if bool(info["success"].item()):
                frames.append(Image.fromarray(env.render()[0].cpu().numpy()))
                break
        if not bool(info["success"].item()):
            raise RuntimeError("Replay did not reproduce the successful trajectory")
        output.parent.mkdir(parents=True, exist_ok=True)
        sampled = frames[::2]
        if sampled[-1] is not frames[-1]:
            sampled.append(frames[-1])
        sampled[0].save(output, save_all=True, append_images=sampled[1:], loop=0, duration=100)
        print(f"Successful replay seed: {found}")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed-start", type=int, default=30001)
    parser.add_argument("--attempts", type=int, default=40)
    args = parser.parse_args()
    replay(args.policy, args.output, args.seed_start, args.attempts)
