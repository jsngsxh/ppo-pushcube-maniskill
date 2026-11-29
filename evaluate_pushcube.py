"""Evaluate the PPO comparison on paired simulation starts and replay one episode."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs
import torch
from mani_skill.utils import gym_utils

from train_pushcube import Agent


def make_env(num_envs, render_mode=None):
    return gym.make(
        "PushCube-v1",
        num_envs=num_envs,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        sim_backend="physx_cuda",
        render_mode=render_mode,
        render_backend="gpu" if render_mode else "none",
    )


class PushDiagnostics:
    def __init__(self, scene):
        self.scene = scene
        self.push_offset = scene.obj.pose.p.new_tensor([-scene.cube_half_size - 0.005, 0, 0])
        self.start_goal_distance = self.goal_distance()
        self.min_goal_distance = self.start_goal_distance.clone()
        self.min_push_distance = self.push_distance()
        self.last_success = torch.zeros(scene.num_envs, dtype=torch.bool, device=scene.device)

    def goal_distance(self):
        return torch.linalg.vector_norm(
            self.scene.obj.pose.p[:, :2] - self.scene.goal_region.pose.p[:, :2], dim=1
        )

    def push_distance(self):
        return torch.linalg.vector_norm(
            self.scene.agent.tcp.pose.p - self.scene.obj.pose.p - self.push_offset, dim=1
        )

    def observe(self, success):
        self.min_goal_distance = torch.minimum(self.min_goal_distance, self.goal_distance())
        self.min_push_distance = torch.minimum(self.min_push_distance, self.push_distance())
        self.last_success = success.clone()

    def measurements(self, first_success):
        for step, last, push, progress in zip(
            first_success.tolist(), self.last_success.tolist(), self.min_push_distance.tolist(),
            (self.start_goal_distance - self.min_goal_distance).tolist(),
        ):
            if step:
                outcome = "success_at_end" if last else "success_then_left"
            elif progress >= 0.02:
                outcome = "progressed_but_failed"
            elif push < 0.01:
                outcome = "reached_but_little_progress"
            else:
                outcome = "no_reach_and_little_progress"
            yield {
                "outcome": outcome,
                "success_at_end": last,
                "min_push_distance_m": push,
                "max_goal_progress_m": progress,
            }


@torch.inference_mode()
def score(env, checkpoint, seed, seeds):
    scene = env.unwrapped
    policy = Agent(scene).to(scene.device).eval()
    policy.load_state_dict(torch.load(checkpoint, map_location=scene.device, weights_only=True))
    low = torch.as_tensor(scene.single_action_space.low, device=scene.device)
    high = torch.as_tensor(scene.single_action_space.high, device=scene.device)
    obs, _ = env.reset(seed=seeds)
    initial_obs = obs.clone()
    first_success = torch.zeros(scene.num_envs, dtype=torch.int64, device=scene.device)
    episode_return = torch.zeros(scene.num_envs, device=scene.device)
    diagnostics = PushDiagnostics(scene)
    states = [scene.get_state().clone()]
    for step in range(1, gym_utils.find_max_episode_steps_value(env) + 1):
        actions = policy.get_action(obs, deterministic=True).clamp(low, high)
        obs, reward, _, _, info = env.step(actions)
        first_success[(first_success == 0) & info["success"]] = step
        episode_return += reward
        diagnostics.observe(info["success"])
        states.append(scene.get_state().clone())
    episodes = [
        {
            "scenario_index": index,
            "success": success_step > 0,
            "first_success_step": success_step or None,
            "return": total_reward,
            **measurements,
        }
        for index, (success_step, total_reward, measurements) in enumerate(
            zip(first_success.tolist(), episode_return.tolist(), diagnostics.measurements(first_success))
        )
    ]
    return {
        "checkpoint": str(checkpoint),
        "batch_seed": seed,
        "n_episodes": len(episodes),
        "n_successful": sum(episode["success"] for episode in episodes),
        "mean_return": float(episode_return.mean()),
        "episodes": episodes,
    }, initial_obs, torch.stack(states).cpu()


def replay(states, output):
    env = make_env(1, "rgb_array")
    try:
        env.reset()
        with imageio.get_writer(output, fps=20, codec="libx264", quality=8) as video:
            for state in states:
                env.unwrapped.set_state(state.unsqueeze(0).to(env.unwrapped.device))
                frame = env.render()[0].cpu().numpy()
                video.append_data(frame)
            for _ in range(15):
                video.append_data(frame)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("entropy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20_001)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--diagnostic-videos", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed, args.seed + args.episodes))
    env = make_env(args.episodes)
    try:
        baseline, baseline_obs, baseline_states = score(env, args.baseline, args.seed, seeds)
        entropy, entropy_obs, entropy_states = score(env, args.entropy, args.seed, seeds)
        torch.testing.assert_close(baseline_obs, entropy_obs, rtol=0, atol=0)
    finally:
        env.close()

    results = {"baseline": baseline, "entropy": entropy}
    if not args.no_video:
        label = max(results, key=lambda key: results[key]["n_successful"])
        choices = sorted(
            (episode["first_success_step"], episode["scenario_index"])
            for episode in results[label]["episodes"]
            if episode["success"]
        )
        if choices:
            step, index = choices[len(choices) // 2]
            traces = {"baseline": baseline_states, "entropy": entropy_states}
            replay(traces[label][: step + 1, index], args.output / "successful-rollout.mp4")
            results["video"] = {"group": label, "scenario_index": index, "success_step": step}

    if args.diagnostic_videos:
        results["diagnostic_videos"] = {}
        for outcome in ("progressed_but_failed", "success_then_left"):
            matching = sorted(
                (episode["max_goal_progress_m"], episode["scenario_index"])
                for episode in baseline["episodes"]
                if episode["outcome"] == outcome
            )
            if matching:
                _, index = matching[len(matching) // 2]
                replay(baseline_states[:, index], args.output / f"baseline-{outcome}.mp4")
                results["diagnostic_videos"][outcome] = index

    (args.output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    for label in ("baseline", "entropy"):
        row = results[label]
        print(f"{label}: {row['n_successful']}/{row['n_episodes']} success, return {row['mean_return']:.4f}")


if __name__ == "__main__":
    main()
