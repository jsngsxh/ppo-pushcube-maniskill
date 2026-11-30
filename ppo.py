"""Train and compare a clipped PPO policy in ManiSkill PushCube."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import mani_skill.envs
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
import torch
from torch import nn
from torch.distributions import Normal


class Policy(nn.Module):
    def __init__(self, observations, actions):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(observations, 128), nn.SiLU(),
                                     nn.Linear(128, 128), nn.SiLU())
        self.mean = nn.Linear(128, actions)
        self.value = nn.Linear(128, 1)
        self.log_sigma = nn.Parameter(torch.full((actions,), -0.6))
        nn.init.zeros_(self.mean.bias)
        nn.init.uniform_(self.mean.weight, -0.01, 0.01)

    def forward(self, observation):
        encoded = self.encoder(observation)
        return Normal(self.mean(encoded), self.log_sigma.clamp(-4, 1).exp()), self.value(encoded).squeeze(-1)


def environment(count, auto_reset):
    base = gym.make("PushCube-v1", num_envs=count, obs_mode="state", reward_mode="normalized_dense",
                    control_mode="pd_joint_delta_pos", sim_backend="gpu")
    return ManiSkillVectorEnv(base, auto_reset=auto_reset, ignore_terminations=True)


def goal_distance(env):
    scene = env.unwrapped
    return (scene.obj.pose.p[:, :2] - scene.goal_region.pose.p[:, :2]).norm(dim=-1)


def advantage(rewards, values, following, done):
    output = torch.empty_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + 0.9 * following[index] - values[index]
        carry = delta + (0.9 * 0.95) * (~done[index]) * carry
        output[index] = carry
    return output


def train(args):
    torch.manual_seed(args.seed)
    env = environment(args.envs, True)
    obs, _ = env.reset(seed=args.seed)
    model = Policy(obs.shape[-1], env.single_action_space.shape[0]).to(obs.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for update in range(1, args.updates + 1):
            batch = []
            with torch.no_grad():
                for _ in range(32):
                    distribution, value = model(obs)
                    latent = distribution.sample()
                    previous = goal_distance(env) if args.progress else None
                    next_obs, reward, terminal, truncated, info = env.step(latent.tanh())
                    ended = terminal | truncated
                    last_obs = info.get("final_observation", next_obs)
                    _, next_value = model(torch.where(ended[:, None], last_obs, next_obs))
                    next_value = next_value * (~terminal)
                    if args.progress:
                        # Suppress the distance delta at autoreset boundaries.
                        reward = reward + args.progress * (previous - goal_distance(env)).clamp(-0.03, 0.03) * (~ended)
                    batch.append((obs, latent, distribution.log_prob(latent).sum(-1), value, reward,
                                  next_value, ended))
                    obs = next_obs
            states, latents, old_log_prob, values, rewards, following, done = map(torch.stack, zip(*batch))
            gains = advantage(rewards, values, following, done)
            targets = (gains + values).flatten()
            gains = gains.flatten()
            gains = (gains - gains.mean()) / gains.std().clamp_min(1e-6)
            states, latents = states.flatten(0, 1), latents.flatten(0, 1)
            old_log_prob = old_log_prob.flatten()
            for _ in range(4):
                for indexes in torch.randperm(len(gains), device=obs.device).split(1024):
                    dist, value = model(states[indexes])
                    ratio = (dist.log_prob(latents[indexes]).sum(-1) - old_log_prob[indexes]).exp()
                    gain = gains[indexes]
                    actor = -torch.minimum(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()
                    loss = actor + 0.5 * (value - targets[indexes]).square().mean() - 0.001 * dist.entropy().sum(-1).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.7)
                    optimizer.step()
            if update % 8 == 0 or update == args.updates:
                record = dict(update=update, interactions=update * args.envs * 32,
                              reward=float(rewards.mean()), loss=float(loss.detach()))
                print(json.dumps(record), flush=True)
                with (args.output / "training.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
        torch.save(dict(model=model.state_dict(), seed=args.seed, progress=args.progress),
                   args.output / "policy.pt")
    finally:
        env.close()


@torch.inference_mode()
def evaluate(args):
    env = environment(args.envs, False)
    rows = {}
    reference = None
    try:
        for path in args.models:
            policy = torch.load(path, weights_only=True, map_location="cpu")
            obs, _ = env.reset(seed=args.seed)
            if reference is None:
                reference = obs.clone()
            torch.testing.assert_close(obs, reference)
            model = Policy(obs.shape[-1], env.single_action_space.shape[0]).to(obs.device)
            model.load_state_dict(policy["model"])
            ever = torch.zeros(args.envs, dtype=torch.bool, device=obs.device)
            for _ in range(50):
                dist, _ = model(obs)
                obs, _, _, _, info = env.step(dist.mean.tanh())
                success = info["success"].bool()
                ever |= success
            rows[str(path)] = dict(progress=policy["progress"], seed=policy["seed"],
                                   ever=ever.cpu().tolist(), final=success.cpu().tolist())
            print(path, "ever", int(ever.sum()), "final", int(success.sum()), "of", args.envs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest="command", required=True)
    fit = verbs.add_parser("train")
    fit.add_argument("--envs", type=int, default=128)
    fit.add_argument("--updates", type=int, default=64)
    fit.add_argument("--seed", type=int, default=1)
    fit.add_argument("--progress", type=float, default=0)
    fit.add_argument("--output", type=Path, required=True)
    score = verbs.add_parser("evaluate")
    score.add_argument("models", type=Path, nargs="+")
    score.add_argument("--envs", type=int, default=50)
    score.add_argument("--seed", type=int, default=30001)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.envs, getattr(args, "updates", 1)) < 1:
        parser.error("Environment and update counts must be positive")
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
