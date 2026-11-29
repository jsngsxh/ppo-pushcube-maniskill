"""A reward variant that extends the push incentive after the cube has moved."""

import torch
from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.utils.registration import register_env


@register_env("PushCubeProgressReward-v1", max_episode_steps=50)
class PushCubeProgressRewardEnv(PushCubeEnv):
    """Keep the original observations, actions, reset and success predicate."""

    def compute_dense_reward(self, obs, action, info):
        reward = super().compute_dense_reward(obs, action, info)
        cube_position = self.obj.pose.p
        push_offset = cube_position.new_tensor([-self.cube_half_size - 0.005, 0, 0])
        distance_to_push_point = torch.linalg.vector_norm(
            self.agent.tcp.pose.p - cube_position - push_offset, dim=1
        )
        distance_to_goal = torch.linalg.vector_norm(
            cube_position[:, :2] - self.goal_region.pose.p[:, :2], dim=1
        )

        # PushCube places the goal 0.1 + goal_radius metres ahead at reset.
        initial_distance = 0.1 + self.goal_radius
        progress = ((initial_distance - distance_to_goal) / 0.1).clamp(0, 1)

        # Restore a fraction of the original placement terms when the hard gate
        # is closed. The original reward remains intact inside 1 cm and on success.
        placement = 1 - torch.tanh(5 * distance_to_goal)
        stays_on_table = 1 - torch.tanh(5 * (cube_position[:, 2] - self.cube_half_size).abs())
        gate_closed = distance_to_push_point >= 0.01
        return reward + (~info["success"] & gate_closed) * progress * placement * (1 + stays_on_table)
