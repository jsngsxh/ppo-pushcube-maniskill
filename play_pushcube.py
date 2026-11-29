"""Move the Panda arm with the keyboard in the PushCube-v1 viewer."""

import time

import gymnasium as gym
import mani_skill.envs
import numpy as np


def main():
    env = gym.make(
        "PushCube-v1",
        obs_mode="state",
        control_mode="pd_ee_delta_pos",
        sim_backend="physx_cpu",
        render_mode="human",
    )
    scene = env.unwrapped
    try:
        env.reset(seed=42)
        action = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        env.step(action)
        viewer = scene.render_human()
        print("PushCube-v1：I/K = X，J/L = Y，U/O = Z，R 重置，Q 退出。", flush=True)
        print("右键拖动旋转视角，W/A/S/D 移动视角。", flush=True)

        reset_held = False
        episode_done = False
        last_step = 0.0
        while not viewer.closed and not viewer.window.should_close:
            window = viewer.window
            if window.key_down("q"):
                break

            resetting = window.key_down("r")
            if resetting and not reset_held:
                episode_done = False
                env.reset()
                print("已重置。", flush=True)
            reset_held = resetting

            now = time.monotonic()
            if not episode_done and now - last_step >= scene.control_timestep:
                action[:3] = [
                    0.15 * (int(window.key_down(positive)) - int(window.key_down(negative)))
                    for positive, negative in (("i", "k"), ("j", "l"), ("u", "o"))
                ]
                if action[:3].any():
                    _, _, terminated, truncated, info = env.step(action)
                    episode_done = bool((terminated | truncated).item())
                    if info["success"].item():
                        print("成功！按 R 重置再试。", flush=True)
                    elif truncated.item():
                        print("本轮结束，按 R 重置再试。", flush=True)
                    last_step = now
            scene.render_human()
    finally:
        env.close()


if __name__ == "__main__":
    main()
