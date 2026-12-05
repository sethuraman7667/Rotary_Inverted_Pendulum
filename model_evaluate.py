import time
import numpy as np
import mujoco.viewer

from stable_baselines3 import SAC
from rotary_pendulum_env import RotaryPendulumEnv

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_PATH = "./models/best/best_model_1"      # .zip is added automatically
XML_PATH = "./stl/gimbal_pendulum_6_part.xml"

DETERMINISTIC = True
REALTIME = True

KICK_VELOCITY = 0.30        # rad/s added to pendulum per key press
                            # (training used only 0.05-0.10, so try small first)

AUTO_DISTURB = False        # True = random push automatically
AUTO_INTERVAL_S = (3.0, 8.0)  # random time range between auto pushes
AUTO_KICK_RANGE = (0.05, 0.20)

# ==========================================
# LOAD ENV + MODEL
# ==========================================
env = RotaryPendulumEnv(xml_path=XML_PATH)

# Continuous run: no 1000-step cut-off
env.max_episode_steps = 10**12

model = SAC.load(MODEL_PATH, env=env, device="auto")
print("SAC model loaded!")

rng = np.random.default_rng()
kick_queue = []


def key_callback(keycode):
    # Runs in the viewer thread -> only queue the request
    if keycode == ord(","):
        kick_queue.append(-KICK_VELOCITY)
    elif keycode == ord("."):
        kick_queue.append(+KICK_VELOCITY)
    elif keycode == ord("/"):
        kick_queue.append(float(rng.choice([-1, 1]) * KICK_VELOCITY))


def do_reset():
    obs, _ = env.reset()
    env.disturbance_step = -1      # disable the env's own random training push
    return obs


def next_auto_time():
    return time.time() + rng.uniform(*AUTO_INTERVAL_S)


print("\nControls (click the MuJoCo window first):")
print("  ,  -> push pendulum negative")
print("  .  -> push pendulum positive")
print("  /  -> push in random direction")
print("  Also: double-click the pendulum, then Ctrl + right-mouse drag to push\n")

# ==========================================
# RUN FOREVER
# ==========================================
with mujoco.viewer.launch_passive(
    env.model, env.data, key_callback=key_callback
) as viewer:

    obs = do_reset()
    viewer.sync()

    episode = 1
    steps_this_episode = 0
    auto_time = next_auto_time()

    while viewer.is_running():
        start = time.time()

        # ---- apply disturbances ----
        if AUTO_DISTURB and time.time() >= auto_time:
            kick = float(rng.choice([-1, 1]) * rng.uniform(*AUTO_KICK_RANGE))
            kick_queue.append(kick)
            auto_time = next_auto_time()

        while kick_queue:
            kick = kick_queue.pop(0)
            with viewer.lock():
                env.data.qvel[env.pend_v] += kick
            print(f"Disturbance: {kick:+.3f} rad/s")

        # ---- policy + step ----
        action, _ = model.predict(obs, deterministic=DETERMINISTIC)

        with viewer.lock():
            obs, reward, terminated, truncated, info = env.step(action)

        steps_this_episode += 1
        viewer.sync()

        # ---- fell / arm limit -> reset and keep going ----
        if terminated:
            print(
                f"Episode {episode} failed after {steps_this_episode} steps "
                f"({steps_this_episode * env.dt:.1f}s) | "
                f"pend err: {info['angle_error_deg']:.1f} deg | "
                f"arm: {info['arm_deg']:.1f} deg"
            )
            with viewer.lock():
                obs = do_reset()
            viewer.sync()
            episode += 1
            steps_this_episode = 0

        if steps_this_episode and steps_this_episode % 250 == 0:
            print(
                f"Stable {steps_this_episode * env.dt:.1f}s | "
                f"pend: {info['pendulum_deg']:.2f} deg | "
                f"arm: {info['arm_deg']:.2f} deg"
            )

        # ---- real-time pacing (env.dt = 0.02 s) ----
        if REALTIME:
            remaining = env.dt - (time.time() - start)
            if remaining > 0:
                time.sleep(remaining)

env.close()



# import time
# import numpy as np
# import mujoco
# import mujoco.viewer

# from stable_baselines3 import SAC
# from rotary_pendulum_env import RotaryPendulumEnv


# # ==========================================
# # CONFIGURATION
# # ==========================================

# MODEL_PATH = "models/best/best_model_1"
# XML_PATH = "./stl/gimbal_pendulum_6_part.xml"

# TOTAL_EPISODES = 5

# DETERMINISTIC = True

# # Your environment settings
# PENDULUM_UPRIGHT = np.pi

# # Give the viewer time to display each simulation step
# REALTIME = True


# # ==========================================
# # LOAD ENVIRONMENT AND MODEL
# # ==========================================

# env = RotaryPendulumEnv(
#     xml_path=XML_PATH
# )

# model = SAC.load(
#     MODEL_PATH,
#     env=env,
#     device="auto"
# )

# print("SAC model loaded!")


# # ==========================================
# # MUJOCO VIEWER
# # ==========================================

# with mujoco.viewer.launch_passive(
#     env.model,
#     env.data
# ) as viewer:

#     episode_rewards = []

#     for episode in range(TOTAL_EPISODES):

#         obs, info = env.reset()

#         total_reward = 0.0
#         step_count = 0

#         terminated = False
#         truncated = False

#         print(f"\nStarting episode {episode + 1}")

#         while viewer.is_running() and not (
#             terminated or truncated
#         ):

#             start_time = time.time()

#             # ----------------------------------
#             # SAC POLICY
#             # ----------------------------------

#             action, _ = model.predict(
#                 obs,
#                 deterministic=DETERMINISTIC
#             )

#             # ----------------------------------
#             # STEP ENVIRONMENT
#             # ----------------------------------

#             obs, reward, terminated, truncated, info = env.step(
#                 action
#             )

#             total_reward += float(reward)
#             step_count += 1

#             # ----------------------------------
#             # UPDATE MUJOCO VIEWER
#             # ----------------------------------

#             viewer.sync()

#             # ----------------------------------
#             # REAL-TIME PACING
#             # ----------------------------------

#             if REALTIME:
#                 elapsed = time.time() - start_time
#                 remaining = 0.002 * 10 - elapsed

#                 if remaining > 0:
#                     time.sleep(remaining)

#             # ----------------------------------
#             # PRINT STATUS
#             # ----------------------------------

#             if step_count % 50 == 0:

#                 print(
#                     f"Episode: {episode + 1} | "
#                     f"Step: {step_count} | "
#                     f"Reward: {total_reward:.2f} | "
#                     f"Action: {np.asarray(action).ravel()}"
#                 )

#         episode_rewards.append(total_reward)

#         print(
#             f"Episode {episode + 1} finished | "
#             f"Reward: {total_reward:.2f} | "
#             f"Steps: {step_count}"
#         )

#         if not viewer.is_running():
#             break

#     print("\n========== EVALUATION ==========")

#     if episode_rewards:
#         print("Average reward:", np.mean(episode_rewards))
#         print("Best reward:", np.max(episode_rewards))

# env.close()



# import time

# from stable_baselines3 import SAC

# from rotary_pendulum_env import RotaryPendulumEnv


# env = RotaryPendulumEnv(
#     xml_path="./stl/gimbal_pendulum_5_part.xml",
#     render_mode="human"
# )

# model = SAC.load(
#     "models/best/best_model_2",
#     env=env
# )

# obs, info = env.reset()

# episode = 1

# try:

#     while True:

#         action, _ = model.predict(
#             obs,
#             deterministic=True
#         )

#         obs, reward, terminated, truncated, info = (
#             env.step(action)
#         )

#         print(
#             f"Episode: {episode} | "
#             f"Arm: {info['arm_deg']:.2f} | "
#             f"Pendulum: {info['pendulum_deg']:.2f} | "
#             f"Torque: {info['torque']:.4f} | "
#             f"Upright: {info['upright_score']:.3f}"
#         )

#         if terminated or truncated:

#             print("Episode finished:", episode)

#             obs, info = env.reset()

#             episode += 1

#         time.sleep(0.005)

# except KeyboardInterrupt:

#     print("Evaluation stopped")

# finally:

#     env.close()
