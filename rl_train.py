
import os

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback
)

from rotary_pendulum_env import RotaryPendulumEnv


# ====================================
# Directories
# ====================================

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("models/best", exist_ok=True)


# ====================================
# Training environment
# ====================================

train_env = RotaryPendulumEnv(
    xml_path="./stl/gimbal_pendulum_6_part.xml"
)

train_env = Monitor(
    train_env,
    filename="logs/train"
)


# ====================================
# Evaluation environment
# ====================================

eval_env = RotaryPendulumEnv(
    xml_path="./stl/gimbal_pendulum_6_part.xml"
)

eval_env = Monitor(
    eval_env,
    filename="logs/evaluation"
)


# ====================================
# Checkpoint callback
# ====================================

checkpoint_callback = CheckpointCallback(
    save_freq=25000,
    save_path="models/",
    name_prefix="sac_pendulum"
)


# ====================================
# Evaluation callback
# ====================================

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="models/best/",
    log_path="logs/evaluation/",
    eval_freq=10000,
    n_eval_episodes=10,
    deterministic=True
)


# ====================================
# SAC algorithm
# ====================================

model = SAC(
    policy="MlpPolicy",

    env=train_env,

    learning_rate=3e-4,

    buffer_size=500000,

    learning_starts=10000,

    batch_size=256,

    tau=0.005,

    gamma=0.99,

    train_freq=1,

    gradient_steps=1,

    ent_coef="auto",

    policy_kwargs={
        "net_arch": [256, 256]
    },

    tensorboard_log="logs/tensorboard/",

    verbose=1,

    device="auto"
)


# ====================================
# Start training
# ====================================

TOTAL_TIMESTEPS = 500000

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,

    callback=[
        checkpoint_callback,
        eval_callback
    ],

    log_interval=10,

    progress_bar=True
)


# ====================================
# Save final model
# ====================================

model.save(
    "models/sac_rotary_pendulum_final"
)

print("\nTraining completed!")

train_env.close()
eval_env.close()
