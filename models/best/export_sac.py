import sys
import numpy as np
import torch.nn as nn

from stable_baselines3 import SAC

# Usage: python export_sac.py [path/to/model.zip]
MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "best_model_1.zip"
OUTPUT_PATH = "policy_weights.h"

OBS_DIM = 6   # [sin(pend), cos(pend), pend_vel/20, sin(arm), cos(arm), arm_vel/15]
ACT_DIM = 1

model = SAC.load(MODEL_PATH, device="cpu")

print("Loaded:", MODEL_PATH)
print("Observation space:", model.observation_space.shape)
print("Action space:", model.action_space.shape)

assert model.observation_space.shape == (OBS_DIM,), "Unexpected observation size"
assert model.action_space.shape == (ACT_DIM,)
assert np.allclose(model.action_space.low, [-1.0])
assert np.allclose(model.action_space.high, [1.0])

actor = model.policy.actor

assert model.policy.activation_fn == nn.ReLU, "Exporter expects ReLU"

# Hidden layers + output (mean) layer. Deterministic SAC action = tanh(mu(...)).
layers = [m for m in actor.latent_pi.modules() if isinstance(m, nn.Linear)]
layers.append(actor.mu)

dims = [layers[0].in_features]
for layer in layers:
    assert layer.in_features == dims[-1]
    dims.append(layer.out_features)

assert dims[0] == OBS_DIM
assert dims[-1] == ACT_DIM

W = [l.weight.detach().cpu().numpy().astype(np.float32) for l in layers]
B = [l.bias.detach().cpu().numpy().astype(np.float32) for l in layers]


def numpy_policy(obs):
    x = np.asarray(obs, dtype=np.float32)
    for i in range(len(W)):
        x = W[i] @ x + B[i]
        if i < len(W) - 1:
            x = np.maximum(x, 0.0)
    return np.tanh(x)


# Verify the numpy re-implementation against SB3 before writing anything
rng = np.random.default_rng(0)
for _ in range(50):
    o = rng.uniform(-1, 1, OBS_DIM).astype(np.float32)
    ref, _ = model.predict(o, deterministic=True)
    assert np.allclose(ref, numpy_policy(o), atol=1e-4), "Export mismatch"
print("numpy re-implementation matches SB3 policy")


def array_text(values):
    return ", ".join(f"{float(v):.9g}f" for v in values)


with open(OUTPUT_PATH, "w") as f:
    f.write("#pragma once\n\n")
    f.write(f"static const int POLICY_NUM_LAYERS = {len(layers)};\n")
    f.write(f"static const int POLICY_MAX_NEURONS = {max(dims)};\n")
    f.write("static const int POLICY_DIMS[] = {" + ", ".join(map(str, dims)) + "};\n\n")

    for i in range(len(layers)):
        f.write(f"static const float WEIGHTS{i}[] = {{\n{array_text(W[i].flatten())}\n}};\n")
        f.write(f"static const float BIASES{i}[] = {{\n{array_text(B[i].flatten())}\n}};\n\n")

    f.write("static const float* const POLICY_W[] = {"
            + ", ".join(f"WEIGHTS{i}" for i in range(len(layers))) + "};\n")
    f.write("static const float* const POLICY_B[] = {"
            + ", ".join(f"BIASES{i}" for i in range(len(layers))) + "};\n")

print("Export complete:", OUTPUT_PATH)
print("Network dimensions:", dims)

# Reference vectors: paste the same obs into the ESP32 and compare the action
test_obs = np.array([
    [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],         # perfectly upright, still
    [0.05, 0.99875, 0.02, 0.0, 1.0, 0.0],   # ~3 deg pendulum tilt
    [-0.05, 0.99875, -0.02, 0.0, 1.0, 0.0],
    [0.05, 0.99875, 0.02, 0.1, 0.995, 0.05],
], dtype=np.float32)

print("\nReference actions (check these on the ESP32):")
for o in test_obs:
    a, _ = model.predict(o, deterministic=True)
    print("obs", o.tolist(), "-> action", float(a[0]))