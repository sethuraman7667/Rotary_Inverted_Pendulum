A reinforcement-learning project for balancing a rotary inverted pendulum using MuJoCo and Stable-Baselines3.

The project includes a Gymnasium-compatible simulation environment, SAC-based training, MuJoCo visualization, STL mechanical parts, and a pre-trained SAC policy.

## Features

- Custom Gymnasium environment built with MuJoCo
- Soft Actor-Critic (SAC) reinforcement-learning policy
- Pendulum disturbance simulation
- Continuous real-time visualization
- Keyboard-controlled external disturbances
- Pre-trained model and exported C policy weights
- STL parts and MuJoCo XML descriptions


## Components Used

- Gimbal BLDC Motor - 1
- Simple FOC - 2
- AS5600 Magnetic Encoder - 2
- ESP 32 Devkit
- 12V Power supply

## Repository Structure

```text
.
├── asset/stl/
│   ├── *.stl                         # Mechanical components
│   └── gimbal_pendulum_6_part.xml    # MuJoCo simulation model
├── models/
│   └── best/
│       ├── best_model_1.zip          # Pre-trained SAC model
│       ├── policy_weights.h          # Exported C policy weights
│       └── export_sac.py             # Policy export utility
├── model_evaluate.py                 # Real-time model evaluation
├── rotary_pendulum_env.py            # Gymnasium/MuJoCo environment
├── rl_train.py                       # SAC training script
├── xml_movement_test.py              # Motor movement test
├── p2.bmp                            # Reference image
└── LICENSE
```

## Requirements

- Python 3.9 or later
- Python packages:
  - `gymnasium`
  - `mujoco`
  - `stable-baselines3`
  - `numpy`
  - `torch`
  - `tensorboard`
  - `tqdm`
  - `rich`

Install dependencies:

```bash
pip install gymnasium mujoco stable-baselines3 numpy torch tensorboard tqdm rich
```

## Environment

The environment uses:

- **Arm joint:** `motor_revolute`
- **Pendulum joint:** `pendulum_revolute`
- **Motor actuator:** `motor_torque`
- **Maximum torque:** `±0.05 Nm`
- **Arm limit:** `±60°`
- **Maximum episode:** 1000 steps
- **Control interval:** determined by MuJoCo timestep × frame skip
- **Observation size:** 6 values
- **Action size:** 1 continuous torque value

### Observation

The observation contains:

- Pendulum sine and cosine
- Pendulum angular velocity
- Arm sine and cosine
- Arm angular velocity

### Reward

The reward encourages:

- Keeping the pendulum upright
- Minimizing arm displacement
- Minimizing angular velocities
- Minimizing motor effort
- Maintaining a low pendulum velocity near the upright position

The episode terminates if:

- The arm reaches its angle limit
- The pendulum falls more than 45° from upright

## Training

Ensure the MuJoCo XML file is located in `asset/stl`, then run:

```bash
python rl_train.py
```

The training configuration uses:

- Algorithm: SAC
- Policy: `MlpPolicy`
- Network: two 256-unit hidden layers
- Learning rate: `3 × 10⁻⁴`
- Replay buffer: 500,000 transitions
- Learning starts: 10,000 steps
- Total training: 500,000 steps
- Entropy coefficient: automatic
- Discount factor: `γ = 0.99`

Training creates:

- `models/sac_rotary_pendulum_final.zip`
- Periodic checkpoints in `models/`
- The best model in `models/best/`
- Monitor logs in `logs/`
- TensorBoard logs in `logs/tensorboard/`

Monitor training with:

```bash
tensorboard --logdir logs/tensorboard
```

## Evaluation

Run the real-time MuJoCo viewer:

```bash
python model_evaluate.py
```

The evaluator continuously runs the saved policy and resets the environment after failure.

### Controls

Click the MuJoCo window to focus it, then use:

| Key | Action |
|---|---|
| `,` | Push pendulum counterclockwise |
| `.` | Push pendulum clockwise |
| `/` | Apply a random-direction push |

Automatic disturbances can be enabled in `model_evaluate.py`:

```python
AUTO_DISTURB = True
```

## XML Movement Test

Test the mechanical model and motor actuator independently:

```bash
python xml_movement_test.py
```

This script applies a sinusoidal torque and displays arm and pendulum angles in real time.

## Saving and Exporting Policies

A pre-trained model is available at:

```text
models/best/best_model_1.zip
```

To export the SAC actor policy to C-compatible weights, run:

```bash
python models/best/export_sac.py
```

The generated `policy_weights.h` file can be used for deployment on embedded systems or microcontrollers.

## License

This project is licensed under the [MIT License](LICENSE).
