# Rotary Inverted Pendulum

A reinforcement-learning project for balancing a rotary inverted pendulum using MuJoCo and Stable-Baselines3.

The project includes a Gymnasium-compatible simulation environment, SAC-based training, MuJoCo visualization, STL mechanical parts, exported C policy weights, and ESP32 firmware for real-hardware deployment.

## Features

- Custom Gymnasium environment built with MuJoCo
- Soft Actor-Critic (SAC) reinforcement-learning policy
- Pendulum disturbance simulation
- Continuous real-time visualization
- Keyboard-controlled external disturbances
- Pre-trained model and exported C policy weights
- STL parts and MuJoCo XML descriptions
- Editable FreeCAD mechanical design source files
- ESP32 deployment with SimpleFOC and AS5600 encoder feedback

## Mechanical Design

FreeCAD source designs (`.FCStd`) for the pendulum's mechanical components and assembly are in [`asset/stl/mechanical_design/`](asset/stl/mechanical_design/). Corresponding STL parts used by the simulation are in [`asset/stl/`](asset/stl/).

## Project Video

Watch the rotary inverted pendulum project video on [YouTube](https://www.youtube.com/watch?v=QTwDfdXz9zo).

## Components Used

- Gimbal BLDC Motor - 1
- Simple FOC - 1
- AS5600 Magnetic Encoder - 1
- ESP32 Devkit
- 12V Power supply

## Repository Structure

```text
asset/stl/                               # Mechanical components and MuJoCo model
  mechanical_design/                     # Editable FreeCAD source files (.FCStd)
  gimbal_pendulum_6_part.xml             # MuJoCo simulation model
models/                                  # Trained and exported models
  models/best/
    best_model_1.zip                     # Pre-trained SAC model
    policy_weights.h                     # Exported C policy weights
  export_sac.py                          # Policy export utility
model_evaluate.py                        # Real-time model evaluation
rotary_pendulum_env.py                   # Gymnasium/MuJoCo environment
rl_train.py                              # SAC training script
xml_movement_test.py                     # Motor movement test
esp_32_ino/
  esp32_sac_pendulum.ino                 # ESP32 control sketch
  policy_inference.h                     # Embedded policy inference
  policy_weights.h                       # ESP32 policy weights
p2.bmp                                   # Reference image
LICENSE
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

For ESP32 hardware deployment:

- Arduino IDE or Arduino CLI
- ESP32 board support package
- Arduino libraries:
  - `SimpleFOC`
  - `AS5600` support provided through `SimpleFOC`
  - `Wire` (included with Arduino ESP32)

## Environment

The environment uses:

- **Arm joint:** `motor_revolute`
- **Pendulum joint:** `pendulum_revolute`
- **Motor actuator:** `motor_torque`
- **Maximum torque:** ±0.05 Nm
- **Arm limit:** ±60°
- **Maximum episode:** 1000 steps
- **Control interval:** determined by MuJoCo timestep × frame skip
- **Observation size:** 3 values
- **Action size:** 1 continuous torque value

### Observation

The observation contains:

- Pendulum sine and cosine
- Pendulum angular velocity
- Arm sine and cosine
- Arm angular velocity

## Reward

The reward encourages:

- Keeping the pendulum upright
- Minimizing arm displacement
- Minimizing angular velocities
- Minimizing motor effort
- Maintaining low pendulum velocity near the upright position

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
- Learning rate: `3 × 10^-4`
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

The generated `policy_weights.h` can be deployed on an embedded system or microcontroller.

## ESP32 Hardware Deployment

The `esp_32_ino/` folder contains firmware that runs the exported SAC policy on an ESP32 with SimpleFOC.

### Firmware Files

- `esp32_sac_pendulum.ino` — hardware setup, FOC control, calibration, serial commands, and control loop
- `policy_inference.h` — forward-pass implementation for the exported policy
- `policy_weights.h` — embedded SAC network weights

### Hardware Connection

The current firmware uses:

| Function | ESP32 Pin |
|---|---:|
| BLDC IN1 | GPIO 25 |
| BLDC IN2 | GPIO 26 |
| BLDC IN3 | GPIO 27 |
| BLDC enable | GPIO 14 |
| Motor AS5600 SDA | GPIO 21 |
| Motor AS5600 SCL | GPIO 22 |
| Pendulum AS5600 SDA | GPIO 18 |
| Pendulum AS5600 SCL | GPIO 19 |
| AS5600 VCC (both sensors) | 3V3 |
| AS5600 GND (both sensors) | GND |

#### Wiring Diagram

The diagram shows the ESP32 logic/control connections, the two separate I²C encoder buses, and the motor-driver power and phase wiring. `M1`, `M2`, and `M3` are the FOC driver's motor outputs; connect them to the three motor wires respectively.

```mermaid
flowchart LR
    PSU["Power supply"]
    ESP["ESP32"]
    FOC["SimpleFOC / BLDC driver"]
    MOTOR["BLDC motor"]
    ENC_M["Motor AS5600"]
    ENC_P["Pendulum AS5600"]

    PSU -- "+" --> FOC_PLUS["FOC +"]
    PSU -- "−" --> FOC_MINUS["FOC −"]
    FOC_PLUS --- FOC
    FOC_MINUS --- FOC

    ESP -- "GPIO 25 → IN1" --> FOC
    ESP -- "GPIO 26 → IN2" --> FOC
    ESP -- "GPIO 27 → IN3" --> FOC
    ESP -- "GPIO 14 → enable" --> FOC

    FOC -- "M1 → motor wire 1" --> MOTOR
    FOC -- "M2 → motor wire 2" --> MOTOR
    FOC -- "M3 → motor wire 3" --> MOTOR

    ESP -- "GPIO 21 (SDA)" --> ENC_M
    ESP -- "GPIO 22 (SCL)" --> ENC_M
    ESP -- "GPIO 18 (SDA)" --> ENC_P
    ESP -- "GPIO 19 (SCL)" --> ENC_P

    ESP -- "3V3 → VCC (both encoders)" --> ENC_M
    ESP -- "3V3 → VCC" --> ENC_P
    ESP -- "GND (common)" --> ENC_M
    ESP -- "GND (common)" --> ENC_P
    PSU -. "Common ground with ESP32 and driver" .- ESP
```

Connect the AS5600 sensors and ESP32 using 3.3V logic and matching grounds. Connect the FOC driver's `+` and `−` terminals to the positive and negative power-supply terminals, and connect FOC outputs `M1`, `M2`, and `M3` to motor wires 1, 2, and 3. Ensure the power-supply, motor-driver, and ESP32 grounds share a common ground. Verify the driver and sensor pin labels against their board documentation before powering the system.

### Motor and Encoder Configuration

Before energizing the motor, measure the motor pole-pair count and phase resistance. Update these placeholder values in `esp32_sac_pendulum.ino`:

```cpp
#define MOTOR_POLE_PAIRS       7
#define PHASE_RESISTANCE_OHM   10.0f
#define MOTOR_KV 140.0f
```

Set `ENCODER_SIGN = -1.0f` if the encoder angle direction is opposite to the MuJoCo convention.

### Firmware Behavior

The firmware:

- Initializes the AS5600 encoder over I2C
- Aligns and initializes the BLDC motor using SimpleFOC
- Uses torque control with an estimated-current limit
- Runs the SAC policy every 50 ms
- Converts the policy action into an estimated q-axis current
- Starts with conservative torque and current limits
- Stops the motor if calibration or serial commands are not issued

The state input to the policy is:

```cpp
float obs[3] = {
    cosf(theta),
    sinf(theta),
    ENCODER_SIGN * motor.shaft_velocity
};
```

Here, `theta` is the pendulum angle relative to the calibrated upright position.

### Arduino Setup and Safety

1. Open `esp_32_ino/esp32_sac_pendulum.ino` in Arduino IDE.
2. Install ESP32 board support and the `SimpleFOC` library.
3. Verify the motor pins, encoder pins, pole pairs, resistance, KV, and supply voltage.
4. Connect the ESP32, motor driver, encoder, and 12V supply with the motor mechanically secured.
5. Upload the sketch and open Serial Monitor at 115200 baud.
6. Hold the pendulum upright and send `U` to capture the upright reference.
7. Send `S` to arm the policy.
8. Send `X` immediately to stop the motor.

Important safety notes:

- Start without the pendulum and verify FOC direction before full testing.
- Keep a hardware emergency stop available.
- Do not run with the pole-pair count or phase resistance left as unverified placeholders.
- The firmware has a startup torque limit of `0.005 Nm` and a startup current limit of `0.10 A`.
- `MOTOR_POLE_PAIRS`, `PHASE_RESISTANCE_OHM`, encoder sign, and wiring must be validated for the physical motor.

## License

This project is licensed under the [MIT License](LICENSE).
