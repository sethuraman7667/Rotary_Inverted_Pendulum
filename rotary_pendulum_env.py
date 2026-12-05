
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np


class RotaryPendulumEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        xml_path="./stl/gimbal_pendulum_6_part.xml",
        render_mode=None
    ):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.viewer = None

        # Joint and actuator IDs
        self.arm_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT,
            "motor_revolute"
        )

        self.pend_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT,
            "pendulum_revolute"
        )

        self.actuator_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
            "motor_torque"
        )

        if min(self.arm_id, self.pend_id,
               self.actuator_id) < 0:
            raise ValueError("Required joint or actuator missing")

        if self.model.actuator_trnid[
            self.actuator_id, 0
        ] != self.arm_id:
            raise ValueError("Actuator must control motor_revolute")

        self.arm_q = self.model.jnt_qposadr[self.arm_id]
        self.arm_v = self.model.jnt_dofadr[self.arm_id]

        self.pend_q = self.model.jnt_qposadr[self.pend_id]
        self.pend_v = self.model.jnt_dofadr[self.pend_id]

        # Physical configuration
        self.arm_limit = np.deg2rad(60.0)
        self.max_torque = 0.05

        self.upright_angle = 0

        # Timing
        self.frame_skip = 10
        self.dt = self.model.opt.timestep * self.frame_skip

        self.max_episode_steps = 1000
        self.step_count = 0

        # Small disturbance during each episode
        self.disturbance_step = None
        self.disturbance_velocity = 0.0

        # Action: normalized motor torque
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        # Observation: 6 values
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(6,),
            dtype=np.float32
        )

        ctrl_range = self.model.actuator_ctrlrange[
            self.actuator_id
        ]

        if (
            ctrl_range[0] > -self.max_torque
            or ctrl_range[1] < self.max_torque
        ):
            raise ValueError("XML actuator torque range is insufficient")

        print("Rotary inverted pendulum environment initialized")
        print("Upright target: 180 degrees")
        print("Arm range: +/-60 degrees")
        print("Torque range: +/-0.05 Nm")
        print("Control frequency:", 1.0 / self.dt)

    # ------------------------------------
    # Observation
    # ------------------------------------

    def get_observation(self):

        arm = self.data.qpos[self.arm_q]
        pend = self.data.qpos[self.pend_q]

        arm_vel = self.data.qvel[self.arm_v]
        pend_vel = self.data.qvel[self.pend_v]

        return np.array([
            np.sin(pend),
            np.cos(pend),
            pend_vel / 20.0,

            np.sin(arm),
            np.cos(arm),
            arm_vel / 15.0

        ], dtype=np.float32)

    # ------------------------------------
    # Step
    # ------------------------------------

    def step(self, action):

        action = np.clip(
            action,
            self.action_space.low,
            self.action_space.high
        )

        torque = float(action[0]) * self.max_torque

        # Apply one small random disturbance
        # after the pendulum has started balancing.
        if self.step_count == self.disturbance_step:

            self.data.qvel[self.pend_v] += (
                self.disturbance_velocity
            )

        self.data.ctrl[self.actuator_id] = torque

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        arm = self.data.qpos[self.arm_q]
        pend = self.data.qpos[self.pend_q]

        arm_vel = self.data.qvel[self.arm_v]
        pend_vel = self.data.qvel[self.pend_v]

        # Upright angular error
        angle_error = np.arctan2(
            np.sin(pend - self.upright_angle),
            np.cos(pend - self.upright_angle)
        )

        upright_score = (
            1.0 + np.cos(angle_error)
        ) / 2.0

        # Reward
        reward = (
            4.0 * upright_score

            - 0.01 * (arm / self.arm_limit) ** 2

            - 0.05 * (pend_vel / 5.0) ** 2

            - 0.02 * (arm_vel / 5.0) ** 2

            - 0.02 * float(action[0] ** 2)
        )

        # Stable upright bonus
        if (
            abs(angle_error) < np.deg2rad(5)
            and abs(pend_vel) < 1.0
            and abs(arm_vel) < 1.0
        ):
            reward += 2.0

        # Failure conditions
        arm_limit_reached = (
            abs(arm) >= self.arm_limit - np.deg2rad(0.5)
        )

        pendulum_fallen = (
            abs(angle_error) >= np.deg2rad(45)
        )

        terminated = (
            arm_limit_reached or pendulum_fallen
        )

        if terminated:
            reward -= 10.0

        truncated = (
            self.step_count >= self.max_episode_steps
        )

        info = {
            "arm_deg": np.rad2deg(arm),
            "pendulum_deg": np.rad2deg(pend),
            "angle_error_deg": np.rad2deg(angle_error),
            "arm_velocity": arm_vel,
            "pendulum_velocity": pend_vel,
            "torque": torque,
            "upright_score": upright_score,
            "disturbance": self.disturbance_velocity
        }

        if self.render_mode == "human":
            self.render()

        return (
            self.get_observation(),
            float(reward),
            terminated,
            truncated,
            info
        )

    # ------------------------------------
    # Reset
    # ------------------------------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        # EXACT UPRIGHT INITIAL POSITION
        self.data.qpos[self.pend_q] = self.upright_angle

        # Motor arm at center
        self.data.qpos[self.arm_q] = 0.0

        # Initially stationary
        self.data.qvel[self.pend_v] = 0.0
        self.data.qvel[self.arm_v] = 0.0

        self.data.ctrl[self.actuator_id] = 0.0

        # One random small disturbance per episode.
        self.disturbance_step = int(
            self.np_random.integers(25, 100)
        )

        self.disturbance_velocity = (
            float(self.np_random.choice([-1.0, 1.0])
                  * self.np_random.uniform(0.05, 0.10))
        )

        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0

        return self.get_observation(), {}

    # ------------------------------------
    # Render
    # ------------------------------------

    def render(self):

        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(
                self.model,
                self.data
            )

        self.viewer.sync()

    # ------------------------------------
    # Close
    # ------------------------------------

    def close(self):

        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
