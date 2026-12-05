
import mujoco
import mujoco.viewer
import numpy as np
import time

model = mujoco.MjModel.from_xml_path(
    "./stl/gimbal_pendulum_6_part.xml"
)

data = mujoco.MjData(model)

arm_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "motor_revolute"
)

pend_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "pendulum_revolute"
)

actuator_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR,
    "motor_torque"
)

arm_q = model.jnt_qposadr[arm_id]
pend_q = model.jnt_qposadr[pend_id]

print("Motor joint:", arm_id)
print("Pendulum joint:", pend_id)
print("Actuator:", actuator_id)

# Initial position
data.qpos[arm_q] = 0.0
data.qpos[pend_q] = -180.0

mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(
    model, data
) as viewer:

    start = time.time()

    while viewer.is_running():

        t = time.time() - start

        # Apply oscillating motor torque
        data.ctrl[actuator_id] = (
            0.05 * np.sin(2.0 * t)
        )

        mujoco.mj_step(model, data)

        viewer.sync()

        print(
            f"\rArm: {np.rad2deg(data.qpos[arm_q]):6.2f}° | "
            f"Pendulum: {np.rad2deg(data.qpos[pend_q]):6.2f}°",
            end=""
        )

        time.sleep(0.002)
