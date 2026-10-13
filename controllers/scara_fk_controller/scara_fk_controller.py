F"""
scara_fk_controller.py  --  Task 1.A + 1.C Webots controller for the SCARA.

Task 1.A: takes joint values, commands the Webots motors, waits for the arm to
          settle, then reads the measured TCP position.
Task 1.C: compares that measured position with our FK (src/scara_fk.py) for a
          set of test configurations and reports the error.

IMPORTANT setup in Webots (see guide):
  * The SCARA robot node's "supervisor" field must be TRUE (so this controller
    can read node positions).
  * Set TCP_DEF below to the same node name the starter supervisor script uses
    to find the TCP. If the starter script finds the TCP differently, copy that
    method into get_tcp_world() below.

AI-assisted: initial draft generated with Claude (Anthropic). Reviewed,
tested and understood by the group before use.
"""

import os
import sys
import numpy as np
from controller import Supervisor

# Make src/ importable using a RELATIVE path (controllers/<name>/ -> project root)
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from scara_fk import scara_fk, Q_MIN, Q_MAX  # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MOTOR_NAMES = ["base_arm_motor", "arm_motor", "shaft_linear_motor"]  # q1, q2, q4
FIXED_MOTOR = "shaft_rotation_motor"   # ignored joint, held at 0
TCP_DEF = "TCP"            # <-- CHANGE THIS to match the starter supervisor script
N_RANDOM_TESTS = 50        # extra random configurations for Task 1.C
SETTLE_TOL = 1e-5          # joint change per step considered "not moving"
SETTLE_STEPS = 10          # how many still steps in a row = settled
TARGET_TOL = 5e-3          # joint must also be this close to its target
TIMEOUT_S = 20.0            # give up waiting after this many seconds

# ---------------------------------------------------------------------------
# Webots setup
# ---------------------------------------------------------------------------
robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

motors = [robot.getDevice(name) for name in MOTOR_NAMES]
sensors = []
for motor in motors:
    sensor = motor.getPositionSensor()
    sensor.enable(timestep)
    sensors.append(sensor)

robot.getDevice(FIXED_MOTOR).setPosition(0.0)

self_node = robot.getSelf()
tcp_node = robot.getFromDef(TCP_DEF)


def get_tcp_world():
    """Measured TCP position in WORLD coordinates (replace with starter method if needed)."""
    return np.array(tcp_node.getPosition())


def world_to_robot(p_world):
    """
    Webots reports world coordinates, but our FK is in the robot's base frame.
    Convert: p_robot = R^T (p_world - robot_position)
    """
    base_pos = np.array(self_node.getPosition())
    base_rot = np.array(self_node.getOrientation()).reshape(3, 3)
    return base_rot.T @ (p_world - base_pos)


def move_and_measure(q):
    """Task 1.A: command joints q = [q1, q2, q4], wait to settle, return measured TCP."""
    q = np.clip(np.asarray(q, dtype=float), Q_MIN, Q_MAX)
    for motor, value in zip(motors, q):
        motor.setPosition(float(value))

    previous, still_steps, elapsed = None, 0, 0.0
    while robot.step(timestep) != -1:
        elapsed += timestep / 1000.0
        current = np.array([s.getValue() for s in sensors])
        not_moving = previous is not None and np.max(np.abs(current - previous)) < SETTLE_TOL
        on_target = np.max(np.abs(current - q)) < TARGET_TOL
        still_steps = still_steps + 1 if (not_moving and on_target) else 0
        previous = current
        if still_steps >= SETTLE_STEPS:
            break
        if elapsed > TIMEOUT_S:
            print(f"  WARNING: arm did not settle within {TIMEOUT_S}s for q={q}")
            break

    return world_to_robot(get_tcp_world())


def main():
    if tcp_node is None:
        print(f"ERROR: no node with DEF '{TCP_DEF}' found. "
              "Check TCP_DEF against the starter supervisor script, and that the "
              "robot's 'supervisor' field is TRUE.")
        return

    # A few hand-picked configurations (easy to sanity check), then random ones
    test_configs = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -0.2],
        [0.5, 0.5, -0.1],
        [-0.5, 0.8, -0.05],
    ]
    rng = np.random.default_rng(123)
    test_configs += list(rng.uniform([Q_MIN[0], 0.0, Q_MIN[2]],
                                     [Q_MAX[0], Q_MAX[1], Q_MAX[2]],
                                     size=(N_RANDOM_TESTS, 3)))

    results = []
    for i, q in enumerate(test_configs):
        measured = move_and_measure(q)
        predicted = scara_fk(q)
        error = np.linalg.norm(measured - predicted)
        results.append([*q, *predicted, *measured, error])
        print(f"[{i:3d}] q={np.round(q, 3)}  FK={np.round(predicted, 4)}  "
              f"Webots={np.round(measured, 4)}  error={error * 1000:.2f} mm")

    results = np.array(results)
    errors = results[:, -1]
    print(f"\nTask 1.C  FK vs Webots over {len(errors)} configs: "
          f"mean = {errors.mean() * 1000:.3f} mm, std = {errors.std() * 1000:.3f} mm, "
          f"max = {errors.max() * 1000:.3f} mm")

    out_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    np.savetxt(os.path.join(out_dir, "scara_fk_validation.csv"), results, delimiter=",",
               header="q1,q2,q4,fk_x,fk_y,fk_z,webots_x,webots_y,webots_z,error_m",
               comments="", fmt="%.6f")
    print("Saved results/scara_fk_validation.csv")


main()
# Keep the controller alive after finishing so Webots doesn't complain
while robot.step(timestep) != -1:
    pass
