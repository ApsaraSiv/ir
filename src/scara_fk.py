"""
scara_fk.py  --  Task 1.B: Forward kinematics for the Epson SCARA arm.

This is a plain Python script (NOT a Webots controller). It takes the three
active joint values of the SCARA and returns the x, y, z position of the TCP
(the end of the vertical shaft), in the robot's own base frame.

Active joints (input vector, in this order):
    q1 = base_arm_motor      (radians)  base rotation
    q2 = arm_motor           (radians)  second arm rotation (the "elbow")
    q4 = shaft_linear_motor  (metres)   vertical shaft, 0 = fully up, -0.2 = fully down
The shaft_rotation_motor (q3) only spins the tool, so it does not change the
TCP position and is NOT part of the input.

FK equation (from the coursework "Robot specifications" page):
    p = [0.060, 0, 0.220] + Rz(q1) * ( [0.310, 0.005, -0.004]
                                       + Rz(q2) * [0.2545, -0.005, q4 - 0.034] )

AI-assisted: initial draft generated with Claude (Anthropic). Reviewed,
tested and understood by the group before use.
"""

import numpy as np
import sys

# ---------------------------------------------------------------------------
# Joint limits (from the spec table), order = [q1, q2, q4]
# ---------------------------------------------------------------------------
Q_MIN = np.array([-0.73, -0.83, -0.20])
Q_MAX = np.array([0.73, 0.83, 0.00])

# ---------------------------------------------------------------------------
# Fixed link offsets (metres), from the spec table
# ---------------------------------------------------------------------------
BASE_TO_J1 = np.array([0.060, 0.000, 0.220])   # top-level ScaraT6 frame -> joint 1
J1_TO_J2 = np.array([0.310, 0.005, -0.004])    # joint 1 -> joint 2
J2_TO_TCP_XY = np.array([0.2545, -0.005])      # joint 2 -> TCP, x and y parts
TCP_Z_OFFSET = -0.034                          # joint 2 -> TCP, z = q4 - 0.034


def rot_z(angle):
    """3x3 rotation matrix about the z axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def scara_fk(q):
    """
    Forward kinematics for ONE joint configuration.
    q: [q1, q2, q4]  ->  returns np.array([x, y, z]) in metres.
    """
    q1, q2, q4 = q
    j2_to_tcp = np.array([J2_TO_TCP_XY[0], J2_TO_TCP_XY[1], q4 + TCP_Z_OFFSET])
    # Inner bracket first: the TCP seen from joint 1, then rotate by q1
    return BASE_TO_J1 + rot_z(q1) @ (J1_TO_J2 + rot_z(q2) @ j2_to_tcp)


def scara_fk_batch(Q):
    """
    Same maths as scara_fk, but for many configurations at once (fast,
    used for dataset generation).
    Q: array of shape (N, 3) with columns [q1, q2, q4]  ->  (N, 3) of [x, y, z].
    Uses Rz(q1) * Rz(q2) = Rz(q1 + q2).
    """
    Q = np.asarray(Q, dtype=float)
    q1, q2, q4 = Q[:, 0], Q[:, 1], Q[:, 2]
    c1, s1 = np.cos(q1), np.sin(q1)
    c12, s12 = np.cos(q1 + q2), np.sin(q1 + q2)
    ax, ay, az = J1_TO_J2
    bx, by = J2_TO_TCP_XY

    x = BASE_TO_J1[0] + (ax * c1 - ay * s1) + (bx * c12 - by * s12)
    y = BASE_TO_J1[1] + (ax * s1 + ay * c1) + (bx * s12 + by * c12)
    z = BASE_TO_J1[2] + az + q4 + TCP_Z_OFFSET
    return np.column_stack([x, y, z])


# ---------------------------------------------------------------------------
# Normalisation (coursework formulas). Shared with the network code later.
# ---------------------------------------------------------------------------
def normalise(q, q_min=Q_MIN, q_max=Q_MAX):
    """Real joint values -> [-1, 1]:  q_norm = 2 (q - q_min) / (q_max - q_min) - 1"""
    return 2.0 * (np.asarray(q) - q_min) / (q_max - q_min) - 1.0


def denormalise(q_norm, q_min=Q_MIN, q_max=Q_MAX):
    """[-1, 1] -> real joint values:  q = q_min + (q_norm + 1) / 2 * (q_max - q_min)"""
    return q_min + (np.asarray(q_norm) + 1.0) / 2.0 * (q_max - q_min)


# ---------------------------------------------------------------------------
# Takes the joint values as arguments and prints TCP
# Self-test: run  `python src/scara_fk.py` to check math if no args passed
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) == 4:
        # Parse arguments passed from the terminal
        user_q = [float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])]
        print(f"Calculating FK for joints: {user_q}")
        print("TCP Position:", np.round(scara_fk(user_q), 4))
    else:
        print("Usage: python3 scara_fk.py <q1> <q2> <q4>")
        print("Example: python3 scara_fk.py 0.1 -0.2 -0.05")
        
        # Arm straight out, shaft fully up: expect x = 0.06+0.31+0.2545 = 0.6245,
        # y = 0.005 - 0.005 = 0, z = 0.22 - 0.004 - 0.034 = 0.182
        print("FK at q = [0, 0, 0]       :", np.round(scara_fk([0, 0, 0]), 4),
            " (expected [0.6245 0. 0.182])")
        print("FK at q = [0, 0, -0.2]    :", np.round(scara_fk([0, 0, -0.2]), 4),
            " (shaft down: z should drop by 0.2)")
        print("FK at q = [0.5, 0.5, -0.1]:", np.round(scara_fk([0.5, 0.5, -0.1]), 4))

        # Check the fast batch version agrees with the single version
        rng = np.random.default_rng(0)
        Q = rng.uniform(Q_MIN, Q_MAX, size=(1000, 3))
        single = np.array([scara_fk(q) for q in Q])
        print("Max diff single vs batch  :", np.max(np.abs(single - scara_fk_batch(Q))))

        # Check normalise/denormalise round-trip
        print("Normalise round-trip error:", np.max(np.abs(denormalise(normalise(Q)) - Q)))
