"""
Forward kinematics for the Niryo Ned arm.
Takes 3 active joint values and returns the x, y, z position of the TCP in the robot's own base frame.

Active joints, all in radians:
    q1 = joint_1   waist/base yaw
    q2 = joint_2   shoulder pitch
    q3 = joint_3   elbow pitch
Wrist joints (joint_4, joint_5, joint_6) dont change the TCP position and is NOT part of the input.

Geometry (from "Robot specifications" page):
    - The shoulder sits directly on the waist's rotation axis, at height
      h = 0.1715 m (= 0.1065 base->joint1 + 0.0650 joint1->joint2).
    - This is a 2-link planar arm (shoulder + elbow) living inside a
      vertical plane. Waist rotation (q1) then spins that whole plane
      around. Unlike the usual convention, q1 = 0 points along +y, not +x.
    - Shoulder->elbow vector at q2=0:  (A, B) = (0.2210, 0.0120)
    - Elbow->TCP vector at q3=0:       (U, V) = (0.03185, 0.23000)
    - joint_3 is measured relative to the upper arm, so the forearm's
      absolute angle in the plane is (q2 + q3), not q3 alone.

"""

import numpy as np
import sys

# Joint limits (from the spec table), order = [q1, q2, q3]
Q_MIN = np.array([-2.8, -0.8, -1.5])
Q_MAX = np.array([2.8, 0.8, 1.3])

# Fixed geometry (metres)
H = 0.1715                       # base frame to shoulder height
A, B = 0.2210, 0.0120             # shoulder - elbow vector at q2 = 0
U, V = 0.03185, 0.23000           # elbow - TCP vector at q3 = 0


def ned_fk(q):
    """
    Fk for 1 joint configuration.
    q: [q1, q2, q3] -- returns np.array([x, y, z]) in metres.
    """
    q1, q2, q3 = q
    q2, q3 = -q2, -q3 

    elbow_r = B * np.cos(q2) - A * np.sin(q2)
    elbow_up = B * np.sin(q2) + A * np.cos(q2)

    tcp_r = elbow_r + V * np.cos(q2 + q3) - U * np.sin(q2 + q3)
    tcp_up = H + elbow_up + V * np.sin(q2 + q3) + U * np.cos(q2 + q3)

    x = -tcp_r * np.sin(q1)
    y = tcp_r * np.cos(q1)
    z = tcp_up
    return np.array([x, y, z])


def ned_fk_batch(Q):
    """
    Fk for many joint configurations at once; used for dataset generation
    Q: array of shape (N, 3) with columns [q1, q2, q3]  ->  (N, 3) of [x, y, z].
    """
    Q = np.asarray(Q, dtype=float)
    q1, q2, q3 = Q[:, 0], Q[:, 1], Q[:, 2]
    q2, q3 = -q2, -q3 

    elbow_r = B * np.cos(q2) - A * np.sin(q2)
    elbow_up = B * np.sin(q2) + A * np.cos(q2)

    tcp_r = elbow_r + V * np.cos(q2 + q3) - U * np.sin(q2 + q3)
    tcp_up = H + elbow_up + V * np.sin(q2 + q3) + U * np.cos(q2 + q3)

    x = -tcp_r * np.sin(q1)
    y = tcp_r * np.cos(q1)
    z = tcp_up
    return np.column_stack([x, y, z])


# Normalisation
def normalise(q, q_min=Q_MIN, q_max=Q_MAX):
    """Real joint values -> [-1, 1]:  q_norm = 2 (q - q_min) / (q_max - q_min) - 1"""
    return 2.0 * (np.asarray(q) - q_min) / (q_max - q_min) - 1.0


def denormalise(q_norm, q_min=Q_MIN, q_max=Q_MAX):
    """[-1, 1] -> real joint values:  q = q_min + (q_norm + 1) / 2 * (q_max - q_min)"""
    return q_min + (np.asarray(q_norm) + 1.0) / 2.0 * (q_max - q_min)


# Takes the joint values as arguments and prints TCP
# Self-test: run  `python src/ned_fk.py` to check math if no args passed
if __name__ == "__main__":
    if len(sys.argv) == 4:
        try:
            user_q = [float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])]
            print(f"Calculating FK for joints {user_q}:")
            print(np.round(ned_fk(user_q), 4))
        except ValueError:
            print("Error: Please provide valid numbers for the joint values.")
            
    else:
        # Otherwise, run your original self-test suite
        print("Running self-test suite...\n")
        print("FK at q = [0, 0, 0]       :", np.round(ned_fk([0, 0, 0]), 4),
            " (expected [0. 0.25285 0.4135], arm pointing along +y)")
        print("FK at q = [1.5708, 0, 0]  :", np.round(ned_fk([np.pi / 2, 0, 0]), 4),
            " (quarter turn: should now point along +x instead of +y)")

        # Check the fast batch version agrees with the single version
        rng = np.random.default_rng(0)
        Q = rng.uniform(Q_MIN, Q_MAX, size=(1000, 3))
        single = np.array([ned_fk(q) for q in Q])
        print("Max diff single vs batch  :", np.max(np.abs(single - ned_fk_batch(Q))))

        # Check normalise/denormalise round-trip
        print("Normalise round-trip error:", np.max(np.abs(denormalise(normalise(Q)) - Q)))