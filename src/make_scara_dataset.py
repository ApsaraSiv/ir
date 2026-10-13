"""
make_scara_dataset.py  --  Task 2: build the SCARA training / validation / test sets.

What it does:
  1. Samples random joint values inside the joint limits.
     Elbow-up only: arm_motor (q2) is restricted to POSITIVE values [0, 0.83],
     so every x, y, z has only one joint solution.
  2. Runs forward kinematics (scara_fk.py) to get x, y, z for every sample.
  3. Normalises the joint values to [-1, 1] using the FULL joint limits.
  4. Makes 3 NESTED dataset sizes (small within medium within large), each split ~80/20
     into training/validation. The split is decided per sample once, so the
     small train set is inside the medium train set, etc.
  5. Makes a separate test set of 500 samples that never appears in any
     training/validation set.

Output CSV columns:  q1_norm, q2_norm, q4_norm, x, y, z
Files are written to  <project>/data/

AI-assisted: initial draft generated with Claude (Anthropic). Reviewed,
tested and understood by the group before use.
"""

import os
import numpy as np

from scara_fk import scara_fk_batch, normalise, Q_MIN, Q_MAX

# ---------------------------------------------------------------------------
# Settings (agree these with your Ned teammate so both arms match!)
# ---------------------------------------------------------------------------
SEED = 42                                   # fixed seed -> reproducible datasets
SIZES = {"small": 1000, "medium": 5000, "large": 20000}   # before the 80/20 split
TEST_SIZE = 500
VAL_EVERY = 5                               # every 5th sample -> validation (= 20%)

# Relative paths only (no hard-coded paths, as required by the coursework)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
HEADER = "q1_norm,q2_norm,q4_norm,x,y,z"


def sample_joints(rng, n):
    """Uniform random joint values. q2 (elbow) restricted to positive values only."""
    q1 = rng.uniform(Q_MIN[0], Q_MAX[0], n)   # base_arm_motor   [-0.73, 0.73] rad
    q2 = rng.uniform(0.0, Q_MAX[1], n)        # arm_motor        [0, 0.83] rad  (elbow-up)
    q4 = rng.uniform(Q_MIN[2], Q_MAX[2], n)   # shaft_linear     [-0.2, 0.0] m
    return np.column_stack([q1, q2, q4])


def save(name, rows):
    path = os.path.join(DATA_DIR, name)
    np.savetxt(path, rows, delimiter=",", header=HEADER, comments="", fmt="%.6f")
    print(f"  saved {name:28s} {len(rows):6d} rows")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    largest = max(SIZES.values())
    total = largest + TEST_SIZE

    joints = sample_joints(rng, total)
    positions = scara_fk_batch(joints)
    rows = np.column_stack([normalise(joints), positions])

    # First `largest` rows are the train/val pool; the last TEST_SIZE rows are the
    # test set, so test samples can never appear in training or validation.
    pool = rows[:largest]
    test = rows[largest:]

    # Fixed 80/20 assignment per sample -> splits stay nested across sizes
    is_val = (np.arange(largest) % VAL_EVERY) == (VAL_EVERY - 1)

    print("SCARA datasets:")
    for size_name, n in SIZES.items():
        subset, val_mask = pool[:n], is_val[:n]
        save(f"scara_train_{size_name}.csv", subset[~val_mask])
        save(f"scara_val_{size_name}.csv", subset[val_mask])
    save("scara_test.csv", test)


if __name__ == "__main__":
    main()
