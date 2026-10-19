import os 
import numpy as np
from ned_fk import ned_fk_batch, Q_MIN, Q_MAX, normalise

SEED=42
SIZES = {"small": 1000, "medium": 5000, "large": 20000}
TEST_SIZE = 500
VAL_EVERY = 5

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
HEADER = "q1_norm,q2_norm,q3_norm,x,y,z"

def sample_joints(rng, n):
    """Uniform random joint values."""
    q1 = rng.uniform(Q_MIN[0], Q_MAX[0], n)
    q2 = rng.uniform(Q_MIN[1], Q_MAX[1], n)
    q3 = rng.uniform(0.0, Q_MAX[2], n)
    return np.column_stack([q1, q2, q3])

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
    positions = ned_fk_batch(joints)
    rows = np.column_stack([normalise(joints), positions])

    pool = rows[:largest]
    test = rows[largest:]

    is_val = (np.arange(largest) % VAL_EVERY) == (VAL_EVERY - 1)

    print("NED datasets:")
    for size_name, n in SIZES.items():
        subset, val_mask = pool[:n], is_val[:n]
        save(f"ned_train_{size_name}.csv", subset[~val_mask])
        save(f"ned_val_{size_name}.csv", subset[val_mask])
    save("ned_test.csv", test)

if __name__ == "__main__":
    main()