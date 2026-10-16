''' TASK 2: Is to create datasets for the SCARA robot
    Three differently sized training and validation
    datasets were made with the smallest (noob) sample 
    number == 1000 while the largest (hacker) is == 1000.
    The datasets are also nested. 

    Use of AI: AI was used in figuring out the basic idea
    of using rng and rng permutation and for using pandas
    iloc for taking values and splitting the data into 80/20 
    splits.
'''

import numpy as np
import pandas as pd
from pathlib import Path

from scara_forward import scara_forward

# Initializing the range for the joints and trans
Q1_MIN, Q1_MAX = -0.73, 0.73
Q2_MIN, Q2_MAX = 0.0, 0.83 # Mentioned in the coursework
Q4_MIN, Q4_MAX = -0.20, 0.0 

DATASET_SIZES = {
    "noob" : 1000,
    "pro" : 5000,
    "hacker" : 10000,
}

# Making a new directory for the datasets to be stored
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "dataset"
OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

rng = np.random.default_rng(42) # seed 42 so dataset can be reporduced

def normal(val, mini, maxi):
    return 2 *  (val - mini) / (maxi - mini) - 1

def generate(num_samples):
    rows = []

    for _ in range(num_samples):
        # Generating random joint values in limits
        q1 = rng.uniform(Q1_MIN, Q1_MAX)
        q2 = rng.uniform(Q2_MIN, Q2_MAX)
        q4 = rng.uniform(Q4_MIN, Q4_MAX)

        # Calculating TCP positions using scara_forward
        x, y, z = scara_forward(q1, q2, q4)

        # Normalising the joint values using the equation
        q1_normal = normal(q1, Q1_MIN, Q1_MAX)
        q2_normal = normal(q2, Q2_MIN, Q2_MAX)
        q4_normal = normal(q4, Q4_MIN, Q4_MAX)

        # Appending the row to the list.
        rows.append([q1_normal, q2_normal, q4_normal, x, y, z])

    # Creates a two-dimentional, size-mutable data structure with labeled rows and columns
    return pd.DataFrame(rows, columns = ["q1_normal","q2_normal", "q4_normal", "x", "y", "z" ])

# Creating largest dataset, so others can be a subset of the hacker one
hacker_size = max(DATASET_SIZES.values())
all_samples = generate(hacker_size)

# Shuffling using permutation and then split once. Keeps data nested.
order = rng.permutation(hacker_size)
shuffled = all_samples.iloc[order].reset_index(drop = True) 

for name, size in DATASET_SIZES.items():
    # iloc does integer-location based indexing to select rows and columns by number position instead of label
    dataset = shuffled.iloc[:size].copy()

    split = int(size * 0.8)
    training = dataset.iloc[:split]
    validation = dataset.iloc[split:]

    training.to_csv(OUTPUT_DIR / f"{name}_train.txt", index = False)
    validation.to_csv(OUTPUT_DIR / f"{name}_validation.txt", index = False)

    print(f"{name}: total={size}, "f"training={len(training)}, "f"validation={len(validation)}")

print("Datasets saved!")
