"""
train the shared ANN for both arms
"""

import csv
import numpy as np
from sklearn.neural_network import MLPRegressor
import pickle
import os

DATA_DIR = "data" #dataset file directory
SIZES = ["small", "medium", "large"] #dataset sizes
INCLUDE_NED = True #to train both ned and scara

# Load a csv file of joint-values
def load_csv(path, columns):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = [[float(row[c]) for c in columns] for row in reader]
    return np.array(rows)

# Load the training + validation data
def load_combined(size, split):

    # load scara arm dataset
    scara = load_csv(f"{DATA_DIR}/scara_{split}_{size}.csv",
                      ["q1_norm", "q2_norm", "q4_norm", "x", "y", "z"])
    scara_xyz, scara_q = scara[:, 3:], scara[:, :3]
    scara_flags = np.tile([1, 0], (len(scara), 1))  # [is_scara, is_ned]

    if not INCLUDE_NED:
        return np.hstack([scara_flags, scara_xyz]), scara_q

    # load ned arm dataset
    ned = load_csv(f"{DATA_DIR}/ned_{split}_{size}.csv",
                ["q1_norm", "q2_norm", "q3_norm", "x", "y", "z"])
    ned_xyz, ned_q = ned[:, 3:], ned[:, :3]
    ned_flags = np.tile([0, 1], (len(ned), 1))

    # combine them into unified matrices
    X = np.vstack([np.hstack([ned_flags, ned_xyz]), np.hstack([scara_flags, scara_xyz])])
    y = np.vstack([ned_q, scara_q])
    return X, y


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    # for each dataset size,
    for size in SIZES:

        # load the dataset for the respective size
        X_train, y_train = load_combined(size, "train")
        X_val, y_val = load_combined(size, "val")

        # initialize and train a Multi-Layer Perceptron Regressor
        model = MLPRegressor(
            hidden_layer_sizes=(64, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=0.01,
            max_iter=2000,
            random_state=42,
        )
        model.fit(X_train, y_train)

        # evaluate the mode's performance on validation data using R^2 score
        val_score = model.score(X_val, y_val)

        # output logging
        tag = "FULL (both arms)" if INCLUDE_NED else "PROTOTYPE (SCARA only)"
        print(f"[{size}] {tag} train samples={len(X_train)} val R^2={val_score:.4f}")
        out_name = f"models/model_{size}.pkl" if INCLUDE_NED else f"models/prototype_{size}.pkl"

        # serialize and save the trained model to disk
        with open(out_name, "wb") as f:
            pickle.dump(model, f)
