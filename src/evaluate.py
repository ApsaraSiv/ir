''' TASK 4A: Making the evaluation script for the small, medium and large models.
    
    How it works: For each arm and trained model, it loads the arm's test dataset to check,
    creates a network input to know which robot we are working on and the TCP,
    predicts the normalized joint values and then denormalizes them to the actual
    values before running FK on the predicted joints to get the TCP from them. 
    
    Then the predicted TCP and the actual target TCP are compared and records the 
    mean and std of each error over the whole test set.

    Position error calculated using the eculidian distance between fk pose of pred 
    vs the true target.
    Revolute joints use wrapped angular diff so error never exceeds pi. 
    Prismatic joint use the squared diff eqn mentioned in the PDF.

    The outputs are then stored in task4a.csv.

    Use of AI: Used to get the basic outline of the evaluate script and
    to help with the printing.
    '''

import numpy as np
import csv
import pickle
import os

# importing the fk files and the network and the network function
import scara_fk
import ned_fk
from train_network import load_csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
MODEL_DIR = os.path.join(SCRIPT_DIR, "..", "models")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "..", "results")
SIZES = ["small", "medium", 'large']
B4 = 100

ARMS = {
    "scara": dict(cols=["q1_norm", "q2_norm", "q4_norm", "x", "y", "z"],
                  flags=[1, 0], fk = scara_fk, fk_batch = scara_fk.scara_fk_batch,
                  joints=["q1", "q2", "q4"], revolute=[True, True, False]),
    "ned": dict(cols=["q1_norm", "q2_norm", "q3_norm", "x", "y", "z"],
                flags=[0, 1], fk = ned_fk, fk_batch = ned_fk.ned_fk_batch,
                joints=["q1", "q2", "q3"], revolute=[True, True, True]),
}

def joint_err(q_pred, q_true, revolute):
    ''' Error per joint: wrapped angle difference for revolute,
        squared difference (d_pred - d_true)^2 for prismatic.'''

    err = (q_pred - q_true) ** 2
    for j, rev in enumerate(revolute):
        if rev: #if its a revolute joint
            d = q_pred[:, j] - q_true[:, j]
            err[:, j] = np.abs(np.arctan2(np.sin(d), np.cos(d)))
    return err

def evaluate_one(model, X, q_og, xyz_og, cfg):
    '''Running oen model on an arm's test set and returning
        the predicted joints and result rows.'''
    
    '''1 == This step predicts the normalized joints and then coverts 
    to the real joint values by denormalizing it.
    
    2 == Sending the predicted joints through the FK and then finding the 
    pose error by comparing with target xyz.
    
    3 == Predicted joint values compared with the true joint vales, one
    row per joint.'''

    q_pred = cfg["fk"].denormalise(np.clip(model.predict(X), -1, 1))

    xyz_pred = cfg["fk_batch"](q_pred)
    poseerr = np.linalg.norm(xyz_pred - xyz_og, axis = 1)
    result = [("position", poseerr.mean(), poseerr.std())]

    jointerr = joint_err(q_pred, q_og, cfg["revolute"])
    for j, name in enumerate(cfg["joints"]):
        result.append((name, jointerr[:, j].mean(), jointerr[:, j].std()))

    return q_pred, result

def save_pred(arm, size, cfg, xyz_og, q_pred):

    ''' For TASK 4B: to save 100 predictions for webots run.'''
    path = os.path.join(RESULTS_DIR, f"task4b_pred_{arm}_{size}.csv")
    with open (path, "w", newline = "") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z"] + cfg["joints"])
        for xyz, q in zip(xyz_og[:B4], q_pred[:B4]):
            w.writerow(list(xyz) + list(q))

def main():
    os.makedirs(RESULTS_DIR, exist_ok= True)
    rows = [] # for storing every line of err and std for task4a.csv

    for arm, cfg in ARMS.items():
        test = load_csv(os.path.join(DATA_DIR, f"{arm}_test.csv"), cfg["cols"])
        q_og = cfg["fk"].denormalise(test[:, :3]) # True joint values
        xyz_og = test[:, 3:] # True TCP positions

        # network ip = 2 arm flags + target xyz
        X = np.hstack([np.tile(cfg["flags"], (len(test), 1)), xyz_og])

        for size in SIZES:
            with open(os.path.join(MODEL_DIR, f"model_{size}.pkl"), "rb") as f:
                model = pickle.load(f)

            q_pred, results = evaluate_one(model, X, q_og, xyz_og, cfg)

            for metric, mean, std in results:
                rows.append([arm, size, metric, mean, std])
            save_pred(arm, size, cfg, xyz_og, q_pred)

    # Writing TASK 4A task4a.csv (after both arms are done)
    out = os.path.join(RESULTS_DIR, "task4a.csv")
    with open(out, "w", newline = "") as f:
        w = csv.writer(f)
        w.writerow(["arm", "model", "metric", "mean", "std"])
        w.writerows(rows)

    # Printing the table
    print(f'{"arm":6s} {"model":7s} {"metric":9s} {"mean":>10s} {"std":>10s}')
    for r in rows:
        print(f"{r[0]:6s} {r[1]:7s} {r[2]:9s} {r[3]:10.5f} {r[4]:10.5f}")
    print(f"\nsaved {out}")

if __name__ == "__main__":
    main()




