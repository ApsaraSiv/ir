# F20/21RO Coursework 1: ANN-based Inverse Kinematics (Ned + SCARA)


A single neural network (input `[is_scara, is_ned, x, y, z]`, output three normalised joint values) that predicts joint values for both the Niryo Ned and the Epson SCARA from a target TCP position. Training data is generated from our own forward kinematics (FK) scripts, and the model is evaluated analytically and the Webots simulator.

---

## 1. Requirements

- Python 3 (Webots' Python), Webots **2023b**
- Allowed libraries only: Python standard library, `numpy`, `scikit-learn`, and the Webots Python API
- No other third-party libraries are needed to run the submitted code.

Install if needed: `pip install numpy scikit-learn`

---

## 2. Project structure

```
ir/
├── controllers/   Webots controllers (see section 5)
├── data/          Generated datasets (CSV): train/val for small/medium/large, plus test sets
├── models/        Trained models: model_small.pkl, model_medium.pkl, model_large.pkl
├── protos/        Ned robot proto + meshes (provided)
├── results/       Output CSVs from FK validation, hyperparameter search and evaluation
├── src/           Standalone Python scripts (not Webots controllers)
└── worlds/        articulated.wbt (Ned), scara.wbt (SCARA)
```

| File (`src/`) | Task | Purpose |
|---|---|---|
| `ned_fk.py`, `scara_fk.py` | 1.B | Forward kinematics for each arm (active joints in, x,y,z out) |
| `make_ned_dataset.py`, `make_scara_dataset.py` | 2 | Sample joint values, compute x,y,z with FK, normalise, split, save CSVs |
| `best_hyperparam.py` | 3 | Hyperparameter using combined datasets |
| `train_network.py` | 3 | Trains the small/medium/large models and saves them to `models/` |
| `evaluate.py` | 4.A | FK-based evaluation on the test sets |

| Controller (`controllers/`) | Task | Purpose |
|---|---|---|
| `ned_Task1A`, `scara_Task1A` | 1.A | Command given joint values, wait to settle, read TCP |
| `tcp_pose` | 1.A / 1.C / 4.B | Supervisor that reads the measured TCP position |
| `task4b_ned`, `task4b_scara` | 4.B | Feed predicted joints into the arm, record the resulting TCP |
| `ned_sphere_ik` | Demo | Red-target-sphere demo |
| `discover_devices`, `ned_keyboard`, `scara_keyboard`, `scara_fk_controller` | – | Provided starter / helper controllers |

---

## 3. How to run (in order)

All commands are run from the `ir/` folder. All paths in the code are relative to it.

1. **Check FK (Task 1)**

   **Task 1A**
   - Open the Webots simulation of the required arm under located under 'worlds/',
   - Enter custom 'controllerArgs' values for the joint values (make sure you are within the limits)
   - Run the `*_Task1A` controller, and note the TCP value
     
   **Task 1B**

   Compare the previous results using the python script by providing the joint values as arguments:
   ```
   python src/ned_fk.py <> <> <>
   python src/scara_fk.py <> <> <>
   ```

3. **Generate datasets with custom seed (Task 2)** *(the datasets are already provided under data/)*
   ```
   python src/make_ned_dataset.py
   python src/make_scara_dataset.py
   ```
   Writes the train/val/test CSVs to `data/`.

4. **Hyperparameter search (Task 3, optional)**
   ```
   python src/best_hyperparam.py
   ```
   Uses validation data only; writes `results/best_hyperparam.csv`.

5. **Train the models (Task 3)**
   ```
   python src/train_network.py
   ```
   Saves `models/model_small.pkl`, `model_medium.pkl`, `model_large.pkl`.

6. **FK-based evaluation (Task 4.A)**
   ```
   python src/evaluate.py
   ```
   Writes `results/task4a.csv` (position error + per-joint error, mean and std, for 3 models × 2 arms).

7. **Webots evaluation (Task 4.B)**
   - Open `worlds/articulated.wbt` (Ned) and set the robot controller to `task4b_ned`.
   - Open `worlds/scara.wbt` (SCARA) and set the robot controller to `task4b_scara`.
   - Make sure the "supervisor" setting under the robot is set to TRUE.
   - The controllers read the predicted joints from `results/task4b_pred_<arm>_<size>.csv` (first 100 test samples) and write `results/task4b_ned.csv` / `results/task4b_scara.csv`.
   - All three model sizes are tested in this simulation.



---

## 7. Reproducibility

- **File paths:** all paths are relative to the `ir/` folder; no absolute paths are used.
- **Datasets:** stored in `data/` (`<arm>_train_<size>.csv`, `<arm>_val_<size>.csv`, `<arm>_test.csv`).
- **Trained models:** stored in `models/` as `model_<size>.pkl`.
- **Results:** stored in `results/`.
- **Random seeds:** dataset generation seed = 42, train/val split seed = 42, network init seed = 42

---

## 8. AI-assisted and reused code

- Generative AI ([EDIT: tool names]) was used for [EDIT: e.g. code generation/debugging, plotting scripts]. All AI-assisted code was reviewed, tested and understood by the group before being included.
- Files with AI-assisted or reused code: [EDIT: list files, or "see comments at top of each file"]
- Provided starter code from the course GitLab repository: [EDIT: list, e.g. `controllers/tcp_pose`, `controllers/ned_sphere_ik`, protos/meshes, world files]
- See the separate *AI Reflective Statement* for details.
