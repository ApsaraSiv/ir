import os
import csv
import sys
import numpy as np
from controller import Supervisor

# Initialising the supervisor
robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

# Getting the NED motors, ARM and TCP
j1 = robot.getDevice("joint_1")
j2 = robot.getDevice("joint_2")
j3 = robot.getDevice("joint_3")

arm = robot.getFromDef("ARM")
tcp = robot.getFromDef("TCP")

if j1 is None or j2 is None or j3 is None:
    print("Cant find all the three NED motors.")
    sys.exit(1)

if arm is None:
    print("CANT FIND ARM!")
    sys.exit(1)

if tcp is None:
    print("CANT FIND TCP DEF, CHECKING ARM.TCPSLOT")

    tcp_slot = arm.getField("tcpSlot")

    if tcp_slot is None or tcp_slot.getCount() == 0:
        print("CANT FIND TCP NODE!")
        sys.exit(1)

    tcp = tcp_slot.getMFNode(0)

print("TCP node found!")

# Setting file paths of the files which will take in the 100 waypoints of NED for each model.
loc = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(loc, "..", "..", "results")
sizes = ["small", "medium", "large"]

motors = [j1, j2, j3]
sensors = []

for m in motors:
    sp = m.getPositionSensor()
    sp.enable(timestep)
    sensors.append(sp)

for name in ["joint_4", "joint_5", "joint_6"]:
    robot.getDevice(name).setPosition(0.0)

# Takes the predicted 3 joint values, moves sim arm, waits and returns where tcp ends up. Once per row.
def move_measure(q):
    for m, v in zip(motors, q):
        m.setPosition(v)
    elapsed = 0.0
    while robot.step(timestep) != -1:
        elapsed += timestep / 1000.0
        val = [p.getValue() for p in sensors]
        if np.max(np.abs(np.array(q) - np.array(val))) < 0.002:
            break
        if elapsed > 20.0:
            print(f"WARNING: arm did not settle within 20s for q={q}")
            break
    pose = tcp.getPose(arm)
    return np.array([pose[3], pose[7], pose[11]])

rows = []
for s in sizes:
    pred_file = os.path.join(res, f"task4b_pred_ned_{s}.csv") # Read, run and write output for this path
    errors = []
    with open(pred_file) as f:
        for row in csv.DictReader(f):
            q = [float(row["q1"]), float(row["q2"]), float(row["q3"])]
            target = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
            measured = move_measure(q)
            errors.append(np.linalg.norm(target - measured)) # Eculidian distance

    rows.append(["ned", s, np.mean(errors), np.std(errors)])
    print (f"size: {s}, mean: {np.mean(errors):.5f}, std: {np.std(errors):.5f}")

with open(os.path.join(res, "task4b_ned.csv"), "w", newline = "") as f:
    w = csv.writer(f)
    w.writerow(["arm", "model", "mean", "std"])
    w.writerows(rows)

while robot.step(timestep) != -1:
    pass

