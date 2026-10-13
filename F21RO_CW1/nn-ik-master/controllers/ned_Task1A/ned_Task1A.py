""" Import libraries """
import sys
from controller import Robot

""" Initialise robot """
# Create robot object
robot = Robot()
# Get the simulation time step (must match the world settings)
timestep = int(robot.getBasicTimeStep())

# Get motor devices
joint_1 = robot.getDevice("joint_1")
joint_2 = robot.getDevice("joint_2")
joint_3 = robot.getDevice("joint_3")   
# Verify devices exist
if not joint_1 or not joint_2 or not joint_3:
    print("Error: One or more motors could not be found in Webots.")
    sys.exit(1)

""" Input joint commands """
all_args = []
for arg in sys.argv[1:]:
    all_args.extend(arg.split())

# Group all arguments into chunks of 3 (q1, q2, q3)
waypoints = []
for i in range(0, len(all_args) - (len(all_args) % 3), 3):
    try:
        q1 = float(all_args[i])
        q2 = float(all_args[i+1])
        q3 = float(all_args[i+2])
        waypoints.append((q1, q2, q3))
    except ValueError:
        continue

if not waypoints:
    print("Insufficient or invalid arguments provided. Defaulting to zero position.")
    waypoints = [(0.0, 0.0, 0.0)]
    """ [(-2.8 rad, -0.8 rad, -1.5 rad)] - [(2.8 rad, 0.8 rad, 1.3 rad)] """

print(f"Loaded {len(waypoints)} waypoint(s) from controllerArgs.")

# Loop through each set of controllerArgs sequentially
for idx, (q1, q2, q3) in enumerate(waypoints):
    print(f"\nMoving to Waypoint {idx+1} -> q1: {q1}, q2: {q2}, q3: {q3}")
    
    # 4. Command the motors
    joint_1.setPosition(q1)
    joint_2.setPosition(q2)
    joint_3.setPosition(q3)

    # 5. Wait for the arm to move and settle
    settle_time = 2.0  # seconds
    elapsed_time = 0.0

    while robot.step(timestep) != -1:
        elapsed_time += timestep / 1000.0
        if elapsed_time >= settle_time:
            break  # Settled, move to next controllerArg row

print("\nAll controllerArgs waypoints completed successfully!")