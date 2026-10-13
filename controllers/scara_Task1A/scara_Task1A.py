""" Import libraries """
import sys
from controller import Robot

""" Initialise robot """
# Create robot object
robot = Robot()
# Get the simulation time step (must match the world settings)
timestep = int(robot.getBasicTimeStep())

# Get motor devices
base_motor = robot.getDevice("base_arm_motor")
arm_motor = robot.getDevice("arm_motor")
shaft_motor = robot.getDevice("shaft_linear_motor")   
# Verify devices exist
if not base_motor or not arm_motor or not shaft_motor:
    print("Error: One or more motors could not be found in Webots.")
    sys.exit(1)

""" Input joint commands """
all_args = []
for arg in sys.argv[1:]:
    all_args.extend(arg.split())

# Group all arguments into chunks of 3 (q1, q2, q4)
waypoints = []
for i in range(0, len(all_args) - (len(all_args) % 3), 3):
    try:
        q1 = float(all_args[i])
        q2 = float(all_args[i+1])
        q4 = float(all_args[i+2])
        waypoints.append((q1, q2, q4))
    except ValueError:
        continue

if not waypoints:
    print("Insufficient or invalid arguments provided. Defaulting to zero position.")
    waypoints = [(0.0, 0.0, 0.0)]
    """ [(-0.73 rad, -0.83 rad, -0.2 m)] - [(0.73 rad, 0.83 rad, 0.0 m)] """

print(f"Loaded {len(waypoints)} waypoint(s) from controllerArgs.")

# Loop through each set of controllerArgs sequentially
for idx, (q1, q2, q4) in enumerate(waypoints):
    print(f"\nMoving to Waypoint {idx+1} -> q1: {q1}, q2: {q2}, q4: {q4}")
    
    # 4. Command the motors
    base_motor.setPosition(q1)
    arm_motor.setPosition(q2)
    shaft_motor.setPosition(q4)

    # 5. Wait for the arm to move and settle
    settle_time = 2.0  # seconds
    elapsed_time = 0.0

    while robot.step(timestep) != -1:
        elapsed_time += timestep / 1000.0
        if elapsed_time >= settle_time:
            break  # Settled, move to next controllerArg row

print("\nAll controllerArgs waypoints completed successfully!")