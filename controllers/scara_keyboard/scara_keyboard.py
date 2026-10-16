''' note: not sure if this is even needed but since the NIRYO 
    robot came with a keyboard controller, the team thought its 
    best to have a controller for SCARA as well. 
    
    How it works: The script from ned_keyboard.py was simply
    copied and changed according to the joints and keys needed
    for SCARA. Also added extra features such as recording the 
    values into sensor_values.txt since it would help with 
    TASK 1C.
    
    Use of AI: for finding a way to record the values into the txt file,
    and for not storing duplicate values in sensor_values.txt whemever
    "R" was pressed to record.
'''

from controller import Supervisor, Keyboard
import sys

filepath = "../../data_T1/sensor_values.txt"
robot = Supervisor() # Supervisor == robot with bigger balls
time_step = int(robot.getBasicTimeStep())

tcp = robot.getFromDef("TCP")
arm = robot.getFromDef("ARM")

keyboard = Keyboard()
keyboard.enable(time_step)


def step():
    if robot.step(time_step) == -1:
        sys.exit(0)


def passive_wait(seconds):
    start_time = robot.getTime()
    while start_time + seconds > robot.getTime():
        step()


def show_commands():
    print("------------COMMANDS---------------")
    print("Move base_arm_motor --> A and Z")
    print("Move arm_motor --> S and X")
    print("Move transgender --> D and C")
    print("Record pose to fine --> R")
    print("-----------------------------------")


show_commands()

motors = {}

motors[1] = robot.getDevice("base_arm_motor")
motors[2] = robot.getDevice("arm_motor")
motors[3] = robot.getDevice("shaft_linear_motor")


sensors = {}

# Move every joint to its initial position and set the speed.
# Initialise the position sensor to allow incremental movement.
for i in range(1, 4):
    motors[i].setPosition(0.0)
    motors[i].setVelocity(1.0)
    sensors[i] = motors[i].getPositionSensor()
    sensors[i].enable(time_step)

step_size = {1: 0.1, 2: 0.1, 3: 0.01} # rad, rad, metres

commands = {
    "A": (1, -1),
    "Z": (1, 1),
    "S": (2, -1),
    "X": (2, 1),
    "D": (3, -1),
    "C": (3, 1),
}


# To remember the previous key, so one value isnt recorded twice
last_key = -1
while robot.step(time_step) != -1:
    key = keyboard.getKey()

    if key == last_key:
        continue
    last_key = key

    if key == -1:
        continue

    try: 
        key = chr(key).upper()
    except ValueError:
        continue
        
    if key in commands:
        idx, direction = commands[key]
        target = sensors[idx].getValue() + direction * step_size[idx]
        # Keeping targets inside the joint limits
        low, high = motors[idx].getMinPosition(), motors[idx].getMaxPosition()
        if low < high:
            target = max(low, min(high, target))
        motors[idx].setPosition(target)
        print(f"Move --> joint_{idx}")

    elif key == "R":
        q1, q2, q4 = sensors[1].getValue(), sensors[2].getValue(), sensors[3].getValue()
        x, y, z = tcp.getPosition()
        line = f"{q1:.6f},{q2:.6f},{q4:.6f},{x:.6f},{y:.6f},{z:.6f}"
        print(line)
        with open(filepath, "a") as f:
            f.write(line + "\n")

