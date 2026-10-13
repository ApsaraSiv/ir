from controller import Robot, Keyboard
import sys

robot = Robot()
time_step = int(robot.getBasicTimeStep())

keyboard = Keyboard()
keyboard.enable(time_step)

def step():
    if robot.step(time_step) == -1:
        sys.exit(0)

def show_commands():
    print("------------ SCARA COMMANDS ---------------")
    print("Move base_arm_motor (Rotational) --> A and Z")
    print("Move arm_motor (Rotational)      --> S and X")
    print("Move shaft_linear_motor (Linear) --> D and C")
    print("Move shaft_rotation_motor (Rot)  --> F and V")
    print("-------------------------------------------")

show_commands()

motors = {}
motors[1] = robot.getDevice("base_arm_motor")
motors[2] = robot.getDevice("arm_motor")
motors[3] = robot.getDevice("shaft_linear_motor")
motors[4] = robot.getDevice("shaft_rotation_motor")

sensors = {}

# Move every joint to its initial position and set speed
for i in range(1, 5):
    if motors[i]:
        motors[i].setPosition(0.0)
        motors[i].setVelocity(1.0)
        sensors[i] = motors[i].getPositionSensor()
        sensors[i].enable(time_step)

step_size = 0.05

# Only include indices 1 to 4 for SCARA
commands = {
    "A": (1, -step_size),
    "Z": (1, step_size),
    "S": (2, -step_size),
    "X": (2, step_size),
    "D": (3, -step_size),
    "C": (3, step_size),
    "F": (4, -step_size),
    "V": (4, step_size),
}

while robot.step(time_step) != -1:
    key = keyboard.getKey()

    if key == -1:
        continue

    try:
        key = chr(key).upper()
    except ValueError:
        continue
        
    if key in commands:
        idx, step_val = commands[key]
        if idx in motors and motors[idx] and idx in sensors:
            current_pos = sensors[idx].getValue()
            motors[idx].setPosition(current_pos + step_val)
            print(f"Move --> motor {idx}")