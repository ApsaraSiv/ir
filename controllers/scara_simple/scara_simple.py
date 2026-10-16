''' Task 1A: This controller is to command the SCARA robot 
    to move to the specified positions of the joints. The values
    are read from ControllerArgs. 
    
    How it works: The code takes one string as the argument, then splits the string
    into three values using .split() function. These three values are then converted 
    to float and added to poses[] list. The code then iterates through the poses[] list
    and commands the robot to move from one pose to another with a 2 second delay between 
    each pose. The code will keep the simutation running after all the poses are commanded.
    
    AI involvement: The code skeleton was given by the AI, including the debugging
    print statements in between. The concept of splitting the string 
    and adding it to the array for multiple poses and iterating through the array
    was implemented by the teammembers. The code was then tested and debugged.
'''


from controller import Robot
import sys # To read command-line arguments.

''' Initial hardcoding positions for the joints.
SHOULDER_POSE = 10.5
ELBOW_POSE = -1.3
SHAFT_TRANS = -0.1 '''

# To get the connection to the robot and getting the timestamps.
robot = Robot()
timestep = int(robot.getBasicTimeStep())

# Get access to the motors.
shoulder = robot.getDevice("base_arm_motor")
elbow = robot.getDevice("arm_motor")
shaft_rotation = robot.getDevice("shaft_rotation_motor") # This is ignored
shaft_linear = robot.getDevice("shaft_linear_motor")

# To read joint values from ControllerArgs.
print("Arguments received:", sys.argv)
print("Number of arguments:", len(sys.argv))

if len(sys.argv) < 2:
    print("Only one arg (three pose): shoulder,elbow in radians, trans in meters")
    sys.exit(1)

# Reading the valyes typed in ControllerArgs and convert to float.
poses = []
for arguments in sys.argv[1:]:
    values = arguments.split()
    if len(values) != 3:
        print("Each pose only three values!!")
        sys.exit(1)
    poses.append(float(v) for v in values)


# Commanding the motors with the values given in ControllerArgs.
'''shoulder.setPosition(shoulder_val)
elbow.setPosition(elbow_val)
shaft_rotation.setPosition(0.0) # This is ignored, hence.
shaft_linear.setPosition(trans_val)'''

# Taking values from poses list and commanding the positions of motors.
for shoulder_val, elbow_val, trans_val in poses:
    shoulder.setPosition(shoulder_val)
    elbow.setPosition(elbow_val)
    shaft_linear.setPosition(trans_val)

    # To wait for 2 seconds before it moves to the next specified position.
    for _ in range(int(4000 / timestep)):
        robot.step(timestep)


# To keep the simulation running.
while robot.step(timestep) != -1:
    pass
