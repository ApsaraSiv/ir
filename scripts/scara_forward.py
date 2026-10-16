''' Task 1B: This script is to calculate the forward kinematics 
    of the SCARA robot with the joint angles given by the user.
    The values are read from the command line and the TCP of the 
    world frame and the ARM is printed.
    
    How it works: The code takes the three joint angles as input
    and calculated the TCP position of the SCARA robot based off 
    of the forward kinematics equation froim the coursework pdf.
    The offset values for the base and links are hardcoded as given.
    
    AI involvement: Use of AI for learning/recognizing where to use
    basic functions like .split() and numpy for matrix calculations 
    were explained. All of the code was written by the team and tested/
    debugged. Was also used for help with printing convention.
'''

import numpy as np

# Defining the Rotation matrix along the z axis for the equation
def rz(theta):
    return np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0            , 0            , 1]
    ])

def scara_forward(q1, q2, q4):

    # Hardcoding the fixed offset values for the base and links as per the pdf.
    base_offset = np.array([0.060, 0.0, 0.220])
    link1 = np.array([0.310, 0.005, -0.004])
    link2  = np.array([0.2545, -0.005, q4 - 0.034])

    # Caculating the TCP position of World Frame and ARM using fk equation from coursework pdf.
    joint_arm = rz(q1) @ (link1 + rz(q2) @ link2)
    joint_world =  base_offset + joint_arm

    return tuple(joint_world)


if __name__ == "__main__":

    # Asking the user to input joint angles for SCARA in radians as a list of floats.
    angles = [float(x) for x in input("Enter the joint angles (q1, q2, q4) in radians seperated by spaces:").split()]

    if len(angles) != 3:
        print("Please enter only three values")
        exit()

    x, y, z = scara_forward(angles[0], angles[1], angles[2])

    # Both take in the same values and give out the same results since
    # the ARM node sits at the world origin in webots.
    print(f"TCP in World Frame: x = {x:.3f}, y = {y:.3f}, z = {z:.3f}")
    print(f"TCP in ARM Frame: x = {x:.4f}, y = {y:.4f}, z = {z:.4f}")





