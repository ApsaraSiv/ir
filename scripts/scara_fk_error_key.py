''' Task 1C (method B): This script is to check the 
    precision of my the scara_forward.py calculations 
    from Task 1B. It takes ControllerArgs and TCP from webots
    directly by controlling the bot using the keyboard, into 
    sensor_values.txt so that the values can be accesed
    pandas.  

    Note 1: this is using the values recorded by controlling
    the SCARA robot using scara_keyboard.py.

    Note 2: since this takes values directly from webots, 
    by controlling the robot using keyboard, changes were 
    made to scara.wbt to change the controller from 
    ControllerArgs to scara_keyboard and making the 
    supervisor TRUE.

    
    How it works: It takes values from the txt file in 
    the format q1,q2,q4,wx,wy,wz and finds the error by 
    taking the difference of the TCP values taken
    from scara_forward.py and the actual TCP values calculated 
    by tcp_pose in webots and returns a table of the calculated
    TCP values, the difference between scara_forward and tcp pose
    and the error.
    
    Use of AI: AI was used for calculating the error using the function
    np.linalg.norm(difference), and for proper printing convention. Since 
    there isnt a lot of error between the two values, the minimal "error"
    could be resolved by increasing the precision of the tcp_pose printed 
    in webots.
'''

import pandas as pd
import numpy as np
from scara_forward import scara_forward

filepath = "data_T1/sensor_values.txt"

data = pd.read_csv(filepath, header = None)

errors = []
for _, row in data.iterrows():
    q1, q2, q4 = row[0], row[1], row[2]
    wb = np.array([row[3], row[4], row[5]])

    world = scara_forward(q1, q2, q4)
    difference = np.array(world) - wb
    err = np.linalg.norm(difference)
    errors.append(err)

    print(f"{q1:6.2f} {q2:6.2f} {q4:6.2f} | {difference[0]:8.4f} {difference[1]:8.4f} {difference[2]:8.4f} | {err:8.4f}")

print(f"Mean error: {np.mean(errors):.4f} m")
print(f"Max error: {np.max(errors):.4f}m")


