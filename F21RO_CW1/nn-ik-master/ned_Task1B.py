import numpy as np

def dh_matrix(theta, d, a, alpha):
    """Generates a single Denavit-Hartenberg transformation matrix."""
    c, s = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    
    return np.array([
        [c, -s*ca,  s*sa, a*c],
        [s,  c*ca, -c*sa, a*s],
        [0,    sa,    ca,   d],
        [0,     0,     0,   1]
    ])

def calculate_ned_fk(q1, q2, q3, q4, q5, q6):
    """
    Computes Forward Kinematics for the Niryo Ned arm using DH parameters.
    
    Active Joints:
    - q1 to q6: Joint rotation angles (radians)
    """
    # Standard DH parameters for Niryo Ned [theta, d, a, alpha]
    # Note: Adjust link values if your specific coursework specification differs slightly.
    dh_params = [
        [q1, 0.142, 0.0,    -np.pi/2],
        [q2, 0.0,   0.21,   0.0     ],
        [q3, 0.0,   0.03,   -np.pi/2],
        [q4, 0.185, 0.0,    np.pi/2 ],
        [q5, 0.0,   0.0,    -np.pi/2],
        [q6, 0.078, 0.0,    0.0     ]
    ]
    
    # Compute cumulative transformation matrix
    T = np.identity(4)
    for params in dh_params:
        theta, d, a, alpha = params
        T = T @ dh_matrix(theta, d, a, alpha)
        
    # Extract TCP position (x, y, z) from the translation vector of the final matrix
    x = T[0, 3]
    y = T[1, 3]
    z = T[2, 3]
    
    return x, y, z

if __name__ == "__main__":
    # Example active joint input vector [q1, q2, q3, q4, q5, q6]
    active_joints = [0.0, 0.1, -0.2, 0.0, 0.0, 0.0]
    
    x, y, z = calculate_ned_fk(*active_joints)
    print("--- Niryo Ned Forward Kinematics ---")
    print(f"Input Active Joints -> {active_joints}")
    print(f"Calculated TCP Position -> x: {x:.4f}, y: {y:.4f}, z: {z:.4f} meters")