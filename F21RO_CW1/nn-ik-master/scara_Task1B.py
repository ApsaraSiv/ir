import numpy as np

def calculate_scara_fk(q1, q2, q4):
    """
    Computes Forward Kinematics for the Epson SCARA arm.
    
    Active Joints:
    - q1: Base arm rotation (radians)
    - q2: Elbow arm rotation (radians)
    - q4: Vertical linear displacement (meters)
    """
    # Link lengths (adjust according to your CAD/URDF specs if necessary)
    l1 = 0.35   # Length of link 1 (meters)
    l2 = 0.275  # Length of link 2 (meters)
    z_offset = 0.182 # Base height offset (meters)
    
    # Planar coordinates for the 2-DOF arm structure
    x = l1 * np.cos(q1) + l2 * np.cos(q1 + q2)
    y = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)
    
    # Linear Z-axis motion
    z = z_offset + q4
    
    return x, y, z

if __name__ == "__main__":
    # Example active joint input vector [q1, q2, q4]
    active_joints = [0.1, 0.2, -0.05]
    
    x, y, z = calculate_scara_fk(*active_joints)
    print("--- Epson SCARA Forward Kinematics ---")
    print(f"Input Active Joints -> q1: {active_joints[0]} rad, q2: {active_joints[1]} rad, q4: {active_joints[2]} m")
    print(f"Calculated TCP Position -> x: {x:.4f}, y: {y:.4f}, z: {z:.4f} meters")