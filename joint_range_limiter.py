import numpy as np
from math import pi
from robot_data_wx250s import robot

def joint_range_limiter(q):
    """
    Apply joint range limits to the joint angles q.
    Args:
        q (np.ndarray): Joint angles to be limited.
    Returns:
        np.ndarray: Limited joint angles.
    """
    # Initialize the limited joint angles with the original values
    q_limited = np.copy(q[:6])
    q_limits = []
    for i in range(2,8):
        q_limits.append(robot.body[i].joint_range)

    # check if all the joints angles are between - pi and pi
    for i in range(len(q_limited)):
        if abs(q_limited[i]) > 2 * pi:
            n_occ = int(abs(q_limited[i]) // (2 * pi))
            q_limited[i] -= np.sign(q_limited[i]) * n_occ * 2 * pi
            if abs(q_limited[i]) > pi:
                q_limited[i] -= np.sign(q_limited[i]) * 2 * pi
        
        if q_limited[i] < q_limits[i][0]:
            q_limited[i] = q_limits[i][0]
        elif q_limited[i] > q_limits[i][1]:
            q_limited[i] = q_limits[i][1]

    return q_limited

# Test the function with a sample input
if __name__ == "__main__":
    q = np.array([0.81631614, 0.85107605, 0.20845945, 69.99913629, -1.22907342, -69.50308319])
    q_limited = joint_range_limiter(q)
    print("Original joint angles:", q)
    print("Limited joint angles:", q_limited)