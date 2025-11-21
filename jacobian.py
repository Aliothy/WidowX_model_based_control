import numpy as np
import utility as utils
from types import SimpleNamespace
from forward_kinematics import forward_kinematics


def jacobian(q: np.ndarray, p: np.ndarray, index: int) -> tuple:
    """Compute the jacobian of the WidowX 250S by Trossen Robotics.

    Args:
        q (np.ndarray): Joint angles [rad] of the robot.
        p (np.ndarray): Point to compute the jacobian for.
        i (int): Index of the body to which p belongs to.

    Returns:
        tuple: Contains the robot object and a SimpleNamespace containing Jv and Jw.
    """

    # Perform forward kinematics to get the robot configuration
    _, robot = forward_kinematics(q)

    # Initialize the jacobian matrices
    Jv = np.zeros((3, len(robot.body)-1))
    Jw = np.zeros((3, len(robot.body)-1))

    # Iterate through each body segment of the robot
    for i in range(2, index+1):
        joint_axis = robot.body[i].joint_axis  # Joint axis of the current segment
        R_global = robot.body[i].H_global[0:3, 0:3]  # Global rotation matrix
        o_global = robot.body[i].H_global[0:3, 3]  # Local origin of the current segment
        p_local = p - o_global  # Local position of the point
        Jv[:, i-2] = np.cross( R_global @ joint_axis,  p_local)
        Jw[:, i-2] = R_global @ joint_axis


    # Store results in a SimpleNamespace
    sol = SimpleNamespace(
        Jv=Jv,
        Jw=Jw,
    )

    return sol, robot

if __name__ == "__main__":
    # Example usage
    q = np.array([0, 0, 0, 0, 0, 0])
    p = np.array([1, 1, 1])
    index = 6

    sol, robot = jacobian(q, p, index)
    print("Jacobian Jv:\n", sol.Jv)
    print("Jacobian Jw:\n", sol.Jw)
    J = np.concatenate((sol.Jv, sol.Jw), axis=0)
    print("Jacobian J:\n", J)
    print("J matrix shape:", J.shape)