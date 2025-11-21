from forward_kinematics import forward_kinematics
import numpy as np
from robot_data_wx250s import  Robot
from types import SimpleNamespace
import utility as utils

def inerta2matrix(inertia: np.ndarray) -> np.ndarray:
    """Convert inertia vector to inertia matrix.

    Args:
        inertia (np.ndarray): Inertia vector [Ixx, Iyy, Izz, Ixy, Ixz, Iyz].

    Returns:
        np.ndarray: Inertia matrix (3x3).
    """
    if len(inertia) == 6:
        Ixx, Iyy, Izz, Ixy, Ixz, Iyz = inertia
        return np.array([[Ixx, Ixy, Ixz],
                        [Ixy, Iyy, Iyz],
                        [Ixz, Iyz, Izz]])
    elif len(inertia) == 3:
        Ixx, Iyy, Izz = inertia
        return np.array([[Ixx, 0, 0],
                        [0, Iyy, 0],
                        [0, 0, Izz]])
    else:
        raise ValueError("Inertia vector must have length 3 or 6.")
    

def forward_backward_propagation(q:np.ndarray, qdot: np.ndarray, qddot: np.ndarray, g: np.ndarray, f_ext: np.ndarray, tau: np.ndarray, f_pos: np.ndarray) -> np.ndarray:
    # Forward propagation, suppose v0, w0, wd0, vd0 are all zero
    _, robot = forward_kinematics(q)

    for i in range(1, len(robot.body) + 1):
        R_inertia = utils.quat2rotation(robot.body[i].iquat)
        robot.body[i].I_body = R_inertia @ inerta2matrix(robot.body[i].inertia) @ R_inertia.T


    for i in range(1, len(robot.body) + 1):
        if i == 1:
            robot.body[i].w = np.array([0, 0, 0])
            robot.body[i].wd = np.array([0, 0, 0])
            robot.body[i].vd = np.array([0, 0, 0])
            robot.body[i].vdc = np.array([0, 0, 0])
        else :
            R = robot.body[i].R_local.T
            joint_axis = robot.body[i].joint_axis
            o = robot.body[i].o_local

            robot.body[i].w = R @ robot.body[i-1].w + qdot[i-2] * joint_axis
            robot.body[i].wd = R @ robot.body[i-1].wd + np.cross(robot.body[i].w, qdot[i-2] * joint_axis) + qddot[i-2] * joint_axis
            robot.body[i].vd = R @ (robot.body[i-1].vd + np.cross(robot.body[i-1].wd, o)) + np.cross(robot.body[i-1].w, np.cross(robot.body[i-1].w, o))
            robot.body[i].vdc = robot.body[i].vd + np.cross(robot.body[i].wd, robot.body[i].ipos) + np.cross(robot.body[i].w, np.cross(robot.body[i].w, robot.body[i].ipos))
    
    # Backward propagation
    for i in range(len(robot.body), 0, -1):
        m = robot.body[i].mass

        if i == len(robot.body):
            robot.body[i].F = m * robot.body[i].vdc 
            robot.body[i].N = robot.body[i].I_body @ robot.body[i].wd + np.cross(robot.body[i].w, robot.body[i].I_body @ robot.body[i].w)
            robot.body[i].f = robot.body[i].F - m * (robot.body[i].H_global[:3,:3].T @ g) + f_ext
            robot.body[i].tau = robot.body[i].N + tau + np.cross(robot.body[i].ipos, robot.body[i].f) + np.cross(f_pos - robot.body[i].ipos, f_ext)
        else:
            robot.body[i].F = m * robot.body[i].vdc 
            robot.body[i].N = robot.body[i].I_body @ robot.body[i].wd + np.cross(robot.body[i].w, robot.body[i].I_body @ robot.body[i].w)
            robot.body[i].f = robot.body[i].F + robot.body[i+1].R_local @ robot.body[i+1].f - m * robot.body[i].H_global[:3,:3].T @ g
            robot.body[i].tau = robot.body[i].N + robot.body[i+1].R_local @ robot.body[i+1].tau + np.cross(robot.body[i].ipos, robot.body[i].f) + np.cross(robot.body[i+1].o_local - robot.body[i].ipos, robot.body[i+1].R_local @ robot.body[i+1].f)

    tau = np.zeros((len(robot.body) - 1 ,))

    for i in range(2, len(robot.body) + 1):
        tau[i-2] = np.dot(robot.body[i].tau , robot.body[i].joint_axis)
    
    return tau

def RNEA(q: np.ndarray, u: np.ndarray):

    C = forward_backward_propagation(q, u, np.zeros_like(u), np.array([0, 0, 0]),
                                  np.zeros((3,)), np.zeros((3,)), np.zeros((3,)))

    CG = forward_backward_propagation(q, u, np.zeros_like(u), np.array([0, 0, -9.81]),
                                  np.zeros((3,)), np.zeros((3,)), np.zeros((3,)))
    G = CG - C

    M = np.zeros((len(u), len(u)))
    for i in range(len(u)):
        ud = np.zeros_like(u)
        ud[i] = 1.0
        M[:, i] = forward_backward_propagation(q, np.zeros_like(u), ud, np.array([0, 0, 0]),
                                      np.zeros((3,)), np.zeros((3,)), np.zeros((3,)))
             
        
    
    sol = SimpleNamespace()
    sol.C = C.reshape(-1, 1)
    sol.G = G.reshape(-1, 1)
    sol.M = M
    sol.CG = CG.reshape(-1, 1)
    return sol

    



