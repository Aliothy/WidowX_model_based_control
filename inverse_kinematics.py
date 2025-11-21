# ME 594: Control of Robotic Arms & Legs  
# Spring 2025  
# Homework 5 
# Due: 02/16/2025  
# By: Daniel Torres & Luca Russo  

# Code created by Pranav Bhounsule
# Modified by Daniel Torres & Luca Russo

import numpy as np
import utility as utils
from forward_kinematics import forward_kinematics


def inverse_kinematics(q: np.ndarray, q_prev: np.ndarray, X_ref: np.ndarray, angle_rep: str = 'rot', lambda_reg: float = 0.01) -> np.ndarray:
    """Inverse kinematics function. This function computes the error between the current end-effector position 
    and orientation and the desired end-effector position and orientation. 
    The error is computed in the desired representation (quaternion, euler angles, or rotation matrix). The error is returned as a 6D vector.

    Args:
        q (np.ndarray): Degrees of freedom of the robot.
        X_ref (np.ndarray): The desired end-effector position and orientation. The format is [x_ref, y_ref, z_ref, phi_ref, theta_ref, psi_ref].
        angle_rep (str, optional): The representation of the orientation. It can be 'quat', 'euler', or 'rot'. Defaults to 'quat'.

    Returns:
        np.ndarray: The error between the current end-effector position and orientation and the desired end-effector position and orientation.
    """

    # unpack X_ref
    x_ref = X_ref[0]
    y_ref = X_ref[1]
    z_ref = X_ref[2]
    phi_ref = X_ref[3]
    theta_ref = X_ref[4]
    psi_ref = X_ref[5]

    sol, _ = forward_kinematics(q)
    # end-effector position and orientation
    py_end_eff_pos = sol.end_eff_pos
    py_end_eff_rot = sol.end_eff_rot

    x = py_end_eff_pos[0]
    y = py_end_eff_pos[1]
    z = py_end_eff_pos[2]
    
    if angle_rep == 'quat':
        quat_ref = utils.euler2quat(np.array([phi_ref,theta_ref,psi_ref]))
        py_end_eff_quat = utils.rotation2quat(py_end_eff_rot)
        
        dquat = np.zeros(4)
        for i in range(0,4):
            dquat[i] = py_end_eff_quat[i]-quat_ref[i]
        dpos = np.array([x - x_ref, y - y_ref, z - z_ref])
        error = np.concatenate((dpos, dquat[1:])) 
        
        return error
    elif angle_rep == 'euler':
        py_end_eff_euler = utils.rotation2euler(py_end_eff_rot)
        
        phi = py_end_eff_euler[0]
        theta = py_end_eff_euler[1]
        psi = py_end_eff_euler[2]
        
        dpos = np.array([x - x_ref, y - y_ref, z - z_ref])
        dangles = np.array([phi - phi_ref, theta - theta_ref, psi - psi_ref])
        error = np.concatenate((dpos, dangles)) 
       
        return error
    elif angle_rep == 'rot':
        R_ref = utils.euler2rotation(np.array([phi_ref,theta_ref,psi_ref]))
        
        #R*R_ref^T = eye(3)
        RRt = py_end_eff_rot@R_ref.T
        
        error = np.array([x - x_ref, y - y_ref, z - z_ref, RRt[0][0] - 1, RRt[1][1] - 1, RRt[2][2] - 1]) 
        return error
    else:
        raise ValueError("angle_rep must be 'quat', 'euler', or 'rot'.")