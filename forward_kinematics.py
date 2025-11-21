# ME 594: Control of Robotic Arms & Legs  
# Spring 2025  
# Homework 5 
# Due: 02/16/2025  
# By: Daniel Torres & Luca Russo  

# Code created by Pranav Bhounsule
# Modified by Daniel Torres & Luca Russo

import numpy as np
from robot_data_wx250s import robot, Robot
from types import SimpleNamespace
import utility as utils
from typing import Tuple

def forward_kinematics(q: np.ndarray) -> Tuple[SimpleNamespace, Robot]:
    """Compute forward kinematics of the WidowX 250S by Trossen Robotics.

    Args:
        q (np.ndarray): Joint angles [rad] of the robot.

    Returns:
        tuple: A tuple containing:
            - SimpleNamespace: A SimpleNamespace containing the forward kinematics results.
            - robot: The robot object.
    """
    for i in range(1,len(robot.body)+1):
        joint_axis = robot.body[i].joint_axis
        axis_id = np.argmax(np.abs(joint_axis))
        if i == 1:
            angle = 0
        else:
            angle = q[i-2]  # body_id goes from 1 to 7 but q goes from 0 to 5.

        R_q = utils.rotation(angle, axis_id)
        robot.body[i].R_local= R_q
        robot.body[i].o_local = robot.body[i].pos

        robot.body[i].H_local = np.block([
            [robot.body[i].R_local, robot.body[i].o_local.reshape(-1, 1)], #does 3x1
            [np.zeros((1, 3)), 1]
            ])

    temp = np.identity(4)
    for i in range(1,len(robot.body)+1):
        # Compute global transformation matrix
        robot.body[i].H_global = temp @ robot.body[i].H_local
        # Update temp for the next iteration
        temp = robot.body[i].H_global

    #this part need to be updated on case by case basis
    base = robot.body[1].H_global[:3,3]
    waist = robot.body[2].H_global[:3,3]
    shoulder = robot.body[3].H_global[:3,3]
    elbow = robot.body[4].H_global[:3,3]
    forearm_roll = robot.body[5].H_global[:3,3]
    wrist_angle = robot.body[6].H_global[:3,3]
    wrist_rotate = robot.body[7].H_global[:3,3]
    end_eff_pos_local = robot.params.end_eff_pos_local
    e = robot.body[7].H_global @ np.append(end_eff_pos_local, 1)
    e = e[:3]
    
    # for i in range(1, len(robot.body) + 1):
    #     print(f"Body {i}: {robot.body[i].name}")
    #     print("  Global transform:")
    #     for r in range(4):
    #         print("    ", end="")
    #         for c in range(4):
    #             print(f"{robot.body[i].H_global[r, c]:.3f} ", end="")
    #         print()
        

    w = 0.01
    h = 0.01
    l3 = robot.params.end_eff_pos_local[0]

    H07 = robot.body[7].H_global
    E_left1 = np.matmul(H07,np.array([l3, -w, 0, 1]))
    E_right1 = np.matmul(H07,np.array([l3, w, 0, 1]))
    E_left2 = np.matmul(H07,np.array([l3+h, -w, 0, 1]))
    E_right2 = np.matmul(H07,np.array([l3+h, w, 0, 1]))

    e_left1 = E_left1[0:2]
    e_right1 = E_right1[0:2]
    e_left2 = E_left2[0:2]
    e_right2 = E_right2[0:2]

    # Store in a SimpleNamespace
    sol = SimpleNamespace(
        base=np.array(base),
        waist=np.array(waist),
        shoulder=np.array(shoulder),
        elbow=np.array(elbow),
        forearm_roll=np.array(forearm_roll),
        wrist_angle=np.array(wrist_angle),
        wrist_rotate=np.array(wrist_rotate),
        end_eff_pos=np.array(e),
        end_eff_rot=np.array(H07[:3,:3]),
        e_left1=np.array(e_left1),
        e_right1 = np.array(e_right1),
        e_left2=np.array(e_left2),
        e_right2 = np.array(e_right2),
        )

    return sol, robot
