import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import os
import utility as utils
from scipy.optimize import fsolve
from inverse_kinematics import inverse_kinematics
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
from jacobian import jacobian
from RNEA import RNEA
from joint_range_limiter import joint_range_limiter
import imageio
from OpenGL.GL import glReadPixels, GL_RGBA, GL_UNSIGNED_BYTE, glFinish


xml_path = 'wx250s/scene.xml' #xml file (assumes this is in the same folder as this file)
#xml_path = '../../mj_models/trossen_wx250s/scene_mocap.xml' #xml file (assumes this is in the same folder as this file)

global simend #simulation end time
simend = 5.0 #seconds
print_camera_config = 0 #set to 1 to print camera config
                        #this is useful for initializing view of the model)

# For callback functions
button_left = False
button_middle = False
button_right = False
lastx = 0
lasty = 0

flag_inset_cam = 1
class InsetCamera:
    def __init__(self, size=300,azimuth=0, elevation=90, distance=1, lookat=None):
        self.size = size
        self.azimuth = azimuth
        self.elevation = elevation
        self.distance = distance
        self.lookat = np.array(lookat if lookat is not None else [0, 0, 0])

def init_controller(model,data):
    global trajectories
    global Kp
    global Kd
    global pos_ref_col
    global quat_ref_col
    global pos_real_col
    global quat_real_col
    global q_ref_col
    global u_ref_col
    global q_real_col
    global u_real_col
    global vel_ref_col
    global acc_ref_col
    global quatd_ref_col
    global quatdd_ref_col
    global t0; global tm; global tf
    global X0_ref; global Xm_ref; global Xf_ref
    global quat0; global quatm; global quatf

    #reference (start)
    x0_ref = 0.4; y0_ref = 0.25; z0_ref = 0.02
    X0_ref = np.array([x0_ref, y0_ref, z0_ref])
    euler0 = np.array([0,0,0])
    quat0 = utils.euler2quat(euler0)
    t0 = 0.0

    xm_ref = 0.4; ym_ref = 0.0; zm_ref = 0.32
    Xm_ref = np.array([xm_ref, ym_ref, zm_ref])
    eulerm = np.array([0,0,-np.pi/4])
    quatm = utils.euler2quat(eulerm)
    tm = simend/2

    xf_ref = 0.4; yf_ref = -0.2; zf_ref = 0.32
    Xf_ref = np.array([xf_ref, yf_ref, zf_ref])
    eulerf = np.array([0,0,-np.pi/2])  
    quatf = utils.euler2quat(eulerf)
    tf = simend

    splinex = make_interp_spline([t0, tm, tf], [x0_ref, xm_ref, xf_ref], k=5, bc_type=([(2, 0), (4, 0)], [(2, 0), (4, 0)]))
    spliney = make_interp_spline([t0, tm, tf], [y0_ref, ym_ref, yf_ref], k=5, bc_type=([(2, 0), (4, 0)], [(2, 0), (4, 0)]))
    splinez = make_interp_spline([t0, tm, tf], [z0_ref, zm_ref, zf_ref], k=5, bc_type=([(2, 0), (4, 0)], [(2, 0), (4, 0)]))

    # First derivatives
    splinex_dot = splinex.derivative()
    spliney_dot = spliney.derivative()
    splinez_dot = splinez.derivative()

    # Second derivatives
    splinex_ddot = splinex_dot.derivative()
    spliney_ddot = spliney_dot.derivative()
    splinez_ddot = splinez_dot.derivative()

    # Quaternion interpolation using SLERP
    theta_1 = np.arccos(np.dot(quat0, quatm))
    theta_2 = np.arccos(np.dot(quatm, quatf))
    print('theta_1:', theta_1, 'theta_2:', theta_2)
    spline_quat = lambda t: (np.sin((1-(t - t0)/(tf-t0))*theta_2)/np.sin(theta_2)*quat0 + np.sin((t - t0)/(tf-t0)*theta_2)/np.sin(theta_2)*quatf)
    spline_quat_dot = lambda t: theta_2/(tf - t0)*((-np.cos((1-(t - t0)/(tf-t0))*theta_2)/np.sin(theta_2)*quat0 + np.cos((t - t0 )/(tf-t0)*theta_2)/np.sin(theta_2)*quatf))
    spline_quat_ddot = lambda t: -theta_2**2/(tf - t0)**2*spline_quat(t)

    #print quaternions trajectories 
    # time_vec = np.linspace(0, simend, 100)
    # quat_traj = np.array([spline_quat(t) for t in time_vec])
    # quat_dot_traj = np.array([spline_quat_dot(t) for t in time_vec])
    # quat_ddot_traj = np.array([spline_quat_ddot(t) for t in time_vec])
    # plt.figure()
    # plt.plot(time_vec, quat_traj)
    # plt.title('Quaternion Trajectories')
    # plt.xlabel('Time [s]')
    # plt.ylabel('Quaternion Components')
    # plt.legend(['q0', 'q1', 'q2', 'q3'])
    # plt.figure()
    # plt.plot(time_vec, quat_dot_traj)
    # plt.title('Quaternion Derivative Trajectories')
    # plt.xlabel('Time [s]')
    # plt.ylabel('Quaternion Derivative Components')
    # plt.legend(['q0_dot', 'q1_dot', 'q2_dot', 'q3_dot'])
    # plt.figure()
    # plt.plot(time_vec, quat_ddot_traj)
    # plt.title('Quaternion Second Derivative Trajectories')
    # plt.xlabel('Time [s]')
    # plt.ylabel('Quaternion Second Derivative Components')
    # plt.legend(['q0_ddot', 'q1_ddot', 'q2_ddot', 'q3_ddot'])
    # plt.show()

    trajectories = {

        'x': splinex,
        'y': spliney,
        'z': splinez,
        'x_dot': splinex_dot,
        'y_dot': spliney_dot,
        'z_dot': splinez_dot,
        'x_ddot': splinex_ddot,
        'y_ddot': spliney_ddot,
        'z_ddot': splinez_ddot,
        'quat': spline_quat,
        'quat_dot': spline_quat_dot,
        'quat_ddot': spline_quat_ddot,
        
        }
    
    Kp = np.diag([5000, 5000, 5000, 5000, 5000, 5000])
    Kd = np.diag([2000, 2000, 2000, 2000, 2000, 2000])

    pos_ref_col = []
    quat_ref_col = []
    q_ref_col = []
    u_ref_col = []
    q_real_col = []
    u_real_col = []
    vel_ref_col = []
    acc_ref_col = []
    quatd_ref_col = []
    quatdd_ref_col = []

    # set the robot to the initial configuration
    q = np.array([0, 0, 0, 0, 0, 0])
    q_prev = q.copy()
    euler = utils.quat2euler(quat0)
    X_ref = np.array([x0_ref,y0_ref,z0_ref,euler[0],euler[1],euler[2]])
    q,info,ier,msg = fsolve(inverse_kinematics,q,(q_prev,X_ref,'euler',0.01),full_output=True)
    q_limited = joint_range_limiter(q)

    data.qpos[:6] = q_limited.copy()
    data.qpos[6:] = [0.03, -0.03]
    data.qvel = np.zeros((model.nv,))
    mj.mj_forward(model, data)

    pass

def controller(model, data):

    #HINT 4:
    # 0) The joint position  and joint velocity is in data.qpos and data.qvel
    joint_pos = data.qpos[:6].copy()
    joint_vel = data.qvel[:6].copy()

    # 1) Compute cartesian position, velocity, acceleration using splines/quintic polynomial
    pos = np.array([trajectories['x'](data.time), trajectories['y'](data.time), trajectories['z'](data.time)])
    vel = np.array([trajectories['x_dot'](data.time), trajectories['y_dot'](data.time), trajectories['z_dot'](data.time)])
    acc = np.array([trajectories['x_ddot'](data.time), trajectories['y_ddot'](data.time), trajectories['z_ddot'](data.time)])

    # 2) Compute quat, quat_dot, quat_doubledot using SLERP
    quat = np.array(trajectories['quat'](data.time)) 
    quat_dot = np.array(trajectories['quat_dot'](data.time))
    quat_doubledot = np.array(trajectories['quat_ddot'](data.time))

    # 3) Compute omega_world, angular_acceleration_world from quat, quat_dot, quat_doubledot using quat2angvelWorld and quat2angaccWorld in utility
    omega_world = utils.quat2angvelWorld(quat, quat_dot)
    angular_acceleration_world = utils.quat2angaccWorld(quat, quat_dot, quat_doubledot)

    # 4) Compute q_ref using IK (fsolve) and euler angles
    if len(q_ref_col) == 0:
        q = np.array([0, 0, 0, 0, 0, 0])
        q_prev = q.copy()
    else:
        q = q_ref_col[-1].copy()
        q_prev = q_ref_col[-2].copy() if len(q_ref_col) > 1 else q_ref_col[-1].copy()
    euler = utils.quat2euler(quat)
    X_ref = np.array([pos[0],pos[1],pos[2],euler[0],euler[1],euler[2]])
    q,info,ier,msg = fsolve(inverse_kinematics,q,args=(q_prev,X_ref,'euler',0.01),full_output=True)
    q_limited = joint_range_limiter(q)
    q_ref = q_limited.copy()

    # 5) Compute u_ref using Jacobian_inverse times [velocity; omega_world]
    sol, _ = jacobian(q, pos, 7)
    J = np.concatenate((sol.Jv, sol.Jw), axis=0)
    J_inv = np.linalg.inv(J)
    u_ref = J_inv @ np.concatenate((vel, omega_world))

    # 6) Compute udot_ref using Jacobian_inverse times [acceleration; angular_acceleration_world] %NOTE this ignores the Jdot term
    udot_ref = J_inv @ np.concatenate((acc, angular_acceleration_world), axis=0)
    
    # 7) Compute M, C, G
    sol = RNEA(q_ref, u_ref)
    M = sol.M
    C = sol.C
    G = sol.G

    M_mj = np.zeros((model.nv, model.nv ))
    mj.mj_fullM(model, M_mj, data.qM)

    M_mj = M_mj[:6,:6]
    C_G = data.qfrc_bias[:6].copy()
    # 8) For feedforward+feedback, tau is a function of M, C, G, q_ref, u_ref, udot_ref, data.qpos, data,qvel
    data.ctrl[:6] = M @ (udot_ref + Kd @ (u_ref - joint_vel) + Kp @ (q_ref - joint_pos)) + C.flatten() + G.flatten()
    
    # data.ctrl[:6] = np.zeros((6,))

    #put the controller here. This function is called inside the simulation.
    pos_ref_col.append(pos.copy())
    quat_ref_col.append(quat.copy())
    q_ref_col.append(q_ref.copy())
    u_ref_col.append(u_ref.copy())
    q_real_col.append(joint_pos.copy())
    u_real_col.append(joint_vel.copy())
    vel_ref_col.append(vel.copy())
    acc_ref_col.append(acc.copy())
    quatd_ref_col.append(quat_dot.copy())
    quatdd_ref_col.append(quat_doubledot.copy())
    
    pass

def keyboard(window, key, scancode, act, mods):
    if act == glfw.PRESS and key == glfw.KEY_BACKSPACE:
        mj.mj_resetData(model, data)
        mj.mj_forward(model, data)

def mouse_button(window, button, act, mods):
    # update button state
    global button_left
    global button_middle
    global button_right

    button_left = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS)
    button_middle = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS)
    button_right = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS)

    # update mouse position
    glfw.get_cursor_pos(window)

def mouse_move(window, xpos, ypos):
    # compute mouse displacement, save
    global lastx
    global lasty
    global button_left
    global button_middle
    global button_right

    dx = xpos - lastx
    dy = ypos - lasty
    lastx = xpos
    lasty = ypos

    # no buttons down: nothing to do
    if (not button_left) and (not button_middle) and (not button_right):
        return

    # get current window size
    width, height = glfw.get_window_size(window)

    # get shift key state
    PRESS_LEFT_SHIFT = glfw.get_key(
        window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
    PRESS_RIGHT_SHIFT = glfw.get_key(
        window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
    mod_shift = (PRESS_LEFT_SHIFT or PRESS_RIGHT_SHIFT)

    # determine action based on mouse button
    if button_right:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_MOVE_H
        else:
            action = mj.mjtMouse.mjMOUSE_MOVE_V
    elif button_left:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_ROTATE_H
        else:
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
    else:
        action = mj.mjtMouse.mjMOUSE_ZOOM

    mj.mjv_moveCamera(model, action, dx/height,
                      dy/height, scene, cam)

def scroll(window, xoffset, yoffset):
    action = mj.mjtMouse.mjMOUSE_ZOOM
    mj.mjv_moveCamera(model, action, 0.0, -0.05 *
                      yoffset, scene, cam)

#get the full path
dirname = os.path.dirname(__file__)
abspath = os.path.join(dirname + "/" + xml_path)
xml_path = abspath

# MuJoCo data structures
model = mj.MjModel.from_xml_path(xml_path)  # MuJoCo model
data = mj.MjData(model)                # MuJoCo data
cam = mj.MjvCamera()                        # Abstract camera
opt = mj.MjvOption()                        # visualization options

# Init GLFW, create window, make OpenGL context current, request v-sync
glfw.init()
window = glfw.create_window(1200, 900, "Demo", None, None)
glfw.make_context_current(window)
glfw.swap_interval(1)

# initialize visualization data structures
mj.mjv_defaultCamera(cam)
mj.mjv_defaultOption(opt)
scene = mj.MjvScene(model, maxgeom=10000)
context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)

# install GLFW mouse and keyboard callbacks
glfw.set_key_callback(window, keyboard)
glfw.set_cursor_pos_callback(window, mouse_move)
glfw.set_mouse_button_callback(window, mouse_button)
glfw.set_scroll_callback(window, scroll)

# Example on how to set camera configuration
# cam.azimuth = 90
# cam.elevation = -45
# cam.distance = 2
# cam.lookat = np.array([0.0, 0.0, 0])
##cam.azimuth = -177.53169145640405 ; cam.elevation = -27.265917875071533 ; cam.distance =  1.2369838995651359
#cam.lookat =np.array([ 0.0 , 0.1 , 0.1 ])
cam.azimuth = 171.04537153187712 ; cam.elevation = -22.225781156321535 ; cam.distance =  1.2369838995651359
cam.lookat =np.array([ 0.0 , 0.1 , 0.1 ])

#a) initialize inset_cameras
inset_cameras = []
# inset_cameras.append(InsetCamera())  # Default values (side view) az=0, el=+/-90, top view
inset_cameras.append(InsetCamera(azimuth=0, elevation=-90, distance=1.25,lookat=[0.25,-0.1, 0]))  # side view (looking at -y) has el=0
# inset_cameras.append(InsetCamera(azimuth=-90, elevation=0, distance=1.25, lookat=[0.3, 0, 0.3]))  # side view (looking at -x) has el=0
# inset_cameras.append(InsetCamera(azimuth=225, elevation=45, distance=1.5, lookat=[0, 0, 0]))  # perspective

inset_cameras[0].size = 400
# inset_cameras[1].size = 300
# inset_cameras[2].size = 400
# inset_cameras[3].size = 300

if (flag_inset_cam==1):
    # Create MjvCamera instances for each inset camera
    inset_mjv_cams = [mj.MjvCamera() for _ in range(len(inset_cameras))]

    # Initialize and configure each inset camera using values from `InsetCamera` instances
    for i, (mjv_cam, inset_cam) in enumerate(zip(inset_mjv_cams, inset_cameras)):
        mj.mjv_defaultCamera(mjv_cam)
        mjv_cam.azimuth = inset_cam.azimuth
        mjv_cam.elevation = inset_cam.elevation
        mjv_cam.distance = inset_cam.distance
        mjv_cam.lookat = inset_cam.lookat

# initialize the controller
init_controller(model,data)


# set the controller
mj.set_mjcb_control(controller)

# # 1) End-effector site
site_id = model.site("attachment_site").id
#
# # 2) Name of bodies we wish to apply gravity compensation to.
# #we have not included the body called "base"
body_names = [
"wx250s/shoulder_link",
"wx250s/upper_arm_link",
"wx250s/upper_forearm_link",
"wx250s/lower_forearm_link",
"wx250s/wrist_link",
"wx250s/gripper_link",
"wx250s/left_finger_link",
"wx250s/right_finger_link"
]
body_ids = [model.body(name).id for name in body_names]
# #print(body_ids)
# model.body_gravcomp[body_ids] = 1.0
#
# # 3) Joint / actuators have the same names
joint_names = [
"waist" ,
"shoulder",
"elbow",
"forearm_roll",
"wrist_angle",
"wrist_rotate",
"left_finger",
"right_finger"
]
#
# #4) Joint ids
joint_ids = np.array([model.joint(name).id for name in joint_names])
#

actuator_names = [
"waist" ,
"shoulder",
"elbow",
"forearm_roll",
"wrist_angle",
"wrist_rotate",
"gripper",
]
# # 5) Note that actuator names are the same as joint names in this case.
actuator_ids = np.array([model.actuator(name).id for name in actuator_names])
#
# # 6) Initial joint configuration saved as a keyframe in the XML file.
key_id = model.key("home").id
key_qpos = model.key_qpos[key_id]  #Access qpos
#key_ctrl = model.key_ctrl[key_id] #Access ctrl

#7) mocap id
#get the mocap id of reference
mocap_id = model.body("reference").mocapid[0]
# #mocap_pos = data.mocap_pos[mocap_id]


#guess for IK (feel free to change)
q = np.array([0, 0, 0, 0, 0, 0])
pos_real = []
quat_real = []
# create video writer (change filename/fps as desired)
video_writer = imageio.get_writer('sim_video.mp4', fps=30, codec='libx264')

while not glfw.window_should_close(window):
    time_prev = data.time

    while (data.time - time_prev < 1.0/60.0):

        pos_real.append(data.site_xpos[site_id].copy())
        quat_real.append(utils.rotation2quat(data.site_xmat[site_id].reshape(3,3)).copy())
        mj.mj_step(model, data)  

        for i in range(0,4):
            data.mocap_quat[mocap_id,i] = quat_ref_col[-1][i]
            if (i<3):
                data.mocap_pos[mocap_id,i] = pos_ref_col[-1][i]     


    if (data.time>=simend):
        break

    # get framebuffer viewport
    viewport_width, viewport_height = glfw.get_framebuffer_size(
        window)
    viewport = mj.MjrRect(0, 0, viewport_width, viewport_height)

    #print camera configuration (help to initialize the view)
    if (print_camera_config==1):
        print('cam.azimuth =',cam.azimuth,';','cam.elevation =',cam.elevation,';','cam.distance = ',cam.distance)
        print('cam.lookat =np.array([',cam.lookat[0],',',cam.lookat[1],',',cam.lookat[2],'])')
        print('inset_cameras.append(InsetCamera(azimuth=',cam.azimuth,',elevation=',cam.elevation,\
               ',distance=',cam.distance,',lookat=[',cam.lookat[0],',',cam.lookat[1],',',cam.lookat[2],'])')

    # Update scene and render
    mj.mjv_updateScene(model, data, opt, None, cam,
                       mj.mjtCatBit.mjCAT_ALL.value, scene)
    mj.mjr_render(viewport, scene, context)

    #b) show the cameras in the display
    if (flag_inset_cam==1):
        for i, mjv_cam in enumerate(inset_mjv_cams):

            if i == 3:  # Top Left
                inset_x = 10
                inset_y = viewport_height - inset_cameras[i].size - 10
            elif i == 2:  # Bottom Left
                inset_x = 10
                inset_y = 10
            elif i == 1:  # Bottom Right
                inset_x = viewport_width - inset_cameras[i].size - 10
                inset_y = 10
            else:  # Default to Top Right
                inset_x = viewport_width - inset_cameras[i].size - 10
                inset_y = viewport_height - inset_cameras[i].size - 10

            # Define inset viewport
            inset_viewport = mj.MjrRect(inset_x, inset_y, inset_cameras[i].size, inset_cameras[i].size)

            # Update scene for the inset camera
            mj.mjv_updateScene(model, data, opt, None, mjv_cam, mj.mjtCatBit.mjCAT_ALL.value, scene)

            # Render each inset
            mj.mjr_render(inset_viewport, scene, context)


    # --- capture framebuffer to video ---
    glFinish()  # ensure all GL rendering commands are done

    # read pixels from bottom-left corner (0,0) width x height
    pixels = glReadPixels(0, 0, viewport_width, viewport_height, GL_RGBA, GL_UNSIGNED_BYTE)

    # convert bytes to numpy array, reshape and flip vertically
    img = np.frombuffer(pixels, dtype=np.uint8).reshape(viewport_height, viewport_width, 4)
    img = np.flipud(img)               # OpenGL origin is bottom-left
    img = img[:, :, :3]                # drop alpha channel -> RGB

    video_writer.append_data(img)
    # --- end capture ---
    # swap OpenGL buffers (blocking call due to v-sync)
    glfw.swap_buffers(window)

    # process pending GUI events, call GLFW callbacks
    glfw.poll_events()

glfw.terminate()

print("Length of pos_real:", len(pos_real))
video_writer.close()
print("Saved video to sim_video.mp4")
# plot the results
fig, axs = plt.subplots(2, 4, figsize=(12, 8))
fig.suptitle('End-effector position and orientation', fontsize=16)

# Position plots
axs[0, 0].plot([p[0] for p in pos_ref_col], label='X_ref', linestyle='--', color='green')
axs[0, 0].plot([p[0] for p in pos_real], label='X_real', linewidth=3, alpha=0.5, color='green')
axs[0, 0].plot([v[0] for v in vel_ref_col], label='X_vel', linestyle='--', color='blue')
axs[0, 0].plot([a[0] for a in acc_ref_col], label='X_acc', linestyle='--', color='red')
axs[0, 0].set_title('X Position')
axs[0, 0].legend()
axs[0, 0].grid(True)

axs[0, 1].plot([p[1] for p in pos_ref_col], label='Y_ref', linestyle='--', color='green')
axs[0, 1].plot([p[1] for p in pos_real], label='Y_real', linewidth=3, alpha=0.5, color='green')
axs[0, 1].plot([v[1] for v in vel_ref_col], label='Y_vel', linestyle='--', color='blue')
axs[0, 1].plot([a[1] for a in acc_ref_col], label='Y_acc', linestyle='--', color='red')
axs[0, 1].set_title('Y Position')
axs[0, 1].legend()
axs[0, 1].grid(True)

axs[0, 2].plot([p[2] for p in pos_ref_col], label='Z_ref', linestyle='--', color='green')
axs[0, 2].plot([p[2] for p in pos_real], label='Z_real', linewidth=3, alpha=0.5, color='green')
axs[0, 2].plot([v[2] for v in vel_ref_col], label='Z_vel', linestyle='--', color='blue')
axs[0, 2].plot([a[2] for a in acc_ref_col], label='Z_acc', linestyle='--', color='red')
axs[0, 2].set_title('Z Position')
axs[0, 2].legend()
axs[0, 2].grid(True)

# Orientation plots
axs[1, 0].plot([q[0] for q in quat_ref_col], label='Quat_ref', linestyle='--', color='green')
axs[1, 0].plot([q[0] for q in quat_real], label='Quat_real', linewidth=3, alpha=0.5, color='green')
axs[1, 0].plot([qd[0] for qd in quatd_ref_col], label='Quat_vel', linestyle='--', color='blue')
axs[1, 0].plot([qd[0] for qd in quatdd_ref_col], label='Quat_acc', linestyle='--', color='red')
axs[1, 0].set_title('Quaternion W')
axs[1, 0].legend()
axs[1, 0].grid(True)

axs[1, 1].plot([q[1] for q in quat_ref_col], label='Quat_ref', linestyle='--', color='green')
axs[1, 1].plot([q[1] for q in quat_real], label='Quat_real', linewidth=3, alpha=0.5, color='green')
axs[1, 1].plot([qd[1] for qd in quatd_ref_col], label='Quat_vel', linestyle='--', color='blue')
axs[1, 1].plot([qd[1] for qd in quatdd_ref_col], label='Quat_acc', linestyle='--', color='red')
axs[1, 1].set_title('Quaternion X')
axs[1, 1].legend()
axs[1, 1].grid(True)

axs[1, 2].plot([q[2] for q in quat_ref_col], label='Quat_ref', linestyle='--', color='green')
axs[1, 2].plot([q[2] for q in quat_real], label='Quat_real', linewidth=3, alpha=0.5, color='green')
axs[1, 2].plot([qd[2] for qd in quatd_ref_col], label='Quat_vel', linestyle='--', color='blue')
axs[1, 2].plot([qd[2] for qd in quatdd_ref_col], label='Quat_acc', linestyle='--', color='red')
axs[1, 2].set_title('Quaternion Y')
axs[1, 2].legend()
axs[1, 2].grid(True)

axs[1, 3].plot([q[3] for q in quat_ref_col], label='Quat_ref', linestyle='--', color='green')
axs[1, 3].plot([q[3] for q in quat_real], label='Quat_real', linewidth=3, alpha=0.5, color='green')
axs[1, 3].plot([qd[3] for qd in quatd_ref_col], label='Quat_vel', linestyle='--', color='blue')
axs[1, 3].plot([qd[3] for qd in quatdd_ref_col], label='Quat_acc', linestyle='--', color='red')
axs[1, 3].set_title('Quaternion Z')
axs[1, 3].legend()
axs[1, 3].grid(True)

plt.tight_layout()

fig2, axs2 = plt.subplots(4, 3, figsize=(12, 8))
fig2.suptitle('End-effector position and orientation', fontsize=16)

# Joint position plots
axs2[0, 0].plot([q[0] for q in q_ref_col], label='Q_ref', linestyle='--', color='green')
axs2[0, 0].plot([q[0] for q in q_real_col], label='Q_real', linewidth=3, alpha=0.5, color='green')
axs2[0, 0].set_title('Joint 1 Position')
axs2[0, 0].legend()
axs2[0, 0].grid(True)

axs2[0, 1].plot([q[1] for q in q_ref_col], label='Q_ref', linestyle='--', color='green')
axs2[0, 1].plot([q[1] for q in q_real_col], label='Q_real', linewidth=3, alpha=0.5, color='green')
axs2[0, 1].set_title('Joint 2 Position')
axs2[0, 1].legend()
axs2[0, 1].grid(True)

axs2[0, 2].plot([q[2] for q in q_ref_col], label='Q_ref', linestyle='--', color='green')
axs2[0, 2].plot([q[2] for q in q_real_col], label='Q_real', linewidth=3, alpha=0.5, color='green')
axs2[0, 2].set_title('Joint 3 Position')
axs2[0, 2].legend()
axs2[0, 2].grid(True)

axs2[1, 0].plot([q[3] for q in q_ref_col], label='Q_ref', linestyle='--', color='green')
axs2[1, 0].plot([q[3] for q in q_real_col], label='Q_real', linewidth=3, alpha=0.5, color='green')
axs2[1, 0].set_title('Joint 4 Position')
axs2[1, 0].legend()
axs2[1, 0].grid(True)

axs2[1, 1].plot([q[4] for q in q_ref_col], label='Q_ref', linestyle='--', color='green')
axs2[1, 1].plot([q[4] for q in q_real_col], label='Q_real', linewidth=3, alpha=0.5, color='green')
axs2[1, 1].set_title('Joint 5 Position')
axs2[1, 1].legend()
axs2[1, 1].grid(True)

axs2[1, 2].plot([q[5] for q in q_ref_col], label='Q_ref', linestyle='--', color='green')
axs2[1, 2].plot([q[5] for q in q_real_col], label='Q_real', linewidth=3, alpha=0.5, color='green')
axs2[1, 2].set_title('Joint 6 Position')
axs2[1, 2].legend()
axs2[1, 2].grid(True)

# Joint velocity plots
axs2[2, 0].plot([u[0] for u in u_ref_col], label='U_ref', linestyle='--', color='green')
axs2[2, 0].plot([u[0] for u in u_real_col], label='U_real', linewidth=3, alpha=0.5, color='green')
axs2[2, 0].set_title('Joint 1 Velocity')
axs2[2, 0].legend()
axs2[2, 0].grid(True)

axs2[2, 1].plot([u[1] for u in u_ref_col], label='U_ref', linestyle='--', color='green')
axs2[2, 1].plot([u[1] for u in u_real_col], label='U_real', linewidth=3, alpha=0.5, color='green')
axs2[2, 1].set_title('Joint 2 Velocity')
axs2[2, 1].legend()
axs2[2, 1].grid(True)

axs2[2, 2].plot([u[2] for u in u_ref_col], label='U_ref', linestyle='--', color='green')
axs2[2, 2].plot([u[2] for u in u_real_col], label='U_real', linewidth=3, alpha=0.5, color='green')
axs2[2, 2].set_title('Joint 3 Velocity')
axs2[2, 2].legend()
axs2[2, 2].grid(True)

axs2[3, 0].plot([u[3] for u in u_ref_col], label='U_ref', linestyle='--', color='green')
axs2[3, 0].plot([u[3] for u in u_real_col], label='U_real', linewidth=3, alpha=0.5, color='green')
axs2[3, 0].set_title('Joint 4 Velocity')
axs2[3, 0].legend()
axs2[3, 0].grid(True)

axs2[3, 1].plot([u[4] for u in u_ref_col], label='U_ref', linestyle='--', color='green')
axs2[3, 1].plot([u[4] for u in u_real_col], label='U_real', linewidth=3, alpha=0.5, color='green')
axs2[3, 1].set_title('Joint 5 Velocity')
axs2[3, 1].legend()
axs2[3, 1].grid(True)

axs2[3, 2].plot([u[5] for u in u_ref_col], label='U_ref', linestyle='--', color='green')
axs2[3, 2].plot([u[5] for u in u_real_col], label='U_real', linewidth=3, alpha=0.5, color='green')
axs2[3, 2].set_title('Joint 6 Velocity')
axs2[3, 2].legend()
axs2[3, 2].grid(True)

plt.tight_layout()
plt.show()

