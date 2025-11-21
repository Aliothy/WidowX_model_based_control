WidowX_model_based_control
==========================
## Demo video

[![Demo: real-time trajectory controller](sim_video.gif)](sim_video.mp4)

If the GIF doesn't render, open or download the MP4: [sim_video.mp4](sim_video.mp4)

==========================

Repository for model-based control utilities and MuJoCo demos for the WidowX 250S robotic arm.

**Files**
- `forward_kinematics.py`: Compute the robot's forward kinematics and return global transforms and end-effector pose.
- `inverse_kinematics.py`: Compute end-effector pose error in several angle representations (quat, euler, rot) for IK.
- `jacobian.py`: Build the spatial Jacobian (linear and angular parts) for a given point on the kinematic chain.
- `joint_range_limiter.py`: Enforce per-joint range limits and normalize angles into valid ranges.
- `RNEA.py`: Recursive Newton-Euler algorithm to compute inertia matrix, Coriolis, and gravity terms (M, C, G).
- `robot_data_wx250s.py`: Robot model and body definitions (mass, inertia, joint axes, link geometry parameters).
- `utility.py`: Math helpers for rotations, quaternions, conversions, and other small utilities used across modules.
- `mj_wx250s_traj_control_cart.py`: Main MuJoCo demo that runs the real-time trajectory controller (this is the primary runnable file).
- `mj_wx250s_traj_gen_cart.py`: Trajectory-generation demo and helpers used to produce reference trajectories for the controller.
- `wx250s/scene.xml`: MuJoCo model XML for the WidowX 250S used by the demos.
- `wx250s/wx250s_mocap.xml` and `wx250s/assets/`: Alternative model and asset files referenced by the scenes.

**Quick Start — Run the demo**

- Prerequisites: Python 3.8+, MuJoCo and the Python MuJoCo bindings, and the following Python packages: `numpy`, `scipy`, `imageio`, and a GLFW binding compatible with MuJoCo.
- Example setup (adjust for your MuJoCo installation and platform):

	```bash
	python3 -m venv .venv
	source .venv/bin/activate
	pip install -U pip
	pip install numpy scipy imageio glfw mujoco mujoco-glfw
	```

- Ensure MuJoCo is installed and licensed on your machine and that any required environment variables (such as `MUJOCO_PY_MUJOCO_PATH` or the upstream MuJoCo library paths) are set according to your MuJoCo install method.
- To run the real-time trajectory control demo (opens a MuJoCo window):

	```bash
	python3 mj_wx250s_traj_control_cart.py
	```

- The controller script will create a window, step MuJoCo, and record a video file `sim_video.mp4` in the working directory while running.


