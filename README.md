# 2dof-planar-arm-from-scratch
Kinematics, singularity analysis, and statics of a 2-DOF planar robotic arm in Python

## 1. Overview
This project is built form scratch with a complete mathematical model and simulating for a 2-DOF planar robotic arm with ***l1 = 1.0, l2 = 0.7*** using **Python**, **NumPy** and **Matplotlib**, without relying in external robotics libraries. It covers forward and inverse kinematics, velocity_level trajectory tracking (*Resolved-Rate Control*), singularity analysis using the **Damped Least Square (DLS) method**, and velocity-force duality in statics.

## 2. Results

### Circular Trajectory Tracking
![Circle Trajectory](images/circle_arm.gif)
the end-effector accurately tracks a circular trajectory of radius ***0.4 (m)*** centered at *(1.0, 0.5)* using analytical inverse kinematics in th e*elbow-up* configuration. Phase unwrapping (`np.unwrap`) is applied to eliminate 2pi discontinuties, ensuring smooth joint angle trajectories a=over the entire cycle.
