# 2dof-planar-arm-from-scratch
Kinematics, singularity analysis, and statics of a 2-DOF planar robotic arm in Python

## 1. Overview
This project is built form scratch with a complete mathematical model and simulating for a 2-DOF planar robotic arm (**l1 = 1.0, l2 = 0.7**) using **Python**, **NumPy** and **Matplotlib**, without relying in external robotics libraries. It covers forward and inverse kinematics, velocity_level trajectory tracking (*Resolved-Rate Control*), singularity analysis using the **Damped Least Square (DLS) method**, and velocity-force duality in statics.

## 2. Results

### Circular Trajectory Tracking
![Circle Trajectory](images/circle_arm.gif)
The end-effector accurately tracks a circular trajectory of radius **0.4 m** centered at **(1.0, 0.5)** using analytical inverse kinematics in the *elbow-up* configuration. Phase unwrapping (`np.unwrap`) is applied to eliminate **2π** discontinuities, ensuring smooth joint angle trajectories over the entire cycle.

### Workspace Manipulability
![Manipulability Map](images/manipulability_map.png)
The manipulability index **|det(J)| = l₁·l₂·|sin(θ₂)|** quantifies the arm's dexterity across its annular workspace (**0.3 m ≤ r ≤ 1.7 m**). Manipulability reaches its maximum (**|det(J)| = 0.7**) along the circle of radius **r = √(l₁² + l₂²) ≈ 1.22 m** (where the elbow angle **θ₂ = ±90°**) and vanishes at both the inner and outer singular boundaries.

### Velocity–Force Duality near Boundary Singularity
![Velocity-Force Duality](images/duality_mirror.png)
These mirror-symmetric log-log plots demonstrate the duality of the Jacobian matrix as the end-effector approaches the fully extended boundary (**d → 0**): the joint velocity required to maintain end-effector motion explodes following **d⁻⁰·⁵**, whereas the joint torque needed to resist a radial force drops to zero following **d⁺⁰·⁴⁹⁹** as the mechanical structure bears the load directly.

## 3. Project Structure

| File | Description |
| :--- | :--- |
| `kinematics.py` | Forward kinematics (`fk`), analytical inverse kinematics (`ik`), analytical and numerical Jacobian |
| `circle_trajectory.py` | Circular path generation, continuous joint angle unwrapping, and GIF animation |
| `resolved_rate.py` | Velocity-level trajectory tracking via Euler integration and proportional feedback gain $K$ |
| `singularity.py` | Workspace manipulability map, boundary singularity scaling, and Damped Least Squares (`dls_solve`) |
| `statics.py` | End-effector force to joint torque mapping (**τ = Jᵀ F**) and velocity–force mirror duality analysis |
| `test_kinematics.py` | Suite of 19 unit tests verifying FK/IK round-trips, SVD equivalence, power conservation, and virtual work |
| `make_figures.py` | Batch script to reproduce all 8 figures/GIFs into the `images/` directory |
| `requirements.txt` | Required Python dependencies (`numpy`, `matplotlib`, `pillow`) |

## 4. How to Run

1. Install the required dependencies:
  ```bash
pip install -r requirements.txt
```

Regenerate all figures into the images/ directory:
  ```bash
python make_figures.py
```

Run the unit test suite (prints **Good** when all 19 tests pass):
  ```bash
python test_kinematics.py
```

## 5. What I Learned
- **Forward & Inverse Kinematics (FK & IK)**: How to use arctan2 to solve analytical IK without quadrant ambiguity and cleanly separate the elbow-up and elbow-down geometric branches.
- **Trajectory Continuity**: Why raw inverse trigonometric outputs jump across the ±π boundary and how `np.unwrap` produces continuous joint commands.
- **Resolved-Rate Control & Integration Drift**: Pure open-loop Euler integration (`K = 0`) accumulates drift away from curved paths at larger time steps (`dt`).
- **Singularities & Damped Least Squares (DLS)**: Near workspace boundaries, the Jacobian becomes ill-conditioned and J⁻¹ drives joint speeds past motor limits; DLS strictly bounds peak joint velocity at **‖v‖ / (2λ)** in exchange for a controlled tracking error.
- **Statics & Velocity-Force Duality**: The principle of virtual work yields **τ = Jᵀ.F** - directions where the manipulator loses velocity capability (singularities) correspond directly to directions where external forces are supported without motor torque.

## 6. Limitations
- Motion is restricted to a 2D plane with 2 ideal revolute joints.
- Analysis is limited to kinematics and statics: link masses, moments of inertia, gravity, and joint friction are neglected.
- The static relation **τ = Jᵀ.F** holds only when the arm is stationary or moving quasi-statically (ignoring inertia, centrifugal, and Coriolis forces).







