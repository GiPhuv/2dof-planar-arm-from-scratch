import os 
import numpy as np
from kinematics import plot_ik
from circle_trajectory import circle_points, plot_joint_angles, animate_circle
from resolved_rate import plot_drift
from singularity import plot_manipulability_map, plot_velocity_ll, compare_solvers, plot_dls
from statics import plot_duality_mirror

def main():
    out_dir = "images"
    os.makedirs(out_dir, exist_ok = True)
    l1, l2 = 1.0, 0.7
    plot_ik(1.0, 1.0, l1, l2, save_path = os.path.join(out_dir, "ik_two_solutions.png"), show = False)

    x, y = circle_points(1.0, 0.5, 0.4, 100)
    animate_circle(x, y, l1, l2, elbow_up = True, filename = os.path.join(out_dir, "circle_arm.gif"), show = False)
    plot_joint_angles(x, y, l1, l2, save_path = os.path.join(out_dir, "joint_angles.png"), show = False)

    plot_drift(l1, l2, 1.0, 0.5, 0.4, 1.0, 2 * np.pi, save_path = os.path.join(out_dir, "resolved_rate_drift.png"), show = False)
    plot_manipulability_map(l1, l2, 150, elbow_up = True, save_path = os.path.join(out_dir, "manipulability_map.png"), show = False)
    plot_velocity_ll(l1, l2, save_path = os.path.join(out_dir, "velocity_loglog.png"), show = False)

    d = np.logspace(-5, -0.3, 200)
    results = compare_solvers(l1, l2, [0.01, 0.05, 0.2, 0.3, 0.4], np.array([0.1, 0.0]), d)
    plot_dls(d, results, save_path = os.path.join(out_dir, "dls_comparison.png"), show = False)
    
    plot_duality_mirror(l1, l2, np.array([1.0, 0.0]), np.array([1.0, 0.0]), save_path = os.path.join(out_dir, "duality_mirror.png"), show = False)
    print("All figures generated in images")

if "__main__" == __name__:
    main()