import numpy as np
import matplotlib.pyplot as plt
from kinematics import jacobian, ik



def joint_torques(theta1, theta2, l1, l2, F):
    F = np.array(F)
    J = np.array(jacobian(theta1, theta2, l1, l2))
    return J.T @ F

def plot_torques(l1, l2, F, save_path = None, show = True):
    d = np.logspace(-5, -0.3, 200)
    xs = (l1 + l2) - d
    y = 0.0
    tau_norm = []
    for x in xs:
        solution = ik(x, y, l1, l2)
        if solution is None:
            return None
        theta1, theta2 = solution
        tau = joint_torques(theta1, theta2, l1, l2, F)
        tau_norm.append(np.linalg.norm(tau))
    tau_norm = np.array(tau_norm)
    fig, ax = plt.subplots(figsize = (8, 8))
    ax.set_xscale('log')
    ax.set_yscale('log')
    slope, intercept = np.polyfit(np.log10(d), np.log10(tau_norm), 1)
    ax.plot(d, tau_norm, linewidth = 2, label = f'||tau|| (slope = {slope:.3f})')
    ax.plot(d, (10**intercept) * (d**slope), "--", label = "Fit d^slope")
    ax.grid(True, which = 'both', linestyle = ':', alpha = 0.7)
    ax.set_xlabel("Distance to boundary d (m)")
    ax.set_ylabel("Joint torque magnitude (N.m)")
    ax.set_title("Joint torque for a unit force along the arm vs. distance to the boundary")
    ax.legend()
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

def plot_duality_mirror(l1, l2, v, F, save_path = None, show = True):
    d = np.logspace(-5, -0.3, 200)
    xs = (l1 + l2) - d
    y = 0.0
    speeds = []
    torques = []
    for x in xs:
        solution = ik(x, y, l1, l2)
        if solution is None:
            raise ValueError(f"Point ({x}, {y}) is out of reach")
        theta1, theta2 = solution
        J = jacobian(theta1, theta2, l1, l2)
        speeds.append(np.linalg.norm(np.linalg.solve(J, v)))
        tau = joint_torques(theta1, theta2, l1, l2, F)
        torques.append(np.linalg.norm(tau))
    speeds = np.array(speeds)
    torques = np.array(torques)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (13, 5.5), sharex = True)
    mask = d < 0.05
    slope_v, intercept_v = np.polyfit(np.log10(d[mask]), np.log10(speeds[mask]), 1)
    slope_t, intercept_t = np.polyfit(np.log10(d[mask]), np.log10(torques[mask]), 1)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    ax1.grid(True, which = 'both', linestyle = ':', alpha = 0.6)
    ax2.grid(True, which = 'both', linestyle = ':', alpha = 0.6)
    ax1.plot(d, speeds, color = "tab:red", linewidth = 2.2, label = f"||theta_dot|| (slope = {slope_v:.3f})")
    ax1.plot(d[mask], (10**intercept_v) * (d[mask]**slope_v), '--', label = 'power-law fit (d < 0.05)')
    ax1.set_title('Kinematics: Joint Speed ||theta_dot|| (J^-1)')
    ax1.set_ylabel('||theta_dot|| (rad/s)')

    ax2.plot(d, torques, color = "tab:blue", linewidth = 2.2, label = f"||tau|| (slope = {slope_t:.3f})")
    ax2.plot(d[mask], (10**intercept_t) * (d[mask]**slope_t), '--', label = 'power-law fit (d < 0.05)')
    ax2.set_title('Statics: Joint Torque ||tau|| (J^T)')
    ax2.set_ylabel('||tau|| (N.m)')
    
    ax1.set_xlabel("Distance to singularity boundary d (m)")
    ax2.set_xlabel("Distance to singularity boundary d (m)")
    fig.suptitle("Velocity-Force Duality near Boundary Singularity", fontsize = 14, fontweight='bold')
    ax1.legend()
    ax2.legend()
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 200, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    plot_duality_mirror(1.0, 0.7, np.array([1.0, 0.0]), np.array([1.0, 0.0]))