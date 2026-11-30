import numpy as np
import matplotlib.pyplot as plt
from kinematics import ik, jacobian

def manipulability_map(l1, l2, n, elbow_up = True):
    xs = np.linspace(-(l1 + l2), l1 + l2, n)
    X, Y = np.meshgrid(xs, xs)
    W = np.full(X.shape, np.nan)
    for i in range(len(X)):
        for j in range(len(Y)):
            Wij = manipulability_at(X[i, j], Y[i, j], l1, l2, elbow_up)
            W[i, j] = Wij
    return X, Y, W

def manipulability_at(x, y, l1, l2, elbow_up = True):
    solution = ik(x, y, l1, l2, elbow_up)
    if solution is None:
        return np.nan
    theta1, theta2 = solution
    det_J = np.linalg.det(jacobian(theta1, theta2, l1, l2))
    return abs(det_J)

def plot_manipulability_map(l1, l2, n, elbow_up = True, save_path = None, show = True):
    X, Y, W = manipulability_map(l1, l2, n, elbow_up)
    fig, ax = plt.subplots(figsize = (6, 6))
    mesh = ax.pcolormesh(X, Y, W, shading = "auto")
    fig.colorbar(mesh, ax = ax, label = "|detJ|")
    angle = np.linspace(0, 2 * np.pi, 200)
    for r in [l1 + l2, abs(l1 - l2)]:
        ax.plot(r * np.cos(angle), r * np.sin(angle), "k--")
    ax.set_aspect("equal", adjustable='box')
    ax.set_title("Manipulability |detJ| over the workspace")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

def analyze_singularity(l1, l2):
    x_start = 0.5 * (l1 + l2)
    x_end = l1 + l2 - 1e-4
    xs = np.linspace(x_start, x_end, 200)
    y = 0.0
    v = np.array([0.1, 0.0])
    speeds = []
    det_abs = []
    for x in xs:
        solution = ik(x, y, l1, l2, elbow_up = True)
        if solution is None:
            raise ValueError(f"Point ({x}, {y}) is out of reach")
        theta1, theta2 = solution
        J = jacobian(theta1, theta2, l1, l2)
        theta_dot = np.linalg.solve(J, v)
        speeds.append(np.linalg.norm(theta_dot))
        det_abs.append(abs(np.linalg.det(J)))
    return xs, np.array(speeds), np.array(det_abs)

def plot_as(l1, l2, save_path = None, show = True):
    xs, speeds, det_abs = analyze_singularity(l1, l2)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize = (8, 8), sharex = True)
    ax1.plot(xs, speeds, 'b-', linewidth = 2, label = '||theta_dot|| (rad/s)')
    ax1.set_yscale('log')
    ax1.axhline(20.0, color ='r', linestyle = '--', linewidth = 1.5, label = 'Motor Limit (20 rad/s)')
    ax1.legend()
    ax1.set_xlabel('x (m)')
    ax1.set_ylabel('theta_dot (rad/s)')
    ax1.set_title("Joint vertical explosion near workspace singularity")
    ax1.grid(True, which = 'both', linestyle = '--', alpha = 0.5)

    invariant = speeds * det_abs
    ax2.plot(xs, invariant, 'g-', linewidth = 2, label = '||theta_dot|| * |det(J)|')
    ax2.set_ylim(0, 0.3)
    ax2.set_xlabel('x (m)')
    ax2.set_ylabel('|theta_dot| * |detJ|')
    ax2.grid(True, which = 'both', linestyle = '--', alpha = 0.5)
    ax2.legend()

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

def analyze_singularity_ll(l1, l2):
    d = np.logspace(-5, -0.3, 200)
    xs = l1 + l2 - d
    y = 0.0
    v = np.array([0.1, 0.0])
    speeds = []
    for x in xs:
        solution = ik(x, y, l1, l2, elbow_up = True)
        if solution is None:
            raise ValueError(f"Point ({x}, {y}) is out of reach")
        theta1, theta2 = solution
        J = jacobian(theta1, theta2, l1, l2)
        theta_dot = np.linalg.solve(J, v)
        speeds.append(np.linalg.norm(theta_dot))
    return np.array(d), np.array(speeds)

def plot_velocity_ll(l1, l2, save_path = None, show = True):
    d, speeds = analyze_singularity_ll(l1, l2)
    slope, intercept = np.polyfit(np.log10(d[:40]), np.log10(speeds[:40]), 1)
    print(f"Slope: {slope:.4f}")
    fig, ax = plt.subplots(figsize = (6, 6))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.plot(d, speeds, 'b-', linewidth = 2, label = '||theta_dot|| (actual)')
    fit_line = 10**(intercept + slope * np.log10(d))
    ax.plot(d, fit_line, 'r--', linewidth = 1.5, label = 'Power-law fit')
    ax.set_xlabel('Distance to boundary d = (l1 + l2) - x (m)')
    ax.set_ylabel('Joint velocity norm ||theta_dot|| (rad/s)')
    ax.set_title(f'Log-Log scaling near singularity (Slope = {slope:.4f})')
    ax.grid(True, which = 'both', linestyle = '--', alpha = 0.5)
    ax.legend()
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

def dls_solve(J, v, lam):
    A = J @ J.T + (lam**2) * np.eye(2)
    y = np.linalg.solve(A, v)
    return J.T @ y

def compare_solvers(l1, l2, lams, v, d):
    if None not in lams:
        lams = [None] + list(lams)
    y = 0.0
    xs = l1 + l2 - d
    J_list = []
    for x in xs:
        solution = ik(x, y, l1, l2, elbow_up = True)
        if solution is None:
            raise ValueError(f"Point ({x}, {y}) is out of reach")
        theta1, theta2 = solution
        J = jacobian(theta1, theta2, l1, l2)
        J_list.append(J)
    J_list = np.array(J_list)
    results = {}
    for lam in lams:
        if lam is None:
            name = "J^-1"
        else:
            name = f"lambda={lam}"
        results[name] = {"speed": [], "error": []}
        for J in J_list:
            if lam is None:
                theta_dot = np.linalg.solve(J, v)
            else:
                theta_dot = dls_solve(J, v, lam)
            results[name]["speed"].append(np.linalg.norm(theta_dot))
            results[name]["error"].append(np.linalg.norm(J @ theta_dot - v))
        results[name]["speed"] = np.array(results[name]["speed"])
        results[name]["error"] = np.array(results[name]["error"])
        
    return results

def plot_dls(d, results, save_path = None, show = True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    for name, box in results.items():
        if name == "J^-1":
            ax1.plot(d, box["speed"], linestyle = '--', color = 'k', label = name)
        else:
            ax1.plot(d, box["speed"], linestyle = '-', label = name)
    ax1.axhline(20.0, color = 'r', linestyle = '--', label = 'Motor limit (20 rad/s)')
    ax1.set_xlabel('d (m)')
    ax1.set_ylabel('||theta_dot|| (rad/s)')
    ax1.set_title('Joint Speed vs. Boundary Distance')
    ax1.grid(True, which = 'both', linestyle = '--', alpha = 0.5)
    ax1.legend()

    ax2.set_xscale('log')
    for name, box in results.items():
        if name == "J^-1":
            ax2.plot(d, box["error"], linestyle = '--', color = 'k', label = name)
        else:
            ax2.plot(d, box["error"], linestyle = '-', label = name)
    ax2.set_ylim(-0.005, 0.12)
    ax2.set_ylabel("||J @ theta_dot - v|| (m/s)")
    ax2.set_xlabel('d (m)')
    ax2.set_title('Tracking error vs. Boundary Distance')
    ax2.grid(True, which = 'both', linestyle = '--', alpha = 0.5)
    ax2.legend()
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)



if __name__ == "__main__":
    plot_dls(np.logspace(-5, -0.3, 200), compare_solvers(1.0, 0.7, [ 0.01, 0.05, 0.2, 0.3, 0.4], np.array([0.1, 0.0]), np.logspace(-5, -0.3, 200)))
