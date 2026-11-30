import numpy as np
from kinematics import fk, ik, jacobian
import matplotlib.pyplot as plt

def desired_velocity(t, cx, cy, R, omega):
    vx = - R * omega * np.sin(omega * t)
    vy = R * omega * np.cos(omega * t)
    return [vx, vy]

def simulate_resolved_rate(l1, l2, cx, cy, R, omega, T, dt, elbow_up = True, K = 0.0):
    x0, y0 = cx + R, cy
    solution = ik(x0, y0, l1, l2, elbow_up)
    if solution is None:
        raise ValueError(f"Point ({x0}, {y0}) is out of reach")
    theta1, theta2 = solution
    theta = np.array([theta1, theta2])
    x_actual, y_actual, x_target, y_target, theta_history = [], [], [], [], []
    N = int(T / dt)
    for k in range(N):
        t = k * dt
        x_curr, y_curr = fk(theta[0], theta[1], l1, l2)
        x_ref = cx + R * np.cos(omega * t)
        y_ref = cy + R * np.sin(omega * t)
        v_desired = desired_velocity(t, cx, cy, R, omega)
        v = v_desired + K * np.array([x_ref - x_curr, y_ref - y_curr])
        J = jacobian(theta[0], theta[1], l1, l2)
        theta_dot = np.linalg.solve(J, v)
        theta = theta + theta_dot * dt
        xa, ya = fk(theta[0], theta[1], l1, l2)
        x_actual.append(xa)
        y_actual.append(ya)
        t_next = (k + 1) * dt
        xt = cx + R * np.cos(omega * t_next)
        yt = cy + R * np.sin(omega * t_next)
        x_target.append(xt)
        y_target.append(yt)
        theta_history.append(theta)
    return np.array([x_actual, y_actual]), np.array([x_target, y_target]), np.array(theta_history)

def plot_drift(l1, l2, cx, cy, R, omega, T, save_path = None, show = True):
    (x_01, y_01), _, _ = simulate_resolved_rate(l1, l2, cx, cy, R, omega, T, 0.1)
    (x_001, y_001), (x_target, y_target), _ = simulate_resolved_rate(l1, l2, cx, cy, R, omega, T, 0.001)
    fig, ax = plt.subplots(figsize = (6, 6))
    ax.set_aspect('equal', adjustable = 'box')
    ax.plot(x_target, y_target, 'k--', linewidth = 1.5, label = 'Target Circle')
    ax.plot(x_01, y_01, 'r-', linewidth = 1.0, label = 'dt = 0.1')
    ax.plot(x_001, y_001, 'g-', linewidth = 1.2, label = 'dt = 0.001')
    ax.plot(cx + R, cy, 'bo', label = 'Start')
    ax.set_title("Resolved-Rate Trajectory Drift")
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

if __name__ == "__main__":
    dt_error = [0.1, 0.01, 0.001]
    for dt in dt_error:
        (x_actual, y_actual), (x_target, y_target), theta_hsitory= simulate_resolved_rate(1.0, 0.7, 1.0, 0.5, 0.4, 1.0, 2 * np.pi, dt)
        errors = np.hypot(x_actual - x_target,y_actual - y_target)
        max_error = np.max(errors)
        print(f"{dt}, {max_error:.2e}")
    plot_drift(1.0, 0.7, 1.0, 0.5, 0.4, 1.0, 2* np.pi)
