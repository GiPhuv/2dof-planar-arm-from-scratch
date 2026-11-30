import numpy as np
import matplotlib.pyplot as plt
from kinematics import fk, ik, fk_points
from matplotlib.animation import FuncAnimation, PillowWriter

def circle_points(cx, cy, R, n):
    t = np.linspace(0, 2 * np.pi, n, endpoint = False)
    x = cx + R * np.sin(t)
    y = cy + R * np.cos(t)
    return x, y

def ik_trajectory(x, y, l1, l2, elbow_up = True):
    theta1_list = []
    theta2_list = []
    for xi, yi in zip(x, y):
        sol = ik(xi, yi, l1, l2, elbow_up)
        if sol is None:
            raise ValueError(f"Point ({xi}, {yi}) is out of reach")
        t1, t2 = sol
        theta1_list.append(t1)
        theta2_list.append(t2)
    return np.array(theta1_list), np.array(theta2_list)

def to_deg(theta):
    return np.rad2deg(np.unwrap(theta))

def plot_joint_angles(x, y, l1, l2, save_path = None, show = True):
    t1_up, t2_up = ik_trajectory(x, y, l1, l2, elbow_up = True)
    t1_up, t2_up = to_deg(t1_up), to_deg(t2_up)
    t1_down, t2_down = ik_trajectory(x, y, l1, l2, elbow_up = False)
    t1_down, t2_down = to_deg(t1_down), to_deg(t2_down)
    steps = np.arange(len(x))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (12, 4))
    ax1.plot(steps, t1_up, label= 'Elbow_up')
    ax1.plot(steps, t1_down, label = 'Elbow_down')
    ax1.set_title("Comparing elbow when up and down in theta1")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Angle (deg)")
    ax1.grid(True)
    ax1.legend()
    ax2.plot(steps, t2_up, label= 'Elbow_up')
    ax2.plot(steps, t2_down, label = 'Elbow_down')
    ax2.set_title("Comparing elbow when up and down in theta2")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Angle (deg)")
    ax2.grid(True)
    ax2.legend()
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

def animate_circle(x, y, l1, l2, elbow_up = True, filename = "circle_arm.gif", show = False):
    theta1, theta2 = ik_trajectory(x, y, l1, l2, elbow_up)
    fig, ax = plt.subplots(figsize = (6, 6))
    r_max = l1 + l2 + 0.5
    ax.set_xlim(-r_max, r_max)
    ax.set_ylim(-r_max, r_max)
    ax.set_aspect('equal', adjustable = 'box')
    ax.grid(True, which = 'both', linestyle = '--', alpha = 0.5)
    ax.plot(np.append(x, x[0]), np.append(y, y[0]), 'r--', alpha = 0.4, label = 'Target')
    arm_line, = ax.plot([], [], '-o', linewidth = 3, markersize = 7, label = 'Arm')
    trace_line, = ax.plot([], [], '-', linewidth = 1.5, label = 'Trace')
    ax.legend()
    trace_x = []
    trace_y = []
    def update(frame):
        lx, ly = fk_points(theta1[frame], theta2[frame], l1, l2)
        arm_line.set_data(lx, ly)
        if frame == 0:
            trace_x.clear()
            trace_y.clear()
        trace_x.append(lx[2])
        trace_y.append(ly[2])
        trace_line.set_data(trace_x, trace_y)
        return arm_line, trace_line
    ani = FuncAnimation(fig, update, frames = len(x), interval = 50, blit = True)
    ani.save(filename, writer=PillowWriter(fps = 20))
    if show:
        plt.show()
    else:
        plt.close(fig)

if __name__ == "__main__":
    x, y = circle_points(1.0, 0.5, 0.4, 100)
    animate_circle(x, y, 1.0, 0.7, elbow_up = True, filename = "circle_arm.gif")