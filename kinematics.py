import numpy as np
import matplotlib.pyplot as plt

def fk_points(theta1, theta2, l1, l2):
    (x1, y1) = (l1 * np.cos(theta1), l1 * np.sin(theta1))
    (x, y) = fk(theta1, theta2, l1, l2)
    list_x = [0, x1, x]
    list_y = [0, y1, y]
    return list_x, list_y

def fk(theta1, theta2, l1, l2):
    x1 = l1 * np.cos(theta1)
    y1 = l1 * np.sin(theta1)
    x = x1 + l2 * np.cos(theta1 + theta2)
    y = y1 + l2 * np.sin(theta1 + theta2)
    return float(x), float(y)

def plot_arm(theta1, theta2, l1, l2, save_path = None, show = True):
    list_x, list_y = fk_points(theta1, theta2, l1, l2)
    plt.plot(list_x, list_y, '-o', linewidth = 3, markersize = 8)
    r_max = l1 + l2 + 0.5
    plt.xlim(-r_max, r_max)
    plt.ylim(-r_max, r_max)
    plt.gca().set_aspect('equal', adjustable = 'box')
    plt.grid(True)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi  = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close()

def ik(x, y, l1, l2, elbow_up = True):
    r_sq = x**2 + y**2
    cos_tht2 = (r_sq - l1**2 - l2**2) / (2*l1*l2)
    if cos_tht2 < -1.0 - 1e-9 or cos_tht2 > 1.0 + 1e-9:
        return None
    cos_tht2 = max(-1.0, min(1.0, cos_tht2))
    theta2 = np.arccos(cos_tht2)
    if elbow_up :
        theta2 = -theta2
    alpha = np.arctan2(y, x)
    beta = np.arctan2((l2 * np.sin(theta2)), (l1 + l2 * np.cos(theta2)))
    theta1 = alpha - beta
    return float(theta1), float(theta2)

def plot_ik(x, y, l1, l2, save_path = None, show = True):
    sol_up = ik(x, y, l1, l2, elbow_up = True)
    sol_down = ik(x, y, l1, l2, elbow_up = False)
    if sol_up is None or sol_down is None:
        print("Out of range")
        return
    t1_up, t2_up = sol_up
    t1_down, t2_down = sol_down
    xs_up, ys_up = fk_points(t1_up, t2_up, l1, l2)
    xs_down, ys_down = fk_points(t1_down, t2_down, l1, l2)
    plt.plot(xs_up, ys_up, '-o', linewidth = 3, label = 'Elbow up')
    plt.plot(xs_down, ys_down, '--s', linewidth = 2, label = 'Elbow Down')
    plt.plot(x, y, 'rx', markersize = 12, markeredgewidth = 2, label = 'Target')
    r_max = l1 + l2 + 0.5
    plt.xlim(-r_max, r_max)
    plt.ylim(-r_max, r_max)
    plt.gca().set_aspect('equal', adjustable = 'box')
    plt.grid(True)
    plt.legend()
    plt.title(f"IK Solutions for ({x}, {y})")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi = 150, bbox_inches = "tight")
    if show:
        plt.show()
    else:
        plt.close()

def jacobian(theta1, theta2, l1, l2):
    j11 = -l1 * np.sin(theta1) - l2 * np.sin(theta1 + theta2)
    j12 = -l2 * np.sin(theta1 + theta2)
    j21 = l1 * np.cos(theta1) + l2 * np.cos(theta1 + theta2)
    j22 = l2 * np.cos(theta1 + theta2)
    jacobian_array = np.array([[j11, j12], [j21, j22]])
    return jacobian_array

def numerical_jacobian(theta1, theta2, l1, l2, eps = 1e-6):
    j_num = np.zeros((2, 2))
    col_plus_1 = np.array(fk(theta1 + eps, theta2, l1, l2))
    col_minus_1 = np.array(fk(theta1 - eps, theta2, l1, l2))
    col_plus_2 = np.array(fk(theta1, theta2 + eps, l1, l2))
    col_minus_2 = np.array(fk(theta1, theta2 - eps, l1, l2))
    col_1 = (col_plus_1 - col_minus_1) / (2 * eps)
    col_2 = (col_plus_2 - col_minus_2) / (2 * eps)
    j_num[:, 0] = col_1
    j_num[:, 1] = col_2
    return j_num