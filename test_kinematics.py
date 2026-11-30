import numpy as np
from kinematics import fk, ik, jacobian, numerical_jacobian
from circle_trajectory import circle_points, ik_trajectory
from resolved_rate import simulate_resolved_rate, desired_velocity
from singularity import dls_solve, compare_solvers, manipulability_at
from statics import joint_torques

def test_ik_roundtrip():
    np.random.seed(0)
    l1, l2 = 1.0, 0.7
    for _ in range(100):
        theta1 = np.random.uniform(-np.pi, np.pi)
        theta2 = np.random.uniform(-np.pi, np.pi)
        x, y = fk(theta1, theta2, l1, l2)
        for elbow_up in [True, False]:
            sol = ik(x, y, l1, l2, elbow_up)
            assert sol is not None
            t1, t2 = sol
            x2, y2 = fk(t1, t2, l1, l2)
            assert np.allclose([x2, y2], [x, y])

def test_out_of_reach():
    l1, l2 = 2.0, 1.0
    for elbow_up in [True, False]:
        assert ik(4.0, 0, l1, l2, elbow_up) is None
        assert ik(0.5, 0, l1, l2, elbow_up) is None
        assert ik(3, 0, l1, l2, elbow_up) is not None
        assert ik(1, 0, l1, l2, elbow_up) is not None

def test_jacobian():
    np.random.seed(1)
    l1, l2 = 1.0, 0.7
    for _ in range(50):
        theta1 = np.random.uniform(-np.pi, np.pi)
        theta2 = np.random.uniform(-np.pi, np.pi)
        j_formula = jacobian(theta1, theta2, l1, l2)
        j_numeric = numerical_jacobian(theta1, theta2, l1, l2)
        assert np.allclose(j_formula, j_numeric, atol = 1e-6)

def test_circle_trajectory():
    l1, l2 = 1.0, 0.7
    x, y = circle_points(1.0, 0.5, 0.4, 100)
    for elbow_up in [True, False]:
        theta1, theta2 = ik_trajectory(x, y, l1, l2, elbow_up)
        for i in range(len(x)):
            xi, yi = fk(theta1[i], theta2[i], l1, l2)
            assert np.allclose([xi, yi], [x[i], y[i]])

def test_circle_points():
    cx, cy, R, n = 1.0, 0.5, 0.4, 100
    x, y = circle_points(cx, cy, R, n)
    assert len(x) == n and len(y) == n
    assert np.allclose(np.hypot(x - cx, y - cy), R)

def test_manipulability_at():
    l1, l2 = 1.0, 0.7
    np.random.seed(1)
    for _ in range(3):
        theta1 = np.random.uniform(-np.pi, np.pi)
        theta2 = np.random.uniform(-np.pi, np.pi)
        x, y = fk(theta1, theta2, l1, l2)
        w = manipulability_at(x, y, l1, l2)
        assert np.isclose(w, l1 * l2 * abs(np.sin(theta2)))
    assert np.isnan(manipulability_at(2.5, 0.0, l1, l2))
    assert np.isnan(manipulability_at(0.1, 0.0, l1, l2))

def test_desired_velocity():
    np.random.seed(1)
    cx, cy, R, omega = 1.0, 0.7, 0.4, 1.5
    eps = 1e-6
    def pos(t):
        return np.array([cx + R * np.cos(omega * t), cy + R * np.sin(omega * t)])
    for _ in range(4):
        t = np.random.uniform(0.0, 10.0)
        v_num = (pos(t + eps) - pos(t - eps)) / (2 * eps)
        v_ana = desired_velocity(t, cx, cy, R, omega)
        assert np.allclose(v_ana, v_num, atol = 1e-9)

def test_resolved_rate():
    J = jacobian(0.5, 0.8, 1.0, 0.7)
    v = desired_velocity(1.0, 1.0, 0.5, 0.4, 1.0)
    theta_dot = np.linalg.solve(J, v)
    assert np.allclose(J @ theta_dot, v)
    max_errors = []
    dt_error = [0.1, 0.01, 0.001]
    for dt in dt_error:
        (x_actual, y_actual), (x_target, y_target), theta_history = simulate_resolved_rate(1.0, 0.7, 1.0, 0.5, 0.4, 1.0, 2 * np.pi, dt)
        error = np.max(np.hypot(x_actual - x_target, y_actual - y_target))
        max_errors.append(error)
    assert max_errors[1] < max_errors[0]
    assert max_errors[2] < max_errors[1]

def test_feedback_gain():
    l1, l2 = 1.0, 0.7
    cx, cy, R, omega, T, dt = 1.0, 0.5, 0.4, 1.0, 2 * np.pi, 0.1
    (xa0, ya0), (xt0, yt0), _ = simulate_resolved_rate(l1, l2, cx, cy, R, omega, T, dt, K = 0.0)
    (xa1, ya1), (xt1, yt1), _ = simulate_resolved_rate(l1, l2, cx, cy, R, omega, T, dt, K = 5.0)
    err_open = np.max(np.hypot(xa0 - xt0, ya0 - yt0))
    err_closed = np.max(np.hypot(xa1 - xt1, ya1 - yt1))
    assert err_closed < err_open

def test_det_jacobian():
    l1, l2 = 1.0, 0.7
    np.random.seed(0)
    for _ in range(50):
        theta1 = np.random.uniform(-np.pi, np.pi)
        theta2 = np.random.uniform(-np.pi, np.pi)
        a = np.linalg.det(jacobian(theta1, theta2, l1, l2))
        assert np.isclose(a, l1 * l2 * np.sin(theta2))

def test_dls_solve_far():
    np.random.seed(1)
    for _ in range(50):
        theta1 = np.random.uniform(-np.pi, np.pi)
        theta2 = np.random.uniform(-np.pi, np.pi)
        if abs(np.sin(theta2)) < 0.2:
            continue
        v = np.random.uniform(-1.0, 1.0, size = 2)
        J = jacobian(theta1, theta2, 1.0, 0.7)
        theta_dot = dls_solve(J, v, 1e-9)
        assert np.allclose(theta_dot, np.linalg.solve(J, v))

def test_dls_solve_singular():
    theta1, theta2 = 0.0, 0.0
    l1, l2 = 1.0, 0.7
    lam = 0.05
    v1 = np.array([0.1, 0.0])
    v2 = np.array([0.0, 0.1])
    J = jacobian(theta1, theta2, l1, l2)
    theta_dot1 = dls_solve(J, v1, lam)
    theta_dot2 = dls_solve(J, v2, lam)
    assert np.allclose(theta_dot1, np.zeros(2))
    assert np.allclose(J @ theta_dot2, v2, atol = 1e-3)

def test_dls_bound():
    solvers = compare_solvers(1.0, 0.7, [0.01, 0.05, 0.2], np.array([0.1, 0.0]), np.logspace(-5, -0.3, 200))
    v = np.array([0.1, 0.0])
    lams = [0.01, 0.05, 0.2]
    tol = 1e-12
    v_norm = np.linalg.norm(v)
    for lam in lams:
        if lam is None:
            continue
        speed = solvers[f"lambda={lam}"]["speed"]
        bound = v_norm / (2 * lam)
        assert np.all(speed <= bound + tol)

def test_inverse_has_problem():
    l1, l2 = 1.0, 0.7
    lams = [0.01, 0.05, 0.2]
    v = np.array([0.1, 0.0])
    d = np.logspace(-5, -0.3, 200)
    solvers = compare_solvers(l1, l2, lams, v, d)
    assert np.all(solvers["J^-1"]["error"] < 1e-9)
    assert solvers["J^-1"]["speed"][0] > 20.0

def test_dls_tracking_error():
    l1, l2 = 1.0, 0.7
    lams = [0.01, 0.05, 0.2]
    v = np.array([0.1, 0.0])
    d = np.logspace(-5, -0.3, 200)
    solvers = compare_solvers(l1, l2, lams, v, d)
    v_norm = np.linalg.norm(v)
    tol = 1e-12
    for lam in lams:
        error = solvers[f"lambda={lam}"]["error"]
        assert np.all(error <= v_norm + tol)
        assert error[0] > 0.5 * v_norm
    for i in range(0, len(lams) - 1):
        error_small = solvers[f'lambda={lams[i]}']["error"]
        error_large = solvers[f"lambda={lams[i+1]}"]["error"]
        assert np.all(error_small <= error_large + tol)

def test_dls_matches_svd():
    np.random.seed(1)
    l1, l2 = 1.0, 0.7
    lam = 0.1
    for _ in range(50):
        theta1 = np.random.uniform(-np.pi, np.pi)
        theta2 = np.random.uniform(-np.pi, np.pi)
        v = np.random.uniform(-1.0, 1.0, size = 2)
        J = jacobian(theta1, theta2, l1, l2)
        U, S, Vt = np.linalg.svd(J)
        gains = S / (S**2 + lam**2)
        theta_dot_ref = Vt.T @ (gains * (U.T @ v))
        theta_dot = dls_solve(J, v, lam)
        assert np.allclose(theta_dot, theta_dot_ref)

def test_power_conservation():
    np.random.seed(1)
    l1, l2 = 1.0, 0.7
    for _ in range(50):
        theta1 = np.random.uniform(-np.pi, np.pi)
        theta2 = np.random.uniform(-np.pi, np.pi)
        theta_dot = np.random.uniform(-1.0, 1.0, size = 2)
        F = np.random.uniform(-10, 10, size = 2)
        v = jacobian(theta1, theta2, l1, l2) @ theta_dot
        tau = joint_torques(theta1, theta2, l1, l2, F)
        assert np.isclose(np.dot(F, v), np.dot(tau, theta_dot))

def test_virtual_work():
    theta1, theta2 = 1.0, 0.5
    l1, l2 = 1.0, 0.7
    F = np.array([10, 7])
    dtheta = np.array([1e-6, -1e-6])
    dp = np.array(fk(theta1 + dtheta[0], theta2 + dtheta[1], l1, l2)) - np.array(fk(theta1, theta2, l1, l2))
    tau = joint_torques(theta1, theta2, l1, l2, F)
    assert np.isclose(np.dot(F, dp), np.dot(tau, dtheta), atol = 1e-9)

def test_straight_arm_torques():
    theta1, theta2, l1, l2 = 0, 0, 1.0, 0.7
    F_along = np.array([1.0, 0.0])
    F_perp = np.array([0.0, 1.0])
    tau_along = np.array(joint_torques(theta1, theta2, l1, l2, F_along))
    tau_perp = np.array(joint_torques(theta1, theta2, l1, l2, F_perp))
    assert np.allclose(tau_along, [0.0, 0.0])
    assert np.allclose(tau_perp, [1.7, 0.7])

if __name__ == "__main__":
    test_ik_roundtrip()
    test_out_of_reach()
    test_jacobian()
    test_circle_trajectory()
    test_circle_points()
    test_desired_velocity()
    test_manipulability_at()
    test_resolved_rate()
    test_feedback_gain()
    test_det_jacobian()
    test_dls_solve_far()
    test_dls_solve_singular()
    test_dls_bound()
    test_inverse_has_problem()
    test_dls_tracking_error()
    test_dls_matches_svd()
    test_power_conservation()
    test_virtual_work()
    test_straight_arm_torques()
    print("Good")