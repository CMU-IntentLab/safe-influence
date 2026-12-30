"""Baseline controllers for the robot arm."""

import numpy as np


def goal_reach_ctrl(obs, **kwargs):
    """Moves to the current goal with no safety mechanism (NoSafety baseline)."""
    controller = kwargs.get("controller")
    update_pid = kwargs.get("update_pid", True)
    state = kwargs.get("state")
    u = controller.control(state[0:4], controller.manipulator.ee_goal, update_pid=update_pid)
    return u.flatten()


def ssa_ctrl(obs, **kwargs):
    """Safe set algorithm (SSA baseline): minimally modifies the goal-reaching control."""
    controller = kwargs.get("controller")
    update_pid = kwargs.get("update_pid", True)
    state = kwargs.get("state")
    env = kwargs.get("env")

    # compute closest points and minimum distance
    cR, cH, d = env.compute_min_dist(state, return_all=True)
    d_min = 1.2 # minimum distance to maintain
    k_v = 0.1 # velocity gain

    # get parameters of manipulator
    M = env.manipulator1.M(state[:4])
    M_inv = np.linalg.inv(M)
    C = env.manipulator1.C(state[:4])
    G = env.manipulator1.G(state[:4])

    # get jacobians
    jR = env.manipulator1.jacobian_pt(state[:4], cR)
    jH = env.manipulator2.jacobian_pt(state[4:8], cH)
    # get jacobian derivatives
    jR_dot = env.manipulator1.jacobian_dot_pt(state[:4], cR)
    jH_dot = env.manipulator2.jacobian_dot_pt(state[4:8], cH)

    cR = cR[:2].reshape(-1,1)
    cH = cH[:2].reshape(-1,1)

    # cR_dot = J_{cR} @ q_dot
    cR_dot = jR @ state[2:4]
    cH_dot = jH @ state[6:8]

    # making variables for ease of use
    dp = cR - cH # cartesian distance vector
    dv = cR_dot - cH_dot # cartesian velocity vector

    # computing time derivative of distance
    d_dot = dp.T @ dv / d
    d_dot = d_dot.item()
    
    v = dv.T @ dv
    v = v.item()

    # computing second time derivative of cH
    # translate control input to joint accelerations
    uH = controller.control(state[4:8], env.manipulator2.ee_goal, update_pid=False)
    theta_ddot_H = env.manipulator2.dx(state[4:8], uH)[2:4]
    cH_ddot = jH_dot @ state[6:8] + jH @ theta_ddot_H

    # computing Lf_phi
    Lf_phi = -2*d*d_dot - k_v*(((1/d)*dp.T @ (jR_dot@state[2:4])) - ((1/d)*dp.T @ cH_ddot) +((1/d**2)*dv.T@dv) - ((1/d**2)*d_dot*dp.T@dv))
    Lf_phi += -k_v*((1/d) * dp.T @ jR @ M_inv @ (-C - G))
    Lf_phi = Lf_phi[0]

    # computing Lg_phi
    Lg_phi = -(k_v/d)* (dp.T @ jR @ M_inv)

    # computing reference control
    u_ref = controller.control(state[0:4], controller.manipulator.ee_goal, update_pid=update_pid)

    # compute phi
    phi = d_min**2 - d**2 - k_v*d_dot

    # check if phi is negative already (return reference control)
    if phi < -3.0:
        return u_ref.reshape(-1)
    
    # compute safe control from constraint
    L = Lg_phi
    S = -Lf_phi

    Q_inv = np.eye(u_ref.shape[0])
    lam = ((L @ u_ref) - S) / (L @ Q_inv @ L.T)
    c = lam * L @ Q_inv @ L.T
    if (L@u_ref <= S)[0]:
        c = 0.0
    u_safe = u_ref - (c * ((Q_inv @ L.T) / (L @ Q_inv @ L.T)))

    return u_safe.reshape(-1)
