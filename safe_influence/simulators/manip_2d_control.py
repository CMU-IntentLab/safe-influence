import numpy as np


class CTCController():
    """
    Computed torque controller
    """
    def __init__(self, manipulator):
        self.manipulator = manipulator
        # gains for dt=0.05
        self.Kp = 8*np.eye(2, dtype=np.float32)
        self.Ki = 0*np.eye(2, dtype=np.float32)
        self.Kd = 5*np.eye(2, dtype=np.float32)
        self.error_sum = np.zeros((2,1), dtype=np.float32)
        self.prev_error = np.zeros((2,1), dtype=np.float32)
        self.dt = manipulator.dt

    def control(self, x, ee_goal, update_pid=True):
        error = self.manipulator.ik(ee_goal) - x[:2]
        u = self.Kp @ error + self.Ki @ self.error_sum + self.Kd @ (error - self.prev_error)/self.dt

        if update_pid:
            self.error_sum += error*self.dt
            self.prev_error = error

        return self.manipulator.C(x) + self.manipulator.G(x) + (self.manipulator.M(x) @ u)

    def reset(self):
        self.error_sum = np.zeros((2,1))
        self.prev_error = np.zeros((2,1))

    def potential_field_u(self, x, min_dist, direction, closest_pt):
        """Repulsive torque that pushes the closest point away from the other arm."""
        # check if closest point is base of manipulator
        if closest_pt[0] == self.manipulator.base_x[0] and closest_pt[1] == self.manipulator.base_x[1]:
            return np.zeros((2,1))
        if min_dist > 0.9:
            return np.zeros((2,1))
        J = self.manipulator.jacobian_pt(x, closest_pt)
        f_ext = direction * 1.0/(max(min_dist, 0.1)**2)
        u_pf = J.T@f_ext
        # if closest point is on first joint, zero out control on second joint
        if np.linalg.norm(closest_pt - self.manipulator.base_x) < self.manipulator.lengths[0]:
            u_pf[1] = 0
        return u_pf

    def compute_plan(self, x, ee_goal, plan_len):
        """Rolls the controller forward to get the planned states and end effector positions."""
        # save pid values to reset after
        error_sum = self.error_sum.copy()
        prev_error = self.prev_error.copy()
        state_plan = np.zeros((4, plan_len), dtype=np.float32)
        ee_plan = np.zeros((2, plan_len), dtype=np.float32)

        plan_state = x.copy()
        plan_state[:2] = (plan_state[:2] + np.pi) % (2 * np.pi) - np.pi
        for plan_idx in range(plan_len):
            u_plan = self.control(plan_state, ee_goal)
            plan_state = self.manipulator.rk4(plan_state, u_plan)

            state_plan[:,[plan_idx]] = plan_state
            ee_plan[:,[plan_idx]] = self.manipulator.fk(plan_state[:2])

        # reset controller to where it was before planning
        self.error_sum = error_sum
        self.prev_error = prev_error

        return state_plan, ee_plan
