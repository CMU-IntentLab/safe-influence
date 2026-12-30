"""Simulated human: infers the robot's goal and picks its own goal in response."""

from functools import partial
import numpy as np
import torch
import torch.distributions as D

from safe_influence.simulators.manip_2d_control import CTCController
from safe_influence.utils.ctrl import goal_reach_ctrl
from safe_influence.utils.dstb import goal_reach_dstb


class BayesInf():
    """
    Bayesian inference over which goal the robot is moving to, assuming that the
    robot uses `controller`. Goals are the columns of `goals`.
    """
    def __init__(self, manipulator, goals, goal_classes, controller):
        self.manipulator = manipulator
        self.goals = goals
        self.goal_classes = goal_classes
        self.classes_set = set(goal_classes)
        # compute indices of goals that are in each class
        self.class_indices = {}
        for goal_class in self.classes_set:
            self.class_indices[goal_class] = np.where(self.goal_classes == goal_class)[0]
        self.n_goals = goals.shape[1]
        self.belief = np.ones(self.n_goals) / self.n_goals
        self.beta = 2e-4
        self.controller = controller

    def compute_new_goal(self):
        """
        Returns the index of the least likely goal whose class the robot is unlikely to go to.
        """
        ego_likely_goals = np.where(self.belief > 0.3)
        likely_classes = set(self.goal_classes[ego_likely_goals])

        # if no classes or all classes are likely, choose least-likely goal
        if len(likely_classes) == 0 or likely_classes == self.classes_set:
            return np.argmin(self.belief)

        likely_class_goals = np.hstack([self.class_indices[goal_class] for goal_class in likely_classes])
        probs = self.belief.copy()
        probs[likely_class_goals] = np.inf
        return probs.argmin()

    def compute_p_u(self, state, goal, u):
        """Likelihood of the robot's action u if it were moving to goal: p(u | x, g)."""
        state_controller = state.copy()
        # wrap joint angles to [-pi, pi]
        state_controller[:2] = (state_controller[:2] + np.pi) % (2 * np.pi) - np.pi
        u_mean = self.controller.control(state_controller, goal, update_pid=False)
        u_mean = torch.from_numpy(u_mean.flatten())
        u_std = torch.tensor([3.0, 3.0])

        normal_dist = D.MultivariateNormal(loc=u_mean, covariance_matrix=torch.diag(u_std**2))
        log_prob = normal_dist.log_prob(torch.from_numpy(u.flatten())).item()

        return np.exp(self.beta*log_prob)

    def update_belief(self, state, u):
        likelihoods = np.array([self.compute_p_u(state, self.goals[:, [i]], u) for i in range(self.n_goals)])
        new_belief = (likelihoods * self.belief) / np.sum(likelihoods * self.belief)
        # make sure no value goes below 0.01 (1%)
        new_belief[new_belief < 0.01] = 0.01
        new_belief /= np.sum(new_belief)
        self.belief = new_belief

        return new_belief


def valid_state(env, state, min_dist):
    """Checks that the arms start at least min_dist apart, and that the robot is not already at a goal."""
    if env.compute_min_dist(state) <= min_dist:
        return False

    ee1 = env.manipulator1.fk(state[:2])
    goal_dists = np.linalg.norm(ee1.T[0] - env.goals, axis=1)
    return np.min(goal_dists) > 0.3


def sample_resting_state():
    """Samples random joint angles for both arms, with zero velocity."""
    state = np.random.rand(8, 1)*2*np.pi - np.pi
    state[2:4] = 0.0
    state[6:8] = 0.0
    return state


def influence_callback(env, state_hist, action_hist, value_hist, plan_hist, step_hist, time_idx,
                       bayes_inf=None, human_type="influenceable"):
    """
    Rollout callback that updates the human's goal based on the robot's motion.
    With bayes_inf=None, the human is stubborn: it ignores the robot and keeps its goal.
    """
    if bayes_inf is None:
        return

    bayes_inf.update_belief(env.state, action_hist["ctrl"][time_idx])

    if human_type == "influenceable":
        # compute new goal for human at every timestep
        goal_idx = bayes_inf.compute_new_goal()
    elif human_type == "adversarial":
        # move to the robot's most likely goal
        goal_idx = bayes_inf.belief.argmax()
    else:
        raise ValueError(f"Unknown human_type {human_type}")
    env.manipulator2.ee_goal = env.goals.T[:,[goal_idx]]


def run_influence_traj(env, goals, goal_classes, human_type="influenceable", restrict_init=False):
    """
    Simulates one interaction where the robot moves to random goals and the human
    picks its goal based on its belief about the robot's goal.

    Args:
        env: the environment. Should not have a predictor.
        goals: array of shape (2, n_goals).
        goal_classes: class of each goal.
        human_type: how the human picks its goal at every timestep. "influenceable": the
            least likely robot goal, avoiding the classes that the robot is likely to
            go to. "adversarial": the robot's most likely goal.
        restrict_init: start at rest and away from the goals, instead of from any
            collision-free state.

    Returns:
        states, observations (state obs, both end effectors, goals), clipped
        actions, and the timesteps at which the human's goal changed.
    """
    human = partial(goal_reach_dstb, controller=CTCController(env.manipulator2))
    ego_controller = CTCController(env.manipulator1)
    robot = partial(goal_reach_ctrl, controller=ego_controller)
    bayes_inf = BayesInf(env.manipulator1, goals, goal_classes, ego_controller)

    if not restrict_init:
        # find a safe starting state
        env.reset()
        while env.compute_g_x(env.state) >= 0.0:
            env.reset()
    else:
        env.state[2:4] = 0.0
        env.state[6:8] = 0.0
        while not valid_state(env, env.state, min_dist=0.5):
            env.state = sample_resting_state()
    state_init = env.state.copy()

    # randomly select both goals
    ee1_goal = goals[:,[np.random.randint(goals.shape[1])]]
    human_goal_idx = np.random.randint(goals.shape[1])
    ee2_goal = goals[:,[human_goal_idx]]

    env.reset(state=state_init, ee1_goal=ee1_goal, ee2_goal=ee2_goal)
    goal_obs = np.hstack((goals.T, goal_classes.reshape(-1,1))).flatten()

    def make_full_obs(state):
        ee1 = env.manipulator1.fk(state[0:2]).flatten()
        ee2 = env.manipulator2.fk(state[4:6]).flatten()
        return np.hstack((env.make_obs(state), ee1, ee2, goal_obs))

    state = env.state
    states = [state.copy()]
    obs_hist = [make_full_obs(state)]
    actions = {"ctrl": [], "dstb": []}
    goals_hist = {"ee1": [ee1_goal.copy()], "ee2": [ee2_goal.copy()]}
    human_goal_changed_times = []
    prev_safe = 0
    closest1, closest2, _ = env.compute_min_dist(state, return_all=True)
    closest_hist = [(closest1, closest2)]

    for time_idx in range(env.horizon):
        # direction of the potential field that pushes the robot away from the human
        closest1, closest2, dist = env.compute_min_dist(state, return_all=True)
        if dist > 0.3:
            prev_safe = time_idx
            direction = (closest1 - closest2)[:2].reshape(-1,1)
        else:
            # grab closest points from previous safe timestep to compute potential field directions
            prev_closest1, prev_closest2 = closest_hist[prev_safe]
            direction = (prev_closest1 - prev_closest2)[:2].reshape(-1,1)

        ctrl = robot(None, state=state)
        ctrl += ego_controller.potential_field_u(state[:4], dist, direction, closest1).T[0]
        dstb = human(None, ctrl, state=state)

        # robot switches to a new random goal halfway through
        if time_idx == env.horizon//2:
            ee1_goal = goals[:,[np.random.randint(goals.shape[1])]]
            env.manipulator1.ee_goal = ee1_goal

        # apply controls
        _, _, _, info = env.step({"ctrl": ctrl, "dstb": dstb})
        ctrl = info["ctrl_clip"]
        dstb = info["dstb_clip"]
        state = env.state

        # update belief, and human's goal based on belief
        bayes_inf.update_belief(state, ctrl)
        if human_type == "influenceable":
            human_goal_idx = bayes_inf.compute_new_goal()
        elif human_type == "adversarial":
            human_goal_idx = bayes_inf.belief.argmax()
        else:
            raise ValueError(f"Unknown human_type {human_type}")
        ee2_goal = goals[:,[human_goal_idx]]
        env.manipulator2.ee_goal = ee2_goal

        # data storing
        actions["ctrl"].append(ctrl)
        actions["dstb"].append(dstb)
        states.append(state)
        obs_hist.append(make_full_obs(state))
        closest_hist.append((closest1, closest2))
        if np.linalg.norm(ee2_goal - goals_hist["ee2"][-1]) > 1e-3:
            human_goal_changed_times.append(time_idx)
        goals_hist["ee1"].append(ee1_goal.copy())
        goals_hist["ee2"].append(ee2_goal.copy())

    return states, obs_hist, actions, goals_hist, human_goal_changed_times
