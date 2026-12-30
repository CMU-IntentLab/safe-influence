"""Environment with a robot and a human, both modeled as planar two-link arms."""

from typing import Callable, Optional, Dict
import numpy as np
import gymnasium as gym
import torch

from safe_influence.agent.traj_predictor import PREDICTORS
from safe_influence.simulators.geometry import dist_between_segments
from safe_influence.simulators.manip_2d_control import CTCController
from safe_influence.simulators.policy.nn_policy import NeuralNetworkControlSystem


class PlanarManipulator():
    def __init__(self, cfg):
        self.masses = np.array(cfg.masses, dtype=np.float32)
        self.lengths = np.array(cfg.lengths, dtype=np.float32)
        self.g = 0.0 # the arms move in the horizontal plane
        self.dt = float(cfg.dt)
        self.base_x = np.array(cfg.base_x, dtype=np.float32).reshape(-1,1)
        # input constraints
        self.u_max = np.array(cfg.u_max, dtype=np.float32).reshape(-1,1)
        self.u_min = np.array(cfg.u_min, dtype=np.float32).reshape(-1,1)

        self.ee_goal = np.array(cfg.ee_goal, dtype=np.float32).reshape(-1,1)

    def reset_ee_goal(self):
        l = np.sum(self.lengths)
        ee_goal = np.random.rand(2,1)*(2*l) - l
        ee_goal = ee_goal + self.base_x
        while np.linalg.norm(ee_goal - self.base_x) > np.sum(self.lengths):
            ee_goal = np.random.rand(2,1)*(2*l) - l
            ee_goal = ee_goal + self.base_x
        self.ee_goal = ee_goal
        return self.ee_goal

    def M(self, x):
        x = x.flatten()
        M = np.zeros((2, 2)) # inertia matrix
        # (m1+m2)*l1^2 + m2*l2^2 + 2*m2*l1*l2*cos(q2)
        M[0,0] = (self.masses[0]+self.masses[1])*(self.lengths[0]**2) + self.masses[1]*(self.lengths[1]**2) + 2*self.masses[1]*self.lengths[0]*self.lengths[1]*np.cos(x[1])
        # m2*l2^2 + m2*l1*l2*cos(q2)
        M[0,1] = self.masses[1]*(self.lengths[1]**2) + self.masses[1]*self.lengths[0]*self.lengths[1]*np.cos(x[1])
        # m2*l2^2 + m2*l1*l2*cos(q2)
        M[1,0] = self.masses[1]*(self.lengths[1]**2) + self.masses[1]*self.lengths[0]*self.lengths[1]*np.cos(x[1])
        # m2*l2^2
        M[1,1] = self.masses[1]*(self.lengths[1]**2)
        
        return M
    
    def C(self, x):
        C = np.zeros((2, 1)) # centrifugal/coriolis matrix
        # -m2*l1*l2*(2*q1dot*q2dot + q2dot^2)*sin(q2)
        C[0] = -self.masses[1]*self.lengths[0]*self.lengths[1]*(2*x[2]*x[3] + x[3]**2)*np.sin(x[1])
        # m2*l1*l2*q1dot^2*sin(q2) 
        C[1] = self.masses[1]*self.lengths[0]*self.lengths[1]*x[2]**2*np.sin(x[1])

        return C
    
    def G(self, x):
        G = np.zeros((2, 1)) # gravity matrix
        # (m1+m2)*g*l1*cos(q1) + m2*g*l2*cos(q1 + q2)
        G[0] = (self.masses[0]+self.masses[1])*self.g*self.lengths[0]*np.cos(x[0]) + self.masses[1]*self.g*self.lengths[1]*np.cos(x[0]+x[1])
        # m2*g*l2*cos(q1 + q2)
        G[1] = self.masses[1]*self.g*self.lengths[1]*np.cos(x[0]+x[1])

        return G

    def jacobian_pt(self, x, pt):
        # assume pt is on the manipulator somewhere
        # check if pt is on first link
        if np.linalg.norm(pt - self.base_x) < self.lengths[0]:
            x = x.flatten()
            J = np.zeros((2,2))
            l = np.linalg.norm(pt - self.base_x)
            # compute jacobian as if pt is the end effector
            J[0,0] = -l*np.sin(x[0])
            J[0,1] = 0
            J[1,0] = l*np.cos(x[0])
            return J
        # assume pt is on second link
        # compute jacobian as if pt is the end effector
        l2 = np.linalg.norm(pt - self.base_x - self.lengths[0]*np.array([np.cos(x[0]), np.sin(x[0])]))
        x = x.flatten()
        J = np.zeros((2,2))
        J[0,0] = -self.lengths[0]*np.sin(x[0]) - l2*np.sin(x[0] + x[1])
        J[0,1] = -l2*np.sin(x[0] + x[1])
        J[1,0] = self.lengths[0]*np.cos(x[0]) + l2*np.cos(x[0] + x[1])
        J[1,1] = l2*np.cos(x[0] + x[1])
        return J
    
    def jacobian_dot_pt(self, x, pt):
        # check if pt is on first link
        if np.linalg.norm(pt - self.base_x) < self.lengths[0]:
            x = x.flatten()
            J_dot = np.zeros((2,2))
            l = np.linalg.norm(pt - self.base_x)
            # compute jacobian as if pt is the end effector
            J_dot[0,0] = -l*np.cos(x[0])*x[2]
            J_dot[0,1] = 0
            J_dot[1,0] = -l*np.sin(x[0])*x[2]
            return J_dot
        # assume pt is on second link
        # compute jacobian as if pt is the end effector
        l2 = np.linalg.norm(pt - self.base_x - self.lengths[0]*np.array([np.cos(x[0]), np.sin(x[0])]))
        x = x.flatten()
        J_dot = np.zeros((2,2))
        J_dot[0,0] = -self.lengths[0]*np.cos(x[0])*x[2] - l2*np.cos(x[0] + x[1])*(x[2] + x[3])
        J_dot[0,1] = -l2*np.cos(x[0] + x[1])*(x[2] + x[3])
        J_dot[1,0] = -self.lengths[0]*np.sin(x[0])*x[2] - l2*np.sin(x[0] + x[1])*(x[2] + x[3])
        J_dot[1,1] = -l2*np.sin(x[0] + x[1])*(x[2] + x[3])
        return J_dot

    def dx(self, x, u):
        # clip input to be within constraints
        u = np.maximum(np.minimum(u, self.u_max), self.u_min)

        M = self.M(x)
        C = self.C(x)
        G = self.G(x)

        # compute qdd
        qdd = np.linalg.inv(M)@(u - C - G)

        # stack with velocities for dx
        return np.array([x[2], x[3], qdd[0], qdd[1]])
    
    def fk(self, x):
        # forward kinematics
        x1 = self.lengths[0]*np.cos(x[0])
        y1 = self.lengths[0]*np.sin(x[0])
        x2 = x1 + self.lengths[1]*np.cos(x[0] + x[1])
        y2 = y1 + self.lengths[1]*np.sin(x[0] + x[1])
        return np.array([x2, y2]) + self.base_x
    
    def fk_all(self, x):
        # forward kinematics
        x1 = self.lengths[0]*np.cos(x[0])
        y1 = self.lengths[0]*np.sin(x[0])
        x2 = x1 + self.lengths[1]*np.cos(x[0] + x[1])
        y2 = y1 + self.lengths[1]*np.sin(x[0] + x[1])
        return (np.array([[[0.0], [0.0]], [x1, y1], [x2, y2]]).squeeze().T + self.base_x).T
    
    def ik(self, x):
        # inverse kinematics
        x = x - self.base_x
        l = np.linalg.norm(x)
        if l > np.sum(self.lengths):
            # print("IK solution does not exist")
            return None
        # law of cosines
        q1 = np.arccos((self.lengths[0]**2 - self.lengths[1]**2 + l**2)/(2*l*self.lengths[0]))
        q2 = np.arccos((self.lengths[0]**2 + self.lengths[1]**2 - l**2)/(2*self.lengths[0]*self.lengths[1]))
        base_angle = np.arctan2(x[1], x[0]).item()
        # giving one of 2 solutions
        return np.array([[base_angle+q1, q2-np.pi]]).T

    def rk4(self, x, u):
        # use RK4 to integrate
        k1 = self.dx(x, u)
        k2 = self.dx(x + self.dt/2*k1, u)
        k3 = self.dx(x + self.dt/2*k2, u)
        k4 = self.dx(x + self.dt*k3, u)
        return x + self.dt/6*(k1 + 2*k2 + 2*k3 + k4)


class ManipAgent():
    def __init__(self, cfg) -> None:
        self.id = str(cfg.agent_id)
        self.policy = None

    def init_policy(self, policy_type: str, cfg, **kwargs):
        if policy_type == "NNCS":
            self.policy = NeuralNetworkControlSystem(id=self.id, cfg=cfg, **kwargs)
        else:
            raise ValueError(f"Unknown policy type {policy_type}")

    def get_action(self, obs, init_control=None, **kwargs):
        return self.policy.get_action(obs, **kwargs)

    def update_policy(self, actor):
        self.policy.update_policy(actor)


class Manip2DEnv(gym.Env):
    """
    The robot (`ctrl`) tries to reach one of the goals without colliding with the
    human (`dstb`). If the config has a `predictor`, the human's actions are
    restricted to the set that the predictor considers likely.
    """
    def __init__(self, cfg_env) -> None:
        self.cfg_env = cfg_env

        # create manipulator from cfg_env params
        self.manipulator1 = PlanarManipulator(cfg_env.manipulator1)
        self.manipulator2 = PlanarManipulator(cfg_env.manipulator2)
        self.state = np.zeros((8,1)) # (q1, q2, q1dot, q2dot), (q1, q2, q1dot, q2dot)
        self.horizon = int(cfg_env.horizon)
        self.timeout = self.horizon
        self.t = 0
        self.seed_val = int(cfg_env.seed)

        # creating action spaces
        self.ctrl_action_space = gym.spaces.Box(
            low=np.array(cfg_env.manipulator1.u_min).reshape(-1,1), 
            high=np.array(cfg_env.manipulator1.u_max).reshape(-1,1), 
            dtype=np.float32
        )
        self.action_dim_ctrl = len(cfg_env.manipulator1.u_min)
        self.dstb_action_space = gym.spaces.Box(
            low=np.array(cfg_env.manipulator2.u_min).reshape(-1,1), 
            high=np.array(cfg_env.manipulator2.u_max).reshape(-1,1), 
            dtype=np.float32
        )
        self.action_dim_dstb = len(cfg_env.manipulator2.u_min)

        self.action_space = gym.spaces.Dict({
            "ctrl": self.ctrl_action_space,
            "dstb": self.dstb_action_space
        })

        if hasattr(cfg_env, 'agent'):
            self.agent = ManipAgent(cfg_env.agent)

        self.mode = "safety"
        if hasattr(cfg_env, 'mode'):
            self.mode = str(cfg_env.mode)
            if self.mode not in ["reach-avoid", "safety"]:
                raise ValueError("Invalid reachability mode specified in config file.")
            
        if self.mode == "safety":
            self.make_obs = self.make_obs_avoid
        elif self.mode == "reach-avoid":
            self.make_obs = self.make_obs_ra

        if self.mode == "reach-avoid" or hasattr(cfg_env, "goals"):
            self.goals = np.array(list(cfg_env.goals))
            self.goal_classes = np.array(list(cfg_env.goal_classes))
            goal_obs = np.hstack((self.goals, self.goal_classes.reshape(-1,1)))
            self.goal_obs = goal_obs.flatten()
            self.goal_obs_dim = self.goal_obs.shape[0]
        else:
            self.goals = np.array([[0.0, 0.0]]) # just so we don't get errors in compute_l_x when doing avoid-only

        # incorporating predictor
        self.restrict_dstb = hasattr(cfg_env, 'predictor')
        if self.restrict_dstb:
            self._init_predictor(cfg_env)

        obs_dim = 12
        if self.mode == "reach-avoid":
            obs_dim += self.goal_obs_dim
        if self.restrict_dstb:
            # include predicted actions (mean) + associated probabilities
            obs_dim += (self.action_dim_dstb+1)*self.n_modes
        self.obs_dim = obs_dim
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)

        self.reset()

    def _init_predictor(self, cfg_env):
        cfg_pred = cfg_env.predictor
        self.predictor = PREDICTORS[cfg_pred.arch.predictor](cfg_pred.arch)
        self.predictor.load_state_dict(torch.load(
            str(cfg_pred.pretrained_path), map_location=torch.device(str(cfg_pred.device)), weights_only=True
        ))
        self.predictor.eval()
        stats = torch.load(str(cfg_pred.stats_file), weights_only=True)
        self.stat_means = stats["input_traj_mean"].squeeze(2)
        self.stat_stds = stats["input_traj_std"].squeeze(2)
        self.hist_len_pred = int(cfg_pred.arch.hist_len)
        self.pred_horizon = int(cfg_pred.arch.pred_len)
        self.n_features_pred = int(cfg_pred.arch.n_features)
        self.n_modes = int(cfg_pred.arch.n_components)

        # how to restrict the disturbance input
        restrict_mode = str(cfg_pred.restrict_mode)
        if restrict_mode == "maximal":
            self.restrict_fn = self.restrict_dstb_maximal
        elif restrict_mode == "none":
            self.restrict_fn = self.restrict_dstb_none
        else:
            raise ValueError(f"Unknown restrict_mode {restrict_mode}")
        self.use_inference_hyp = bool(cfg_pred.use_inference_hypothesis)
        self.inf_hyp_epsilon = 0.05

        # conditional behavior prediction: also give the robot's plan to the predictor
        if self.predictor.uses_plan:
            self.plan_len = int(cfg_pred.arch.plan_len)
            cbp_idxs = list(cfg_pred.arch.cbp_idxs)
            self.nominal_controller = CTCController(self.manipulator1)
            self.cbp_means = self.stat_means[:,cbp_idxs]
            self.cbp_stds = self.stat_stds[:,cbp_idxs]

        # same goals as in the observation
        self.goals = self.goals.astype(np.float32)
        self.goal_classes = self.goal_classes.astype(np.float32)
        self.goal_obs_flat = np.hstack((self.goals, self.goal_classes.reshape(-1,1))).flatten()

        # need to store history buffer for inputs to network
        self.hist_buffer = np.zeros((self.hist_len_pred, self.n_features_pred), dtype=np.float32)
        self.lower_bounds = []
        self.upper_bounds = []

    def set_critic(self, critic, epsilon=0.1):
        self.critic = critic
        self.epsilon = epsilon

    def distance_function(self, x, neg=1, pos=1):
        """
        Squashes a margin (the sign, and so the zero level set, is preserved):
            neg*x           if x < 0
            pos*atan(10*x)  otherwise
        Adapted from the Belief Games code.
        """
        x_pos_mask = x >= 0
        x_neg_mask = np.logical_not(x_pos_mask)
        
        y_pos = pos*np.arctan(10*x)*x_pos_mask
        y_neg = neg*x*x_neg_mask
        
        return y_pos + y_neg

    def compute_min_dist(self, state, return_all=False):
        arm1 = self.manipulator1.fk_all(state[:2])
        arm1 = np.hstack((arm1, np.zeros((3,1))))
        arm2 = self.manipulator2.fk_all(state[4:])
        arm2 = np.hstack((arm2, np.zeros((3,1))))
        arm1_link1 = np.array([arm1[0], arm1[1]])
        arm1_link2 = np.array([arm1[1], arm1[2]])
        arm2_link1 = np.array([arm2[0], arm2[1]])
        arm2_link2 = np.array([arm2[1], arm2[2]])

        dist11 = dist_between_segments(arm1_link1[0], arm1_link1[1], arm2_link1[0], arm2_link1[1])
        dist12 = dist_between_segments(arm1_link1[0], arm1_link1[1], arm2_link2[0], arm2_link2[1])
        dist22 = dist_between_segments(arm1_link2[0], arm1_link2[1], arm2_link2[0], arm2_link2[1])
        dist21 = dist_between_segments(arm1_link2[0], arm1_link2[1], arm2_link1[0], arm2_link1[1])
        dists = [dist11, dist12, dist22, dist21]
        # find min distance
        min_dist = min(dists, key=lambda x: x[2])
        closest1, closest2, dist = min_dist
        if return_all:
            return closest1, closest2, dist
        return dist

    def compute_g_x(self, state):
        radius1 = 0.05
        radius2 = 0.05
        dist = self.compute_min_dist(state)
        g_x = -dist + (radius1 + radius2) # account for physical size of cylinders

        # positive value -> failure, negative value -> success
        return self.distance_function(g_x, neg=1, pos=5)

    def compute_l_x(self, state, ee1):
        goal_dists = np.linalg.norm(ee1.T[0] - self.goals, axis=1)
        goal_radius = 0.2
        speed = np.linalg.norm(state[2:4])
        speed_thresh = 1.0

        l_x = np.min(goal_dists) - goal_radius
        l_x = max(l_x, speed - speed_thresh)
        return self.distance_function(l_x, neg=5, pos=1)

    def make_obs_ra(self, state, dist_pred=None):
        state = state[:,0]
        obs = np.zeros(self.obs_dim)
        obs[0] = np.sin(state[0])
        obs[1] = np.cos(state[0])
        obs[2] = np.sin(state[1])
        obs[3] = np.cos(state[1])
        obs[4:6] = state[2:4]
        obs[6] = np.sin(state[4])
        obs[7] = np.cos(state[4])
        obs[8] = np.sin(state[5])
        obs[9] = np.cos(state[5])
        obs[10:12] = state[6:8]
        obs[12:12+self.goal_obs_dim] = self.goal_obs

        if dist_pred is not None:
            # populate obs with predictions
            probs = dist_pred.mixture_distribution.probs.detach().numpy()
            # NOTE: using unnormalized predictions here, since it should be easier to learn from
            means = dist_pred.component_distribution.mean[0,:,:self.action_dim_dstb]
            means_0 = means.reshape(self.action_dim_dstb*self.n_modes).detach().numpy()
            obs[12+self.goal_obs_dim:] = np.hstack((probs, means_0))

        return obs

    def make_obs_avoid(self, state, dist_pred=None):
        state = state[:,0]
        obs = np.zeros(self.obs_dim)
        obs[0] = np.sin(state[0])
        obs[1] = np.cos(state[0])
        obs[2] = np.sin(state[1])
        obs[3] = np.cos(state[1])
        obs[4:6] = state[2:4]
        obs[6] = np.sin(state[4])
        obs[7] = np.cos(state[4])
        obs[8] = np.sin(state[5])
        obs[9] = np.cos(state[5])
        obs[10:12] = state[6:8]

        if dist_pred is not None:
            # populate obs with predictions
            probs = dist_pred.mixture_distribution.probs.detach().numpy()
            # NOTE: using unnormalized predictions here, since it should be easier to learn from
            means = dist_pred.component_distribution.mean[0,:,:self.action_dim_dstb]
            means_0 = means.reshape(self.action_dim_dstb*self.n_modes).detach().numpy()
            obs[12:] = np.hstack((probs, means_0))

        return obs

    def restrict_dstb_maximal(self, dist_pred):
        """returns the lower and upper bounds based on this restriction scheme"""
        probs = dist_pred.mixture_distribution.probs.detach().numpy()
        means = dist_pred.component_distribution.mean
        stddevs = dist_pred.component_distribution.stddev
        # NOTE: GMM is learned assuming independent gaussians, so this is all fine
        n_std = 1 # number of stddevs to use when constructing bounds per mode (per axis)

        means = means[0].reshape(self.n_modes, self.pred_horizon, self.action_dim_dstb)
        stddevs = stddevs[0].reshape(self.n_modes, self.pred_horizon, self.action_dim_dstb)
        lower_bounds = means - n_std*stddevs
        upper_bounds = means + n_std*stddevs

        # option for full belief-game-style consideration (only consider epsilon-likely modes)
        if self.use_inference_hyp:
            mode_mask = probs > self.inf_hyp_epsilon
            lower_bounds = lower_bounds[mode_mask]
            upper_bounds = upper_bounds[mode_mask]

        lower_bounds = lower_bounds.reshape(-1, self.action_dim_dstb)
        upper_bounds = upper_bounds.reshape(-1, self.action_dim_dstb)

        # take union of these bounds (over all modes)
        lower_bound = torch.min(lower_bounds,dim=0)[0].detach().numpy().reshape(-1,1)
        upper_bound = torch.max(upper_bounds,dim=0)[0].detach().numpy().reshape(-1,1)

        # unnormalize action bounds by rescaling
        u_max = self.dstb_action_space.high
        u_min = self.dstb_action_space.low
        lower_bound = (lower_bound + 1)/2 * (u_max - u_min) + u_min
        upper_bound = (upper_bound + 1)/2 * (u_max - u_min) + u_min

        return lower_bound, upper_bound

    def restrict_dstb_none(self, dist_pred):
        return self.dstb_action_space.low, self.dstb_action_space.high

    def make_pred_obs(self, ee1, ee2):
        """Features of one timestep of the predictor's history input."""
        return np.hstack((ee1.T[0], ee2.T[0], self.goal_obs_flat))

    def query_predictor(self, ee1):
        """Predicts the human's future actions from the history (and the robot's plan)."""
        with torch.no_grad():
            # normalize inputs
            model_in = (torch.from_numpy(self.hist_buffer) - self.stat_means)/self.stat_stds
            model_in = model_in.reshape(-1)

            if self.predictor.uses_plan:
                # the plan comes from the nominal controller moving to the closest goal
                goal_dists = np.linalg.norm(ee1.T[0] - self.goals, axis=1)
                cbp_goal = self.goals[goal_dists.argmin()].reshape(-1,1)
                _, ee_plan = self.nominal_controller.compute_plan(self.state[:4], cbp_goal, self.plan_len)
                model_in_plan = (torch.from_numpy(ee_plan.T) - self.cbp_means)/self.cbp_stds
                model_in = torch.cat((model_in, model_in_plan.reshape(-1)))

            return self.predictor(model_in)

    def step(self, action):
        ctrl = action["ctrl"]
        dstb = action["dstb"]
        if ctrl.shape[-1] != 1:
            ctrl = ctrl.reshape(-1,1)
        if dstb.shape[-1] != 1:
            dstb = dstb.reshape(-1,1)

        ee1 = self.manipulator1.fk(self.state[:2])

        if self.restrict_dstb:
            dist_pred = self.query_predictor(ee1)
            lower_bound, upper_bound = self.restrict_fn(dist_pred)

            # clip upper and lower bounds by dynamically feasible actions
            lower_bound = np.maximum(np.minimum(lower_bound, self.dstb_action_space.high), self.dstb_action_space.low)
            upper_bound = np.maximum(np.minimum(upper_bound, self.dstb_action_space.high), self.dstb_action_space.low)

            # clip the dstb action to be within the bounds
            dstb = np.maximum(np.minimum(dstb, upper_bound), lower_bound)

            self.lower_bounds.append(lower_bound)
            self.upper_bounds.append(upper_bound)

        # clip actions
        ctrl_clip = np.maximum(np.minimum(ctrl, self.ctrl_action_space.high), self.ctrl_action_space.low)
        dstb_clip = np.maximum(np.minimum(dstb, self.dstb_action_space.high), self.dstb_action_space.low)

        state1 = self.manipulator1.rk4(self.state[:4], ctrl_clip)
        # clip the velocity of the links to be within some range
        state1[2:4] = np.maximum(np.minimum(state1[2:4], np.pi), -np.pi)
        
        state2 = self.manipulator2.rk4(self.state[4:], dstb_clip)
        # clip the velocity of the links to be within some range
        state2[2:4] = np.maximum(np.minimum(state2[2:4], np.pi), -np.pi)
        
        self.state = np.vstack((state1, state2))
        ee1 = self.manipulator1.fk(self.state[:2])
        ee2 = self.manipulator2.fk(self.state[4:6])

        # reward computed as negative distance to goal (end effector)
        ee_goal1 = self.manipulator1.ee_goal
        reward = -np.linalg.norm(ee1 - ee_goal1)

        # compute margin function (for failure set)
        g_x = self.compute_g_x(self.state)
        # compute margin function (for target set)
        l_x = self.compute_l_x(self.state, ee1)

        done = False
        done_type = "not_raised"
        self.t += 1
        if self.mode == "safety":
            if self.t >= self.horizon:
                done = True
                done_type = "success"
        elif self.mode == "reach-avoid":
            if l_x <= 0.0: # means we reached goal within time horizon
                done = True
                done_type = "success"
            elif self.t >= self.horizon: # means we did not reach goal within time horizon
                done = True
                done_type = "failure"
        if g_x >= 0.0: # collision at any point means failure (and supercedes other conditions)
            done = True
            done_type = "failure"
        info = {}

        # update state history (if necessary) and construct new observation
        if self.restrict_dstb:
            # make sure we input dist_pred into obs
            new_obs = self.make_obs(self.state, dist_pred)
            self.hist_buffer = np.roll(self.hist_buffer, -1, axis=0)
            self.hist_buffer[-1] = self.make_pred_obs(ee1, ee2)
        else:
            new_obs = self.make_obs(self.state)

        # update info
        info['ctrl_clip'] = ctrl_clip
        info['dstb_clip'] = dstb_clip
        info['done_type'] = done_type
        info['g_x'] = g_x
        info["l_x"] = l_x
        info['binary_cost'] = 1. if g_x >= 0.0 else 0.

        return new_obs, reward, done, info
    
    def seed(self, seed_val):
        """Seeds the random resets. Called in each parallel environment's own process."""
        self.seed_val = seed_val
        np.random.seed(seed_val)

    def reset(self, state=None, hist_buffer=None, ee1_goal=None, ee2_goal=None):
        if state is None:
            # randomly initialize state
            state = np.random.rand(8,1)*2*np.pi - np.pi
            state = state.astype(np.float32)
            self.state = state
        else:
            self.state = state
        # reset manipulator goals
        if ee1_goal is None:
            self.manipulator1.reset_ee_goal()
        else:
            self.manipulator1.ee_goal = ee1_goal
        if ee2_goal is None:
            self.manipulator2.reset_ee_goal()
        else:
            self.manipulator2.ee_goal = ee2_goal
        self.t = 0

        ee1 = self.manipulator1.fk(self.state[:2])
        ee2 = self.manipulator2.fk(self.state[4:6])

        if self.restrict_dstb:
            # NOTE: the obs needs predictions and the predictor needs a history, so for the first
            # obs we just query the predictor with a history of all 0s
            if hist_buffer is None:
                self.hist_buffer = np.zeros((self.hist_len_pred, self.n_features_pred), dtype=np.float32)
            else:
                self.hist_buffer = hist_buffer.astype(np.float32)
            dist_pred = self.query_predictor(ee1)
            obs = self.make_obs(self.state, dist_pred)

            # construct input for initial timestep
            self.hist_buffer[-1] = self.make_pred_obs(ee1, ee2)

            self.lower_bounds = []
            self.upper_bounds = []
        else:
            obs = self.make_obs(self.state)

        return obs

    def simulate_one_trajectory(
        self,
        T_rollout: int,
        end_criterion: str,
        adversary: Callable[[np.ndarray, np.ndarray],np.ndarray],
        reset_kwargs: Optional[Dict] = None,
        action_kwargs: Optional[Dict] = None,
        rollout_step_callback: Optional[Callable] = None,
        rollout_episode_callback: Optional[Callable] = None,
        controller: Optional[Callable] = None,
        shielding: bool = False,
        break_criterion: str = "normal", **kwargs
    ):
        """
        Rolls out one trajectory. Returns the states, the result (1: success,
        0: timeout, -1: failure) and a dict of extra info.

        The robot uses `controller` if given, otherwise its learned policy. With
        `shielding`, the learned policy overrides `controller` when the critic's
        value is at least -epsilon. `end_criterion` is unused, and only here
        because the training code passes it. The interface follows `BaseZeroSumEnv`
        from https://github.com/SafeRoboticsLab/simulators.
        """
        if reset_kwargs is None:
            reset_kwargs = {}
        if action_kwargs is None:
            action_kwargs = {}

        if shielding and not hasattr(self, "critic"):
            raise ValueError("Shielding is enabled but critic is not set")

        state_hist = []
        action_hist = {'ctrl': [], 'dstb': []}
        plan_hist = []
        step_hist = []
        shield_ind = []
        value_hist = []

        result = 0
        obs = self.reset(**reset_kwargs)
        state_hist.append(self.state)

        for t in range(T_rollout):
            action_kwargs['state'] = self.state.copy()
            action_kwargs['time_idx'] = t
            if controller is None:
                with torch.no_grad():
                    ctrl, solver_info = self.agent.get_action(obs=obs, **action_kwargs)
            else:
                ctrl = controller(obs, **action_kwargs)
                solver_info = {}
            dstb = adversary(obs, ctrl, **action_kwargs)
            action = {'ctrl': ctrl, 'dstb': dstb}

            if hasattr(self, "critic"):
                # compute value for this state & action
                action_critic = np.hstack((action["ctrl"], action["dstb"]))
                v = self.critic.value(obs=obs, action=action_critic).item()
                value_hist.append(v)

            if shielding:
                # if value is greater than -epsilon, then use ctrl policy as shield
                override = v >= -self.epsilon
                if override:
                    with torch.no_grad():
                        action["ctrl"], _ = self.agent.get_action(obs=obs, **action_kwargs)
                shield_ind.append(int(override))

            # `done` and `step_info` are evaluated at the next state
            obs, _, done, step_info = self.step(action)

            state_hist.append(self.state)
            action_hist['ctrl'].append(step_info['ctrl_clip'])
            action_hist['dstb'].append(step_info['dstb_clip'])
            plan_hist.append(solver_info)
            step_hist.append(step_info)

            if rollout_step_callback is not None:
                rollout_step_callback(
                    self, state_hist, action_hist, value_hist, plan_hist, step_hist, time_idx=t
                )

            # Checks termination criterion.
            if break_criterion == "normal":
                if done:
                    if step_info["done_type"] == "success":
                        result = 1
                    elif step_info["done_type"] == "failure":
                        result = -1
                    break
            elif break_criterion == "collision":
                if done:
                    if step_info["done_type"] == "failure":
                        result = -1
                        if t >= T_rollout-1:
                            step_info["done_type"] = "timeout"
                            result = 0
                        break
                    elif step_info["done_type"] == "success":
                        result = 1
                

        if rollout_episode_callback is not None:
            rollout_episode_callback(
                self, state_hist, action_hist, plan_hist, step_hist
            )
        return state_hist, result, {"shield_ind": shield_ind}
