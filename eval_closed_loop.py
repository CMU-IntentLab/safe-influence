"""Evaluates a robot policy in closed loop with a simulated human (Tables I and IV)."""

from functools import partial
import glob
import os
from types import SimpleNamespace
import numpy as np
import torch
from tqdm import tqdm

from safe_influence.agent.isaacs import ISAACS
from safe_influence.human_model import BayesInf, influence_callback, sample_resting_state, valid_state
from safe_influence.simulators.manip_2d import Manip2DEnv
from safe_influence.simulators.manip_2d_control import CTCController
from safe_influence.utils.config import make_parser, load_config
from safe_influence.utils.ctrl import goal_reach_ctrl, ssa_ctrl
from safe_influence.utils.dstb import adv_dstb, goal_reach_dstb, random_dstb

MIN_START_DIST = 0.75


def checkpoint_path(out_folder, net_name, step):
    """Path of a network's checkpoint. Uses the last one if step is None."""
    folder = os.path.join(out_folder, "model", net_name)
    if step is None:
        steps = [int(p[:-len(".pth")].split("-")[-1]) for p in glob.glob(os.path.join(folder, "*.pth"))]
        if len(steps) == 0:
            raise FileNotFoundError(f"No checkpoints in {folder}")
        step = max(steps)
    return os.path.join(folder, f"{net_name}-{step}.pth")


def get_initial_conditions(args, env):
    """Returns initial states and goals, as arrays with one column per rollout."""
    if args.init_file is not None:
        data = torch.load(args.init_file, weights_only=True)
        states, goal1s, goal2s = [data[k].numpy().T for k in ["states", "ee1_goals", "ee2_goals"]]
        # check states before stopping the arms
        valid = [valid_state(env, states[:,[i]], MIN_START_DIST) for i in range(states.shape[1])]
        states[2:4] = 0.0
        states[6:8] = 0.0
        print(f"Using {np.sum(valid)} of {len(valid)} initial states from {args.init_file}")
        return states[:,valid], goal1s[:,valid], goal2s[:,valid]

    states, goal1s, goal2s = [], [], []
    while len(states) < args.num_states:
        state = sample_resting_state()
        goal_idx1, goal_idx2 = np.random.choice(range(env.goals.shape[0]), size=2, replace=True)
        if valid_state(env, state, MIN_START_DIST):
            states.append(state)
            goal1s.append(env.goals[[goal_idx1]].T)
            goal2s.append(env.goals[[goal_idx2]].T)
    return np.hstack(states), np.hstack(goal1s), np.hstack(goal2s)


def load_policy(args, cfg):
    """Loads the networks trained by train_isaacs.py."""
    for arch, name, step in [
        (cfg.arch.actor_0, "ctrl", args.ctrl_step), (cfg.arch.actor_1, "dstb", args.dstb_step),
        (cfg.arch.critic_0, "central", args.critic_step)
    ]:
        arch.pretrained_path = checkpoint_path(cfg.solver.out_folder, name, step)
    return ISAACS(cfg.solver, cfg.train, cfg.arch, cfg.environment, verbose=False).policy


def main(args):
    cfg = load_config(args)
    np.random.seed(cfg.environment.seed)
    if hasattr(cfg.environment, "predictor"):
        cfg.environment.predictor.restrict_mode = args.restrict_mode
    env = Manip2DEnv(cfg.environment)

    init_states, goal1s, goal2s = get_initial_conditions(args, env)
    n_states = init_states.shape[1]

    # learned networks
    if args.ego == "trained" or args.shield or args.adversary == "trained":
        policy = load_policy(args, cfg)
        env.agent.init_policy(
            policy_type="NNCS", cfg=SimpleNamespace(device=policy.device), actor=policy.ctrl.net
        )
        if args.shield:
            env.set_critic(policy.critic, epsilon=args.epsilon)

    # human
    human_controller = None
    if args.adversary == "random":
        adversary = partial(
            random_dstb, rng=np.random.default_rng(seed=cfg.environment.seed),
            dstb_range=np.array(cfg.environment.agent.dstb.action_range)
        )
    elif args.adversary == "goal_reach":
        human_controller = CTCController(env.manipulator2)
        adversary = partial(goal_reach_dstb, controller=human_controller)
    elif args.adversary == "trained":
        adversary = partial(adv_dstb, dstb_policy=policy.dstb.net, use_ctrl=policy.dstb_use_ctrl)

    # robot (controller=None uses the learned policy)
    robot_controller = CTCController(env.manipulator1)
    if args.ego == "trained":
        controller = None
    elif args.ego == "goal_reach":
        controller = partial(goal_reach_ctrl, controller=robot_controller)
    elif args.ego == "ssa":
        controller = partial(ssa_ctrl, controller=robot_controller, env=env)

    # the human's inference about the robot's goal
    bayes_inf = None
    if args.human != "stubborn":
        # the human assumes that the robot uses a goal-reaching controller, whatever it really does
        inf_controller = CTCController(env.manipulator1) if controller is None else robot_controller
        bayes_inf = BayesInf(env.manipulator1, env.goals.T, env.goal_classes, inf_controller)
    step_callback = partial(influence_callback, bayes_inf=bayes_inf, human_type=args.human)

    n_overrides = np.zeros(n_states)
    traj_lengths = np.zeros(n_states)
    outcomes = {"goal_reached": np.zeros(n_states), "collision": np.zeros(n_states), "timeout": np.zeros(n_states)}
    dstb_coverage = []

    for i in tqdm(range(n_states)):
        # make sure controllers are reset
        robot_controller.reset()
        if human_controller is not None:
            human_controller.reset()

        _, _, info = env.simulate_one_trajectory(
            T_rollout=env.horizon,
            end_criterion="",
            adversary=adversary,
            shielding=args.shield,
            controller=controller,
            reset_kwargs={"state": init_states[:,[i]], "ee1_goal": goal1s[:,[i]], "ee2_goal": goal2s[:,[i]]},
            rollout_step_callback=step_callback,
            break_criterion=args.done_mode,
        )
        n_overrides[i] = np.sum(info["shield_ind"])
        traj_lengths[i] = env.t

        ee1 = env.manipulator1.fk(env.state[:2])
        if env.compute_g_x(env.state) >= 0.0:
            outcomes["collision"][i] = 1
        elif env.compute_l_x(env.state, ee1) < 0.0:
            outcomes["goal_reached"][i] = 1
        else:
            outcomes["timeout"][i] = 1

        if env.restrict_dstb:
            # size of the predicted bounds, relative to the human's full action range
            ranges = np.hstack(env.upper_bounds) - np.hstack(env.lower_bounds)
            full_range = env.action_space["dstb"].high - env.action_space["dstb"].low
            dstb_coverage.append(np.mean(ranges / full_range, axis=1))

    for name, values in outcomes.items():
        print(f"{name}: {int(np.sum(values))} of {n_states} trajectories ({100*np.mean(values):.1f}%)")
    print(f"Trajectory length: {np.mean(traj_lengths)} +/- {np.std(traj_lengths)}")
    if args.shield:
        print(f"Overrides per trajectory: {np.mean(n_overrides)} ({np.sum(n_overrides > 0)} trajectories had any)")
    if env.restrict_dstb:
        print(f"Average coverage of the human's action space: {np.mean(dstb_coverage, axis=0)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.save_file)), exist_ok=True)
    np.savez(args.save_file, n_overrides=n_overrides, traj_lengths=traj_lengths, **outcomes)
    print(f"Saved results to {args.save_file}")


if __name__ == "__main__":
    parser = make_parser(__doc__, "config/isaacs_slide.yaml")
    parser.add_argument(
        "--ego", help="how the robot acts. goal_reach is the NoSafety baseline", type=str,
        default="trained", choices=["trained", "goal_reach", "ssa"]
    )
    parser.add_argument(
        "--adversary", help="how the human acts", type=str,
        default="goal_reach", choices=["goal_reach", "trained", "random"]
    )
    parser.add_argument(
        "--human", help="how the human picks its goal (only matters with --adversary goal_reach)", type=str,
        default="influenceable", choices=["influenceable", "stubborn", "adversarial"]
    )
    parser.add_argument(
        "-n", "--num_states", help="number of rollouts", type=int, default=1000
    )
    parser.add_argument(
        "--init_file", help="take initial conditions from this file (made by build_interactive_dataset.py)", type=str, default=None
    )
    parser.add_argument(
        "--restrict_mode", help="whether to restrict the human's actions to the predicted bounds", type=str,
        default="none", choices=["none", "maximal"]
    )
    parser.add_argument(
        "--shield", help="only use the learned policy to override --ego when it is unsafe", action="store_true"
    )
    parser.add_argument(
        "--epsilon", help="safety threshold of the shield", type=float, default=0.5
    )
    parser.add_argument(
        "--done_mode", help="when to stop a rollout: at the goal or a collision, or only at a collision", type=str,
        default="normal", choices=["normal", "collision"]
    )
    parser.add_argument("--ctrl_step", help="robot policy checkpoint (default: last)", type=int, default=None)
    parser.add_argument("--dstb_step", help="adversary checkpoint (default: last)", type=int, default=None)
    parser.add_argument("--critic_step", help="critic checkpoint (default: last)", type=int, default=None)
    parser.add_argument("--save_file", help="where to save results", type=str, default="results/closed_loop.npz")
    main(parser.parse_args())
