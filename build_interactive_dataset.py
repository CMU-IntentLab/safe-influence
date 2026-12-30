"""
Splits simulated timesteps into "interactive" ones, where the human's goal changes within the
robot's planning horizon, and "non-interactive" ones.
"""

import os
import numpy as np
import torch
from tqdm import tqdm

from safe_influence.human_model import run_influence_traj
from safe_influence.simulators.manip_2d import Manip2DEnv
from safe_influence.utils.config import make_parser, load_config


def main(args):
    cfg = load_config(args)
    np.random.seed(int(cfg.environment.seed))
    env = Manip2DEnv(cfg.environment)

    if not hasattr(cfg.arch, "plan_len"):
        raise ValueError("Need to specify plan_len in config file for data processing")

    stats = torch.load(cfg.train.stats_file, weights_only=True)
    stats_mean = stats["input_traj_mean"].squeeze(2).numpy()
    stats_std = stats["input_traj_std"].squeeze(2).numpy()

    # grab the sizes of inputs from config
    hist_len = int(cfg.arch.hist_len)
    pred_len = int(cfg.arch.pred_len)
    plan_len = int(cfg.arch.plan_len)
    cbp_idxs = list(cfg.arch.cbp_idxs)

    # inputs, inputs_cbp: predictor inputs without and with the robot's plan (normalized)
    # labels_u: the human's next actions (not normalized)
    keys = ["inputs", "inputs_cbp", "labels_u", "states", "ee1_goals", "ee2_goals"]
    datasets = {name: {key: [] for key in keys} for name in ["interactive", "non_interactive"]}

    for _ in tqdm(range(args.num_traj)):
        states, observations, actions, goals, human_goal_changed_times = run_influence_traj(
            env, env.goals.T, env.goal_classes, human_type=args.human, restrict_init=True
        )
        obs = (np.vstack(observations[:-1])[:,12:28] - stats_mean) / stats_std
        dstb = np.hstack(actions["dstb"]).T
        traj_len, n_features = obs.shape
        n_steps = traj_len - pred_len # we would need to zero-pad the labels after this

        data = {key: [] for key in keys}
        for index in range(n_steps):
            # zero-pad the history at the start of the trajectory, and the plan at the end
            hist = np.zeros((hist_len, n_features))
            past = obs[max(index-hist_len+1, 0):index+1]
            hist[hist_len-past.shape[0]:] = past
            plan = np.zeros((plan_len, n_features))
            future = obs[index+1:index+1+plan_len]
            plan[:future.shape[0]] = future

            data["inputs"].append(hist.reshape(-1))
            data["inputs_cbp"].append(np.hstack([hist.reshape(-1), plan[:,cbp_idxs].reshape(-1)]))
            data["labels_u"].append(dstb[index:index+pred_len].reshape(-1))
        data["states"] = np.hstack(states[:n_steps]).T
        data["ee1_goals"] = np.hstack(goals["ee1"][:n_steps]).T
        data["ee2_goals"] = np.hstack(goals["ee2"][:n_steps]).T

        # include all steps where the goal change occurs in the plan horizon
        interactive = np.zeros(n_steps, dtype=bool)
        for idx in human_goal_changed_times:
            if 0 < idx < n_steps:
                interactive[max(idx-plan_len, 0):idx+1] = True

        for key in keys:
            values = np.vstack(data[key])
            datasets["interactive"][key].append(values[interactive])
            datasets["non_interactive"][key].append(values[~interactive])

    os.makedirs(args.save_dir, exist_ok=True)
    for name, dataset in datasets.items():
        dataset = {key: torch.from_numpy(np.vstack(values)).float() for key, values in dataset.items()}
        path = os.path.join(args.save_dir, f"{name}.pt")
        torch.save(dataset, path)
        print(f"Saved {dataset['inputs'].shape[0]} {name} timesteps to {path}")


if __name__ == "__main__":
    parser = make_parser(__doc__, "config/predictor_slide.yaml")
    parser.add_argument(
        "-n", "--num_traj", help="number of trajectories to generate", type=int, default=100
    )
    parser.add_argument(
        "--human", help="how the human picks its goal", type=str,
        default="influenceable", choices=["influenceable", "adversarial"]
    )
    parser.add_argument("--save_dir", help="where to save the datasets", type=str, default="data")
    main(parser.parse_args())
