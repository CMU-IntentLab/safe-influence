"""Step 1: simulates human-robot interactions to train the predictors on."""

import os
import numpy as np
import torch
from tqdm import tqdm

from safe_influence.human_model import run_influence_traj
from safe_influence.simulators.manip_2d import Manip2DEnv
from safe_influence.utils.config import make_parser, load_config


def main(args):
    cfg = load_config(args)
    np.random.seed(cfg.environment.seed)

    env = Manip2DEnv(cfg.environment)
    goals = env.goals.T
    goal_classes = env.goal_classes

    all_data = []
    for _ in tqdm(range(args.num_traj)):
        _, obs_hist, actions, _, _ = run_influence_traj(env, goals, goal_classes, human_type=args.human)
        # inputs are both end effector positions and the goals, labels are the human's actions
        inputs = np.vstack(obs_hist[:-1])[:,12:28]
        all_data.append(np.hstack((inputs, np.hstack(actions["dstb"]).T)))

    # shape is (traj_len, n_features + 2, n_traj)
    all_data = torch.tensor(np.dstack(all_data)).float()

    os.makedirs(os.path.dirname(cfg.data_path), exist_ok=True)
    torch.save(all_data, cfg.data_path)
    print(f"Saved data to {cfg.data_path}")


if __name__ == "__main__":
    parser = make_parser(__doc__, "config/data.yaml")
    parser.add_argument(
        "-n", "--num_traj", help="number of trajectories to generate", type=int, default=2000
    )
    parser.add_argument(
        "--human", help="how the human picks its goal", type=str,
        default="influenceable", choices=["influenceable", "adversarial"]
    )
    main(parser.parse_args())
