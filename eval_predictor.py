"""Evaluates a predictor's displacement error and the size of its bounds (Tables II and III)."""

import os
import numpy as np
import torch

from safe_influence.agent.traj_predictor import PREDICTORS
from safe_influence.simulators.manip_2d import Manip2DEnv
from safe_influence.utils.config import make_parser, load_config


def rollout_ee(manipulator, state, controls):
    """End effector positions of the arm when applying the given controls."""
    ee_states = np.zeros((controls.shape[0], 2))
    for i, u in enumerate(controls):
        state = manipulator.rk4(state, u.reshape(-1,1))
        state[2:4] = np.maximum(np.minimum(state[2:4], np.pi), -np.pi)
        ee_states[i] = manipulator.fk(state).reshape(-1)
    return ee_states


def print_results(name, ades, fdes, bound_sizes):
    print(f"Type: {name}")
    print(f"Number of samples: {ades.shape[0]}")
    print(f"Average 1-step displacement error: {np.mean(ades)} +/- {np.std(ades)}")
    print(f"Average final displacement error: {np.mean(fdes)} +/- {np.std(fdes)}")
    print(f"Average bound size: {bound_sizes.mean(axis=0)} +/- {bound_sizes.std(axis=0)}")
    print()


def main(args):
    cfg = load_config(args)
    env = Manip2DEnv(cfg.environment)
    u_min = torch.from_numpy(env.action_space["dstb"].low.reshape(-1)).float()
    u_max = torch.from_numpy(env.action_space["dstb"].high.reshape(-1)).float()

    predictor = PREDICTORS[cfg.arch.predictor](cfg.arch)
    model_path = os.path.join(cfg.train.out_folder, "model", "predictor_final.pt")
    predictor.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    predictor.eval()
    input_key = "inputs_cbp" if predictor.uses_plan else "inputs"
    pred_len = int(cfg.arch.pred_len)

    all_results = []
    for name in ["interactive", "non_interactive"]:
        data = torch.load(os.path.join(args.data_dir, f"{name}.pt"), weights_only=True)
        n = data[input_key].shape[0]
        with torch.no_grad():
            dist_pred = predictor(data[input_key])
            probs = dist_pred.mixture_distribution.probs
            means = dist_pred.component_distribution.mean.reshape(n, probs.shape[1], pred_len, 2)
            stds = dist_pred.component_distribution.stddev.reshape(n, probs.shape[1], pred_len, 2)

        # most likely mode, unnormalized
        u_pred = means[torch.arange(n), probs.argmax(dim=1)]
        u_pred = ((u_pred + 1)/2 * (u_max - u_min) + u_min).numpy()
        u_true = data["labels_u"].numpy().reshape((n, pred_len, 2))

        # bounds that contain mean +/- 1 std of all modes with probability > 0.05
        likely = (probs > 0.05)[:,:,None,None]
        lower_bounds = torch.where(likely, means - stds, torch.inf).amin(dim=(1,2))
        upper_bounds = torch.where(likely, means + stds, -torch.inf).amax(dim=(1,2))
        lower_bounds = torch.clip((lower_bounds + 1)/2 * (u_max - u_min) + u_min, u_min, u_max)
        upper_bounds = torch.clip((upper_bounds + 1)/2 * (u_max - u_min) + u_min, u_min, u_max)
        bound_sizes = (upper_bounds - lower_bounds).numpy()

        # roll forward dynamics from corresponding initial states
        ades = np.zeros(n)
        fdes = np.zeros(n)
        for i in range(n):
            human_state = data["states"][i,4:8].numpy().reshape(-1,1)
            ee_pred = rollout_ee(env.manipulator2, human_state, u_pred[i])
            ee_true = rollout_ee(env.manipulator2, human_state, u_true[i])
            ades[i] = np.linalg.norm(ee_pred[0] - ee_true[0])
            fdes[i] = np.linalg.norm(ee_pred[-1] - ee_true[-1])

        print_results(name, ades, fdes, bound_sizes)
        all_results.append((ades, fdes, bound_sizes))

    print_results("overall", *[np.concatenate(r) for r in zip(*all_results)])


if __name__ == "__main__":
    parser = make_parser(__doc__, "config/predictor_slide.yaml")
    parser.add_argument(
        "--data_dir", help="folder with the datasets made by build_interactive_dataset.py", type=str, default="data"
    )
    main(parser.parse_args())
