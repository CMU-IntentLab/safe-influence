<div align="center">
    <h1>Robots that Learn to Safely Influence via Prediction-Informed Reach-Avoid Dynamic Games (ICRA 2025)</h1>
    <a href="https://cmu-intentlab.github.io/safe-influence/">Homepage</a>
    <span>&nbsp;&nbsp;•&nbsp;&nbsp;</span>
    <a href="https://arxiv.org/abs/2409.12153">Paper</a>
    <br />
</div>

---

This is the repository for [Robots that Learn to Safely Influence via Prediction-Informed Reach-Avoid Dynamic Games](https://cmu-intentlab.github.io/safe-influence/).

<p align="center">
 <img width="1200" src="assets/system_diagram.png" alt="Overview of SLIDE">
</p>

---

## Overview

SLIDE is our method (Safely Leveraging Influence in Dynamic Environments) that trains a robot policy to safely reach a goal while accounting for the influence it has on a human collaborator. It solves a reach-avoid game using an adversarial RL formulation in which the human's actions are limited to those that a conditional behavior predictor considers likely, given the robot's plan.

This repository has the simulated manipulation environment from the paper, our method, and the two baselines from the paper:

| Name in configs | Method | Human's actions during training |
|---|---|---|
| `slide` | SLIDE (ours) | likely under a predictor conditioned on the robot's plan |
| `marginal` | Marginal-RA | likely under a predictor that doesn't see the robot's plan |
| `robust` | Robust-RA | any feasible action |

## Installation

```bash
git clone https://github.com/CMU-IntentLab/safe-influence.git
cd safe-influence
pip install --upgrade pip
pip install -r requirements.txt
```

The paper's results used Python 3.8 with the versions listed in the comments of `requirements.txt`. The code also runs with newer versions (tested with Python 3.13 and NumPy 2.5).

## Training

Run all commands from the root of the repository. This trains SLIDE; for the other methods, replace `slide` with `marginal` or `robust` (`robust` has no predictor, so skip step 2).

```bash
# 1. simulate human-robot interactions (shared by both predictors)
python generate_data.py
# 2. train the predictor
python train_predictor.py -cf config/predictor_slide.yaml
# 3. pretrain the robot's policy against random human actions
python pretrain_ctrl.py -cf config/pretrain_ctrl_slide.yaml
# 4. pretrain the adversarial human against the robot's policy
python pretrain_dstb.py -cf config/pretrain_dstb_slide.yaml
# 5. train both jointly
python train_isaacs.py -cf config/isaacs_slide.yaml
```

On an RTX 4090 with 16 parallel environments, steps 3-5 took about 8 hours in total for `robust`, 28 for `marginal`
and 67 for `slide`.

Any config value can be overridden from the command line, for example:

```bash
python train_isaacs.py -cf config/isaacs_slide.yaml solver.device=cpu solver.use_wandb=true
```

Models are saved in `experiments/`. By default, each stage starts from the last checkpoint of the previous one. You can choose another checkpoint by changing `pretrained_path` in the yaml or via CLI.

## Evaluation

Closed-loop performance (Tables I and IV). This evaluates SLIDE; for the other learned methods, replace `slide` with `marginal` or `robust`.

```bash
python eval_closed_loop.py -cf config/isaacs_slide.yaml
# baselines
python eval_closed_loop.py -cf config/isaacs_robust.yaml --ego goal_reach  # NoSafety
python eval_closed_loop.py -cf config/isaacs_robust.yaml --ego ssa         # SSA
```

Options:

```
python eval_closed_loop.py -cf CONFIG [--ego {trained,goal_reach,ssa}]
                           [--human {influenceable,stubborn,adversarial}]
                           [--ctrl_step STEP] [-n NUM] [--save_file FILE]

  -cf CONFIG        config of the method to evaluate
  --ego             how the robot acts (default: trained)
                      trained        the learned policy
                      goal_reach     moves to its goal with no safety (NoSafety)
                      ssa            safe set algorithm (SSA)
  --human           how the human picks its goal (default: influenceable)
                      influenceable  responds to the robot's likely goal
                      stubborn       never changes its goal
                      adversarial    moves to the robot's likely goal
  --ctrl_step STEP  training step of the policy checkpoint to load (default: last)
  -n NUM            number of rollouts (default: 1000)
  --save_file FILE  where to save the results (default: results/closed_loop.npz)
```

Run `python eval_closed_loop.py --help` for the remaining options.

For example, to evaluate the final SLIDE policy with an influenceable human (the step is written out here, but the last checkpoint is also the default):

```bash
python eval_closed_loop.py -cf config/isaacs_slide.yaml --human influenceable --ctrl_step 6000016 --save_file results/slide_influenceable.npz
```

Prediction error and size of the predicted action bounds (Tables II and III):

```bash
python build_interactive_dataset.py
python eval_predictor.py -cf config/predictor_slide.yaml
```

## Code structure

- `safe_influence/simulators/manip_2d.py`: the environment, including how predictions restrict the human's actions
- `safe_influence/human_model.py`: the simulated human, which infers the robot's goal and picks its own in response
- `safe_influence/agent/traj_predictor.py`: the predictors
- `safe_influence/agent/`: reinforcement learning, adapted from ISAACS

## Acknowledgements

The reinforcement learning code is adapted from [ISAACS](https://github.com/SafeRoboticsLab/ISAACS) and its
[simulators](https://github.com/SafeRoboticsLab/simulators) (MIT License, Copyright (c) 2023 Princeton University).
Files that contain their code keep the original header.

## Other notes

The paper mistakenly says that both the actor and critic networks were trained with a hidden size of 256. In reality, only the actor networks were trained with hidden size 256, and the critic networks were trained with hidden size 128. All the configs in this repository match this setting that the paper's results come from. 

## Citation

```bibtex
@inproceedings{pandya2025robots,
  title={Robots that Learn to Safely Influence via Prediction-Informed Reach-Avoid Dynamic Games},
  author={Pandya, Ravi and Liu, Changliu and Bajcsy, Andrea},
  booktitle={2025 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={14330--14337},
  year={2025},
  doi={10.1109/ICRA55743.2025.11128803}
}
```
