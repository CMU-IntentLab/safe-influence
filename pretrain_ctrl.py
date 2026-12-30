# --------------------------------------------------------
# ISAACS: Iterative Soft Adversarial Actor-Critic for Safety
# https://arxiv.org/abs/2212.03228
# Copyright (c) 2023 Princeton University
# Email: kaichieh@princeton.edu, duyn@princeton.edu
# Licensed under The MIT License [see LICENSE for details]
#
# Adapted from https://github.com/SafeRoboticsLab/ISAACS
# --------------------------------------------------------

"""Step 3: pretrains the robot's policy against random human actions."""

import os
from types import SimpleNamespace

from safe_influence.agent.naive_rl_dr import NaiveRLDomainRandomization
from safe_influence.simulators.manip_2d import Manip2DEnv
from safe_influence.utils.config import make_parser, load_config, setup_rl_run
from safe_influence.utils.logging import save_obj


def main(args):
  cfg = load_config(args)
  setup_rl_run(cfg)

  # Constructs environment.
  env = Manip2DEnv(cfg.environment)

  # Constructs solver.
  print("\n== Solver information ==")
  solver = NaiveRLDomainRandomization(cfg.solver, cfg.train, cfg.arch, cfg.environment)
  policy = solver.policy
  env.agent.init_policy(
      policy_type="NNCS", cfg=SimpleNamespace(device=policy.device),
      actor=policy.actor.net
  )
  print(f"Agent uses: {policy.device}")

  # Training starts.
  print("\n== Learning starts ==")
  train_record, train_progress, violation_record, episode_record, pq_top_k = (
      solver.learn(env)
  )
  train_dict = {}
  train_dict['train_record'] = train_record
  train_dict['train_progress'] = train_progress
  train_dict['violation_record'] = violation_record
  train_dict['episode_record'] = episode_record
  train_dict['pq_top_k'] = list(pq_top_k.queue)
  save_obj(train_dict, os.path.join(cfg.solver.out_folder, 'train'))


if __name__ == "__main__":
  main(make_parser(__doc__, "config/pretrain_ctrl_slide.yaml").parse_args())
