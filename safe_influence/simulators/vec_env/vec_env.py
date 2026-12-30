# --------------------------------------------------------
# Copyright (c) 2023 Princeton University
# Email: kaichieh@princeton.edu
# Licensed under The MIT License [see LICENSE for details]
#
# Adapted from https://github.com/SafeRoboticsLab/simulators
# --------------------------------------------------------

"""A class for vectorized environments especially for RL training.

Modified from stable-baseline3 and https://github.com/allenzren/alano.
"""

import torch as th
from .subproc_vec_env import SubprocVecEnv, DummyVecEnv


class VecEnvBase(SubprocVecEnv):
  """
  Mostly for torch
  """

  def __init__(
      self, venv, cpu_offset=0, device: str = th.device("cpu"),
      start_method=None
  ):
    super(VecEnvBase, self).__init__(
        venv, cpu_offset, start_method=start_method
    )
    self.device = device

  def reset(self, **kwargs):
    obs = super().reset(**kwargs)
    return th.FloatTensor(obs).to(self.device)

  def reset_one(self, index, **kwargs):
    obs = self.env_method('reset', indices=[index], **kwargs)[0]
    return th.FloatTensor(obs).to(self.device)

  # Overrides
  def step_async(self, actions):
    if isinstance(actions, th.Tensor):
      actions = actions.cpu().numpy()
    super().step_async(actions)

  # Overrides
  def step_wait(self):
    obs, reward, done, info = super().step_wait()
    obs = th.FloatTensor(obs).to(self.device)
    reward = th.FloatTensor(reward).unsqueeze(dim=1).float()
    return obs, reward, done, info


class DummyVecEnvBase(VecEnvBase, DummyVecEnv):
  """
  `VecEnvBase` that steps the environments in the current process.
  """
