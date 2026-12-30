"""Config loading and run setup shared by the scripts."""

import argparse
import os
import sys
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf

from safe_influence.utils.logging import PrintLogger


def make_parser(description, default_config):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "-cf", "--config_file", help="config file path", type=str, default=default_config
    )
    parser.add_argument(
        "overrides", nargs="*",
        help="config values to override, for example: solver.device=cpu solver.use_wandb=true"
    )
    return parser


def load_config(args):
    cfg = OmegaConf.load(args.config_file)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    OmegaConf.resolve(cfg)
    return cfg


def set_seed(seed):
    """Seeds NumPy and PyTorch (network weights, sampled actions, and shuffling)."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def init_wandb(cfg_log, cfg):
    """Starts a W&B run if enabled. By default it goes to the entity you are logged in to."""
    if cfg_log.use_wandb:
        wandb.init(
            entity=cfg_log.get("wandb_entity"), project=cfg_log.project_name,
            name=cfg_log.name, config=OmegaConf.to_container(cfg)
        )


def setup_rl_run(cfg):
    """Sets the seed, creates the output folder, saves the config, and starts logging."""
    set_seed(cfg.environment.seed)
    out_folder = cfg.solver.out_folder
    os.makedirs(out_folder, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(out_folder, 'config.yaml'))
    log_path = os.path.join(out_folder, 'log.txt')
    if os.path.exists(log_path):
        os.remove(log_path)
    sys.stdout = PrintLogger(log_path)
    sys.stderr = PrintLogger(log_path)
    init_wandb(cfg.solver, cfg)
