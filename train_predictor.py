"""Step 2: trains a predictor of the human's future actions."""

import os
import torch
from torch.utils.data import DataLoader, Dataset
import wandb

from safe_influence.agent.traj_predictor import PREDICTORS
from safe_influence.utils.config import make_parser, load_config, init_wandb, set_seed


def compute_stats(input_traj):
    # NOTE: shape is (traj_len, n_features, n_traj)
    stats = {}
    input_stacked = input_traj.reshape((input_traj.shape[0]*input_traj.shape[2],input_traj.shape[1],1))
    stats["input_traj_mean"] = torch.mean(input_stacked, dim=0, keepdim=True)
    std = torch.std(input_stacked, dim=0, keepdim=True)
    std[std == 0] = 1
    stats["input_traj_std"] = std
    return stats


class Manip2DDataset(Dataset):
    """
    Inputs are the last `hist_len` observations (and for CBP, the next `plan_len`
    robot positions). Targets are the human's next `pred_len` actions.
    """
    def __init__(self, cfg, mode="train"):
        self.hist_len = cfg.arch.hist_len # how many past states to consider
        self.pred_len = cfg.arch.pred_len # how many future states to predict

        data = torch.load(cfg.train.data_path, weights_only=True)
        n_train = int((1 - cfg.train.val_split)*data.shape[2])
        data = data[:,:,:n_train] if mode == "train" else data[:,:,n_train:]

        self.traj_len = data.shape[0] - self.pred_len # make sure we never zero-pad the target
        self.n_traj = data.shape[2]

        self.uses_plan = PREDICTORS[cfg.arch.predictor].uses_plan
        if self.uses_plan:
            self.plan_len = int(cfg.arch.plan_len)
            self.cbp_idxs = list(cfg.arch.cbp_idxs)
            assert len(self.cbp_idxs) == int(cfg.arch.n_features_plan)

        n_features = int(cfg.arch.n_features)
        self.input = data[:,:n_features,:]
        self.target = data[:,n_features:,:]

        # normalize inputs with statistics of the training data
        if mode == "train":
            stats = compute_stats(self.input)
            torch.save(stats, cfg.train.stats_file)
        else:
            stats = torch.load(cfg.train.stats_file, weights_only=True)
        self.input = (self.input - stats["input_traj_mean"]) / stats["input_traj_std"]

        # normalize targets with action limits
        u_min = torch.tensor(cfg.environment.manipulator2.u_min).float().reshape(1, -1, 1)
        u_max = torch.tensor(cfg.environment.manipulator2.u_max).float().reshape(1, -1, 1)
        self.target = (self.target - u_min) / (u_max - u_min) * 2 - 1

    def __getitem__(self, index):
        # convert index to traj index and index within traj
        traj_idx = index // self.traj_len
        index = index % self.traj_len

        # history, zero-padded at the start of the trajectory
        hist = self.input[max(index-self.hist_len+1, 0):index+1,:,traj_idx]
        in_data = torch.zeros(self.hist_len, self.input.shape[1])
        in_data[self.hist_len-hist.shape[0]:] = hist
        in_data = in_data.flatten()

        # if we're doing CBP, grab the robot's future states as well
        if self.uses_plan:
            future = self.input[index+1:min(index+1+self.plan_len, self.traj_len),:,traj_idx]
            plan = torch.zeros(self.plan_len, len(self.cbp_idxs))
            plan[:future.shape[0]] = future[:,self.cbp_idxs]
            in_data = torch.cat((in_data, plan.flatten()))

        target = self.target[index:index+self.pred_len,:,traj_idx]

        return in_data, target.flatten()

    def __len__(self):
        return self.traj_len * self.n_traj


def loss_fn(target, pred):
    nll = -pred.log_prob(target).mean()
    mse = torch.mean((target - pred.mean)**2)
    return nll + mse


def save_model(predictor, cfg, name):
    model_dir = os.path.join(cfg.train.out_folder, "model")
    os.makedirs(model_dir, exist_ok=True)
    torch.save(predictor.state_dict(), os.path.join(model_dir, f"predictor_{name}.pt"))


def train(predictor, train_loader, val_loader, optimizer, cfg):
    device = cfg.train.device
    step = 0
    for epoch in range(cfg.train.n_epochs):
        predictor.train()
        for i, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            loss = loss_fn(target.to(device), predictor(data.to(device)))
            loss.backward()
            optimizer.step()
            if i % 100 == 0:
                print(f"Epoch {epoch}, Iter {i}, Loss: {loss.item()}")
                if cfg.train.use_wandb:
                    wandb.log({"Loss": loss.item()}, step=step)
            step += 1

        predictor.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                val_loss += loss_fn(target.to(device), predictor(data.to(device))).item()
        val_loss /= len(val_loader)
        print(f"Epoch {epoch}, Val Loss: {val_loss}")
        if cfg.train.use_wandb:
            wandb.log({"Val Loss": val_loss}, step=step)

        # checkpoint
        if epoch % cfg.train.save_every == 0:
            save_model(predictor, cfg, epoch)


def main(args):
    cfg = load_config(args)
    set_seed(cfg.environment.seed)
    init_wandb(cfg.train, cfg)

    predictor = PREDICTORS[cfg.arch.predictor](cfg.arch)
    predictor.to(cfg.train.device)

    train_dataset = Manip2DDataset(cfg, mode="train")
    val_dataset = Manip2DDataset(cfg, mode="val")
    train_loader = DataLoader(train_dataset, batch_size=cfg.train.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.train.batch_size, shuffle=False)
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    print(f"Total number of parameters in predictor: {sum(p.numel() for p in predictor.parameters())}")

    optimizer = torch.optim.Adam(predictor.parameters(), lr=cfg.train.lr)
    train(predictor, train_loader, val_loader, optimizer, cfg)
    save_model(predictor, cfg, "final")


if __name__ == "__main__":
    main(make_parser(__doc__, "config/predictor_slide.yaml").parse_args())
