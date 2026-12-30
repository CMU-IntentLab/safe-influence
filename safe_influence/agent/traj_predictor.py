"""Trajectory predictors for the human arm (Gaussian mixture models)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_units=(256, 256), hidden_activation=nn.ReLU, output_activation=None):
        super().__init__()
        self.layers = nn.ModuleList()
        in_features = input_dim
        for units in hidden_units:
            self.layers.append(nn.Linear(in_features, units))
            self.layers.append(hidden_activation())
            in_features = units
        self.layers.append(nn.Linear(in_features, output_dim))
        if output_activation is not None:
            self.layers.append(output_activation())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class GoalConditionedGMM(nn.Module):
    """
    Marginal predictor: maps the interaction history and the goals to a mixture
    over the human's next `pred_len` actions (normalized to [-1, 1]).
    """
    uses_plan = False # whether the input contains the robot's plan

    def __init__(self, cfg_arch, activation=nn.ReLU):
        super().__init__()
        self.input_dim = self.get_input_dim(cfg_arch)
        self.mlp_out_dim = int(cfg_arch.mlp.out_dim)
        self.n_components = int(cfg_arch.n_components)
        self.out_dim = int(cfg_arch.out_dim)
        hidden_dims = list(cfg_arch.mlp.hidden_dims)

        self.min_std = 0.01

        self.mlp = MLP(self.input_dim, self.mlp_out_dim, hidden_units=hidden_dims, hidden_activation=activation, output_activation=activation)
        self.pi = nn.Linear(self.mlp_out_dim, self.n_components) # mixture weights
        self.mu = nn.Linear(self.mlp_out_dim, self.n_components*self.out_dim) # means
        self.sigma = nn.Linear(self.mlp_out_dim, self.n_components*self.out_dim) # std devs

    @staticmethod
    def get_input_dim(cfg_arch):
        return int(cfg_arch.hist_len) * int(cfg_arch.n_features)

    def forward(self, x):
        x = self.mlp(x)
        logits = self.pi(x)
        # squash means to be [-1, 1] using tanh
        means = torch.tanh(self.mu(x).view(-1, self.n_components, self.out_dim))
        scales = F.softplus(self.sigma(x).view(-1, self.n_components, self.out_dim)) + self.min_std

        return D.MixtureSameFamily(
            mixture_distribution=D.Categorical(logits=logits),
            component_distribution=D.Independent(D.Normal(loc=means, scale=scales), 1),
        )


class GoalConditionedCBP(GoalConditionedGMM):
    """
    Conditional behavior predictor (used by SLIDE). Same network as the marginal
    predictor, but its input also contains the robot's future plan.
    """
    uses_plan = True

    @staticmethod
    def get_input_dim(cfg_arch):
        history_dim = GoalConditionedGMM.get_input_dim(cfg_arch)
        return history_dim + int(cfg_arch.plan_len) * int(cfg_arch.n_features_plan)


PREDICTORS = {
    "GoalConditionedGMM": GoalConditionedGMM,
    "GoalConditionedCBP": GoalConditionedCBP,
}
