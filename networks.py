import torch
import torch.nn as nn
from torch.distributions import Normal


class PolicyNetwork(nn.Module):
    """Gaussian policy network for continuous action spaces."""
    
    def __init__(self, obs_dim, act_dim, hidden_sizes=(64, 64)):
        super().__init__()
        self.mean_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_sizes[0]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[1], act_dim)
        )
        # Initialize log_std to -0.5, giving initial std ≈ 0.6
        self.log_std = nn.Parameter(torch.ones(act_dim) * -0.5)
    
    def forward(self, obs):
        mean = self.mean_net(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)
    
    def get_action(self, obs, deterministic=False):
        """Sample action from policy with tanh squashing."""
        dist = self.forward(obs)
        if deterministic:
            action_raw = dist.mean
        else:
            action_raw = dist.sample()
        
        # Apply tanh squash to bound actions in [-1, 1]
        action = torch.tanh(action_raw)
        
        # Compute log_prob and apply tanh correction
        log_prob = dist.log_prob(action_raw).sum(dim=-1)
        # Correct for tanh squashing: log_prob -= log(1 - tanh^2(action))
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        
        return action, log_prob
    
    def evaluate_actions(self, obs, actions):
        """Evaluate log probability and entropy of actions.
        Note: actions should be the tanh-squashed actions in [-1, 1].
        """
        dist = self.forward(obs)
        
        # Inverse tanh to get raw actions (atanh)
        # Clamp to avoid numerical issues at boundaries
        actions_clamped = torch.clamp(actions, -0.999, 0.999)
        action_raw = torch.atanh(actions_clamped)
        
        # Compute log_prob for raw action
        log_prob = dist.log_prob(action_raw).sum(dim=-1)
        # Apply tanh correction
        log_prob -= torch.log(1 - actions.pow(2) + 1e-6).sum(dim=-1)
        
        # Entropy: use base Normal distribution entropy (approximation for tanh-squashed)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, entropy


class ValueNetwork(nn.Module):
    """Value network for estimating state values."""
    
    def __init__(self, obs_dim, hidden_sizes=(64, 64)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_sizes[0]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.Tanh(),
            nn.Linear(hidden_sizes[1], 1)
        )
    
    def forward(self, obs):
        return self.net(obs).squeeze(-1)
