import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class PPOBuffer:
    """Buffer for storing trajectories."""
    
    def __init__(self, size, obs_dim, act_dim, gamma=0.99, lam=0.95):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.cost_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.cost_val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.cost_adv_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.cost_ret_buf = np.zeros(size, dtype=np.float32)
        
        self.gamma = gamma
        self.lam = lam
        self.ptr = 0
        self.path_start_idx = 0
        self.max_size = size
    
    def store(self, obs, act, rew, cost, val, cost_val, logp):
        """Store one transition."""
        assert self.ptr < self.max_size
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.cost_buf[self.ptr] = cost
        self.val_buf[self.ptr] = val
        self.cost_val_buf[self.ptr] = cost_val
        self.logp_buf[self.ptr] = logp
        self.ptr += 1
    
    def finish_path(self, last_val=0, last_cost_val=0):
        """Compute GAE advantages when trajectory ends."""
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        costs = np.append(self.cost_buf[path_slice], last_cost_val)  # Use bootstrap value for cost
        vals = np.append(self.val_buf[path_slice], last_val)
        cost_vals = np.append(self.cost_val_buf[path_slice], last_cost_val)
        
        # GAE-Lambda advantage calculation for rewards
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = self._discount_cumsum(deltas, self.gamma * self.lam)
        
        # GAE-Lambda advantage calculation for costs
        cost_deltas = costs[:-1] + self.gamma * cost_vals[1:] - cost_vals[:-1]
        self.cost_adv_buf[path_slice] = self._discount_cumsum(cost_deltas, self.gamma * self.lam)
        
        # Compute returns
        self.ret_buf[path_slice] = self._discount_cumsum(rews, self.gamma)[:-1]
        self.cost_ret_buf[path_slice] = self._discount_cumsum(costs, self.gamma)[:-1]
        
        self.path_start_idx = self.ptr
    
    def get(self):
        """Get all data from buffer."""
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0
        
        # Normalize advantages
        adv_mean, adv_std = np.mean(self.adv_buf), np.std(self.adv_buf)
        self.adv_buf = (self.adv_buf - adv_mean) / (adv_std + 1e-8)
        
        cost_adv_mean, cost_adv_std = np.mean(self.cost_adv_buf), np.std(self.cost_adv_buf)
        self.cost_adv_buf = (self.cost_adv_buf - cost_adv_mean) / (cost_adv_std + 1e-8)
        
        return {
            'obs': torch.FloatTensor(self.obs_buf),
            'act': torch.FloatTensor(self.act_buf),
            'ret': torch.FloatTensor(self.ret_buf),
            'cost_ret': torch.FloatTensor(self.cost_ret_buf),
            'adv': torch.FloatTensor(self.adv_buf),
            'cost_adv': torch.FloatTensor(self.cost_adv_buf),
            'logp': torch.FloatTensor(self.logp_buf),
        }
    
    def _discount_cumsum(self, x, discount):
        """Compute discounted cumulative sums."""
        cumsum = np.zeros_like(x)
        cumsum[-1] = x[-1]
        for t in reversed(range(len(x) - 1)):
            cumsum[t] = x[t] + discount * cumsum[t + 1]
        return cumsum


class PPO:
    """Proximal Policy Optimization with Lagrangian constraints."""
    
    def __init__(self, policy, value_net, cost_value_net, lagrange,
                 policy_lr=3e-4, value_lr=1e-3, clip_ratio=0.2,
                 train_iters=10, target_kl=0.01, minibatch_size=256):
        self.policy = policy
        self.value_net = value_net
        self.cost_value_net = cost_value_net
        self.lagrange = lagrange
        
        self.policy_optimizer = optim.Adam(policy.parameters(), lr=policy_lr)
        self.value_optimizer = optim.Adam(value_net.parameters(), lr=value_lr)
        self.cost_value_optimizer = optim.Adam(cost_value_net.parameters(), lr=value_lr)
        
        self.clip_ratio = clip_ratio
        self.train_iters = train_iters
        self.target_kl = target_kl
        self.minibatch_size = minibatch_size
    
    def update(self, data):
        """Update policy and value networks using minibatch PPO."""
        obs = data['obs']
        act = data['act']
        adv = data['adv']
        cost_adv = data['cost_adv']
        ret = data['ret']
        cost_ret = data['cost_ret']
        logp_old = data['logp']
        
        batch_size = obs.shape[0]
        
        # Track metrics
        policy_losses = []
        value_losses = []
        cost_value_losses = []
        kl_divs = []
        
        # Update policy with minibatches
        for epoch in range(self.train_iters):
            # Shuffle indices for minibatch sampling
            indices = torch.randperm(batch_size)
            
            # Process minibatches
            for start in range(0, batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_indices = indices[start:end]
                
                # Get minibatch data
                mb_obs = obs[mb_indices]
                mb_act = act[mb_indices]
                mb_adv = adv[mb_indices]
                mb_cost_adv = cost_adv[mb_indices]
                mb_logp_old = logp_old[mb_indices]
                
                # Policy update
                self.policy_optimizer.zero_grad()
                
                logp, entropy = self.policy.evaluate_actions(mb_obs, mb_act)
                ratio = torch.exp(logp - mb_logp_old)
                
                # Lagrangian objective: maximize reward - lambda * cost
                combined_adv = mb_adv - self.lagrange.lagrangian_multiplier * mb_cost_adv
                
                # PPO clipped objective
                clip_adv = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * combined_adv
                loss_pi = -(torch.min(ratio * combined_adv, clip_adv)).mean()
                loss_pi -= 0.01 * entropy.mean()  # Entropy bonus
                
                loss_pi.backward()
                self.policy_optimizer.step()
                
                policy_losses.append(loss_pi.item())
                
                # Track KL divergence
                with torch.no_grad():
                    kl = (mb_logp_old - logp).mean().item()
                    kl_divs.append(kl)
            
            # Early stopping based on KL divergence
            mean_kl = np.mean(kl_divs[-len(range(0, batch_size, self.minibatch_size)):])
            if mean_kl > 1.5 * self.target_kl:
                break
        
        # Update value network with minibatches
        for _ in range(self.train_iters):
            indices = torch.randperm(batch_size)
            for start in range(0, batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_indices = indices[start:end]
                
                mb_obs = obs[mb_indices]
                mb_ret = ret[mb_indices]
                
                self.value_optimizer.zero_grad()
                val_pred = self.value_net(mb_obs)
                loss_v = ((val_pred - mb_ret) ** 2).mean()
                loss_v.backward()
                self.value_optimizer.step()
                
                value_losses.append(loss_v.item())
        
        # Update cost value network with minibatches
        for _ in range(self.train_iters):
            indices = torch.randperm(batch_size)
            for start in range(0, batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_indices = indices[start:end]
                
                mb_obs = obs[mb_indices]
                mb_cost_ret = cost_ret[mb_indices]
                
                self.cost_value_optimizer.zero_grad()
                cost_val_pred = self.cost_value_net(mb_obs)
                loss_cv = ((cost_val_pred - mb_cost_ret) ** 2).mean()
                loss_cv.backward()
                self.cost_value_optimizer.step()
                
                cost_value_losses.append(loss_cv.item())
        
        return {
            'loss_pi': np.mean(policy_losses),
            'loss_v': np.mean(value_losses),
            'loss_cv': np.mean(cost_value_losses),
            'kl': np.mean(kl_divs),
        }
