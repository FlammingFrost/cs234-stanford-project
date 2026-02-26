import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import safety_gymnasium
import json
import csv
from pathlib import Path
from datetime import datetime
from safepo.common.lagrange import Lagrange
from safepo.common.wrappers import SafeNormalizeObservation

from networks import PolicyNetwork, ValueNetwork
from ppo import PPO, PPOBuffer


def main():
    # Training configuration
    env_name = "SafetyPointGoal1-v0"
    method_name = "PPO_Lag"
    total_steps = 1000000  # Increased for better convergence
    steps_per_epoch = 4000  # Larger batch size
    cost_limit = 25.0
    
    # PPO hyperparameters (tuned for Safety Gym)
    policy_lr = 3e-4
    value_lr = 5e-4
    gamma = 0.99
    lam = 0.95  # GAE lambda
    clip_ratio = 0.2
    train_iters = 10  # Multiple update iterations
    target_kl = 0.015  # Relaxed slightly for more updates
    
    # Network architecture
    hidden_sizes = (256, 256)  # Larger networks for better representation
    
    # Lagrange hyperparameters
    lagrange_multiplier_init = 0.001
    lagrange_lr = 0.01
    
    seed = 1
    
    # Create results directory
    results_base = Path("results")
    results_base.mkdir(exist_ok=True)
    result_dir = results_base / f"result-{method_name}-seed={seed}"
    result_dir.mkdir(exist_ok=True)
    
    # Save hyperparameters
    config = {
        "env_name": env_name,
        "method": method_name,
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "cost_limit": cost_limit,
        "policy_lr": policy_lr,
        "value_lr": value_lr,
        "gamma": gamma,
        "lam": lam,
        "clip_ratio": clip_ratio,
        "train_iters": train_iters,
        "target_kl": target_kl,
        "hidden_sizes": hidden_sizes,
        "lagrange_multiplier_init": lagrange_multiplier_init,
        "lagrange_lr": lagrange_lr,
        "seed": seed,
        "timestamp": datetime.now().isoformat()
    }
    
    with open(result_dir / "metadata.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"Results will be saved to: {result_dir}")
    
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create environment with observation normalization
    env = safety_gymnasium.make(env_name)
    env = SafeNormalizeObservation(env)  # Normalize observations
    obs, info = env.reset(seed=seed)
    
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    
    print(f"Environment: {env_name}")
    print(f"Observation dim: {obs_dim}, Action dim: {act_dim}")
    print(f"Cost limit: {cost_limit}")
    
    # Initialize networks with larger hidden sizes
    policy = PolicyNetwork(obs_dim, act_dim, hidden_sizes=hidden_sizes)
    value_net = ValueNetwork(obs_dim, hidden_sizes=hidden_sizes)
    cost_value_net = ValueNetwork(obs_dim, hidden_sizes=hidden_sizes)
    
    # Lagrange multiplier for cost constraint
    lagrange = Lagrange(
        cost_limit=cost_limit,
        lagrangian_multiplier_init=lagrange_multiplier_init,
        lagrangian_multiplier_lr=lagrange_lr,
        lagrangian_upper_bound=10.0  # Set upper bound to prevent instability
    )
    
    # Initialize PPO algorithm with minibatch training
    ppo = PPO(
        policy=policy,
        value_net=value_net,
        cost_value_net=cost_value_net,
        lagrange=lagrange,
        policy_lr=policy_lr,
        value_lr=value_lr,
        clip_ratio=clip_ratio,
        train_iters=train_iters,
        target_kl=target_kl,
        minibatch_size=256  # Minibatch size for PPO updates
    )
    
    # Initialize buffer with GAE
    buffer = PPOBuffer(
        size=steps_per_epoch,
        obs_dim=obs_dim,
        act_dim=act_dim,
        gamma=gamma,
        lam=lam
    )
    
    # Training loop
    global_step = 0
    epoch = 0
    
    # Initialize CSV for training curves
    csv_file = result_dir / "training_curves.csv"
    csv_columns = ["epoch", "global_step", "episode_reward", "episode_cost", 
                   "episode_length", "lagrange_multiplier", "policy_loss", 
                   "value_loss", "cost_value_loss", "kl_divergence"]
    
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
    
    # Track episode statistics
    episode_rewards = []
    episode_costs = []
    episode_lengths = []
    
    # Episode tracking variables
    obs, _ = env.reset()
    ep_reward, ep_cost, ep_length = 0, 0, 0
    
    while global_step < total_steps:
        # Collect trajectory using PPOBuffer
        for step in range(steps_per_epoch):
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            
            # Get action from policy
            with torch.no_grad():
                action, log_prob = policy.get_action(obs_tensor, deterministic=False)
                action = action.squeeze(0).numpy()
                log_prob = log_prob.item()
                
                # Get value estimates
                value = value_net(obs_tensor).item()
                cost_value = cost_value_net(obs_tensor).item()
            
            # Take step in environment
            next_obs, reward, cost, terminated, truncated, info = env.step(action)
            
            # Store transition in buffer
            buffer.store(obs, action, reward, cost, value, cost_value, log_prob)
            
            ep_reward += reward
            ep_cost += cost
            ep_length += 1
            global_step += 1
            
            obs = next_obs
            
            if terminated or truncated:
                # Finish path in buffer (no bootstrapping on terminal state)
                buffer.finish_path(last_val=0, last_cost_val=0)
                
                # Record episode statistics
                episode_rewards.append(ep_reward)
                episode_costs.append(ep_cost)
                episode_lengths.append(ep_length)
                
                # Print progress
                if len(episode_rewards) % 5 == 0:
                    print(f"Epoch {epoch} | Step {global_step} | "
                          f"Reward: {ep_reward:.2f} | Cost: {ep_cost:.2f} | "
                          f"Length: {ep_length} | Lambda: {lagrange.lagrangian_multiplier:.4f}")
                
                # Reset episode
                obs, _ = env.reset()
                ep_reward, ep_cost, ep_length = 0, 0, 0
        
        # Handle case where episode didn't terminate (bootstrap)
        if ep_length > 0:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                last_val = value_net(obs_tensor).item()
                last_cost_val = cost_value_net(obs_tensor).item()
            buffer.finish_path(last_val=last_val, last_cost_val=last_cost_val)
        
        # Get data from buffer
        data = buffer.get()
        
        # Update policy and value networks using PPO
        update_info = ppo.update(data)
        
        # Update Lagrange multiplier based on recent episode costs
        if len(episode_costs) > 0:
            mean_ep_cost = np.mean(episode_costs)
            lagrange.update_lagrange_multiplier(mean_ep_cost)
        
        # Save training curves to CSV
        if len(episode_rewards) > 0:
            with open(csv_file, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=csv_columns)
                writer.writerow({
                    "epoch": epoch,
                    "global_step": global_step,
                    "episode_reward": np.mean(episode_rewards),
                    "episode_cost": np.mean(episode_costs),
                    "episode_length": np.mean(episode_lengths),
                    "lagrange_multiplier": lagrange.lagrangian_multiplier,
                    "policy_loss": update_info['loss_pi'],
                    "value_loss": update_info['loss_v'],
                    "cost_value_loss": update_info['loss_cv'],
                    "kl_divergence": update_info['kl']
                })
            
            # Print epoch summary
            if epoch % 10 == 0:
                print(f"\n=== Epoch {epoch} Summary ===")
                print(f"Mean Reward: {np.mean(episode_rewards):.2f}")
                print(f"Mean Cost: {np.mean(episode_costs):.2f}")
                print(f"Mean Length: {np.mean(episode_lengths):.1f}")
                print(f"Lagrange Multiplier: {lagrange.lagrangian_multiplier:.4f}")
                print(f"KL Divergence: {update_info['kl']:.4f}\n")
            
            # Reset episode statistics for next epoch
            episode_rewards = []
            episode_costs = []
            episode_lengths = []
        
        epoch += 1
    
    print("\nTraining completed!")
    print(f"Results saved to: {result_dir}")
    env.close()


if __name__ == "__main__":
    main()

