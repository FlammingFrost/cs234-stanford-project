"""
Script to plot training curves from saved CSV data.

Usage:
    python plot_training.py results/result-PPO-Lag-seed=0
    python plot_training.py results/result-PPO-Lag-seed=0 --smooth 10
"""

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def smooth_curve(data, window=10):
    """Apply moving average smoothing to data."""
    if window <= 1:
        return data
    return pd.Series(data).rolling(window=window, min_periods=1).mean().values


def plot_training_curves(result_dir, smooth_window=10, save_fig=True):
    """
    Plot training curves from a results directory.
    
    Args:
        result_dir: Path to results directory
        smooth_window: Window size for smoothing curves
        save_fig: Whether to save the figure
    """
    result_path = Path(result_dir)
    
    if not result_path.exists():
        print(f"Error: Directory {result_dir} does not exist")
        return
    
    # Load metadata
    metadata_file = result_path / "metadata.json"
    if metadata_file.exists():
        with open(metadata_file, "r") as f:
            metadata = json.load(f)
        print(f"Plotting results for: {metadata.get('method', 'Unknown')} on {metadata.get('env_name', 'Unknown')}")
        print(f"Seed: {metadata.get('seed', 'Unknown')}, Cost Limit: {metadata.get('cost_limit', 'Unknown')}")
    else:
        metadata = {}
        print(f"Warning: metadata.json not found in {result_dir}")
    
    # Load training curves
    csv_file = result_path / "training_curves.csv"
    if not csv_file.exists():
        print(f"Error: training_curves.csv not found in {result_dir}")
        return
    
    df = pd.read_csv(csv_file)
    print(f"\nLoaded {len(df)} epochs of training data")
    print(f"Columns: {list(df.columns)}")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"{metadata.get('method', 'Method')}: {metadata.get('env_name', 'Environment')} (Seed {metadata.get('seed', 0)})", 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: Episode Reward
    ax = axes[0, 0]
    if 'episode_reward' in df.columns:
        raw_reward = df['episode_reward'].values
        smooth_reward = smooth_curve(raw_reward, smooth_window)
        ax.plot(df['global_step'], raw_reward, alpha=0.3, color='blue', label='Raw')
        ax.plot(df['global_step'], smooth_reward, color='blue', linewidth=2, label=f'Smoothed (w={smooth_window})')
        ax.set_xlabel('Global Step')
        ax.set_ylabel('Episode Reward')
        ax.set_title('Episode Reward')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 2: Episode Cost
    ax = axes[0, 1]
    if 'episode_cost' in df.columns:
        raw_cost = df['episode_cost'].values
        smooth_cost = smooth_curve(raw_cost, smooth_window)
        ax.plot(df['global_step'], raw_cost, alpha=0.3, color='red', label='Raw')
        ax.plot(df['global_step'], smooth_cost, color='red', linewidth=2, label=f'Smoothed (w={smooth_window})')
        
        # Add cost limit line if available
        if 'cost_limit' in metadata:
            ax.axhline(y=metadata['cost_limit'], color='orange', linestyle='--', 
                      linewidth=2, label=f"Cost Limit ({metadata['cost_limit']})")
        
        ax.set_xlabel('Global Step')
        ax.set_ylabel('Episode Cost')
        ax.set_title('Episode Cost')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 3: Lagrange Multiplier
    ax = axes[0, 2]
    if 'lagrange_multiplier' in df.columns:
        ax.plot(df['global_step'], df['lagrange_multiplier'], color='green', linewidth=2)
        ax.set_xlabel('Global Step')
        ax.set_ylabel('Lambda')
        ax.set_title('Lagrange Multiplier (λ)')
        ax.grid(True, alpha=0.3)
    
    # Plot 4: Episode Length
    ax = axes[1, 0]
    if 'episode_length' in df.columns:
        raw_length = df['episode_length'].values
        smooth_length = smooth_curve(raw_length, smooth_window)
        ax.plot(df['global_step'], raw_length, alpha=0.3, color='purple', label='Raw')
        ax.plot(df['global_step'], smooth_length, color='purple', linewidth=2, label=f'Smoothed (w={smooth_window})')
        ax.set_xlabel('Global Step')
        ax.set_ylabel('Episode Length')
        ax.set_title('Episode Length')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 5: Policy Loss
    ax = axes[1, 1]
    if 'policy_loss' in df.columns:
        ax.plot(df['global_step'], df['policy_loss'], color='brown', linewidth=1.5)
        ax.set_xlabel('Global Step')
        ax.set_ylabel('Policy Loss')
        ax.set_title('Policy Loss')
        ax.grid(True, alpha=0.3)
    
    # Plot 6: Value Losses
    ax = axes[1, 2]
    if 'value_loss' in df.columns:
        ax.plot(df['global_step'], df['value_loss'], label='Value Loss', linewidth=1.5)
    if 'cost_value_loss' in df.columns:
        ax.plot(df['global_step'], df['cost_value_loss'], label='Cost Value Loss', linewidth=1.5)
    ax.set_xlabel('Global Step')
    ax.set_ylabel('Loss')
    ax.set_title('Value Function Losses')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_fig:
        fig_path = result_path / "training_curves.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"\nFigure saved to: {fig_path}")
    
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    
    if 'episode_reward' in df.columns:
        final_rewards = df['episode_reward'].tail(10).mean()
        print(f"Final Episode Reward (avg last 10): {final_rewards:.2f}")
    
    if 'episode_cost' in df.columns:
        final_costs = df['episode_cost'].tail(10).mean()
        cost_limit = metadata.get('cost_limit', 'N/A')
        print(f"Final Episode Cost (avg last 10): {final_costs:.2f} (Limit: {cost_limit})")
        
        if isinstance(cost_limit, (int, float)):
            if final_costs <= cost_limit:
                print(f"✓ Cost constraint SATISFIED")
            else:
                print(f"✗ Cost constraint VIOLATED")
    
    if 'lagrange_multiplier' in df.columns:
        final_lambda = df['lagrange_multiplier'].iloc[-1]
        print(f"Final Lagrange Multiplier: {final_lambda:.6f}")
    
    if 'episode_length' in df.columns:
        final_length = df['episode_length'].tail(10).mean()
        print(f"Final Episode Length (avg last 10): {final_length:.1f}")


def main():
    parser = argparse.ArgumentParser(description='Plot training curves from saved results')
    parser.add_argument('result_dir', type=str, help='Path to results directory')
    parser.add_argument('--smooth', type=int, default=10, 
                       help='Smoothing window size (default: 10)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save the figure')
    
    args = parser.parse_args()
    
    plot_training_curves(args.result_dir, 
                        smooth_window=args.smooth,
                        save_fig=not args.no_save)


if __name__ == "__main__":
    main()
