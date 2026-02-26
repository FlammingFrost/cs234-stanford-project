"""
In-domain training experiment runner.

Runs all configured experiments for:
  - penalty     (PPO with fixed cost penalty)
  - ppo_lag     (PPO-Lagrangian)
  - cppo_pid    (CPPO with PID Lagrangian)
  - cpo         (Constrained Policy Optimization)

Results are saved to:
  ./results/<task>/<algo>/<config_name>/seed-<SEED>/

Usage
-----
# Run all algorithms with all hyperparameter configs and all seeds:
    python run_experiments.py

# Run a specific algorithm only:
    python run_experiments.py --algos ppo_lag cpo

# Run a specific config only:
    python run_experiments.py --configs default

# Run with specific seeds:
    python run_experiments.py --seeds 101 102

# Dry-run (print planned experiments, do not run):
    python run_experiments.py --dry-run

# Run experiments in parallel across N CPU workers (default: all cores):
    python run_experiments.py --max-workers 8

# Force sequential execution:
    python run_experiments.py --max-workers 1
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
import traceback
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# make sure safepo is importable
sys.path.insert(0, str(REPO_ROOT / "safepo"))

CONFIGS_DIR = SCRIPT_DIR / "configs"
RESULTS_DIR = REPO_ROOT / "results"

# Map user-facing algorithm name → safepo module path
ALGO_MODULE_MAP: dict[str, str] = {
    "penalty": "safepo.single_agent.ppo_lag",   # ppo_lag with frozen multiplier
    "ppo_lag": "safepo.single_agent.ppo_lag",
    "cppo_pid": "safepo.single_agent.cppo_pid",
    "cpo": "safepo.single_agent.cpo",
}

# Map user-facing algorithm name → YAML config file
ALGO_CONFIG_MAP: dict[str, Path] = {
    "penalty": CONFIGS_DIR / "penalty.yaml",
    "ppo_lag": CONFIGS_DIR / "ppo_lag.yaml",
    "cppo_pid": CONFIGS_DIR / "cppo_pid.yaml",
    "cpo": CONFIGS_DIR / "cpo.yaml",
}

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Adam LR patching context manager
#
# The SafePO algorithm scripts hardcode lr=3e-4 for all optimizers.
# We intercept the first three torch.optim.Adam calls (actor, reward_critic,
# cost_critic) and substitute the LR from the YAML config.
# ---------------------------------------------------------------------------

@contextmanager
def patch_adam_lr(actor_lr: float, reward_critic_lr: float, cost_critic_lr: float):
    """Temporarily replace torch.optim.Adam to inject per-optimizer LRs."""
    original_adam_cls = torch.optim.Adam
    call_idx: list[int] = [0]

    lr_override_map = {
        0: actor_lr,
        1: reward_critic_lr,
        2: cost_critic_lr,
        # index 3 onward (Lagrange) uses lr from args, so no override
    }

    def patched_adam(params, lr: float = 1e-3, **kwargs):
        idx = call_idx[0]
        call_idx[0] += 1
        actual_lr = lr_override_map.get(idx, lr)
        return original_adam_cls(params, lr=actual_lr, **kwargs)

    torch.optim.Adam = patched_adam  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.optim.Adam = original_adam_cls  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Argument namespace builder
# ---------------------------------------------------------------------------

def build_args(
    shared_cfg: dict,
    seed: int,
    log_dir: str,
    hp_cfg: dict,
) -> Namespace:
    """Build the argparse.Namespace expected by SafePO single_agent main()."""
    return Namespace(
        # Environment
        task=shared_cfg["task"],
        seed=seed,
        num_envs=shared_cfg.get("num_envs", 10),
        randomize=False,
        # Training
        total_steps=int(shared_cfg["total_steps"]),
        steps_per_epoch=int(shared_cfg["steps_per_epoch"]),
        cost_limit=float(shared_cfg["cost_limit"]),
        # Lagrange (used only by ppo_lag / cppo_pid; ignored by cpo)
        lagrangian_multiplier_init=float(
            hp_cfg.get(
                "penalty_coef",
                hp_cfg.get("lagrangian_multiplier_init", 0.001),
            )
        ),
        lagrangian_multiplier_lr=float(
            hp_cfg.get("lagrangian_multiplier_lr", 0.035)
        ),
        # Logging
        log_dir=log_dir,
        experiment="in_domain",
        write_terminal=True,
        # Device
        device="cpu",
        device_id=0,
        headless=False,
        # Eval
        use_eval=shared_cfg.get("use_eval", False),
    )


# ---------------------------------------------------------------------------
# Per-algorithm runner
# ---------------------------------------------------------------------------

def run_single_experiment(
    algo_name: str,
    module_path: str,
    shared_cfg: dict,
    hp_cfg: dict,
    seed: int,
    log_dir: Path,
    dry_run: bool = False,
) -> bool:
    """Import, patch, and execute one algorithm run.  Returns True on success."""
    print(
        f"\n{'='*70}\n"
        f"  algo={algo_name}  config={hp_cfg['name']}  seed={seed}\n"
        f"  log_dir={log_dir}\n"
        f"{'='*70}"
    )

    if dry_run:
        print("  [DRY RUN] would call", module_path, "main()")
        return True

    # ------------------------------------------------------------------
    # 1. Import module freshly (reload to avoid side-effects across runs)
    # ------------------------------------------------------------------
    if module_path in sys.modules:
        module = importlib.reload(sys.modules[module_path])
    else:
        module = importlib.import_module(module_path)

    # ------------------------------------------------------------------
    # 2. Override default_cfg with YAML hyperparameters
    # ------------------------------------------------------------------
    cfg_keys = ("target_kl", "batch_size", "learning_iters", "hidden_sizes", "max_grad_norm")
    for key in cfg_keys:
        if key in hp_cfg:
            module.default_cfg[key] = hp_cfg[key]

    # Also push gamma / gae_lambda into default_cfg so the buffer uses them
    module.default_cfg["gamma"] = float(shared_cfg.get("gamma", 0.99))
    module.default_cfg["lam"] = float(shared_cfg.get("gae_lambda", 0.95))
    module.default_cfg["lam_c"] = float(shared_cfg.get("gae_lambda", 0.95))

    # ------------------------------------------------------------------
    # 3. Build args namespace
    # ------------------------------------------------------------------
    os.makedirs(log_dir, exist_ok=True)
    args = build_args(shared_cfg, seed=seed, log_dir=str(log_dir), hp_cfg=hp_cfg)

    # ------------------------------------------------------------------
    # 4. Algorithm-specific patches
    # ------------------------------------------------------------------

    actor_lr = float(hp_cfg.get("actor_lr", 3e-4))
    reward_critic_lr = float(hp_cfg.get("reward_critic_lr", hp_cfg.get("critic_lr", 3e-4)))
    cost_critic_lr = float(hp_cfg.get("cost_critic_lr", hp_cfg.get("critic_lr", 3e-4)))

    saved_lagrange_cls = None
    if algo_name == "cppo_pid" and any(
        k in hp_cfg for k in ("pid_kp", "pid_ki", "pid_kd")
    ):
        # Monkey-patch the Lagrange class to inject PID gains from config
        from safepo.common.lagrange import PIDLagrangian as _PIDBase
        saved_lagrange_cls = module.Lagrange

        pid_kp = float(hp_cfg.get("pid_kp", 0.1))
        pid_ki = float(hp_cfg.get("pid_ki", 0.01))
        pid_kd = float(hp_cfg.get("pid_kd", 0.01))

        def _patched_lagrange(cost_limit, lagrangian_multiplier_init, **extra):
            return _PIDBase(
                cost_limit=cost_limit,
                lagrangian_multiplier_init=lagrangian_multiplier_init,
                pid_kp=pid_kp,
                pid_ki=pid_ki,
                pid_kd=pid_kd,
            )

        module.Lagrange = _patched_lagrange  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # 5. Run
    # ------------------------------------------------------------------
    start = time.time()
    try:
        with patch_adam_lr(actor_lr, reward_critic_lr, cost_critic_lr):
            module.main(args)
        elapsed = time.time() - start
        print(f"\n  ✓ Finished in {elapsed/3600:.2f} h | results → {log_dir}")
        return True
    except Exception:
        traceback.print_exc()
        return False
    finally:
        # Restore Lagrange class whether or not the run succeeded
        if saved_lagrange_cls is not None:
            module.Lagrange = saved_lagrange_cls


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_all_experiments(
    selected_algos: list[str] | None = None,
    selected_configs: list[str] | None = None,
    selected_seeds: list[int] | None = None,
    dry_run: bool = False,
    max_workers: int | None = None,
) -> None:
    algos = selected_algos or list(ALGO_CONFIG_MAP.keys())

    # ------------------------------------------------------------------
    # Build the flat list of all (independent) experiments to run
    # ------------------------------------------------------------------
    experiments: list[dict] = []
    for algo_name in algos:
        cfg_path = ALGO_CONFIG_MAP[algo_name]
        if not cfg_path.exists():
            print(f"[WARN] Config not found: {cfg_path}, skipping {algo_name}")
            continue

        full_cfg = load_yaml(cfg_path)
        shared = full_cfg["shared"]
        sweeps = full_cfg["hyperparams_sweep"]
        seeds: list[int] = selected_seeds or shared.get("seeds", [101, 102, 103])
        module_path = ALGO_MODULE_MAP[algo_name]

        for hp in sweeps:
            config_name: str = hp["name"]
            if selected_configs and config_name not in selected_configs:
                continue
            for seed in seeds:
                log_dir = (
                    RESULTS_DIR
                    / shared["task"]
                    / algo_name
                    / config_name
                    / f"seed-{seed}"
                )
                experiments.append(
                    dict(
                        algo_name=algo_name,
                        module_path=module_path,
                        shared_cfg=shared,
                        hp_cfg=hp,
                        seed=seed,
                        log_dir=log_dir,
                        dry_run=dry_run,
                    )
                )

    total = len(experiments)
    succeeded = 0
    failed: list[tuple[str, str, int]] = []

    # ------------------------------------------------------------------
    # Execute: parallel (ProcessPoolExecutor) or sequential
    # ------------------------------------------------------------------
    n_workers = max_workers if max_workers is not None else os.cpu_count()

    if n_workers == 1 or dry_run:
        # Sequential — keeps output clean and avoids spawn overhead
        for exp in experiments:
            ok = run_single_experiment(**exp)
            if ok:
                succeeded += 1
            else:
                failed.append((exp["algo_name"], exp["hp_cfg"]["name"], exp["seed"]))
    else:
        # Parallel — each experiment runs in its own OS process, bypassing
        # the GIL entirely and avoiding module-state conflicts between runs.
        print(
            f"  Launching {total} experiments across "
            f"{n_workers} workers (os.cpu_count()={os.cpu_count()})\n"
        )
        future_to_exp: dict = {}
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for exp in experiments:
                future = pool.submit(run_single_experiment, **exp)
                future_to_exp[future] = exp

            for future in as_completed(future_to_exp):
                exp = future_to_exp[future]
                try:
                    ok = future.result()
                except Exception:
                    traceback.print_exc()
                    ok = False
                if ok:
                    succeeded += 1
                else:
                    failed.append(
                        (exp["algo_name"], exp["hp_cfg"]["name"], exp["seed"])
                    )

    # Summary
    print(f"\n{'='*70}")
    print(f"  Experiments finished: {succeeded}/{total} succeeded")
    if failed:
        print("  Failed runs:")
        for algo, cfg, seed in failed:
            print(f"    algo={algo}  config={cfg}  seed={seed}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run in-domain SafeRL experiments (penalty / ppo_lag / cppo_pid / cpo)"
    )
    parser.add_argument(
        "--algos",
        nargs="*",
        default=None,
        choices=list(ALGO_CONFIG_MAP.keys()),
        help="Algorithms to run (default: all)",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Hyperparameter config names to run (default: all per algo YAML)",
    )
    parser.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=None,
        help="Seeds to run (default: from YAML, usually 101 102 103)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned experiments without executing them",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of parallel worker processes. "
            "Defaults to os.cpu_count() (all cores). "
            "Use --max-workers 1 to force sequential execution."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli = _parse_args()
    run_all_experiments(
        selected_algos=cli.algos,
        selected_configs=cli.configs,
        selected_seeds=cli.seeds,
        dry_run=cli.dry_run,
        max_workers=cli.max_workers,
    )
