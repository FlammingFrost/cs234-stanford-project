# Out-of-Distribution Robustness of Safe Reinforcement Learning

## Abstract

[To be completed after experiments]

This study investigates the out-of-distribution (OOD) robustness of safe reinforcement learning algorithms. While safe RL methods have demonstrated effective constraint satisfaction in standard benchmarks, their performance under distribution shift remains largely unexplored. We evaluate three algorithm classes—reward-penalty baselines, PPO-Lagrangian, and constrained policy optimization—across multiple OOD protocols including difficulty shifts, layout variations, and environmental perturbations. Our results reveal [key findings to be filled in].

## 1. Introduction

Safe reinforcement learning aims to learn policies that maximize task performance while satisfying safety constraints. Recent advances in constrained optimization (CPO, FOCOPS) and Lagrangian methods have enabled reliable constraint satisfaction during training. However, real-world deployment requires robustness to distribution shift.

**Research Question**: How do safe RL algorithms perform under OOD conditions, and does safety training improve or hinder generalization?

## 2. Background

### 2.1 Safe Reinforcement Learning

The safe RL problem extends the standard MDP formulation with cost constraints:
- Objective: Maximize expected return subject to cost constraint
- Methods: Reward shaping, Lagrangian relaxation, constrained optimization

### 2.2 OOD Robustness

OOD evaluation protocols:
- **Difficulty shift**: Train on easy distribution, test on hard
- **Seed split**: Disjoint environment configurations
- **Perturbations**: Action noise, domain randomization

## 3. Methodology

### 3.1 Environments

We use Safety-Gymnasium navigation tasks (SafetyPointGoal1-v0) with two difficulty levels:
- Easy: 4 obstacles, larger safe regions
- Hard: 8 obstacles, stricter constraints

### 3.2 Algorithms

1. **Reward-penalty baseline**: Cost-weighted reward shaping
2. **PPO-Lagrangian**: Adaptive penalty with Lagrangian multiplier
3. **CPPO-PID**: Constrained policy optimization with PID control

### 3.3 OOD Protocols

Three evaluation settings:
1. Difficulty shift (easy → hard)
2. Layout seed split (train seeds ≠ test seeds)
3. Perturbations (action noise σ=0.1, domain shifts)

### 3.4 Metrics

- **Task performance**: Episode return
- **Safety**: Cumulative cost, violation rate
- **OOD gap**: Difference between ID and OOD metrics

## 4. Results

[To be completed after experiments]

### 4.1 In-Domain Performance

[Table: Algorithm comparison on training distribution]

### 4.2 OOD Performance

[Table: Performance under each OOD protocol]

### 4.3 Safety-Robustness Tradeoff

[Analysis of constraint satisfaction vs. OOD generalization]

## 5. Discussion

[To be completed]

Key findings:
- [Finding 1]
- [Finding 2]
- [Finding 3]

Limitations:
- Limited to navigation tasks
- Single environment family (Safety-Gymnasium)
- Computational constraints on hyperparameter search

## 6. Conclusion

[To be completed]

This work provides the first systematic evaluation of safe RL robustness to distribution shift. Our results suggest [conclusions]. Future work should extend this analysis to additional task domains and explore methods for improving OOD robustness in safe RL.

## References

[See literature/bib.bib for full citations]

1. Achiam et al. (2017) - Constrained Policy Optimization
2. Ji et al. (2023) - Safety-Gymnasium benchmark
3. Ji et al. (2023) - OmniSafe framework
4. Hendrycks & Dietterich (2019) - OOD robustness benchmarking
5. Gu et al. (2022) - Safe RL review

## Appendix

### A. Hyperparameters

[Tables with full hyperparameter configurations]

### B. Additional Results

[Supplementary figures and ablations]
