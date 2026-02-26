Project title: Safety Under Distribution Shift: An Empirical Study of Safe RL Methods
Team members: Lifan Lin, (1 Person)
Mentor: TBD

Safe reinforcement learning (Safe RL) methods aim to maximize task reward while satisfying safety constraints. However, policies that are safe during training can still violate constraints when the environment distribution shifts (i.e. at deployment). Such out-of-distribution (OOD) safety failures are particularly concerning in real-world applications. In this project, we investigate (1) how safety-constrained RL policies will degrade under OOD changes, and further, (2) whether simple robustness interventions can mitigate safety violations.

To keep the project scope manageable, we use the Safety-Gymnasium simulator[5] with vector observations and focus on a single navigation-style task (e.g., PointGoal). We define two reproducible OOD evaluation settings: (1) a difficulty shift, where policies are trained on an easier task variant and evaluated on a harder variant with denser hazards, and (2) a layout domain split, where training and test environments use disjoint random seeds to induce distributional changes in obstacle layouts. Under this setting, all data can be obtained from simulator rollouts.

Methodologically, we will evaluate three approaches using existing implementations provided by the Safe Policy Optimization (SafePO) library [1]: a reward-penalty baseline, a Lagrangian PPO variant, and a second safe RL algorithm such as CPPO-PID [2] or CPO [3]. To move beyond pure benchmarking, we additionally test a lightweight robustness modification—such as mild action noise or environment randomization during training—to assess whether it improves OOD safety without incurring excessive performance loss.

If time permits, we may extend the experiments to more task variants or additional safe RL algorithms, but the core focus will be on the defined OOD settings and the three selected methods.

This project is based on prior work on safe RL benchmarks, including Safety Gym [4] and Safety-Gymnasium [5], as well as safe policy optimization methods [1]. We plan to further extend our study to recent work on robust transfer in safety-constrained RL [6], which highlights the fragility of safety guarantees under environmental dynamic changes. Results will be evaluated using standard metrics, including episodic return and safety metrics such as cumulative cost or violation rate. The expected outcome will be a robustness report characterizing which methods exhibit “train-safe, test-unsafe” behavior and whether simple robustness training can reduce OOD violation spikes.

---

References 

[1] PKU-Alignment. Safe Policy Optimization (SafePO).
Benchmark algorithm library for safety-constrained reinforcement learning.

[2] Stooke, A., Achiam, J., Abbeel, P. (2020). Responsive Safety in Reinforcement Learning by PID Lagrangian Methods. ICML 2020.
(Introduces CPPO-PID and analyzes stability of Lagrangian methods.)

[3] Achiam, J., Held, D., Tamar, A., Abbeel, P. (2017). Constrained Policy Optimization. ICML 2017.
(Classic trust-region method for constrained RL.)

[4] Ray, A. et al. (2019). Benchmarking Safe Exploration in Deep Reinforcement Learning (Safety Gym).
Introduces the Safety Gym benchmark and safety evaluation metrics.

[5] Ji, J. et al. (2023). Safety-Gymnasium: A Unified Safe Reinforcement Learning Benchmark. NeurIPS 2023 (Datasets & Benchmarks).
Modernized, unified benchmark and API for safe RL.

[6] Zubia, M., Simão, T. D., Jansen, N. (2025). Robust Transfer of Safety-Constrained Reinforcement Learning Agents. ICLR 2025.
Studies safety degradation under distribution shifts and robustness-enhancing strategies.