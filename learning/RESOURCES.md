# Hexapod RL resources

## Knowledge

- [Gymnasium: Vector environments](https://gymnasium.farama.org/main/api/vector/async_vector_env/)
  Use for batched `reset` and `step` results across the 32 hexapod simulations.
- [Gymnasium: Autoreset modes](https://gymnasium.farama.org/main/api/vector/autoreset/)
  Use for understanding `SAME_STEP`, reset observations, and `final_obs`.
- [PyTorch: `torch.no_grad`](https://docs.pytorch.org/docs/stable/generated/torch.no_grad)
  Use for why rollout action selection does not build a gradient graph.
- [Schulman et al.: Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
  Original PPO paper; use for the rollout/update loop and clipped policy objective.
- [Gymnasium: Env API](https://gymnasium.farama.org/main/api/env/)
  Use for the meaning of `reset()` and the five outputs from `step()`.
- [MuJoCo: `mj_step` API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-step)
  Use for what one physics step advances in the simulator.
- [MuJoCo: Position actuators](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-position)
  Use for the meaning of the position targets placed in `data.ctrl`.

## Gaps

- Add a primary source for generalized advantage estimation when reaching that lesson.
- Add a primary source for the project's Gaussian action distribution when reaching that lesson.
