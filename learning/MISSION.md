# Mission: Understand the hexapod RL implementation

## Why
Read and reason about the hexapod's PyTorch/PPO training code well enough to change its behavior deliberately and diagnose what training is doing.

## Success looks like
- Trace an observation through action selection, simulation, rollout storage, advantage calculation, and PPO update.
- Explain the purpose of each important operation in the project code.
- Predict the effect of a small training change before running it.

## Constraints
- Use the actual hexapod project as the running example.
- Teach one implementation concept per short lesson. Address Python/PyTorch syntax when the learner asks.
- Do not change training behavior as part of the lessons.
