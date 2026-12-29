# Training checks

Five checks for faults that raise no error and leave a loss that still looks normal. They work with any
PyTorch model, need no RL-Kernel operator, and only read the job's data. Each stands on its own.

| Question | Check | When to run it |
|---|---|---|
| Do the weights keep the updates the optimizer computes? | [Training update check](training-update-check.md) | during training, on a sample of the weights |
| Do rotary tables, time embeddings and weights arrive with the reference's precision? | [Precision parts check](precision-parts.md) | once per model and loading path |
| After a weight update, is the rollout engine in the same state as one started with the new weights? | [Refit state check](refit-state-check.md) | once per engine and update path |
| Does an operator switch to another kernel while the process runs? | [Kernel drift guard](kernel-drift.md) | every few steps |
| Does a parallel layout give the gradients of one process? | [Parallel gradient check](parallel-gradients.md) | once per layout |
