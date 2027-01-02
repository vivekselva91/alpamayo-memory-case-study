# Data-loader ablation

Peak host memory above baseline in MB, median of 3 fresh runs (min-max). Measured January 2, 2027.

| Setting | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: |
| before #22: 2 workers, prefetch 2 | 506 (431-545) | 514 (439-645) | 484 (482-623) |
| 4 workers | 905 (771-978) | 986 (852-1,068) | 997 (878-1,057) |
| 8 workers | 1,547 (1,482-1,582) | 1,683 (1,535-1,739) | 1,651 (1,527-1,691) |
| + prefetch 4 | 1,482 (1,470-1,502) | 1,611 (1,587-1,639) | 1,536 (1,527-1,542) |
| + persistent workers | 1,508 (1,449-1,564) | 1,828 (1,815-1,838) | 1,863 (1,747-1,941) |
| + ZIP cache (current default) | 1,957 (1,943-2,015) | 3,094 (3,081-3,252) | 4,349 (4,247-4,378) |
| + bounded ZIP cache (#67) | 1,801 (1,776-1,836) | 1,837 (1,796-1,850) | 1,904 (1,836-1,914) |

**Setup:** 0 GPUs, 2 CPU cores, 8 GB RAM, 40 synthetic clips x 4 cameras (640x360), batch size 1, and a 0.15 s sleep in place of the training step.

**Not covered:** the collate cache, a real training run, or NVIDIA's dataset.

Claude helped write the script and ran these measurements.
