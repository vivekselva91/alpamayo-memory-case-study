# Triage playbook: training jobs that run out of memory

A checklist based on what worked for Alpamayo issue #35.

| Step | Question to answer | What it looked like here |
| --- | --- | --- |
| 1. Bound it | Host memory or GPU memory? Does it grow or spike? | Host memory, growing steadily |
| 2. Reproduce it small | Can one worker show it without a GPU? | Yes, in about 12 seconds on a CPU |
| 3. Compare settings | Which switch changes the result? | Cache on, cache off, and cache limited |
| 4. Explain what is left | Does turning the feature off fully fix it? | No. That exposed a second cause: readers not released promptly |
| 5. Fix one thing | Is the change small enough to review quickly? | One pull request, 9 files, no change to worker settings |
| 6. Prove it | Which number shows it is fixed? | Growth per clip: 36.4 MB down to 0.1 MB |
| 7. Prevent it | What automated check would catch it next time? | A memory budget in CI |

## Decision log

| Decision | Alternative | Reason |
| --- | --- | --- |
| Limit the cache | Turn it off by default, proposed in the closed PR #36 | Keeps the maintainers' default and makes it safe |
| Close readers on eviction | Rely on Python's garbage collector | Freed memory is predictable |
| Leave worker and prefetch settings alone | Reduce them in the same change | One concern per pull request, as the project's rules ask |

## Open items

| Item | Owner | Status |
| --- | --- | --- |
| Review of PR #67 | NVIDIA maintainers | Waiting |
| Validation in a multi-GPU training run | Needs GPU access | Not started |
| Release readers promptly when the cache is off | Not assigned | Reported in issue #35 |
