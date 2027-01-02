# Case study: a memory failure in NVIDIA's open-source Alpamayo training recipes

**How I found it, fixed it, and would stop it happening again.**

Vivek Selvakumar, Technical Program Manager (ADAS and hardware NPI) · [LinkedIn](https://www.linkedin.com/in/vivekselva)

> **Status, December 28, 2026:** fix submitted as [PR #67](https://github.com/NVlabs/alpamayo-recipes/pull/67), awaiting NVIDIA review. Not merged. Tested on CPU with synthetic video, not in a full GPU training run.

| | |
| --- | --- |
| **Problem** | Fine-tuning jobs can run out of host memory ([issue #35](https://github.com/NVlabs/alpamayo-recipes/issues/35), reported by another user in September 2026) |
| **Cause** | A cache that never empties, and video readers that are not released promptly |
| **Result** | Growth in a one-worker test fell from 2,842 MB to 100 MB over 80 clips |
| **Prevention** | A CPU-only memory check, included here, that fails on the current code and passes on the fix |

![Memory growth per clip: current code, cache off, and with the fix](results/memory_growth.png)

## 1. Impact and risk

**What broke.** Each data-loading worker keeps every video clip it reads. The cache is on by default, and workers stay alive between training passes, so memory grows with the amount of data.

**Why it matters to a program.** The failure depends on dataset size. A short trial run can pass, and the full run can fail hours later. Every step that waits for a trained model then waits too, including evaluation and simulation.

**How large it gets.** The test grew by 36 MB per clip. At that rate, 1,000 clips would hold about 36 GB. This is an extrapolation from small synthetic clips, so real numbers will differ.

| Risk | How the fix handles it |
| --- | --- |
| Memory grows with dataset size | The cache is limited to 16 entries per worker, and the limit is configurable |
| Old readers keep memory after eviction | Each reader is closed when it leaves the cache |
| The same bug exists in two recipes | Both the Alpamayo 1 and 1.5 recipes are fixed and tested |
| The fix changes training behavior | The default stays on, and the data returned is unchanged |

## 2. Measured results

One simulated worker, 80 clips, 4 cameras, Python 3.12:

| Setting | Total growth | Growth per clip, second half | Time | Check |
| --- | --- | --- | --- | --- |
| Current code | 2,842 MB | 36.4 MB | 11.8 s | Fail |
| Cache off | 219 MB | 3.3 MB | 10.0 s | Pass |
| **With the fix** | **100 MB** | **0.1 MB** | **9.7 s** | **Pass** |

- The original cache gave no speed benefit in this test, because each clip is read once per pass.
- All 184 tests in NVIDIA's repository pass with the fix, including the new ones.
- Totals vary by up to about 75 MB between runs. The pull request quotes an earlier run (2,917 MB and 175 MB).

**Not measured:** GPU training, NVIDIA's real dataset, inference latency, or simulation results.

## 3. Process recommendations

1. **Add a memory budget to CI.** [`benchmark/memory_check.py`](benchmark/memory_check.py) runs in under a minute on a CPU and fails if memory keeps growing. It would have flagged this change before merge.
2. **Review "on by default" performance changes separately.** The change that introduced the cache also altered worker count and prefetching, which made the cause harder to isolate.
3. **State the resource cost.** Any new cache should document its size limit and its memory use per worker.

The [triage playbook](docs/triage-playbook.md) turns this into a reusable checklist.

## Run the check

```bash
git clone https://github.com/NVlabs/alpamayo-recipes
git clone -b fix/35-bound-zip-cache https://github.com/vivekselva91/alpamayo-recipes recipes-fix
pip install -r benchmark/requirements.txt

python benchmark/memory_check.py --recipes alpamayo-recipes   # current code: FAIL
python benchmark/memory_check.py --recipes recipes-fix        # with the fix: PASS
```

## Data-loader ablation

[`benchmark/worker_ablation.py`](benchmark/worker_ablation.py) adds one data-loader setting at a time, using real worker processes. By the third pass over the data, memory reached about 4.3 GB with the current defaults and 1.9 GB with the fix. Going from 2 to 8 workers also raised memory about 3x with both caches off, and the fix does not change that. See the [full results](results/worker_ablation.md).

```bash
python benchmark/worker_ablation.py --upstream alpamayo-recipes --fix recipes-fix
```

## Related contribution

[Issue #7](https://github.com/NVlabs/alpamayo-coc-autolabeler/issues/7) in NVIDIA's CoC Autolabeler: a reproducible report that keyframe selection silently reuses old results when settings change.

## About this work

This is an independent project. It is not affiliated with or endorsed by NVIDIA.
