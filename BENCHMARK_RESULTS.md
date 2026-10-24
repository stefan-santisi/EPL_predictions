# Parallel Monte Carlo season simulator — benchmark results

Measured with `09_benchmark.py` on 2026-10-24. Raw numbers: `data/benchmark_results.json`;
chart: `data/benchmark_speedup_chart.png`.

**Machine:** Intel i7-10850H laptop — 6 physical cores / 12 logical (hyperthreading), turbo up to 5.1 GHz.
**Workload:** 2,400 replays of the 2025-26 season (380 matches each, ~912k XGBoost predictions),
`forkserver` start method, 1 OpenMP thread per process, median of 3 runs. Times are end to end:
pool start-up, per-worker model/state load (~0.3 s), simulation, and merge.

## Speedup

| Workers | Wall-clock (median) | Speedup | Efficiency |
|--------:|--------------------:|--------:|-----------:|
| 1  | 37.34 s | 1.00x | 1.00 |
| 2  | 20.35 s | 1.83x | 0.92 |
| 4  | 16.50 s | 2.26x | 0.56 |
| 8  | 12.74 s | 2.93x | 0.37 |
| 12 | 11.91 s | 3.14x | 0.26 |

## Correctness check

Single-process and 12-worker parallel runs, 4,000 replays each, independent seeds. Every team's
title / top-4 / relegation probability agreed within Monte Carlo noise (no |z| > 3 across
20 teams × 3 metrics; largest |z| = 2.78):

| Metric | Largest gap | Team | max \|z\| |
|---|---:|---|---:|
| Title %      | 1.60 pp | Liverpool | 2.39 |
| Top-4 %      | 1.67 pp | Liverpool | 1.70 |
| Relegation % | 3.05 pp | Burnley   | 2.78 |
| Expected points | 0.56 pts | — | — |

## Where it plateaus and why

Scaling is near-linear to 2 workers (1.83x), then flattens: 2.26x at 4 and only 3.14x at 12.
Some of this is expected. Past 6 workers the extra processes run on hyperthreads, which share
execution units with a busy core and add little to tight numeric loops like tree prediction.
The drop between 2 and 4 workers was larger than expected. The most likely causes are
laptop-specific, but they were not measured separately:
- one busy core turbos far higher than all six together;
- thermal throttling over a long run (the first single-worker run took 44.9 s, the next two about 37 s);
- each batch is only 200–1,200 replays, so fixed start-up and merge costs weigh more.

**Why processes, not threads:** CPU-bound Python work does not speed up with threads, because the GIL
lets only one thread run Python bytecode at a time. Each worker process has its own interpreter
and its own GIL, so it really uses its own core. Caveat: XGBoost's prediction loop is C++ and
releases the GIL, so XGBoost's own internal threading could also parallelize that part. Here
each process is pinned to 1 thread so the 1-worker baseline really is one core.

## Implementation notes

- Seeds are `base_seed + batch_index`. Identical seeds would give N copies of one sample, not N trials.
- `split_batches` hands out the remainder one per batch, so no simulations are dropped.
- Per-worker state is loaded once by the pool `initializer`, not once per task.
- `forkserver` with `season_sim` preloaded saves each worker the ~2.4 s xgboost import that
  `spawn` pays. It also avoids `fork`ing a parent whose OpenMP runtime may already be running.
- These are measured numbers from one run on one machine. A bigger workload
  (`--total-simulations 24000`) on mains power should show more clearly how much of the
  plateau is fixed overhead and how much is the hardware.
