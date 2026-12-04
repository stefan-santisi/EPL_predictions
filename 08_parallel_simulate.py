#!/usr/bin/env python3
"""
Parallel Monte Carlo season simulator: splits the replays into one batch per
worker process (ProcessPoolExecutor), each with its own seed, then merges the
per-batch tallies into the same table 06_simulate_season.py produces.
"""

import os
import json
import argparse
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import season_sim as sim


def split_batches(total: int, workers: int) -> list:
    """Even split; the remainder goes one-per-batch to the first batches, so nothing is dropped."""
    base, extra = divmod(total, workers)
    return [base + (i < extra) for i in range(workers) if base + (i < extra) > 0]


def get_context(start_method: str):
    """forkserver (default): workers fork from a clean server process that has already
    imported season_sim/xgboost (~2.4s of imports), so a pool starts fast without
    forking a parent whose OpenMP runtime may be live. spawn re-imports per worker."""
    ctx = mp.get_context(start_method)
    if start_method == "forkserver":
        ctx.set_forkserver_preload(["season_sim"])
    return ctx


def run_parallel(total: int, workers: int, base_seed: int = 2025, start_method: str = "forkserver",
                 scenario: str = sim.HOLDOUT) -> dict:
    batches = split_batches(total, workers)
    ctx = get_context(start_method)
    with ProcessPoolExecutor(max_workers=len(batches), mp_context=ctx,
                             initializer=sim.init_worker, initargs=(scenario,)) as ex:
        # Distinct seed per batch: identical seeds would give N copies of one sample, not N trials
        futures = [ex.submit(sim.simulate_batch, n, base_seed + i, scenario) for i, n in enumerate(batches)]
        parts = [f.result() for f in futures]
    res = sim.merge_results(parts)
    assert res["n"] == total, (res["n"], total)
    return res


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo season simulator (multi-process)")
    parser.add_argument("--total-simulations", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--start-method", default="forkserver", choices=mp.get_all_start_methods())
    parser.add_argument("--scenario", default=sim.HOLDOUT,
                        help="Season to simulate from its start, or '<season>@now' for the rest of it")
    parser.add_argument("--force", action="store_true", help="Retrain model / rebuild cached state")
    args = parser.parse_args()

    sim.prepare_state(args.scenario, force=args.force)
    t0 = time.perf_counter()
    res = run_parallel(args.total_simulations, args.workers, args.seed, args.start_method, args.scenario)
    elapsed = time.perf_counter() - t0

    table = sim.summarize(res)
    suffix = "" if args.scenario == sim.HOLDOUT else "_" + args.scenario.replace("@", "_")
    out = sim.DATA_DIR / f"season_sim_parallel{suffix}.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\n{res['n']:,} simulations on {args.workers} workers in {elapsed:.1f}s  |  saved {out}")
    with open(out.with_suffix(".json"), "w") as f:
        json.dump({"scenario": args.scenario, "n": res["n"], "workers": args.workers, "seconds": elapsed,
                   "table": table.to_dict("records")}, f, indent=2)


if __name__ == "__main__":
    main()
