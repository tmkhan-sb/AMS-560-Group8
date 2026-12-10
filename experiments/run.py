"""Run every combination in a scenario file through FleetPy.

    python experiments/run.py experiments/scenarios/surge_x2.yaml            # run all
    python experiments/run.py experiments/scenarios/surge_x2.yaml --dry-run  # print configs only
    python experiments/run.py experiments/scenarios/surge_x2.yaml --only reservation5

Works from any directory. Results go to results/<study>/<run>/; the composed config and
the hash of every layer file are written next to them in results/<study>/configs/<run>.yaml.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compose import FLEETPY, RUNNER_KEYS, expand  # noqa: E402

RESULTS = FLEETPY / "results"


def _simulate(params: dict):
    os.chdir(FLEETPY)
    if str(FLEETPY) not in sys.path:
        sys.path.insert(0, str(FLEETPY))
    from src.misc.config import ConstantConfig
    from src.misc.init_modules import load_simulation_environment
    print(f"RUNNING {params['scenario_name']}", flush=True)
    load_simulation_environment(ConstantConfig(params)).run()
    print(f"COMPLETED {params['scenario_name']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario")
    parser.add_argument("--dry-run", action="store_true", help="print composed configs, run nothing")
    parser.add_argument("--only", help="run only names containing this text")
    args = parser.parse_args()

    spec, runs = expand(args.scenario)
    if args.only:
        runs = [r for r in runs if args.only in r.name]
    print(f"{spec['study']}: {len(runs)} run(s)")
    for run in runs:
        print("  " + run.name)
    if args.dry_run:
        for run in runs:
            print(f"\n# {run.name}\n" + yaml.safe_dump(run.params, sort_keys=False))
        return

    config_dir = RESULTS / spec["study"] / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for run in runs:
        (config_dir / f"{run.name}.yaml").write_text(yaml.safe_dump(
            {"provenance": run.provenance(), "params": run.params}, sort_keys=False))
        jobs.append({k: v for k, v in run.params.items() if k not in RUNNER_KEYS})

    n_parallel = int(runs[0].params.get("n_parallel_sim", 1)) if runs else 1
    if n_parallel == 1:
        for job in jobs:
            _simulate(job)
    else:
        with mp.Pool(n_parallel) as pool:
            pool.map(_simulate, jobs)


if __name__ == "__main__":
    main()
