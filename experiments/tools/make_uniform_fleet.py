"""Write a uniform initial fleet state: n vehicles spread evenly over the zone centroids.

    python experiments/tools/make_uniform_fleet.py 500     # -> data/initial_states/fleet500_uniform_zones_seed0/

Every zone gets n // zones vehicles; the remaining n % zones go one each to the first zones of
numpy default_rng(seed).permutation(zones). Vehicles sit on their zone's centroid node at time 0,
numbered zone by zone. With n = 200 this reproduces fleet200_uniform_zones_seed0 byte for byte.
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np

STATES = Path(__file__).resolve().parents[2] / "data" / "initial_states"
TEMPLATE = STATES / "fleet200_uniform_zones_seed0" / "zone_allocations.csv"   # zone centroids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int, help="fleet size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rng", choices=["numpy", "python"], default="numpy",
                    help="numpy for T1; python preserves the original T2 placement")
    args = ap.parse_args()

    with TEMPLATE.open(newline="") as f:
        zones = list(csv.DictReader(f))
    counts = [args.n // len(zones)] * len(zones)
    extras = (random.Random(args.seed).sample(list(range(len(zones))), args.n % len(zones))
              if args.rng == "python" else np.random.default_rng(args.seed).permutation(len(zones))[: args.n % len(zones)])
    for z in extras:
        counts[z] += 1

    out = STATES / f"fleet{args.n}_uniform_zones_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "zone_allocations.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["node_index", "zone_id", "is_centroid", "taxi_zone", "zone_name", "vehicles"])
        for z, c in zip(zones, counts):
            w.writerow([z["node_index"], z["zone_id"], z["is_centroid"], z["taxi_zone"], z["zone_name"], c])
    with (out / "final_state.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["operator_id", "vehicle_id", "final_node_index", "final_time", "final_soc"])
        vid = 0
        for z, c in zip(zones, counts):
            for _ in range(c):
                w.writerow([0, vid, z["node_index"], 0, 1])
                vid += 1
    print(f"{out}: {vid} vehicles")


if __name__ == "__main__":
    main()
