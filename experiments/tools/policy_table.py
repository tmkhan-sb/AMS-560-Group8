"""Table of the verification policies over seeds, from the policy comparison study.

    python experiments/tools/compare.py event_policy_comparison     # per-run metrics -> comparison.csv
    python experiments/tools/policy_table.py                         # mean and SE over seeds, paired t-tests

Reads results/<study>/comparison.csv (written by compare.py). Runs are named <policy>_seed<n>; the references
(ref_share50: no event information, ref_oracle50: full information) do not read reports and have one run each.
For each policy: mean and standard error over seeds, the gain over never verifying (noverify) with a paired
t-test across seeds, and the share of the full-information gain it recovers:
    (policy - no event info) / (full info - no event info).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ["noverify", "generic", "confidence", "decision_aware", "noexists"]
METRICS = ["event_riders_served_%", "other_riders_served_%", "served_%", "event_zone_wait_s",
           "verifications", "verification_spend_$", "misinformation_accepted", "phantom_events"]
KEY = "event_riders_served_%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", default="event_policy_comparison")
    ap.add_argument("--out", help="CSV to write (default results/<study>/policy_table.csv)")
    args = ap.parse_args()
    table = pd.read_csv(ROOT / "results" / args.study / "comparison.csv", index_col=0)
    refs = {r: table.loc[r, KEY] for r in ("ref_share50", "ref_oracle50") if r in table.index}
    runs = table[table.index.str.contains("_seed")].copy()
    runs["policy"] = runs.index.str.rsplit("_seed", n=1).str[0]
    runs["seed"] = runs.index.str.rsplit("_seed", n=1).str[1].astype(int)

    base = runs[runs["policy"] == "noverify"].set_index("seed")
    rows = []
    for policy in [p for p in POLICIES if p in set(runs["policy"])]:
        sub = runs[runs["policy"] == policy].set_index("seed")
        row = {"policy": policy, "seeds": len(sub)}
        for m in METRICS:
            if m in sub:
                row[m] = sub[m].mean()
                row[m + "_se"] = sub[m].std(ddof=1) / np.sqrt(len(sub)) if len(sub) > 1 else float("nan")
        common = sub.index.intersection(base.index)
        diff = sub.loc[common, KEY] - base.loc[common, KEY]
        row["gain_vs_noverify_pp"] = diff.mean()
        if policy != "noverify" and len(common) > 1 and diff.std() > 0:
            row["p_value_vs_noverify"] = stats.ttest_rel(sub.loc[common, KEY], base.loc[common, KEY]).pvalue
        if len(refs) == 2 and refs["ref_oracle50"] != refs["ref_share50"]:
            row["share_of_full_info_gain_%"] = 100 * (row[KEY] - refs["ref_share50"]) / (refs["ref_oracle50"] - refs["ref_share50"])
        rows.append(row)
    for name, label in (("ref_share50", "no event info"), ("ref_oracle50", "full info")):
        if name in table.index:
            rows.append({"policy": label, "seeds": 1, **{m: table.loc[name, m] for m in METRICS if m in table}})
    out_table = pd.DataFrame(rows).set_index("policy")
    out = Path(args.out) if args.out else ROOT / "results" / args.study / "policy_table.csv"
    out_table.round(4).to_csv(out)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(out_table.round(2).T)
    print("wrote", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)


if __name__ == "__main__":
    main()
