"""Compare each run of a study against its no-information baseline.

    python experiments/tools/compare.py T4_midtown        # Table T4 (all T4_* scenarios write to results/T4)
    python experiments/tools/compare.py T5_database_day   # Table T5
    python experiments/tools/compare.py T5_database_day --out results/T5/comparison.csv

Reads the scenario's evaluation layer (scenario key `evaluation:`, e.g. evaluation/database_day: warm-up end,
event window, event zones, baseline repositioning tag) and, per run, results/<study>/<run>/:
  1_user-stats.csv      served riders and wait times (requests after the warm-up), event riders
                        (the rider tool's _riders.csv), requests from the event zones in the event window
  standard_eval.csv     total and repositioning vehicle km (empty repositioning distance)
  4-0_event_*.csv       verification spend (signals: kind verify, cost) and misinformation: believed events at
                        zones with no true event (phantoms) accepted (committed weight > 0) or rejected, and
                        the committed crowd size at the true zones against the truth.
Each run is matched to the baseline run with the same name except the repositioning tag. The evaluation
layer's `baseline` is one repositioning layer (the baseline of informed5 runs) or a mapping from each informed
repositioning layer to its baseline layer.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"


def _clock(text):
    h, m = str(text).split(":")
    return int(h) * 3600 + int(m) * 60


def _layer(name):
    return yaml.safe_load((EXPERIMENTS / "configs" / f"{name}.yaml").read_text()) or {}


def node_tlc():
    """FleetPy network node -> TLC taxi zone."""
    nodes = pd.read_csv(ROOT / "data" / "zones" / "node_zone_info.csv")
    zones = pd.read_csv(ROOT / "data" / "zones" / "general_information.csv")
    tlc = dict(zip(zones["zone_id"], zones["taxi_zone"]))
    return dict(zip(nodes["node_index"], nodes["zone_id"].map(tlc)))


def run_metrics(folder, params, ev, node_to_tlc):
    users = pd.read_csv(folder / "1_user-stats.csv")
    day = users[users["rq_time"].ge(params["start_time"]) & users["rq_time"].lt(params["end_time"])]
    whole_day_wait = (day["pickup_time"] - day["rq_time"]).dropna().mean()
    users = users[(users["rq_time"] >= ev["warmup_end"]) &
                  (users["rq_time"] < ev.get("scoring_end", params["end_time"]))]
    served = users["pickup_time"].notna()
    wait = users["pickup_time"] - users["rq_time"]
    out = {"whole_day_wait_s": whole_day_wait, "requests": len(users), "served_%": 100 * served.mean(), "wait_s": wait[served].mean()}
    fleet = sum(params["op_fleet_composition"].values())
    scoring_end = min(ev.get("scoring_end", params["end_time"]), params["end_time"])
    hours = (scoring_end - max(ev["warmup_end"], params["start_time"])) / 3600
    moves = folder / "4-0_greedy_moves.csv"
    out.update({"served": int(served.sum()),
                "wait_over_5min_%": 100 * (wait[served] > 300).mean(),
                "trips_per_vehicle_hour": int(served.sum()) / (fleet * hours),
                "repositioning_trips": len(pd.read_csv(moves)) if moves.is_file() else 0})


    riders_file = ROOT / "data" / "demand" / str(params["rq_file"]).replace(".csv", "_riders.csv")
    # Hybrid forecasts already identify the exact injected event request file.
    if not riders_file.is_file() and params.get("op_forecast_event_requests_path"):
        riders_file = Path(params["op_forecast_event_requests_path"])
        if not riders_file.is_file():  # composed config saved on another machine
            riders_file = ROOT / "data" / "events" / riders_file.parent.name / riders_file.name
    if riders_file.is_file():
        is_event = users["request_id"].isin(set(pd.read_csv(riders_file)["request_id"]))
        out.update({"event_riders": int(is_event.sum()),
                    "event_riders_served_%": 100 * served[is_event].mean() if is_event.any() else float("nan"),
                    "event_riders_wait_s": wait[served & is_event].mean(),
                    "other_riders_served_%": 100 * served[~is_event].mean()})
        for label, (a, b) in ev.get("background_windows", {}).items():
            cohort = ~is_event & users["rq_time"].ge(a) & users["rq_time"].lt(b)
            out[f"other_riders_{label}_served_%"] = 100 * served[cohort].mean()


    start_node = users["start"].astype(str).str.split(";").str[0].astype(int)
    in_zone = start_node.map(node_to_tlc).isin(ev["event_zones"])
    in_window = users["rq_time"].between(ev["window"][0], ev["window"][1])
    zone = in_zone & in_window
    out.update({"event_zone_requests": int(zone.sum()),
                "event_zone_served_%": 100 * served[zone].mean() if zone.any() else float("nan"),
                "event_zone_wait_s": wait[served & zone].mean(),
                "event_zone_wait_p90_s": wait[served & zone].quantile(0.9)})

    std = pd.read_csv(folder / "standard_eval.csv", index_col=0).iloc[:, 0]
    total_km = float(std.get("total vkm", float("nan")))
    out.update({"total_vkm": total_km,
                "empty_reposition_km": total_km * float(std.get("% repositioning vkm", float("nan"))) / 100})

    signals, beliefs = folder / "4-0_event_signals.csv", folder / "4-0_event_beliefs.csv"
    if signals.is_file():
        s = pd.read_csv(signals)
        verify = s[s["kind"] == "verify"]
        out.update({"verifications": len(verify), "verification_spend_$": float(verify["cost"].sum())})
    if beliefs.is_file():
        b = pd.read_csv(beliefs)
        truth = ev["truth"]
        per_event = b.groupby("event_id").agg(location=("location", "last"),
                                              max_weight=("commit_weight", "max"),
                                              magnitude=("magnitude", "last"))
        phantom = per_event[~per_event["location"].isin(truth)]
        out.update({"phantom_events": len(phantom),
                    "misinformation_accepted": int((phantom["max_weight"] > 0).sum()),
                    "misinformation_rejected": int((phantom["max_weight"] <= 0).sum())})
        real = per_event[per_event["location"].isin(truth)]
        if not real.empty:
            err = (real["magnitude"] - real["location"].map(truth)).abs() / real["location"].map(truth)
            out["true_zone_magnitude_error_%"] = 100 * err.mean()
            out["true_events_found"] = int(real["location"].nunique())
    llm = folder / "4-0_event_llm.csv"
    if llm.is_file():
        last = pd.read_csv(llm).iloc[-1]
        count = lambda k: int(last[k]) if k in last and pd.notna(last[k]) else float("nan")
        out.update({"llm_calls": count("llm_calls"), "llm_errors": count("llm_errors"),
                    "llm_retries": count("llm_retries"),
                    "llm_failed": count("llm_failed"),     # posts whose LLM call failed (the built-in parser read them)
                    "llm_skipped": count("llm_skipped")})  # posts the LLM never read (empty in runs made before this count)
    return out


def study_table(scenario_name):
    """(study, table): the metrics of every finished run in results/<study> (the study of
    experiments/scenarios/<scenario_name>.yaml), each against its no-information baseline; table is None
    when no run has finished."""
    scenario = yaml.safe_load((EXPERIMENTS / "scenarios" / f"{scenario_name}.yaml").read_text())
    study = scenario["study"]
    meta = _layer(scenario["evaluation"])["_meta"]
    ev = {"warmup_end": _clock(meta["warmup_end"]), "window": [_clock(t) for t in meta["event_window"]],
          "event_zones": [int(z) for z in meta["event_zones"]]}
    if "scoring_end" in meta:
        ev["scoring_end"] = _clock(meta["scoring_end"])
    ev["background_windows"] = {label: [_clock(t) for t in window]
                                for label, window in meta.get("background_windows", {}).items()}
    # informed repositioning tag -> tag of its no-information baseline
    baseline = meta.get("baseline", {})    # none (T1): no run is compared with a baseline
    pairs = baseline if isinstance(baseline, dict) else {"event_informed_surge_5": baseline}
    tag = lambda layer: _layer("policy_configs/repositioning/" + layer)["_meta"]["tag"]
    base_tags = {tag(informed): tag(base) for informed, base in pairs.items()}
    node_to_tlc = node_tlc()

    rows = []
    for cfg in sorted((ROOT / "results" / study / "configs").glob("*.yaml")):
        run = cfg.stem
        folder = ROOT / "results" / study / run
        if not (folder / "final_state.csv").is_file():
            continue
        params = yaml.safe_load(cfg.read_text())["params"]
        ev["truth"] = {}
        if params.get("op_event_scenario_path"):   # runs without a report stream read no posts
            stream_path = Path(params["op_event_scenario_path"])
            if not stream_path.is_file():      # a run made on another machine: same file in this repo
                stream_path = EXPERIMENTS / "streams" / stream_path.name
            stream = json.loads(stream_path.read_text())
            ev["truth"] = {int(e["location"]): float(e["magnitude"]) for e in stream["events"] if not e.get("fake")}
        rows.append({"run": run, "baseline": any(f"_{b}_" in f"_{run}_" for b in base_tags.values()),
                     **run_metrics(folder, params, ev, node_to_tlc)})
    if not rows:
        return study, None
    table = pd.DataFrame(rows).set_index("run")

    # each run against the baseline run with the same stream, event processing and seed
    def base_of(run):
        if table.loc[run, "baseline"]:
            return run
        informed = [i for i in base_tags if f"_{i}_" in f"_{run}_"]
        if not informed:
            return None
        name = f"_{run}_".replace(f"_{informed[0]}_", f"_{base_tags[informed[0]]}_")
        baselines = [b for b in table.index if table.loc[b, "baseline"]]
        for other in baselines:
            if f"_{other}_" == name:
                return other
        # no baseline run for this stream: a baseline reads no posts, so the run with another stream
        # (the first part of the name) is the same run
        rest = name.strip("_").split("_", 1)[-1]
        for other in baselines:
            if other.split("_", 1)[-1] == rest:
                return other
        return None
    for col in ("served_%", "event_riders_served_%", "other_riders_served_%", "event_zone_served_%", "event_zone_wait_s",
                "empty_reposition_km"):
        if col in table:
            table[f"{col}_vs_baseline"] = [table.loc[r, col] - table.loc[b, col] if (b := base_of(r)) else float("nan")
                                           for r in table.index]
    return study, table


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("study", help="scenario file name in experiments/scenarios (= the study)")
    ap.add_argument("--out", help="CSV to write (default results/<study>/comparison.csv)")
    args = ap.parse_args()
    study, table = study_table(args.study)
    if table is None:
        raise SystemExit(f"no finished runs in results/{study}")
    out = Path(args.out) if args.out else ROOT / "results" / study / "comparison.csv"
    table.round(2).to_csv(out)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(table.round(1).T)
    print("wrote", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)


if __name__ == "__main__":
    main()
