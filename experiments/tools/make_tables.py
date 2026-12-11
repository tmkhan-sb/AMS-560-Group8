"""Print the report's results tables from the finished runs in results/.

    python experiments/tools/make_tables.py                 # every table
    python experiments/tools/make_tables.py T4 T5           # these tables only
    python experiments/tools/make_tables.py T4 T5 --check   # also compare every value with the report's
    python experiments/tools/make_tables.py T5 --csv results/tables --latex results/tables

Each table reads the runs of one study (results/<study>/<run>/) with compare.py's metrics:
  T1  results/T1               scenario T1.yaml
  T2  results/T2              scenarios T2_baseline.yaml and T2.yaml
  T3  results/T3               scenario T3.yaml
  T4  results/T4        scenarios T4_midtown.yaml, T4_full_information.yaml, T4_repositioner_ablation.yaml
  T5  results/T5   scenario T5_database_day.yaml
A run that has not finished leaves its row empty, and the command that makes it is printed under the table.
Below each table that has Gemini runs, a second block shows each Gemini run's calls, retries, errors and
failed posts (posts whose Gemini call failed); failed posts should be 0.

--check compares each printed value with REPORT (the values printed in the report). Rows from runs without
Gemini must match exactly. Rows from Gemini runs are marked "~" when they differ: Gemini at temperature 0 is
close to, but not exactly, deterministic, so a rerun can move a few riders. Exit status 1 if a row without
Gemini differs.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from compare import ROOT, study_table

# ------------------------------------------------------------------ tables (rows in report order)
# Each row: (label, study, run, scenario file that makes the run)
T1_ROWS = [
    ("20 taxis", "T1", "T1_20", "T1.yaml"),
    ("200 taxis", "T1", "T1_200", "T1.yaml"),
    ("500 taxis", "T1", "T1_500", "T1.yaml"),
    ("1,000 taxis", "T1", "T1_1000", "T1.yaml"),
]

T2_ROWS = [
    ("No repositioning", "T2", "T2_none", "T2_baseline.yaml"),
    ("Greedy, noisy oracle", "T2", "T2_greedy_gaussian", "T2.yaml"),
    ("Greedy, XGBoost", "T2", "T2_greedy_xgb", "T2.yaml"),
]

T3_ROWS = [
    ('Greedy, 15 min / Midtown', "T3", "T3_midtown_greedy", "T3.yaml"),
    ('Surge Res., 5 min / Midtown', "T3", "T3_midtown_reservation5", "T3.yaml"),
    ('Surge Res., 15 min / Midtown', "T3", "T3_midtown_reservation15", "T3.yaml"),
    ('Greedy, 15 min / Flatiron', "T3", "T3_flatiron_greedy", "T3.yaml"),
    ('Surge Res., 5 min / Flatiron', "T3", "T3_flatiron_reservation5", "T3.yaml"),
    ('Surge Res., 15 min / Flatiron', "T3", "T3_flatiron_reservation15", "T3.yaml"),
]

T4_ROWS = [
    ("No event information", "T4", "accept_reservation5_share50", "T4_midtown.yaml"),
    ("Controller reading posts", "T4", "accept_informed5_share50", "T4_midtown.yaml"),
    ("Perfect information (true event in advance)", "T4", "accept_reservation5_oracle50",
     "T4_full_information.yaml"),
    ("Controller, plus fake event campaign", "T4", "adversarial_informed5_share50", "T4_midtown.yaml"),
]
T4_ABLATION_ROWS = [
    ("Greedy every 15 min, no event information", "T4", "accept_greedy_share50",
     "T4_repositioner_ablation.yaml"),
    ("Greedy every 15 min, controller", "T4", "accept_informedgreedy15_share50",
     "T4_repositioner_ablation.yaml"),
    ("Surge Reservation every 15 min, no event information", "T4", "accept_reservation15_share50",
     "T4_repositioner_ablation.yaml"),
    ("Surge Reservation every 15 min, controller", "T4", "accept_informed15_share50",
     "T4_repositioner_ablation.yaml"),
]
T5_ROWS = [
    ("No event information", "T5", "noise_reservation5_seed0", "T5_database_day.yaml"),
    ("Controller, noisy posts", "T5", "noise_informed5_seed0", "T5_database_day.yaml"),
    ("Controller, misinformation", "T5", "adversarial_informed5_seed0", "T5_database_day.yaml"),
]

# The values printed in the report, per run, in column order. Update them when the report changes.
REPORT = {
    "T1_20": ("3.8", "7.02", "4.49"),
    "T1_200": ("30.1", "6.92", "3.59"),
    "T1_500": ("65.5", "6.25", "3.12"),
    "T1_1000": ("87.4", "4.61", "2.08"),

    "T3_midtown_greedy": ('4.0', '93.3', '97.5', '79.5', '91.5', '3.55'),
    "T3_midtown_reservation5": ('77.0', '89.9', '60.0', '83.9', '89.6', '3.64'),
    "T3_midtown_reservation15": ('76.5', '87.6', '59.1', '83.3', '87.3', '3.99'),
    "T3_flatiron_greedy": ('9.0', '93.3', '97.5', '80.4', '91.5', '3.56'),
    "T3_flatiron_reservation5": ('85.0', '88.7', '56.8', '74.3', '88.6', '3.64'),
    "T3_flatiron_reservation15": ('85.0', '86.6', '56.3', '74.0', '86.6', '3.99'),

    "T2_none": ("84.7", "4.82", "52.5", "0"),
    "T2_greedy_gaussian": ("95.9", "3.43", "28.3", "2,677"),
    "T2_greedy_xgb": ("98.7", "2.67", "17.0", "3,698"),
    "accept_reservation5_share50": ("27.2", "104 / 383", "91.5"),
    "accept_informed5_share50": ("54.0", "207 / 383", "84.8"),
    "accept_reservation5_oracle50": ("54.3", "208 / 383", "85.1"),
    "adversarial_informed5_share50": ("51.7", "198 / 383", "84.9"),
    "accept_greedy_share50": ("22.5", None, None),
    "accept_informedgreedy15_share50": ("22.5", None, None),
    "accept_reservation15_share50": ("21.1", None, None),
    "accept_informed15_share50": ("54.6", None, None),
    "noise_reservation5_seed0": ("37.1", "83.8", "5.85", "1,404", "–"),
    "noise_informed5_seed0": ("54.6", "81.0", "4.28", "908", "1 ($6.25)"),
    "adversarial_informed5_seed0": ("46.0", "76.5", "5.68", "1,119", "5 ($31.25)"),
}


# ------------------------------------------------------------------ cells
def _pct(x):
    return "" if pd.isna(x) else f"{x:.1f}"


def _t1_cells(m):
    return (_pct(m["served_%"]), f"{m['wait_s'] / 60:.2f}", f"{m['trips_per_vehicle_hour']:.2f}")


def _t2_cells(m):
    return (_pct(m["served_%"]), f"{m['wait_s'] / 60:.2f}", _pct(m["wait_over_5min_%"]),
            f"{int(m['repositioning_trips']):,}")


def _t3_cells(m):
    return tuple(_pct(m[k]) for k in ("event_riders_served_%", "other_riders_served_%",
                                     "other_riders_17_18_served_%", "other_riders_18_19_served_%",
                                     "served_%")) + (f"{m['whole_day_wait_s'] / 60:.2f}",)


def _t4_cells(m):
    n = int(m["event_riders"])
    served = int(round(n * m["event_riders_served_%"] / 100))
    return (_pct(m["event_riders_served_%"]), f"{served} / {n}", _pct(m["other_riders_served_%"]))


def _t5_cells(m):
    checks = m.get("verifications", float("nan"))
    if pd.isna(checks) or (not checks and m["baseline"]):
        checks_cell = "–"
    else:
        checks_cell = f"{int(checks)} (${m['verification_spend_$']:,.2f})"
    return (_pct(m["event_riders_served_%"]), _pct(m["served_%"]), f"{m['event_zone_wait_s'] / 60:.2f}",
            f"{m['empty_reposition_km']:,.0f}", checks_cell)


TABLES = {
    "T1": [dict(title="Table T1. Fleet size without repositioning. Full day, scored 08:00-24:00.",
                columns=["All riders served (%)", "Mean wait (min)", "Trips per vehicle-hour"],
                rows=T1_ROWS, cells=_t1_cells, name="T1")],
    "T2": [dict(title="Table T2. Forecaster under greedy repositioning: 10% Monday sample, 400 taxis; "
                      "full day, scored 08:00-24:00. Waits are among served riders; repositioning "
                      "trips count whole-day dispatch instructions, including interrupted moves.",
                columns=["All riders served (%)", "Mean wait (min)", "Waiting over 5 min (%)",
                         "Repositioning trips"], rows=T2_ROWS, cells=_t2_cells, name="T2")],
    "T3": [dict(title="Table T3. Known event surge: hybrid x2 forecast, 200 event riders at 18:00-18:20; "
                      "200 taxis, 5% Monday sample. Service scored 08:00-24:00; mean wait among served riders 00:00-24:00.",
                columns=["Event riders served (%)", "Other riders served (%)", "Other riders 17-18 (%)",
                         "Other riders 18-19 (%)", "All riders served (%)", "Mean wait (min)"],
                rows=T3_ROWS, cells=_t3_cells, name="T3")],
    "T4": [dict(title="Table T4. One 15,000-person event at Midtown Center ending 18:00; event riders over the "
                      "following hour; 15:00-21:00; Surge Reservation every 5 minutes.",
                columns=["Event riders served (%)", "Event riders served (count)", "Other riders served (%)"],
                rows=T4_ROWS, cells=_t4_cells, name="T4"),
           dict(title="T4 ablation. Repositioner (accept stream): the same event, with and without the controller.",
                columns=["Event riders served (%)", "Event riders served (count)", "Other riders served (%)"],
                rows=T4_ABLATION_ROWS, cells=_t4_cells, name="T4_ablation")],
    "T5": [dict(title="Table T5. Four database events on one day; full day scored from 08:00; Surge Reservation "
                      "every 5 minutes.",
                columns=["Event riders served (%)", "All riders served (%)", "Event-zone wait (min)",
                         "Empty repositioning (km)", "Checks (cost)"],
                rows=T5_ROWS, cells=_t5_cells, name="T5")],
}


# ------------------------------------------------------------------ output
def _layout(header, body):
    widths = [max(len(str(r[i])) for r in [header] + body) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in body])


def _latex(header, body):
    esc = lambda t: str(t).replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("$", "\\$").replace(
        "&", "\\&").replace("_", "\\_").replace("–", "--")
    out = ["\\begin{tabular}{l" + "r" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(esc(h) for h in header) + " \\\\", "\\midrule"]
    out += [" & ".join(esc(c) for c in r) + " \\\\" for r in body]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}", ""])


def _gemini_block(runs):
    """How each Gemini run read its posts (4-0_event_llm.csv)."""
    header = ["Gemini run", "Calls", "Retries", "Errors", "Failed posts"]
    body, bad = [], []
    for label, m in runs:
        val = lambda k: "" if pd.isna(m.get(k, float("nan"))) else str(int(m[k]))
        body.append([label, val("llm_calls"), val("llm_retries"), val("llm_errors"), val("llm_failed")])
        if m.get("llm_failed", 0) > 0:
            bad.append(label)
    text = _layout(header, body)
    if bad:
        text += "\nGemini failed on some posts in: " + "; ".join(bad) + ". Rerun them with a working key and quota."
    return text


def make_table(spec, studies, check):
    header = ["Setup"] + spec["columns"]
    body, missing, notes, gemini, failed_check = [], [], [], [], False
    for label, study, run, scenario in spec["rows"]:
        table = studies.get(study)
        if table is None or run not in table.index:
            body.append([label] + [""] * len(spec["columns"]))
            missing.append(f"  {run}: python experiments/run.py experiments/scenarios/{scenario}")
            continue
        m = table.loc[run]
        cells = list(spec["cells"](m))
        uses_gemini = not pd.isna(m.get("llm_calls", float("nan")))
        if uses_gemini:
            gemini.append((label, m))
        if check and run in REPORT:
            for i, (got, want) in enumerate(zip(cells, REPORT[run])):
                if want is None or got == want:
                    continue
                cells[i] = f"{got} ~" if uses_gemini else f"{got} !"
                notes.append(f"  {label}: {spec['columns'][i]} is {got}, the report has {want}"
                             + (" (Gemini run)" if uses_gemini else ""))
                failed_check |= not uses_gemini
        body.append([label] + cells)
    text = [spec["title"], "", _layout(header, body)]
    if gemini:
        text += ["", _gemini_block(gemini)]
    if missing:
        text += ["", "Not finished yet (make with):"] + missing
    if check:
        text += ["", "Check against the report: " + ("every value matches." if not notes else "differences:")] + notes
    return "\n".join(text), header, body, failed_check


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tables", nargs="*", default=list(TABLES), help=f"tables to print (default: {' '.join(TABLES)})")
    ap.add_argument("--check", action="store_true", help="compare every value with the report's")
    ap.add_argument("--csv", metavar="DIR", help="also write each table as DIR/<table>.csv")
    ap.add_argument("--latex", metavar="DIR", help="also write each table as a LaTeX tabular, DIR/<table>.tex")
    args = ap.parse_args()
    unknown = [t for t in args.tables if t not in TABLES]
    if unknown:
        raise SystemExit(f"unknown table {unknown}; choose from {list(TABLES)}")

    studies, failed = {}, False
    for name in args.tables:
        for spec in TABLES[name]:
            for _, study, _, scenario in spec["rows"]:
                if study not in studies:
                    studies[study] = study_table(Path(scenario).stem)[1]
            text, header, body, bad = make_table(spec, studies, args.check)
            failed |= bad
            print(text, end="\n\n")
            for folder, ext, write in ((args.csv, "csv", lambda h, b: pd.DataFrame(b, columns=h).to_csv(index=False)),
                                       (args.latex, "tex", _latex)):
                if folder:
                    out = Path(folder) if Path(folder).is_absolute() else ROOT / folder
                    out.mkdir(parents=True, exist_ok=True)
                    (out / f"{spec['name']}.{ext}").write_text(write(header, [[str(c).rstrip(" ~!") for c in r]
                                                                              for r in body]))
    if args.csv or args.latex:
        print("wrote", ", ".join(sorted({f for f in (args.csv, args.latex) if f})))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
