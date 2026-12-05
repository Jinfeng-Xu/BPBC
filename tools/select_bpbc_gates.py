import argparse
import csv
import json
from collections import defaultdict


BUCKETS = [
    # name, inclusive display lower, inclusive display upper, model gate cutoff
    ("pop<=5", None, 5, 5),
    ("6-10", 6, 10, 10),
    ("11-20", 11, 20, 20),
    ("21-40", 21, 40, 20),
    (">40", 41, None, 40),
]


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def safe_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def pop_bucket(pop):
    if pop <= 5:
        return "pop<=5"
    if pop <= 10:
        return "6-10"
    if pop <= 20:
        return "11-20"
    if pop <= 40:
        return "21-40"
    return ">40"


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    if not rows:
        return {"n": 0, "ndcg10": 0.0, "hr10": 0.0, "hr50": 0.0}
    ranks = [safe_int(row["rank"]) for row in rows]
    n = len(rows)
    return {
        "n": n,
        "ndcg10": sum(safe_float(row["ndcg10"]) for row in rows) / n,
        "hr10": sum(rank < 10 for rank in ranks) / n,
        "hr50": sum(rank < 50 for rank in ranks) / n,
    }


def summarize_by_pop(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[pop_bucket(safe_float(row["target_pop"]))].append(row)
    return {name: summarize(groups[name]) for name, _lo, _hi, _cutoff in BUCKETS}


def is_positive(delta_ndcg, delta_hr10, min_ndcg, min_hr):
    return delta_ndcg >= min_ndcg and delta_hr10 >= min_hr


def bucket_utility(delta, hr_weight):
    return delta["d_ndcg10"] + hr_weight * delta["d_hr10"]


def weighted_utility(deltas, names, hr_weight):
    total_n = sum(deltas[name]["n"] for name in names)
    if total_n <= 0:
        return 0.0
    return sum(deltas[name]["n"] * bucket_utility(deltas[name], hr_weight) for name in names) / total_n


def choose_config(base_stats, probe_stats, args):
    deltas = {}
    for name, _lo, _hi, _cutoff in BUCKETS:
        deltas[name] = {
            "n": base_stats[name]["n"],
            "d_ndcg10": probe_stats[name]["ndcg10"] - base_stats[name]["ndcg10"],
            "d_hr10": probe_stats[name]["hr10"] - base_stats[name]["hr10"],
            "d_hr50": probe_stats[name]["hr50"] - base_stats[name]["hr50"],
        }

    # Auto-BPBC is selected by expected validation utility, not by requiring
    # every frequency bucket to be individually positive. The latter was too
    # conservative on Yelp seed43: it disabled useful head calibration because
    # the head NDCG delta was tiny even though aggregate validation and head HR
    # were positive.
    all_base = summarize(read_rows(args.baseline))
    all_probe = summarize(read_rows(args.probe))
    overall_ndcg = all_probe["ndcg10"] - all_base["ndcg10"]
    overall_hr = all_probe["hr10"] - all_base["hr10"]
    overall_utility = overall_ndcg + args.hr_weight * overall_hr

    head = deltas[">40"]
    head_utility = bucket_utility(head, args.hr_weight)
    head_supported = (
        head_utility >= args.min_head_utility
        or (
            head["d_hr10"] >= args.min_head_hr
            and head["d_ndcg10"] >= -args.max_head_ndcg_loss
        )
    )
    probe_supported = (
        overall_utility >= args.min_overall_utility
        and overall_ndcg >= -args.max_overall_ndcg_loss
        and overall_hr >= -args.max_overall_hr_loss
    )

    # Choose the highest-frequency candidate gate that maximizes validation
    # utility. Keeping this gate in {20, 40} reflects the stable empirical
    # finding so far: CandCalib is reliable as a high-frequency boundary
    # calibrator, while broad low/mid-frequency correction is fragile.
    gate_options = [
        (20, ["21-40", ">40"]),
        (40, [">40"]),
    ]
    if args.allow_mid_gate:
        gate_options.insert(0, (10, ["11-20", "21-40", ">40"]))

    cand_min_pop = 0
    gate_utilities = {}
    if probe_supported and head_supported:
        best_cutoff = 0
        best_utility = float("-inf")
        for cutoff, names in gate_options:
            utility = weighted_utility(deltas, names, args.hr_weight)
            gate_utilities[str(cutoff)] = utility
            if utility > best_utility:
                best_cutoff = cutoff
                best_utility = utility
        if best_utility >= args.min_gate_utility:
            cand_min_pop = best_cutoff

    # Tail rescue is separate and intentionally weak. It is enabled only when
    # the low-frequency prefix has positive expected utility in the probe run.
    # By default it cannot disable CandCalib and become the only active branch,
    # because seed43 showed that tail-only selection can improve low-pop buckets
    # while lowering aggregate ranking quality.
    tail_max_pop = 0
    for name, _lo, hi, cutoff in BUCKETS:
        if hi is None or hi > 10:
            break
        d = deltas[name]
        if bucket_utility(d, args.hr_weight) >= args.min_tail_utility:
            tail_max_pop = cutoff
        else:
            break
    if cand_min_pop == 0 and not args.allow_tail_only:
        tail_max_pop = 0

    # A positive probe overall can keep the larger cap. If the probe is net
    # harmful but has a head gain, use a smaller cap to reduce negative transfer.
    cand_cap = args.positive_cap if probe_supported and head_supported else args.conservative_cap

    # Boundary width is chosen from the same diagnostics rather than manually.
    # If both mid-frequency (21-40) and head (>40) buckets improve, use a
    # narrower candidate boundary: gains are likely near the base ranker's
    # local decision surface. If only the head bucket improves, use the wider
    # boundary that empirically preserves Yelp-style head calibration.
    mid = deltas["21-40"]
    mid_positive = is_positive(mid["d_ndcg10"], mid["d_hr10"], args.min_ndcg, args.min_hr)
    head_positive = is_positive(head["d_ndcg10"], head["d_hr10"], args.min_ndcg, args.min_hr)
    boundary_high = args.narrow_boundary_high if mid_positive and head_positive else args.wide_boundary_high
    boundary_temp = args.narrow_boundary_temp if boundary_high == args.narrow_boundary_high else args.wide_boundary_temp

    config = {
        "dataset": args.dataset,
        "probe": args.probe_name,
        "candcalib_min_pop": cand_min_pop,
        "candcalib_alpha": args.cand_alpha if cand_min_pop > 0 else 0.0,
        "candcalib_delta_cap": cand_cap if cand_min_pop > 0 else 0.0,
        "candcalib_boundary_low": args.boundary_low,
        "candcalib_boundary_high": boundary_high if cand_min_pop > 0 else 0,
        "candcalib_boundary_temp": boundary_temp if cand_min_pop > 0 else 0.0,
        "tailrescue_max_pop": tail_max_pop,
        "tailrescue_alpha": args.tail_alpha if tail_max_pop > 0 else 0.0,
        "tailrescue_delta_cap": args.tail_cap if tail_max_pop > 0 else 0.0,
        "overall_delta": {
            "ndcg10": overall_ndcg,
            "hr10": overall_hr,
            "utility": overall_utility,
        },
        "selection_diagnostics": {
            "head_utility": head_utility,
            "head_supported": head_supported,
            "probe_supported": probe_supported,
            "gate_utilities": gate_utilities,
            "allow_tail_only": args.allow_tail_only,
        },
        "bucket_deltas": deltas,
    }
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--probe-name", default="probe")
    parser.add_argument("--min-ndcg", type=float, default=0.0005)
    parser.add_argument("--min-hr", type=float, default=0.0005)
    parser.add_argument("--hr-weight", type=float, default=0.5)
    parser.add_argument("--min-overall-utility", type=float, default=0.0)
    parser.add_argument("--max-overall-ndcg-loss", type=float, default=0.0002)
    parser.add_argument("--max-overall-hr-loss", type=float, default=0.0002)
    parser.add_argument("--min-head-utility", type=float, default=0.0002)
    parser.add_argument("--min-head-hr", type=float, default=0.001)
    parser.add_argument("--max-head-ndcg-loss", type=float, default=0.0003)
    parser.add_argument("--min-gate-utility", type=float, default=0.0)
    parser.add_argument("--min-tail-utility", type=float, default=0.0005)
    parser.add_argument("--allow-mid-gate", action="store_true")
    parser.add_argument("--allow-tail-only", action="store_true")
    parser.add_argument("--cand-alpha", type=float, default=0.010)
    parser.add_argument("--tail-alpha", type=float, default=0.002)
    parser.add_argument("--positive-cap", type=float, default=0.60)
    parser.add_argument("--conservative-cap", type=float, default=0.40)
    parser.add_argument("--tail-cap", type=float, default=0.08)
    parser.add_argument("--boundary-low", type=int, default=1)
    parser.add_argument("--wide-boundary-high", type=int, default=10)
    parser.add_argument("--wide-boundary-temp", type=float, default=2.0)
    parser.add_argument("--narrow-boundary-high", type=int, default=5)
    parser.add_argument("--narrow-boundary-temp", type=float, default=1.5)
    parser.add_argument("--json-out")
    parser.add_argument("--shell-out")
    args = parser.parse_args()

    base_stats = summarize_by_pop(read_rows(args.baseline))
    probe_stats = summarize_by_pop(read_rows(args.probe))
    config = choose_config(base_stats, probe_stats, args)

    print(json.dumps(config, indent=2, sort_keys=True))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(config, f, indent=2, sort_keys=True)
            f.write("\n")
    if args.shell_out:
        keys = [
            "candcalib_alpha",
            "candcalib_delta_cap",
            "candcalib_min_pop",
            "candcalib_boundary_low",
            "candcalib_boundary_high",
            "candcalib_boundary_temp",
            "tailrescue_alpha",
            "tailrescue_delta_cap",
            "tailrescue_max_pop",
        ]
        with open(args.shell_out, "w") as f:
            for key in keys:
                f.write(f"{key}={config[key]}\n")


if __name__ == "__main__":
    main()
