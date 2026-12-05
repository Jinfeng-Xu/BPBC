import argparse
import csv
from collections import defaultdict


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
    n = len(rows)
    if n == 0:
        return None
    ranks = [safe_int(row["rank"]) for row in rows]
    return {
        "n": n,
        "ndcg10": sum(safe_float(row["ndcg10"]) for row in rows) / n,
        "hr10": sum(rank < 10 for rank in ranks) / n,
        "hr20": sum(rank < 20 for rank in ranks) / n,
        "hr50": sum(rank < 50 for rank in ranks) / n,
        "rank": sum(ranks) / n,
        "margin": sum(safe_float(row["margin_to_best_neg"]) for row in rows) / n,
    }


def summarize_by_pop(rows):
    groups = defaultdict(list)
    groups["all"].extend(rows)
    for row in rows:
        groups[pop_bucket(safe_float(row["target_pop"]))].append(row)
    order = ["all", "pop<=5", "6-10", "11-20", "21-40", ">40"]
    return {key: summarize(groups[key]) for key in order}


def fmt(value, width=8):
    if value is None:
        return " " * width
    return f"{value:{width}.5f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--run", action="append", default=[], help="NAME=CSV")
    args = parser.parse_args()

    baseline = summarize_by_pop(read_rows(args.baseline))
    runs = [("baseline", args.baseline, baseline)]
    for item in args.run:
        name, path = item.split("=", 1)
        runs.append((name, path, summarize_by_pop(read_rows(path))))

    keys = ["all", "pop<=5", "6-10", "11-20", "21-40", ">40"]
    metrics = ["ndcg10", "hr10", "hr20", "hr50", "rank", "margin"]
    for key in keys:
        print(f"\n[{key}]")
        print("run                         n    ndcg10     hr10     hr20     hr50     rank   margin   d_ndcg  d_hr10  d_hr50")
        base = baseline[key]
        for name, _path, run_summary in runs:
            stats = run_summary[key]
            if stats is None:
                continue
            d_ndcg = stats["ndcg10"] - base["ndcg10"]
            d_hr10 = stats["hr10"] - base["hr10"]
            d_hr50 = stats["hr50"] - base["hr50"]
            print(
                f"{name[:26]:26} {stats['n']:5d} "
                f"{stats['ndcg10']:8.5f} {stats['hr10']:8.5f} {stats['hr20']:8.5f} {stats['hr50']:8.5f} "
                f"{stats['rank']:8.2f} {stats['margin']:8.4f} {d_ndcg:8.5f} {d_hr10:7.5f} {d_hr50:7.5f}"
            )


if __name__ == "__main__":
    main()
