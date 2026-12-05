import argparse
import csv
import math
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


def summarize(rows):
    total = len(rows)
    hit10 = sum(safe_int(row["hit10"]) for row in rows) / total
    ndcg10 = sum(safe_float(row["ndcg10"]) for row in rows) / total
    avg_rank = sum(safe_int(row["rank"]) for row in rows) / total
    avg_margin = sum(safe_float(row["margin_to_best_neg"]) for row in rows) / total
    return {
        "count": total,
        "hit10": hit10,
        "ndcg10": ndcg10,
        "avg_rank": avg_rank,
        "avg_margin": avg_margin,
    }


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


def len_bucket(length):
    if length <= 5:
        return "len<=5"
    if length <= 10:
        return "6-10"
    if length <= 20:
        return "11-20"
    return ">20"


def margin_bucket(margin):
    if margin >= 0:
        return "pos_above_all"
    if margin >= -0.05:
        return "within_0.05"
    if margin >= -0.20:
        return "within_0.20"
    if margin >= -0.50:
        return "within_0.50"
    return "below_0.50+"


def print_group(title, groups, key_order=None):
    print(f"\n[{title}]")
    keys = key_order or sorted(groups)
    for key in keys:
        rows = groups.get(key, [])
        if not rows:
            continue
        stats = summarize(rows)
        print(
            f"{key:>14}  n={stats['count']:5d}  "
            f"NDCG@10={stats['ndcg10']:.5f}  HR@10={stats['hit10']:.5f}  "
            f"avg_rank={stats['avg_rank']:.2f}  avg_margin={stats['avg_margin']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--worst", type=int, default=20)
    args = parser.parse_args()

    with open(args.csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise SystemExit("empty diagnostics file")

    overall = summarize(rows)
    print("[overall]")
    print(
        f"n={overall['count']}  NDCG@10={overall['ndcg10']:.5f}  "
        f"HR@10={overall['hit10']:.5f}  avg_rank={overall['avg_rank']:.2f}  "
        f"avg_margin={overall['avg_margin']:.4f}"
    )

    by_pop = defaultdict(list)
    by_len = defaultdict(list)
    by_margin = defaultdict(list)
    by_rank = defaultdict(list)
    for row in rows:
        rank = safe_int(row["rank"])
        by_pop[pop_bucket(safe_float(row["target_pop"]))].append(row)
        by_len[len_bucket(safe_int(row["seq_len"]))].append(row)
        by_margin[margin_bucket(safe_float(row["margin_to_best_neg"]))].append(row)
        if rank == 0:
            by_rank["rank0"].append(row)
        elif rank < 10:
            by_rank["rank1-9"].append(row)
        elif rank < 20:
            by_rank["rank10-19"].append(row)
        elif rank < 50:
            by_rank["rank20-49"].append(row)
        else:
            by_rank["rank50+"].append(row)

    print_group("target popularity", by_pop, ["pop<=5", "6-10", "11-20", "21-40", ">40"])
    print_group("history length", by_len, ["len<=5", "6-10", "11-20", ">20"])
    print_group("positive-vs-best-negative margin", by_margin, ["pos_above_all", "within_0.05", "within_0.20", "within_0.50", "below_0.50+"])
    print_group("rank bands", by_rank, ["rank0", "rank1-9", "rank10-19", "rank20-49", "rank50+"])

    missed_near = [
        row for row in rows
        if 10 <= safe_int(row["rank"]) < 20
    ]
    missed_near.sort(key=lambda row: safe_float(row["margin_to_best_neg"]), reverse=True)
    print(f"\n[near misses rank 10-19, top {args.worst} by margin]")
    for row in missed_near[:args.worst]:
        print(
            f"row={row['row']} user={row['user_id']} target={row['target_item']} "
            f"pop={safe_float(row['target_pop']):.0f} len={row['seq_len']} "
            f"rank={row['rank']} margin={safe_float(row['margin_to_best_neg']):.4f} "
            f"best_neg={row['best_neg_item']}"
        )


if __name__ == "__main__":
    main()
