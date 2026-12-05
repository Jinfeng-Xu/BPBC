import argparse
import copy
import json
import os
from collections import defaultdict

import jsonlines
import numpy as np
from tqdm import tqdm


def convert_inter(dataset):
    data = {}
    handled_dir = os.path.join("data", dataset, "handled")
    with open(os.path.join(handled_dir, "inter_seq.txt"), "r") as f:
        for line in tqdm(f, desc=f"{dataset}: convert inter"):
            line_data = line.rstrip().split(" ")
            user_id = line_data[0]
            data[user_id] = line_data[1:]

    with open(os.path.join(handled_dir, "inter.txt"), "w") as f:
        for user, item_list in tqdm(data.items(), desc=f"{dataset}: write inter"):
            for item in item_list:
                f.write("%s %s\n" % (int(user), int(item)))


def build_co_occurrence(dataset):
    handled_dir = os.path.join("data", dataset, "handled")
    input_file = os.path.join(handled_dir, "inter_seq.txt")
    output_file = os.path.join(handled_dir, "co_occurrence.npz")
    popularity_file = os.path.join(handled_dir, "item_popularity.json")

    co_occurrence = defaultdict(int)
    min_item_id, max_item_id = None, None

    with open(input_file, "r") as f:
        for line in tqdm(f, desc=f"{dataset}: co-occurrence"):
            tokens = line.strip().split()
            if not tokens:
                continue
            items = [int(x) for x in tokens[1:-2]]
            if not items:
                continue

            lo, hi = min(items), max(items)
            min_item_id = lo if min_item_id is None else min(min_item_id, lo)
            max_item_id = hi if max_item_id is None else max(max_item_id, hi)

            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    a, b = sorted((items[i], items[j]))
                    co_occurrence[(a, b)] += 1

    if not co_occurrence:
        raise ValueError(f"No co-occurrence pairs found in {input_file}.")

    pairs = np.array(list(co_occurrence.keys()), dtype=np.int32)
    counts = np.array(list(co_occurrence.values()), dtype=np.int64)
    max_count, min_count = int(counts.max()), int(counts.min())
    weights = (np.log1p(counts) / np.log1p(max_count)).astype(np.float32)

    np.savez_compressed(
        output_file,
        pairs=pairs,
        weights=weights,
        max_count=np.int64(max_count),
        min_count=np.int64(min_count),
    )

    popularity = defaultdict(int)
    with open(input_file, "r") as f:
        for line in f:
            tokens = line.strip().split()
            if not tokens:
                continue
            for tok in tokens[1:-2]:
                popularity[int(tok)] += 1

    with open(popularity_file, "w") as f:
        json.dump(dict(popularity), f, indent=2)

    print(f"{dataset}: saved {len(pairs)} co-occurrence pairs to {output_file}")
    print(f"{dataset}: item-id range min={min_item_id}, max={max_item_id}")
    print(f"{dataset}: pair-count range min={min_count}, max={max_count}")


def build_item_prompts(dataset):
    handled_dir = os.path.join("data", dataset, "handled")
    data = json.load(open(os.path.join(handled_dir, "item2attributes.json"), "r"))
    id_map = json.load(open(os.path.join(handled_dir, "id_map.json"), "r"))["item2id"]
    instruction = "Based on the following attributes, identify the types of users this item would appeal to: \n "

    item_data = {}
    for item_dict in tqdm(data.values(), desc=f"{dataset}: item prompts"):
        item_prompt = copy.deepcopy(instruction)
        item_id = None
        for key, value in item_dict.items():
            if key in ["fit", "also_buy", "also_view", "similar_item", "imageURL", "imageURLHighRes"]:
                continue
            if key in ["asin", "business_id"]:
                item_id = value
                continue
            if key in ["description", "feature", "tech1"] and isinstance(value, list):
                attri_str = ""
                for meta_str in value:
                    attri_str += (str(meta_str) + ", ")
                if len(value) == 0:
                    attri_str = "none, "
                attri_str = attri_str.replace("\n", " ").replace(";", ".")
                if len(attri_str) > 100:
                    attri_str = attri_str[:100]
                item_prompt += key + " is " + attri_str[:-2] + "; "
            else:
                value = str(value)
                if len(value) > 100:
                    value = value[:100]
                item_prompt += key + " is " + value.replace("\n", " ").replace(";", ".") + "; "
        if not item_id:
            raise ValueError("No item id")
        item_data[item_id] = item_prompt[:-2]

    json.dump(item_data, open(os.path.join(handled_dir, "item_prompt.json"), "w"))

    json_data = []
    for key, value in item_data.items():
        json_data.append({"input": value, "target": "", "item": key, "item_id": id_map[key]})

    with jsonlines.open(os.path.join(handled_dir, "item_str_prompt.jsonline"), "w") as writer:
        for meta_data in json_data:
            writer.write(meta_data)

    print(f"{dataset}: saved {len(json_data)} item prompts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["beauty", "fashion"])
    args = parser.parse_args()

    for dataset in args.datasets:
        convert_inter(dataset)
        build_co_occurrence(dataset)
        build_item_prompts(dataset)


if __name__ == "__main__":
    main()
