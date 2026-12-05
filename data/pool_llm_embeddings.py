import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


def read_jsonline(file_path):
    records = []
    skipped = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                skipped += 1

    if skipped:
        print(f"Skipped {skipped} invalid JSON lines in {file_path}")
    return records


def records_to_embedding_matrix(records):
    item_to_hidden = {}
    for record in records:
        if "item_id" not in record or "hidden_states" not in record:
            continue
        item_to_hidden[int(record["item_id"])] = record["hidden_states"]

    expected_ids = range(1, len(item_to_hidden) + 1)
    missing_ids = [item_id for item_id in expected_ids if item_id not in item_to_hidden]
    if missing_ids:
        raise ValueError(f"Missing item_id values, first missing ids: {missing_ids[:10]}")

    embeddings = np.asarray([item_to_hidden[item_id] for item_id in expected_ids], dtype=np.float32)
    while embeddings.ndim > 2 and embeddings.shape[1] == 1:
        embeddings = np.squeeze(embeddings, axis=1)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape {embeddings.shape}")
    return embeddings


def jsonline_to_embeddings(jsonline_file, output_pkl_file):
    records = read_jsonline(jsonline_file)
    embeddings = records_to_embedding_matrix(records)
    with open(output_pkl_file, "wb") as f:
        pickle.dump(embeddings, f)

    print(f"Loaded {len(records)} records from: {jsonline_file}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Saved raw embeddings to: {output_pkl_file}")
    return embeddings


def pca_reduce(embeddings, n_components, random_state):
    if embeddings.shape[1] < n_components:
        raise ValueError(
            f"Cannot reduce {embeddings.shape[1]}-dim embeddings to {n_components} components"
        )
    pca = PCA(n_components=n_components, random_state=random_state)
    reduced = pca.fit_transform(embeddings)
    explained_variance = float(np.sum(pca.explained_variance_ratio_))
    return reduced, explained_variance


def pca_then_concat(embeddings1, embeddings2, output_file, n_components_each, random_state):
    print(f"Embedding 1 shape: {embeddings1.shape}")
    print(f"Embedding 2 shape: {embeddings2.shape}")
    if embeddings1.shape[0] != embeddings2.shape[0]:
        raise ValueError(f"Sample counts do not match: {embeddings1.shape[0]} vs {embeddings2.shape[0]}")

    reduced1, variance1 = pca_reduce(embeddings1, n_components_each, random_state)
    reduced2, variance2 = pca_reduce(embeddings2, n_components_each, random_state)
    concat_embeddings = np.concatenate([reduced1, reduced2], axis=1)

    with open(output_file, "wb") as f:
        pickle.dump(concat_embeddings, f)

    print(f"Reduced embedding 1 shape: {reduced1.shape}, variance: {variance1:.4%}")
    print(f"Reduced embedding 2 shape: {reduced2.shape}, variance: {variance2:.4%}")
    print(f"Concat embedding shape: {concat_embeddings.shape}")
    print(f"Saved concat embeddings to: {output_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result_dir",
        default=os.environ.get("LLM_EMB_RESULT_DIR", "."),
        help="Directory containing item_input_avg_emb.jsonline and item_gen_avg_emb.jsonline.",
    )
    parser.add_argument("--n_components_each", type=int, default=384)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    input_jsonline_file = result_dir / "item_input_avg_emb.jsonline"
    gen_jsonline_file = result_dir / "item_gen_avg_emb.jsonline"
    input_pkl_file = result_dir / "item_input_avg_emb.pkl"
    gen_pkl_file = result_dir / "item_gen_avg_emb.pkl"
    concat_output_file = result_dir / "item_pca384_concat768.pkl"

    input_embeddings = jsonline_to_embeddings(input_jsonline_file, input_pkl_file)
    gen_embeddings = jsonline_to_embeddings(gen_jsonline_file, gen_pkl_file)
    pca_then_concat(
        input_embeddings,
        gen_embeddings,
        concat_output_file,
        n_components_each=args.n_components_each,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
