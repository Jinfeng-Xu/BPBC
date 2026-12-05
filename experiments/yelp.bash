#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python_bin=${PYTHON_BIN:-python}
gpu_id=${GPU_ID:-0}
dataset=${DATASET:-yelp}
seed_list=(${SEEDS:-44 45 46})

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${gpu_id}}
export PYTHONUNBUFFERED=1
export CO_OCCURRENCE_FILE=${CO_OCCURRENCE_FILE:-./data/${dataset}/handled/co_occurrence.npz}

common_args=(
    --dataset "${dataset}"
    --hidden_size 128
    --train_batch_size 128
    --max_len 200
    --gpu_id 0
    --num_workers 8
    --num_train_epochs 50
    --patience 20
    --freeze_emb
    --llm_emb_file "./data/${dataset}/handled/item_pca384_concat768.pkl"
    --alpha 0.0001
    --tau 4
    --ts_user 12
    --ts_item 13
)

bpbc_args=(
    --bpbc_item_pop_file "./data/${dataset}/handled/item_popularity.json"
    --bpbc_candcalib_alpha 0.010
    --bpbc_candcalib_num 16
    --bpbc_candcalib_pool 128
    --bpbc_candcalib_dim 64
    --bpbc_candcalib_temp 1.0
    --bpbc_candcalib_warmup_steps 1230
    --bpbc_candcalib_ramp_steps 615
    --bpbc_candcalib_delta_cap 0.60
    --bpbc_candcalib_delta_l2 0.10
    --bpbc_candcalib_gap_cutoff 2.5
    --bpbc_candcalib_gap_temp 0.8
    --bpbc_candcalib_boundary_low 1
    --bpbc_candcalib_boundary_high 10
    --bpbc_candcalib_boundary_temp 2.0
    --bpbc_candcalib_min_pop 20
    --bpbc_candcalib_pop_temp 0.5
    --bpbc_tailrescue_alpha 0.002
    --bpbc_tailrescue_num 16
    --bpbc_tailrescue_pool 128
    --bpbc_tailrescue_dim 64
    --bpbc_tailrescue_temp 1.0
    --bpbc_tailrescue_delta_cap 0.08
    --bpbc_tailrescue_delta_l2 0.10
    --bpbc_tailrescue_max_pop 10
    --bpbc_tailrescue_pop_temp 0.5
    --bpbc_tailrescue_gap_cutoff 2.0
    --bpbc_tailrescue_gap_temp 0.6
    --bpbc_tailrescue_warmup_steps 1230
    --bpbc_tailrescue_ramp_steps 615
)

run_one() {
    local model_name="$1"
    local tag_prefix="$2"
    local seed="$3"
    local tag="bpbc_${tag_prefix}_seed${seed}"
    mkdir -p results
    echo "===== ${tag} started at $(date) ====="
    "${python_bin}" main.py "${common_args[@]}" \
        --model_name "${model_name}" \
        --seed "${seed}" \
        --check_path "${tag}" \
        "${bpbc_args[@]}" \
        --dump_eval_details "results/${tag}_eval_details.csv" \
        --log
    echo "===== ${tag} finished at $(date) ====="
}

for seed in "${seed_list[@]}"; do
    for spec in "bpbc_sasrec sasrec" "bpbc_bert4rec bert4rec" "bpbc_gru4rec gru4rec"; do
        model_name=${spec%% *}
        tag_prefix=${spec##* }
        run_one "${model_name}" "${tag_prefix}" "${seed}"
    done
done
