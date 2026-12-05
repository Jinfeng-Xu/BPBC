# BPBC: Base-Preserving Boundary Calibration for LLM-Enhanced Sequential Recommendation

PyTorch implementation of **BPBC**

## Setup

Install the Python dependencies in a GPU environment:

```bash
pip install -r requirements.txt
```

## Expected Data Layout

Place preprocessed files under `data/<dataset>/handled/`. The training scripts expect the following files:

```text
data/
  beauty/
    handled/
      inter.txt
      item_pca384_concat768.pkl
      co_occurrence.npz
      item_popularity.json
  fashion/
    handled/
      inter.txt
      item_pca384_concat768.pkl
      co_occurrence.npz
      item_popularity.json
  yelp/
    handled/
      inter.txt
      item_pca384_concat768.pkl
      co_occurrence.npz
      item_popularity.json
```

The exact interaction filename can be changed with `--inter_file`. The LLM embedding file can be changed with `--llm_emb_file`.

## Repository Structure

```text
data/          preprocessing and embedding utilities
experiments/   clean launch scripts for BPBC runs
generators/    dataset loaders
models/        sequential backbones, LLM adapters, and BPBC modules
tools/         diagnostic and gate-selection utilities
trainers/      training, validation, testing, and detail dumping
utils/         arguments, logging, metrics, and helpers
```

## Training

Each dataset script runs BPBC for SASRec, BERT4Rec, and GRU4Rec. Scripts use relative paths, so run them from this repository or call them directly:

```bash
bash experiments/yelp.bash
bash experiments/beauty.bash
bash experiments/fashion.bash
```

Useful environment variables:

```bash
PYTHON_BIN=/path/to/python
GPU_ID=0
SEEDS="*"
```

For example, to run BPBC on one GPU with a single seed:

```bash
SEEDS="*" GPU_ID=0 bash experiments/yelp.bash
```

Checkpoints are saved under `saved/`.
Evaluation-detail files are saved under `results/` when `--dump_eval_details` is enabled.

## BPBC Parameters

The main BPBC controls are listed below.

- `--bpbc_candcalib_alpha`: weight of the detached boundary calibration loss.
- `--bpbc_candcalib_pool`: sampled candidate pool size before hard-negative mining.
- `--bpbc_candcalib_num`: number of hard negatives retained from the sampled pool.
- `--bpbc_candcalib_delta_cap`: maximum absolute correction budget.
- `--bpbc_candcalib_min_pop`: lower popularity gate for the candidate calibration branch.
- `--bpbc_candcalib_boundary_low` and `--bpbc_candcalib_boundary_high`: base-rank boundary window.
- `--bpbc_tailrescue_alpha`: optional weak low-frequency boundary branch.

The default scripts use the paper configuration:

```text
candidate pool M = 128
hard negatives m = 16
temperature tau = 1.0
boundary window = 1--10
```

## Citing BPBC

If you find BPBC useful in your research, please consider citing our [paper]().

```

```
