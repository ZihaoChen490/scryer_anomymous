# Scryer

Scryer uses two entrypoints:

- `python run.py ...`
- `python -m src.configs.cli_scryer ...`

Use `run.py` for common mice / benchmark workflows.  
Use `cli_scryer` when you need full control.

## Environment

```bash
cd $HOME/scryer
source $HOME/tsdiff310/bin/activate
export PYTHONPATH="$PWD:$PWD/external/POCO:${PYTHONPATH:-}"
```

This repo assumes the environment is already activated.  
Benchmark scripts do not activate conda or guess python paths.

## What Runs By Default

Training and benchmark runs now default to:

- no automatic embedding plots
- no automatic mice embedding classification
- no automatic postprocess visualization

That behavior is controlled by `--skip_viz`, which is on by default for train and benchmark.

Every train / eval run also writes:

- `resolved_config.json`

into the run directory, with the effective:

- `dataset`
- `model_type`
- `run_group`
- `split_config_path`
- `use_identity`
- `conditioning_dim`
- `mice_qc_enable`
- `eval_label_mode`

## Main Commands

```bash
python run.py --help
python -m src.configs.cli_scryer --help
python -m src.configs.cli_scryer train --help
python -m src.configs.cli_scryer eval-core --help
python -m src.configs.cli_scryer eval-score --help
python -m src.configs.cli_scryer plot --help
python -m src.configs.cli_scryer util --help
```

## Mice

Train:

```bash
python run.py mice train 200
python run.py mice train 800
```

Evaluate an existing mice run:

```bash
python run.py mice eval /path/to/run_dir
python run.py mice eval /path/to/run_dir --label qc
python run.py mice eval /path/to/run_dir --label derived
```

This wrapper automatically:

- finds the checkpoint in `run_dir`
- injects `--split_config_path $HOME/scryer/src/configs/mice_splits.yaml`
- maps `--label` to `--eval_label_mode`

## Benchmark

Benchmark means the celegans / celegansflavell / zebrafish benchmark scripts, not ETT.

List benchmark targets:

```bash
python run.py list benchmark
python run.py list benchmark --structured
python run.py benchmark list --grep celegans
```

Run dataset-entry benchmark scripts with shorthand:

```bash
python run.py benchmark ms poco celegans
python run.py benchmark ss poco celegansflavell
python run.py benchmark texfilter mice
```

Shorthand is dataset-first:

- `ms celegans` resolves to the multisession dataset script
- `ss celegans` resolves to the singlesession dataset script
- model selection is passed through `MODEL_TYPE=...`

Dry-run benchmark resolution:

```bash
python run.py --dry-run benchmark ms poco celegans
python run.py --dry-run benchmark ms mlp celegans
python run.py --dry-run benchmark ss poco celegansflavell
```

Run a discovered script directly:

```bash
python run.py benchmark run multisession/ms_celegans
python run.py benchmark run singlesession/ss_celegansflavell
```

Run a family of benchmark scripts:

```bash
python run.py benchmark run-all ms celegans
python run.py benchmark run-all ms celegans poco
python run.py benchmark run-all ss celegansflavell
```

Benchmark outputs go under:

```text
temp/scryer_fm_runs/benchmark/<MODEL_TYPE>/<dataset>/<run_name>/
```

Example:

```text
temp/scryer_fm_runs/benchmark/POCO/celegans/celegans_seq64_pred16_s0_<timestamp>/
```

## Full CLI Training

Use the full CLI when you want explicit config:

```bash
python -m src.configs.cli_scryer train \
  --model_type SCRYERFM \
  --dataset mice \
  --seq_length 432 \
  --pred_length 96 \
  --batch_size 64 \
  --d_model 256 \
  --lr 3e-4 \
  --split_name custom_selected
```

Benchmark-style POCO example:

```bash
python -m src.configs.cli_scryer train \
  --model_type POCO \
  --dataset celegans \
  --seq_length 64 \
  --pred_length 16 \
  --batch_size 64 \
  --d_model 256 \
  --lr 3e-4 \
  --loss_fn MSELoss \
  --run_group benchmark \
  --skip_viz \
  --perform_test
```

## Evaluation

Direct eval-core:

```bash
RUN=/path/to/run_dir
CKPT=$RUN/net_best.pth

python -m src.configs.cli_scryer eval-core \
  --run_dir "$RUN" \
  --checkpoint "$CKPT"
```

Mice A/B label-source evaluation:

```bash
python -m src.configs.cli_scryer eval-core \
  --run_dir "$RUN" \
  --checkpoint "$CKPT" \
  --eval_label_mode qc

python -m src.configs.cli_scryer eval-core \
  --run_dir "$RUN" \
  --checkpoint "$CKPT" \
  --eval_label_mode derived
```

Score summary:

```bash
python -m src.configs.cli_scryer eval-score \
  --run_dir "$RUN" \
  --score_mode summary
```

## Plotting

Plots are explicit only. Nothing in train or benchmark auto-runs plot jobs now.

Use one of:

```bash
python -m src.configs.cli_scryer plot embeddings --run_dir "$RUN" --checkpoint "$CKPT"
python -m src.configs.cli_scryer plot --plot embeddings --run_dir "$RUN" --checkpoint "$CKPT"
python -m src.configs.cli_scryer plot --plots qc-prepare qc-plot --run_dir "$RUN"
```

QC prepare:

```bash
python -m src.configs.cli_scryer plot qc-prepare \
  --run_dir "$RUN" \
  --model_path "$CKPT" \
  --out_dir "$RUN/qc_plots_auto" \
  --max_samples 500
```

QC plot:

```bash
python -m src.configs.cli_scryer plot qc-plot \
  --run_dir "$RUN" \
  --model_path "$CKPT" \
  --out_dir "$RUN/qc_plots_auto" \
  --samples_npz "$RUN/qc_plots_auto/qc_samples.npz" \
  --max_plots 100 \
  --grid_rows 5 \
  --grid_cols 8
```

Embeddings:

```bash
python -m src.configs.cli_scryer plot embeddings \
  --run_dir "$RUN" \
  --checkpoint "$CKPT"
```

If identity embeddings are missing, embeddings plot now warns and skips.  
To make it strict:

```bash
python -m src.configs.cli_scryer plot embeddings \
  --run_dir "$RUN" \
  --checkpoint "$CKPT" \
  --require_identity_embeddings
```

Other plot modes:

```bash
python -m src.configs.cli_scryer plot compare
python -m src.configs.cli_scryer plot gif
python -m src.configs.cli_scryer plot radar --help
python -m src.configs.cli_scryer plot figures --help
python -m src.configs.cli_scryer plot tiny-benchmark --help
python -m src.configs.cli_scryer plot qc-analysis --help
python -m src.configs.cli_scryer plot spike-deconv --help
```

Plot defaults can include dataset gating. If a plot section is marked for `datasets: ["mice"]`, non-mice runs are skipped with an info message instead of failing.

## Utilities

```bash
python -m src.configs.cli_scryer util sample-mice-windows --help
python -m src.configs.cli_scryer util convert-mice-npz-to-npy --help
python -m src.configs.cli_scryer util run-poco-experiment --help
```

## Troubleshooting

Unrecognized CLI arg:

```bash
python -m src.configs.cli_scryer <subcommand> --help
```

POCO import issues:

```bash
export PYTHONPATH="$PWD:$PWD/external/POCO:${PYTHONPATH:-}"
```

Missing benchmark checkpoint or stale mice split path:

- use `python run.py mice eval /path/to/run_dir`
- use `python run.py --dry-run benchmark ...` to inspect the final command

Fastest sanity check:

```bash
cd $HOME/scryer
source $HOME/tsdiff310/bin/activate
export PYTHONPATH="$PWD:$PWD/external/POCO:${PYTHONPATH:-}"

python run.py --dry-run benchmark ms poco celegans
python run.py mice eval /path/to/run_dir --label qc
python -m src.configs.cli_scryer plot --help
```
