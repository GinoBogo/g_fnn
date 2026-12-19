# 7-segment LED digit recognition

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A feed-forward network that recognizes digits from noisy 7-segment
display patterns. The network has **4 layers** (3 weight layers):

1. **Input layer** — 7 neurons (the 7 segments, on/off).
2. **Hidden layer 1** — 20 neurons, LEAKY_RELU activation.
3. **Hidden layer 2** — 20 neurons, LEAKY_RELU activation.
4. **Output layer** — 10 neurons (one per digit 0–9), SIGMOID activation.

In short: **7 → 20 → 20 → 10**.

Layout lives in `mlp_layout.{h,c}` (generated with
[`../generate_mlp_layout.py`](../generate_mlp_layout.py); see
[shared utilities](../README.md#shared-utilities)). Datasets and scripts are
in this directory.

## Modes

Modes are explicit (one of `-t`, `-i`, `-v` is required):

| Mode | Behavior |
|---|---|
| `-t`, `--train` | Train online, one sample at a time; save outputs and final weights. |
| `-i`, `--infer` | Forward-only; save outputs. |
| `-v`, `--valid` | Forward, binarize outputs, compare with targets, print accuracy. |

File options (defaults are filenames resolved in the current directory):

| Option | Default | Purpose |
|---|---|---|
| `-w`, `--weights-cfg` | `mlp_weights.cfg` | Input weights. If missing, random weights are created and saved here first. |
| `-d`, `--dataset-set` | `mlp_dataset.set1` | Input samples. |
| `-s`, `--outputs-set` | `mlp_outputs.set1` | Target outputs (train/validate). |
| `-x`, `--weights-out` | `mlp_weights.out` | Trained weights written after training. |
| `-o`, `--outputs-out` | `mlp_outputs.out` | Network outputs written per sample. |
| `-h`, `--help` | — | Usage summary. |

## Run

From the repository root (after building; see [`../README.md`](../README.md)):

```sh
cd build

./examples/g_mlp_7segment_led/g_mlp_7segment_led -t -x mlp_weights.cfg \
    -d ../examples/g_mlp_7segment_led/mlp_dataset.set1 \
    -s ../examples/g_mlp_7segment_led/mlp_outputs.set1

./examples/g_mlp_7segment_led/g_mlp_7segment_led -v \
    -d ../examples/g_mlp_7segment_led/mlp_dataset.set2 \
    -s ../examples/g_mlp_7segment_led/mlp_outputs.set2
```

Training is required first: `-x mlp_weights.cfg` stores the trained weights
under the name validation reads back through its default `-w`. On a fresh
build, validating without training would use newly created random weights
(about 20 % accuracy).

## Data formats

Datasets (`.set`) hold one sample per line, comma-separated floats: 7 segment
inputs, 10 one-hot target outputs. The sets are generated artifacts
(git-ignored; create them with the tooling below if absent):
`mlp_dataset.set1`/`mlp_outputs.set1` (2500 rows, training), `.set2` variants
(2791 rows); the combined CSVs hold 5291 rows. Weights (`.cfg`) consist of
`# Layer k weights` remark lines followed by one matrix row per neuron:
`fan_in + 1` floats each (bias in the last column); the reader skips `#` lines
anywhere, so remarks are optional on input.

## Python tools

Generate a dataset (from this directory; interactive prompts, or CLI):

```sh
python3 dataset_7segment_led.py \
    --size 2500 --error-max 0.1 --seed 42 \
    --dataset-file mlp_dataset.set --outputs-file mlp_outputs.set
```

Split combined CSVs into train/test sets with
[`../split_file_lines.py`](../split_file_lines.py) (see
[shared utilities](../README.md#shared-utilities)), and convert exact or noisy
patterns to one-hot targets:

```sh
python3 convert_7segment_to_digits.py \
    -i mlp_outputs.csv -o mlp_outputs.set
```

Typical pipeline: generate CSVs → split into sets → (optionally) regenerate the
layout → build → train → validate.
