# Examples

Example applications for the `g_fnn` feed-forward library (in `../src/`).
Each example lives in its own subdirectory with its own build target and
assets; helpers shared between examples live at this level.

## Contents

Shared utilities:

| Path | Description |
|---|---|
| `data_reader.{c,h}`, `data_writer.{c,h}` | Float vector/matrix text IO. Reader skips `#` comment lines; writer emits `#` remark lines and `%14.6e` comma-separated values. |
| `generate_fnn_layout.py` | Generates `fnn_layout.h/.c`: static buffers plus page wiring for a feed-forward network. Interactive prompts, or `--layers/--activations/--learning-rates/--output-dir`. |
| `copy_file_lines.py` | Copy the first *N* lines of a file (`-i/-o/-n`). |
| `split_file_lines.py` | Split a file into its first *N* lines and the remainder (`-i/-o1/-o2/-n`). |

Examples:

| Example | Description |
|---|---|
| [`g_fnn_7segment_led`](#7-segment-led) | 7-segment LED digit recognition: train, infer, and validate. |

## Prerequisites

- Clang and CMake ≥ 3.10 (examples and the library are C11).
- Python 3 (scripts only).

## Build

From the repository root:

```sh
./build.sh            # or: cmake -S . -B build && cmake --build build
```

This builds the library tests and every example. Each example binary lands
at `build/examples/<name>/<name>`.

## 7-segment LED

A 7→20→20→10 feed-forward network (LEAKY_RELU hidden layers, SIGMOID
output) that recognizes digits from noisy 7-segment patterns. Layout lives
in `g_fnn_7segment_led/fnn_layout.{h,c}` (generated, see
`generate_fnn_layout.py` above); datasets and scripts are in the same
directory.

Modes are explicit (one of `-t`, `-i`, `-v` is required):

| Mode | Behavior |
|---|---|
| `-t`, `--train` | Train online, one sample at a time; save outputs and final weights. |
| `-i`, `--infer` | Forward-only; save outputs. |
| `-v`, `--valid` | Forward, binarize outputs, compare with targets, print accuracy. |

File options (defaults are filenames resolved in the current directory):

| Option | Default | Purpose |
|---|---|---|
| `-w`, `--weights-cfg` | `fnn_weights.cfg` | Input weights. If missing, random weights are created and saved here first. |
| `-d`, `--dataset-set` | `fnn_dataset.set1` | Input samples. |
| `-s`, `--outputs-set` | `fnn_output.set1` | Target outputs (train/validate). |
| `-x`, `--weights-out` | `fnn_weights.out` | Trained weights written after training. |
| `-o`, `--outputs-out` | `fnn_outputs.out` | Network outputs written per sample. |
| `-h`, `--help` | — | Usage summary. |

Example (from the configured `build/` directory):

```sh
./examples/g_fnn_7segment_led/g_fnn_7segment_led -v \
    -d ../examples/g_fnn_7segment_led/fnn_dataset.set1 \
    -s ../examples/g_fnn_7segment_led/fnn_output.set1
```

To persist trained weights for later runs, overwrite the defaults with
`-x fnn_weights.cfg` when training.

**Data formats.** Datasets (`.set`) hold one sample per line,
comma-separated floats: 7 segment inputs, 10 one-hot target outputs.
Shipped sets: `fnn_dataset.set1`/`fnn_output.set1` (2500 rows, training),
`.set2` variants (2791 rows); the combined CSVs hold 5291 rows. Weights
(`.cfg`) consist of `# Layer k weights` remark lines followed by one matrix
row per neuron: `fan_in + 1` floats each (bias in the last column); the
reader skips `#` lines anywhere, so remarks are optional on input.

**Python tools.** Generate a dataset (interactive prompts, or CLI):

```sh
python3 g_fnn_7segment_led/dataset_7segment_led.py \
    --size 2500 --error-max 0.1 --seed 42 \
    --dataset-file fnn_dataset.set --outputs-file fnn_outputs.set
```

Split combined CSVs into train/test sets with `split_file_lines.py`
(see shared utilities), and convert exact or noisy patterns to one-hot
targets:

```sh
python3 g_fnn_7segment_led/convert_7segment_to_digits.py \
    -i fnn_outputs.csv -o fnn_outputs.set
```

Typical pipeline: generate CSVs → split into sets → (optionally) regenerate
the layout → build → train → validate.

## License

See [`../LICENSE`](../LICENSE).
