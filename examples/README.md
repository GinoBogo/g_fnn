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
| [`g_fnn_iris`](#iris-flower-classification) | Iris flower classification: train, infer, and validate. |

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

Every C example is then run from inside `build/`:

```sh
cd build
```

Its data lives in the repository's `examples/<name>/`, so commands use
`./examples/<name>/<name>` for the binary and `../examples/<name>/...` for
the files. Paths are relative to the working directory, not to the binary:
from `build/examples/<name>/` one more `../` level is needed.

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

From the repository root:

```sh
cd build

./examples/g_fnn_7segment_led/g_fnn_7segment_led -t -x fnn_weights.cfg \
    -d ../examples/g_fnn_7segment_led/fnn_dataset.set1 \
    -s ../examples/g_fnn_7segment_led/fnn_output.set1

./examples/g_fnn_7segment_led/g_fnn_7segment_led -v \
    -d ../examples/g_fnn_7segment_led/fnn_dataset.set1 \
    -s ../examples/g_fnn_7segment_led/fnn_output.set1
```

Training is required first: `-x fnn_weights.cfg` stores the trained weights
under the name validation reads back through its default `-w`. On a fresh
build, validating without training would use newly created random weights
(about 20 % accuracy).

**Data formats.** Datasets (`.set`) hold one sample per line,
comma-separated floats: 7 segment inputs, 10 one-hot target outputs. The
sets are generated artifacts (git-ignored; create them with the tooling
below if absent): `fnn_dataset.set1`/`fnn_output.set1` (2500 rows,
training), `.set2` variants (2791 rows); the combined CSVs hold 5291 rows.
Weights (`.cfg`) consist of `# Layer k weights` remark lines followed by one
matrix row per neuron: `fan_in + 1` floats each (bias in the last column);
the reader skips `#` lines anywhere, so remarks are optional on input.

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

## Iris flower classification

A 4→16→3 feed-forward network (LEAKY_RELU hidden layer, SOFTMAX output) that
classifies an Iris flower into `setosa`, `versicolor` or `virginica` from
sepal and petal measurements. Layout lives in `g_fnn_iris/fnn_layout.{h,c}`
(generated with `--layers 4,16,3 --activations LEAKY_RELU,SOFTMAX`); the
dataset script embeds the canonical 150-record Iris dataset, so nothing is
downloaded.

**Data.** Inputs are the four measurements in cm, min-max normalized to
`[0.0, 1.0]`; targets are one-hot, 3 values. `iris_dataset.py` writes two
sets from the same script run:

| File | Content |
|---|---|
| `fnn_dataset.set1`, `fnn_output.set1` | 2500 training samples, class-balanced and jittered (±0.02 by default) |
| `fnn_dataset.set2`, `fnn_output.set2` | The 150 clean canonical samples, used for validation |

Generate them inside the example directory (default filenames; the `.set*`
files are generated artifacts, git-ignored):

```sh
cd g_fnn_iris
python3 iris_dataset.py --size 2500 --noise-max 0.02 --seed 42
cd ..
```

**Run.** From the repository root — a missing `-w` file is initialized with
random weights, and training writes the trained weights back into the example
directory, so validation can reuse them (the initial file uses a distinct name
to avoid reusing the 7-segment weights):

```sh
cd build

./examples/g_fnn_iris/g_fnn_iris -t -w fnn_iris_weights.cfg \
    -d ../examples/g_fnn_iris/fnn_dataset.set1 \
    -s ../examples/g_fnn_iris/fnn_output.set1 \
    -x ../examples/g_fnn_iris/fnn_weights.cfg

./examples/g_fnn_iris/g_fnn_iris -v \
    -w ../examples/g_fnn_iris/fnn_weights.cfg \
    -d ../examples/g_fnn_iris/fnn_dataset.set2 \
    -s ../examples/g_fnn_iris/fnn_output.set2
```

The validation run prints the accuracy (typically 96–97 % after one training
pass; the shipped `fnn_weights.cfg` was trained this way). Modes and file
options are the same as for the 7-segment demo (`-t/-i/-v` required,
`-w/-d/-s/-x/-o/-h`).

## License

See [`../LICENSE`](../LICENSE).
