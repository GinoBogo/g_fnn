# Examples

Example applications for the `g_nnet` library in `../src/`, including
feed-forward (`g_mlp`) and convolutional (`g_cnn`) networks. Each example
lives in its own subdirectory with its own build target and assets; helpers
shared between examples live at this level.

## Contents

Shared utilities:

| Path | Description |
|---|---|
| `data_reader.{c,h}`, `data_writer.{c,h}` | Float vector/matrix text IO. Reader skips `#` comment lines; writer emits `#` remark lines and `%14.6e` comma-separated values. |
| `generate_mlp_layout.py` | Generates `mlp_layout.h/.c`: static buffers plus page wiring for a feed-forward network. Interactive prompts, or `--layers/--activations/--learning-rates/--output-dir`. |
| `generate_cnn_layout.py` | Generates `cnn_layout.h/.c`: static buffers, Conv2D/MaxPool2D stage wiring, dense pages and `cnn_layout_init/destroy` for the fixed `g_mlp_cnn_shapes` topology (`--output-dir`). |
| `copy_file_lines.py` | Copy the first *N* lines of a file (`-i/-o/-n`). |
| `split_file_lines.py` | Split a file into its first *N* lines and the remainder (`-i/-o1/-o2/-n`). |

Examples:

| Example | Description |
|---|---|
| [`g_mlp_7segment_led`](#7-segment-led) | 7-segment LED digit recognition: train, infer, and validate. |
| [`g_mlp_iris`](#iris-flower-classification) | Iris flower classification: train, infer, and validate. |
| [`g_mlp_cnn_shapes`](#cnn-shape-classification) | Synthetic 8×8 shape classification with Conv2D/MaxPool2D layers: train, infer, and validate. |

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

A feed-forward network that recognizes digits from noisy 7-segment
display patterns. The network has **4 layers** (3 weight layers):

1. **Input layer** — 7 neurons (the 7 segments, on/off).
2. **Hidden layer 1** — 20 neurons, LEAKY_RELU activation.
3. **Hidden layer 2** — 20 neurons, LEAKY_RELU activation.
4. **Output layer** — 10 neurons (one per digit 0–9), SIGMOID activation.

In short: **7 → 20 → 20 → 10**.

Layout lives in `g_mlp_7segment_led/mlp_layout.{h,c}` (generated, see
`generate_mlp_layout.py` above); datasets and scripts are in the same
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
| `-w`, `--weights-cfg` | `mlp_weights.cfg` | Input weights. If missing, random weights are created and saved here first. |
| `-d`, `--dataset-set` | `mlp_dataset.set1` | Input samples. |
| `-s`, `--outputs-set` | `mlp_outputs.set1` | Target outputs (train/validate). |
| `-x`, `--weights-out` | `mlp_weights.out` | Trained weights written after training. |
| `-o`, `--outputs-out` | `mlp_outputs.out` | Network outputs written per sample. |
| `-h`, `--help` | — | Usage summary. |

From the repository root:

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

**Data formats.** Datasets (`.set`) hold one sample per line,
comma-separated floats: 7 segment inputs, 10 one-hot target outputs. The
sets are generated artifacts (git-ignored; create them with the tooling
below if absent): `mlp_dataset.set1`/`mlp_outputs.set1` (2500 rows,
training), `.set2` variants (2791 rows); the combined CSVs hold 5291 rows.
Weights (`.cfg`) consist of `# Layer k weights` remark lines followed by one
matrix row per neuron: `fan_in + 1` floats each (bias in the last column);
the reader skips `#` lines anywhere, so remarks are optional on input.

**Python tools.** Generate a dataset (interactive prompts, or CLI):

```sh
python3 g_mlp_7segment_led/dataset_7segment_led.py \
    --size 2500 --error-max 0.1 --seed 42 \
    --dataset-file mlp_dataset.set --outputs-file mlp_outputs.set
```

Split combined CSVs into train/test sets with `split_file_lines.py`
(see shared utilities), and convert exact or noisy patterns to one-hot
targets:

```sh
python3 g_mlp_7segment_led/convert_7segment_to_digits.py \
    -i mlp_outputs.csv -o mlp_outputs.set
```

Typical pipeline: generate CSVs → split into sets → (optionally) regenerate
the layout → build → train → validate.

## Iris flower classification

A feed-forward network that classifies an Iris flower into
`setosa`, `versicolor` or `virginica` from sepal and petal measurements.
The network has **3 layers** (2 weight layers):

1. **Input layer** — 4 neurons (the four measurements in cm, normalized).
2. **Hidden layer** — 16 neurons, LEAKY_RELU activation.
3. **Output layer** — 3 neurons (one per species), SOFTMAX activation.

In short: **4 → 16 → 3**.

Layout lives in `g_mlp_iris/mlp_layout.{h,c}`
(generated with `--layers 4,16,3 --activations LEAKY_RELU,SOFTMAX`); the
dataset script embeds the canonical 150-record Iris dataset, so nothing is
downloaded.

**Data.** Inputs are the four measurements in cm, min-max normalized to
`[0.0, 1.0]`; targets are one-hot, 3 values. `iris_dataset.py` writes two
sets from the same script run:

| File | Content |
|---|---|
| `mlp_dataset.set1`, `mlp_outputs.set1` | 2500 training samples, class-balanced and jittered (±0.02 by default) |
| `mlp_dataset.set2`, `mlp_outputs.set2` | The 150 clean canonical samples, used for validation |

Generate them inside the example directory (default filenames; the `.set*`
files are generated artifacts, git-ignored):

```sh
cd g_mlp_iris
python3 iris_dataset.py --size 2500 --noise-max 0.02 --seed 42
cd ..
```

**Run.** From the repository root. Training initializes random weights when
the `-w` file is missing, and `-x` stores the trained ones, so validation
starts from that file instead:

```sh
cd build

./examples/g_mlp_iris/g_mlp_iris -t -w mlp_iris_init.cfg \
    -d ../examples/g_mlp_iris/mlp_dataset.set1 \
    -s ../examples/g_mlp_iris/mlp_outputs.set1 \
    -x mlp_iris_weights.cfg

./examples/g_mlp_iris/g_mlp_iris -v \
    -w mlp_iris_weights.cfg \
    -d ../examples/g_mlp_iris/mlp_dataset.set2 \
    -s ../examples/g_mlp_iris/mlp_outputs.set2
```

Training is required first: on a fresh build, validating without it would use
newly created random weights (about 20–35 % accuracy). One training pass
typically reaches 96–97 % on the 150-row test set. Modes and file options are
the same as for the 7-segment demo (`-t/-i/-v` required, `-w/-d/-s/-x/-o/-h`).

## CNN shape classification

A hybrid network that recognizes simple shapes in small 8×8 grayscale images:
`square`, `circle`, or `cross`. It has two parts: a small convolutional front
end (native C `Conv2D` + `MaxPool2D`) that learns visual patterns, and a small
dense (fully connected) classifier at the end.

**How the network is built (step by step):**

1. **Input** — 1 grayscale image of 8×8 pixels (64 input values).
2. **Convolution layer 1** — 4 filters of size 3×3, GELU activation. Each
   filter learns a small pattern and produces one 8×8 feature map, so this
   stage outputs 4 maps (4×8×8).
3. **Max-pooling 1** — 2×2 pooling (stride 2). Shrinks each map from 8×8 to
   4×4 by keeping the strongest signal (4×4×4).
4. **Convolution layer 2** — 8 filters of size 3×3, GELU activation. Produces
   8 feature maps of 4×4 (8×4×4).
5. **Max-pooling 2** — 2×2 pooling (stride 2). Shrinks each map from 4×4 to
   2×2, giving 8×2×2 = **32** values in total.
6. **Dense hidden layer** — 16 neurons, GELU activation. Takes those 32 values
   and combines them.
7. **Dense output layer** — 3 neurons, SOFTMAX activation (one score per class:
   `square`, `circle`, `cross`).

In short: **8×8 image → 4 conv filters → pool → 8 conv filters → pool → 16 neurons → 3 outputs**.

The layout lives in `g_mlp_cnn_shapes/cnn_layout.{h,c}`
(`cnn_layout_t` bundles the `g_cnn_t`, stage objects, dense pages and
input/target vector views). Regenerate it from `examples/` with:

```sh
python3 generate_cnn_layout.py --output-dir g_mlp_cnn_shapes
```

**Data.** `shapes_dataset.py` renders synthetic 8×8 images analytically (no
downloads): balanced classes with center jitter, size variation and additive
pixel noise clipped to `[0.0, 1.0]`. Inputs are flattened to 64 floats;
targets are one-hot vectors of 3 values. Generate the default sets inside
the example directory (`.set*` files are git-ignored):

```sh
cd g_mlp_cnn_shapes
python3 shapes_dataset.py --size 2400 --noise-max 0.08 --seed 42
cd ..
```

This writes `cnn_dataset.set1`/`cnn_output.set1` (2400 noisy training samples)
and `cnn_dataset.set2`/`cnn_output.set2` (300 validation samples, noise 0.05).

**Run.** From the repository root:

```sh
cd build

./examples/g_mlp_cnn_shapes/g_mlp_cnn_shapes -t -w cnn_weights_init.cfg \
    -d ../examples/g_mlp_cnn_shapes/cnn_dataset.set1 \
    -s ../examples/g_mlp_cnn_shapes/cnn_outputs.set1 \
    -x cnn_weights_trained.cfg

./examples/g_mlp_cnn_shapes/g_mlp_cnn_shapes -v \
    -w cnn_weights_trained.cfg \
    -d ../examples/g_mlp_cnn_shapes/cnn_dataset.set2 \
    -s ../examples/g_mlp_cnn_shapes/cnn_outputs.set2
```

Training initializes random weights when the `-w` file is missing, trains
online one sample at a time, and saves the conv and dense weights to `-x`;
validation prints overall and per-class accuracy. One epoch typically reaches
98 % or better on the validation set. Modes and file options match the other
examples, plus `-e, --epochs <n>` (default 1).

**Weight format.** Weight files use the same comma-separated text format and
`#` remarks as the dense examples, extended for convolution stages:

- `# Conv k weights`: matrix of `out_c` rows by `in_c × kh × kw` columns
  (`W[o][i][ky][kx]` order).
- `# Conv k bias`: matrix of `out_c` rows by 1 column.
- `# Layer k weights`: dense page matrices (`fan_in + 1` columns, bias last).

Runtime weight files (`*.cfg`) are git-ignored; do not commit trained weights.

## License

See [`../LICENSE`](../LICENSE).
