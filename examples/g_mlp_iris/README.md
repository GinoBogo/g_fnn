# Iris flower classification

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A feed-forward network that classifies an Iris flower into
`setosa`, `versicolor` or `virginica` from sepal and petal measurements.
The network has **3 layers** (2 weight layers):

1. **Input layer** — 4 neurons (the four measurements in cm, normalized).
2. **Hidden layer** — 16 neurons, LEAKY_RELU activation.
3. **Output layer** — 3 neurons (one per species), SOFTMAX activation.

In short: **4 → 16 → 3**.

Layout lives in `mlp_layout.{h,c}` (generated with
[`../generate_mlp_layout.py`](../generate_mlp_layout.py) using
`--layers 4,16,3 --activations LEAKY_RELU,SOFTMAX`). The dataset script embeds
the canonical 150-record Iris dataset, so nothing is downloaded.

## Data

Inputs are the four measurements in cm, min-max normalized to `[0.0, 1.0]`;
targets are one-hot, 3 values. `iris_dataset.py` writes two sets from the same
script run:

| File | Content |
|---|---|
| `mlp_dataset.set1`, `mlp_outputs.set1` | 2500 training samples, class-balanced and jittered (±0.02 by default) |
| `mlp_dataset.set2`, `mlp_outputs.set2` | The 150 clean canonical samples, used for validation |

Generate them inside this directory (default filenames; the `.set*` files are
generated artifacts, git-ignored):

```sh
python3 iris_dataset.py --size 2500 --noise-max 0.02 --seed 42
```

## Run

From the repository root (after building; see [`../README.md`](../README.md)):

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
