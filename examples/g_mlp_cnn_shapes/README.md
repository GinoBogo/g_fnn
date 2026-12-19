# CNN shape classification

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A hybrid network that recognizes simple shapes in small 8×8 grayscale images:
`square`, `circle`, or `cross`. It has two parts: a small convolutional front
end (native C `Conv2D` + `MaxPool2D`) that learns visual patterns, and a small
dense (fully connected) classifier at the end.

## How the network is built (step by step)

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

The layout lives in `cnn_layout.{h,c}` (`cnn_layout_t` bundles the `g_cnn_t`,
stage objects, dense pages and input/target vector views). Regenerate it from
this directory with:

```sh
python3 ../generate_cnn_layout.py --preset shapes --output-dir .
```

Add `--overwrite` to replace existing files (the generator refuses to replace
them otherwise).

## Data

`shapes_dataset.py` renders synthetic 8×8 images analytically (no downloads):
balanced classes with center jitter, size variation and additive pixel noise
clipped to `[0.0, 1.0]`. Inputs are flattened to 64 floats; targets are
one-hot vectors of 3 values. Generate the default sets inside this directory
(`.set*` files are git-ignored):

```sh
python3 shapes_dataset.py --size 2400 --noise-max 0.08 --seed 42
```

This writes `cnn_dataset.set1`/`cnn_outputs.set1` (2400 noisy training samples)
and `cnn_dataset.set2`/`cnn_outputs.set2` (300 validation samples, noise 0.05).

## Run

From the repository root (after building; see [`../README.md`](../README.md)):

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

## Weight format

Weight files use the same comma-separated text format and `#` remarks as the
dense examples, extended for convolution stages:

- `# Conv k weights`: matrix of `out_c` rows by `in_c × kh × kw` columns
  (`W[o][i][ky][kx]` order).
- `# Conv k bias`: matrix of `out_c` rows by 1 column.
- `# Layer k weights`: dense page matrices (`fan_in + 1` columns, bias last).

Runtime weight files (`*.cfg`) are git-ignored; do not commit trained weights.
