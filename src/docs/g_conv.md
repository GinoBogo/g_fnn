# `g_conv` — 2D convolution layer

## What it is
`g_conv` is a 2D convolution layer (used in CNNs).

It slides small filters (called **kernels**) over an input image/feature map and produces an output feature map.
It can also run backward steps for training.

## What it is for
Use `g_conv` when you want to detect local patterns in 2D data, such as:
- edges or shapes in images
- local features in grid-like data

This layer is usually part of a CNN pipeline.

## How it works (simple flow)
1. **Bind** the conv object (`g_conv_vtable`).
2. Fill in settings (sizes, stride, padding, activation, learning rate).
3. Point the buffers to memory you own (`x`, `z`, `y`, `dy_dz`, `de_dy`, `de_dx`, weights, bias, etc.).
4. **Create** the layer (`Create`) to validate everything.
5. Set kernel weights:
   - call `Init_Weights()` for random starting weights (normal case), or
   - write your own values into `w` and `b` (custom/fixed kernels).
6. For each training sample, run in order:
   - `Step_Forward`
   - `Step_Errors`
   - `Step_Adjust`
   - `Step_Backward`
7. **Destroy** when done.

## Kernels (filters) in simple words
A **kernel** is a small table of numbers (weights). The conv layer places this small table on top of the input, multiplies matching values, adds them up, and writes one output value. Then it slides the kernel to the next position.

What the settings mean:
- `kh`, `kw`: kernel size (height and width). Example: `3, 3` means a 3x3 kernel.
- `in_c`: number of input channels (for a gray image, usually `1`; for RGB, `3`).
- `out_c`: number of kernels/filters (and also the number of output channels).

Important: **each output filter has its own kernel for every input channel**.
So one output filter uses `in_c * kh * kw` weights, plus 1 bias value.

## How to define kernel weights
You provide two arrays (caller-owned memory):

- `w` (weights): length `out_c * in_c * kh * kw`
- `b` (biases): length `out_c`

Then connect them to the conv object:

```c
conv.w.ptr = w_buf;
conv.w.len = out_c * in_c * kh * kw;
conv.b.ptr = b_buf;
conv.b.len = out_c;
```

### Weight layout (how values are stored)
The library stores weights in this order:

`W[out_filter][input_channel][kernel_row][kernel_col]`

Flat index formula:

```c
index = ((o * in_c + i) * kh + ky) * kw + kx;
```

Where:
- `o` = output filter index (`0 .. out_c-1`)
- `i` = input channel index (`0 .. in_c-1`)
- `ky` = kernel row (`0 .. kh-1`)
- `kx` = kernel column (`0 .. kw-1`)

### Small concrete example
Example settings: `in_c=1`, `out_c=2`, `kh=3`, `kw=3`

- `w` needs `2 * 1 * 3 * 3 = 18` values
- `b` needs `2` values

Layout:
- filter `0` (output channel 0): `w[0] ... w[8]` (its 3x3 kernel)
- filter `1` (output channel 1): `w[9] ... w[17]` (its 3x3 kernel)

For this example (`in_c=1`), the index is:

```c
index = (o * 3 + ky) * 3 + kx;
```

So for filter `1`, kernel row `2`, kernel col `1`:

```c
index = (1 * 3 + 2) * 3 + 1; /* = 16 */
```

## Main parts
- **Shape/settings**: `in_c/h/w`, `out_c`, `kh/kw`, `sh/sw`, `ph/pw`.
- **Buffers**: `x` (input), `z` (pre-activation), `y` (output), `dy_dz`, `de_dy`, optional `de_dx`.
- **Parameters**: `w` (filter weights), `b` (biases).
- **Activation**: `af_type`, `af_args` (only supported elementwise activations).
- **Training helpers**: `lr`, `mse`, step-order flags.
- `Create(...)`: validates settings/buffers and computes output dimensions.
- `Destroy(...)`: resets the layer state.
- `Init_Weights(...)`: sets starting weights.
- `Get_Weights(...)` / `Set_Weights(...)`: copy or replace weights+biases.
- `Step_Forward(...)`: runs convolution and activation.
- `Step_Errors(...)`: propagates gradients to the input.
- `Step_Adjust(...)`: adjusts the learning rate.
- `Step_Backward(...)`: updates weights and biases.

## Small example (simplified)
```c
#include "g_conv.h"

g_conv_t conv;
g_conv_vtable(&conv);

/* fill sizes, buffers, activation, lr, etc. */
conv.in_c = 1; conv.in_h = 5; conv.in_w = 5;
conv.out_c = 2; conv.kh = 3; conv.kw = 3;
conv.sh = 1; conv.sw = 1; conv.ph = 0; conv.pw = 0;
conv.af_type = RELU;
conv.lr = 0.01f;

/* w_buf has 18 floats, b_buf has 2 floats */
conv.w.ptr = w_buf; conv.w.len = 18;
conv.b.ptr = b_buf; conv.b.len = 2;

/* x/z/y/dy_dz/de_dy/de_dx buffers must also be set */

if (conv.Create(&conv)) {
    conv.Init_Weights(&conv, 0.0f); /* or fill w_buf/b_buf manually */

    conv.Step_Forward(&conv);
    conv.Step_Errors(&conv);
    conv.Step_Adjust(&conv);
    conv.Step_Backward(&conv);
    conv.Destroy(&conv);
}
```

## Common mistakes / tips
- Call `g_conv_vtable()` before `Create()`.
- Buffers are caller-owned; sizes must match exactly.
- Tensor data layout is CHW (channel, height, width).
- `w` and `b` sizes must match the formula (`w = out_c*in_c*kh*kw`, `b = out_c`).
- `de_dx` is optional (can be `NULL`) if you do not need input gradients.
- Not all activations are allowed for conv (for example `SOFTMAX` and `PRELU` are rejected).
- Training steps must run in order.
- `Set_Weights()` only works at a safe sample boundary and rejects bad sizes/non-finite values.
