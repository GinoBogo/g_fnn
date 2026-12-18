# `g_layer` — a group of neurons

## What it is
`g_layer` is a group of neurons that all work together.

A layer reads one input vector, runs all its neurons, and produces one output vector.
Like other modules in this library, it uses caller-owned buffers (you provide the memory).

All neurons in the same layer use the same activation function (set by the layer's `g_page_t`). For `PRELU`, the activation type is shared, but each neuron has its own slope parameter (`beta`).

When layers are chained, one layer's output vector (`y`) becomes the next layer's input vector (`x`).

## What it is for
Use `g_layer` when you want one neural-network layer.

You can use it directly, but most of the time `g_mlp` manages layers for you.

## How it works (simple flow)
1. **Bind** the layer (`g_layer_vtable`).
2. Prepare a `g_page_t` with valid buffers and settings (inputs, weights, outputs, etc.).
3. **Create** the layer with that page (`Create`).
4. Initialize weights (`Init_Weights`).
5. For each training sample, run steps in this order:
   - `Step_Forward`
   - `Step_Errors` (needs the next layer)
   - `Step_Adjust`
   - `Step_Backward`
6. **Destroy** the layer when finished.

## Main parts
- `page`: the page (buffers + settings) used by this layer.
- `neurons`: the neuron objects inside the layer.
- `Create(...)`: creates neurons and connects the layer to a page.
- `Destroy(...)`: detaches the layer and resets its state.
- `Init_Weights(...)`: sets starting weights.
- `Get_Weights(...)` / `Set_Weights(...)`: copy weights out or load new weights in.
- `Step_Forward(...)`: computes layer outputs.
- `Step_Errors(...)`: passes error information backward.
- `Step_Adjust(...)`: adjusts learning rate using gradient information.
- `Step_Backward(...)`: updates weights.

## Small example (simplified)
```c
#include "g_layer.h"
#include "g_page.h"

/* Caller-owned buffers. Layer 0 (hidden): 2 inputs -> 2 neurons (RELU). */
float x0[] = {1.0f, 2.0f};
float w0[] = {
    /*  w0,   w1,  bias */
     0.1f,  0.2f, 0.0f,  /* neuron 0 */
    -0.2f,  0.3f, 0.0f   /* neuron 1 */
};
float z0[2]  = {0.0f};
float y0[2]  = {0.0f};
float dy0[2] = {0.0f};
float de0[2] = {0.0f};

/* Layer 1 (output/next): 2 inputs -> 1 neuron (SIGMOID). */
float w1[]      = {0.4f, -0.5f, 0.0f}; /* neuron 0: w0, w1, bias */
float z1[1]     = {0.0f};
float y1[1]     = {0.0f};
float dy1[1]    = {0.0f};
float de1[1]    = {0.0f};
float target[1] = {1.0f};

/* Page setup. */
g_page_t p0;
g_page_reset(&p0);
p0.x.ptr     = x0;  p0.x.len     = 2;
p0.w.ptr     = w0;  p0.w.row     = 2; p0.w.col = 3; /* x.len + 1 (bias) */
p0.z.ptr     = z0;  p0.z.len     = 2;
p0.y.ptr     = y0;  p0.y.len     = 2;
p0.dy_dz.ptr = dy0; p0.dy_dz.len = 2;
p0.de_dy.ptr = de0; p0.de_dy.len = 2;
p0.l_id      = 0;
p0.lr        = 0.01f;
p0.af_type   = RELU;

g_page_t p1;
g_page_reset(&p1);
p1.x.ptr     = y0;  p1.x.len     = 2; /* chain: layer 1 input = layer 0 output */
p1.w.ptr     = w1;  p1.w.row     = 1; p1.w.col = 3;
p1.z.ptr     = z1;  p1.z.len     = 1;
p1.y.ptr     = y1;  p1.y.len     = 1;
p1.dy_dz.ptr = dy1; p1.dy_dz.len = 1;
p1.de_dy.ptr = de1; p1.de_dy.len = 1;
p1.l_id      = 1;
p1.lr        = 0.01f;
p1.af_type   = SIGMOID;

g_layer_t hidden;
g_layer_t output;
g_layer_vtable(&hidden);
g_layer_vtable(&output);

if (hidden.Create(&hidden, &p0, 0) && output.Create(&output, &p1, 1)) {
    hidden.Init_Weights(&hidden, 0.0f);
    output.Init_Weights(&output, 0.0f);

    /* Forward (both layers). */
    hidden.Step_Forward(&hidden);
    output.Step_Forward(&output);

    /* Seed output error (normally done by g_mlp). */
    de1[0] = 2.0f * (y1[0] - target[0]);

    /* Backprop/update hidden layer (uses next layer context). */
    hidden.Step_Errors(&hidden, &output);
    hidden.Step_Adjust(&hidden);
    hidden.Step_Backward(&hidden);

    hidden.Destroy(&hidden);
    output.Destroy(&output);
}
```

## Common mistakes / tips
- Call `g_layer_vtable()` before `Create()`.
- Keep the page buffers valid while the layer is in use.
- Run training steps in the correct order. Out-of-order calls are ignored.
- `Set_Weights()` only works at a safe point (sample boundary), and it checks the input values.
- `Destroy()` frees internal layer-owned helper memory, but not your page buffers.
