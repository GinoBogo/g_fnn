# `g_mlp` — a chain of layers

## What it is
`g_mlp` is a full feed-forward neural network made of several layers connected in a row.

The output of one layer becomes the input of the next layer.
It uses `g_page_t` objects to describe each layer's buffers and settings.

## What it is for
Use `g_mlp` when you want a normal dense (fully connected) neural network.

This is the main module for classic FNN/MLP-style models in this library.

## How it works (simple flow)
1. **Bind** the network (`g_mlp_vtable`).
2. Prepare an array of pages (`g_pages_t`), one page per layer.
   - Pages must be chained correctly (layer output buffer is next layer input buffer).
3. **Create** the network (`Create`).
4. Initialize weights:
   - `Init_Weights_Seeded(...)` (recommended, repeatable)
   - or `Init_Weights(...)` (older behavior)
5. For each training sample:
   - `Step_Forward`
   - `Step_Errors` (give the expected output)
   - `Step_Adjust`
   - `Step_Backward`
6. **Destroy** the network.

## Main parts
- `pages`: the pages used by the network.
- `layers`: the created layers.
- `loss_type`: loss function setting (`LOSS_MSE`, or `LOSS_CROSS_ENTROPY` with a SOFTMAX output layer).
- `lr_decay`, `lr_multiplier`, `samples_trained`: learning-rate schedule state (one step per sample).
- `Create(...)`: builds layers and checks page chaining.
- `Destroy(...)`: destroys network-owned layer objects and resets the network.
- `Init_Weights(...)`: sets starting weights (legacy time-based seeding).
- `Init_Weights_Seeded(...)`: sets starting weights in a repeatable way.
- `Get_Weights(...)` / `Set_Weights(...)`: copy or replace all weights.
- `Get_Layer_Weights(...)` / `Set_Layer_Weights(...)`: copy or replace one layer.
- `Step_Forward/Errors/Adjust/Backward`: training/inference steps.

## Small example (simplified)
```c
#include "g_mlp.h"

g_mlp_t net;
g_mlp_vtable(&net);

if (net.Create(&net, &pages)) {
    net.Init_Weights_Seeded(&net, 0.0f, 1234u);

    /* set pages[0].x (input) before forward */
    net.Step_Forward(&net);
    net.Step_Errors(&net, &target);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);

    net.Destroy(&net);
}
```

## Common mistakes / tips
- Call `g_mlp_vtable()` before `Create()`.
- You need at least 2 pages (at least input->hidden/output structure).
- The page buffers must be connected correctly between layers.
- Use `Init_Weights_Seeded()` if you want the same result every run.
- Weight-set functions only work at a safe sample boundary and validate the input.
- `Destroy()` cleans up network-owned layer objects, not your buffers.
