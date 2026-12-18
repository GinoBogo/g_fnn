# `g_cnn` — CNN runner (conv/pool + dense head)

## What it is
`g_cnn` is a helper object that runs a simple CNN pipeline.

It connects:
- a list of convolution/pooling stages (`g_conv`, `g_pool`)
- a dense (fully connected) network head (`g_mlp`) at the end

## What it is for
Use `g_cnn` when you want a full CNN flow:
1. image/feature map goes through conv/pool stages
2. final feature map is flattened (by shared buffer layout)
3. dense network makes the final prediction

It saves you from manually calling every stage in the right order.

## How it works (simple flow)
1. **Bind** the CNN runner (`g_cnn_vtable`).
2. Create and prepare each conv/pool stage object.
3. Prepare dense-network pages (`g_pages_t`) so the first dense input aliases the last stage output.
4. **Create** the CNN runner with stages + pages (`Create`).
5. Initialize weights (`Init_Weights_Seeded` recommended).
6. For each training sample, run in order:
   - `Step_Forward`
   - `Step_Errors`
   - `Step_Adjust`
   - `Step_Backward`
7. **Destroy** when done.

## Main parts
- `stages` / `stages_len`: ordered list of CNN stages.
- `pages`: dense-head pages.
- `dense`: the internal `g_mlp_t` used as the classifier head.
- `Create(...)`: checks wiring/rules and creates the dense head.
- `Destroy(...)`: destroys the dense head and resets the runner.
- `Init_Weights(...)`: initializes weights (legacy time-based seeding).
- `Init_Weights_Seeded(...)`: initializes dense head and conv stages in a repeatable way.
- `Get_Weights(...)` / `Set_Weights(...)`: copy or replace all trainable weights (conv + dense).
- `Step_Forward/Errors/Adjust/Backward`: runs the whole CNN pipeline.

## Small example (simplified)
```c
#include "g_cnn.h"

g_cnn_t cnn;
g_cnn_vtable(&cnn);

/* stages were already created, and pages are prepared */
if (cnn.Create(&cnn, stages, stages_len, &pages)) {
    cnn.Init_Weights_Seeded(&cnn, 0.0f, 1234u);

    cnn.Step_Forward(&cnn);
    cnn.Step_Errors(&cnn, &target);
    cnn.Step_Adjust(&cnn);
    cnn.Step_Backward(&cnn);

    cnn.Destroy(&cnn);
}
```

## Common mistakes / tips
- Call `g_cnn_vtable()` before `Create()`.
- Stage objects must already be created/safe before `g_cnn.Create()`.
- Buffer wiring rules are strict (stage outputs/gradients and dense input must match as expected).
- Training steps must run in order.
- `Set_Weights()` works only at a safe sample boundary and validates all values.
- `Destroy()` destroys the dense head and resets the runner (it does not free your buffers).
