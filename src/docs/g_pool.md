# `g_pool` — max pooling layer

## What it is
`g_pool` is a 2D max-pooling layer.

It looks at small windows in the input feature map and keeps the largest value in each window.
This makes the data smaller (downsampling).

## What it is for
Use `g_pool` after convolution layers to:
- reduce width/height
- keep strong signals
- reduce computation in later layers

This layer has **no trainable weights**.

## How it works (simple flow)
1. **Bind** the pool object (`g_pool_vtable`).
2. Fill in settings (input size, kernel size, stride).
3. Point buffers to memory you own (`x`, `y`, `de_dy`, optional `de_dx`, `argmax`).
4. **Create** the layer (`Create`) to validate settings.
5. For each sample, run in order:
   - `Step_Forward`
   - `Step_Errors`
   - `Step_Adjust` (no-op)
   - `Step_Backward` (no-op, but keeps step state consistent)
6. **Destroy** when done.

## Main parts
- **Shape/settings**: `in_c/h/w`, `kh/kw`, `sh/sw`.
- **Buffers**: `x` (input), `y` (output), `de_dy`, optional `de_dx`.
- `argmax`: stores which input position was the max for each output.
- `Create(...)`: validates sizes and buffers.
- `Destroy(...)`: resets the layer state.
- `Step_Forward(...)`: picks max values.
- `Step_Errors(...)`: sends gradients back to the winning input positions.
- `Step_Adjust(...)`: no-op (pooling has no weights).
- `Step_Backward(...)`: no-op; keeps step state consistent.

## Small example (simplified)
```c
#include "g_pool.h"

g_pool_t pool;
g_pool_vtable(&pool);

/* fill pool fields and buffers here */

if (pool.Create(&pool)) {
    pool.Step_Forward(&pool);
    pool.Step_Errors(&pool);
    pool.Step_Adjust(&pool);   /* no-op */
    pool.Step_Backward(&pool); /* no-op */
    pool.Destroy(&pool);
}
```

## Common mistakes / tips
- Call `g_pool_vtable()` before `Create()`.
- `argmax` buffer is required.
- `de_dx` is optional (can be `NULL`) if you do not need input gradients.
- Pooling does not learn parameters, so there are no weights to initialize.
- Buffers are caller-owned and must stay valid after `Create()`.
