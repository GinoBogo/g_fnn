# `g_neuron` — one neuron

## What it is
`g_neuron` is the smallest building block in this library.
A neuron takes input numbers, uses weights and a bias, and produces one output number.

In this project, a neuron does **not** own its big data buffers.
It works on a shared `g_page_t` (a page that stores inputs, weights, outputs, etc.).

## What it is for
Use `g_neuron` when you need the low-level neuron calculation.

Most people will not use it directly. Usually `g_layer` creates and manages neurons for you.
`g_neuron` is useful if you want to understand or control the smallest step.

## How it works (simple flow)
1. **Bind** the neuron object (`g_neuron_vtable`).
2. **Create** it with a page and neuron index (`Create`).
3. Run forward steps:
   - `Step_Forward_Z` calculates `z = W*x + b`
   - `Step_Forward_Y` applies the activation function and calculates `y` and `dy/dz`
4. **Destroy** it when done (`Destroy`).

## Main parts
- `n_id`: which neuron this is inside the page/layer.
- `page`: pointer to the shared page with buffers and settings.
- `Create(...)`: checks the page/index and connects the neuron to that page.
- `Destroy(...)`: resets the neuron state (it does not free memory).
- `Step_Forward_Z(...)`: computes the weighted sum.
- `Step_Forward_Y(...)`: computes the activation output.

## Small example (simplified)
```c
#include "g_neuron.h"
#include "g_page.h"

/* Caller-owned buffers: 1 neuron, 2 inputs (+ 1 bias weight). */
float x_buf[]   = {1.0f, 2.0f};
float w_buf[]   = {0.5f, -1.0f, 0.1f}; /* w0, w1, bias */
float z_buf[1]  = {0.0f};
float y_buf[1]  = {0.0f};
float dy_buf[1] = {0.0f};

/* Page creation / setup. */
g_page_t page;
g_page_reset(&page);
page.x.ptr     = x_buf;
page.x.len     = 2;
page.w.ptr     = w_buf;
page.w.row     = 1;
page.w.col     = 3; /* x.len + 1 (bias) */
page.z.ptr     = z_buf;
page.z.len     = 1;
page.y.ptr     = y_buf;
page.y.len     = 1;
page.dy_dz.ptr = dy_buf;
page.dy_dz.len = 1;
page.af_type   = RELU; /* Create() resolves af_call */

/* Neuron usage. */
g_neuron_t neuron;
g_neuron_vtable(&neuron);

if (neuron.Create(&neuron, &page, 0)) {
    neuron.Step_Forward_Z(&neuron);
    neuron.Step_Forward_Y(&neuron);
    /* use page.y.ptr[0] here */
    neuron.Destroy(&neuron);
}
```

## Common mistakes / tips
- Call `g_neuron_vtable()` before `Create()`.
- The page buffers are owned by you (the caller), not by the neuron.
- `Destroy()` resets the object; it does **not** `free()` your buffers.
- If you are building a normal network, prefer using `g_layer` / `g_mlp` instead of calling neurons manually.
