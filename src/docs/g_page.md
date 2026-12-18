# `g_page` — shared data containers and settings

## What it is
`g_page` defines the basic data types used by the library.

It is not a "layer" or "neuron" by itself. Instead, it provides simple containers and settings that other modules use.

The most important type is `g_page_t`: a page holds the buffers and settings for one layer (inputs, weights, outputs, gradients, learning rate, activation, etc.).

## What it is for
Use `g_page` types to:
- store arrays (`f_vector_t`) and matrices (`f_matrix_t`)
- store 2D feature maps (`f_tensor_t`, CHW layout)
- describe one layer's working memory (`g_page_t`)
- choose activation/loss types (`g_act_func_type_t`, `g_loss_type_t`)

## Main types (simple explanation)
- `f_vector_t`: a list of floats (`ptr`, `len`).
- `f_matrix_t`: a 2D float table (`ptr`, `row`, `col`).
- `f_tensor_t`: a 3D float block for CNN data (`ptr`, `c`, `h`, `w`) in CHW order.
- `g_act_func_args_t`: extra numbers for some activations (for example Leaky ReLU/PReLU).
- `g_page_t`: one layer's "work page" (buffers + learning settings + activation info).
- `g_pages_t`: an array of pages.

## Helpful functions
- `f_matrix_row(...)`: gets a pointer to a matrix row.
- `f_matrix_at(...)`: gets a pointer to one matrix element.
- `f_tensor_len(...)`: returns how many numbers are in a tensor.
- `f_tensor_at(...)`: gets a pointer to one tensor element.
- `g_page_reset(...)`: clears a page to an empty/invalid state (does not free buffers).

## Small example (simplified)
```c
#include "g_page.h"

g_page_t page;
g_page_reset(&page);

page.l_id = 0;
page.x.ptr = input_buf;   page.x.len = 2;
page.y.ptr = output_buf;  page.y.len = 3;
/* set w, z, dy_dz, de_dy, activation, lr, etc. too */
```

## Common mistakes / tips
- The library does **not** own your buffers. You allocate and manage them.
- `g_page_reset()` only clears the page's view; it does not free or zero your memory.
- Make sure buffer sizes match what the layer/network expects.
- For tensors, data is stored in CHW order: `(channel * h + row) * w + column`.
- Use `g_page` to prepare data correctly before calling `Create()` on layers/networks.
