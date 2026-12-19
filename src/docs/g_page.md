# `g_page` — shared data types and page setup

## What it is
`g_page.h` defines the basic data types used by the library.

It is not a neuron, layer, or network. It provides simple containers and settings.

The main type is `g_page_t`: it holds buffers and settings for one layer (inputs, weights, outputs, gradients, learning values, activation info).

## What it is for
Use `g_page` types to:
- store float arrays (`f_vector_t`) and matrices (`f_matrix_t`)
- store CNN feature maps (`f_tensor_t`, CHW layout)
- describe one layer's working memory (`g_page_t`)
- choose activation and loss types (`g_act_func_type_t`, `g_loss_type_t`)

## Main types
- `f_vector_t`: float array view (`ptr`, `len`).
- `f_matrix_t`: row-major matrix view (`ptr`, `row`, `col`).
- `f_tensor_t`: CHW tensor view (`ptr`, `c`, `h`, `w`).
- `g_act_func_args_t`: activation arguments (for example alpha/scratch values).
- `g_page_t`: one layer page (buffers + training state + activation).
- `g_pages_t`: array of pages.

## Helpful functions
- `f_matrix_row(...)`: pointer to a matrix row.
- `f_matrix_at(...)`: pointer to one matrix element.
- `f_tensor_len(...)`: number of tensor elements.
- `f_tensor_at(...)`: pointer to one tensor element.
- `g_page_reset(...)`: resets a page view to an empty/invalid state.

## Small example (simplified)
```c
#include "g_page.h"

g_page_t page;
g_page_reset(&page);

page.l_id = 0;
page.x.ptr = input_buf;   page.x.len = 2;
page.y.ptr = output_buf;  page.y.len = 3;
/* also set w, z, dy_dz, de_dy, activation, lr, etc. */
```

## Common mistakes / tips
- The library does not own your buffers. You allocate and manage them.
- `g_page_reset()` clears the page view only; it does not free or zero your buffers.
- Make sure sizes match what the layer/network expects.
- Tensor layout is CHW: `(channel * h + row) * w + column`.
- Prepare pages carefully before calling `Create()` on layers/networks.
