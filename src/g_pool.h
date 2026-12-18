/**
 * @file g_pool.h
 * @brief 2-D max-pooling layer: forward pass and argmax scatter backward.
 *
 * @date December, 2026
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_POOL_H
#define G_POOL_H

#include <stdbool.h> // bool

#include "g_page.h" // f_tensor_t

/*
 * Contract:
 * - Call g_pool_vtable() exactly once per object (or again after Destroy),
 *   before Create/Destroy. Configure the layer fields and buffers, then call
 *   Create().
 * - Buffers are caller-owned: they must outlive the layer and must not be
 *   resized or re-aliased after Create. de_dx is optional; when its ptr is
 *   NULL the input-gradient computation is skipped.
 * - Tensor layout is planar CHW: element (c, y, x) lives at
 *   ptr[(c * h + y) * w + x].
 * - Max pooling only, without padding. Ties resolve to the first element in
 *   row-major window order. argmax stores flattened input indices.
 * - Training steps must run in order per sample:
 *     Step_Forward -> Step_Errors -> Step_Adjust -> Step_Backward
 *   Step_Adjust and Step_Backward are no-ops (no learnable parameters); they
 *   only clear the step state in Step_Backward.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

typedef struct g_pool_t {
    // configuration (set before Create)
    int l_id;
    int in_c;
    int in_h;
    int in_w;
    int kh;
    int kw;
    int sh;
    int sw;

    // buffers (caller-owned views)
    f_tensor_t x;      // input feature map (in_c x in_h x in_w)
    f_tensor_t y;      // pooled output (in_c x out_h x out_w)
    f_tensor_t de_dy;  // dE/dy of this layer's output
    f_tensor_t de_dx;  // optional dE/dx of this layer's input
    int       *argmax; // in_c * out_h * out_w winning input indices

    // computed by Create (read-only afterwards)
    int out_h;
    int out_w;

    // functions
    bool (*Create)(struct g_pool_t *self);
    void (*Destroy)(struct g_pool_t *self);
    void (*Step_Forward)(struct g_pool_t *self);
    void (*Step_Errors)(struct g_pool_t *self);
    void (*Step_Adjust)(struct g_pool_t *self);
    void (*Step_Backward)(struct g_pool_t *self);

    // intrinsic
    bool _is_safe;
    bool _fwd_done;
    bool _err_done;
} g_pool_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a pooling object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported. Clears all configuration and buffer
 * fields, sets @c l_id to -1 and clears the safety and step flags.
 *
 * @param[in,out] self  Pooling object to link. NULL is tolerated (no-op).
 */
extern void g_pool_vtable(g_pool_t *self);

/**
 * @brief Validate a pooling layer's configuration and buffer views.
 *
 * Checks positive dimensions, non-overlapping or overlapping stride/kernel
 * geometry, computed output sizes, exact tensor shapes, a non-NULL @c argmax
 * buffer, and no unsafe aliasing between buffers.
 *
 * @param[in] self  Pooling layer to validate.
 * @return true if and only if every invariant holds.
 */
extern bool g_pool_check(const g_pool_t *self);

#endif // G_POOL_H

// -----------------------------------------------------------------------------
// End of File
