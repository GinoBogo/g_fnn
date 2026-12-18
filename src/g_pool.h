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

/**
 * @par Contract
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

/**
 * @brief 2-D max-pooling layer over planar CHW tensors.
 *
 * Configure the geometry and buffer views before calling @c Create. Output
 * sizes are computed by @c Create and are read-only afterwards. See the
 * Contract block above for ownership and step-order rules.
 */
typedef struct g_pool_t {
    // configuration (set before Create)
    int l_id; ///< Layer index.
    int in_c; ///< Number of input channels.
    int in_h; ///< Input height.
    int in_w; ///< Input width.
    int kh;   ///< Kernel height.
    int kw;   ///< Kernel width.
    int sh;   ///< Vertical stride.
    int sw;   ///< Horizontal stride.

    // buffers (caller-owned views)
    f_tensor_t x;      ///< Input feature map (@c in_c x @c in_h x @c in_w).
    f_tensor_t y;      ///< Pooled output (@c in_c x @c out_h x @c out_w).
    f_tensor_t de_dy;  ///< dE/dy of this layer's output.
    f_tensor_t de_dx;  ///< Optional dE/dx of this layer's input.
    int       *argmax; ///< @c in_c * @c out_h * @c out_w winning input indices.

    // computed by Create (read-only afterwards)
    int out_h; ///< Output height computed by Create.
    int out_w; ///< Output width computed by Create.

    // functions
    /**
     * @brief Validate the layer and compute its output dimensions.
     *
     * @param[in,out] self  Linked pooling layer to create.
     * @return true on success; false if validation fails.
     */
    bool (*Create)(struct g_pool_t *self);
    /**
     * @brief Reset step state; releases no caller-owned buffers.
     *
     * @param[in,out] self  Layer to destroy. NULL is tolerated (no-op).
     */
    void (*Destroy)(struct g_pool_t *self);
    /**
     * @brief Run the max-pooling forward pass.
     *
     * @param[in,out] self  Pooling layer to evaluate.
     */
    void (*Step_Forward)(struct g_pool_t *self);
    /**
     * @brief Scatter the output gradient into the input gradient via argmax.
     *
     * @param[in,out] self  Pooling layer whose error is propagated.
     */
    void (*Step_Errors)(struct g_pool_t *self);
    /**
     * @brief No-op learning-rate adjustment (pooling has no weights).
     *
     * @param[in,out] self  Pooling layer (unused).
     */
    void (*Step_Adjust)(struct g_pool_t *self);
    /**
     * @brief Clear the pooling layer's step state (no weights to update).
     *
     * @param[in,out] self  Pooling layer to reset.
     */
    void (*Step_Backward)(struct g_pool_t *self);

    // intrinsic
    bool _is_safe;  ///< Layer passed validation and Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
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
