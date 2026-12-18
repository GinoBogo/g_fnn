/**
 * @file g_conv.h
 * @brief 2-D convolution layer: forward pass, backpropagation and SGD updates.
 *
 * @date December, 2026
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_CONV_H
#define G_CONV_H

#include <stdbool.h> // bool

#include "g_page.h" // f_tensor_t, f_vector_t, g_act_func_type_t

/*
 * Contract:
 * - Call g_conv_vtable() exactly once per object (or again after Destroy),
 *   before Create/Destroy. Configure the layer fields and buffers, then call
 *   Create().
 * - Buffers are caller-owned: they must outlive the layer and must not be
 *   resized or re-aliased after Create. de_dx is optional; when its ptr is
 *   NULL the input-gradient computation is skipped.
 * - Tensor layout is planar CHW: element (c, y, x) lives at
 *   ptr[(c * h + y) * w + x].
 * - Weight layout is W[o][i][ky][kx] flattened as
 *   ((o * in_c + i) * kh + ky) * kw + kx; bias B[o] has out_c entries.
 * - Training steps must run in order per sample:
 *     Step_Forward -> Step_Errors -> Step_Adjust -> Step_Backward
 *   Out-of-order calls are no-ops (tracked by the _*_done flags below).
 * - Allowed activations are elementwise only: LINEAR, TANH, RELU, LEAKY_RELU,
 *   SWISH, ELU, SOFTPLUS, GELU, HARD_SWISH and SIGMOID. PRELU and SOFTMAX are
 *   rejected by Create. LEAKY_RELU/ELU require af_args.ptr != NULL and
 *   af_args.len >= 1.
 * - Hot weight updates use g_conv_get_weights()/g_conv_set_weights(); set is
 *   accepted only at a sample boundary and validates size and finite values.
 * - Momentum is optional: set @c velocity.ptr to a caller-owned buffer of
 *   @c w.len floats and @c momentum in [0, 1). With a NULL @c velocity the
 *   update falls back to plain SGD. Bias updates use plain SGD.
 * - When @c lr_base > 0, g_cnn Step_Adjust applies the
 *   @c lr_base * @c lr_multiplier schedule before the local heuristic and then
 *   decays @c lr_multiplier by @c lr_decay. With @c lr_base == 0 the schedule
 *   is disabled and @c lr is driven by the local heuristic only.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

typedef struct g_conv_t {
    // configuration (set before Create)
    int l_id;
    int in_c;
    int in_h;
    int in_w;
    int out_c;
    int kh;
    int kw;
    int sh;
    int sw;
    int ph;
    int pw;

    // forward buffers (caller-owned views)
    f_tensor_t x;     // input feature map (in_c x in_h x in_w)
    f_tensor_t z;     // pre-activation output (out_c x out_h x out_w)
    f_tensor_t y;     // activated output (out_c x out_h x out_w)
    f_tensor_t dy_dz; // activation derivative (out_c x out_h x out_w)

    // backward buffers (caller-owned views)
    f_tensor_t de_dy; // dE/dy of this layer's output
    f_tensor_t de_dx; // optional dE/dx of this layer's input

    // parameters (caller-owned)
    f_vector_t w;        // out_c * in_c * kh * kw
    f_vector_t b;        // out_c
    f_vector_t velocity; // optional momentum buffer (w.len), caller-owned

    // activation
    g_act_func_type_t af_type;
    g_act_func_args_t af_args;
    g_act_func_call_t af_call; // resolved by Create

    // learning-rate state (same heuristic as g_layer)
    float lr;
    float mse;

    // momentum / scheduling
    float momentum;      // momentum coefficient in [0, 1)
    float lr_base;       // > 0 enables the lr_base * lr_multiplier schedule
    float lr_decay;      // multiplicative decay per sample (<= 1.0f)
    float lr_multiplier; // running decay multiplier

    // computed by Create (read-only afterwards)
    int out_h;
    int out_w;

    // functions
    bool (*Create)(struct g_conv_t *self);
    void (*Destroy)(struct g_conv_t *self);
    void (*Init_Weights)(struct g_conv_t *self, float bias);
    void (*Step_Forward)(struct g_conv_t *self);
    void (*Step_Errors)(struct g_conv_t *self);
    void (*Step_Adjust)(struct g_conv_t *self);
    void (*Step_Backward)(struct g_conv_t *self);

    // intrinsic
    bool _is_safe;
    bool _fwd_done;
    bool _err_done;
    bool _adj_done;
} g_conv_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a convolution object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported. Clears all configuration and buffer
 * fields, sets @c l_id to -1, @c af_type to UNKNOWN and clears the safety and
 * step-order flags.
 *
 * @param[in,out] self  Convolution object to link. NULL is tolerated (no-op).
 */
extern void g_conv_vtable(g_conv_t *self);

/**
 * @brief Validate a convolution layer's configuration and buffer views.
 *
 * Checks positive dimensions, valid stride/padding and computed output sizes,
 * exact tensor shapes, weight and bias lengths, activation support (including
 * the LEAKY_RELU/ELU @c af_args requirement), finite non-negative @c lr and
 * @c mse, finite @c momentum in [0, 1), the optional @c velocity shape and the
 * learning-rate schedule fields, and no unsafe aliasing between buffers and
 * parameters.
 *
 * @param[in] self  Convolution layer to validate.
 * @return true if and only if every invariant holds.
 */
extern bool g_conv_check(const g_conv_t *self);

/**
 * @brief Copy this convolution layer's weights and biases into @p dst.
 *
 * Layout: @c w flattened as W[o][i][ky][kx] followed by @c b (out_c entries).
 * Allowed mid-sample; requires a safe layer with valid parameter buffers.
 *
 * @param[in]  self   Safe convolution layer.
 * @param[out] dst    Destination buffer; must be non-NULL.
 * @param[in]  count  Destination length in floats; must equal w.len + b.len.
 * @return true on success; false on invalid arguments, size mismatch or
 *         unsafe layer.
 */
extern bool g_conv_get_weights(const g_conv_t *self, float *dst, int count);

/**
 * @brief Replace this convolution layer's weights and biases in place.
 *
 * Hot weight update: accepted only at a sample boundary (all step-order flags
 * clear). Validates @p src (non-NULL, exact count, all finite values) before
 * copying. On failure no weights are modified.
 *
 * @param[in,out] self   Convolution layer to update.
 * @param[in]     src    Source buffer (same layout as g_conv_get_weights).
 * @param[in]     count  Source length in floats; must equal w.len + b.len.
 * @return true on success; false on invalid arguments, unsafe point, size
 *         mismatch or non-finite source values.
 */
extern bool g_conv_set_weights(g_conv_t *self, const float *src, int count);

#endif // G_CONV_H

// -----------------------------------------------------------------------------
// End of File
