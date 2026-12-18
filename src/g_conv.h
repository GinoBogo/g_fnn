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

/**
 * @par Contract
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
 * - Hot weight updates use Get_Weights()/Set_Weights(); set is accepted only
 *   at a sample boundary and validates size and finite values.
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

/**
 * @brief 2-D convolution layer over planar CHW tensors.
 *
 * Buffers, weights and biases are caller-owned views configured before
 * @c Create. See the Contract block above for layout, activation and
 * step-order rules.
 */
typedef struct g_conv_t {
    // configuration (set before Create)
    int l_id;  ///< Layer index.
    int in_c;  ///< Number of input channels.
    int in_h;  ///< Input height.
    int in_w;  ///< Input width.
    int out_c; ///< Number of output channels.
    int kh;    ///< Kernel height.
    int kw;    ///< Kernel width.
    int sh;    ///< Vertical stride.
    int sw;    ///< Horizontal stride.
    int ph;    ///< Vertical padding.
    int pw;    ///< Horizontal padding.

    // forward buffers (caller-owned views)
    f_tensor_t x;     ///< Input feature map (@c in_c x @c in_h x @c in_w).
    f_tensor_t z;     ///< Pre-activation output (@c out_c x @c out_h x @c out_w).
    f_tensor_t y;     ///< Activated output (@c out_c x @c out_h x @c out_w).
    f_tensor_t dy_dz; ///< Activation derivative (@c out_c x @c out_h x @c out_w).

    // backward buffers (caller-owned views)
    f_tensor_t de_dy; ///< dE/dy of this layer's output.
    f_tensor_t de_dx; ///< Optional dE/dx of this layer's input.

    // parameters (caller-owned)
    f_vector_t w;        ///< Weights, @c out_c * @c in_c * @c kh * @c kw entries.
    f_vector_t b;        ///< Biases, @c out_c entries.
    f_vector_t velocity; ///< Optional momentum buffer (@c w.len), caller-owned.

    // activation
    g_act_func_type_t af_type; ///< Elementwise activation type.
    g_act_func_args_t af_args; ///< Activation arguments (for example alpha).
    g_act_func_call_t af_call; ///< Resolved by Create.

    // learning-rate state (same heuristic as g_layer)
    float lr;  ///< Learning rate (adjusted by Step_Adjust).
    float mse; ///< Mean squared gradient de_dy (lr heuristic, not loss).

    // momentum / scheduling
    float momentum;      ///< Momentum coefficient in [0, 1).
    float lr_base;       ///< > 0 enables the lr_base * lr_multiplier schedule.
    float lr_decay;      ///< Multiplicative decay per sample (<= 1.0f).
    float lr_multiplier; ///< Running decay multiplier.

    // computed by Create (read-only afterwards)
    int out_h; ///< Output height computed by Create.
    int out_w; ///< Output width computed by Create.

    // functions
    /**
     * @brief Validate the layer and compute its output dimensions.
     *
     * @param[in,out] self  Linked convolution layer to create.
     * @return true on success; false if validation fails.
     */
    bool (*Create)(struct g_conv_t *self);
    /**
     * @brief Reset step state; releases no caller-owned buffers.
     *
     * @param[in,out] self  Layer to destroy. NULL is tolerated (no-op).
     */
    void (*Destroy)(struct g_conv_t *self);
    /**
     * @brief Randomize weights (He or Xavier, by activation) and set biases.
     *
     * Also clears the momentum velocity buffer when present.
     *
     * @param[in,out] self  Safe convolution layer.
     * @param[in]     bias  Constant bias value.
     */
    void (*Init_Weights)(struct g_conv_t *self, float bias);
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
    bool (*Get_Weights)(const struct g_conv_t *self, float *dst, int count);
    /**
     * @brief Replace this convolution layer's weights and biases in place.
     *
     * Hot weight update: accepted only at a sample boundary (all step-order flags
     * clear). Validates @p src (non-NULL, exact count, all finite values) before
     * copying. On failure no weights are modified.
     *
     * @param[in,out] self   Convolution layer to update.
     * @param[in]     src    Source buffer (same layout as Get_Weights).
     * @param[in]     count  Source length in floats; must equal w.len + b.len.
     * @return true on success; false on invalid arguments, unsafe point, size
     *         mismatch or non-finite source values.
     */
    bool (*Set_Weights)(struct g_conv_t *self, const float *src, int count);
    /**
     * @brief Run the convolution forward pass and activation.
     *
     * @param[in,out] self  Convolution layer to evaluate.
     */
    void (*Step_Forward)(struct g_conv_t *self);
    /**
     * @brief Propagate the output gradient into the input gradient buffer.
     *
     * @param[in,out] self  Convolution layer whose error is propagated.
     */
    void (*Step_Errors)(struct g_conv_t *self);
    /**
     * @brief Adjust the learning rate from the gradient magnitude heuristic.
     *
     * @param[in,out] self  Convolution layer to adjust.
     */
    void (*Step_Adjust)(struct g_conv_t *self);
    /**
     * @brief Apply the SGD (or momentum SGD) weight and bias updates.
     *
     * @param[in,out] self  Convolution layer to update.
     */
    void (*Step_Backward)(struct g_conv_t *self);

    // intrinsic
    bool _is_safe;  ///< Layer passed validation and Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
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

#endif // G_CONV_H

// -----------------------------------------------------------------------------
// End of File
