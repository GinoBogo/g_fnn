/**
 * @file g_layer.h
 * @brief A layer of neurons bound to one page: weight initialization and
 *        forward/backward training steps.
 *
 * @date December, 2024
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_LAYER_H
#define G_LAYER_H

#include <stdbool.h> // bool

#include "g_neuron.h" // g_neuron_t

/**
 * @par Contract
 * - Call g_layer_vtable() exactly once per object (or again after Destroy),
 *   before Create/Destroy. Re-linking a live layer is unsupported.
 * - The neuron array and the page velocity are caller-owned: Create binds the
 *   neurons supplied in self->neurons (one per page->y.len) and zeroes a
 *   present page->velocity, but never allocates or frees either. Configure
 *   self->neurons and page->velocity before Create.
 * - The library performs no allocation or freeing. A failed Create returns
 *   false, resets the layer to unsafe, and keeps the caller-owned neuron array
 *   bound for a retry; it does not free caller memory.
 * - Re-Create on a safe layer is unsupported: call Destroy first, then reconfigure
 *   neurons/velocity and Create again.
 * - momentum > 0 requires a non-NULL velocity with the same w shape; momentum
 *   == 0 allows NULL velocity (plain SGD) or a present, validated velocity.
 * - Page buffers are caller-owned: they must outlive the layer/network and
 *   must not be resized or re-aliased after Create (contents of x/y may
 *   change per sample).
 * - Training steps must run in order per sample:
 *     Step_Forward -> Step_Errors -> Step_Adjust -> Step_Backward
 *   Out-of-order calls are no-ops (tracked by the _*_done flags below).
 * - For SOFTMAX pages, page->af_args is layer-owned scratch:
 *     af_args.ptr[0] = sum of exp(z - max), af_args.ptr[1] = max(z), len >= 2.
 *   The forward pass writes only ptr[0]/ptr[1] and preserves the caller's len.
 * - The bias of neuron j is the last column of its weight row: W[j][fan_in].
 * - Hot weight updates use Get_Weights()/Set_Weights(); set is accepted only
 *   at a sample boundary, validates size and finite values, and clears the
 *   momentum velocity buffer on success.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief A layer of neurons bound to one page.
 *
 * The neuron array is caller-owned and configured in @c neurons before Create;
 * Create binds/vtables those neurons and never allocates or frees them. See
 * the Contract block above for buffer ownership and step order.
 */
typedef struct g_layer_t {
    // variables
    int         l_id;    ///< Layer index.
    g_page_t   *page;    ///< Page shared with this layer's neurons.
    g_neurons_t neurons; ///< Caller-owned neuron array (bound by Create).

    // functions
    /**
     * @brief Bind this layer's caller-owned neurons to a page and create them.
     *
     * Validates the page and self->neurons (non-NULL, one neuron per
     * page->y.len, no overlap with page buffers), links/creates every neuron,
     * and zeroes a present page->velocity. Never allocates or frees. Re-Create
     * on a safe layer is unsupported; a failed Create leaves the layer unsafe
     * but keeps the caller-owned neuron array bound for a retry.
     */
    bool (*Create)(struct g_layer_t *self, g_page_t *page, int l_id);
    /**
     * @brief Reset the layer and its neurons without freeing caller memory.
     *
     * Destroys the neuron state in the caller-owned neuron array (if linked)
     * and clears the page/neuron-view/safety fields. The array and
     * page->velocity remain caller-owned and are untouched here.
     */
    void (*Destroy)(struct g_layer_t *self);
    /**
     * @brief Randomize weights (He or Xavier, by activation).
     */
    void (*Init_Weights)(struct g_layer_t *self, float bias);
    /**
     * @brief Copy this layer's weights into @p dst.
     *
     * Copies @c page->w row-major, with the bias in the last column of each row.
     * Allowed mid-sample; requires a safe layer with a valid weight buffer.
     *
     * @param[in]  self   Safe layer.
     * @param[out] dst    Destination buffer; must be non-NULL.
     * @param[in]  count  Destination length in floats; must equal w.row * w.col.
     * @return true on success; false on invalid arguments, size mismatch or
     *         unsafe layer.
     */
    bool (*Get_Weights)(const struct g_layer_t *self, float *dst, int count);
    /**
     * @brief Replace this layer's weights in place.
     *
     * Hot weight update: accepted only at a sample boundary (all step-order flags
     * clear). Validates @p src (non-NULL, exact count, all finite values) before
     * copying into @c page->w. On success clears the momentum velocity buffer.
     * On failure no weights are modified.
     *
     * @param[in,out] self   Layer to update.
     * @param[in]     src    Source weights (same layout as Get_Weights).
     * @param[in]     count  Source length in floats; must equal w.row * w.col.
     * @return true on success; false on invalid arguments, unsafe point, size
     *         mismatch or non-finite source values.
     */
    bool (*Set_Weights)(struct g_layer_t *self, const float *src, int count);
    /**
     * @brief Forward phase for this layer: all Z, then all Y.
     */
    void (*Step_Forward)(struct g_layer_t *self);
    /**
     * @brief Propagate dE/dy from the next layer into this layer.
     */
    void (*Step_Errors)(struct g_layer_t *self, struct g_layer_t *next);
    /**
     * @brief Adapt this layer's learning rate from its gradient magnitude.
     */
    void (*Step_Adjust)(struct g_layer_t *self);
    /**
     * @brief Apply this layer's SGD update (incl. PReLU beta).
     */
    void (*Step_Backward)(struct g_layer_t *self);

    // intrinsic
    bool _is_safe;  ///< Layer passed validation and Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
} g_layer_t;

/**
 * @brief Array of layers (caller-owned storage).
 */
typedef struct g_layers_t {
    g_layer_t *ptr; ///< First layer.
    int        len; ///< Number of layers.
} g_layers_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a layer object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported. Clears @c page, sets @c l_id to -1,
 * empties @c neurons and clears @c _is_safe and the step-order flags. The
 * caller-owned neuron array is not destroyed here (call it Destroy instead).
 *
 * @param[in,out] self  Layer object to link. NULL is tolerated (no-op).
 */
extern void g_layer_vtable(g_layer_t *self);

/**
 * @brief Validate a page against every layer invariant.
 *
 * Checks (a snapshot at Create time; buffers must not be resized or re-aliased
 * afterwards): @p page and its @c x/@c w/@c z/@c y/@c dy_dz/ @c de_dy buffers
 * are non-NULL; @c page->l_id == @p l_id; no aliasing among @c x, @c z, @c y,
 * @c dy_dz, @c de_dy, @c velocity, @c af_args and any @c w row (the caller-owned
 * velocity buffer is included); @c x.len > 0; @c w.col == x.len + 1 (bias in
 * the last column); @c w.row == z.len == y.len > 0; @c dy_dz.len == z.len; @c
 * de_dy.len == y.len; known activation type; finite, non-negative @c lr and @c
 * mse; finite @c momentum in [0, 1); @c velocity present and shape-matching @c
 * w when @c momentum > 0 (plain SGD with momentum == 0 allows a NULL velocity);
 * and the per-activation @c af_args requirements (LEAKY_RELU/ELU: len >= 1,
 * PRELU: len == y.len, SOFTMAX: len >= 2, always with a non-NULL pointer).
 *
 * @param[in] page  Page to validate.
 * @param[in] l_id  Expected layer index.
 * @return true if and only if every invariant holds.
 */
extern bool g_layer_page_check(const g_page_t *page, int l_id);


#endif // G_LAYER_H

// -----------------------------------------------------------------------------
// End of File
