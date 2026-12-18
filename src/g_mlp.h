/**
 * @file g_mlp.h
 * @brief Multi-Layer Perceptron (MLP) over chained pages: creation,
 *        initialization and the per-sample training steps.
 *
 * @date December, 2024
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_MLP_H
#define G_MLP_H

#include <stdbool.h> // bool
#include <stdint.h>  // uint32_t

#include "g_layer.h"

/**
 * @par Contract
 * - Call g_mlp_vtable() exactly once per object (or again after Destroy),
 *   before Create/Destroy. Re-linking a live network is unsupported.
 * - Training steps must run in order per sample:
 *     Step_Forward -> Step_Errors -> Step_Adjust -> Step_Backward
 *   (enforced per layer and at network level; out-of-order calls are no-ops).
 * - LOSS_CROSS_ENTROPY requires a SOFTMAX output layer; Step_Errors is a
 *   no-op otherwise.
 * - Prefer Init_Weights_Seeded() for reproducible initialization.
 *   Init_Weights() keeps the legacy behavior of seeding from time(NULL):
 *   calls within the same second produce identical weights.
 * - Hot weight updates use the g_mlp_get/set_weights() and
 *   g_mlp_get/set_layer_weights() helpers; setters require a sample
 *   boundary and apply all-or-nothing validated in-place copies.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Multi-Layer Perceptron over chained pages.
 *
 * Owns the layer array and the network-level loss/learning-rate state. The
 * page array is caller-owned. See the Contract block above for step order and
 * cross-entropy pairing rules.
 */
typedef struct g_mlp_t {
    // variables
    g_pages_t *pages;  ///< Caller-owned page array.
    g_layers_t layers; ///< Layer-owned array created by Create.

    // loss / scheduling
    g_loss_type_t loss_type;       ///< Loss function used by Step_Errors.
    float         lr_decay;        ///< Multiplicative LR decay per sample (< 1.0f decays).
    float         lr_multiplier;   ///< Running decay multiplier applied when page lr_base > 0.
    int           samples_trained; ///< Step_Adjust calls (one per sample).

    // functions
    /**
     * @brief Create one layer per page and verify page chaining.
     */
    bool (*Create)(struct g_mlp_t *self, g_pages_t *pages);
    /**
     * @brief Destroy all layers and free the layer-owned array.
     */
    void (*Destroy)(struct g_mlp_t *self);
    /**
     * @brief Randomize all weights (legacy time(NULL) seeding).
     */
    void (*Init_Weights)(struct g_mlp_t *self, float bias);
    /**
     * @brief Randomize all weights with an explicit seed (reproducible).
     */
    void (*Init_Weights_Seeded)(struct g_mlp_t *self, float bias, uint32_t seed);
    /**
     * @brief Forward pass over all layers, in order.
     */
    void (*Step_Forward)(struct g_mlp_t *self);
    /**
     * @brief Seed the output error gradient and propagate it backwards.
     *
     * LOSS_MSE seeds de_dy = 2*(y - target). LOSS_CROSS_ENTROPY seeds
     * de_dy = -target / y so that the layer softmax Jacobian yields
     * dE/dz = y - target; it requires a SOFTMAX output layer and is a no-op
     * otherwise.
     */
    void (*Step_Errors)(struct g_mlp_t *self, f_vector_t *actual_outputs);
    /**
     * @brief Adjust every layer's learning rate, in order.
     *
     * Applies lr_base * lr_multiplier to pages with lr_base > 0 and leaves
     * other pages' lr unchanged before the per-layer heuristic.
     */
    void (*Step_Adjust)(struct g_mlp_t *self);
    /**
     * @brief Apply every layer's SGD update, in reverse order.
     */
    void (*Step_Backward)(struct g_mlp_t *self);

    // intrinsic
    bool _is_safe;  ///< Network passed Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
} g_mlp_t;

/**
 * @brief Array of networks (caller-owned storage).
 */
typedef struct g_mlps_t {
    g_mlp_t *ptr; ///< First network.
    int      len; ///< Number of networks.
} g_mlps_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a network object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live network is unsupported. Clears @c pages, empties @c layers
 * and clears @c _is_safe.
 *
 * @param[in,out] self  Network object to link. NULL is tolerated (no-op).
 */
extern void g_mlp_vtable(g_mlp_t *self);

/**
 * @brief Validate a page array before network creation.
 *
 * Requires at least two pages (@c len > 1), consecutive chaining (@c y[k].ptr
 * == x[k+1].ptr with equal lengths), and no other cross-page buffer sharing:
 * the chained @c y/@c x pair is the sole permitted alias between distinct pages.
 *
 * @param[in] pages  Page array to validate.
 * @return true if and only if all conditions hold. Per-page invariants are
 *         checked separately during creation (g_layer_page_check).
 */
extern bool g_mlp_pages_check(const g_pages_t *pages);

/**
 * @brief Copy all network weights into @p dst.
 *
 * Layout: layers 0 .. L-1 in order, each @c page->w row-major with the bias in
 * the last column of each row. Allowed mid-sample; requires a safe network.
 *
 * @param[in]  self   Safe network.
 * @param[out] dst    Destination buffer; must be non-NULL.
 * @param[in]  count  Destination length in floats; must equal the total
 *                    weight count.
 * @return true on success; false on invalid arguments, size mismatch or
 *         unsafe network.
 */
extern bool g_mlp_get_weights(const g_mlp_t *self, float *dst, int count);

/**
 * @brief Replace all network weights in place.
 *
 * Hot weight update: accepted only at a sample boundary. Validates the whole
 * source buffer (exact count, all finite values) before copying into the
 * layers in order. On success clears every layer's momentum velocity buffer.
 * On failure no weights are modified.
 *
 * @param[in,out] self   Network to update.
 * @param[in]     src    Source weights (same layout as
 *                       g_mlp_get_weights).
 * @param[in]     count  Source length in floats; must equal the total weight
 *                       count.
 * @return true on success; false on invalid arguments, unsafe point, size
 *         mismatch or non-finite source values.
 */
extern bool g_mlp_set_weights(g_mlp_t *self, const float *src, int count);

/**
 * @brief Copy one layer's weights into @p dst.
 *
 * @param[in]  self       Safe network.
 * @param[in]  layer_idx  Layer index in [0, layers.len).
 * @param[out] dst        Destination buffer; must be non-NULL.
 * @param[in]  count      Destination length in floats; must equal the layer's
 *                        w.row * w.col.
 * @return true on success; false on invalid arguments, index, size mismatch
 *         or unsafe network/layer.
 */
extern bool g_mlp_get_layer_weights(const g_mlp_t *self, int layer_idx, float *dst, int count);

/**
 * @brief Replace one layer's weights in place.
 *
 * Hot weight update: accepted only when the whole network is at a sample
 * boundary. Validates size and finite values before copying; on success clears
 * only that layer's momentum velocity buffer.
 *
 * @param[in,out] self       Network to update.
 * @param[in]     layer_idx  Layer index in [0, layers.len).
 * @param[in]     src        Source weights for the layer.
 * @param[in]     count      Source length in floats; must equal the layer's
 *                           w.row * w.col.
 * @return true on success; false on invalid arguments, index, unsafe point,
 *         size mismatch or non-finite source values.
 */
extern bool g_mlp_set_layer_weights(g_mlp_t *self, int layer_idx, const float *src, int count);

#endif // G_MLP_H

// -----------------------------------------------------------------------------
// End of File
