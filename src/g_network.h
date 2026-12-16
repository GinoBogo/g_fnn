/**
 * @file g_network.h
 * @brief Feed-forward network over chained pages: creation, initialization and
 *        the per-sample training steps.
 *
 * @date December, 2024
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_NETWORK_H
#define G_NETWORK_H

#include <stdbool.h> // bool
#include <stdint.h>  // uint32_t

#include "g_layer.h"

/*
 * Contract:
 * - Call g_network_link() exactly once per object (or again after Destroy),
 *   before Create/Destroy. Re-linking a live network is unsupported.
 * - Training steps must run in order per sample:
 *     Step_Forward -> Step_Errors -> Step_Adjust -> Step_Backward
 *   (enforced per-layer; out-of-order calls are no-ops).
 * - Prefer Init_Weights_Seeded() for reproducible initialization.
 *   Init_Weights() keeps the legacy behavior of seeding from time(NULL):
 *   calls within the same second produce identical weights.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

typedef struct g_network_t {
    // variables
    g_pages_t *pages;
    g_layers_t layers;

    // loss / scheduling
    g_loss_type_t loss_type;     // loss function used by Step_Errors
    float         lr_decay;      // multiplicative LR decay per epoch (< 1.0f decays)
    float         lr_multiplier; // running decay multiplier, applied to lr_base
    int           epochs_trained;

    // functions
    /**
     * @brief Create one layer per page and verify page chaining.
     */
    bool (*Create)(struct g_network_t *self, g_pages_t *pages);
    /**
     * @brief Destroy all layers and free the layer-owned array.
     */
    void (*Destroy)(struct g_network_t *self);
    /**
     * @brief Randomize all weights (legacy time(NULL) seeding).
     */
    void (*Init_Weights)(struct g_network_t *self, float bias);
    /**
     * @brief Randomize all weights with an explicit seed (reproducible).
     */
    void (*Init_Weights_Seeded)(struct g_network_t *self, float bias, uint32_t seed);
    /**
     * @brief Forward pass over all layers, in order.
     */
    void (*Step_Forward)(struct g_network_t *self);
    /**
     * @brief Seed output MSE gradient and propagate errors backwards.
     */
    void (*Step_Errors)(struct g_network_t *self, f_vector_t *actual_outputs);
    /**
     * @brief Adjust every layer's learning rate, in order.
     */
    void (*Step_Adjust)(struct g_network_t *self);
    /**
     * @brief Apply every layer's SGD update, in reverse order.
     */
    void (*Step_Backward)(struct g_network_t *self);

    // intrinsic
    bool _is_safe;
} g_network_t;

typedef struct g_networks_t {
    g_network_t *ptr;
    int          len;
} g_networks_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Wire a network object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-linking a live network is unsupported. Clears @c pages, empties @c layers
 * and clears @c _is_safe.
 *
 * @param[in,out] self  Network object to link. NULL is tolerated (no-op).
 */
extern void g_network_link(g_network_t *self);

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
extern bool g_network_pages_check(g_pages_t *pages);

#endif // G_NETWORK_H

// -----------------------------------------------------------------------------
// End of File
