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

/*
 * Contract:
 * - Call g_layer_link() exactly once per object (or again after Destroy),
 *   before Create/Destroy. Re-linking a live layer is unsupported.
 * - Page buffers are caller-owned: they must outlive the layer/network and
 *   must not be resized or re-aliased after Create (contents of x/y may
 *   change per sample).
 * - Training steps must run in order per sample:
 *     Step_Forward -> Step_Errors -> Step_Adjust -> Step_Backward
 *   Out-of-order calls are no-ops (tracked by the _*_done flags below).
 * - For SOFTMAX pages, page->af_args is layer-owned scratch:
 *     af_args.ptr[0] = sum of exp(z - max), af_args.ptr[1] = max(z), len >= 2.
 * - The bias of neuron j is the last column of its weight row: W[j][fan_in].
 */

// -----------------------------------------------------------------------------
// SECTION: public types

typedef struct g_layer_t {
    // variables
    int         l_id; // layer index
    g_page_t   *page;
    g_neurons_t neurons;

    // functions
    /**
     * @brief Allocate this layer's neurons for a page and bind it.
     */
    bool (*Create)(struct g_layer_t *self, g_page_t *page, int l_id);
    /**
     * @brief Destroy neurons and free the layer-owned neuron array.
     */
    void (*Destroy)(struct g_layer_t *self);
    /**
     * @brief Randomize weights (He or Xavier, by activation).
     */
    void (*Init_Weights)(struct g_layer_t *self, float bias);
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
    bool _is_safe;
    bool _fwd_done; // Step_Forward ran since last Backward
    bool _err_done; // Step_Errors ran since last Forward
    bool _adj_done; // Step_Adjust ran since last Errors
} g_layer_t;

typedef struct g_layers_t {
    g_layer_t *ptr;
    int        len;
} g_layers_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Wire a layer object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-linking a live layer is unsupported. Clears @c page, sets @c l_id to -1,
 * empties @c neurons and clears @c _is_safe and the step-order flags.
 *
 * @param[in,out] self  Layer object to link. NULL is tolerated (no-op).
 */
extern void g_layer_link(g_layer_t *self);

/**
 * @brief Validate a page against every layer invariant.
 *
 * Checks (a snapshot at Create time; buffers must not be resized or re-aliased
 * afterwards): @p page and its @c x/@c w/@c z/@c y/@c dy_dz/ @c de_dy buffers
 * are non-NULL; @c page->l_id == @p l_id; no aliasing among @c x, @c z, @c y,
 * @c dy_dz, @c de_dy, @c af_args and any @c w row; @c x.len > 0; @c w.col ==
 * x.len + 1 (bias in the last column); @c w.row == z.len == y.len > 0; @c
 * dy_dz.len == z.len; @c de_dy.len == y.len; known activation type; finite,
 * non-negative @c lr and @c mse; and the per-activation @c af_args requirements
 * (LEAKY_RELU/ELU: len >= 1, PRELU: len == y.len, SOFTMAX: len >= 2, always
 * with a non-NULL pointer).
 *
 * @param[in] page  Page to validate.
 * @param[in] l_id  Expected layer index.
 * @return true if and only if every invariant holds.
 */
extern bool g_layer_page_check(g_page_t *page, int l_id);

#endif // G_LAYER_H

// -----------------------------------------------------------------------------
// End of File
