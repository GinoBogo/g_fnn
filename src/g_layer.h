// -----------------------------------------------------------------------------
// @file g_layer.h
//
// @date December, 2024
//
// @author Gino Francesco Bogo
// -----------------------------------------------------------------------------

#ifndef G_LAYER_H
#define G_LAYER_H

#include <stdbool.h> // bool

#include "g_neuron.h" // g_neuron_t

// -----------------------------------------------------------------------------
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

typedef struct g_layer_t {
    // variables
    int         l_id; // layer index
    g_page_t   *page;
    g_neurons_t neurons;

    // functions
    bool (*Create)(struct g_layer_t *self, g_page_t *page, int l_id);
    void (*Destroy)(struct g_layer_t *self);
    void (*Init_Weights)(struct g_layer_t *self, float bias);
    void (*Step_Forward)(struct g_layer_t *self);
    void (*Step_Errors)(struct g_layer_t *self, struct g_layer_t *next);
    void (*Step_Adjust)(struct g_layer_t *self);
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

extern void g_layer_link(g_layer_t *self);

extern bool g_layer_page_check(g_page_t *page, int l_id);

#endif // G_LAYER_H

// -----------------------------------------------------------------------------
// End of File
