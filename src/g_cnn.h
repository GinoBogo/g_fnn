/**
 * @file g_cnn.h
 * @brief Hybrid CNN runner: convolution/pooling stages feeding a dense g_fnn
 *        classification head.
 *
 * @date December, 2026
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_CNN_H
#define G_CNN_H

#include <stdbool.h> // bool
#include <stdint.h>  // uint32_t

#include "g_conv.h"    // g_conv_t
#include "g_network.h" // g_network_t
#include "g_pool.h"    // g_pool_t

/*
 * Contract:
 * - Call g_cnn_link() exactly once before Create/Destroy (or again after
 *   Destroy). Stage objects are caller-owned and must already be created
 *   (safe) before g_cnn.Create.
 * - The dense head is an ordinary g_network_t over @p pages (at least two
 *   chained pages). Its first page's x buffer must alias the last stage's flat
 *   output y buffer (same pointer, same element count c*h*w).
 * - Forward buffers chain zero-copy: stage[k].x aliases stage[k-1].y.
 * - Gradient buffers chain in reverse: stage[k].de_dy aliases
 *   stage[k+1].de_dx for k = 0..n_stages-2. Stage 0 de_dx may be NULL; the
 *   last stage de_dy must be non-NULL.
 * - Training steps must run in order per sample:
 *     Step_Forward -> Step_Errors -> Step_Adjust -> Step_Backward
 *   Out-of-order calls are no-ops (tracked by the _*_done flags below).
 * - Init_Weights_Seeded initializes the dense head first (which seeds the
 *   global generator), then each convolution stage in order, so a given
 *   seed/layout always produces the same initialization.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

typedef enum g_cnn_stage_kind_t {
    G_CNN_CONV = 0,
    G_CNN_POOL = 1
} g_cnn_stage_kind_t;

typedef struct g_cnn_stage_t {
    g_cnn_stage_kind_t kind;

    union {
        g_conv_t *conv;
        g_pool_t *pool;
    } u;
} g_cnn_stage_t;

typedef struct g_cnn_t {
    // variables
    g_cnn_stage_t *stages;
    int            stages_len;
    g_pages_t     *pages;
    g_network_t    dense;

    // functions
    /**
     * @brief Validate the stage/pages chain and create the dense head.
     */
    bool (*Create)(struct g_cnn_t *self, g_cnn_stage_t *stages, int stages_len, g_pages_t *pages);
    /**
     * @brief Destroy the dense head and reset the runner.
     */
    void (*Destroy)(struct g_cnn_t *self);
    /**
     * @brief Randomize weights (legacy time(NULL) seeding).
     */
    void (*Init_Weights)(struct g_cnn_t *self, float bias);
    /**
     * @brief Randomize weights with an explicit seed (reproducible).
     */
    void (*Init_Weights_Seeded)(struct g_cnn_t *self, float bias, uint32_t seed);
    /**
     * @brief Forward pass through every stage, then the dense head.
     */
    void (*Step_Forward)(struct g_cnn_t *self);
    /**
     * @brief Seed output MSE gradient, backprop the dense head, then stages.
     */
    void (*Step_Errors)(struct g_cnn_t *self, f_vector_t *actual_outputs);
    /**
     * @brief Adjust learning rates for all weighted layers.
     */
    void (*Step_Adjust)(struct g_cnn_t *self);
    /**
     * @brief Apply SGD updates to the dense head and every convolution stage.
     */
    void (*Step_Backward)(struct g_cnn_t *self);

    // intrinsic
    bool _is_safe;
    bool _fwd_done;
    bool _err_done;
    bool _adj_done;
} g_cnn_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Wire a CNN runner object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy).
 * Clears the stage/page pointers, resets the embedded dense network and clears
 * the safety/step flags.
 *
 * @param[in,out] self  CNN runner object to link. NULL is tolerated (no-op).
 */
extern void g_cnn_link(g_cnn_t *self);

#endif // G_CNN_H

// -----------------------------------------------------------------------------
// End of File
