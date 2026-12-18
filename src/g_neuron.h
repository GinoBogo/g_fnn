/**
 * @file g_neuron.h
 * @brief Single-neuron computation over a shared page: pre-activation,
 *        activation functions and their derivatives.
 *
 * @date December, 2024
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_NEURON_H
#define G_NEURON_H

#include <stdbool.h> // bool

#include "g_page.h" // g_page_t

// -----------------------------------------------------------------------------
// SECTION: public types

typedef struct g_neuron_t {
    // variables
    int       n_id; // neuron index
    g_page_t *page;

    // functions
    /**
     * @brief Validate page for this neuron index and bind the shared page.
     */
    bool (*Create)(struct g_neuron_t *self, g_page_t *page, int n_id);
    /**
     * @brief Reset neuron state (frees nothing).
     */
    void (*Destroy)(struct g_neuron_t *self);
    /**
     * @brief Compute z = W.x + b for this neuron.
     */
    void (*Step_Forward_Z)(struct g_neuron_t *self);
    /**
     * @brief Apply the activation: compute y and dy/dz for this neuron.
     */
    void (*Step_Forward_Y)(struct g_neuron_t *self);

    // intrinsic
    bool _is_safe;
} g_neuron_t;

typedef struct g_neurons_t {
    g_neuron_t *ptr;
    int         len;
} g_neurons_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a neuron object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy).
 * Clears @c page, sets @c n_id to -1 and @c _is_safe to false.
 *
 * @param[in,out] self  Neuron object to link. NULL is tolerated (no-op).
 */
extern void g_neuron_vtable(g_neuron_t *self);

/**
 * @brief Map an activation type to its elementwise implementation callback.
 *
 * @param[in] af_type  Activation type to resolve.
 * @return The activation callback for @p af_type, or NULL for UNKNOWN /
 *         out-of-range activation types (no silent fallback).
 */
extern g_act_func_call_t g_activation_resolve(g_act_func_type_t af_type);

#endif // G_NEURON_H

// -----------------------------------------------------------------------------
// End of File
