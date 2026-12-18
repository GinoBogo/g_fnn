/**
 * @file g_mlp.c
 * @brief Implementation of the Multi-Layer Perceptron (MLP) operations
 *        declared in g_mlp.h.
 *
 * @date December, 2024
 *
 * @author Gino Francesco Bogo
 */

#include "g_mlp.h"

#include <assert.h> // assert
#include <limits.h> // INT_MAX
#include <math.h>   // isfinite
#include <stdlib.h> // NULL, calloc, free
#include <string.h> // memcpy
#include <time.h>   // time

#include "g_random.h" // g_random_seed

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Clear a network's data fields and safety flag.
 *
 * Function pointers are left untouched. Internal helper of g_mlp_vtable() and
 * Destroy.
 *
 * @param[in,out] self  Network to reset; must be non-NULL (asserted).
 */
static void _unsafe_reset(g_mlp_t *self) {
    assert(self != NULL);
    // variables
    self->pages      = NULL;
    self->layers.ptr = NULL;
    self->layers.len = 0;

    // intrinsic
    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Check whether a network is at a sample boundary.
 *
 * @param[in] self  Network to test; may be NULL.
 * @return true if the network and every layer are safe, every layer's
 *         step-order flags are clear, and the network's own flags are clear.
 */
static bool _network_update_safe(const g_mlp_t *self) {
    bool rvalue = (self != NULL) && self->_is_safe &&                     //
                  (self->layers.ptr != NULL) && (self->layers.len > 0) && //
                  !self->_fwd_done && !self->_err_done && !self->_adj_done;

    for (int k = 0; rvalue && (k < self->layers.len); ++k) {
        const g_layer_t *layer = &self->layers.ptr[k];

        rvalue = layer->_is_safe && (layer->page != NULL) && //
                 !layer->_fwd_done && !layer->_err_done && !layer->_adj_done;
    }

    return rvalue;
}

/**
 * @brief Return the total number of weights in a network.
 *
 * @param[in] self  Network to inspect; may be NULL.
 * @return Sum of all layer @c w.row * w.col, or 0 if any layer is invalid or
 *         the total would overflow @c int.
 */
static int _network_weights_count(const g_mlp_t *self) {
    int  rvalue = 0;
    bool valid  = (self != NULL) && self->_is_safe && //
                  (self->layers.ptr != NULL) && (self->layers.len > 0);
    int  total  = 0;

    for (int k = 0; valid && (k < self->layers.len); ++k) {
        const g_layer_t *layer = &self->layers.ptr[k];

        if ((layer->page == NULL) || !layer->_is_safe || //
            (layer->page->w.ptr == NULL) ||              //
            (layer->page->w.row <= 0) || (layer->page->w.col <= 0)) {
            valid = false;
        } else {
            const int row = layer->page->w.row;
            const int col = layer->page->w.col;

            if (row > (INT_MAX / col)) {
                valid = false;
            } else {
                const int lcount = row * col;

                if (lcount > (INT_MAX - total)) {
                    valid = false;
                } else {
                    total += lcount;
                }
            }
        }
    }

    if (valid) {
        rvalue = total;
    }

    return rvalue;
}

/**
 * @brief Check that every value in a float buffer is finite.
 *
 * @param[in] src    Buffer to inspect.
 * @param[in] count  Number of floats in @p src (must be > 0).
 * @return true if @p src is non-NULL, @p count > 0 and all values are finite.
 */
static bool _all_finite(const float *src, int count) {
    bool rvalue = (src != NULL) && (count > 0);

    for (int i = 0; rvalue && (i < count); ++i) {
        rvalue = isfinite(src[i]);
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Create one layer per page and verify page chaining.
 *
 * Validates the page array (g_mlp_pages_check), releases any previous safe
 * configuration (re-Create), allocates the layer array, links every layer
 * before creating any (so Destroy is safe on partial failure), and creates each
 * layer with index k for page k. The pages pointer is shallow-copied. On
 * failure the network is destroyed and left unsafe.
 *
 * @param[in,out] self  Bound network object (see g_mlp_vtable).
 * @param[in]     pages  Page array (at least 2 pages, chained).
 * @return true on success; false if @p self is NULL or validation or allocation
 *         fails.
 */
static bool Create(struct g_mlp_t *self, g_pages_t *pages) {
    bool rvalue = self != NULL;

    if (rvalue) {
        rvalue = g_mlp_pages_check(pages);

        const int L = rvalue ? pages->len : 0;

        if (rvalue && self->_is_safe) {
            self->Destroy(self); // re-Create: free previous config
        }

        if (rvalue) {
            self->layers.ptr = calloc(L, sizeof(g_layer_t));
            self->layers.len = L;

            rvalue = self->layers.ptr != NULL;
        }

        if (rvalue) {
            // Link every layer first, so Destroy is safe on any failure below
            for (int k = 0; k < L; ++k) {
                g_layer_vtable(&self->layers.ptr[k]);
            }
        }

        if (rvalue) {
            for (int k = 0; k < L; ++k) {
                g_layer_t *layer = &self->layers.ptr[k];
                g_page_t  *page  = &pages->ptr[k];

                rvalue = layer->Create(layer, page, k);

                if (!rvalue) {
                    break; // exit loop if layer creation fails
                }
            }
        }

        // Chaining (y[k] == x[k+1], same length) is validated up front by
        // g_mlp_pages_check; layer creation does not modify page buffers.

        self->_is_safe = rvalue;

        if (rvalue) {
            self->pages = pages;
        } else {
            self->Destroy(self);
        }
    }

    return rvalue;
}

/**
 * @brief Destroy all layers and free the layer array.
 *
 * Page buffers are caller-owned and are never freed here. Safe on partially
 * created networks (unlinked layers are skipped) and idempotent after a
 * successful Destroy.
 *
 * @param[in,out] self  Network to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_mlp_t *self) {
    if (self != NULL) {
        if (self->layers.ptr != NULL) {
            const int L = self->layers.len;

            for (int k = 0; k < L; ++k) {
                g_layer_t *layer = &self->layers.ptr[k];

                if (layer->Destroy != NULL) {
                    layer->Destroy(layer);
                }
            }

            free(self->layers.ptr);
        }

        _unsafe_reset(self);
    }
}

/**
 * @brief Seed the global generator, then randomize every layer.
 *
 * Reproducible counterpart of Init_Weights: the same @p seed and layout always
 * produce the same weights.
 *
 * @param[in,out] self  Network to initialize.
 * @param[in]     bias  Bias value for every neuron.
 * @param[in]     seed  Seed for g_random_seed().
 *
 * @note No-op unless the network is safe. Seeding overwrites the process-wide
 *       generator state.
 */
static void Init_Weights_Seeded(struct g_mlp_t *self, float bias, uint32_t seed) {
    if ((self != NULL) && self->_is_safe) {
        g_random_seed(seed);

        const int L = self->layers.len;

        for (int k = 0; k < L; ++k) {
            g_layer_t *layer = &self->layers.ptr[k];

            layer->Init_Weights(layer, bias);
        }
    }
}

/**
 * @brief Randomize every layer, seeding the generator from time(NULL).
 *
 * Legacy convenience wrapper around Init_Weights_Seeded.
 *
 * @param[in,out] self  Network to initialize.
 * @param[in]     bias  Bias value for every neuron.
 *
 * @note Same-second calls produce identical weights; prefer Init_Weights_Seeded
 *       for reproducibility. No-op unless safe.
 */
static void Init_Weights(struct g_mlp_t *self, float bias) {
    // Legacy behavior: seed from wall-clock time. Prefer the seeded variant
    // for reproducibility (same-second calls here yield identical weights).
    Init_Weights_Seeded(self, bias, (uint32_t)time(NULL));
}

/**
 * @brief Run the forward pass over all layers in order.
 *
 * Each layer's @c y is the next layer's @c x (aliased buffers), so inputs
 * propagate through the network with no copies.
 *
 * @param[in,out] self  Network to evaluate.
 *
 * @note No-op unless the network is safe.
 */
static void Step_Forward(struct g_mlp_t *self) {
    if ((self != NULL) && self->_is_safe) {
        const int L = self->layers.len;

        for (int k = 0; k < L; ++k) {
            g_layer_t *layer_k = &self->layers.ptr[k];

            layer_k->Step_Forward(layer_k);
        }

        self->_fwd_done = true;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Seed the output error gradient and propagate it backwards.
 *
 * LOSS_MSE seeds the last layer with de_dy[j] = 2*(y[j] - actual_outputs[j])
 * (no 1/output-width scaling; each output is treated independently).
 * LOSS_CROSS_ENTROPY seeds de_dy[j] = -actual_outputs[j] / y[j] (0 when
 * y[j] == 0) so that the layer softmax Jacobian yields the exact
 * dE/dz[j] = y[j]*sum(target) - target[j]. Cross-entropy requires a SOFTMAX
 * output layer; Step_Errors is a no-op otherwise.
 *
 * Marks the last layer _err_done, then calls Step_Errors pairwise from layer
 * L-2 down to layer 0.
 *
 * @param[in,out] self  Network to evaluate.
 * @param[in]     actual_outputs  Target vector; length must equal the last
 *                                layer's output width.
 *
 * @note No-op unless safe, Step_Forward has run, @p actual_outputs is non-NULL,
 *       and its length matches.
 */
static void Step_Errors(struct g_mlp_t *self, f_vector_t *actual_outputs) {
    if ((self != NULL) && self->_is_safe && self->_fwd_done) {
        if ((actual_outputs != NULL) && (actual_outputs->ptr != NULL)) {
            const int L = self->layers.len;

            if (L > 0) {
                g_layer_t *layer_L = &self->layers.ptr[L - 1];

                const int P = layer_L->page->y.len;

                if ((P == actual_outputs->len) && (layer_L->page->y.ptr != NULL) && (layer_L->page->de_dy.ptr != NULL)) {
                    if ((self->loss_type == LOSS_CROSS_ENTROPY) && (layer_L->page->af_type != SOFTMAX)) {
                        return; // cross-entropy requires a softmax output layer
                    }

                    float *Y_L     = layer_L->page->y.ptr;
                    float *dE_dy_L = layer_L->page->de_dy.ptr;

                    // MSE: each output is treated as independent from the
                    // others, so the error is not scaled by the output width.
                    // CE: seed dE/dy = -target / y; the layer softmax Jacobian
                    // then yields the exact dE/dz = y - target.

                    for (int j = 0; j < P; ++j) {
                        if (self->loss_type == LOSS_CROSS_ENTROPY) {
                            dE_dy_L[j] = (Y_L[j] > 0.0f) ? (-actual_outputs->ptr[j] / Y_L[j]) : 0.0f;
                        } else {
                            dE_dy_L[j] = 2.0f * (Y_L[j] - actual_outputs->ptr[j]);
                        }
                    }

                    // Seed counts as the last layer's Step_Errors (it has no next)
                    layer_L->_err_done = true;

                    for (int k = L - 2; k >= 0; --k) {
                        g_layer_t *layer_k0 = &self->layers.ptr[k + 0];
                        g_layer_t *layer_k1 = &self->layers.ptr[k + 1];

                        layer_k0->Step_Errors(layer_k0, layer_k1);
                    }

                    self->_err_done = true;
                }
            }
        }
    }
}

/**
 * @brief Adjust every layer's learning rate (in layer order).
 *
 * Applies the lr_base * lr_multiplier schedule to layers with lr_base > 0,
 * preserving lr for layers with lr_base == 0, delegates to each layer's
 * Step_Adjust, then decays the multiplier for the next sample.
 *
 * @param[in,out] self  Network to adjust.
 *
 * @note No-op unless safe and Step_Errors has run. Layer Step_Adjust is itself
 *       a no-op for layers whose Step_Errors has not run.
 */
static void Step_Adjust(struct g_mlp_t *self) {
    if ((self != NULL) && self->_is_safe && self->_err_done) {
        const int L = self->layers.len;

        for (int k = 0; k < L; ++k) {
            g_layer_t *layer_k = &self->layers.ptr[k];

            // apply the schedule only when lr_base is configured
            if (layer_k->page->lr_base > 0.0f) {
                layer_k->page->lr = layer_k->page->lr_base * self->lr_multiplier;
            }

            layer_k->Step_Adjust(layer_k);
        }

        // decay the multiplier for the next sample
        self->lr_multiplier *= self->lr_decay;
        self->samples_trained++;

        self->_adj_done = true;
    }
}

/**
 * @brief Apply every layer's SGD update (in reverse layer order).
 *
 * @param[in,out] self  Network to update.
 *
 * @note No-op unless safe and Step_Adjust has run. Delegates to each layer's
 *       Step_Backward, which is itself a no-op unless that layer's Step_Adjust
 *       has run. Clears the network step-order flags on completion.
 */
static void Step_Backward(struct g_mlp_t *self) {
    if ((self != NULL) && self->_is_safe && self->_adj_done) {
        const int L = self->layers.len;

        for (int k = L - 1; k >= 0; --k) {
            g_layer_t *layer_k = &self->layers.ptr[k];

            layer_k->Step_Backward(layer_k);
        }

        self->_fwd_done = false;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Bind a network object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live network is unsupported. Clears @c pages, empties @c layers
 * and clears @c _is_safe.
 *
 * @param[in,out] self  Network object to link. NULL is tolerated (no-op).
 */
void g_mlp_vtable(g_mlp_t *self) {
    if (self != NULL) {
        // variables & intrinsic
        _unsafe_reset(self);

        // functions
        self->Create              = Create;
        self->Destroy             = Destroy;
        self->Init_Weights        = Init_Weights;
        self->Init_Weights_Seeded = Init_Weights_Seeded;
        self->Step_Forward        = Step_Forward;
        self->Step_Errors         = Step_Errors;
        self->Step_Adjust         = Step_Adjust;
        self->Step_Backward       = Step_Backward;

        // loss / scheduling
        self->loss_type       = LOSS_MSE;
        self->lr_decay        = 1.0f;
        self->lr_multiplier   = 1.0f;
        self->samples_trained = 0;
    }
}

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
bool g_mlp_pages_check(const g_pages_t *pages) {
    bool rvalue = pages != NULL;

    if (rvalue) {
        rvalue = rvalue && (pages->ptr != NULL);
        rvalue = rvalue && (pages->len > 1); // at least 2 layers
    }

    if (rvalue) {
        const int L = pages->len;

        // Consecutive pages must be chained: y[k] is x[k+1] (same buffer)
        for (int k = 0; k < L - 1; ++k) {
            rvalue = rvalue && (pages->ptr[k].y.ptr == pages->ptr[k + 1].x.ptr);
            rvalue = rvalue && (pages->ptr[k].y.len == pages->ptr[k + 1].x.len);
        }
    }

    if (rvalue) {
        // No other buffer sharing between pages is allowed: field indices
        // 0=x, 1=z, 2=y, 3=w. The single exception is y[k0] == x[k1] for
        // consecutive pages (k1 == k0 + 1), checked above.
        const int L = pages->len;

        for (int k0 = 0; k0 < L - 1; ++k0) {
            for (int k1 = k0 + 1; k1 < L; ++k1) {
                g_page_t *a = &pages->ptr[k0];
                g_page_t *b = &pages->ptr[k1];

                float *buf0[4] = {a->x.ptr, a->z.ptr, a->y.ptr, a->w.ptr};
                float *buf1[4] = {b->x.ptr, b->z.ptr, b->y.ptr, b->w.ptr};

                for (int f = 0; f < 4; ++f) {
                    for (int g = 0; g < 4; ++g) {
                        const bool intended = (f == 2) && (g == 0) && (k1 == k0 + 1);

                        if (!intended) {
                            rvalue = rvalue && (buf0[f] != buf1[g]);
                        }
                    }
                }
            }
        }
    }

    return rvalue;
}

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
bool g_mlp_get_weights(const g_mlp_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe && //
                  (self->layers.ptr != NULL) && (self->layers.len > 0);

    if (rvalue) {
        const int expected = _network_weights_count(self);

        rvalue = (expected > 0) && (count == expected);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->layers.len; ++k) {
            const g_layer_t *layer  = &self->layers.ptr[k];
            const int        lcount = layer->page->w.row * layer->page->w.col;

            memcpy(dst + offset, layer->page->w.ptr, (size_t)lcount * sizeof(float));
            offset += lcount;
        }
    }

    return rvalue;
}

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
bool g_mlp_set_weights(g_mlp_t *self, const float *src, int count) {
    bool rvalue = _network_update_safe(self) && (src != NULL);

    if (rvalue) {
        const int expected = _network_weights_count(self);

        rvalue = (expected > 0) && (count == expected) && _all_finite(src, count);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->layers.len; ++k) {
            g_layer_t *layer  = &self->layers.ptr[k];
            const int  lcount = layer->page->w.row * layer->page->w.col;

            memcpy(layer->page->w.ptr, src + offset, (size_t)lcount * sizeof(float));
            offset += lcount;

            float *velocity = layer->page->velocity.ptr;

            if (velocity != NULL) {
                const int v_len = layer->page->velocity.row * layer->page->velocity.col;

                for (int i = 0; i < v_len; ++i) {
                    velocity[i] = 0.0f;
                }
            }
        }
    }

    return rvalue;
}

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
bool g_mlp_get_layer_weights(const g_mlp_t *self, int layer_idx, float *dst, int count) {
    bool rvalue = (self != NULL) && self->_is_safe &&               //
                  (self->layers.ptr != NULL) && (layer_idx >= 0) && //
                  (layer_idx < self->layers.len);

    if (rvalue) {
        rvalue = g_layer_get_weights(&self->layers.ptr[layer_idx], dst, count);
    }

    return rvalue;
}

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
bool g_mlp_set_layer_weights(g_mlp_t *self, int layer_idx, const float *src, int count) {
    bool rvalue = _network_update_safe(self) && (layer_idx >= 0) && //
                  (layer_idx < self->layers.len);

    if (rvalue) {
        rvalue = g_layer_set_weights(&self->layers.ptr[layer_idx], src, count);
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// End of File
