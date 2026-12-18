/**
 * @file g_layer.c
 * @brief Implementation of the layer operations declared in g_layer.h.
 *
 * @date December, 2024
 *
 * @author Gino Francesco Bogo
 */

#include "g_layer.h"

#include <assert.h> // assert
#include <limits.h> // INT_MAX
#include <math.h>   // expf, fmaxf, fminf, sqrtf
#include <stdlib.h> // NULL, calloc, free
#include <string.h> // memcpy

#include "g_random.h" // g_random_range

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Clear a layer's data fields, safety flag and step-order flags.
 *
 * Function pointers are left untouched. Internal helper of g_layer_vtable() and
 * Destroy.
 *
 * @param[in,out] self  Layer to reset; must be non-NULL (asserted).
 */
static void _unsafe_reset(g_layer_t *self) {
    assert(self != NULL);
    // variables
    self->page        = NULL;
    self->l_id        = -1;
    self->neurons.ptr = NULL;
    self->neurons.len = 0;

    // intrinsic
    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Fill one weight row with He-uniform samples.
 *
 * Samples are uniform in [-sqrt(6/fan_in), +sqrt(6/fan_in)] and the last
 * element (bias) is set to @p bias.
 *
 * @param[out] weights  Weight row with room for fan_in + 1 floats.
 * @param[in]  fan_in  Number of inputs per neuron (must be > 0).
 * @param[in]  bias  Bias value written to weights[fan_in].
 */
static void _he_uniform_init(float *weights, int fan_in, float bias) {
    const float std_dev = sqrtf(6.0f / fan_in);

    for (int i = 0; i < fan_in; ++i) {
        weights[i] = g_random_range(-std_dev, std_dev);
    }

    weights[fan_in] = bias;
}

/**
 * @brief Fill one weight row with Xavier/Glorot-uniform samples.
 *
 * Samples are uniform in [-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out))]
 * and the last element (bias) is set to @p bias.
 *
 * @param[out] weights  Weight row with room for fan_in + 1 floats.
 * @param[in]  fan_in  Number of inputs per neuron.
 * @param[in]  fan_out  Number of neurons in the layer.
 * @param[in]  bias  Bias value written to weights[fan_in].
 */
static void _xavier_uniform_init(float *weights, int fan_in, int fan_out, float bias) {
    const float std_dev = sqrtf(6.0f / (fan_in + fan_out));

    for (int i = 0; i < fan_in; ++i) {
        weights[i] = g_random_range(-std_dev, std_dev);
    }

    weights[fan_in] = bias;
}

/**
 * @brief Check whether a layer is at a sample boundary.
 *
 * @param[in] self  Layer to test; may be NULL.
 * @return true if the layer is safe and all step-order flags are clear.
 */
static bool _layer_update_safe(const g_layer_t *self) {
    bool rvalue = (self != NULL) && self->_is_safe && (self->page != NULL);

    if (rvalue) {
        rvalue = !self->_fwd_done && !self->_err_done && !self->_adj_done;
    }

    return rvalue;
}

/**
 * @brief Return this layer's expected weight count.
 *
 * @param[in] self  Layer to inspect; may be NULL.
 * @return @c w.row * w.col, or 0 if the layer or weight dimensions are invalid.
 */
static int _layer_weights_count(const g_layer_t *self) {
    int rvalue = 0;

    if ((self != NULL) && self->_is_safe && (self->page != NULL) && //
        (self->page->w.ptr != NULL) && (self->page->w.row > 0) &&   //
        (self->page->w.col > 0)) {
        const int row = self->page->w.row;
        const int col = self->page->w.col;

        if (row <= (INT_MAX / col)) {
            rvalue = row * col;
        }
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
 * @brief Create the neurons of @p page's layer and bind the layer to it.
 *
 * Validates the page (g_layer_page_check), releases any previous safe
 * configuration (re-Create), allocates the neuron array, links every neuron
 * before creating any (so Destroy is safe on partial failure), then creates
 * each neuron and shallow-copies the page pointer. On failure the layer is
 * destroyed and left unsafe.
 *
 * @param[in,out] self  Bound layer object (see g_layer_vtable).
 * @param[in]     page  Page to bind to; @c page->l_id must equal @p l_id.
 * @param[in]     l_id  Layer index.
 * @return true on success; false if @p self is NULL or validation or allocation
 *         fails.
 */
static bool Create(struct g_layer_t *self, g_page_t *page, int l_id) {
    bool   rvalue       = self != NULL;
    float *velocity_ptr = NULL;
    int    velocity_row = 0;
    int    velocity_col = 0;

    if (rvalue) {
        rvalue = g_layer_page_check(page, l_id);

        const int P = rvalue ? page->y.len : 0;

        if (rvalue && self->_is_safe) {
            self->Destroy(self); // re-Create: free previous config
        }

        if (rvalue) {
            // allocate momentum buffer (same shape as w)
            velocity_ptr = calloc(page->w.row * page->w.col, sizeof(float));
            velocity_row = page->w.row;
            velocity_col = page->w.col;
            rvalue       = velocity_ptr != NULL;
        }

        if (rvalue) {
            self->neurons.ptr = calloc(P, sizeof(g_neuron_t));
            self->neurons.len = P;

            rvalue = self->neurons.ptr != NULL;
        }

        if (rvalue) {
            // Link every neuron first, so Destroy is safe on any failure below
            for (int j = 0; j < P; ++j) {
                g_neuron_vtable(&self->neurons.ptr[j]);
            }
        }

        if (rvalue) {
            for (int j = 0; j < P; ++j) {
                g_neuron_t *neuron = &self->neurons.ptr[j];

                rvalue = neuron->Create(neuron, page, j);

                if (!rvalue) {
                    break; // exit loop if neuron creation fails
                }
            }
        }

        self->_is_safe = rvalue;

        if (rvalue) {
            self->page               = page; // "shallow copy"
            self->l_id               = l_id;
            self->page->velocity.ptr = velocity_ptr;
            self->page->velocity.row = velocity_row;
            self->page->velocity.col = velocity_col;
        } else {
            free(velocity_ptr);
            self->Destroy(self);
        }
    }

    return rvalue;
}

/**
 * @brief Destroy a layer's neurons and free its neuron array.
 *
 * Page buffers are caller-owned and are never freed here. Safe on partially
 * created layers (unlinked neurons are skipped) and idempotent after a
 * successful Destroy.
 *
 * @param[in,out] self  Layer to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_layer_t *self) {
    if (self != NULL) {
        if (self->page != NULL && self->page->velocity.ptr != NULL) {
            free(self->page->velocity.ptr);
            self->page->velocity.ptr = NULL;
            self->page->velocity.row = 0;
            self->page->velocity.col = 0;
        }

        if (self->neurons.ptr != NULL) {
            const int P = self->neurons.len;

            for (int j = 0; j < P; ++j) {
                g_neuron_t *neuron = &self->neurons.ptr[j];

                if (neuron->Destroy != NULL) {
                    neuron->Destroy(neuron);
                }
            }

            free(self->neurons.ptr);
        }

        _unsafe_reset(self);
    }
}

/**
 * @brief Randomize all weight rows of this layer.
 *
 * He-uniform init for RELU/LEAKY_RELU/PRELU/SWISH/ELU/GELU/HARD_SWISH,
 * Xavier-uniform for LINEAR/TANH/SOFTPLUS/SIGMOID/SOFTMAX (defensive Xavier
 * for any other type, unreachable after Create validation). Each row's last
 * element (bias) is set to @p bias. Samples come from the global generator;
 * see g_mlp Init_Weights_Seeded for reproducible seeding.
 *
 * @param[in,out] self  Layer to initialize.
 * @param[in]     bias  Bias value for every neuron.
 *
 * @note No-op unless the layer is safe. Rows that resolve to NULL (page mutated
 *       after Create) are skipped.
 */
static void Init_Weights(struct g_layer_t *self, float bias) {
    if ((self != NULL) && self->_is_safe) {
        const int fan_in  = self->page->x.len;
        const int fan_out = self->page->y.len;

        const g_act_func_type_t af_type = self->page->af_type;

        switch (af_type) {
            case RELU:
            case LEAKY_RELU:
            case PRELU:
            case SWISH:
            case ELU:
            case GELU:
            case HARD_SWISH: {
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        _he_uniform_init(Wj, fan_in, bias);
                    }
                }
            } break;

            case LINEAR:
            case TANH:
            case SOFTPLUS:
            case SIGMOID:
            case SOFTMAX: {
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        _xavier_uniform_init(Wj, fan_in, fan_out, bias);
                    }
                }
            } break;

            default: {
                // Unreachable after Create validation (unknown af_type is
                // rejected); Xavier is the safe defensive fallback.
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        _xavier_uniform_init(Wj, fan_in, fan_out, bias);
                    }
                }
            } break;
        }

        // zero momentum buffer after re-initializing weights
        if (self->page->velocity.ptr != NULL) {
            const int v_len = self->page->velocity.row * self->page->velocity.col;
            for (int v = 0; v < v_len; ++v) {
                self->page->velocity.ptr[v] = 0.0f;
            }
        }
    }
}

/**
 * @brief Run this layer's forward pass (all Z, then all Y).
 *
 * For SOFTMAX pages the scratch values sum-exp (@c af_args.ptr[0]) and max-z
 * (@c af_args.ptr[1]) are computed between the Z and Y phases. On completion
 * sets @c _fwd_done and clears @c _err_done/@c _adj_done.
 *
 * @param[in,out] self  Layer to evaluate.
 *
 * @note No-op unless safe; also no-op for empty layers, NULL z/y buffers, or a
 *       SOFTMAX page whose scratch is missing/short. Always resets the
 *       step-order state for a new sample.
 */
static void Step_Forward(struct g_layer_t *self) {
    if ((self != NULL) && self->_is_safe) {
        const int P = self->neurons.len;

        if ((P <= 0) || (self->page->z.ptr == NULL) || (self->page->y.ptr == NULL)) {
            return;
        }

        if (self->page->af_type == SOFTMAX) {
            // Scratch contract ([0]=sum_exp, [1]=Z_max); re-check in case the
            // page was mutated after Create (Create already validates this).
            if ((self->page->af_args.ptr == NULL) || (self->page->af_args.len < 2)) {
                return;
            }
        }

        g_neuron_t *neuron = self->neurons.ptr;

        for (int j = 0; j < P; ++j) {
            neuron[j].Step_Forward_Z(&neuron[j]);
        }

        if (self->page->af_type == SOFTMAX) {
            const float *Z = self->page->z.ptr;

            float Z_max = Z[0];
            for (int j = 1; j < P; ++j) {
                if (Z[j] > Z_max)
                    Z_max = Z[j];
            }

            float sum_exp = expf(Z[0] - Z_max);
            for (int j = 1; j < P; ++j) {
                sum_exp += expf(Z[j] - Z_max);
            }

            self->page->af_args.ptr[0] = sum_exp;
            self->page->af_args.ptr[1] = Z_max;
            // Keep the caller's len: only ptr[0]/ptr[1] are layer scratch.
        }

        for (int j = 0; j < P; ++j) {
            neuron[j].Step_Forward_Y(&neuron[j]);
        }

        self->_fwd_done = true;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Propagate dE/dy from @p next back into this layer.
 *
 * Computes dE/dy_self[j] = sum_i dE/dz_next[i] * W_next[i][j], where
 * dE/dz_next[i] = de_dy_next[i] * dy_dz_next[i] for elementwise activations.
 * For a SOFTMAX next layer the exact Jacobian-vector product dE/dz[j] =
 * y[j]*(de_dy[j] - sum_k de_dy[k]*y[k]) is used instead. Sets @c _err_done on
 * success.
 *
 * @param[in,out] self  Layer receiving the propagated error.
 * @param[in]     next  Successor layer; must differ from @p self.
 *
 * @note No-op unless both layers are safe and forwarded (@c _fwd_done), or
 *       their error buffers are NULL. Weight rows resolving to NULL contribute 0.
 */
static void Step_Errors(struct g_layer_t *self, struct g_layer_t *next) {
    if ((self != NULL) && self->_is_safe) {
        if ((self != next) && (next != NULL) && next->_is_safe && self->_fwd_done && next->_fwd_done) {
            const int P0 = self->page->de_dy.len;
            const int P1 = next->page->de_dy.len;

            float *dE_dy_k0 = self->page->de_dy.ptr;
            float *dE_dy_k1 = next->page->de_dy.ptr;
            float *dy_dz_k1 = next->page->dy_dz.ptr;

            if ((dE_dy_k0 == NULL) || (dE_dy_k1 == NULL) || (dy_dz_k1 == NULL)) {
                return;
            }

            const bool is_softmax = next->page->af_type == SOFTMAX;

            // Exact softmax Jacobian-vector product needs sum_i(dE/dy_i * y_i);
            // the scalar dy_dz only stores the diagonal term y*(1-y).
            float softmax_sum = 0.0f;

            if (is_softmax) {
                if (next->page->y.ptr == NULL) {
                    return;
                }

                for (int i = 0; i < P1; ++i) {
                    softmax_sum += dE_dy_k1[i] * next->page->y.ptr[i];
                }
            }

            for (int j = 0; j < P0; ++j) {
                dE_dy_k0[j] = 0.0f;

                for (int i = 0; i < P1; ++i) {
                    float *Wi = f_matrix_row(&next->page->w, i);

                    if (Wi == NULL) {
                        continue;
                    }

                    const float dE_dz_i = is_softmax ? (next->page->y.ptr[i] * (dE_dy_k1[i] - softmax_sum)) : (dE_dy_k1[i] * dy_dz_k1[i]);

                    dE_dy_k0[j] += dE_dz_i * Wi[j];
                }
            }

            self->_err_done = true;
        }
    }
}

/**
 * @brief Adapt this layer's learning rate from its gradient magnitude.
 *
 * Computes the mean squared gradient (mean of de_dy^2 -- a heuristic, not the
 * network loss), decreases @c lr by 0.0001 if it dropped since the previous
 * sample or increases it by 0.0005 otherwise, clamps it to [0.0001, 0.1],
 * stores the new mean in @c page->mse, and sets @c _adj_done.
 *
 * @param[in,out] self  Layer to adjust.
 *
 * @note No-op unless safe and @c _err_done (see Step_Errors).
 */
static void Step_Adjust(struct g_layer_t *self) {
    if ((self != NULL) && self->_is_safe && self->_err_done) {
        const int P = self->page->de_dy.len;

        if ((P <= 0) || (self->page->de_dy.ptr == NULL)) {
            return;
        }

        // NOTE: page->mse here is the mean squared *gradient* (de_dy) of this
        // layer, used as a learning-rate heuristic -- not the network loss.
        float grad_sq_mean = 0.0f;
        for (int j = 0; j < P; ++j) {
            float de_dy = self->page->de_dy.ptr[j];
            grad_sq_mean += de_dy * de_dy;
        }
        grad_sq_mean /= P;

        // adjust learning rate
        self->page->lr += (self->page->mse > grad_sq_mean) ? -0.0001f : +0.0005f;

        // bound learning rate
        self->page->lr = fmaxf(0.0001f, fminf(0.1f, self->page->lr));

        // update mean squared gradient
        self->page->mse = grad_sq_mean;

        self->_adj_done = true;
    }
}

/**
 * @brief Apply this layer's SGD weight update for the current sample.
 *
 * Per neuron: W[j][i] -= lr * dE/dz[j] * x[i], and the bias (last column) -= lr
 * * dE/dz[j], with dE/dz[j] = de_dy[j] * dy_dz[j] -- or the exact softmax
 * Jacobian-vector product for SOFTMAX pages. For PRELU pages the slope beta[j]
 * is also updated (-= lr*dE/dz[j]*z[j]) when z[j] <= 0. Clears all step-order
 * flags on completion.
 *
 * @param[in,out] self  Layer to update.
 *
 * @note No-op unless safe and @c _adj_done; neurons whose weight row resolves
 *       to NULL are skipped.
 */
static void Step_Backward(struct g_layer_t *self) {
    if ((self != NULL) && self->_is_safe && self->_adj_done) {
        float *dE_dy = self->page->de_dy.ptr;
        float *dy_dz = self->page->dy_dz.ptr;

        if ((dE_dy == NULL) || (dy_dz == NULL) || (self->page->x.ptr == NULL)) {
            return;
        }

        const int   P  = self->page->y.len; // number of neurons
        const int   N  = self->page->x.len; // number of inputs (all neurons)
        const float lr = self->page->lr;    // learning rate

        const bool is_softmax = self->page->af_type == SOFTMAX;

        // Exact softmax Jacobian-vector product (see Step_Errors)
        float softmax_sum = 0.0f;

        if (is_softmax) {
            if (self->page->y.ptr == NULL) {
                return;
            }

            for (int j = 0; j < P; ++j) {
                softmax_sum += dE_dy[j] * self->page->y.ptr[j];
            }
        }

        for (int j = 0; j < P; ++j) {
            const float dE_dz_j = is_softmax ? (self->page->y.ptr[j] * (dE_dy[j] - softmax_sum)) : (dE_dy[j] * dy_dz[j]);

            float *Xj = &self->page->x.ptr[0];
            float *Wj = f_matrix_row(&self->page->w, j);
            float *Vj = f_matrix_row(&self->page->velocity, j);

            if (Wj == NULL || Vj == NULL) {
                continue;
            }

            for (int i = 0; i < N; ++i) {
                Vj[i] = self->page->momentum * Vj[i] + lr * dE_dz_j * Xj[i];
                Wj[i] -= Vj[i];
            }

            Vj[N] = self->page->momentum * Vj[N] + lr * dE_dz_j;
            Wj[N] -= Vj[N];

            // PReLU: learn the per-neuron slope beta_j (gradient:
            // dE_dz_j * z_j for z_j <= 0)
            if ((self->page->af_type == PRELU) && (self->page->af_args.ptr != NULL) && (j < self->page->af_args.len) &&
                (self->page->z.ptr != NULL)) {
                const float z_j = self->page->z.ptr[j];

                if (z_j <= 0.0f) {
                    self->page->af_args.ptr[j] -= lr * dE_dz_j * z_j;
                }
            }
        }

        self->_fwd_done = false;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Bind a layer object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported. Clears @c page, sets @c l_id to -1,
 * empties @c neurons and clears @c _is_safe and the step-order flags.
 *
 * @param[in,out] self  Layer object to link. NULL is tolerated (no-op).
 */
void g_layer_vtable(g_layer_t *self) {
    if (self != NULL) {
        // variables & intrinsic
        _unsafe_reset(self);

        // functions
        self->Create        = Create;
        self->Destroy       = Destroy;
        self->Init_Weights  = Init_Weights;
        self->Step_Forward  = Step_Forward;
        self->Step_Errors   = Step_Errors;
        self->Step_Adjust   = Step_Adjust;
        self->Step_Backward = Step_Backward;
    }
}

/**
 * @brief Validate a page against every layer invariant.
 *
 * Checks (a snapshot at Create time; buffers must not be resized or re-aliased
 * afterwards): @p page and its @c x/@c w/@c z/@c y/@c dy_dz/ @c de_dy buffers
 * are non-NULL; @c page->l_id == @p l_id; no aliasing among @c x, @c z, @c y,
 * @c dy_dz, @c de_dy, @c af_args and any @c w row; @c x.len > 0; @c w.col ==
 * x.len + 1 (bias in the last column); @c w.row == z.len == y.len > 0; @c
 * dy_dz.len == z.len; @c de_dy.len == y.len; known activation type; finite,
 * non-negative @c lr and @c mse; finite @c momentum in [0, 1); and the
 * per-activation @c af_args requirements (LEAKY_RELU/ELU: len >= 1, PRELU:
 * len == y.len, SOFTMAX: len >= 2, always with a non-NULL pointer).
 *
 * @param[in] page  Page to validate.
 * @param[in] l_id  Expected layer index.
 * @return true if and only if every invariant holds.
 */
bool g_layer_page_check(const g_page_t *page, int l_id) {
    bool rvalue = page != NULL;

    if (rvalue) {
        rvalue = page->l_id == l_id;
        // forward propagation
        rvalue = rvalue && (page->x.ptr != NULL);
        rvalue = rvalue && (page->w.ptr != NULL);
        rvalue = rvalue && (page->z.ptr != NULL);
        rvalue = rvalue && (page->y.ptr != NULL);

        // backward propagation
        rvalue = rvalue && (page->dy_dz.ptr != NULL);
        rvalue = rvalue && (page->de_dy.ptr != NULL);

        if (rvalue) {
            // forward propagation
            rvalue = rvalue && (page->x.ptr != page->z.ptr);
            rvalue = rvalue && (page->x.ptr != page->y.ptr);
            rvalue = rvalue && (page->z.ptr != page->y.ptr);

            // backward propagation
            rvalue = rvalue && (page->dy_dz.ptr != page->de_dy.ptr);

            rvalue = rvalue && (page->dy_dz.ptr != page->x.ptr);
            rvalue = rvalue && (page->dy_dz.ptr != page->z.ptr);
            rvalue = rvalue && (page->dy_dz.ptr != page->y.ptr);

            rvalue = rvalue && (page->de_dy.ptr != page->x.ptr);
            rvalue = rvalue && (page->de_dy.ptr != page->z.ptr);
            rvalue = rvalue && (page->de_dy.ptr != page->y.ptr);
        }

        if (rvalue) {
            const int P = page->w.row;

            for (int j = 0; j < P; ++j) {
                float *page__w_ptr = f_matrix_row(&page->w, j);

                rvalue = page__w_ptr != NULL;

                if (!rvalue) {
                    break; // exit loop if null pointer
                }

                // forward propagation
                rvalue = rvalue && (page__w_ptr != page->x.ptr);
                rvalue = rvalue && (page__w_ptr != page->z.ptr);
                rvalue = rvalue && (page__w_ptr != page->y.ptr);

                // backward propagation
                rvalue = rvalue && (page__w_ptr != page->dy_dz.ptr);
                rvalue = rvalue && (page__w_ptr != page->de_dy.ptr);

                // activation args (softmax scratch must not alias weights)
                rvalue = rvalue && (page__w_ptr != page->af_args.ptr);

                if (!rvalue) {
                    break; // exit loop if weights are invalid
                }
            }
        }

        if (rvalue) {
            // forward propagation
            rvalue = page->x.len > 0;
            rvalue = rvalue && (page->w.col == page->x.len + 1);
            rvalue = rvalue && (page->w.row == page->z.len);
            rvalue = rvalue && (page->w.row == page->y.len);

            // backward propagation
            rvalue = rvalue && (page->dy_dz.len == page->z.len);
            rvalue = rvalue && (page->de_dy.len == page->y.len);

            // momentum buffer (optional; if present, must match w shape)
            if (page->velocity.ptr != NULL) {
                rvalue = rvalue && (page->velocity.row == page->w.row);
                rvalue = rvalue && (page->velocity.col == page->w.col);
            }
        }

        if (rvalue) {
            // activation must be known (UNKNOWN/out-of-range is rejected),
            // at least one neuron, and learning-rate state must be sane
            rvalue = (page->af_type >= LINEAR) && (page->af_type <= SOFTMAX);
            rvalue = rvalue && (page->w.row > 0);
            rvalue = rvalue && (page->z.len > 0);
            rvalue = rvalue && (page->y.len > 0);
            rvalue = rvalue && isfinite(page->lr) && (page->lr >= 0.0f);
            rvalue = rvalue && isfinite(page->mse) && (page->mse >= 0.0f);
            rvalue = rvalue && isfinite(page->momentum) && (page->momentum >= 0.0f) && (page->momentum < 1.0f);
        }

        if (rvalue) {
            // per-activation af_args requirements (incl. softmax scratch)
            switch (page->af_type) {
                case LEAKY_RELU:
                case ELU: {
                    rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 1);
                } break;

                case PRELU: {
                    rvalue = (page->af_args.ptr != NULL) && (page->af_args.len == page->y.len);
                } break;

                case SOFTMAX: {
                    rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 2);
                } break;

                default: {
                    rvalue = true;
                } break;
            }
        }

        if (rvalue && (page->af_args.ptr != NULL)) {
            // af_args (sandbox/scratch) must not alias any other page buffer
            rvalue = rvalue && (page->af_args.ptr != page->x.ptr);
            rvalue = rvalue && (page->af_args.ptr != page->z.ptr);
            rvalue = rvalue && (page->af_args.ptr != page->y.ptr);
            rvalue = rvalue && (page->af_args.ptr != page->dy_dz.ptr);
            rvalue = rvalue && (page->af_args.ptr != page->de_dy.ptr);
        }
    }

    return rvalue;
}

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
bool g_layer_get_weights(const g_layer_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe;

    if (rvalue) {
        const int expected = _layer_weights_count(self);

        rvalue = (expected > 0) && (count == expected);

        if (rvalue) {
            memcpy(dst, self->page->w.ptr, (size_t)count * sizeof(float));
        }
    }

    return rvalue;
}

/**
 * @brief Replace this layer's weights in place.
 *
 * Hot weight update: accepted only at a sample boundary (all step-order flags
 * clear). Validates @p src (non-NULL, exact count, all finite values) before
 * copying into @c page->w. On success clears the momentum velocity buffer.
 * On failure no weights are modified.
 *
 * @param[in,out] self   Layer to update.
 * @param[in]     src    Source weights (same layout as g_layer_get_weights).
 * @param[in]     count  Source length in floats; must equal w.row * w.col.
 * @return true on success; false on invalid arguments, unsafe point, size
 *         mismatch or non-finite source values.
 */
bool g_layer_set_weights(g_layer_t *self, const float *src, int count) {
    bool rvalue = _layer_update_safe(self) && (src != NULL);

    if (rvalue) {
        const int expected = _layer_weights_count(self);

        rvalue = (expected > 0) && (count == expected) && _all_finite(src, count);
    }

    if (rvalue) {
        memcpy(self->page->w.ptr, src, (size_t)count * sizeof(float));

        float *velocity = self->page->velocity.ptr;

        if (velocity != NULL) {
            const int v_len = self->page->velocity.row * self->page->velocity.col;

            for (int i = 0; i < v_len; ++i) {
                velocity[i] = 0.0f;
            }
        }
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// End of File
