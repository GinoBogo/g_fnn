// -----------------------------------------------------------------------------
// @file g_layer.c
//
// @date December, 2024
//
// @author Gino Francesco Bogo
// -----------------------------------------------------------------------------

#include "g_layer.h"

#include <assert.h> // assert
#include <math.h>   // expf, fmaxf, fminf, sqrtf
#include <stdlib.h> // NULL, calloc, free

#include "g_random.h" // g_random_range

// -----------------------------------------------------------------------------

static void __unsafe_reset(g_layer_t *self) {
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

static void __he_uniform_init(float *weights, int fan_in, float bias) {
    const float std_dev = sqrtf(6.0f / fan_in);

    for (int i = 0; i < fan_in; ++i) {
        weights[i] = g_random_range(-std_dev, std_dev);
    }

    weights[fan_in] = bias;
}

static void __xavier_uniform_init(float *weights, int fan_in, int fan_out, float bias) {
    const float std_dev = sqrtf(6.0f / (fan_in + fan_out));

    for (int i = 0; i < fan_in; ++i) {
        weights[i] = g_random_range(-std_dev, std_dev);
    }

    weights[fan_in] = bias;
}

static bool Create(struct g_layer_t *self, g_page_t *page, int l_id) {
    bool rvalue = self != NULL;

    if (rvalue) {
        rvalue = g_layer_page_check(page, l_id);

        const int P = rvalue ? page->y.len : 0;

        if (rvalue && self->_is_safe) {
            self->Destroy(self); // re-Create: release the previous configuration
        }

        if (rvalue) {
            self->neurons.ptr = calloc(P, sizeof(g_neuron_t));
            self->neurons.len = P;

            rvalue = self->neurons.ptr != NULL;
        }

        if (rvalue) {
            // Link every neuron first, so Destroy is safe on any failure below
            for (int j = 0; j < P; ++j) {
                g_neuron_link(&self->neurons.ptr[j]);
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
            self->page = page; // "shallow copy"
            self->l_id = l_id;
        } else {
            self->Destroy(self);
        }
    }

    return rvalue;
}

static void Destroy(struct g_layer_t *self) {
    if (self != NULL) {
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

        __unsafe_reset(self);
    }
}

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
            case ELU: {
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        __he_uniform_init(Wj, fan_in, bias);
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
                        __xavier_uniform_init(Wj, fan_in, fan_out, bias);
                    }
                }
            } break;

            default: {
                // Unreachable after Create validation (unknown af_type is
                // rejected); Xavier is the safe defensive fallback.
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        __xavier_uniform_init(Wj, fan_in, fan_out, bias);
                    }
                }
            } break;
        }
    }
}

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
            self->page->af_args.len    = 2;
        }

        for (int j = 0; j < P; ++j) {
            neuron[j].Step_Forward_Y(&neuron[j]);
        }

        self->_fwd_done = true;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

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

            if (Wj == NULL) {
                continue;
            }

            for (int i = 0; i < N; ++i) {
                Wj[i] -= lr * dE_dz_j * Xj[i];
            }

            Wj[N] -= lr * dE_dz_j;

            // PReLU: learn the per-neuron slope beta_j (gradient: dE_dz_j * z_j for z_j <= 0)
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

void g_layer_link(g_layer_t *self) {
    if (self != NULL) {
        // variables & intrinsic
        __unsafe_reset(self);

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

bool g_layer_page_check(g_page_t *page, int l_id) {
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

// -----------------------------------------------------------------------------
// End of File
