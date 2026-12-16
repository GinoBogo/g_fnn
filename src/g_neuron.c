// -----------------------------------------------------------------------------
// @file g_neuron.c
//
// @date December, 2024
//
// @author Gino Francesco Bogo
// -----------------------------------------------------------------------------

#include "g_neuron.h"

#include <assert.h> // assert
#include <math.h>   // expf, tanhf
#include <stdlib.h> // NULL

// -----------------------------------------------------------------------------

static void __af_linear(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = *Z;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = 1.0f;
}

static void __af_tanh(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = tanhf(*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = 1.0f - ((*Y) * (*Y));
}

static void __af_relu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = *Z > 0.0f ? *Z : 0.0f;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : 0.0f;
}

static void __af_leaky_relu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float alpha = page->af_args.ptr[0];

    *Y = *Z > 0.0f ? *Z : alpha * (*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : alpha;
}

static void __af_prelu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float beta = page->af_args.ptr[n_id];

    *Y = *Z > 0.0f ? *Z : beta * (*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : beta;
}

static void __af_swish(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float sigma = 1.0f / (1.0f + expf(-(*Z)));

    *Y = (*Z) * sigma;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = (*Y) + sigma * (1.0f - (*Y));
}

static void __af_elu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float alpha = page->af_args.ptr[0];

    *Y = *Z > 0.0f ? *Z : alpha * (expf(*Z) - 1.0f);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : (*Y) + alpha;
}

static void __af_softplus(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    // Numerically stable form: expf() is only evaluated on non-positive
    // arguments, so large |Z| cannot overflow to inf/NaN.
    if (*Z >= 0.0f) {
        const float e = expf(-(*Z));

        *Y     = (*Z) + log1pf(e);
        *dY_dZ = 1.0f / (1.0f + e);
    } else {
        const float e = expf(*Z);

        *Y     = log1pf(e);
        *dY_dZ = e / (1.0f + e);
    }
}

static void __af_sigmoid(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = 1.0f / (1.0f + expf(-(*Z)));

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = (*Y) * (1.0f - (*Y));
}

static void __af_softmax(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float sum_exp = page->af_args.ptr[0];
    const float Z_max   = page->af_args.ptr[1];

    *Y = expf(*Z - Z_max) / sum_exp;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    // NOTE: diagonal term only. The exact softmax Jacobian-vector product
    // is applied in g_layer Step_Errors/Step_Backward, which bypass this.
    *dY_dZ = (*Y) * (1.0f - (*Y));
}

static void __unsafe_reset(g_neuron_t *self) {
    assert(self != NULL);
    // variables
    self->page = NULL;
    self->n_id = -1;

    // intrinsic
    self->_is_safe = false;
}

static g_act_func_call_t __af_resolve(g_page_t *page) {
    g_act_func_call_t rvalue = NULL;

    if (page != NULL) {
        switch (page->af_type) {
            case LINEAR: {
                rvalue = __af_linear;
            } break;

            case TANH: {
                rvalue = __af_tanh;
            } break;

            case RELU: {
                rvalue = __af_relu;
            } break;

            case LEAKY_RELU: {
                rvalue = __af_leaky_relu;
            } break;

            case PRELU: {
                rvalue = __af_prelu;
            } break;

            case SWISH: {
                rvalue = __af_swish;
            } break;

            case ELU: {
                rvalue = __af_elu;
            } break;

            case SOFTPLUS: {
                rvalue = __af_softplus;
            } break;

            case SIGMOID: {
                rvalue = __af_sigmoid;
            } break;

            case SOFTMAX: {
                rvalue = __af_softmax;
            } break;

            default: { // UNKNOWN or out of range: no silent fallback
                rvalue = NULL;
            } break;
        }
    }

    return rvalue;
}

static bool __af_args_check(g_page_t *page) {
    bool rvalue = page != NULL;

    if (rvalue) {
        switch (page->af_type) {
            case LEAKY_RELU:
            case ELU: {
                rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 1);
            } break;

            case PRELU: {
                rvalue = (page->af_args.ptr != NULL) && (page->af_args.len == page->y.len);
            } break;

            case SOFTMAX: {
                // [0] and [1] are layer-owned scratch (sum_exp, Z_max)
                rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 2);
            } break;

            default: {
                rvalue = true;
            } break;
        }
    }

    return rvalue;
}

static bool Create(struct g_neuron_t *self, g_page_t *page, int n_id) {
    bool rvalue = false;

    if (self != NULL) {
        rvalue = g_neuron_page_check(page, n_id);

        // Resolve and validate BEFORE mutating the shared page, so a failed
        // Create never leaves a stale page->af_call behind.
        g_act_func_call_t expected = NULL;

        if (rvalue) {
            expected = __af_resolve(page);
            rvalue   = expected != NULL;
        }

        if (rvalue) {
            rvalue = __af_args_check(page);
        }

        if (rvalue && (page->af_call != NULL)) {
            rvalue = page->af_call == expected; // af_type changed after first Create?
        }

        if (rvalue && (page->af_call == NULL)) {
            page->af_call = expected;
        }

        self->_is_safe = rvalue;

        if (rvalue) {
            self->page = page; // "shallow copy"
            self->n_id = n_id;
        } else {
            self->Destroy(self);
        }
    }

    return rvalue;
}

static void Destroy(struct g_neuron_t *self) {
    if (self != NULL) {
        __unsafe_reset(self);
    }
}

static void Step_Forward_Z(struct g_neuron_t *self) {
    if ((self != NULL) && self->_is_safe) {
        g_page_t *page = self->page;
        const int j    = self->n_id;  // j-th neuron
        const int N    = page->x.len; // number of inputs

        float *Xj = page->x.ptr;
        float *Wj = f_matrix_row(&page->w, j);
        float *Z  = page->z.ptr;

        if ((Wj == NULL) || (Xj == NULL) || (Z == NULL)) {
            return; // page mutated after Create: skip this neuron safely
        }

        Z[j] = Wj[N]; // bias of j-th neuron

        for (int i = 0; i < N; ++i) {
            Z[j] += Wj[i] * Xj[i]; // i-th input of j-th neuron
        }
    }
}

static void Step_Forward_Y(struct g_neuron_t *self) {
    if ((self != NULL) && self->_is_safe) {
        g_page_t *page = self->page;
        const int j    = self->n_id; // j-th neuron

        if (page->af_call != NULL) {
            page->af_call(page, j);
        }
    }
}

void g_neuron_link(g_neuron_t *self) {
    if (self != NULL) {
        // variables & intrinsic
        __unsafe_reset(self);

        // functions
        self->Create         = Create;
        self->Destroy        = Destroy;
        self->Step_Forward_Z = Step_Forward_Z;
        self->Step_Forward_Y = Step_Forward_Y;
    }
}

bool g_neuron_page_check(g_page_t *page, int n_id) {
    bool rvalue = page != NULL;

    if (rvalue) {
        // prevent out-of-bounds access to Z (and then W, Y and dY_dZ)
        rvalue = rvalue && (n_id >= 0);
        rvalue = rvalue && (page->z.len > n_id);
        rvalue = rvalue && (page->y.len > n_id);
        rvalue = rvalue && (page->dy_dz.len > n_id);
        rvalue = rvalue && (page->x.ptr != NULL);
        rvalue = rvalue && (page->w.ptr != NULL);
        rvalue = rvalue && (page->z.ptr != NULL);
        rvalue = rvalue && (page->y.ptr != NULL);
        rvalue = rvalue && (page->dy_dz.ptr != NULL);
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// End of File
