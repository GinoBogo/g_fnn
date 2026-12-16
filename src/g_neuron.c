/**
 * @file g_neuron.c
 * @brief Implementation of the neuron operations declared in g_neuron.h,
 *        including all activation functions.
 *
 * @date December, 2024
 *
 * @author Gino Francesco Bogo
 */

#include "g_neuron.h"

#include <assert.h> // assert
#include <math.h>   // expf, tanhf
#include <stdlib.h> // NULL

// -----------------------------------------------------------------------------

/**
 * @brief LINEAR activation: y = z.
 *
 * Identity activation, mainly for input passthrough layers.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 1.
 */
static void __af_linear(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = *Z;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = 1.0f;
}

/**
 * @brief TANH activation: y = tanh(z).
 *
 * Bounded hyperbolic tangent.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 1 - y*y.
 */
static void __af_tanh(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = tanhf(*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = 1.0f - ((*Y) * (*Y));
}

/**
 * @brief RELU activation: y = z > 0 ? z : 0.
 *
 * Rectified linear unit.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : 0 (0 at z == 0).
 */
static void __af_relu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = *Z > 0.0f ? *Z : 0.0f;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : 0.0f;
}

/**
 * @brief LEAKY_RELU activation: y = z > 0 ? z : alpha*z.
 *
 * Slope alpha is read from @c page->af_args.ptr[0] (required by Create).
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : alpha.
 */
static void __af_leaky_relu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float alpha = page->af_args.ptr[0];

    *Y = *Z > 0.0f ? *Z : alpha * (*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : alpha;
}

/**
 * @brief PRELU activation: y = z > 0 ? z : beta*z.
 *
 * Per-neuron slope beta = @c page->af_args.ptr[n_id] (required by Create). Beta
 * is learned in g_layer Step_Backward for z <= 0.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : beta.
 */
static void __af_prelu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float beta = page->af_args.ptr[n_id];

    *Y = *Z > 0.0f ? *Z : beta * (*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : beta;
}

/**
 * @brief SWISH activation: y = z * sigma(z), sigma(z) = 1 / (1 + exp(-z)).
 *
 * Silu activation.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = y + sigma*(1 - y), equivalent to sigma + y*(1 -
 *       sigma).
 */
static void __af_swish(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float sigma = 1.0f / (1.0f + expf(-(*Z)));

    *Y = (*Z) * sigma;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = (*Y) + sigma * (1.0f - (*Y));
}

/**
 * @brief ELU activation: y = z > 0 ? z : alpha*(exp(z) - 1).
 *
 * Alpha is read from @c page->af_args.ptr[0] (required by Create).
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : y + alpha.
 */
static void __af_elu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float alpha = page->af_args.ptr[0];

    *Y = *Z > 0.0f ? *Z : alpha * (expf(*Z) - 1.0f);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : (*Y) + alpha;
}

/**
 * @brief SOFTPLUS activation: y = log(1 + exp(z)).
 *
 * Evaluated in the numerically stable branch form (expf only on non-positive
 * arguments) so large |z| cannot overflow to inf/NaN.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = sigmoid(z), computed stably per branch.
 */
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

/**
 * @brief GELU activation (tanh approximation): y = 0.5*z*(1 + tanh(u)).
 *
 * @c u = sqrt(2/pi)*(z + 0.044715*z^3). @p page->af_args is unused.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 0.5*(1 + tanh(u)) + 0.5*z*(1 - tanh(u)^2)*u'(z),
 *       with u'(z) = sqrt(2/pi)*(1 + 3*0.044715*z^2). Values with |z| >= 10
 *       short-circuit to the saturated limits (z, 1) and (0, 0): tanhf
 *       saturates exactly there, so the exact form would yield 0 * inf = NaN.
 */
static void __af_gelu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    const float z = *Z;

    if (z >= 10.0f) { // saturated: GELU(z) == z, derivative 1
        *Y     = z;
        *dY_dZ = 1.0f;
    } else if (z <= -10.0f) { // saturated: GELU(z) == 0, derivative 0
        *Y     = 0.0f;
        *dY_dZ = 0.0f;
    } else {
        const float u = 0.79788456f * z * (1.0f + 0.044715f * z * z);
        const float t = tanhf(u);

        *Y = 0.5f * z * (1.0f + t);

        const float du = 0.79788456f * (1.0f + 0.134145f * z * z);

        *dY_dZ = (0.5f * (1.0f + t)) + (0.5f * z * (1.0f - (t * t)) * du);
    }
}

/**
 * @brief HARD_SWISH activation: y = z*clamp(z + 3, 0, 6)/6.
 *
 * @p page->af_args is unused.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 0 for z <= -3, (2*z + 3)/6 for -3 < z < 3 and 1
 *       for z >= 3; at the two kinks the one-sided subgradient is selected.
 */
static void __af_hard_swish(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    const float z = *Z;
    const float r = z + 3.0f;

    if (r <= 0.0f) {
        *Y     = 0.0f;
        *dY_dZ = 0.0f;
    } else if (r >= 6.0f) {
        *Y     = z;
        *dY_dZ = 1.0f;
    } else {
        *Y     = z * r * (1.0f / 6.0f);
        *dY_dZ = (2.0f * z + 3.0f) * (1.0f / 6.0f);
    }
}

/**
 * @brief SIGMOID activation: y = 1 / (1 + exp(-z)).
 *
 * Logistic activation, output in (0, 1).
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = y*(1 - y).
 */
static void __af_sigmoid(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = 1.0f / (1.0f + expf(-(*Z)));

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = (*Y) * (1.0f - (*Y));
}

/**
 * @brief SOFTMAX activation: y = exp(z - Z_max) / sum_exp.
 *
 * @c sum_exp (@c af_args.ptr[0]) and @c Z_max (@c af_args.ptr[1]) are
 * layer-owned scratch values computed by g_layer Step_Forward between the Z and
 * Y phases; subtracting Z_max keeps expf arguments <= 0.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Only the diagonal term y*(1-y) is stored in @c dy_dz. The exact softmax
 *       Jacobian-vector product (off-diagonal terms included) is applied in
 *       g_layer Step_Errors/Step_Backward, which bypass @c dy_dz for SOFTMAX
 *       pages.
 */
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

/**
 * @brief Clear a neuron's data fields and safety flag.
 *
 * Function pointers are left untouched. Internal helper of g_neuron_link() and
 * Destroy.
 *
 * @param[in,out] self  Neuron to reset; must be non-NULL (asserted).
 */
static void __unsafe_reset(g_neuron_t *self) {
    assert(self != NULL);
    // variables
    self->page = NULL;
    self->n_id = -1;

    // intrinsic
    self->_is_safe = false;
}

/**
 * @brief Map a page's activation type to its implementation callback.
 *
 * @param[in] page  Page whose @c af_type is resolved.
 * @return The @c __af_* callback for @c page->af_type, or NULL for UNKNOWN /
 *         out-of-range activation types (no silent fallback).
 */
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

            case GELU: {
                rvalue = __af_gelu;
            } break;

            case HARD_SWISH: {
                rvalue = __af_hard_swish;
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

/**
 * @brief Check the @c af_args requirements of a page's activation.
 *
 * LEAKY_RELU/ELU need a non-NULL pointer with len >= 1, PRELU needs len ==
 * y.len, and SOFTMAX needs len >= 2 (layer-owned scratch). Other activations
 * impose no requirement.
 *
 * @param[in] page  Page to check.
 * @return true if the requirements hold (or none apply); false otherwise.
 */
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

/**
 * @brief Bind a neuron to neuron @p n_id of @p page.
 *
 * Validates the page (g_neuron_page_check), resolves the activation callback
 * and the @c af_args requirements, and only then installs @c page->af_call on
 * first creation; a callback that disagrees with the page's current @c af_type
 * is rejected. The page pointer is shallow-copied (caller keeps ownership). On
 * failure the neuron is reset via Destroy and @c _is_safe stays false.
 *
 * @param[in,out] self  Linked neuron object (see g_neuron_link).
 * @param[in]     page  Page to bind to.
 * @param[in]     n_id  Zero-based neuron index within @p page.
 * @return true on success; false if @p self is NULL or validation fails.
 */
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
            rvalue = page->af_call == expected; // stale: af_type changed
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

/**
 * @brief Reset a neuron after use.
 *
 * Frees nothing: the neuron owns no allocation (its page buffers are
 * caller-owned). Equivalent to clearing the data fields.
 *
 * @param[in,out] self  Neuron to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_neuron_t *self) {
    if (self != NULL) {
        __unsafe_reset(self);
    }
}

/**
 * @brief Compute this neuron's pre-activation z = W.x + b.
 *
 * The bias is the last column of the neuron's weight row (@c W[j][fan_in]);
 * inputs are @c page->x[0..fan_in).
 *
 * @param[in,out] self  Neuron to evaluate.
 *
 * @note No-op if the neuron is unsafe, or if the page was mutated after Create
 *       such that its weight row or buffers are NULL.
 */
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

/**
 * @brief Apply the activation for this neuron: compute y and dy/dz.
 *
 * Dispatches through @c page->af_call (set by Create).
 *
 * @param[in,out] self  Neuron to evaluate.
 *
 * @note No-op if the neuron is unsafe or @c page->af_call is NULL.
 */
static void Step_Forward_Y(struct g_neuron_t *self) {
    if ((self != NULL) && self->_is_safe) {
        g_page_t *page = self->page;
        const int j    = self->n_id; // j-th neuron

        if (page->af_call != NULL) {
            page->af_call(page, j);
        }
    }
}

/**
 * @brief Wire a neuron object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy).
 * Clears @c page, sets @c n_id to -1 and @c _is_safe to false.
 *
 * @param[in,out] self  Neuron object to link. NULL is tolerated (no-op).
 */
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

/**
 * @brief Validate that a page can host the neuron with index @p n_id.
 *
 * @param[in] page  Page to validate.
 * @param[in] n_id  Zero-based neuron index.
 * @return true if @p page is non-NULL, @p n_id is within the @c z, @c y and @c
 *         dy_dz lengths, and the @c x, @c w, @c z, @c y and @c dy_dz pointers
 *         are non-NULL; false otherwise.
 */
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
