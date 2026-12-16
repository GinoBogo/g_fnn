/**
 * @file g_random.c
 * @brief Implementation of the global pseudo-random generator declared in
 *        g_random.h.
 *
 * @date April, 2025
 *
 * @author Gino Francesco Bogo
 */

#include "g_random.h"

// Variant for 32-bit microcontrollers of the Xoshiro256+ algorithm
//
// Source: https://prng.di.unimi.it/

// -----------------------------------------------------------------------------
// SECTION: static helpers

static uint32_t _state[8] = {0xBAD5EED1, //
                             0x062081DE, //
                             0xEAD3D6C8, //
                             0x7F4A7C15, //
                             0x3D627E37, //
                             0xA5A5A5A5, //
                             0x12345678, //
                             0x87654321};

/**
 * @brief Rotate a 32-bit word left by @p k bits.
 *
 * @param[in] x  Value to rotate.
 * @param[in] k  Rotation amount; precondition 0 < k < 32.
 * @return (@c x << k) | (@c x >> (32 - k)).
 */
static inline uint32_t _rotate_left(uint32_t x, int k) {
    return (x << k) | (x >> (32 - k));
}

// splitmix32: expands a single seed into well-distributed 32-bit words.
// Unlike a bare xorshift, seed == 0 does not degenerate to zero.
/**
 * @brief Advance a splitmix32 state by one step and return a mixed word.
 *
 * Used by g_random_seed() to expand a single seed into well-distributed
 * generator state words.
 *
 * @param[in,out] state  Running seed state; advanced by the golden-ratio
 *                       increment 0x9E3779B9 on each call.
 * @return The next mixed 32-bit word.
 */
static uint32_t _splitmix32(uint32_t *state) {
    uint32_t z = (*state += 0x9E3779B9u);

    z = (z ^ (z >> 16)) * 0x21F0AAADu;
    z = (z ^ (z >> 15)) * 0x735A2D97u;

    return z ^ (z >> 15);
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Seed the global pseudo-random generator.
 *
 * Expands @p seed into the full generator state with splitmix32 and discards
 * the first 16 outputs so early values are well distributed. Seed 0 is valid
 * and does not produce a degenerate stream.
 *
 * @param[in] seed  Initial seed value.
 *
 * @note The generator state is process-wide global state, shared by all callers
 *       and not thread-safe.
 */
void g_random_seed(uint32_t seed) {
    uint32_t s        = seed;
    int      all_zero = 1;

    for (int i = 0; i < 8; i++) {
        _state[i] = _splitmix32(&s);

        if (_state[i] != 0u) {
            all_zero = 0;
        }
    }

    if (all_zero) {
        _state[0] = 0x9E3779B9u; // xoshiro state must not be all zero
    }

    // Discard the first few values to improve randomness
    for (int i = 0; i < 16; i++) {
        (void)g_random_next();
    }
}

/**
 * @brief Return the next pseudo-random 32-bit unsigned integer.
 *
 * Advances the global xoshiro256-variant state by one step.
 *
 * @return The next 32-bit pseudo-random value.
 *
 * @note Not thread-safe or reentrant (single global state).
 */
uint32_t g_random_next(void) {
    const uint32_t r = _rotate_left(_state[1] * 5, 7) * 9;
    const uint32_t t = _state[1] << 9;

    _state[2] ^= _state[0];
    _state[5] += _state[1]; // use ADD instead of XOR
    _state[1] ^= _state[2];
    _state[7] ^= _state[3];
    _state[3] += _state[4]; // use ADD instead of XOR
    _state[4] ^= _state[5];
    _state[0] ^= _state[6];
    _state[6] ^= _state[7];

    _state[6] ^= t;
    _state[2] = _rotate_left(_state[2], 11);

    return r;
}

/**
 * @brief Return a uniformly distributed float in [min, max).
 *
 * Uses the top 24 bits of the next generator output, which map exactly onto
 * float precision.
 *
 * @param[in] min  Lower bound (inclusive).
 * @param[in] max  Upper bound (exclusive).
 * @return A random value in [min, max); returns @p min if @p min >= @p max.
 */
float g_random_range(float min, float max) {
    if (min >= max)
        return min;

    // Top 24 bits map exactly onto float's mantissa: result is in [min, max).
    const float random = (float)(g_random_next() >> 8) * (1.0f / 16777216.0f);

    return min + (random * (max - min));
}

// -----------------------------------------------------------------------------
// End of File
