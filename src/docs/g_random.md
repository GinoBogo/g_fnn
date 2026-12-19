# `g_random` — random number helper

## What it is
`g_random` is a small random-number helper used by the library.

It provides:
- `g_random_seed(seed)`: set the random seed
- `g_random_next()`: get the next 32-bit random value
- `g_random_range(min, max)`: get a random float in `[min, max)`

## What it is for
Use `g_random` when you need repeatable random values (for example, weight initialization).

The same seed gives the same random sequence.

## Main functions
- `g_random_seed(seed)`: seeds the global generator (`0` is allowed).
- `g_random_next()`: returns the next random 32-bit unsigned integer.
- `g_random_range(min, max)`: returns a random float in `[min, max)`.

## Small example
```c
#include "g_random.h"
#include <stdio.h>

int main(void) {
    g_random_seed(1234u);

    uint32_t n = g_random_next();
    float r = g_random_range(-1.0f, 1.0f);

    printf("%u %f\n", (unsigned)n, r);
    return 0;
}
```

## Common mistakes / tips
- The generator uses global state (shared process-wide).
- It is not thread-safe. Use separate state per thread or protect calls with a mutex.
- Use the same seed when you want the same results.
- `Init_Weights_Seeded(...)` is the easy way to get repeatable network initialization.
- Implementation note: `xoshiro256**` (64-bit state) seeded with `splitmix64`; `g_random_next()` returns the upper 32 bits.
