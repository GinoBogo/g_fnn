# `g_random` — random number helper

## What it is
`g_random` is a small random-number helper used by the library.

It provides:
- a way to set the random seed (`g_random_seed`)
- a way to get the next random 32-bit number (`g_random_next`)
- a way to get a random float in a range (`g_random_range`)

## What it is for
Use `g_random` when you need repeatable random values, especially for weight initialization.

For example, seeding with the same number gives the same random sequence again.
This is useful for tests and reproducible experiments.

## Main functions
- `g_random_seed(seed)`: starts (seeds) the global random generator.
  - `0` is allowed.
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
- This random generator uses **global state** (shared process-wide).
- It is **not thread-safe**. Use one generator per thread (thread-local state)
  or serialize calls with a mutex.
- Use the same seed when you want the same results.
- `Init_Weights_Seeded(...)` also uses seeding for reproducible network initialization (usually the easier option for full networks).
- The generator is a standard `xoshiro256**` (64-bit state) seeded with
  `splitmix64`; `g_random_next()` returns the upper 32 bits.
