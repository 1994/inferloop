// Included ahead of every kernel source when MSVC is the host compiler.
//
// The Windows C library spells INFINITY as an overflowing product. `nvcc` warns about it in device
// code, and the kernels build with warnings as errors.
#pragma once

#define _USE_MATH_DEFINES
#include <math.h>
#undef INFINITY
#define INFINITY (__builtin_huge_valf())
