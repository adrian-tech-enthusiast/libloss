/**
 * @file test_precision.c
 * @brief How exact a long double is on the machine that runs the tests.
 */

#include <float.h>
#include <stddef.h>
#include <stdlib.h>
#include "test_precision.h"

/** {@inheritdoc} */
double long_double_epsilon(void) {
  // With a 1 that stands here, the compiler would work out the sum itself.
  long double one = strtold("1", NULL);
  long double next = one + LDBL_EPSILON;
  return (next == one) ? DBL_EPSILON : (double)LDBL_EPSILON;
}
