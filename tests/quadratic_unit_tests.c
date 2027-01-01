/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file quadratic_unit_tests.c
 * @brief The tests of the quadratic loss.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include "../include/loss.h"
#include "../include/loss_float.h"
#include "../include/loss_long_double.h"
#include "number_case.h"
#include "quadratic_unit_tests.h"

/**
 * The loss with its derivative, in the three precisions.
 */
static const struct number_loss quadratic = {"loss_quadratic", loss_quadratic, loss_quadraticf, loss_quadraticl, loss_quadratic_with_derivative, loss_quadratic_with_derivativef, loss_quadratic_with_derivativel};

/**
 * Predictions and right answers, with the loss and its derivative.
 */
static const struct number_case cases[] = {
  {2.0L, 3.0L, 0.5L, -1.0L, 2},
  {3.0L, 3.0L, 0.0L, 0.0L, 0},
  {4.0L, 1.0L, 4.5L, 3.0L, 2},
  {-1.5L, 2.5L, 8.0L, -4.0L, 2},
  {0.1L, 0.7L, 0.18L, -0.6L, 4},
  {INFINITY, 0.0L, INFINITY, INFINITY, 0},
  {-INFINITY, 0.0L, INFINITY, -INFINITY, 0},
  {0.0L, INFINITY, INFINITY, -INFINITY, 0},
  {INFINITY, INFINITY, NAN, NAN, 0},
  {NAN, 1.0L, NAN, NAN, 0},
  {1.0L, NAN, NAN, NAN, 0},
};

/** {@inheritdoc} */
int run_quadratic_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failure_count += check_number_case(&quadratic, &cases[i]);
  }
  failure_count += check_number_slope(&quadratic, 1.5, -0.5);
  failure_count += check_number_slope(&quadratic, -2.0, 0.25);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
