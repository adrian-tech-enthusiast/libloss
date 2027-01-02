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
 * @file main.c
 * @brief Run all unit tests of libloss.
 */

#include <stddef.h>
#include <test.h>
#include "array_call_unit_tests.h"
#include "binary_cross_entropy_unit_tests.h"
#include "log_loss_unit_tests.h"
#include "quadratic_unit_tests.h"
#include "softmax_cross_entropy_distribution_unit_tests.h"
#include "softmax_cross_entropy_unit_tests.h"
#include "squared_error_unit_tests.h"
#include "status_unit_tests.h"

/**
 * The groups of tests, in the order in which they run.
 */
static const struct unit_test_group groups[] = {
  {"the quadratic loss", run_quadratic_unit_tests, NULL},
  {"the squared errors of several predictions", run_squared_error_unit_tests, NULL},
  {"the binary cross-entropy", run_binary_cross_entropy_unit_tests, NULL},
  {"the softmax cross-entropy against one class", run_softmax_cross_entropy_unit_tests, NULL},
  {"the softmax cross-entropy against a probability for each class", run_softmax_cross_entropy_distribution_unit_tests, NULL},
  {"the log loss", run_log_loss_unit_tests, NULL},
  {"every loss of an array", run_array_call_unit_tests, NULL},
  {"the sentences for the statuses", run_status_unit_tests, NULL},
};

/**
 * Run every group.
 *
 * @return int
 *   EXIT_SUCCESS when all of them pass; otherwise EXIT_FAILURE.
 */
int main(void) {
  return unit_test_run_groups(groups, sizeof(groups) / sizeof(groups[0]));
}
