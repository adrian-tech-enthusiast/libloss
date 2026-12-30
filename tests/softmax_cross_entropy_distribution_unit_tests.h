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
 * @file softmax_cross_entropy_distribution_unit_tests.h
 * @brief The tests of the softmax cross-entropy against a probability for each class.
 */

#ifndef SOFTMAX_CROSS_ENTROPY_DISTRIBUTION_UNIT_TESTS_H
#define SOFTMAX_CROSS_ENTROPY_DISTRIBUTION_UNIT_TESTS_H

/**
 * Test the softmax cross-entropy against a probability for each class and its derivative, in the
 * three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_softmax_cross_entropy_distribution_unit_tests(void);

#endif // SOFTMAX_CROSS_ENTROPY_DISTRIBUTION_UNIT_TESTS_H
