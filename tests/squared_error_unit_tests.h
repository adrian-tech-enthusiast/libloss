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
 * @file squared_error_unit_tests.h
 * @brief The tests of the squared errors of several predictions.
 */

#ifndef SQUARED_ERROR_UNIT_TESTS_H
#define SQUARED_ERROR_UNIT_TESTS_H

/**
 * Compare half the sum and the mean of the squared errors, and their gradients, with known values.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_squared_error_unit_tests(void);

#endif // SQUARED_ERROR_UNIT_TESTS_H
