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
 * @file log_loss_unit_tests.h
 * @brief The tests of the log loss.
 */

#ifndef LOG_LOSS_UNIT_TESTS_H
#define LOG_LOSS_UNIT_TESTS_H

/**
 * Compare the log loss of one prediction and the sum of several ones with known values.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_log_loss_unit_tests(void);

#endif // LOG_LOSS_UNIT_TESTS_H
