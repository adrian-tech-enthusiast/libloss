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
 * @file array_call_unit_tests.h
 * @brief The tests of what all losses of an array have in common: where the place for
 *   the loss may be, and which counts they refuse.
 */

#ifndef ARRAY_CALL_UNIT_TESTS_H
#define ARRAY_CALL_UNIT_TESTS_H

#include <stddef.h>

/**
 * Call each loss of an array in each precision, with the loss at each place of its arrays
 * and with counts that no array can have.
 *
 * @return size_t
 *   The number of failures.
 */
size_t run_array_call_unit_tests(void);

#endif // ARRAY_CALL_UNIT_TESTS_H
