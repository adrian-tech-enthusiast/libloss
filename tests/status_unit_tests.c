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
 * @file status_unit_tests.c
 * @brief The unit tests of the sentences for the statuses.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/loss_status_codes.h"
#include "status_unit_tests.h"

/**
 * A status and its sentence.
 */
struct status_case {

  /**
   * What it is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The status.
   *
   * @var enum loss_status status.
   */
  enum loss_status status;

  /**
   * Its sentence.
   *
   * @var const char *expected.
   */
  const char *expected;
};

/**
 * Every status, and the numbers right before and behind them, which are none.
 */
static const struct status_case status_cases[] = {
  {"the sentence for LOSS_OK", LOSS_OK, "It worked."},
  {"the sentence for LOSS_BAD_ARGUMENT", LOSS_BAD_ARGUMENT, "The call is wrong: a pointer is NULL, there is no number or no such class, or two arrays share a part."},
  {"the sentence for LOSS_NOT_FINITE", LOSS_NOT_FINITE, "The predictions have no answer: one is NaN or infinite."},
  {"the sentence for LOSS_NO_PROBABILITY", LOSS_NO_PROBABILITY, "A probability is outside the range from 0 to 1, or NaN."},
  {"the sentence for LOSS_RULED_OUT", LOSS_RULED_OUT, "A prediction gave the probability 0 to what happened."},
  {"the sentence for the number behind them", (enum loss_status)(LOSS_RULED_OUT + 1), "This number is no status of libloss."},
  {"the sentence for the number before them", (enum loss_status)-1, "This number is no status of libloss."},
};

/** {@inheritdoc} */
int run_status_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(status_cases) / sizeof(status_cases[0]); i++) {
    const char *text = loss_status_text(status_cases[i].status);
    failure_count += unit_test_text(status_cases[i].name, text, status_cases[i].expected);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
