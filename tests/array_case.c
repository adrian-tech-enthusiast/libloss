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
 * @file array_case.c
 * @brief A loss of an array and its gradient, checked in one precision; for the tests of the two
 * softmax losses and of the squared errors.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <gradient_check.h>
#include <parameter.h>
#include <test.h>
#include <test_long_double.h>
#include "array_case.h"

/**
 * The room for a check's name: the name of a function and of a case.
 */
#define NAME_SIZE 192

/**
 * Tell whether a result is close enough to the right one.
 *
 * @param long double result
 *   The result.
 * @param long double expected
 *   The right one.
 * @param double error
 *   The largest error that passes, as a part of the right one.
 *
 * @return bool
 *   true when it is; otherwise false.
 */
static bool is_close(long double result, long double expected, double error) {
  struct unit_test_tolerance tolerance = unit_test_within_part(error);
  return unit_test_is_closel(tolerance, result, expected);
}

/**
 * Tell whether the right number stands at a place of the room after a call: a number of the
 * gradient, or what stood there before.
 *
 * @param const struct array_case *test
 *   The case.
 * @param const struct array_answer *answer
 *   What the call gave.
 * @param size_t place
 *   The place.
 * @param double epsilon
 *   The epsilon of the precision.
 *
 * @return bool
 *   true when it does; otherwise false.
 */
static bool is_right_at(const struct array_case *test, const struct array_answer *answer, size_t place, double epsilon) {
  size_t first = test->call.gradient_place;
  if (test->gradient_status == LOSS_BAD_ARGUMENT || place < first || place - first >= test->call.count) {
    // The number was rounded to the precision before the call.
    return is_close(answer->room[place], test->call.room[place], epsilon);
  }
  long double expected = (test->gradient_status == LOSS_OK) ? test->gradient[place - first] : (long double)NAN;
  return is_close(answer->room[place], expected, epsilon * test->epsilon_count);
}

/** {@inheritdoc} */
size_t check_array_case(const struct array_loss *loss, const struct array_case *test) {
  struct array_answer answer;
  loss->run(&test->call, &answer);
  double error = loss->epsilon * test->epsilon_count;
  bool is_right_loss = is_close(answer.loss, test->loss, error);
  size_t failure_count = unit_test_report(loss->name, test->call.name, is_right_loss && answer.status == test->status);
  size_t right_count = 0;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    right_count += is_right_at(test, &answer, i, loss->epsilon) ? 1 : 0;
  }
  long double expected = (test->gradient_status == test->status) ? test->loss : (long double)NAN;
  bool is_right_beside = is_close(answer.loss_beside_gradient, expected, error);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the loss of %s", loss->gradient_name); // The room is enough for each name.
  failure_count += unit_test_report(name, test->call.name, is_right_beside);
  bool has_passed = (answer.gradient_status == test->gradient_status && right_count == ARRAY_ROOM_SIZE);
  return failure_count + unit_test_report(loss->gradient_name, test->call.name, has_passed);
}

/**
 * A call whose predictions move, to measure the slopes of its loss.
 */
struct slope_place {

  /**
   * The loss.
   *
   * @var const struct array_loss *loss.
   */
  const struct array_loss *loss;

  /**
   * The call as it stands in its case.
   *
   * @var const struct array_call *call.
   */
  const struct array_call *call;

  /**
   * The predictions. Each one is moved and put back.
   *
   * @var double predictions[ARRAY_COUNT].
   */
  double predictions[ARRAY_COUNT];
};

/**
 * Calculate the loss for the predictions as they stand now.
 *
 * @param void *context
 *   The struct slope_place.
 *
 * @return double
 *   The loss.
 */
static double calculate_loss(void *context) {
  const struct slope_place *place = context;
  struct array_call call = *place->call;
  for (size_t i = 0; i < call.count; i++) {
    call.room[call.prediction_place + i] = (long double)place->predictions[i];
  }
  struct array_answer answer;
  place->loss->run(&call, &answer);
  return (double)answer.loss;
}

/** {@inheritdoc} */
size_t check_array_slopes(const struct array_loss *loss, const struct array_call *call) {
  struct array_answer answer;
  loss->run(call, &answer);
  struct slope_place place = {.loss = loss, .call = call};
  double gradient[ARRAY_COUNT] = {0.0};
  for (size_t i = 0; i < call->count; i++) {
    place.predictions[i] = (double)call->room[call->prediction_place + i];
    gradient[i] = (double)answer.room[call->gradient_place + i];
  }
  const struct parameter_block block = {.values = place.predictions, .gradient = gradient, .count = call->count};
  const struct gradient_check_loss slopes = {.calculate = calculate_loss, .context = &place, .formula = GRADIENT_CHECK_FOUR_LOSSES, .step = loss->step, .error_limit = loss->error_limit};
  struct gradient_check_result result;
  enum gradient_check_status status = gradient_check_block(&block, &slopes, &result);
  const char *sentence = gradient_check_status_text(status);
  size_t failure_count = unit_test_text(loss->gradient_name, sentence, "The gradient is right.");
  return failure_count + unit_test_report(loss->gradient_name, "each number is compared", result.value_count == call->count);
}

/** {@inheritdoc} */
size_t check_largest_logits(const struct array_loss *loss) {
  long double largest = loss->largest;
  const struct array_case tests[] = {
    {{"the largest logit and the smallest one", {largest, -largest, 0, 1, 0, 0, 0, 0, 0}, 0, 3, 6, 2, 0}, 0, LOSS_OK, LOSS_OK, {0, 0, 0}, 0},
    {{"the largest logit and the smallest one, and the target at the smallest", {largest, -largest, 0, 0, 1, 0, 0, 0, 0}, 0, 3, 6, 2, 1}, INFINITY, LOSS_OK, LOSS_OK, {1, -1, 0}, 0},
  };
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failure_count += check_array_case(loss, &tests[i]);
  }
  return failure_count;
}
