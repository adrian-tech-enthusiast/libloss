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
 * @file softmax_case.c
 * @brief A softmax loss and its gradient, checked in one precision; for the tests of the loss
 * against one class, and of the one against a probability for each class.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <test.h>
#include "softmax_case.h"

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
  long double tolerance = unit_test_tolerance(expected, error);
  return unit_test_is_closel(result, expected, tolerance);
}

/**
 * Tell whether the right number stands at a place of the room after a call: a number of the
 * gradient, or what stood there before.
 *
 * @param const struct softmax_case *test
 *   The case.
 * @param const struct softmax_answer *answer
 *   What the call gave.
 * @param size_t place
 *   The place.
 * @param double epsilon
 *   The epsilon of the precision.
 *
 * @return bool
 *   true when it does; otherwise false.
 */
static bool is_right_at(const struct softmax_case *test, const struct softmax_answer *answer, size_t place, double epsilon) {
  size_t first = test->call.gradient_place;
  if (test->gradient_status == LOSS_BAD_ARGUMENT || place < first || place - first >= test->call.count) {
    // The number was rounded to the precision before the call.
    return is_close(answer->room[place], test->call.room[place], epsilon);
  }
  long double expected = (test->gradient_status == LOSS_OK) ? test->gradient[place - first] : (long double)NAN;
  return is_close(answer->room[place], expected, epsilon * test->epsilon_count);
}

/** {@inheritdoc} */
int check_softmax_case(const struct softmax_loss *loss, const struct softmax_case *test) {
  struct softmax_answer answer;
  loss->run(&test->call, &answer);
  double error = loss->epsilon * test->epsilon_count;
  bool is_right_loss = is_close(answer.loss, test->loss, error);
  int failure_count = unit_test_report(loss->name, is_right_loss && answer.status == test->status, test->call.name);
  size_t right_count = 0;
  for (size_t i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    right_count += is_right_at(test, &answer, i, loss->epsilon) ? 1 : 0;
  }
  long double expected = (test->gradient_status == test->status) ? test->loss : (long double)NAN;
  bool is_right_beside = is_close(answer.loss_beside_gradient, expected, error);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the loss of %s", loss->gradient_name); // The room is enough for each name.
  failure_count += unit_test_report(name, is_right_beside, test->call.name);
  bool has_passed = (answer.gradient_status == test->gradient_status && right_count == SOFTMAX_ROOM_SIZE);
  return failure_count + unit_test_report(loss->gradient_name, has_passed, test->call.name);
}

/**
 * A call whose logits move, to measure the slopes of its loss.
 */
struct slope_place {

  /**
   * The loss.
   *
   * @var const struct softmax_loss *loss.
   */
  const struct softmax_loss *loss;

  /**
   * The call as it stands in its case.
   *
   * @var const struct softmax_call *call.
   */
  const struct softmax_call *call;

  /**
   * The logits. Each one is moved and put back.
   *
   * @var double logits[SOFTMAX_CLASS_COUNT].
   */
  double logits[SOFTMAX_CLASS_COUNT];
};

/**
 * Calculate the loss for the logits as they stand now.
 *
 * @param void *context
 *   The struct slope_place.
 *
 * @return double
 *   The loss.
 */
static double calculate_loss(void *context) {
  const struct slope_place *place = context;
  struct softmax_call call = *place->call;
  for (size_t i = 0; i < call.count; i++) {
    call.room[call.logit_place + i] = (long double)place->logits[i];
  }
  struct softmax_answer answer;
  place->loss->run(&call, &answer);
  return (double)answer.loss;
}

/** {@inheritdoc} */
int check_softmax_slopes(const struct softmax_loss *loss, const struct softmax_call *call) {
  struct softmax_answer answer;
  loss->run(call, &answer);
  struct slope_place place = {.loss = loss, .call = call};
  for (size_t i = 0; i < call->count; i++) {
    place.logits[i] = (double)call->room[call->logit_place + i];
  }
  double slopes[SOFTMAX_CLASS_COUNT] = {0.0};
  int measured = unit_test_measure_slopes(place.logits, call->count, loss->step, calculate_loss, &place, slopes);
  int failure_count = unit_test_report(loss->gradient_name, measured == 0, "the loss has a slope for each class");
  for (size_t i = 0; i < call->count; i++) {
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%s, %s: the slope at class %zu", loss->gradient_name, call->name, i); // The room is enough for each name.
    failure_count += unit_test_value(name, (double)answer.room[call->gradient_place + i], slopes[i], loss->tolerance);
  }
  return failure_count;
}

/** {@inheritdoc} */
int check_largest_logits(const struct softmax_loss *loss) {
  long double largest = loss->largest;
  const struct softmax_case tests[] = {
    {{"the largest logit and the smallest one", {largest, -largest, 0, 1, 0, 0, 0, 0, 0}, 0, 3, 6, 2, 0}, 0, LOSS_OK, LOSS_OK, {0, 0, 0}, 0},
    {{"the largest logit and the smallest one, and the target at the smallest", {largest, -largest, 0, 0, 1, 0, 0, 0, 0}, 0, 3, 6, 2, 1}, INFINITY, LOSS_OK, LOSS_OK, {1, -1, 0}, 0},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failure_count += check_softmax_case(loss, &tests[i]);
  }
  return failure_count;
}
