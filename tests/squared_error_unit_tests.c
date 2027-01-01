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
 * @file squared_error_unit_tests.c
 * @brief The tests of the squared errors of several predictions.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <test.h>
#include <test_float.h>
#include <test_long_double.h>
#include "../include/loss.h"
#include "../include/loss_float.h"
#include "../include/loss_long_double.h"
#include "array_case.h"
#include "squared_error_unit_tests.h"

/**
 * A number that no result has. It stands in each place that a call mustn't write to.
 */
#define UNTOUCHED 9.0L

/**
 * The calls for half the sum, with what is right for them. In most of them, the room has the
 * predictions first, then the targets, and then the gradient. The last number of a call has no
 * meaning here.
 */
static const struct array_case half_cases[] = {
  {{"three predictions", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.1640625L, LOSS_OK, LOSS_OK, {0.25L, -0.5L, -0.125L}, 8},
  {{"one prediction", {4.0L, UNTOUCHED, UNTOUCHED, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 1, 0}, 4.5L, LOSS_OK, LOSS_OK, {3.0L, 0.0L, 0.0L}, 0},
  {{"two predictions", {2.0L, -1.5L, UNTOUCHED, 3.0L, 2.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 8.5L, LOSS_OK, LOSS_OK, {-1.0L, -4.0L, 0.0L}, 0},
  {{"predictions that are right", {1.0L, 2.0L, 3.0L, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.0L, LOSS_OK, LOSS_OK, {0.0L, 0.0L, 0.0L}, 0},
  {{"the gradient in the place of the predictions", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0, 3, 0}, 0.1640625L, LOSS_OK, LOSS_OK, {0.25L, -0.5L, -0.125L}, 8},
  {{"predictions behind the targets", {0.25L, 0.25L, 0.125L, 0.5L, -0.25L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 3, 0, 6, 3, 0}, 0.1640625L, LOSS_OK, LOSS_OK, {0.25L, -0.5L, -0.125L}, 8},
  {{"no predictions", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, MISSING, 3, 6, 3, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"no targets", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"no place for the gradient", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, MISSING, 3, 0}, 0.1640625L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a count of 0", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 0, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"a gradient in the place of the targets", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3, 3, 0}, 0.1640625L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the last target", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 5, 3, 0}, 0.1640625L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the first target", {UNTOUCHED, UNTOUCHED, UNTOUCHED, 0.25L, 0.25L, 0.125L, 0.5L, -0.25L, 0.0L}, 6, 3, 1, 3, 0}, 0.1640625L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the second prediction", {0.25L, 0.25L, 0.125L, 0.5L, -0.25L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 3, 0, 4, 3, 0}, 0.1640625L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the second prediction", {0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED, 0.5L, -0.25L, 0.0L}, 6, 0, 5, 3, 0}, 0.1640625L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"NaN as the first prediction", {NAN, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN as the last prediction", {0.5L, -0.25L, NAN, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN as a target", {0.5L, -0.25L, 0.0L, 0.25L, NAN, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a prediction of +infinity", {0.5L, INFINITY, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a prediction of -infinity, and the gradient in its place", {0.5L, -INFINITY, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target of +infinity", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"+infinity as a prediction and as its target", {INFINITY, -0.25L, 0.0L, INFINITY, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
};

/**
 * The same calls for the mean.
 */
static const struct array_case mean_cases[] = {
  {{"three predictions", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.109375L, LOSS_OK, LOSS_OK, {0.1666666666666666666666666666666666666667L, -0.3333333333333333333333333333333333333333L, -0.08333333333333333333333333333333333333333L}, 8},
  {{"one prediction", {4.0L, UNTOUCHED, UNTOUCHED, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 1, 0}, 9.0L, LOSS_OK, LOSS_OK, {6.0L, 0.0L, 0.0L}, 0},
  {{"two predictions", {2.0L, -1.5L, UNTOUCHED, 3.0L, 2.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 8.5L, LOSS_OK, LOSS_OK, {-1.0L, -4.0L, 0.0L}, 0},
  {{"predictions that are right", {1.0L, 2.0L, 3.0L, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.0L, LOSS_OK, LOSS_OK, {0.0L, 0.0L, 0.0L}, 0},
  {{"the gradient in the place of the predictions", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0, 3, 0}, 0.109375L, LOSS_OK, LOSS_OK, {0.1666666666666666666666666666666666666667L, -0.3333333333333333333333333333333333333333L, -0.08333333333333333333333333333333333333333L}, 8},
  {{"predictions behind the targets", {0.25L, 0.25L, 0.125L, 0.5L, -0.25L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 3, 0, 6, 3, 0}, 0.109375L, LOSS_OK, LOSS_OK, {0.1666666666666666666666666666666666666667L, -0.3333333333333333333333333333333333333333L, -0.08333333333333333333333333333333333333333L}, 8},
  {{"no predictions", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, MISSING, 3, 6, 3, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"no targets", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"no place for the gradient", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, MISSING, 3, 0}, 0.109375L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a count of 0", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 0, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"a gradient in the place of the targets", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3, 3, 0}, 0.109375L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the last target", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 5, 3, 0}, 0.109375L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the first target", {UNTOUCHED, UNTOUCHED, UNTOUCHED, 0.25L, 0.25L, 0.125L, 0.5L, -0.25L, 0.0L}, 6, 3, 1, 3, 0}, 0.109375L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the second prediction", {0.25L, 0.25L, 0.125L, 0.5L, -0.25L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 3, 0, 4, 3, 0}, 0.109375L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the second prediction", {0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED, 0.5L, -0.25L, 0.0L}, 6, 0, 5, 3, 0}, 0.109375L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"NaN as the first prediction", {NAN, -0.25L, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN as the last prediction", {0.5L, -0.25L, NAN, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN as a target", {0.5L, -0.25L, 0.0L, 0.25L, NAN, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a prediction of +infinity", {0.5L, INFINITY, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a prediction of -infinity, and the gradient in its place", {0.5L, -INFINITY, 0.0L, 0.25L, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target of +infinity", {0.5L, -0.25L, 0.0L, 0.25L, 0.25L, INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"+infinity as a prediction and as its target", {INFINITY, -0.25L, 0.0L, INFINITY, 0.25L, 0.125L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
};

/**
 * Call half the sum for double alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_double_half(const struct array_call *call, struct array_answer *answer) {
  double room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = (double)call->room[i];
  }
  const double *predictions = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  const double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  double loss = 7;
  answer->status = loss_half_squared_error_sum(predictions, targets, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_half_squared_error_sum_with_gradient(predictions, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call half the sum for float alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_float_half(const struct array_call *call, struct array_answer *answer) {
  float room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = (float)call->room[i];
  }
  const float *predictions = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  const float *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  float *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  float loss = 7;
  answer->status = loss_half_squared_error_sumf(predictions, targets, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_half_squared_error_sum_with_gradientf(predictions, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call half the sum for long double alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_long_double_half(const struct array_call *call, struct array_answer *answer) {
  long double room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = call->room[i];
  }
  const long double *predictions = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  const long double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  long double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  long double loss = 7;
  answer->status = loss_half_squared_error_suml(predictions, targets, call->count, &loss);
  answer->loss = loss;
  loss = 7;
  answer->gradient_status = loss_half_squared_error_sum_with_gradientl(predictions, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = room[i];
  }
}

/**
 * Call the mean for double alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_double_mean(const struct array_call *call, struct array_answer *answer) {
  double room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = (double)call->room[i];
  }
  const double *predictions = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  const double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  double loss = 7;
  answer->status = loss_mean_squared_error(predictions, targets, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_mean_squared_error_with_gradient(predictions, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the mean for float alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_float_mean(const struct array_call *call, struct array_answer *answer) {
  float room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = (float)call->room[i];
  }
  const float *predictions = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  const float *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  float *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  float loss = 7;
  answer->status = loss_mean_squared_errorf(predictions, targets, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_mean_squared_error_with_gradientf(predictions, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the mean for long double alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_long_double_mean(const struct array_call *call, struct array_answer *answer) {
  long double room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = call->room[i];
  }
  const long double *predictions = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  const long double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  long double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  long double loss = 7;
  answer->status = loss_mean_squared_errorl(predictions, targets, call->count, &loss);
  answer->loss = loss;
  loss = 7;
  answer->gradient_status = loss_mean_squared_error_with_gradientl(predictions, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = room[i];
  }
}

/**
 * Check one loss in one precision: each call of a table, the slopes, and numbers that are nearly
 * too large.
 *
 * @param const struct array_loss *loss
 *   The loss.
 * @param const struct array_case *cases
 *   Its table.
 * @param size_t count
 *   How many calls the table has.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_loss(const struct array_loss *loss, const struct array_case *cases, size_t count) {
  size_t failure_count = check_array_slopes(loss, &cases[0].call);
  for (size_t i = 0; i < count; i++) {
    failure_count += check_array_case(loss, &cases[i]);
  }

  // The mean of two is half the sum of them, so both losses have these results. Twice the first
  // error is the largest number there is.
  long double largest = loss->largest;
  long double half = largest / 2;
  const struct array_case tests[] = {
    {{"an error whose square doesn't fit", {half, 1, 0, 0, 1, 0, 0, 0, 0}, 0, 3, 6, 2, 0}, INFINITY, LOSS_OK, LOSS_OK, {half, 0, 0}, 0},
    {{"an error that doesn't fit itself", {largest, 1, 0, -largest, 1, 0, 0, 0, 0}, 0, 3, 6, 2, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0, 0, 0}, 0},
  };
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failure_count += check_array_case(loss, &tests[i]);
  }
  return failure_count;
}

/**
 * Leave out the place for the loss: each function refuses the call, and writes no gradient.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_missing_place(void) {
  double numbers[] = {1, 2, 4, 8};
  float numbersf[] = {1, 2, 4, 8};
  long double numbersl[] = {1, 2, 4, 8};
  bool is_refused = loss_half_squared_error_sum(numbers, &numbers[2], 2, NULL) == LOSS_BAD_ARGUMENT && loss_mean_squared_error(numbers, &numbers[2], 2, NULL) == LOSS_BAD_ARGUMENT;
  is_refused = is_refused && loss_half_squared_error_sum_with_gradient(numbers, &numbers[2], numbers, 2, NULL) == LOSS_BAD_ARGUMENT && unit_test_is_same_number(numbers[0], 1);
  is_refused = is_refused && loss_mean_squared_error_with_gradient(numbers, &numbers[2], numbers, 2, NULL) == LOSS_BAD_ARGUMENT && unit_test_is_same_number(numbers[0], 1);
  bool is_refusedf = loss_half_squared_error_sumf(numbersf, &numbersf[2], 2, NULL) == LOSS_BAD_ARGUMENT && loss_mean_squared_errorf(numbersf, &numbersf[2], 2, NULL) == LOSS_BAD_ARGUMENT;
  is_refusedf = is_refusedf && loss_half_squared_error_sum_with_gradientf(numbersf, &numbersf[2], numbersf, 2, NULL) == LOSS_BAD_ARGUMENT && unit_test_is_same_numberf(numbersf[0], 1);
  is_refusedf = is_refusedf && loss_mean_squared_error_with_gradientf(numbersf, &numbersf[2], numbersf, 2, NULL) == LOSS_BAD_ARGUMENT && unit_test_is_same_numberf(numbersf[0], 1);
  bool is_refusedl = loss_half_squared_error_suml(numbersl, &numbersl[2], 2, NULL) == LOSS_BAD_ARGUMENT && loss_mean_squared_errorl(numbersl, &numbersl[2], 2, NULL) == LOSS_BAD_ARGUMENT;
  is_refusedl = is_refusedl && loss_half_squared_error_sum_with_gradientl(numbersl, &numbersl[2], numbersl, 2, NULL) == LOSS_BAD_ARGUMENT && unit_test_is_same_numberl(numbersl[0], 1);
  is_refusedl = is_refusedl && loss_mean_squared_error_with_gradientl(numbersl, &numbersl[2], numbersl, 2, NULL) == LOSS_BAD_ARGUMENT && unit_test_is_same_numberl(numbersl[0], 1);
  return unit_test_report("a squared error without a place for the loss", "is refused by all four functions, in each precision", is_refused && is_refusedf && is_refusedl);
}

/**
 * How many predictions the check of a long array has. It is a power of 2, so the sum of as many
 * equal numbers is exact.
 */
#define MANY_PREDICTIONS 1048576

/**
 * Check a million equal errors for float. A sum that is kept in a float loses many digits there.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_many_predictions(void) {
  static float predictions[MANY_PREDICTIONS];
  static float targets[MANY_PREDICTIONS];
  for (size_t i = 0; i < MANY_PREDICTIONS; i++) {
    predictions[i] = 0.1F;
  }
  float one = loss_quadraticf(0.1F, 0.0F);
  float half = 0.0F;
  float mean = 0.0F;
  bool has_worked = loss_half_squared_error_sumf(predictions, targets, MANY_PREDICTIONS, &half) == LOSS_OK && loss_mean_squared_error_with_gradientf(predictions, targets, predictions, MANY_PREDICTIONS, &mean) == LOSS_OK;
  size_t failure_count = unit_test_report("the squared errors of a million predictions", "work", has_worked);
  failure_count += unit_test_valuef("loss_half_squared_error_sumf() of a million predictions", half, one * MANY_PREDICTIONS);
  failure_count += unit_test_valuef("loss_mean_squared_error_with_gradientf() of a million predictions", mean, 2 * one);
  return failure_count + unit_test_valuef("its gradient at the last of them", predictions[MANY_PREDICTIONS - 1], 2 * 0.1F / MANY_PREDICTIONS);
}

/** {@inheritdoc} */
size_t run_squared_error_unit_tests(void) {
  double long_epsilon = unit_test_long_double_epsilon();

  // Where a long double keeps no more digits than a double, it has no larger numbers either.
  long double long_largest = (long_epsilon == DBL_EPSILON) ? (long double)DBL_MAX : LDBL_MAX;
  const struct array_loss halves[] = {
    {"loss_half_squared_error_sum()", "loss_half_squared_error_sum_with_gradient()", call_double_half, DBL_EPSILON, 2e-3, 1e-11, DBL_MAX},
    {"loss_half_squared_error_sumf()", "loss_half_squared_error_sum_with_gradientf()", call_float_half, (double)FLT_EPSILON, 0.05, 1e-4, (long double)FLT_MAX},
    {"loss_half_squared_error_suml()", "loss_half_squared_error_sum_with_gradientl()", call_long_double_half, long_epsilon, 2e-3, 1e-11, long_largest},
  };
  const struct array_loss means[] = {
    {"loss_mean_squared_error()", "loss_mean_squared_error_with_gradient()", call_double_mean, DBL_EPSILON, 2e-3, 1e-11, DBL_MAX},
    {"loss_mean_squared_errorf()", "loss_mean_squared_error_with_gradientf()", call_float_mean, (double)FLT_EPSILON, 0.05, 1e-4, (long double)FLT_MAX},
    {"loss_mean_squared_errorl()", "loss_mean_squared_error_with_gradientl()", call_long_double_mean, long_epsilon, 2e-3, 1e-11, long_largest},
  };
  size_t failure_count = check_many_predictions();
  failure_count += check_missing_place();
  for (size_t i = 0; i < sizeof(halves) / sizeof(halves[0]); i++) {
    failure_count += check_loss(&halves[i], half_cases, sizeof(half_cases) / sizeof(half_cases[0]));
    failure_count += check_loss(&means[i], mean_cases, sizeof(mean_cases) / sizeof(mean_cases[0]));
  }
  return failure_count;
}
