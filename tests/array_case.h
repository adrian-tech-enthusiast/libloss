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
 * @file array_case.h
 * @brief A loss of an array and its gradient, checked in one precision; for the tests of the two
 * softmax losses and of the squared errors.
 */

#ifndef ARRAY_CASE_H
#define ARRAY_CASE_H

#include <stddef.h>
#include <stdint.h>
#include "../include/loss_status_codes.h"

/**
 * The largest number of predictions in a case.
 */
#define ARRAY_COUNT 3

/**
 * How many numbers the room of a call has: enough for its predictions, its targets and its
 * gradient.
 */
#define ARRAY_ROOM_SIZE 9

/**
 * The place of an array that the call leaves out: the function gets NULL.
 */
#define MISSING SIZE_MAX

/**
 * A call of a loss. Its arrays stand in one room, so a case can also say how they overlap.
 */
struct array_call {

  /**
   * What the case is about.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The numbers in the room before the call.
   *
   * @var long double room[ARRAY_ROOM_SIZE].
   */
  long double room[ARRAY_ROOM_SIZE];

  /**
   * Where the predictions begin, or MISSING. A softmax loss has its logits there.
   *
   * @var size_t prediction_place.
   */
  size_t prediction_place;

  /**
   * Where the targets begin, or MISSING. The softmax loss against one class doesn't read them.
   *
   * @var size_t target_place.
   */
  size_t target_place;

  /**
   * Where the gradient goes, or MISSING.
   *
   * @var size_t gradient_place.
   */
  size_t gradient_place;

  /**
   * How many predictions there are.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * The right class. Only the softmax loss against one class reads it.
   *
   * @var size_t target_class.
   */
  size_t target_class;
};

/**
 * What a call gave.
 */
struct array_answer {

  /**
   * How the call for the loss alone ended.
   *
   * @var enum loss_status status.
   */
  enum loss_status status;

  /**
   * The loss.
   *
   * @var long double loss.
   */
  long double loss;

  /**
   * How the call for the gradient ended.
   *
   * @var enum loss_status gradient_status.
   */
  enum loss_status gradient_status;

  /**
   * The loss that this call gave beside the gradient.
   *
   * @var long double loss_beside_gradient.
   */
  long double loss_beside_gradient;

  /**
   * The numbers in the room after the call.
   *
   * @var long double room[ARRAY_ROOM_SIZE].
   */
  long double room[ARRAY_ROOM_SIZE];
};

/**
 * A call, and what is right for it.
 */
struct array_case {

  /**
   * The call.
   *
   * @var struct array_call call.
   */
  struct array_call call;

  /**
   * The loss.
   *
   * @var long double loss.
   */
  long double loss;

  /**
   * How the call for the loss alone has to end.
   *
   * @var enum loss_status status.
   */
  enum loss_status status;

  /**
   * How the call for the gradient has to end. When it ends in another way than the loss alone, the
   * loss beside the gradient is NaN.
   *
   * @var enum loss_status gradient_status.
   */
  enum loss_status gradient_status;

  /**
   * The gradient. Nothing reads it when the call for it is refused.
   *
   * @var long double gradient[ARRAY_COUNT].
   */
  long double gradient[ARRAY_COUNT];

  /**
   * The largest error that passes, as a part of each result, counted in the epsilon of the
   * precision. With 0, each result has to be exactly this one.
   *
   * @var int epsilon_count.
   */
  int epsilon_count;
};

/**
 * Call a loss alone, and the function that gives its gradient, in one precision.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
typedef void (*array_call_function)(const struct array_call *call, struct array_answer *answer);

/**
 * A loss of an array with its gradient, in one precision.
 */
struct array_loss {

  /**
   * The name of the loss.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The name of the function that gives the gradient.
   *
   * @var const char *gradient_name.
   */
  const char *gradient_name;

  /**
   * The function that calls both.
   *
   * @var array_call_function run.
   */
  array_call_function run;

  /**
   * The epsilon of the precision.
   *
   * @var double epsilon.
   */
  double epsilon;

  /**
   * How far a prediction moves to measure the slope. A float has fewer digits to lose, so
   * it needs a longer step.
   *
   * @var double step.
   */
  double step;

  /**
   * How far the gradient may be from the slopes, as a part of the largest slope.
   *
   * @var double error_limit.
   */
  double error_limit;

  /**
   * The largest number of the precision.
   *
   * @var long double largest.
   */
  long double largest;
};

/**
 * Compare a loss and its gradient with one case. The numbers of the room that aren't the
 * gradient have to stay as they are, and so has every one after a wrong call. When the numbers
 * have no answer, the whole gradient is NaN.
 *
 * @param const struct array_loss *loss
 *   The loss.
 * @param const struct array_case *test
 *   The case.
 *
 * @return size_t
 *   The number of failures.
 */
size_t check_array_case(const struct array_loss *loss, const struct array_case *test);

/**
 * Compare the gradient with the slopes of the loss, which are measured around each prediction. A
 * formula that is wrong shows here, also when the expected values come from the same formula.
 *
 * @param const struct array_loss *loss
 *   The loss.
 * @param const struct array_call *call
 *   The call.
 *
 * @return size_t
 *   The number of failures.
 */
size_t check_array_slopes(const struct array_loss *loss, const struct array_call *call);

/**
 * Check a softmax loss with the largest logit that the precision has, beside the smallest one. With
 * the target at the largest, the loss and the gradient are 0. With the target at the smallest, the
 * loss is too large for the precision, so it is infinite.
 *
 * @param const struct array_loss *loss
 *   The loss.
 *
 * @return size_t
 *   The number of failures.
 */
size_t check_largest_logits(const struct array_loss *loss);

#endif // ARRAY_CASE_H
