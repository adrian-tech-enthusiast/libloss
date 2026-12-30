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
 * @file softmax_case.h
 * @brief A softmax loss and its derivative, checked in one precision; for the tests of the loss
 * against one class, and of the one against a probability for each class.
 */

#ifndef SOFTMAX_CASE_H
#define SOFTMAX_CASE_H

/**
 * The largest number of classes in a case.
 */
#define SOFTMAX_CLASS_COUNT 3

/**
 * How many numbers the room of a call has: enough for its logits, its targets and its gradient.
 */
#define SOFTMAX_ROOM_SIZE 9

/**
 * The place of an array that the call leaves out: the function gets NULL.
 */
#define MISSING (-1)

/**
 * A call of a softmax loss. Its arrays stand in one room, so a case can also say how they overlap.
 */
struct softmax_call {

  /**
   * What the case is about.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The numbers in the room before the call.
   *
   * @var long double room[SOFTMAX_ROOM_SIZE].
   */
  long double room[SOFTMAX_ROOM_SIZE];

  /**
   * Where the logits begin, or MISSING.
   *
   * @var int logit_place.
   */
  int logit_place;

  /**
   * Where the targets begin, or MISSING. The loss against one class doesn't read them.
   *
   * @var int target_place.
   */
  int target_place;

  /**
   * Where the gradient goes, or MISSING.
   *
   * @var int output_place.
   */
  int output_place;

  /**
   * How many classes there are.
   *
   * @var int count.
   */
  int count;

  /**
   * The right class. The loss against a probability for each class doesn't read it.
   *
   * @var int target_class.
   */
  int target_class;
};

/**
 * What a call gave.
 */
struct softmax_answer {

  /**
   * The loss.
   *
   * @var long double loss.
   */
  long double loss;

  /**
   * 1 when the derivative gave NULL, 0 when it gave the array for the gradient, and -1 for any
   * other pointer.
   *
   * @var int refusal.
   */
  int refusal;

  /**
   * The numbers in the room after the call.
   *
   * @var long double room[SOFTMAX_ROOM_SIZE].
   */
  long double room[SOFTMAX_ROOM_SIZE];
};

/**
 * A call, and what is right for it.
 */
struct softmax_case {

  /**
   * The call.
   *
   * @var struct softmax_call call.
   */
  struct softmax_call call;

  /**
   * The loss.
   *
   * @var long double loss.
   */
  long double loss;

  /**
   * 1 when the derivative has to refuse the call, otherwise 0.
   *
   * @var int refusal.
   */
  int refusal;

  /**
   * The gradient. Nothing reads it when the derivative has to refuse the call.
   *
   * @var long double gradient[SOFTMAX_CLASS_COUNT].
   */
  long double gradient[SOFTMAX_CLASS_COUNT];

  /**
   * The largest error that passes, as a part of each result, counted in the epsilon of the
   * precision. With 0, each result has to be exactly this one.
   *
   * @var int epsilon_count.
   */
  int epsilon_count;
};

/**
 * Call a loss and its derivative in one precision.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param struct softmax_answer *answer
 *   What they gave.
 */
typedef void (*softmax_call_function)(const struct softmax_call *call, struct softmax_answer *answer);

/**
 * A softmax loss with its derivative, in one precision.
 */
struct softmax_loss {

  /**
   * The name of the loss.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The name of its derivative.
   *
   * @var const char *derivative_name.
   */
  const char *derivative_name;

  /**
   * The function that calls both.
   *
   * @var softmax_call_function run.
   */
  softmax_call_function run;

  /**
   * The epsilon of the precision.
   *
   * @var double epsilon.
   */
  double epsilon;

  /**
   * How far a logit moves to measure the slope of the loss. A float has fewer digits to lose, so
   * it needs a longer step.
   *
   * @var double step.
   */
  double step;

  /**
   * How far the gradient may be from the slope.
   *
   * @var double tolerance.
   */
  double tolerance;

  /**
   * The largest number of the precision.
   *
   * @var long double largest.
   */
  long double largest;
};

/**
 * Compare a loss and its derivative with one case. The numbers of the room that aren't the
 * gradient have to stay as they are.
 *
 * @param const struct softmax_loss *loss
 *   The loss.
 * @param const struct softmax_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
int check_softmax_case(const struct softmax_loss *loss, const struct softmax_case *test);

/**
 * Compare each number of the gradient with the slope of the loss between two logits that are
 * close together. A formula that is wrong shows here, also when the expected values come from
 * the same formula.
 *
 * @param const struct softmax_loss *loss
 *   The loss.
 * @param const struct softmax_call *call
 *   The call.
 *
 * @return int
 *   The number of failures.
 */
int check_softmax_slopes(const struct softmax_loss *loss, const struct softmax_call *call);

/**
 * Check the largest logit that the precision has, beside the smallest one. With the target at the
 * largest, the loss and the gradient are 0. With the target at the smallest, the loss is too
 * large for the precision, so it is infinite.
 *
 * @param const struct softmax_loss *loss
 *   The loss.
 *
 * @return int
 *   The number of failures.
 */
int check_largest_logits(const struct softmax_loss *loss);

#endif // SOFTMAX_CASE_H
