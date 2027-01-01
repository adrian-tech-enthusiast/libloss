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
 * @file number_case.c
 * @brief A loss of two numbers and its derivative, checked in the three precisions; for the tests
 * of the quadratic loss and of the binary cross-entropy.
 */

#include <float.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <gradient_check.h>
#include <parameter.h>
#include <test.h>
#include "number_case.h"

/**
 * The room for a check's name: the name of a function, its two inputs and the precision.
 */
#define NAME_SIZE 128

/**
 * Compare the results of the functions for double with one case.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param const struct number_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_double_case(const struct number_loss *loss, const struct number_case *test) {
  double result = loss->loss((double)test->prediction, (double)test->target);
  double derivative = 7.0;
  double loss_beside = loss->with_derivative((double)test->prediction, (double)test->target, &derivative);
  double part = DBL_EPSILON * test->epsilon_count;
  long double loss_difference = unit_test_tolerance(test->loss, part);
  long double derivative_difference = unit_test_tolerance(test->derivative, part);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg, %Lg)", loss->name, test->prediction, test->target); // The room is enough for each name.
  int failure_count = unit_test_value(name, result, (double)test->loss, (double)loss_difference);
  (void)snprintf(name, sizeof(name), "%s_with_derivative(%Lg, %Lg)", loss->name, test->prediction, test->target); // The same.
  bool is_same_loss = unit_test_is_same_number(loss_beside, result);
  failure_count += unit_test_report(name, is_same_loss, "gives the loss too");
  return failure_count + unit_test_value(name, derivative, (double)test->derivative, (double)derivative_difference);
}

/**
 * Compare the results of the functions for float with one case.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param const struct number_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_float_case(const struct number_loss *loss, const struct number_case *test) {
  float result = loss->lossf((float)test->prediction, (float)test->target);
  float derivative = 7.0F;
  float loss_beside = loss->with_derivativef((float)test->prediction, (float)test->target, &derivative);
  double part = (double)FLT_EPSILON * test->epsilon_count;
  long double loss_difference = unit_test_tolerance(test->loss, part);
  long double derivative_difference = unit_test_tolerance(test->derivative, part);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%sf(%Lg, %Lg)", loss->name, test->prediction, test->target); // The room is enough for each name.
  int failure_count = unit_test_valuef(name, result, (float)test->loss, (float)loss_difference);
  (void)snprintf(name, sizeof(name), "%s_with_derivativef(%Lg, %Lg)", loss->name, test->prediction, test->target); // The same.
  bool is_same_loss = unit_test_is_same_numberf(loss_beside, result);
  failure_count += unit_test_report(name, is_same_loss, "gives the loss too");
  return failure_count + unit_test_valuef(name, derivative, (float)test->derivative, (float)derivative_difference);
}

/**
 * Compare the results of the functions for long double with one case.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param const struct number_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_long_double_case(const struct number_loss *loss, const struct number_case *test) {
  double epsilon = unit_test_long_double_epsilon();
  long double result = loss->lossl(test->prediction, test->target);
  long double derivative = 7.0L;
  long double loss_beside = loss->with_derivativel(test->prediction, test->target, &derivative);
  double part = epsilon * test->epsilon_count;
  long double loss_difference = unit_test_tolerance(test->loss, part);
  long double derivative_difference = unit_test_tolerance(test->derivative, part);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%sl(%Lg, %Lg)", loss->name, test->prediction, test->target); // The room is enough for each name.
  int failure_count = unit_test_valuel(name, result, test->loss, loss_difference);
  (void)snprintf(name, sizeof(name), "%s_with_derivativel(%Lg, %Lg)", loss->name, test->prediction, test->target); // The same.
  bool is_same_loss = unit_test_is_same_numberl(loss_beside, result);
  failure_count += unit_test_report(name, is_same_loss, "gives the loss too");
  return failure_count + unit_test_valuel(name, derivative, test->derivative, derivative_difference);
}

/** {@inheritdoc} */
int check_number_case(const struct number_loss *loss, const struct number_case *test) {
  int failure_count = check_double_case(loss, test);
  failure_count += check_float_case(loss, test);
  return failure_count + check_long_double_case(loss, test);
}

/**
 * A loss, and the two numbers at which its slope is measured.
 */
struct slope_place {

  /**
   * The loss.
   *
   * @var const struct number_loss *loss.
   */
  const struct number_loss *loss;

  /**
   * The prediction, which moves.
   *
   * @var double prediction.
   */
  double prediction;

  /**
   * The right answer.
   *
   * @var double target.
   */
  double target;
};

/**
 * Calculate the loss for double.
 *
 * @param void *context
 *   The struct slope_place.
 *
 * @return double
 *   The loss.
 */
static double calculate_double_loss(void *context) {
  const struct slope_place *place = context;
  return place->loss->loss(place->prediction, place->target);
}

/**
 * Calculate the loss for float.
 *
 * @param void *context
 *   The struct slope_place.
 *
 * @return double
 *   The loss.
 */
static double calculate_float_loss(void *context) {
  const struct slope_place *place = context;
  float loss = place->loss->lossf((float)place->prediction, (float)place->target);
  return (double)loss;
}

/**
 * Calculate the loss for long double.
 *
 * @param void *context
 *   The struct slope_place.
 *
 * @return double
 *   The loss.
 */
static double calculate_long_double_loss(void *context) {
  const struct slope_place *place = context;
  long double loss = place->loss->lossl((long double)place->prediction, (long double)place->target);
  return (double)loss;
}

/**
 * The derivative in one precision, and how its slope is measured.
 */
struct slope_check {

  /**
   * The name of the precision.
   *
   * @var const char *precision.
   */
  const char *precision;

  /**
   * The function that calculates the loss.
   *
   * @var gradient_check_loss_function calculate_loss.
   */
  gradient_check_loss_function calculate_loss;

  /**
   * The derivative.
   *
   * @var double derivative.
   */
  double derivative;

  /**
   * How far the prediction moves. A float has fewer digits to lose, so it needs a longer step.
   *
   * @var double step.
   */
  double step;

  /**
   * How far the derivative may be from the slope, as a part of the slope.
   *
   * @var double error_limit.
   */
  double error_limit;
};

/** {@inheritdoc} */
int check_number_slope(const struct number_loss *loss, double prediction, double target) {
  struct slope_place place = {.loss = loss, .prediction = prediction, .target = target};
  double derivative = 0.0;
  (void)loss->with_derivative(prediction, target, &derivative); // The slope is measured on the loss alone.
  float derivativef = 0.0F;
  (void)loss->with_derivativef((float)prediction, (float)target, &derivativef); // The same.
  long double derivativel = 0.0L;
  (void)loss->with_derivativel((long double)prediction, (long double)target, &derivativel); // The same.
  struct slope_check checks[] = {
    {"double", calculate_double_loss, derivative, 2e-3, 1e-11},
    {"float", calculate_float_loss, (double)derivativef, 0.05, 1e-4},
    {"long double", calculate_long_double_loss, (double)derivativel, 2e-3, 1e-11},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(checks) / sizeof(checks[0]); i++) {
    const struct parameter_block block = {.values = &place.prediction, .gradient = &checks[i].derivative, .count = 1};
    const struct gradient_check_loss slope = {.calculate = checks[i].calculate_loss, .context = &place, .formula = GRADIENT_CHECK_FOUR_LOSSES, .step = checks[i].step, .error_limit = checks[i].error_limit};
    struct gradient_check_result result;
    enum gradient_check_status status = gradient_check_block(&block, &slope, &result);
    const char *sentence = gradient_check_status_text(status);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "the slope of %s(%g, %g) for a %s", loss->name, prediction, target, checks[i].precision); // The room is enough for each name.
    failure_count += unit_test_report(name, status == GRADIENT_CHECK_OK, sentence);
  }
  return failure_count;
}
