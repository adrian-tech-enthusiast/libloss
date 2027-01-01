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
 * @file number_case.h
 * @brief A loss of two numbers and its derivative, checked in the three precisions; for the tests
 * of the quadratic loss and of the binary cross-entropy.
 */

#ifndef NUMBER_CASE_H
#define NUMBER_CASE_H

#include <stddef.h>

/**
 * A loss of two numbers, for double.
 *
 * @param double prediction
 *   The prediction.
 * @param double target
 *   The right answer.
 *
 * @return double
 *   The result.
 */
typedef double (*double_loss_function)(double prediction, double target);

/**
 * The same for float.
 *
 * @param float prediction
 *   The prediction.
 * @param float target
 *   The right answer.
 *
 * @return float
 *   The result.
 */
typedef float (*float_loss_function)(float prediction, float target);

/**
 * The same for long double.
 *
 * @param long double prediction
 *   The prediction.
 * @param long double target
 *   The right answer.
 *
 * @return long double
 *   The result.
 */
typedef long double (*long_double_loss_function)(long double prediction, long double target);

/**
 * A loss of two numbers that also gives its derivative, for double.
 *
 * @param double prediction
 *   The prediction.
 * @param double target
 *   The right answer.
 * @param double *derivative_out
 *   Receives the derivative.
 *
 * @return double
 *   The loss.
 */
typedef double (*double_pair_function)(double prediction, double target, double *derivative_out);

/**
 * The same for float.
 *
 * @param float prediction
 *   The prediction.
 * @param float target
 *   The right answer.
 * @param float *derivative_out
 *   Receives the derivative.
 *
 * @return float
 *   The loss.
 */
typedef float (*float_pair_function)(float prediction, float target, float *derivative_out);

/**
 * The same for long double.
 *
 * @param long double prediction
 *   The prediction.
 * @param long double target
 *   The right answer.
 * @param long double *derivative_out
 *   Receives the derivative.
 *
 * @return long double
 *   The loss.
 */
typedef long double (*long_double_pair_function)(long double prediction, long double target, long double *derivative_out);

/**
 * A loss alone and with its derivative, each in the three precisions.
 */
struct number_loss {

  /**
   * The name of the loss for double.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The loss for double.
   *
   * @var double_loss_function loss.
   */
  double_loss_function loss;

  /**
   * The loss for float.
   *
   * @var float_loss_function lossf.
   */
  float_loss_function lossf;

  /**
   * The loss for long double.
   *
   * @var long_double_loss_function lossl.
   */
  long_double_loss_function lossl;

  /**
   * The loss with its derivative, for double.
   *
   * @var double_pair_function with_derivative.
   */
  double_pair_function with_derivative;

  /**
   * The loss with its derivative, for float.
   *
   * @var float_pair_function with_derivativef.
   */
  float_pair_function with_derivativef;

  /**
   * The loss with its derivative, for long double.
   *
   * @var long_double_pair_function with_derivativel.
   */
  long_double_pair_function with_derivativel;
};

/**
 * Two numbers, and the results that are right for them.
 */
struct number_case {

  /**
   * The prediction.
   *
   * @var long double prediction.
   */
  long double prediction;

  /**
   * The right answer.
   *
   * @var long double target.
   */
  long double target;

  /**
   * The loss.
   *
   * @var long double loss.
   */
  long double loss;

  /**
   * The derivative.
   *
   * @var long double derivative.
   */
  long double derivative;

  /**
   * The largest error that passes, as a part of the result, counted in the epsilon of the
   * precision. With 0, both results have to be exactly these.
   *
   * @var int epsilon_count.
   */
  int epsilon_count;
};

/**
 * Compare a loss and its derivative with one case, in the three precisions.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param const struct number_case *test
 *   The case.
 *
 * @return size_t
 *   The number of failures.
 */
size_t check_number_case(const struct number_loss *loss, const struct number_case *test);

/**
 * Compare the derivative with the slope of the loss, which is measured around the prediction, in
 * the three precisions. A formula that is wrong shows here, also when the expected values come from
 * the same formula.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param double prediction
 *   The prediction.
 * @param double target
 *   The right answer.
 *
 * @return size_t
 *   The number of failures.
 */
size_t check_number_slope(const struct number_loss *loss, double prediction, double target);

#endif // NUMBER_CASE_H
