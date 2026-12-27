/**
 * @file number_case.c
 * @brief A loss of two numbers and its derivative, checked in the three precisions; for the tests
 * of the quadratic loss and of the binary cross-entropy.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <test.h>
#include "number_case.h"
#include "test_precision.h"

/**
 * The room for a check's name: the name of a function, its two inputs and the precision.
 */
#define NAME_SIZE 128

/**
 * Give the largest difference that passes: a part of the expected result, however small that is.
 *
 * @param long double expected
 *   The expected result.
 * @param int epsilon_count
 *   The part, counted in the epsilon of the precision.
 * @param double epsilon
 *   This epsilon.
 *
 * @return long double
 *   The difference.
 */
static long double allowed_difference(long double expected, int epsilon_count, double epsilon) {
  // For an infinity and for NaN, the product below would be NaN.
  if (epsilon_count == 0) {
    return 0.0L;
  }
  double part = epsilon * epsilon_count;
  return fabsl(expected) * (long double)part;
}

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
  double derivative = loss->derivative((double)test->prediction, (double)test->target);
  long double loss_difference = allowed_difference(test->loss, test->epsilon_count, DBL_EPSILON);
  long double derivative_difference = allowed_difference(test->derivative, test->epsilon_count, DBL_EPSILON);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg, %Lg) for a double", loss->name, test->prediction, test->target);  // The room is enough for each name.
  int failure_count = unit_test_value(name, result, (double)test->loss, (double)loss_difference);
  (void)snprintf(name, sizeof(name), "%s_derivative(%Lg, %Lg) for a double", loss->name, test->prediction, test->target);  // The same.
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
  float derivative = loss->derivativef((float)test->prediction, (float)test->target);
  long double loss_difference = allowed_difference(test->loss, test->epsilon_count, (double)FLT_EPSILON);
  long double derivative_difference = allowed_difference(test->derivative, test->epsilon_count, (double)FLT_EPSILON);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg, %Lg) for a float", loss->name, test->prediction, test->target);  // The room is enough for each name.
  int failure_count = unit_test_valuef(name, result, (float)test->loss, (float)loss_difference);
  (void)snprintf(name, sizeof(name), "%s_derivative(%Lg, %Lg) for a float", loss->name, test->prediction, test->target);  // The same.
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
  double epsilon = long_double_epsilon();
  long double result = loss->lossl(test->prediction, test->target);
  long double derivative = loss->derivativel(test->prediction, test->target);
  long double loss_difference = allowed_difference(test->loss, test->epsilon_count, epsilon);
  long double derivative_difference = allowed_difference(test->derivative, test->epsilon_count, epsilon);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg, %Lg) for a long double", loss->name, test->prediction, test->target);  // The room is enough for each name.
  int failure_count = unit_test_valuel(name, result, test->loss, loss_difference);
  (void)snprintf(name, sizeof(name), "%s_derivative(%Lg, %Lg) for a long double", loss->name, test->prediction, test->target);  // The same.
  return failure_count + unit_test_valuel(name, derivative, test->derivative, derivative_difference);
}

/** {@inheritdoc} */
int check_number_case(const struct number_loss *loss, const struct number_case *test) {
  int failure_count = check_double_case(loss, test);
  failure_count += check_float_case(loss, test);
  return failure_count + check_long_double_case(loss, test);
}

/**
 * Compare the derivative for double with the slope of the loss.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param double prediction
 *   The prediction.
 * @param double target
 *   The right answer.
 *
 * @return int
 *   The number of failures.
 */
static int check_double_slope(const struct number_loss *loss, double prediction, double target) {
  // A smaller step loses more digits of the difference, and a larger one leaves the straight line.
  double step = 1e-5;
  double above = loss->loss(prediction + step, target);
  double below = loss->loss(prediction - step, target);
  double slope = (above - below) / (2 * step);
  double derivative = loss->derivative(prediction, target);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the slope of %s(%g, %g) for a double", loss->name, prediction, target);  // The room is enough for each name.
  return unit_test_value(name, slope, derivative, step / 10);
}

/**
 * Compare the derivative for float with the slope of the loss.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param float prediction
 *   The prediction.
 * @param float target
 *   The right answer.
 *
 * @return int
 *   The number of failures.
 */
static int check_float_slope(const struct number_loss *loss, float prediction, float target) {
  float step = 1e-2f;
  float above = loss->lossf(prediction + step, target);
  float below = loss->lossf(prediction - step, target);
  float slope = (above - below) / (2 * step);
  float derivative = loss->derivativef(prediction, target);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the slope of %s(%g, %g) for a float", loss->name, (double)prediction, (double)target);  // The room is enough for each name.
  return unit_test_valuef(name, slope, derivative, step / 10);
}

/**
 * Compare the derivative for long double with the slope of the loss.
 *
 * @param const struct number_loss *loss
 *   The loss.
 * @param long double prediction
 *   The prediction.
 * @param long double target
 *   The right answer.
 *
 * @return int
 *   The number of failures.
 */
static int check_long_double_slope(const struct number_loss *loss, long double prediction, long double target) {
  long double step = 1e-6L;
  long double above = loss->lossl(prediction + step, target);
  long double below = loss->lossl(prediction - step, target);
  long double slope = (above - below) / (2 * step);
  long double derivative = loss->derivativel(prediction, target);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the slope of %s(%Lg, %Lg) for a long double", loss->name, prediction, target);  // The room is enough for each name.
  return unit_test_valuel(name, slope, derivative, step / 10);
}

/** {@inheritdoc} */
int check_number_slope(const struct number_loss *loss, double prediction, double target) {
  int failure_count = check_double_slope(loss, prediction, target);
  failure_count += check_float_slope(loss, (float)prediction, (float)target);
  return failure_count + check_long_double_slope(loss, (long double)prediction, (long double)target);
}
