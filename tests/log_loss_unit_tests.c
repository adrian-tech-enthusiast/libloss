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
 * @file log_loss_unit_tests.c
 * @brief The tests of the log loss.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <test.h>
#include "../include/loss.h"
#include "../include/loss_float.h"
#include "../include/loss_long_double.h"
#include "log_loss_unit_tests.h"

/**
 * How many predictions a case of a sum has at most.
 */
#define SUM_COUNT 3

/**
 * One prediction with its losses.
 */
struct one_case {

  /**
   * What the case is about.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Whether it happened.
   *
   * @var bool happened.
   */
  bool happened;

  /**
   * The probability that the prediction gave to it.
   *
   * @var long double probability.
   */
  long double probability;

  /**
   * The loss in natural units.
   *
   * @var long double natural.
   */
  long double natural;

  /**
   * The loss in bits.
   *
   * @var long double bits.
   */
  long double bits;
};

/**
 * The predictions, each one exact in every precision.
 */
static const struct one_case one_cases[] = {
  {"a sure prediction that was right", true, 1.0L, 0.0L, 0.0L},
  {"the same for something that did not happen", false, 0.0L, 0.0L, 0.0L},
  {"one half", true, 0.5L, 0.6931471805599453094172321214581765680755L, 1.0L},
  {"one half for something that did not happen", false, 0.5L, 0.6931471805599453094172321214581765680755L, 1.0L},
  {"one quarter", true, 0.25L, 1.386294361119890618834464242916353136151L, 2.0L},
  {"one quarter for something that did not happen", false, 0.25L, 0.2876820724517809274392190059938274315035L, 0.4150374992788438185462610560521834912402L},
  {"a prediction that ruled it out", true, 0.0L, INFINITY, INFINITY},
  {"a prediction of -0 that ruled it out", true, -0.0L, INFINITY, INFINITY},
  {"a prediction that was sure of what did not happen", false, 1.0L, INFINITY, INFINITY},
  {"a number below 0", true, -0.125L, NAN, NAN},
  {"a number above 1", false, 1.125L, NAN, NAN},
  {"NaN", true, NAN, NAN, NAN},
};

/**
 * Some predictions, and what their sum has to answer.
 */
struct sum_case {

  /**
   * What the case is about.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The probability that each prediction gave.
   *
   * @var long double probabilities[SUM_COUNT].
   */
  long double probabilities[SUM_COUNT];

  /**
   * Whether each one happened.
   *
   * @var bool happened[SUM_COUNT].
   */
  bool happened[SUM_COUNT];

  /**
   * How many of them the function is told.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * How the call has to end.
   *
   * @var enum loss_status status.
   */
  enum loss_status status;

  /**
   * The loss in bits.
   *
   * @var long double loss.
   */
  long double loss;

  /**
   * The index of the prediction that ends the sum.
   *
   * @var size_t refused.
   */
  size_t refused;
};

/**
 * The sums, whose losses are exact in every precision.
 */
static const struct sum_case sum_cases[] = {
  {"three predictions", {0.5L, 0.25L, 0.5L}, {true, true, false}, 3, LOSS_OK, 4.0L, SIZE_MAX},
  {"one prediction", {0.25L, 2.0L, 0.0L}, {true, true, true}, 1, LOSS_OK, 2.0L, SIZE_MAX},
  {"no prediction", {0.5L, 0.5L, 0.5L}, {true, true, true}, 0, LOSS_BAD_ARGUMENT, NAN, SIZE_MAX},
  {"one that ruled it out in front", {0.0L, 0.5L, 0.5L}, {true, true, true}, 3, LOSS_RULED_OUT, INFINITY, 0},
  {"one that ruled it out, and no number behind it", {0.5L, 1.0L, NAN}, {true, false, true}, 3, LOSS_RULED_OUT, INFINITY, 1},
  {"no number, and one that ruled it out behind it", {0.5L, NAN, 0.0L}, {true, true, true}, 3, LOSS_NO_PROBABILITY, NAN, 1},
  {"a number above 1 at the end", {0.5L, 0.5L, 1.5L}, {true, true, false}, 3, LOSS_NO_PROBABILITY, NAN, 2},
  {"a number below 0 at the end", {0.5L, 0.5L, -0.5L}, {true, true, true}, 3, LOSS_NO_PROBABILITY, NAN, 2},
};

/**
 * Compare the two losses of one prediction for double with a case, also the sign of a 0.
 *
 * @param const struct one_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_double_loss(const struct one_case *test) {
  double natural = loss_log_loss(test->happened, (double)test->probability);
  double bits = loss_log_loss_bits(test->happened, (double)test->probability);
  long double part = 4 * (long double)DBL_EPSILON;
  long double natural_tolerance = unit_test_tolerance(test->natural, (double)part);
  long double bits_tolerance = unit_test_tolerance(test->bits, (double)part);
  bool is_natural = unit_test_is_closel((long double)natural, test->natural, natural_tolerance);
  bool is_bits = unit_test_is_closel((long double)bits, test->bits, bits_tolerance);
  bool is_natural_negative = signbit(natural);
  bool is_bits_negative = signbit(bits);
  int failure_count = unit_test_report("loss_log_loss()", is_natural && !is_natural_negative, test->name);
  return failure_count + unit_test_report("loss_log_loss_bits()", is_bits && !is_bits_negative, test->name);
}

/**
 * Compare the two losses of one prediction for float with a case, also the sign of a 0.
 *
 * @param const struct one_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_float_loss(const struct one_case *test) {
  float natural = loss_log_lossf(test->happened, (float)test->probability);
  float bits = loss_log_loss_bitsf(test->happened, (float)test->probability);
  long double part = 4 * (long double)FLT_EPSILON;
  long double natural_tolerance = unit_test_tolerance(test->natural, (double)part);
  long double bits_tolerance = unit_test_tolerance(test->bits, (double)part);
  bool is_natural = unit_test_is_closel((long double)natural, test->natural, natural_tolerance);
  bool is_bits = unit_test_is_closel((long double)bits, test->bits, bits_tolerance);
  bool is_natural_negative = signbit(natural);
  bool is_bits_negative = signbit(bits);
  int failure_count = unit_test_report("loss_log_lossf()", is_natural && !is_natural_negative, test->name);
  return failure_count + unit_test_report("loss_log_loss_bitsf()", is_bits && !is_bits_negative, test->name);
}

/**
 * Compare the two losses of one prediction for long double with a case, also the sign of a 0.
 *
 * @param const struct one_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_long_double_loss(const struct one_case *test) {
  long double natural = loss_log_lossl(test->happened, test->probability);
  long double bits = loss_log_loss_bitsl(test->happened, test->probability);
  long double part = 4 * (long double)unit_test_long_double_epsilon();
  long double natural_tolerance = unit_test_tolerance(test->natural, (double)part);
  long double bits_tolerance = unit_test_tolerance(test->bits, (double)part);
  bool is_natural = unit_test_is_closel(natural, test->natural, natural_tolerance);
  bool is_bits = unit_test_is_closel(bits, test->bits, bits_tolerance);
  bool is_natural_negative = signbit(natural);
  bool is_bits_negative = signbit(bits);
  int failure_count = unit_test_report("loss_log_lossl()", is_natural && !is_natural_negative, test->name);
  return failure_count + unit_test_report("loss_log_loss_bitsl()", is_bits && !is_bits_negative, test->name);
}

/**
 * Compare the sum of some losses for double with a case, also without a place for the index.
 *
 * @param const struct sum_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_double_sum(const struct sum_case *test) {
  double probabilities[SUM_COUNT];
  for (size_t i = 0; i < SUM_COUNT; i++) {
    probabilities[i] = (double)test->probabilities[i];
  }
  double loss = 7;
  double loss_alone = 7;
  size_t refused = 7;
  enum loss_status status = loss_log_loss_bits_sum(probabilities, test->happened, test->count, &loss, &refused);
  enum loss_status status_alone = loss_log_loss_bits_sum(probabilities, test->happened, test->count, &loss_alone, NULL);
  bool is_right = unit_test_is_same_numberl((long double)loss, test->loss);
  int failure_count = unit_test_report("loss_log_loss_bits_sum()", is_right && status == test->status && refused == test->refused, test->name);
  bool is_same = unit_test_is_same_number(loss_alone, loss);
  return failure_count + unit_test_report("loss_log_loss_bits_sum() without a place for the index", is_same && status_alone == status, test->name);
}

/**
 * Compare the sum of some losses for float with a case, also without a place for the index.
 *
 * @param const struct sum_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_float_sum(const struct sum_case *test) {
  float probabilities[SUM_COUNT];
  for (size_t i = 0; i < SUM_COUNT; i++) {
    probabilities[i] = (float)test->probabilities[i];
  }
  float loss = 7;
  float loss_alone = 7;
  size_t refused = 7;
  enum loss_status status = loss_log_loss_bits_sumf(probabilities, test->happened, test->count, &loss, &refused);
  enum loss_status status_alone = loss_log_loss_bits_sumf(probabilities, test->happened, test->count, &loss_alone, NULL);
  bool is_right = unit_test_is_same_numberl((long double)loss, test->loss);
  int failure_count = unit_test_report("loss_log_loss_bits_sumf()", is_right && status == test->status && refused == test->refused, test->name);
  bool is_same = unit_test_is_same_numberf(loss_alone, loss);
  return failure_count + unit_test_report("loss_log_loss_bits_sumf() without a place for the index", is_same && status_alone == status, test->name);
}

/**
 * Compare the sum of some losses for long double with a case, also without a place for the index.
 *
 * @param const struct sum_case *test
 *   The case.
 *
 * @return int
 *   The number of failures.
 */
static int check_long_double_sum(const struct sum_case *test) {
  long double probabilities[SUM_COUNT];
  for (size_t i = 0; i < SUM_COUNT; i++) {
    probabilities[i] = test->probabilities[i];
  }
  long double loss = 7;
  long double loss_alone = 7;
  size_t refused = 7;
  enum loss_status status = loss_log_loss_bits_suml(probabilities, test->happened, test->count, &loss, &refused);
  enum loss_status status_alone = loss_log_loss_bits_suml(probabilities, test->happened, test->count, &loss_alone, NULL);
  bool is_right = unit_test_is_same_numberl(loss, test->loss);
  int failure_count = unit_test_report("loss_log_loss_bits_suml()", is_right && status == test->status && refused == test->refused, test->name);
  bool is_same = unit_test_is_same_numberl(loss_alone, loss);
  return failure_count + unit_test_report("loss_log_loss_bits_suml() without a place for the index", is_same && status_alone == status, test->name);
}

/**
 * Leave out each array and the place for the loss, for double.
 *
 * @return int
 *   The number of failures.
 */
static int check_missing_double(void) {
  const double probabilities[] = {1, 1};
  const bool happened[] = {true, true};
  double first = 7;
  size_t refused_first = 7;
  double second = 7;
  size_t refused_second = 7;
  size_t refused_third = 7;
  bool is_refused = (loss_log_loss_bits_sum(NULL, happened, 2, &first, &refused_first) == LOSS_BAD_ARGUMENT);
  is_refused = is_refused && loss_log_loss_bits_sum(probabilities, NULL, 2, &second, &refused_second) == LOSS_BAD_ARGUMENT;
  is_refused = is_refused && loss_log_loss_bits_sum(probabilities, happened, 2, NULL, &refused_third) == LOSS_BAD_ARGUMENT;
  bool is_cleared = isnan(first) && isnan(second);
  bool has_no_index = (refused_first == SIZE_MAX && refused_second == SIZE_MAX && refused_third == SIZE_MAX);
  return unit_test_report("loss_log_loss_bits_sum() without an array or a place for the loss", is_refused && is_cleared && has_no_index, "is refused");
}

/**
 * Leave out each array and the place for the loss, for float.
 *
 * @return int
 *   The number of failures.
 */
static int check_missing_float(void) {
  const float probabilities[] = {1, 1};
  const bool happened[] = {true, true};
  float first = 7;
  size_t refused_first = 7;
  float second = 7;
  size_t refused_second = 7;
  size_t refused_third = 7;
  bool is_refused = (loss_log_loss_bits_sumf(NULL, happened, 2, &first, &refused_first) == LOSS_BAD_ARGUMENT);
  is_refused = is_refused && loss_log_loss_bits_sumf(probabilities, NULL, 2, &second, &refused_second) == LOSS_BAD_ARGUMENT;
  is_refused = is_refused && loss_log_loss_bits_sumf(probabilities, happened, 2, NULL, &refused_third) == LOSS_BAD_ARGUMENT;
  bool is_cleared = isnan(first) && isnan(second);
  bool has_no_index = (refused_first == SIZE_MAX && refused_second == SIZE_MAX && refused_third == SIZE_MAX);
  return unit_test_report("loss_log_loss_bits_sumf() without an array or a place for the loss", is_refused && is_cleared && has_no_index, "is refused");
}

/**
 * Leave out each array and the place for the loss, for long double.
 *
 * @return int
 *   The number of failures.
 */
static int check_missing_long_double(void) {
  const long double probabilities[] = {1, 1};
  const bool happened[] = {true, true};
  long double first = 7;
  size_t refused_first = 7;
  long double second = 7;
  size_t refused_second = 7;
  size_t refused_third = 7;
  bool is_refused = (loss_log_loss_bits_suml(NULL, happened, 2, &first, &refused_first) == LOSS_BAD_ARGUMENT);
  is_refused = is_refused && loss_log_loss_bits_suml(probabilities, NULL, 2, &second, &refused_second) == LOSS_BAD_ARGUMENT;
  is_refused = is_refused && loss_log_loss_bits_suml(probabilities, happened, 2, NULL, &refused_third) == LOSS_BAD_ARGUMENT;
  bool is_cleared = isnan(first) && isnan(second);
  bool has_no_index = (refused_first == SIZE_MAX && refused_second == SIZE_MAX && refused_third == SIZE_MAX);
  return unit_test_report("loss_log_loss_bits_suml() without an array or a place for the loss", is_refused && is_cleared && has_no_index, "is refused");
}

/**
 * How many predictions the check of a long array has. It is a power of 2, so the sum of as many
 * equal numbers is exact.
 */
#define MANY_PREDICTIONS 1048576

/**
 * Check a million equal predictions for float. A sum that is kept in a float loses many digits
 * there.
 *
 * @return int
 *   The number of failures.
 */
static int check_many_predictions(void) {
  static float probabilities[MANY_PREDICTIONS];
  static bool happened[MANY_PREDICTIONS];
  for (size_t i = 0; i < MANY_PREDICTIONS; i++) {
    probabilities[i] = 0.1F;
  }
  float one = loss_log_loss_bitsf(false, 0.1F);
  float loss = 0.0F;
  enum loss_status status = loss_log_loss_bits_sumf(probabilities, happened, MANY_PREDICTIONS, &loss, NULL);
  int failure_count = unit_test_report("loss_log_loss_bits_sumf() of a million predictions", status == LOSS_OK, "works");
  return failure_count + unit_test_valuef("the log loss of a million predictions", loss, one * MANY_PREDICTIONS, 0.0F);
}

/** {@inheritdoc} */
int run_log_loss_unit_tests(void) {
  int failure_count = check_many_predictions();
  failure_count += check_missing_double();
  failure_count += check_missing_float();
  failure_count += check_missing_long_double();
  for (size_t i = 0; i < sizeof(one_cases) / sizeof(one_cases[0]); i++) {
    failure_count += check_double_loss(&one_cases[i]);
    failure_count += check_float_loss(&one_cases[i]);
    failure_count += check_long_double_loss(&one_cases[i]);
  }
  for (size_t i = 0; i < sizeof(sum_cases) / sizeof(sum_cases[0]); i++) {
    failure_count += check_double_sum(&sum_cases[i]);
    failure_count += check_float_sum(&sum_cases[i]);
    failure_count += check_long_double_sum(&sum_cases[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
