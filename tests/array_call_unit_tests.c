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
 * @file array_call_unit_tests.c
 * @brief The tests of what all losses of an array have in common: where the place for
 *   the loss may be, and which counts they refuse.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <test.h>
#include "../include/loss.h"
#include "../include/loss_float.h"
#include "../include/loss_long_double.h"
#include "array_call_unit_tests.h"

/**
 * How many predictions a call has.
 */
#define PREDICTION_COUNT 3

/**
 * How many numbers its two arrays have together.
 */
#define NUMBER_COUNT (2 * PREDICTION_COUNT)

/**
 * The right class of the softmax loss against one class.
 */
#define TARGET_CLASS 1

/**
 * How many numbers the room around a gradient has: one before it and one behind it.
 */
#define ROOM_SIZE (PREDICTION_COUNT + 2)

/**
 * The predictions, and then the targets. All of them are probabilities too, so each loss has an
 * answer. Their sums have to be rounded.
 */
static const long double numbers[NUMBER_COUNT] = {0.7L, 0.3L, 0.9L, 0.2L, 0.5L, 0.1L};

/**
 * What happened, for the log loss.
 */
static const bool happened[PREDICTION_COUNT] = {true, false, true};

/**
 * A loss of two arrays for double.
 *
 * @param const double *predictions
 *   The predictions.
 * @param const double *targets
 *   The right answers.
 * @param size_t count
 *   How many of each there are.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
typedef enum loss_status (*double_loss_function)(const double *predictions, const double *targets, size_t count, double *loss_out);

/**
 * The same with a gradient.
 *
 * @param const double *predictions
 *   The predictions.
 * @param const double *targets
 *   The right answers.
 * @param double *gradient_out
 *   Receives the gradient.
 * @param size_t count
 *   How many of each there are.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
typedef enum loss_status (*double_gradient_function)(const double *predictions, const double *targets, double *gradient_out, size_t count, double *loss_out);

/**
 * A loss for double, alone and with its gradient.
 */
struct double_loss {

  /**
   * Its name.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The function for the loss alone.
   *
   * @var double_loss_function calculate.
   */
  double_loss_function calculate;

  /**
   * The function for both, or NULL for a loss without a gradient.
   *
   * @var double_gradient_function calculate_both.
   */
  double_gradient_function calculate_both;

  /**
   * Whether the loss alone stops at a first number that has no answer, and reads no other one.
   *
   * @var bool is_ending_early.
   */
  bool is_ending_early;
};

/**
 * Call the softmax loss against one class for double.
 *
 * @param const double *logits
 *   The logits.
 * @param const double *targets
 *   Not read.
 * @param size_t count
 *   How many classes there are.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_double_class(const double *logits, const double *targets, size_t count, double *loss_out) {
  (void)targets; // It has one class in their place.
  return loss_softmax_cross_entropy(TARGET_CLASS, logits, count, loss_out);
}

/**
 * Call the same with its gradient.
 *
 * @param const double *logits
 *   The logits.
 * @param const double *targets
 *   Not read.
 * @param double *gradient_out
 *   Receives the gradient.
 * @param size_t count
 *   How many classes there are.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_double_class_gradient(const double *logits, const double *targets, double *gradient_out, size_t count, double *loss_out) {
  (void)targets; // It has one class in their place.
  return loss_softmax_cross_entropy_with_gradient(TARGET_CLASS, logits, gradient_out, count, loss_out);
}

/**
 * Call the sum of the log loss for double.
 *
 * @param const double *probabilities
 *   The probabilities.
 * @param const double *targets
 *   Not read.
 * @param size_t count
 *   How many predictions there are.
 * @param double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_double_bits(const double *probabilities, const double *targets, size_t count, double *loss_out) {
  (void)targets; // It reads what happened in their place.
  return loss_log_loss_bits_sum(probabilities, happened, count, loss_out, NULL);
}

/**
 * Every loss of an array for double.
 */
static const struct double_loss double_losses[] = {
  {"loss_half_squared_error_sum()", loss_half_squared_error_sum, loss_half_squared_error_sum_with_gradient, true},
  {"loss_mean_squared_error()", loss_mean_squared_error, loss_mean_squared_error_with_gradient, true},
  {"loss_softmax_cross_entropy()", call_double_class, call_double_class_gradient, false},
  {"loss_softmax_cross_entropy_distribution()", loss_softmax_cross_entropy_distribution, loss_softmax_cross_entropy_distribution_with_gradient, true},
  {"loss_log_loss_bits_sum()", call_double_bits, NULL, true},
};

/**
 * Count the numbers of two arrays that aren't as they were, but for the place for the loss.
 *
 * @param const double *room
 *   The two arrays.
 * @param size_t loss_place
 *   The place for the loss.
 *
 * @return size_t
 *   How many there are.
 */
static size_t count_changed_doubles(const double *room, size_t loss_place) {
  size_t changed_count = 0;
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    changed_count += (i == loss_place || room[i] == (double)numbers[i]) ? 0 : 1;
  }
  return changed_count;
}

/**
 * Call a loss with its place at each number of its two arrays, and compare it with the one in a
 * place of its own.
 *
 * @param const struct double_loss *loss
 *   The loss.
 * @param bool has_gradient
 *   Whether the function with the gradient is called, and not the one for the loss alone.
 *
 * @return size_t
 *   The number of places that gave something else.
 */
static size_t count_wrong_double_places(const struct double_loss *loss, bool has_gradient) {
  double alone = 7;
  size_t wrong_count = 0;
  for (size_t i = 0; i <= NUMBER_COUNT; i++) {
    double room[NUMBER_COUNT];
    for (size_t j = 0; j < NUMBER_COUNT; j++) {
      room[j] = (double)numbers[j];
    }

    // The first call has a place of its own.
    double gradient[PREDICTION_COUNT];
    double *loss_out = (i == 0) ? &alone : &room[i - 1];
    enum loss_status status = has_gradient ? loss->calculate_both(room, &room[PREDICTION_COUNT], gradient, PREDICTION_COUNT, loss_out) : loss->calculate(room, &room[PREDICTION_COUNT], PREDICTION_COUNT, loss_out);
    size_t loss_place = (i == 0) ? NUMBER_COUNT : i - 1;
    wrong_count += (status == LOSS_OK && *loss_out == alone) ? 0 : 1;
    wrong_count += count_changed_doubles(room, loss_place);
  }
  return wrong_count;
}

/**
 * Call a loss with its place in the gradient, which is refused, and right beside it, which isn't.
 *
 * @param const struct double_loss *loss
 *   The loss.
 *
 * @return size_t
 *   The number of places that gave something else.
 */
static size_t count_wrong_double_gradients(const struct double_loss *loss) {
  double values[NUMBER_COUNT];
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    values[i] = (double)numbers[i];
  }
  size_t wrong_count = 0;
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    double room[ROOM_SIZE] = {7, 7, 7, 7, 7};
    enum loss_status status = loss->calculate_both(values, &values[PREDICTION_COUNT], &room[1], PREDICTION_COUNT, &room[i]);
    bool is_beside = (i == 0 || i == ROOM_SIZE - 1);
    if (is_beside) {
      wrong_count += (status == LOSS_OK && room[i] != 7) ? 0 : 1;
      continue;
    }
    size_t next = (i % PREDICTION_COUNT) + 1;
    wrong_count += (status == LOSS_BAD_ARGUMENT && isnan(room[i])) ? 0 : 1;
    wrong_count += (room[next] == 7) ? 0 : 1;
  }
  return wrong_count;
}

/**
 * Call a loss with a count that no array can have.
 *
 * @param const struct double_loss *loss
 *   The loss.
 * @param size_t count
 *   The count.
 *
 * @return bool
 *   true when each function of the loss refuses it, and only the loss is NaN; otherwise false.
 */
static bool is_refusing_double_count(const struct double_loss *loss, size_t count) {
  double values[NUMBER_COUNT];
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    values[i] = (double)numbers[i];
  }
  double first_loss = 7;
  double second_loss = (double)NAN;
  double gradient = 7;
  enum loss_status status = loss->calculate(values, &values[PREDICTION_COUNT], count, &first_loss);
  enum loss_status gradient_status = LOSS_BAD_ARGUMENT;
  if (loss->calculate_both != NULL) {
    second_loss = 7;
    gradient_status = loss->calculate_both(values, &values[PREDICTION_COUNT], &gradient, count, &second_loss);
  }
  bool is_refused = (status == LOSS_BAD_ARGUMENT && gradient_status == LOSS_BAD_ARGUMENT);
  bool has_nan = (isnan(first_loss) && isnan(second_loss));
  return is_refused && has_nan && gradient == 7;
}

/**
 * Check the counts that a loss takes.
 *
 * @param const struct double_loss *loss
 *   The loss.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_double_counts(const struct double_loss *loss) {
  size_t most = (size_t)PTRDIFF_MAX / sizeof(double);
  bool is_refused = is_refusing_double_count(loss, (size_t)(3 - 4));
  size_t failure_count = unit_test_report("a count that went below 0", "is refused", is_refused);
  is_refused = is_refusing_double_count(loss, most + 1);
  failure_count += unit_test_report("one number more than an array can have", "is refused", is_refused);
  is_refused = is_refusing_double_count(loss, (SIZE_MAX / sizeof(double)) + 2);
  failure_count += unit_test_report("a count whose bytes go round to a few", "is refused", is_refused);
  if (!loss->is_ending_early) {
    return failure_count;
  }

  // Nobody has so many numbers. The first one has no answer, so no other one is read.
  double nothing = (double)NAN;
  double result = 7;
  enum loss_status status = loss->calculate(&nothing, &nothing, most, &result);
  bool is_taken = (status == LOSS_NOT_FINITE || status == LOSS_NO_PROBABILITY);
  return failure_count + unit_test_report("the most numbers that an array can have", "are no mistake", is_taken);
}

/**
 * Check every loss of an array for double.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_double_losses(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(double_losses) / sizeof(double_losses[0]); i++) {
    const struct double_loss *loss = &double_losses[i];
    unit_test_begin_case(loss->name);
    size_t wrong_count = count_wrong_double_places(loss, false);
    failure_count += unit_test_size("places in its arrays that give another loss", wrong_count, 0);
    if (loss->calculate_both != NULL) {
      wrong_count = count_wrong_double_places(loss, true);
      failure_count += unit_test_size("places in its arrays that give another loss beside the gradient", wrong_count, 0);
      wrong_count = count_wrong_double_gradients(loss);
      failure_count += unit_test_size("places in the gradient that aren't refused, or beside it that are", wrong_count, 0);
    }
    failure_count += check_double_counts(loss);
    unit_test_end_case();
  }
  return failure_count;
}

/**
 * A loss of two arrays for float.
 *
 * @param const float *predictions
 *   The predictions.
 * @param const float *targets
 *   The right answers.
 * @param size_t count
 *   How many of each there are.
 * @param float *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
typedef enum loss_status (*float_loss_function)(const float *predictions, const float *targets, size_t count, float *loss_out);

/**
 * The same with a gradient.
 *
 * @param const float *predictions
 *   The predictions.
 * @param const float *targets
 *   The right answers.
 * @param float *gradient_out
 *   Receives the gradient.
 * @param size_t count
 *   How many of each there are.
 * @param float *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
typedef enum loss_status (*float_gradient_function)(const float *predictions, const float *targets, float *gradient_out, size_t count, float *loss_out);

/**
 * A loss for float, alone and with its gradient.
 */
struct float_loss {

  /**
   * Its name.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The function for the loss alone.
   *
   * @var float_loss_function calculate.
   */
  float_loss_function calculate;

  /**
   * The function for both, or NULL for a loss without a gradient.
   *
   * @var float_gradient_function calculate_both.
   */
  float_gradient_function calculate_both;

  /**
   * Whether the loss alone stops at a first number that has no answer, and reads no other one.
   *
   * @var bool is_ending_early.
   */
  bool is_ending_early;
};

/**
 * Call the softmax loss against one class for float.
 *
 * @param const float *logits
 *   The logits.
 * @param const float *targets
 *   Not read.
 * @param size_t count
 *   How many classes there are.
 * @param float *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_float_class(const float *logits, const float *targets, size_t count, float *loss_out) {
  (void)targets; // It has one class in their place.
  return loss_softmax_cross_entropyf(TARGET_CLASS, logits, count, loss_out);
}

/**
 * Call the same with its gradient.
 *
 * @param const float *logits
 *   The logits.
 * @param const float *targets
 *   Not read.
 * @param float *gradient_out
 *   Receives the gradient.
 * @param size_t count
 *   How many classes there are.
 * @param float *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_float_class_gradient(const float *logits, const float *targets, float *gradient_out, size_t count, float *loss_out) {
  (void)targets; // It has one class in their place.
  return loss_softmax_cross_entropy_with_gradientf(TARGET_CLASS, logits, gradient_out, count, loss_out);
}

/**
 * Call the sum of the log loss for float.
 *
 * @param const float *probabilities
 *   The probabilities.
 * @param const float *targets
 *   Not read.
 * @param size_t count
 *   How many predictions there are.
 * @param float *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_float_bits(const float *probabilities, const float *targets, size_t count, float *loss_out) {
  (void)targets; // It reads what happened in their place.
  return loss_log_loss_bits_sumf(probabilities, happened, count, loss_out, NULL);
}

/**
 * Every loss of an array for float.
 */
static const struct float_loss float_losses[] = {
  {"loss_half_squared_error_sumf()", loss_half_squared_error_sumf, loss_half_squared_error_sum_with_gradientf, true},
  {"loss_mean_squared_errorf()", loss_mean_squared_errorf, loss_mean_squared_error_with_gradientf, true},
  {"loss_softmax_cross_entropyf()", call_float_class, call_float_class_gradient, false},
  {"loss_softmax_cross_entropy_distributionf()", loss_softmax_cross_entropy_distributionf, loss_softmax_cross_entropy_distribution_with_gradientf, true},
  {"loss_log_loss_bits_sumf()", call_float_bits, NULL, true},
};

/**
 * Count the numbers of two arrays that aren't as they were, but for the place for the loss.
 *
 * @param const float *room
 *   The two arrays.
 * @param size_t loss_place
 *   The place for the loss.
 *
 * @return size_t
 *   How many there are.
 */
static size_t count_changed_floats(const float *room, size_t loss_place) {
  size_t changed_count = 0;
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    changed_count += (i == loss_place || room[i] == (float)numbers[i]) ? 0 : 1;
  }
  return changed_count;
}

/**
 * Call a loss with its place at each number of its two arrays, and compare it with the one in a
 * place of its own.
 *
 * @param const struct float_loss *loss
 *   The loss.
 * @param bool has_gradient
 *   Whether the function with the gradient is called, and not the one for the loss alone.
 *
 * @return size_t
 *   The number of places that gave something else.
 */
static size_t count_wrong_float_places(const struct float_loss *loss, bool has_gradient) {
  float alone = 7;
  size_t wrong_count = 0;
  for (size_t i = 0; i <= NUMBER_COUNT; i++) {
    float room[NUMBER_COUNT];
    for (size_t j = 0; j < NUMBER_COUNT; j++) {
      room[j] = (float)numbers[j];
    }

    // The first call has a place of its own.
    float gradient[PREDICTION_COUNT];
    float *loss_out = (i == 0) ? &alone : &room[i - 1];
    enum loss_status status = has_gradient ? loss->calculate_both(room, &room[PREDICTION_COUNT], gradient, PREDICTION_COUNT, loss_out) : loss->calculate(room, &room[PREDICTION_COUNT], PREDICTION_COUNT, loss_out);
    size_t loss_place = (i == 0) ? NUMBER_COUNT : i - 1;
    wrong_count += (status == LOSS_OK && *loss_out == alone) ? 0 : 1;
    wrong_count += count_changed_floats(room, loss_place);
  }
  return wrong_count;
}

/**
 * Call a loss with its place in the gradient, which is refused, and right beside it, which isn't.
 *
 * @param const struct float_loss *loss
 *   The loss.
 *
 * @return size_t
 *   The number of places that gave something else.
 */
static size_t count_wrong_float_gradients(const struct float_loss *loss) {
  float values[NUMBER_COUNT];
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    values[i] = (float)numbers[i];
  }
  size_t wrong_count = 0;
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    float room[ROOM_SIZE] = {7, 7, 7, 7, 7};
    enum loss_status status = loss->calculate_both(values, &values[PREDICTION_COUNT], &room[1], PREDICTION_COUNT, &room[i]);
    bool is_beside = (i == 0 || i == ROOM_SIZE - 1);
    if (is_beside) {
      wrong_count += (status == LOSS_OK && room[i] != 7) ? 0 : 1;
      continue;
    }
    size_t next = (i % PREDICTION_COUNT) + 1;
    wrong_count += (status == LOSS_BAD_ARGUMENT && isnan(room[i])) ? 0 : 1;
    wrong_count += (room[next] == 7) ? 0 : 1;
  }
  return wrong_count;
}

/**
 * Call a loss with a count that no array can have.
 *
 * @param const struct float_loss *loss
 *   The loss.
 * @param size_t count
 *   The count.
 *
 * @return bool
 *   true when each function of the loss refuses it, and only the loss is NaN; otherwise false.
 */
static bool is_refusing_float_count(const struct float_loss *loss, size_t count) {
  float values[NUMBER_COUNT];
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    values[i] = (float)numbers[i];
  }
  float first_loss = 7;
  float second_loss = (float)NAN;
  float gradient = 7;
  enum loss_status status = loss->calculate(values, &values[PREDICTION_COUNT], count, &first_loss);
  enum loss_status gradient_status = LOSS_BAD_ARGUMENT;
  if (loss->calculate_both != NULL) {
    second_loss = 7;
    gradient_status = loss->calculate_both(values, &values[PREDICTION_COUNT], &gradient, count, &second_loss);
  }
  bool is_refused = (status == LOSS_BAD_ARGUMENT && gradient_status == LOSS_BAD_ARGUMENT);
  bool has_nan = (isnan(first_loss) && isnan(second_loss));
  return is_refused && has_nan && gradient == 7;
}

/**
 * Check the counts that a loss takes.
 *
 * @param const struct float_loss *loss
 *   The loss.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_float_counts(const struct float_loss *loss) {
  size_t most = (size_t)PTRDIFF_MAX / sizeof(float);
  bool is_refused = is_refusing_float_count(loss, (size_t)(3 - 4));
  size_t failure_count = unit_test_report("a count that went below 0", "is refused", is_refused);
  is_refused = is_refusing_float_count(loss, most + 1);
  failure_count += unit_test_report("one number more than an array can have", "is refused", is_refused);
  is_refused = is_refusing_float_count(loss, (SIZE_MAX / sizeof(float)) + 2);
  failure_count += unit_test_report("a count whose bytes go round to a few", "is refused", is_refused);
  if (!loss->is_ending_early) {
    return failure_count;
  }

  // Nobody has so many numbers. The first one has no answer, so no other one is read.
  float nothing = (float)NAN;
  float result = 7;
  enum loss_status status = loss->calculate(&nothing, &nothing, most, &result);
  bool is_taken = (status == LOSS_NOT_FINITE || status == LOSS_NO_PROBABILITY);
  return failure_count + unit_test_report("the most numbers that an array can have", "are no mistake", is_taken);
}

/**
 * Check every loss of an array for float.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_float_losses(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(float_losses) / sizeof(float_losses[0]); i++) {
    const struct float_loss *loss = &float_losses[i];
    unit_test_begin_case(loss->name);
    size_t wrong_count = count_wrong_float_places(loss, false);
    failure_count += unit_test_size("places in its arrays that give another loss", wrong_count, 0);
    if (loss->calculate_both != NULL) {
      wrong_count = count_wrong_float_places(loss, true);
      failure_count += unit_test_size("places in its arrays that give another loss beside the gradient", wrong_count, 0);
      wrong_count = count_wrong_float_gradients(loss);
      failure_count += unit_test_size("places in the gradient that aren't refused, or beside it that are", wrong_count, 0);
    }
    failure_count += check_float_counts(loss);
    unit_test_end_case();
  }
  return failure_count;
}

/**
 * A loss of two arrays for long double.
 *
 * @param const long double *predictions
 *   The predictions.
 * @param const long double *targets
 *   The right answers.
 * @param size_t count
 *   How many of each there are.
 * @param long double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
typedef enum loss_status (*long_double_loss_function)(const long double *predictions, const long double *targets, size_t count, long double *loss_out);

/**
 * The same with a gradient.
 *
 * @param const long double *predictions
 *   The predictions.
 * @param const long double *targets
 *   The right answers.
 * @param long double *gradient_out
 *   Receives the gradient.
 * @param size_t count
 *   How many of each there are.
 * @param long double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
typedef enum loss_status (*long_double_gradient_function)(const long double *predictions, const long double *targets, long double *gradient_out, size_t count, long double *loss_out);

/**
 * A loss for long double, alone and with its gradient.
 */
struct long_double_loss {

  /**
   * Its name.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The function for the loss alone.
   *
   * @var long_double_loss_function calculate.
   */
  long_double_loss_function calculate;

  /**
   * The function for both, or NULL for a loss without a gradient.
   *
   * @var long_double_gradient_function calculate_both.
   */
  long_double_gradient_function calculate_both;

  /**
   * Whether the loss alone stops at a first number that has no answer, and reads no other one.
   *
   * @var bool is_ending_early.
   */
  bool is_ending_early;
};

/**
 * Call the softmax loss against one class for long double.
 *
 * @param const long double *logits
 *   The logits.
 * @param const long double *targets
 *   Not read.
 * @param size_t count
 *   How many classes there are.
 * @param long double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_long_double_class(const long double *logits, const long double *targets, size_t count, long double *loss_out) {
  (void)targets; // It has one class in their place.
  return loss_softmax_cross_entropyl(TARGET_CLASS, logits, count, loss_out);
}

/**
 * Call the same with its gradient.
 *
 * @param const long double *logits
 *   The logits.
 * @param const long double *targets
 *   Not read.
 * @param long double *gradient_out
 *   Receives the gradient.
 * @param size_t count
 *   How many classes there are.
 * @param long double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_long_double_class_gradient(const long double *logits, const long double *targets, long double *gradient_out, size_t count, long double *loss_out) {
  (void)targets; // It has one class in their place.
  return loss_softmax_cross_entropy_with_gradientl(TARGET_CLASS, logits, gradient_out, count, loss_out);
}

/**
 * Call the sum of the log loss for long double.
 *
 * @param const long double *probabilities
 *   The probabilities.
 * @param const long double *targets
 *   Not read.
 * @param size_t count
 *   How many predictions there are.
 * @param long double *loss_out
 *   Receives the loss.
 *
 * @return enum loss_status
 *   How it ended.
 */
static enum loss_status call_long_double_bits(const long double *probabilities, const long double *targets, size_t count, long double *loss_out) {
  (void)targets; // It reads what happened in their place.
  return loss_log_loss_bits_suml(probabilities, happened, count, loss_out, NULL);
}

/**
 * Every loss of an array for long double.
 */
static const struct long_double_loss long_double_losses[] = {
  {"loss_half_squared_error_suml()", loss_half_squared_error_suml, loss_half_squared_error_sum_with_gradientl, true},
  {"loss_mean_squared_errorl()", loss_mean_squared_errorl, loss_mean_squared_error_with_gradientl, true},
  {"loss_softmax_cross_entropyl()", call_long_double_class, call_long_double_class_gradient, false},
  {"loss_softmax_cross_entropy_distributionl()", loss_softmax_cross_entropy_distributionl, loss_softmax_cross_entropy_distribution_with_gradientl, true},
  {"loss_log_loss_bits_suml()", call_long_double_bits, NULL, true},
};

/**
 * Count the numbers of two arrays that aren't as they were, but for the place for the loss.
 *
 * @param const long double *room
 *   The two arrays.
 * @param size_t loss_place
 *   The place for the loss.
 *
 * @return size_t
 *   How many there are.
 */
static size_t count_changed_long_doubles(const long double *room, size_t loss_place) {
  size_t changed_count = 0;
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    changed_count += (i == loss_place || room[i] == numbers[i]) ? 0 : 1;
  }
  return changed_count;
}

/**
 * Call a loss with its place at each number of its two arrays, and compare it with the one in a
 * place of its own.
 *
 * @param const struct long_double_loss *loss
 *   The loss.
 * @param bool has_gradient
 *   Whether the function with the gradient is called, and not the one for the loss alone.
 *
 * @return size_t
 *   The number of places that gave something else.
 */
static size_t count_wrong_long_double_places(const struct long_double_loss *loss, bool has_gradient) {
  long double alone = 7;
  size_t wrong_count = 0;
  for (size_t i = 0; i <= NUMBER_COUNT; i++) {
    long double room[NUMBER_COUNT];
    for (size_t j = 0; j < NUMBER_COUNT; j++) {
      room[j] = numbers[j];
    }

    // The first call has a place of its own.
    long double gradient[PREDICTION_COUNT];
    long double *loss_out = (i == 0) ? &alone : &room[i - 1];
    enum loss_status status = has_gradient ? loss->calculate_both(room, &room[PREDICTION_COUNT], gradient, PREDICTION_COUNT, loss_out) : loss->calculate(room, &room[PREDICTION_COUNT], PREDICTION_COUNT, loss_out);
    size_t loss_place = (i == 0) ? NUMBER_COUNT : i - 1;
    wrong_count += (status == LOSS_OK && *loss_out == alone) ? 0 : 1;
    wrong_count += count_changed_long_doubles(room, loss_place);
  }
  return wrong_count;
}

/**
 * Call a loss with its place in the gradient, which is refused, and right beside it, which isn't.
 *
 * @param const struct long_double_loss *loss
 *   The loss.
 *
 * @return size_t
 *   The number of places that gave something else.
 */
static size_t count_wrong_long_double_gradients(const struct long_double_loss *loss) {
  long double values[NUMBER_COUNT];
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    values[i] = numbers[i];
  }
  size_t wrong_count = 0;
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    long double room[ROOM_SIZE] = {7, 7, 7, 7, 7};
    enum loss_status status = loss->calculate_both(values, &values[PREDICTION_COUNT], &room[1], PREDICTION_COUNT, &room[i]);
    bool is_beside = (i == 0 || i == ROOM_SIZE - 1);
    if (is_beside) {
      wrong_count += (status == LOSS_OK && room[i] != 7) ? 0 : 1;
      continue;
    }
    size_t next = (i % PREDICTION_COUNT) + 1;
    wrong_count += (status == LOSS_BAD_ARGUMENT && isnan(room[i])) ? 0 : 1;
    wrong_count += (room[next] == 7) ? 0 : 1;
  }
  return wrong_count;
}

/**
 * Call a loss with a count that no array can have.
 *
 * @param const struct long_double_loss *loss
 *   The loss.
 * @param size_t count
 *   The count.
 *
 * @return bool
 *   true when each function of the loss refuses it, and only the loss is NaN; otherwise false.
 */
static bool is_refusing_long_double_count(const struct long_double_loss *loss, size_t count) {
  long double values[NUMBER_COUNT];
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    values[i] = numbers[i];
  }
  long double first_loss = 7;
  long double second_loss = (long double)NAN;
  long double gradient = 7;
  enum loss_status status = loss->calculate(values, &values[PREDICTION_COUNT], count, &first_loss);
  enum loss_status gradient_status = LOSS_BAD_ARGUMENT;
  if (loss->calculate_both != NULL) {
    second_loss = 7;
    gradient_status = loss->calculate_both(values, &values[PREDICTION_COUNT], &gradient, count, &second_loss);
  }
  bool is_refused = (status == LOSS_BAD_ARGUMENT && gradient_status == LOSS_BAD_ARGUMENT);
  bool has_nan = (isnan(first_loss) && isnan(second_loss));
  return is_refused && has_nan && gradient == 7;
}

/**
 * Check the counts that a loss takes.
 *
 * @param const struct long_double_loss *loss
 *   The loss.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_long_double_counts(const struct long_double_loss *loss) {
  size_t most = (size_t)PTRDIFF_MAX / sizeof(long double);
  bool is_refused = is_refusing_long_double_count(loss, (size_t)(3 - 4));
  size_t failure_count = unit_test_report("a count that went below 0", "is refused", is_refused);
  is_refused = is_refusing_long_double_count(loss, most + 1);
  failure_count += unit_test_report("one number more than an array can have", "is refused", is_refused);
  is_refused = is_refusing_long_double_count(loss, (SIZE_MAX / sizeof(long double)) + 2);
  failure_count += unit_test_report("a count whose bytes go round to a few", "is refused", is_refused);
  if (!loss->is_ending_early) {
    return failure_count;
  }

  // Nobody has so many numbers. The first one has no answer, so no other one is read.
  long double nothing = (long double)NAN;
  long double result = 7;
  enum loss_status status = loss->calculate(&nothing, &nothing, most, &result);
  bool is_taken = (status == LOSS_NOT_FINITE || status == LOSS_NO_PROBABILITY);
  return failure_count + unit_test_report("the most numbers that an array can have", "are no mistake", is_taken);
}

/**
 * Check every loss of an array for long double.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_long_double_losses(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(long_double_losses) / sizeof(long_double_losses[0]); i++) {
    const struct long_double_loss *loss = &long_double_losses[i];
    unit_test_begin_case(loss->name);
    size_t wrong_count = count_wrong_long_double_places(loss, false);
    failure_count += unit_test_size("places in its arrays that give another loss", wrong_count, 0);
    if (loss->calculate_both != NULL) {
      wrong_count = count_wrong_long_double_places(loss, true);
      failure_count += unit_test_size("places in its arrays that give another loss beside the gradient", wrong_count, 0);
      wrong_count = count_wrong_long_double_gradients(loss);
      failure_count += unit_test_size("places in the gradient that aren't refused, or beside it that are", wrong_count, 0);
    }
    failure_count += check_long_double_counts(loss);
    unit_test_end_case();
  }
  return failure_count;
}

/** {@inheritdoc} */
size_t run_array_call_unit_tests(void) {
  return check_double_losses() + check_float_losses() + check_long_double_losses();
}
