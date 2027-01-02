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
 * @file loss_long_double.h
 * @brief The functions of loss.h for long doubles.
 *
 * Each function does what the one without the suffix l does, and that one says more about it. The
 * formulas and their sources stand there too.
 */

#ifndef LOSS_LONG_DOUBLE_H
#define LOSS_LONG_DOUBLE_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <activation_long_double.h>
#include <allocator_overlap.h>
#include <allocator_size.h>
#include <num_long_double.h>
#include "loss_status_codes.h"

/**
 * Calculate the quadratic loss of one prediction.
 *
 * @param long double prediction
 *   The prediction.
 * @param long double target
 *   The right answer.
 *
 * @return long double
 *   The quadratic loss.
 */
static inline long double loss_quadraticl(long double prediction, long double target) {
  long double difference = target - prediction;
  return 0.5L * difference * difference;
}

/**
 * Calculate the quadratic loss of one prediction, and its derivative with respect to the
 * prediction.
 *
 * @param long double prediction
 *   The prediction.
 * @param long double target
 *   The right answer.
 * @param long double *derivative_out
 *   Receives the derivative. It must not be NULL: the answer has no way to refuse one.
 *
 * @return long double
 *   The quadratic loss.
 */
static inline long double loss_quadratic_with_derivativel(long double prediction, long double target, long double *derivative_out) {
  *derivative_out = prediction - target;
  return loss_quadraticl(prediction, target);
}

/**
 * Tell whether a loss of two arrays can be calculated: the arrays are there, they can have so many
 * numbers, and the gradient shares nothing with the targets and the loss, and all or nothing with
 * the predictions.
 *
 * @param const long double *predictions
 *   The predictions.
 * @param const long double *targets
 *   The right answers.
 * @param const long double *gradient_out
 *   The place for the gradient.
 * @param size_t count
 *   How many of each there are.
 * @param const long double *loss_out
 *   The place for the loss.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool loss_internal_can_comparel(const long double *predictions, const long double *targets, const long double *gradient_out, size_t count, const long double *loss_out) {
  if (predictions == NULL || targets == NULL || gradient_out == NULL) {
    return false;
  }
  if (!allocator_is_possible(count, sizeof(*gradient_out))) {
    return false;
  }
  size_t size = count * sizeof(*gradient_out);
  if (allocator_are_overlapping(loss_out, sizeof(*loss_out), gradient_out, size)) {
    return false;
  }
  if (allocator_are_overlapping(targets, size, gradient_out, size)) {
    return false;
  }
  return predictions == gradient_out || !allocator_are_overlapping(predictions, size, gradient_out, size);
}

/**
 * Write NaN as the loss of a call that is refused. No function writes its loss before it has read
 * its arrays, because the place for the loss may be a part of one.
 *
 * @param enum loss_status status
 *   Why it is refused.
 * @param long double *loss_out
 *   Receives NaN.
 *
 * @return enum loss_status
 *   The same status, for a return.
 */
static inline enum loss_status loss_internal_refusel(enum loss_status status, long double *loss_out) {
  *loss_out = (long double)NAN;
  return status;
}

/**
 * Calculate half the sum of the squared errors of some predictions: the sum of loss_quadraticl()
 * over all of them.
 *
 * @param const long double *predictions
 *   The predictions.
 * @param const long double *targets
 *   The right answers.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no prediction or more than an array can
 *   have. The loss is NaN then.
 *   LOSS_NOT_FINITE when a prediction or a target is NaN or infinite, or the difference of the two
 *   is too large for the type. The loss is NaN then.
 */
static inline enum loss_status loss_half_squared_error_suml(const long double *predictions, const long double *targets, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*predictions)));
  if (predictions == NULL || targets == NULL || !has_count) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }
  long double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (!num_is_finitel(predictions[i] - targets[i])) {
      return loss_internal_refusel(LOSS_NOT_FINITE, loss_out);
    }
    sum += loss_quadraticl(predictions[i], targets[i]);
  }
  *loss_out = sum;
  return LOSS_OK;
}

/**
 * Calculate half the sum of the squared errors of some predictions, and its gradient.
 *
 * @param const long double *predictions
 *   The predictions.
 * @param const long double *targets
 *   The right answers.
 * @param long double *gradient_out
 *   Receives the derivative with respect to each prediction. It may be the array of the
 *   predictions.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no prediction or more than an array can
 *   have, or the gradient shares something with the targets or the loss, or only a part of the
 *   predictions. The loss is NaN then, and the gradient stays as it is.
 *   LOSS_NOT_FINITE when a prediction or a target is NaN or infinite, or the difference of the two
 *   is too large for the type. The loss and the gradient are NaN then.
 */
static inline enum loss_status loss_half_squared_error_sum_with_gradientl(const long double *predictions, const long double *targets, long double *gradient_out, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!loss_internal_can_comparel(predictions, targets, gradient_out, count, loss_out)) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }

  // The loss is calculated first, because the gradient may be written over the predictions.
  long double loss;
  enum loss_status status = loss_half_squared_error_suml(predictions, targets, count, &loss);
  if (status != LOSS_OK) {
    num_filll((long double)NAN, gradient_out, count);
    return loss_internal_refusel(status, loss_out);
  }
  for (size_t i = 0; i < count; i++) {
    gradient_out[i] = predictions[i] - targets[i];
  }
  *loss_out = loss;
  return LOSS_OK;
}

/**
 * Calculate the mean of the squared errors of some predictions.
 *
 * @param const long double *predictions
 *   The predictions.
 * @param const long double *targets
 *   The right answers.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when the sum of the squared errors doesn't fit into the
 *   type.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no prediction or more than an array can
 *   have. The loss is NaN then.
 *   LOSS_NOT_FINITE when a prediction or a target is NaN or infinite, or the difference of the two
 *   is too large for the type. The loss is NaN then.
 */
static inline enum loss_status loss_mean_squared_errorl(const long double *predictions, const long double *targets, size_t count, long double *loss_out) {
  enum loss_status status = loss_half_squared_error_suml(predictions, targets, count, loss_out);
  if (status != LOSS_OK) {
    return status;
  }

  // Twice the half of it. A doubled number has the same digits.
  *loss_out = 2 * *loss_out / (long double)count;
  return LOSS_OK;
}

/**
 * Calculate the mean of the squared errors of some predictions, and its gradient.
 *
 * @param const long double *predictions
 *   The predictions.
 * @param const long double *targets
 *   The right answers.
 * @param long double *gradient_out
 *   Receives the derivative with respect to each prediction, which is infinite when twice the error
 *   doesn't fit into the type. It may be the array of the predictions.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when the sum of the squared errors doesn't fit into the
 *   type.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no prediction or more than an array can
 *   have, or the gradient shares something with the targets or the loss, or only a part of the
 *   predictions. The loss is NaN then, and the gradient stays as it is.
 *   LOSS_NOT_FINITE when a prediction or a target is NaN or infinite, or the difference of the two
 *   is too large for the type. The loss and the gradient are NaN then.
 */
static inline enum loss_status loss_mean_squared_error_with_gradientl(const long double *predictions, const long double *targets, long double *gradient_out, size_t count, long double *loss_out) {
  enum loss_status status = loss_half_squared_error_sum_with_gradientl(predictions, targets, gradient_out, count, loss_out);
  if (status != LOSS_OK) {
    return status;
  }

  // Twice the half of it, and the same for each derivative. A doubled number has the same digits.
  *loss_out = 2 * *loss_out / (long double)count;
  for (size_t i = 0; i < count; i++) {
    gradient_out[i] = 2 * gradient_out[i] / (long double)count;
  }
  return LOSS_OK;
}

/**
 * Give the probability that a target gives to the class that the logit speaks against; a step
 * of the binary cross-entropy.
 *
 * @param long double logit
 *   The logit.
 * @param long double target
 *   The probability of class 1.
 *
 * @return long double
 *   1 - target for a logit above 0, otherwise the target.
 */
static inline long double loss_internal_missed_probabilityl(long double logit, long double target) {
  return (logit > 0) ? 1 - target : target;
}

/**
 * Calculate the binary cross-entropy loss.
 *
 * @param long double logit
 *   The prediction: the raw score before the sigmoid.
 * @param long double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return long double
 *   The loss; NaN for a target outside the range [0, 1].
 */
static inline long double loss_binary_cross_entropyl(long double logit, long double target) {
  if (!num_is_probabilityl(target)) {
    return (long double)NAN;
  }
  long double absolute_logit = fabsl(logit);
  long double missed_probability = loss_internal_missed_probabilityl(logit, target);
  long double linear_term = num_weighl(absolute_logit, missed_probability);

  // This exponential is at most 1. log1pl() keeps the digits of a tiny one.
  long double exponential = expl(-absolute_logit);
  return linear_term + log1pl(exponential);
}

/**
 * Calculate the binary cross-entropy loss, and its derivative with respect to the logit.
 *
 * @param long double logit
 *   The prediction: the raw score before the sigmoid.
 * @param long double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 * @param long double *derivative_out
 *   Receives the derivative; NaN for a target outside the range [0, 1]. It must not be NULL: the
 *   answer has no way to refuse one.
 *
 * @return long double
 *   The loss; NaN for a target outside the range [0, 1].
 */
static inline long double loss_binary_cross_entropy_with_derivativel(long double logit, long double target, long double *derivative_out) {
  if (!num_is_probabilityl(target)) {
    *derivative_out = (long double)NAN;
    return (long double)NAN;
  }
  long double absolute_logit = fabsl(logit);
  long double missed_probability = loss_internal_missed_probabilityl(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  long double missed_prediction = activation_sigmoidl(-absolute_logit);
  *derivative_out = (logit > 0) ? missed_probability - missed_prediction : missed_prediction - missed_probability;
  return loss_binary_cross_entropyl(logit, target);
}

/**
 * Add up the exponentials of some logits, each less the largest one, and leave out the one of the
 * largest itself; a step of the two softmax losses.
 *
 * Without that difference, expl() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33. The one that is left out
 * is 1, and the loss adds it with log1pl(). So a sum that is far below 1 keeps its digits.
 *
 * @param long double largest
 *   The largest logit, which is finite.
 * @param const long double *logits
 *   The logits.
 * @param size_t count
 *   How many there are.
 *
 * @return long double
 *   The sum.
 */
static inline long double loss_internal_exponential_sum_without_largestl(long double largest, const long double *logits, size_t count) {
  size_t largest_count = 0;
  long double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (logits[i] == largest) {
      largest_count++;
    } else {
      sum += expl(logits[i] - largest);
    }
  }

  // Of several largest ones, only one is left out.
  return sum + (long double)(largest_count - 1);
}

/**
 * Calculate the softmax cross-entropy loss for one target class.
 *
 * @param size_t target_class
 *   The right answer: the index of the class, counted from 0.
 * @param const long double *logits
 *   The raw scores before the softmax, one for each class.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type, as for a target whose
 *   logit is -infinity.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no such class, or there are more classes
 *   than an array can have. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropyl(size_t target_class, const long double *logits, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }

  // No class fits a count of 0, so that one is refused here too.
  bool has_class = (target_class < count && allocator_is_possible(count, sizeof(*logits)));
  if (logits == NULL || !has_class) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }
  long double largest = num_largestl(logits, count);
  if (!num_is_finitel(largest)) {
    return loss_internal_refusel(LOSS_NOT_FINITE, loss_out);
  }
  long double sum = loss_internal_exponential_sum_without_largestl(largest, logits, count);
  long double distance = largest - logits[target_class];
  *loss_out = log1pl(sum) + distance;
  return LOSS_OK;
}

/**
 * Give the probability of all classes but the target; a step of the derivative below.
 *
 * @param size_t target_class
 *   The class that is left out.
 * @param const long double *probabilities
 *   The probabilities.
 * @param size_t count
 *   How many there are.
 *
 * @return long double
 *   The sum.
 */
static inline long double loss_internal_probability_without_targetl(size_t target_class, const long double *probabilities, size_t count) {
  // Only a probability close to 1 loses digits in this difference. The others need no sum.
  if (probabilities[target_class] < 0.5L) {
    return 1 - probabilities[target_class];
  }
  long double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (i != target_class) {
      sum += probabilities[i];
    }
  }
  return sum;
}

/**
 * Calculate the softmax cross-entropy loss for one target class, and its gradient.
 *
 * @param size_t target_class
 *   The right answer: the index of the class, counted from 0.
 * @param const long double *logits
 *   The raw scores before the softmax, one for each class.
 * @param long double *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type, as for a target whose
 *   logit is -infinity.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no such class, there are more classes than
 *   an array can have, or the gradient shares something with the loss, or only a part of the
 *   logits. The loss is NaN then, and the gradient stays as it is.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss and the gradient are NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_with_gradientl(size_t target_class, const long double *logits, long double *gradient_out, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }

  // The loss is calculated first, because the gradient may be written over the logits.
  long double loss;
  enum loss_status status = loss_softmax_cross_entropyl(target_class, logits, count, &loss);

  // The size of the gradient is only calculated for a count that an array can have.
  bool is_refused = (status == LOSS_BAD_ARGUMENT || allocator_are_overlapping(loss_out, sizeof(*loss_out), gradient_out, count * sizeof(*gradient_out)));
  if (is_refused || activation_softmaxl(logits, gradient_out, count) == ACTIVATION_BAD_ARGUMENT) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (status != LOSS_OK) {
    // The softmax has no answer either, and has written NaN already.
    return loss_internal_refusel(status, loss_out);
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  long double other_probability = loss_internal_probability_without_targetl(target_class, gradient_out, count);
  gradient_out[target_class] = 0 - other_probability;
  *loss_out = loss;
  return LOSS_OK;
}

/**
 * Add up the losses of all classes, each one times its probability.
 *
 * @param long double largest
 *   The largest logit, which is a finite number.
 * @param const long double *logits
 *   The logits.
 * @param const long double *targets
 *   The probability of each class.
 * @param size_t count
 *   How many classes there are.
 *
 * @return long double
 *   The sum.
 */
static inline long double loss_internal_sum_class_lossesl(long double largest, const long double *logits, const long double *targets, size_t count) {
  long double sum = loss_internal_exponential_sum_without_largestl(largest, logits, count);
  long double log_sum = log1pl(sum);
  long double loss = 0;
  for (size_t i = 0; i < count; i++) {
    long double distance = largest - logits[i];
    loss += num_weighl(log_sum + distance, targets[i]);
  }
  return loss;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution.
 *
 * @param const long double *logits
 *   The raw scores before the softmax, one for each class.
 * @param const long double *targets
 *   The right answer: a probability for each class, each one in the range [0, 1]. They need not add
 *   up to 1.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type, as for a target above 0
 *   whose logit is -infinity.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no class or more than an array can have.
 *   The loss is NaN then.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distributionl(const long double *logits, const long double *targets, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*logits)));
  if (logits == NULL || targets == NULL || !has_count) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (!num_are_probabilitiesl(targets, count)) {
    return loss_internal_refusel(LOSS_NO_PROBABILITY, loss_out);
  }
  long double largest = num_largestl(logits, count);
  if (!num_is_finitel(largest)) {
    return loss_internal_refusel(LOSS_NOT_FINITE, loss_out);
  }
  *loss_out = loss_internal_sum_class_lossesl(largest, logits, targets, count);
  return LOSS_OK;
}

/**
 * Find the class of a target distribution that has only one: a single 1 between zeros.
 *
 * @param const long double *targets
 *   The probabilities of the classes.
 * @param size_t count
 *   How many there are.
 *
 * @return size_t
 *   The index of the class, counted from 0. The count when another class has a part, or no class
 *   has a 1.
 */
static inline size_t loss_internal_find_only_classl(const long double *targets, size_t count) {
  size_t only_class = count;
  for (size_t i = 0; i < count; i++) {
    if (targets[i] == 0) {
      continue;
    }
    if (only_class < count || targets[i] != 1) {
      return count;
    }
    only_class = i;
  }
  return only_class;
}

/**
 * Turn the probabilities of the classes into the gradient, by the formula of this part; a step of
 * the function below.
 *
 * @param const long double *targets
 *   The probabilities that would be right.
 * @param long double *gradient
 *   The probabilities, which become the gradient.
 * @param size_t count
 *   How many there are.
 */
static inline void loss_internal_subtract_targetsl(const long double *targets, long double *gradient, size_t count) {
  long double target_sum = num_suml(targets, count);
  for (size_t i = 0; i < count; i++) {
    long double scaled_probability = target_sum * gradient[i];
    gradient[i] = scaled_probability - targets[i];
  }
}

/**
 * Write the loss of a row against a target distribution, and its gradient. The caller has looked at
 * the arrays already.
 *
 * The loss and the softmax both say whether the logits have an answer. Each of them is asked, so a
 * refusal of one alone is no answer either.
 *
 * @param const long double *logits
 *   The logits.
 * @param const long double *targets
 *   The target of each class.
 * @param long double *gradient_out
 *   Receives the derivative with respect to each logit.
 * @param size_t count
 *   How many classes there are.
 * @param long double *loss_out
 *   Receives the loss, which is NaN after a refusal.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when there is no class.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The gradient is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer. The gradient is NaN then.
 */
static inline enum loss_status loss_internal_write_loss_and_gradientl(const long double *logits, const long double *targets, long double *gradient_out, size_t count, long double *loss_out) {
  // The loss is calculated first, because the gradient may be written over the logits.
  long double loss;
  enum loss_status status = loss_softmax_cross_entropy_distributionl(logits, targets, count, &loss);
  if (status == LOSS_BAD_ARGUMENT) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (status == LOSS_NO_PROBABILITY) {
    num_filll((long double)NAN, gradient_out, count);
    return loss_internal_refusel(LOSS_NO_PROBABILITY, loss_out);
  }
  if (activation_softmaxl(logits, gradient_out, count) != ACTIVATION_OK) {
    num_filll((long double)NAN, gradient_out, count);
    return loss_internal_refusel(LOSS_NOT_FINITE, loss_out);
  }
  loss_internal_subtract_targetsl(targets, gradient_out, count);
  *loss_out = loss;
  return status;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution, and its gradient.
 *
 * For a row with a single 1, it does what loss_softmax_cross_entropy_with_gradientl() does, so the
 * gradient of a prediction that is sure and right has all its digits.
 *
 * @param const long double *logits
 *   The raw scores before the softmax, one for each class.
 * @param const long double *targets
 *   The right answer: a probability for each class, each one in the range [0, 1]. They need not add
 *   up to 1.
 * @param long double *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type, as for a target above 0
 *   whose logit is -infinity.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no class or more than an array can have, or
 *   the gradient shares something with the targets or the loss, or only a part of the logits. The
 *   loss is NaN then, and the gradient stays as it is.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The loss and the gradient
 *   are NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss and the gradient are NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distribution_with_gradientl(const long double *logits, const long double *targets, long double *gradient_out, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!loss_internal_can_comparel(logits, targets, gradient_out, count, loss_out)) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }
  size_t only_class = loss_internal_find_only_classl(targets, count);
  if (only_class < count) {
    return loss_softmax_cross_entropy_with_gradientl(only_class, logits, gradient_out, count, loss_out);
  }

  return loss_internal_write_loss_and_gradientl(logits, targets, gradient_out, count, loss_out);
}

/**
 * Calculate the log loss of one prediction in natural units.
 *
 * @param bool happened
 *   Whether it happened.
 * @param long double probability
 *   The probability that the prediction gave to it, in the range [0, 1].
 *
 * @return long double
 *   The loss: 0 or more. It is infinite for something that the prediction had ruled out, and NaN
 *   for a number outside the range [0, 1].
 */
static inline long double loss_log_lossl(bool happened, long double probability) {
  if (!num_is_probabilityl(probability)) {
    return (long double)NAN;
  }
  long double given = happened ? probability : 1 - probability;

  // A minus in place of the 0 would give -0 for a prediction that was sure and right.
  return 0 - logl(given);
}

/**
 * Calculate the log loss of one prediction in bits.
 *
 * @param bool happened
 *   Whether it happened.
 * @param long double probability
 *   The probability that the prediction gave to it, in the range [0, 1].
 *
 * @return long double
 *   The loss: 0 or more. It is infinite for something that the prediction had ruled out, and NaN
 *   for a number outside the range [0, 1].
 */
static inline long double loss_log_loss_bitsl(bool happened, long double probability) {
  if (!num_is_probabilityl(probability)) {
    return (long double)NAN;
  }
  long double given = happened ? probability : 1 - probability;

  // A minus in place of the 0 would give -0 for a prediction that was sure and right.
  return 0 - log2l(given);
}

/**
 * Add up the log loss of some predictions in bits, until one has no finite loss; a step of the
 * function below.
 *
 * @param const long double *probabilities
 *   The probability that each prediction gave.
 * @param const bool *happened
 *   Whether each one happened.
 * @param size_t count
 *   How many predictions there are.
 * @param long double *sum_out
 *   Receives the sum, or the loss of the prediction that ended it.
 *
 * @return size_t
 *   The index of that prediction, counted from 0. The count when each loss is finite.
 */
static inline size_t loss_internal_add_bitsl(const long double *probabilities, const bool *happened, size_t count, long double *sum_out) {
  long double sum = 0;
  for (size_t i = 0; i < count; i++) {
    long double loss = loss_log_loss_bitsl(happened[i], probabilities[i]);
    if (!num_is_finitel(loss)) {
      *sum_out = loss;
      return i;
    }
    sum += loss;
  }
  *sum_out = sum;
  return count;
}

/**
 * Add up the log loss of some predictions in bits.
 *
 * @param const long double *probabilities
 *   The probability that each prediction gave, in the range [0, 1].
 * @param const bool *happened
 *   Whether each one happened.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param long double *loss_out
 *   Receives the loss.
 * @param size_t *refused_out
 *   Receives the index of the first prediction without a finite loss, counted from 0, or SIZE_MAX
 *   when there is none. It may be NULL.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when another pointer is NULL, or there is no prediction or more than an array
 *   can have. The loss is NaN then.
 *   LOSS_NO_PROBABILITY when a probability is outside the range [0, 1] or NaN. The loss is NaN
 *   then.
 *   LOSS_RULED_OUT when a prediction had ruled out what happened. The loss is infinite then.
 */
static inline enum loss_status loss_log_loss_bits_suml(const long double *probabilities, const bool *happened, size_t count, long double *loss_out, size_t *refused_out) {
  if (refused_out != NULL) {
    *refused_out = SIZE_MAX;
  }
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*probabilities)));
  if (probabilities == NULL || happened == NULL || !has_count) {
    return loss_internal_refusel(LOSS_BAD_ARGUMENT, loss_out);
  }
  size_t refused = loss_internal_add_bitsl(probabilities, happened, count, loss_out);
  if (refused == count) {
    return LOSS_OK;
  }
  if (refused_out != NULL) {
    *refused_out = refused;
  }
  return isnan(*loss_out) ? LOSS_NO_PROBABILITY : LOSS_RULED_OUT;
}

#endif // LOSS_LONG_DOUBLE_H
