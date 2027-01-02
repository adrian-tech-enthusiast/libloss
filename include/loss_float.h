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
 * @file loss_float.h
 * @brief The functions of loss.h for floats.
 *
 * Each function does what the one without the suffix f does, and that one says more about it. The
 * formulas and their sources stand there too.
 */

#ifndef LOSS_FLOAT_H
#define LOSS_FLOAT_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <activation_float.h>
#include <allocator_overlap.h>
#include <allocator_size.h>
#include <num.h>
#include <num_float.h>
#include "loss_status_codes.h"

/**
 * What libloss assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "libloss needs the usual float of 32 bits (IEEE 754): its results would be rounded in another way");

/**
 * Calculate the quadratic loss of one prediction.
 *
 * @param float prediction
 *   The prediction.
 * @param float target
 *   The right answer.
 *
 * @return float
 *   The quadratic loss.
 */
static inline float loss_quadraticf(float prediction, float target) {
  float difference = target - prediction;
  return 0.5F * difference * difference;
}

/**
 * Calculate the quadratic loss of one prediction, and its derivative with respect to the
 * prediction.
 *
 * @param float prediction
 *   The prediction.
 * @param float target
 *   The right answer.
 * @param float *derivative_out
 *   Receives the derivative. It must not be NULL: the answer has no way to refuse one.
 *
 * @return float
 *   The quadratic loss.
 */
static inline float loss_quadratic_with_derivativef(float prediction, float target, float *derivative_out) {
  *derivative_out = prediction - target;
  return loss_quadraticf(prediction, target);
}

/**
 * Tell whether a loss of two arrays can be calculated: the arrays are there, they can have so many
 * numbers, and the gradient shares nothing with the targets and the loss, and all or nothing with
 * the predictions.
 *
 * @param const float *predictions
 *   The predictions.
 * @param const float *targets
 *   The right answers.
 * @param const float *gradient_out
 *   The place for the gradient.
 * @param size_t count
 *   How many of each there are.
 * @param const float *loss_out
 *   The place for the loss.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool loss_internal_can_comparef(const float *predictions, const float *targets, const float *gradient_out, size_t count, const float *loss_out) {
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
 * @param float *loss_out
 *   Receives NaN.
 *
 * @return enum loss_status
 *   The same status, for a return.
 */
static inline enum loss_status loss_internal_refusef(enum loss_status status, float *loss_out) {
  *loss_out = (float)NAN;
  return status;
}

/**
 * Calculate half the sum of the squared errors of some predictions: the sum of loss_quadraticf()
 * over all of them.
 *
 * @param const float *predictions
 *   The predictions.
 * @param const float *targets
 *   The right answers.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param float *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no prediction or more than an array can
 *   have. The loss is NaN then.
 *   LOSS_NOT_FINITE when a prediction or a target is NaN or infinite, or the difference of the two
 *   is too large for the type. The loss is NaN then.
 */
static inline enum loss_status loss_half_squared_error_sumf(const float *predictions, const float *targets, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*predictions)));
  if (predictions == NULL || targets == NULL || !has_count) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }
  double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (!num_is_finitef(predictions[i] - targets[i])) {
      return loss_internal_refusef(LOSS_NOT_FINITE, loss_out);
    }
    sum += (double)loss_quadraticf(predictions[i], targets[i]);
  }
  *loss_out = (float)sum;
  return LOSS_OK;
}

/**
 * Calculate half the sum of the squared errors of some predictions, and its gradient.
 *
 * @param const float *predictions
 *   The predictions.
 * @param const float *targets
 *   The right answers.
 * @param float *gradient_out
 *   Receives the derivative with respect to each prediction. It may be the array of the
 *   predictions.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_half_squared_error_sum_with_gradientf(const float *predictions, const float *targets, float *gradient_out, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!loss_internal_can_comparef(predictions, targets, gradient_out, count, loss_out)) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }

  // The loss is calculated first, because the gradient may be written over the predictions.
  float loss;
  enum loss_status status = loss_half_squared_error_sumf(predictions, targets, count, &loss);
  if (status != LOSS_OK) {
    num_fillf((float)NAN, gradient_out, count);
    return loss_internal_refusef(status, loss_out);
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
 * @param const float *predictions
 *   The predictions.
 * @param const float *targets
 *   The right answers.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_mean_squared_errorf(const float *predictions, const float *targets, size_t count, float *loss_out) {
  enum loss_status status = loss_half_squared_error_sumf(predictions, targets, count, loss_out);
  if (status != LOSS_OK) {
    return status;
  }

  // Twice the half of it. A doubled number has the same digits.
  *loss_out = 2 * *loss_out / (float)count;
  return LOSS_OK;
}

/**
 * Calculate the mean of the squared errors of some predictions, and its gradient.
 *
 * @param const float *predictions
 *   The predictions.
 * @param const float *targets
 *   The right answers.
 * @param float *gradient_out
 *   Receives the derivative with respect to each prediction, which is infinite when twice the error
 *   doesn't fit into the type. It may be the array of the predictions.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_mean_squared_error_with_gradientf(const float *predictions, const float *targets, float *gradient_out, size_t count, float *loss_out) {
  enum loss_status status = loss_half_squared_error_sum_with_gradientf(predictions, targets, gradient_out, count, loss_out);
  if (status != LOSS_OK) {
    return status;
  }

  // Twice the half of it, and the same for each derivative. A doubled number has the same digits.
  *loss_out = 2 * *loss_out / (float)count;
  for (size_t i = 0; i < count; i++) {
    gradient_out[i] = 2 * gradient_out[i] / (float)count;
  }
  return LOSS_OK;
}

/**
 * Give the probability that a target gives to the class that the logit speaks against; a step
 * of the binary cross-entropy.
 *
 * @param float logit
 *   The logit.
 * @param float target
 *   The probability of class 1.
 *
 * @return float
 *   1 - target for a logit above 0, otherwise the target.
 */
static inline float loss_internal_missed_probabilityf(float logit, float target) {
  return (logit > 0) ? 1 - target : target;
}

/**
 * Calculate the binary cross-entropy loss.
 *
 * @param float logit
 *   The prediction: the raw score before the sigmoid.
 * @param float target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return float
 *   The loss; NaN for a target outside the range [0, 1].
 */
static inline float loss_binary_cross_entropyf(float logit, float target) {
  if (!num_is_probabilityf(target)) {
    return (float)NAN;
  }
  float absolute_logit = fabsf(logit);
  float missed_probability = loss_internal_missed_probabilityf(logit, target);
  float linear_term = num_weighf(absolute_logit, missed_probability);

  // This exponential is at most 1. log1pf() keeps the digits of a tiny one.
  float exponential = expf(-absolute_logit);
  return linear_term + log1pf(exponential);
}

/**
 * Calculate the binary cross-entropy loss, and its derivative with respect to the logit.
 *
 * @param float logit
 *   The prediction: the raw score before the sigmoid.
 * @param float target
 *   The right answer: the probability of class 1, in the range [0, 1].
 * @param float *derivative_out
 *   Receives the derivative; NaN for a target outside the range [0, 1]. It must not be NULL: the
 *   answer has no way to refuse one.
 *
 * @return float
 *   The loss; NaN for a target outside the range [0, 1].
 */
static inline float loss_binary_cross_entropy_with_derivativef(float logit, float target, float *derivative_out) {
  if (!num_is_probabilityf(target)) {
    *derivative_out = (float)NAN;
    return (float)NAN;
  }
  float absolute_logit = fabsf(logit);
  float missed_probability = loss_internal_missed_probabilityf(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  float missed_prediction = activation_sigmoidf(-absolute_logit);
  *derivative_out = (logit > 0) ? missed_probability - missed_prediction : missed_prediction - missed_probability;
  return loss_binary_cross_entropyf(logit, target);
}

/**
 * Add up the exponentials of some logits, each less the largest one, and leave out the one of the
 * largest itself; a step of the two softmax losses.
 *
 * Without that difference, expf() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33. The one that is left out
 * is 1, and the loss adds it with log1p(). So a sum that is far below 1 keeps its digits.
 *
 * @param float largest
 *   The largest logit, which is finite.
 * @param const float *logits
 *   The logits.
 * @param size_t count
 *   How many there are.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_exponential_sum_without_largestf(float largest, const float *logits, size_t count) {
  size_t largest_count = 0;

  // A float would lose too much of the sum for a million classes.
  double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (logits[i] == largest) {
      largest_count++;
    } else {
      sum += (double)expf(logits[i] - largest);
    }
  }

  // Of several largest ones, only one is left out.
  return sum + (double)(largest_count - 1);
}

/**
 * Calculate the softmax cross-entropy loss for one target class.
 *
 * @param size_t target_class
 *   The right answer: the index of the class, counted from 0.
 * @param const float *logits
 *   The raw scores before the softmax, one for each class.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_softmax_cross_entropyf(size_t target_class, const float *logits, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }

  // No class fits a count of 0, so that one is refused here too.
  bool has_class = (target_class < count && allocator_is_possible(count, sizeof(*logits)));
  if (logits == NULL || !has_class) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }
  float largest = num_largestf(logits, count);
  if (!num_is_finitef(largest)) {
    return loss_internal_refusef(LOSS_NOT_FINITE, loss_out);
  }
  double sum = loss_internal_exponential_sum_without_largestf(largest, logits, count);
  double distance = (double)largest - (double)logits[target_class];
  *loss_out = (float)(log1p(sum) + distance);
  return LOSS_OK;
}

/**
 * Give the probability of all classes but the target; a step of the derivative below.
 *
 * @param size_t target_class
 *   The class that is left out.
 * @param const float *probabilities
 *   The probabilities.
 * @param size_t count
 *   How many there are.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_probability_without_targetf(size_t target_class, const float *probabilities, size_t count) {
  // Only a probability close to 1 loses digits in this difference. The others need no sum.
  if (probabilities[target_class] < 0.5F) {
    return 1 - (double)probabilities[target_class];
  }

  // A float would lose too much of the sum for a million classes.
  double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (i != target_class) {
      sum += (double)probabilities[i];
    }
  }
  return sum;
}

/**
 * Calculate the softmax cross-entropy loss for one target class, and its gradient.
 *
 * @param size_t target_class
 *   The right answer: the index of the class, counted from 0.
 * @param const float *logits
 *   The raw scores before the softmax, one for each class.
 * @param float *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_softmax_cross_entropy_with_gradientf(size_t target_class, const float *logits, float *gradient_out, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }

  // The loss is calculated first, because the gradient may be written over the logits.
  float loss;
  enum loss_status status = loss_softmax_cross_entropyf(target_class, logits, count, &loss);

  // The size of the gradient is only calculated for a count that an array can have.
  bool is_refused = (status == LOSS_BAD_ARGUMENT || allocator_are_overlapping(loss_out, sizeof(*loss_out), gradient_out, count * sizeof(*gradient_out)));
  if (is_refused || activation_softmaxf(logits, gradient_out, count) == ACTIVATION_BAD_ARGUMENT) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (status != LOSS_OK) {
    // The softmax has no answer either, and has written NaN already.
    return loss_internal_refusef(status, loss_out);
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  double other_probability = loss_internal_probability_without_targetf(target_class, gradient_out, count);
  gradient_out[target_class] = (float)(0 - other_probability);
  *loss_out = loss;
  return LOSS_OK;
}

/**
 * Add up the losses of all classes, each one times its probability.
 *
 * @param float largest
 *   The largest logit, which is a finite number.
 * @param const float *logits
 *   The logits.
 * @param const float *targets
 *   The probability of each class.
 * @param size_t count
 *   How many classes there are.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_sum_class_lossesf(float largest, const float *logits, const float *targets, size_t count) {
  double sum = loss_internal_exponential_sum_without_largestf(largest, logits, count);
  double log_sum = log1p(sum);
  double loss = 0;
  for (size_t i = 0; i < count; i++) {
    double distance = (double)largest - (double)logits[i];
    loss += num_weigh(log_sum + distance, (double)targets[i]);
  }
  return loss;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution.
 *
 * @param const float *logits
 *   The raw scores before the softmax, one for each class.
 * @param const float *targets
 *   The right answer: a probability for each class, each one in the range [0, 1]. They need not add
 *   up to 1.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_softmax_cross_entropy_distributionf(const float *logits, const float *targets, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*logits)));
  if (logits == NULL || targets == NULL || !has_count) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (!num_are_probabilitiesf(targets, count)) {
    return loss_internal_refusef(LOSS_NO_PROBABILITY, loss_out);
  }
  float largest = num_largestf(logits, count);
  if (!num_is_finitef(largest)) {
    return loss_internal_refusef(LOSS_NOT_FINITE, loss_out);
  }
  *loss_out = (float)loss_internal_sum_class_lossesf(largest, logits, targets, count);
  return LOSS_OK;
}

/**
 * Find the class of a target distribution that has only one: a single 1 between zeros.
 *
 * @param const float *targets
 *   The probabilities of the classes.
 * @param size_t count
 *   How many there are.
 *
 * @return size_t
 *   The index of the class, counted from 0. The count when another class has a part, or no class
 *   has a 1.
 */
static inline size_t loss_internal_find_only_classf(const float *targets, size_t count) {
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
 * @param const float *targets
 *   The probabilities that would be right.
 * @param float *gradient
 *   The probabilities, which become the gradient.
 * @param size_t count
 *   How many there are.
 */
static inline void loss_internal_subtract_targetsf(const float *targets, float *gradient, size_t count) {
  double target_sum = num_sumf(targets, count);
  for (size_t i = 0; i < count; i++) {
    double scaled_probability = target_sum * (double)gradient[i];
    gradient[i] = (float)(scaled_probability - (double)targets[i]);
  }
}

/**
 * Write the loss of a row against a target distribution, and its gradient. The caller has looked at
 * the arrays already.
 *
 * The loss and the softmax both say whether the logits have an answer. Each of them is asked, so a
 * refusal of one alone is no answer either.
 *
 * @param const float *logits
 *   The logits.
 * @param const float *targets
 *   The target of each class.
 * @param float *gradient_out
 *   Receives the derivative with respect to each logit.
 * @param size_t count
 *   How many classes there are.
 * @param float *loss_out
 *   Receives the loss, which is NaN after a refusal.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when there is no class.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The gradient is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer. The gradient is NaN then.
 */
static inline enum loss_status loss_internal_write_loss_and_gradientf(const float *logits, const float *targets, float *gradient_out, size_t count, float *loss_out) {
  // The loss is calculated first, because the gradient may be written over the logits.
  float loss;
  enum loss_status status = loss_softmax_cross_entropy_distributionf(logits, targets, count, &loss);
  if (status == LOSS_BAD_ARGUMENT) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (status == LOSS_NO_PROBABILITY) {
    num_fillf((float)NAN, gradient_out, count);
    return loss_internal_refusef(LOSS_NO_PROBABILITY, loss_out);
  }
  if (activation_softmaxf(logits, gradient_out, count) != ACTIVATION_OK) {
    num_fillf((float)NAN, gradient_out, count);
    return loss_internal_refusef(LOSS_NOT_FINITE, loss_out);
  }
  loss_internal_subtract_targetsf(targets, gradient_out, count);
  *loss_out = loss;
  return status;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution, and its gradient.
 *
 * For a row with a single 1, it does what loss_softmax_cross_entropy_with_gradientf() does, so the
 * gradient of a prediction that is sure and right has all its digits.
 *
 * @param const float *logits
 *   The raw scores before the softmax, one for each class.
 * @param const float *targets
 *   The right answer: a probability for each class, each one in the range [0, 1]. They need not add
 *   up to 1.
 * @param float *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_softmax_cross_entropy_distribution_with_gradientf(const float *logits, const float *targets, float *gradient_out, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!loss_internal_can_comparef(logits, targets, gradient_out, count, loss_out)) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }
  size_t only_class = loss_internal_find_only_classf(targets, count);
  if (only_class < count) {
    return loss_softmax_cross_entropy_with_gradientf(only_class, logits, gradient_out, count, loss_out);
  }

  return loss_internal_write_loss_and_gradientf(logits, targets, gradient_out, count, loss_out);
}

/**
 * Calculate the log loss of one prediction in natural units.
 *
 * @param bool happened
 *   Whether it happened.
 * @param float probability
 *   The probability that the prediction gave to it, in the range [0, 1].
 *
 * @return float
 *   The loss: 0 or more. It is infinite for something that the prediction had ruled out, and NaN
 *   for a number outside the range [0, 1].
 */
static inline float loss_log_lossf(bool happened, float probability) {
  if (!num_is_probabilityf(probability)) {
    return (float)NAN;
  }
  float given = happened ? probability : 1 - probability;

  // A minus in place of the 0 would give -0 for a prediction that was sure and right.
  return 0 - logf(given);
}

/**
 * Calculate the log loss of one prediction in bits.
 *
 * @param bool happened
 *   Whether it happened.
 * @param float probability
 *   The probability that the prediction gave to it, in the range [0, 1].
 *
 * @return float
 *   The loss: 0 or more. It is infinite for something that the prediction had ruled out, and NaN
 *   for a number outside the range [0, 1].
 */
static inline float loss_log_loss_bitsf(bool happened, float probability) {
  if (!num_is_probabilityf(probability)) {
    return (float)NAN;
  }
  float given = happened ? probability : 1 - probability;

  // A minus in place of the 0 would give -0 for a prediction that was sure and right.
  return 0 - log2f(given);
}

/**
 * Add up the log loss of some predictions in bits, until one has no finite loss; a step of the
 * function below.
 *
 * @param const float *probabilities
 *   The probability that each prediction gave.
 * @param const bool *happened
 *   Whether each one happened.
 * @param size_t count
 *   How many predictions there are.
 * @param float *sum_out
 *   Receives the sum, or the loss of the prediction that ended it.
 *
 * @return size_t
 *   The index of that prediction, counted from 0. The count when each loss is finite.
 */
static inline size_t loss_internal_add_bitsf(const float *probabilities, const bool *happened, size_t count, float *sum_out) {
  double sum = 0;
  for (size_t i = 0; i < count; i++) {
    float loss = loss_log_loss_bitsf(happened[i], probabilities[i]);
    if (!num_is_finitef(loss)) {
      *sum_out = loss;
      return i;
    }
    sum += (double)loss;
  }
  *sum_out = (float)sum;
  return count;
}

/**
 * Add up the log loss of some predictions in bits.
 *
 * @param const float *probabilities
 *   The probability that each prediction gave, in the range [0, 1].
 * @param const bool *happened
 *   Whether each one happened.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param float *loss_out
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
static inline enum loss_status loss_log_loss_bits_sumf(const float *probabilities, const bool *happened, size_t count, float *loss_out, size_t *refused_out) {
  if (refused_out != NULL) {
    *refused_out = SIZE_MAX;
  }
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*probabilities)));
  if (probabilities == NULL || happened == NULL || !has_count) {
    return loss_internal_refusef(LOSS_BAD_ARGUMENT, loss_out);
  }
  size_t refused = loss_internal_add_bitsf(probabilities, happened, count, loss_out);
  if (refused == count) {
    return LOSS_OK;
  }
  if (refused_out != NULL) {
    *refused_out = refused;
  }
  return isnan(*loss_out) ? LOSS_NO_PROBABILITY : LOSS_RULED_OUT;
}

#endif // LOSS_FLOAT_H
