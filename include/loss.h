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
 * @file loss.h
 * @brief The loss functions of neural networks, and their derivatives.
 *
 * There are six parts: the quadratic loss of one prediction, the squared errors of several ones,
 * the binary cross-entropy, the softmax cross-entropy against one class, the same against a
 * probability for each class, and the log loss. The cross-entropies are computed from the logits,
 * which are the scores before the sigmoid or the softmax: a probability that is rounded to 0 or 1
 * has lost the digits of the loss. The log loss is for a prediction that is given as a probability.
 *
 * - One call gives the loss and what a training needs of it: a function whose name ends in
 * _with_derivative for one number, and in _with_gradient for an array. The gradient has the
 * derivative with respect to each number of the array. So the two always belong to the same
 * prediction.
 * - The prediction comes before the right answer. Both can be numbers of one type, and the compiler
 * can't notice when they are swapped. Only the index of a class stands in front, as a single number
 * does in every function.
 * - A function for one number gives NaN when there is no answer: for an input that is NaN, and for
 * a target that isn't a probability.
 * - A function for an array says how it ended: loss_status_codes.h has every answer. After a
 * refusal the loss is NaN, so that no program goes on with the one from before. The loss is written
 * last, so its place may be a part of an array that is only read. Inside of the gradient, it is
 * refused.
 * - A function with internal in its name is a step of another one, and can change in each version.
 * Every other function is for callers.
 *
 * All of them are static inline: they are small and called often, so the compiler can place their
 * code where they are called. None keeps a state, so several threads can use them at the same time.
 *
 * The same functions for float are in loss_float.h, and those for long double in
 * loss_long_double.h. This header doesn't include them, because most programs calculate with double
 * alone.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning. MIT Press,
 *   section 6.2.2.
 */

#ifndef LOSS_H
#define LOSS_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <activation.h>
#include <allocator_overlap.h>
#include <allocator_size.h>
#include <num.h>
#include "loss_status_codes.h"

/**
 * What libloss assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libloss needs the usual double of 64 bits (IEEE 754): its results would be rounded in another way");

/**
 * Quadratic Loss Function.
 *
 * The quadratic loss function measures how far off a prediction is from the target, which is
 * the right answer. It is half of the squared error of this one prediction.
 *
 * 1. Definition:
 *    loss_quadratic(prediction, target) = (1/2) * (target - prediction)^2
 *
 * 2. The derivative with respect to the prediction:
 *    prediction - target
 *
 * @see https://www.deeplearningbook.org/contents/ml.html
 *   Deep Learning, section 5.1.4: the mean squared error, equation 5.4. This is one
 *   term of it, times 1/2.
 */

/**
 * Calculate the quadratic loss of one prediction.
 *
 * @param double prediction
 *   The prediction.
 * @param double target
 *   The right answer.
 *
 * @return double
 *   The quadratic loss.
 */
static inline double loss_quadratic(double prediction, double target) {
  double difference = target - prediction;
  return 0.5 * difference * difference;
}

/**
 * Calculate the quadratic loss of one prediction, and its derivative with respect to the
 * prediction.
 *
 * @param double prediction
 *   The prediction.
 * @param double target
 *   The right answer.
 * @param double *derivative_out
 *   Receives the derivative. It must not be NULL: the answer has no way to refuse one.
 *
 * @return double
 *   The quadratic loss.
 */
static inline double loss_quadratic_with_derivative(double prediction, double target, double *derivative_out) {
  *derivative_out = prediction - target;
  return loss_quadratic(prediction, target);
}

/**
 * Squared Errors of Several Predictions.
 *
 * There are two usual ways to make one loss out of the squared errors of n predictions. They have
 * their smallest value at the same place, but they are other numbers, and so are their gradients:
 * the mean is 2 / n times the half sum. So two trainings can only be compared when both have the
 * same one.
 *
 * 1. Definitions:
 *    half_squared_error_sum = (1/2) * sum_i (targets[i] - predictions[i])^2
 *    mean_squared_error     = (1/n) * sum_i (targets[i] - predictions[i])^2
 *
 * 2. Their derivatives with respect to predictions[i]:
 *    half_squared_error_sum: predictions[i] - targets[i]
 *    mean_squared_error:     (2/n) * (predictions[i] - targets[i])
 *
 * @see https://www.deeplearningbook.org/contents/ml.html
 *   Deep Learning, section 5.1.4: the mean squared error, equation 5.4.
 */

/**
 * Tell whether a loss of two arrays can be calculated: the arrays are there, they can have so many
 * numbers, and the gradient shares nothing with the targets and the loss, and all or nothing with
 * the predictions.
 *
 * @param const double *predictions
 *   The predictions.
 * @param const double *targets
 *   The right answers.
 * @param const double *gradient_out
 *   The place for the gradient.
 * @param size_t count
 *   How many of each there are.
 * @param const double *loss_out
 *   The place for the loss.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool loss_internal_can_compare(const double *predictions, const double *targets, const double *gradient_out, size_t count, const double *loss_out) {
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
 * @param double *loss_out
 *   Receives NaN.
 *
 * @return enum loss_status
 *   The same status, for a return.
 */
static inline enum loss_status loss_internal_refuse(enum loss_status status, double *loss_out) {
  *loss_out = (double)NAN;
  return status;
}

/**
 * Calculate half the sum of the squared errors of some predictions: the sum of loss_quadratic()
 * over all of them.
 *
 * @param const double *predictions
 *   The predictions.
 * @param const double *targets
 *   The right answers.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param double *loss_out
 *   Receives the loss, which is infinite when it doesn't fit into the type.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no prediction or more than an array can
 *   have. The loss is NaN then.
 *   LOSS_NOT_FINITE when a prediction or a target is NaN or infinite, or the difference of the two
 *   is too large for the type. The loss is NaN then.
 */
static inline enum loss_status loss_half_squared_error_sum(const double *predictions, const double *targets, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*predictions)));
  if (predictions == NULL || targets == NULL || !has_count) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }
  double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (!num_is_finite(predictions[i] - targets[i])) {
      return loss_internal_refuse(LOSS_NOT_FINITE, loss_out);
    }
    sum += loss_quadratic(predictions[i], targets[i]);
  }
  *loss_out = sum;
  return LOSS_OK;
}

/**
 * Calculate half the sum of the squared errors of some predictions, and its gradient.
 *
 * @param const double *predictions
 *   The predictions.
 * @param const double *targets
 *   The right answers.
 * @param double *gradient_out
 *   Receives the derivative with respect to each prediction. It may be the array of the
 *   predictions.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_half_squared_error_sum_with_gradient(const double *predictions, const double *targets, double *gradient_out, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!loss_internal_can_compare(predictions, targets, gradient_out, count, loss_out)) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }

  // The loss is calculated first, because the gradient may be written over the predictions.
  double loss;
  enum loss_status status = loss_half_squared_error_sum(predictions, targets, count, &loss);
  if (status != LOSS_OK) {
    num_fill((double)NAN, gradient_out, count);
    return loss_internal_refuse(status, loss_out);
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
 * @param const double *predictions
 *   The predictions.
 * @param const double *targets
 *   The right answers.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_mean_squared_error(const double *predictions, const double *targets, size_t count, double *loss_out) {
  enum loss_status status = loss_half_squared_error_sum(predictions, targets, count, loss_out);
  if (status != LOSS_OK) {
    return status;
  }

  // Twice the half of it. A doubled number has the same digits.
  *loss_out = 2 * *loss_out / (double)count;
  return LOSS_OK;
}

/**
 * Calculate the mean of the squared errors of some predictions, and its gradient.
 *
 * @param const double *predictions
 *   The predictions.
 * @param const double *targets
 *   The right answers.
 * @param double *gradient_out
 *   Receives the derivative with respect to each prediction, which is infinite when twice the error
 *   doesn't fit into the type. It may be the array of the predictions.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_mean_squared_error_with_gradient(const double *predictions, const double *targets, double *gradient_out, size_t count, double *loss_out) {
  enum loss_status status = loss_half_squared_error_sum_with_gradient(predictions, targets, gradient_out, count, loss_out);
  if (status != LOSS_OK) {
    return status;
  }

  // Twice the half of it, and the same for each derivative. A doubled number has the same digits.
  *loss_out = 2 * *loss_out / (double)count;
  for (size_t i = 0; i < count; i++) {
    gradient_out[i] = 2 * gradient_out[i] / (double)count;
  }
  return LOSS_OK;
}

/**
 * Binary Cross-Entropy Loss Function.
 *
 * The binary cross-entropy loss measures the difference between the
 * target and the probability that the sigmoid of the logit assigns to class 1.
 * It is the loss of binary classification problems trained on logits.
 *
 * 1. Definition:
 *    loss_binary_cross_entropy(logit, target)
 *      = -[target * log(sigmoid(logit)) + (1 - target) * log(1 - sigmoid(logit))]
 *
 * 2. The derivative with respect to the logit:
 *    sigmoid(logit) - target
 *
 * Many programs calculate the loss from the logit in this form:
 *
 *    loss = max(logit, 0) - logit * target + log(1 + exp(-|logit|))
 *
 * Here it has another one, for two reasons. For a logit above 0, the first two terms are nearly
 * equal when the target is close to 1, and their difference has few digits. It is the same as
 * (1 - target) * logit, where 1 - target is exact for such a target. And for an infinite logit,
 * it can be infinity less infinity, or infinity times 0, which have no answer.
 *
 * A logit above 0 speaks for class 1, and any other one for class 0. With w, the probability
 * that the target gives to the other class, which is 1 - target or target:
 *
 *    loss       = w * |logit| + log(1 + exp(-|logit|))
 *    derivative = w - sigmoid(-|logit|) for a logit above 0, and otherwise the same with
 *                 the other sign
 *
 * So a prediction that is sure and right has a small loss and a small derivative, and
 * neither is rounded to 0. No exponential is above 1, so every finite logit has a finite loss.
 *
 * In the first term, a w of 0 gives 0 for an infinite logit too. So such a logit gives what the
 * functions come closer and closer to: a loss of 0 when it is right, and an infinite one when it
 * isn't, or when the target is between 0 and 1.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.2: equations 6.24 to 6.26, for a target of 0 or 1. The
 *   section also says why the loss is computed from the logit.
 */

/**
 * Give the probability that a target gives to the class that the logit speaks against; a step
 * of the binary cross-entropy.
 *
 * @param double logit
 *   The logit.
 * @param double target
 *   The probability of class 1.
 *
 * @return double
 *   1 - target for a logit above 0, otherwise the target.
 */
static inline double loss_internal_missed_probability(double logit, double target) {
  return (logit > 0) ? 1 - target : target;
}

/**
 * Calculate the binary cross-entropy loss.
 *
 * @param double logit
 *   The prediction: the raw score before the sigmoid.
 * @param double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return double
 *   The loss; NaN for a target outside the range [0, 1].
 */
static inline double loss_binary_cross_entropy(double logit, double target) {
  if (!num_is_probability(target)) {
    return (double)NAN;
  }
  double absolute_logit = fabs(logit);
  double missed_probability = loss_internal_missed_probability(logit, target);
  double linear_term = num_weigh(absolute_logit, missed_probability);

  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  double exponential = exp(-absolute_logit);
  return linear_term + log1p(exponential);
}

/**
 * Calculate the binary cross-entropy loss, and its derivative with respect to the logit.
 *
 * @param double logit
 *   The prediction: the raw score before the sigmoid.
 * @param double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 * @param double *derivative_out
 *   Receives the derivative; NaN for a target outside the range [0, 1]. It must not be NULL: the
 *   answer has no way to refuse one.
 *
 * @return double
 *   The loss; NaN for a target outside the range [0, 1].
 */
static inline double loss_binary_cross_entropy_with_derivative(double logit, double target, double *derivative_out) {
  if (!num_is_probability(target)) {
    *derivative_out = (double)NAN;
    return (double)NAN;
  }
  double absolute_logit = fabs(logit);
  double missed_probability = loss_internal_missed_probability(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  double missed_prediction = activation_sigmoid(-absolute_logit);
  *derivative_out = (logit > 0) ? missed_probability - missed_prediction : missed_prediction - missed_probability;
  return loss_binary_cross_entropy(logit, target);
}

/**
 * Softmax Cross-Entropy Loss Function.
 *
 * The softmax cross-entropy loss measures the difference between the target class
 * and the probability distribution that the softmax of the logits assigns to every
 * class. It is the loss of multiclass classification problems trained on logits.
 *
 * 1. Definition:
 *    loss_softmax_cross_entropy(target_class, logits) = -log(softmax(logits)[target_class])
 *
 * 2. The gradient, which has the derivative with respect to each logit:
 *    softmax(logits) - onehot(target_class)
 *
 * Both are calculated in another form, which keeps the digits of a small result. With m,
 * the largest logit, and the sum of exp(logits[j] - m) over all classes but the one of m:
 *
 *    loss                   = log(1 + sum) + (m - logits[target_class])
 *    gradient[target_class] = -(the sum of the probabilities of all other classes)
 *
 * So a prediction that is sure and right has a small loss and a small gradient, and
 * neither is rounded to 0. No exponential is above 1. So the loss is finite as long as the
 * difference of two logits fits into the type.
 *
 * The loss doesn't take the logarithm of a probability: for the logits {1000, -1000} and the
 * class 1, the softmax is rounded to 0, whose logarithm is infinite, and the loss is 2000.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: the loss is equation 6.30 with the other sign,
 *   and the largest logit is subtracted as in equation 6.33.
 */

/**
 * Add up the exponentials of some logits, each less the largest one, and leave out the one of the
 * largest itself; a step of the two softmax losses.
 *
 * Without that difference, exp() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33. The one that is left out
 * is 1, and the loss adds it with log1p(). So a sum that is far below 1 keeps its digits.
 *
 * @param double largest
 *   The largest logit, which is finite.
 * @param const double *logits
 *   The logits.
 * @param size_t count
 *   How many there are.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_exponential_sum_without_largest(double largest, const double *logits, size_t count) {
  size_t largest_count = 0;
  double sum = 0;
  for (size_t i = 0; i < count; i++) {
    if (logits[i] == largest) {
      largest_count++;
    } else {
      sum += exp(logits[i] - largest);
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
 * @param const double *logits
 *   The raw scores before the softmax, one for each class.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_softmax_cross_entropy(size_t target_class, const double *logits, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }

  // No class fits a count of 0, so that one is refused here too.
  bool has_class = (target_class < count && allocator_is_possible(count, sizeof(*logits)));
  if (logits == NULL || !has_class) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }
  double largest = num_largest(logits, count);
  if (!num_is_finite(largest)) {
    return loss_internal_refuse(LOSS_NOT_FINITE, loss_out);
  }
  double sum = loss_internal_exponential_sum_without_largest(largest, logits, count);
  double distance = largest - logits[target_class];
  *loss_out = log1p(sum) + distance;
  return LOSS_OK;
}

/**
 * Give the probability of all classes but the target; a step of the derivative below.
 *
 * @param size_t target_class
 *   The class that is left out.
 * @param const double *probabilities
 *   The probabilities.
 * @param size_t count
 *   How many there are.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_probability_without_target(size_t target_class, const double *probabilities, size_t count) {
  // Only a probability close to 1 loses digits in this difference. The others need no sum.
  if (probabilities[target_class] < 0.5) {
    return 1 - probabilities[target_class];
  }
  double sum = 0;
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
 * @param const double *logits
 *   The raw scores before the softmax, one for each class.
 * @param double *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_softmax_cross_entropy_with_gradient(size_t target_class, const double *logits, double *gradient_out, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }

  // The loss is calculated first, because the gradient may be written over the logits.
  double loss;
  enum loss_status status = loss_softmax_cross_entropy(target_class, logits, count, &loss);

  // The size of the gradient is only calculated for a count that an array can have.
  bool is_refused = (status == LOSS_BAD_ARGUMENT || allocator_are_overlapping(loss_out, sizeof(*loss_out), gradient_out, count * sizeof(*gradient_out)));
  if (is_refused || activation_softmax(logits, gradient_out, count) == ACTIVATION_BAD_ARGUMENT) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (status != LOSS_OK) {
    // The softmax has no answer either, and has written NaN already.
    return loss_internal_refuse(status, loss_out);
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  double other_probability = loss_internal_probability_without_target(target_class, gradient_out, count);
  gradient_out[target_class] = 0 - other_probability;
  *loss_out = loss;
  return LOSS_OK;
}

/**
 * Softmax Cross-Entropy Against a Target Distribution Loss Function.
 *
 * The softmax cross-entropy against a target distribution measures the
 * difference between a row of target probabilities, one class per entry, and
 * the probability distribution that the softmax of the logits assigns to every
 * class. It is the general form of the softmax cross-entropy loss: the class
 * form is the special case of a row with a single 1.
 *
 * 1. Definition:
 *    loss_softmax_cross_entropy_distribution(logits, targets)
 *      = -sum_i targets[i] * log(softmax(logits)[i])
 *
 * 2. The gradient, which has the derivative with respect to each logit:
 *    gradient[i] = S * softmax(logits)[i] - targets[i]
 *    with S the sum of the targets.
 *
 * The loss of each class is calculated as in the part above, so it keeps the digits of a small
 * result, and is finite as long as the difference of two logits fits into the type.
 *
 * Each target must be a probability, in [0, 1]. They need not add up to 1: both formulas are
 * right for any such row. A target of 0 leaves its class out of the loss, also when the logit
 * is -infinity, where the loss of the class is infinite. A row of targets that are all 0 has a
 * loss of 0 and a gradient of 0, so a caller can leave out a row that way. Its logits need an
 * answer all the same: with NaN in them, the loss is NaN.
 *
 * The gradient is a difference, and has few digits where both sides are nearly equal. That is near
 * the smallest loss, where the gradient is nearly 0. A row with a single 1 is calculated as in the
 * part above, which has all digits.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: each term is equation 6.30 with the other sign,
 *   and the largest logit is subtracted as in equation 6.33.
 */

/**
 * Add up the losses of all classes, each one times its probability.
 *
 * @param double largest
 *   The largest logit, which is a finite number.
 * @param const double *logits
 *   The logits.
 * @param const double *targets
 *   The probability of each class.
 * @param size_t count
 *   How many classes there are.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_sum_class_losses(double largest, const double *logits, const double *targets, size_t count) {
  double sum = loss_internal_exponential_sum_without_largest(largest, logits, count);
  double log_sum = log1p(sum);
  double loss = 0;
  for (size_t i = 0; i < count; i++) {
    double distance = largest - logits[i];
    loss += num_weigh(log_sum + distance, targets[i]);
  }
  return loss;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution.
 *
 * @param const double *logits
 *   The raw scores before the softmax, one for each class.
 * @param const double *targets
 *   The right answer: a probability for each class, each one in the range [0, 1]. They need not add
 *   up to 1.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_softmax_cross_entropy_distribution(const double *logits, const double *targets, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*logits)));
  if (logits == NULL || targets == NULL || !has_count) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (!num_are_probabilities(targets, count)) {
    return loss_internal_refuse(LOSS_NO_PROBABILITY, loss_out);
  }
  double largest = num_largest(logits, count);
  if (!num_is_finite(largest)) {
    return loss_internal_refuse(LOSS_NOT_FINITE, loss_out);
  }
  *loss_out = loss_internal_sum_class_losses(largest, logits, targets, count);
  return LOSS_OK;
}

/**
 * Find the class of a target distribution that has only one: a single 1 between zeros.
 *
 * @param const double *targets
 *   The probabilities of the classes.
 * @param size_t count
 *   How many there are.
 *
 * @return size_t
 *   The index of the class, counted from 0. The count when another class has a part, or no class
 *   has a 1.
 */
static inline size_t loss_internal_find_only_class(const double *targets, size_t count) {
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
 * @param const double *targets
 *   The probabilities that would be right.
 * @param double *gradient
 *   The probabilities, which become the gradient.
 * @param size_t count
 *   How many there are.
 */
static inline void loss_internal_subtract_targets(const double *targets, double *gradient, size_t count) {
  double target_sum = num_sum(targets, count);
  for (size_t i = 0; i < count; i++) {
    double scaled_probability = target_sum * gradient[i];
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
 * @param const double *logits
 *   The logits.
 * @param const double *targets
 *   The target of each class.
 * @param double *gradient_out
 *   Receives the derivative with respect to each logit.
 * @param size_t count
 *   How many classes there are.
 * @param double *loss_out
 *   Receives the loss, which is NaN after a refusal.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when there is no class.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The gradient is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer. The gradient is NaN then.
 */
static inline enum loss_status loss_internal_write_loss_and_gradient(const double *logits, const double *targets, double *gradient_out, size_t count, double *loss_out) {
  // The loss is calculated first, because the gradient may be written over the logits.
  double loss;
  enum loss_status status = loss_softmax_cross_entropy_distribution(logits, targets, count, &loss);
  if (status == LOSS_BAD_ARGUMENT) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }
  if (status == LOSS_NO_PROBABILITY) {
    num_fill((double)NAN, gradient_out, count);
    return loss_internal_refuse(LOSS_NO_PROBABILITY, loss_out);
  }
  if (activation_softmax(logits, gradient_out, count) != ACTIVATION_OK) {
    num_fill((double)NAN, gradient_out, count);
    return loss_internal_refuse(LOSS_NOT_FINITE, loss_out);
  }
  loss_internal_subtract_targets(targets, gradient_out, count);
  *loss_out = loss;
  return status;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution, and its gradient.
 *
 * For a row with a single 1, it does what loss_softmax_cross_entropy_with_gradient() does, so the
 * gradient of a prediction that is sure and right has all its digits.
 *
 * @param const double *logits
 *   The raw scores before the softmax, one for each class.
 * @param const double *targets
 *   The right answer: a probability for each class, each one in the range [0, 1]. They need not add
 *   up to 1.
 * @param double *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_softmax_cross_entropy_distribution_with_gradient(const double *logits, const double *targets, double *gradient_out, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!loss_internal_can_compare(logits, targets, gradient_out, count, loss_out)) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }
  size_t only_class = loss_internal_find_only_class(targets, count);
  if (only_class < count) {
    return loss_softmax_cross_entropy_with_gradient(only_class, logits, gradient_out, count, loss_out);
  }

  return loss_internal_write_loss_and_gradient(logits, targets, gradient_out, count, loss_out);
}

/**
 * Log Loss, in Natural Units and in Bits.
 *
 * It measures a prediction that is given as a probability, by the part that the prediction gave to
 * what happened. It is the binary cross-entropy for a target of 0 or 1. With the logarithm to base
 * 2, it is in bits: one bit is the loss of a prediction that says 1/2.
 *
 * 1. Definition, with p the probability that it happens:
 *    loss_log_loss(true, p)       = -ln(p)
 *    loss_log_loss(false, p)      = -ln(1 - p)
 *    loss_log_loss_bits(true, p)  = -log2(p)
 *    loss_log_loss_bits(false, p) = -log2(1 - p)
 *
 * 2. For a choice between several classes, it is the loss of (true, p), with p the probability of
 * the class that was right.
 *
 * 3. Losses of several predictions add up, and the sum measures them together. A single prediction
 * that had ruled out what happened makes the sum infinite, so loss_log_loss_bits_sum() names it.
 *
 * @see https://doi.org/10.1111/j.2517-6161.1952.tb00104.x
 *   Good, Rational Decisions, 1952: the logarithm as the measure of a probability.
 */

/**
 * Calculate the log loss of one prediction in natural units.
 *
 * @param bool happened
 *   Whether it happened.
 * @param double probability
 *   The probability that the prediction gave to it, in the range [0, 1].
 *
 * @return double
 *   The loss: 0 or more. It is infinite for something that the prediction had ruled out, and NaN
 *   for a number outside the range [0, 1].
 */
static inline double loss_log_loss(bool happened, double probability) {
  if (!num_is_probability(probability)) {
    return (double)NAN;
  }
  double given = happened ? probability : 1 - probability;

  // A minus in place of the 0 would give -0 for a prediction that was sure and right.
  return 0 - log(given);
}

/**
 * Calculate the log loss of one prediction in bits.
 *
 * @param bool happened
 *   Whether it happened.
 * @param double probability
 *   The probability that the prediction gave to it, in the range [0, 1].
 *
 * @return double
 *   The loss: 0 or more. It is infinite for something that the prediction had ruled out, and NaN
 *   for a number outside the range [0, 1].
 */
static inline double loss_log_loss_bits(bool happened, double probability) {
  if (!num_is_probability(probability)) {
    return (double)NAN;
  }
  double given = happened ? probability : 1 - probability;

  // A minus in place of the 0 would give -0 for a prediction that was sure and right.
  return 0 - log2(given);
}

/**
 * Add up the log loss of some predictions in bits, until one has no finite loss; a step of the
 * function below.
 *
 * @param const double *probabilities
 *   The probability that each prediction gave.
 * @param const bool *happened
 *   Whether each one happened.
 * @param size_t count
 *   How many predictions there are.
 * @param double *sum_out
 *   Receives the sum, or the loss of the prediction that ended it.
 *
 * @return size_t
 *   The index of that prediction, counted from 0. The count when each loss is finite.
 */
static inline size_t loss_internal_add_bits(const double *probabilities, const bool *happened, size_t count, double *sum_out) {
  double sum = 0;
  for (size_t i = 0; i < count; i++) {
    double loss = loss_log_loss_bits(happened[i], probabilities[i]);
    if (!num_is_finite(loss)) {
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
 * @param const double *probabilities
 *   The probability that each prediction gave, in the range [0, 1].
 * @param const bool *happened
 *   Whether each one happened.
 * @param size_t count
 *   How many predictions there are, at least 1.
 * @param double *loss_out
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
static inline enum loss_status loss_log_loss_bits_sum(const double *probabilities, const bool *happened, size_t count, double *loss_out, size_t *refused_out) {
  if (refused_out != NULL) {
    *refused_out = SIZE_MAX;
  }
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  bool has_count = (count != 0 && allocator_is_possible(count, sizeof(*probabilities)));
  if (probabilities == NULL || happened == NULL || !has_count) {
    return loss_internal_refuse(LOSS_BAD_ARGUMENT, loss_out);
  }
  size_t refused = loss_internal_add_bits(probabilities, happened, count, loss_out);
  if (refused == count) {
    return LOSS_OK;
  }
  if (refused_out != NULL) {
    *refused_out = refused;
  }
  return isnan(*loss_out) ? LOSS_NO_PROBABILITY : LOSS_RULED_OUT;
}

#endif // LOSS_H
