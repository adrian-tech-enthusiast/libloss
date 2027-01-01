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
 * There are four parts: the quadratic loss, the binary cross-entropy, the softmax cross-entropy
 * against one class, and the same against a probability for each class. The cross-entropies are
 * computed from the logits, which are the scores before the sigmoid or the softmax: a probability
 * that is rounded to 0 or 1 has lost the digits of the loss.
 *
 * - Behind each loss stands its derivative, which the training of a network needs. For a loss of an
 * array, it is the gradient: the derivative with respect to each number of the array.
 * - The prediction comes before the right answer. Both can be numbers of one type, and the compiler
 * can't notice when they are swapped. Only the index of a class stands in front, as a single number
 * does in every function.
 * - A function for one number gives NaN when there is no answer: for an input that is NaN, and for
 * a target that isn't a probability.
 * - A function for an array says how it ended: loss_status_codes.h has every answer. After a
 * refusal the loss is NaN, so that no program goes on with the one from before.
 * - A function with internal in its name is a step of another one, and can change in each version.
 * Every other function is for callers.
 *
 * All of them are static inline: they are small and called often, so the compiler can place their
 * code where they are called.
 *
 * Each function comes for double, for float with the suffix f, and for long double with the suffix
 * l.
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
#include <activation.h>
#include <activation_float.h>
#include <activation_long_double.h>
#include <num.h>
#include <num_float.h>
#include <num_long_double.h>
#include "loss_status_codes.h"

/**
 * What libloss assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "libloss needs the usual float of 32 bits (IEEE 754): its results would be rounded in another way");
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
 * Calculate the derivative of the quadratic loss with respect to the prediction.
 *
 * @param double prediction
 *   The prediction.
 * @param double target
 *   The right answer.
 *
 * @return double
 *   The derivative.
 */
static inline double loss_quadratic_derivative(double prediction, double target) {
  return prediction - target;
}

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
 * Calculate the derivative of the quadratic loss with respect to the prediction.
 *
 * @param float prediction
 *   The prediction.
 * @param float target
 *   The right answer.
 *
 * @return float
 *   The derivative.
 */
static inline float loss_quadratic_derivativef(float prediction, float target) {
  return prediction - target;
}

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
 * Calculate the derivative of the quadratic loss with respect to the prediction.
 *
 * @param long double prediction
 *   The prediction.
 * @param long double target
 *   The right answer.
 *
 * @return long double
 *   The derivative.
 */
static inline long double loss_quadratic_derivativel(long double prediction, long double target) {
  return prediction - target;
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
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit.
 *
 * @param double logit
 *   The prediction: the raw score before the sigmoid.
 * @param double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return double
 *   The derivative; NaN for a target outside the range [0, 1].
 */
static inline double loss_binary_cross_entropy_derivative(double logit, double target) {
  if (!num_is_probability(target)) {
    return (double)NAN;
  }
  double absolute_logit = fabs(logit);
  double missed_probability = loss_internal_missed_probability(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  double missed_prediction = activation_sigmoid(-absolute_logit);
  return (logit > 0) ? missed_probability - missed_prediction : missed_prediction - missed_probability;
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
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit.
 *
 * @param float logit
 *   The prediction: the raw score before the sigmoid.
 * @param float target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return float
 *   The derivative; NaN for a target outside the range [0, 1].
 */
static inline float loss_binary_cross_entropy_derivativef(float logit, float target) {
  if (!num_is_probabilityf(target)) {
    return (float)NAN;
  }
  float absolute_logit = fabsf(logit);
  float missed_probability = loss_internal_missed_probabilityf(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  float missed_prediction = activation_sigmoidf(-absolute_logit);
  return (logit > 0) ? missed_probability - missed_prediction : missed_prediction - missed_probability;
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
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit.
 *
 * @param long double logit
 *   The prediction: the raw score before the sigmoid.
 * @param long double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return long double
 *   The derivative; NaN for a target outside the range [0, 1].
 */
static inline long double loss_binary_cross_entropy_derivativel(long double logit, long double target) {
  if (!num_is_probabilityl(target)) {
    return (long double)NAN;
  }
  long double absolute_logit = fabsl(logit);
  long double missed_probability = loss_internal_missed_probabilityl(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  long double missed_prediction = activation_sigmoidl(-absolute_logit);
  return (logit > 0) ? missed_probability - missed_prediction : missed_prediction - missed_probability;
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
 * Tell whether a number is finite: only then is its difference to itself 0. isfinite() would take
 * an infinity of a long double for a finite number under Valgrind, which has no long double of its
 * own.
 *
 * @param double x
 *   The number.
 *
 * @return bool
 *   true when it is; otherwise false, also for NaN.
 */
static inline bool loss_internal_is_finite(double x) {
  return x - x == 0;
}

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
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no such class. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy(size_t target_class, const double *logits, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  *loss_out = (double)NAN;

  // No class fits a count of 0, so that one is refused here too.
  if (logits == NULL || target_class >= count) {
    return LOSS_BAD_ARGUMENT;
  }
  double largest = num_largest(logits, count);
  if (!loss_internal_is_finite(largest)) {
    return LOSS_NOT_FINITE;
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
 * Calculate the gradient of the softmax cross-entropy loss for one target class.
 *
 * @param size_t target_class
 *   The right answer: the index of the class, counted from 0.
 * @param const double *logits
 *   The raw scores before the softmax, one for each class.
 * @param double *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no such class, or the gradient shares only a
 *   part of the logits. Nothing is written then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The gradient is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_derivative(size_t target_class, const double *logits, double *gradient_out, size_t count) {
  // No class fits a count of 0, so that one is refused here too.
  if (target_class >= count) {
    return LOSS_BAD_ARGUMENT;
  }
  enum activation_status status = activation_softmax(logits, gradient_out, count);
  if (status == ACTIVATION_BAD_ARGUMENT) {
    return LOSS_BAD_ARGUMENT;
  }
  if (status != ACTIVATION_OK) {
    // The softmax has written NaN already.
    return LOSS_NOT_FINITE;
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  double other_probability = loss_internal_probability_without_target(target_class, gradient_out, count);
  gradient_out[target_class] = 0 - other_probability;
  return LOSS_OK;
}

/**
 * Tell whether a number is finite: only then is its difference to itself 0. isfinite() would take
 * an infinity of a long double for a finite number under Valgrind, which has no long double of its
 * own.
 *
 * @param float x
 *   The number.
 *
 * @return bool
 *   true when it is; otherwise false, also for NaN.
 */
static inline bool loss_internal_is_finitef(float x) {
  return x - x == 0;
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
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no such class. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropyf(size_t target_class, const float *logits, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  *loss_out = (float)NAN;

  // No class fits a count of 0, so that one is refused here too.
  if (logits == NULL || target_class >= count) {
    return LOSS_BAD_ARGUMENT;
  }
  float largest = num_largestf(logits, count);
  if (!loss_internal_is_finitef(largest)) {
    return LOSS_NOT_FINITE;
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
 * Calculate the gradient of the softmax cross-entropy loss for one target class.
 *
 * @param size_t target_class
 *   The right answer: the index of the class, counted from 0.
 * @param const float *logits
 *   The raw scores before the softmax, one for each class.
 * @param float *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no such class, or the gradient shares only a
 *   part of the logits. Nothing is written then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The gradient is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_derivativef(size_t target_class, const float *logits, float *gradient_out, size_t count) {
  // No class fits a count of 0, so that one is refused here too.
  if (target_class >= count) {
    return LOSS_BAD_ARGUMENT;
  }
  enum activation_status status = activation_softmaxf(logits, gradient_out, count);
  if (status == ACTIVATION_BAD_ARGUMENT) {
    return LOSS_BAD_ARGUMENT;
  }
  if (status != ACTIVATION_OK) {
    // The softmax has written NaN already.
    return LOSS_NOT_FINITE;
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  double other_probability = loss_internal_probability_without_targetf(target_class, gradient_out, count);
  gradient_out[target_class] = (float)(0 - other_probability);
  return LOSS_OK;
}

/**
 * Tell whether a number is finite: only then is its difference to itself 0. isfinite() would take
 * an infinity of a long double for a finite number under Valgrind, which has no long double of its
 * own.
 *
 * @param long double x
 *   The number.
 *
 * @return bool
 *   true when it is; otherwise false, also for NaN.
 */
static inline bool loss_internal_is_finitel(long double x) {
  return x - x == 0;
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
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no such class. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropyl(size_t target_class, const long double *logits, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  *loss_out = (long double)NAN;

  // No class fits a count of 0, so that one is refused here too.
  if (logits == NULL || target_class >= count) {
    return LOSS_BAD_ARGUMENT;
  }
  long double largest = num_largestl(logits, count);
  if (!loss_internal_is_finitel(largest)) {
    return LOSS_NOT_FINITE;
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
 * Calculate the gradient of the softmax cross-entropy loss for one target class.
 *
 * @param size_t target_class
 *   The right answer: the index of the class, counted from 0.
 * @param const long double *logits
 *   The raw scores before the softmax, one for each class.
 * @param long double *gradient_out
 *   Receives the derivative with respect to each logit. It may be the array of the logits.
 * @param size_t count
 *   How many classes there are, at least 1.
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no such class, or the gradient shares only a
 *   part of the logits. Nothing is written then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The gradient is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_derivativel(size_t target_class, const long double *logits, long double *gradient_out, size_t count) {
  // No class fits a count of 0, so that one is refused here too.
  if (target_class >= count) {
    return LOSS_BAD_ARGUMENT;
  }
  enum activation_status status = activation_softmaxl(logits, gradient_out, count);
  if (status == ACTIVATION_BAD_ARGUMENT) {
    return LOSS_BAD_ARGUMENT;
  }
  if (status != ACTIVATION_OK) {
    // The softmax has written NaN already.
    return LOSS_NOT_FINITE;
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  long double other_probability = loss_internal_probability_without_targetl(target_class, gradient_out, count);
  gradient_out[target_class] = 0 - other_probability;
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
 * the smallest loss, where the gradient is nearly 0. For a row with a single 1, the functions of
 * the part above have all digits.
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
 * Write NaN in the place of each derivative, for numbers without an answer. So no old one stays
 * there.
 *
 * @param double *gradient_out
 *   Receives the NaN.
 * @param size_t count
 *   How many derivatives there are.
 */
static inline void loss_internal_fill_with_nan(double *gradient_out, size_t count) {
  for (size_t i = 0; i < count; i++) {
    gradient_out[i] = (double)NAN;
  }
}

/**
 * Tell whether the loss of a row can be calculated: the arrays are there, and the gradient shares
 * nothing with the targets, and all or nothing with the logits.
 *
 * @param const double *logits
 *   The logits.
 * @param const double *targets
 *   The right answers.
 * @param const double *gradient_out
 *   The place for the gradient.
 * @param size_t count
 *   How many of each there are.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool loss_internal_can_compare(const double *logits, const double *targets, const double *gradient_out, size_t count) {
  if (logits == NULL || targets == NULL || gradient_out == NULL) {
    return false;
  }
  if (gradient_out == targets || num_are_shifted(targets, gradient_out, count)) {
    return false;
  }
  return count > 0 && !num_are_shifted(logits, gradient_out, count);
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
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no class. The loss is NaN then.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distribution(const double *logits, const double *targets, size_t count, double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  *loss_out = (double)NAN;
  if (logits == NULL || targets == NULL || count == 0) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!num_are_probabilities(targets, count)) {
    return LOSS_NO_PROBABILITY;
  }
  double largest = num_largest(logits, count);
  if (!loss_internal_is_finite(largest)) {
    return LOSS_NOT_FINITE;
  }
  *loss_out = loss_internal_sum_class_losses(largest, logits, targets, count);
  return LOSS_OK;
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
 * Calculate the gradient of the softmax cross-entropy loss against a target distribution.
 *
 * For a row with a single 1, loss_softmax_cross_entropy_derivative() gives a gradient with all
 * its digits.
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
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no class, or the gradient shares something
 *   with the targets, or only a part of the logits. Nothing is written then.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The gradient is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The gradient is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distribution_derivative(const double *logits, const double *targets, double *gradient_out, size_t count) {
  if (!loss_internal_can_compare(logits, targets, gradient_out, count)) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!num_are_probabilities(targets, count)) {
    loss_internal_fill_with_nan(gradient_out, count);
    return LOSS_NO_PROBABILITY;
  }
  if (activation_softmax(logits, gradient_out, count) != ACTIVATION_OK) {
    // The softmax has written NaN already.
    return LOSS_NOT_FINITE;
  }
  loss_internal_subtract_targets(targets, gradient_out, count);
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
 * Write NaN in the place of each derivative, for numbers without an answer. So no old one stays
 * there.
 *
 * @param float *gradient_out
 *   Receives the NaN.
 * @param size_t count
 *   How many derivatives there are.
 */
static inline void loss_internal_fill_with_nanf(float *gradient_out, size_t count) {
  for (size_t i = 0; i < count; i++) {
    gradient_out[i] = (float)NAN;
  }
}

/**
 * Tell whether the loss of a row can be calculated: the arrays are there, and the gradient shares
 * nothing with the targets, and all or nothing with the logits.
 *
 * @param const float *logits
 *   The logits.
 * @param const float *targets
 *   The right answers.
 * @param const float *gradient_out
 *   The place for the gradient.
 * @param size_t count
 *   How many of each there are.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool loss_internal_can_comparef(const float *logits, const float *targets, const float *gradient_out, size_t count) {
  if (logits == NULL || targets == NULL || gradient_out == NULL) {
    return false;
  }
  if (gradient_out == targets || num_are_shiftedf(targets, gradient_out, count)) {
    return false;
  }
  return count > 0 && !num_are_shiftedf(logits, gradient_out, count);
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
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no class. The loss is NaN then.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distributionf(const float *logits, const float *targets, size_t count, float *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  *loss_out = (float)NAN;
  if (logits == NULL || targets == NULL || count == 0) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!num_are_probabilitiesf(targets, count)) {
    return LOSS_NO_PROBABILITY;
  }
  float largest = num_largestf(logits, count);
  if (!loss_internal_is_finitef(largest)) {
    return LOSS_NOT_FINITE;
  }
  *loss_out = (float)loss_internal_sum_class_lossesf(largest, logits, targets, count);
  return LOSS_OK;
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
 * Calculate the gradient of the softmax cross-entropy loss against a target distribution.
 *
 * For a row with a single 1, loss_softmax_cross_entropy_derivativef() gives a gradient with all
 * its digits.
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
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no class, or the gradient shares something
 *   with the targets, or only a part of the logits. Nothing is written then.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The gradient is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The gradient is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distribution_derivativef(const float *logits, const float *targets, float *gradient_out, size_t count) {
  if (!loss_internal_can_comparef(logits, targets, gradient_out, count)) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!num_are_probabilitiesf(targets, count)) {
    loss_internal_fill_with_nanf(gradient_out, count);
    return LOSS_NO_PROBABILITY;
  }
  if (activation_softmaxf(logits, gradient_out, count) != ACTIVATION_OK) {
    // The softmax has written NaN already.
    return LOSS_NOT_FINITE;
  }
  loss_internal_subtract_targetsf(targets, gradient_out, count);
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
 * Write NaN in the place of each derivative, for numbers without an answer. So no old one stays
 * there.
 *
 * @param long double *gradient_out
 *   Receives the NaN.
 * @param size_t count
 *   How many derivatives there are.
 */
static inline void loss_internal_fill_with_nanl(long double *gradient_out, size_t count) {
  for (size_t i = 0; i < count; i++) {
    gradient_out[i] = (long double)NAN;
  }
}

/**
 * Tell whether the loss of a row can be calculated: the arrays are there, and the gradient shares
 * nothing with the targets, and all or nothing with the logits.
 *
 * @param const long double *logits
 *   The logits.
 * @param const long double *targets
 *   The right answers.
 * @param const long double *gradient_out
 *   The place for the gradient.
 * @param size_t count
 *   How many of each there are.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool loss_internal_can_comparel(const long double *logits, const long double *targets, const long double *gradient_out, size_t count) {
  if (logits == NULL || targets == NULL || gradient_out == NULL) {
    return false;
  }
  if (gradient_out == targets || num_are_shiftedl(targets, gradient_out, count)) {
    return false;
  }
  return count > 0 && !num_are_shiftedl(logits, gradient_out, count);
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
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, or there is no class. The loss is NaN then.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The loss is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The loss is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distributionl(const long double *logits, const long double *targets, size_t count, long double *loss_out) {
  if (loss_out == NULL) {
    return LOSS_BAD_ARGUMENT;
  }
  *loss_out = (long double)NAN;
  if (logits == NULL || targets == NULL || count == 0) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!num_are_probabilitiesl(targets, count)) {
    return LOSS_NO_PROBABILITY;
  }
  long double largest = num_largestl(logits, count);
  if (!loss_internal_is_finitel(largest)) {
    return LOSS_NOT_FINITE;
  }
  *loss_out = loss_internal_sum_class_lossesl(largest, logits, targets, count);
  return LOSS_OK;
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
 * Calculate the gradient of the softmax cross-entropy loss against a target distribution.
 *
 * For a row with a single 1, loss_softmax_cross_entropy_derivativel() gives a gradient with all
 * its digits.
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
 *
 * @return enum loss_status
 *   LOSS_OK.
 *   LOSS_BAD_ARGUMENT when a pointer is NULL, there is no class, or the gradient shares something
 *   with the targets, or only a part of the logits. Nothing is written then.
 *   LOSS_NO_PROBABILITY when a target is outside the range [0, 1] or NaN. The gradient is NaN then.
 *   LOSS_NOT_FINITE when the logits have no answer: one is NaN or +infinity, or all are -infinity.
 *   The gradient is NaN then.
 */
static inline enum loss_status loss_softmax_cross_entropy_distribution_derivativel(const long double *logits, const long double *targets, long double *gradient_out, size_t count) {
  if (!loss_internal_can_comparel(logits, targets, gradient_out, count)) {
    return LOSS_BAD_ARGUMENT;
  }
  if (!num_are_probabilitiesl(targets, count)) {
    loss_internal_fill_with_nanl(gradient_out, count);
    return LOSS_NO_PROBABILITY;
  }
  if (activation_softmaxl(logits, gradient_out, count) != ACTIVATION_OK) {
    // The softmax has written NaN already.
    return LOSS_NOT_FINITE;
  }
  loss_internal_subtract_targetsl(targets, gradient_out, count);
  return LOSS_OK;
}

#endif // LOSS_H
