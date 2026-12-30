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
 * There are four of them, and each one is a part of this header: the quadratic loss, the
 * binary cross-entropy, the softmax cross-entropy against one class, and the same against a
 * probability for each class. Behind each loss stands its derivative, which the training of a
 * network needs. Both cross-entropies are computed from the logits, which are the scores before
 * the sigmoid or the softmax: a probability that is rounded to 0 or 1 has lost the digits of the
 * loss.
 *
 * - The prediction comes before the right answer. Both can be numbers of one type, and the
 *   compiler can't notice when they are swapped.
 * - A loss is NaN when there is no number for it: for an input that is NaN, for a call that
 *   isn't allowed, and for logits that softmax has no answer for, because one of them is
 *   +infinity or all of them are -infinity.
 * - A function that writes a gradient gives NULL in the same cases, and writes nothing. So look
 *   at what it returns.
 * - A function with internal in its name is a step of another one, and can change in each
 *   version. Every other function is for callers.
 *
 * Each function comes for double, for float with the suffix f, and for long double with the
 * suffix l. All of them are static inline: they are small and called often, so the compiler
 * can place their code where they are called.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning. MIT Press,
 *   section 6.2.2.
 */

#ifndef LOSS_H
#define LOSS_H

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <activation.h>
#include <num.h>

/**
 * What libloss assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(CHAR_BIT == 8, "libloss needs bytes of 8 bits: the sizes of its numbers are counted in them");
_Static_assert(INT_MAX == 2147483647, "libloss needs an int of 32 bits: the length of a vector is one");
_Static_assert(FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "libloss needs the usual float of 32 bits (IEEE 754): its results would be rounded in another way");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libloss needs the usual double of 64 bits (IEEE 754): its results would be rounded in another way");

/**
 * Quadratic Loss Function.
 *
 * The quadratic loss function measures how far off a prediction is from the target, which is
 * the right answer. It is half of the squared error of this one prediction. The mean over many
 * of them, the "mean squared error", is for the caller to calculate.
 *
 * 1. Definition:
 *    loss_quadratic(prediction, target) = (1/2) * (target - prediction)^2
 *
 * 2. The derivative of the quadratic loss function with respect to the prediction is:
 *    loss_quadratic_derivative(prediction, target) = prediction - target
 *
 * @see https://www.deeplearningbook.org/contents/ml.html
 *   Deep Learning, section 5.1.4: the mean squared error, equation 5.4. This is one
 *   term of it, times 1/2.
 */

/**
 * Calculate the quadratic loss of one prediction, as a double.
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
 * Calculate the derivative of the quadratic loss with respect to the prediction, as a double.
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
 * Calculate the quadratic loss of one prediction, as a float.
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
 * Calculate the derivative of the quadratic loss with respect to the prediction, as a float.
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
 * Calculate the quadratic loss of one prediction, as a long double.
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
 * Calculate the derivative of the quadratic loss with respect to the prediction, as a long double.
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
 * 2. The derivative of the binary cross-entropy loss with respect to the logit is:
 *    loss_binary_cross_entropy_derivative(logit, target) = sigmoid(logit) - target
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
 * Calculate the binary cross-entropy loss, as a double.
 *
 * @param double logit
 *   The prediction: the raw score before the sigmoid.
 * @param double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return double
 *   The loss; NAN for a target outside the range [0, 1].
 */
static inline double loss_binary_cross_entropy(double logit, double target) {
  if (!num_is_probability(target)) {
    return NAN;
  }
  double absolute_logit = fabs(logit);
  double missed_probability = loss_internal_missed_probability(logit, target);
  double linear_term = num_weigh(absolute_logit, missed_probability);

  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  double exponential = exp(-absolute_logit);
  return linear_term + log1p(exponential);
}

/**
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit, as
 * a double.
 *
 * @param double logit
 *   The prediction: the raw score before the sigmoid.
 * @param double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return double
 *   The derivative; NAN for a target outside the range [0, 1].
 */
static inline double loss_binary_cross_entropy_derivative(double logit, double target) {
  if (!num_is_probability(target)) {
    return NAN;
  }
  double absolute_logit = fabs(logit);
  double missed_probability = loss_internal_missed_probability(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  double missed_prediction = activation_sigmoid(-absolute_logit);
  if (logit > 0) {
    return missed_probability - missed_prediction;
  }
  return missed_prediction - missed_probability;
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
 * Calculate the binary cross-entropy loss, as a float.
 *
 * @param float logit
 *   The prediction: the raw score before the sigmoid.
 * @param float target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return float
 *   The loss; NAN for a target outside the range [0, 1].
 */
static inline float loss_binary_cross_entropyf(float logit, float target) {
  if (!num_is_probabilityf(target)) {
    return NAN;
  }
  float absolute_logit = fabsf(logit);
  float missed_probability = loss_internal_missed_probabilityf(logit, target);
  float linear_term = num_weighf(absolute_logit, missed_probability);

  // This exponential is at most 1. log1pf() keeps the digits of a tiny one.
  float exponential = expf(-absolute_logit);
  return linear_term + log1pf(exponential);
}

/**
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit, as
 * a float.
 *
 * @param float logit
 *   The prediction: the raw score before the sigmoid.
 * @param float target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return float
 *   The derivative; NAN for a target outside the range [0, 1].
 */
static inline float loss_binary_cross_entropy_derivativef(float logit, float target) {
  if (!num_is_probabilityf(target)) {
    return NAN;
  }
  float absolute_logit = fabsf(logit);
  float missed_probability = loss_internal_missed_probabilityf(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  float missed_prediction = activation_sigmoidf(-absolute_logit);
  if (logit > 0) {
    return missed_probability - missed_prediction;
  }
  return missed_prediction - missed_probability;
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
 * Calculate the binary cross-entropy loss, as a long double.
 *
 * @param long double logit
 *   The prediction: the raw score before the sigmoid.
 * @param long double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return long double
 *   The loss; NAN for a target outside the range [0, 1].
 */
static inline long double loss_binary_cross_entropyl(long double logit, long double target) {
  if (!num_is_probabilityl(target)) {
    return NAN;
  }
  long double absolute_logit = fabsl(logit);
  long double missed_probability = loss_internal_missed_probabilityl(logit, target);
  long double linear_term = num_weighl(absolute_logit, missed_probability);

  // This exponential is at most 1. log1pl() keeps the digits of a tiny one.
  long double exponential = expl(-absolute_logit);
  return linear_term + log1pl(exponential);
}

/**
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit, as
 * a long double.
 *
 * @param long double logit
 *   The prediction: the raw score before the sigmoid.
 * @param long double target
 *   The right answer: the probability of class 1, in the range [0, 1].
 *
 * @return long double
 *   The derivative; NAN for a target outside the range [0, 1].
 */
static inline long double loss_binary_cross_entropy_derivativel(long double logit, long double target) {
  if (!num_is_probabilityl(target)) {
    return NAN;
  }
  long double absolute_logit = fabsl(logit);
  long double missed_probability = loss_internal_missed_probabilityl(logit, target);

  // What the prediction gives to the same class. For a sure one, sigmoid(logit) - 1 is 0.
  long double missed_prediction = activation_sigmoidl(-absolute_logit);
  if (logit > 0) {
    return missed_probability - missed_prediction;
  }
  return missed_prediction - missed_probability;
}

/**
 * Softmax Cross-Entropy Loss Function.
 *
 * The softmax cross-entropy loss measures the difference between the target class
 * and the probability distribution that the softmax of the logits assigns to every
 * class. It is the loss of multiclass classification problems trained on logits.
 *
 * 1. Definition:
 *    loss_softmax_cross_entropy(logits, count, target_class) = -log(softmax(logits)[target_class])
 *
 * 2. The derivative of the softmax cross-entropy loss with respect to the logits is:
 *    loss_softmax_cross_entropy_derivative(logits, count, target_class, output)
 *      = softmax(logits) - onehot(target_class)
 *
 * Both are calculated in another form, which keeps the digits of a small result. With m,
 * the largest logit, and the sum of exp(logits[j] - m) over all classes but the one of m:
 *
 *    loss                     = log(1 + sum) + (m - logits[target_class])
 *    derivative[target_class] = -(the sum of the probabilities of all other classes)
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
 * @param const double *logits
 *   The logits.
 * @param int count
 *   How many there are.
 * @param double largest
 *   The largest one of them, which is finite.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_exponential_sum_without_largest(const double *logits, int count, double largest) {
  int largest_count = 0;
  double sum = 0;
  for (int i = 0; i < count; i++) {
    if (logits[i] == largest) {
      largest_count++;
    } else {
      sum += exp(logits[i] - largest);
    }
  }

  // Of several largest ones, only one is left out.
  return sum + (largest_count - 1);
}

/**
 * Calculate the softmax cross-entropy loss for one target class, as a double.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int count
 *   How many classes there are, at least 1.
 * @param int target_class
 *   The right answer: the index of the class, in the range [0, count - 1].
 *
 * @return double
 *   The loss, which is infinite when it doesn't fit into the type, as for a target whose logit is
 *   -infinity. NAN for a NULL pointer, a count below 1, a class outside the vector, and logits
 *   without an answer: one is NaN or +infinity, or all are -infinity.
 */
static inline double loss_softmax_cross_entropy(const double *logits, int count, int target_class) {
  // No class fits a count below 1, so that one is refused here too.
  if (logits == NULL || target_class < 0 || target_class >= count) {
    return NAN;
  }
  double largest = num_largest(logits, (size_t)count);

  // Only a finite number less itself is 0. isfinite() would take an infinity of a long double
  // for a finite number under Valgrind, which has no long double of its own.
  int is_finite = (largest - largest == 0);
  if (is_finite == 0) {
    return NAN;
  }
  double sum = loss_internal_exponential_sum_without_largest(logits, count, largest);
  double distance = largest - logits[target_class];
  return log1p(sum) + distance;
}

/**
 * Give the probability of all classes but the target; a step of the derivative below.
 *
 * @param const double *probabilities
 *   The probabilities.
 * @param int count
 *   How many there are.
 * @param int target_class
 *   The class that is left out.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_probability_without_target(const double *probabilities, int count, int target_class) {
  // Only a probability close to 1 loses digits in this difference. The others need no sum.
  if (probabilities[target_class] < 0.5) {
    return 1 - probabilities[target_class];
  }
  double sum = 0;
  for (int i = 0; i < count; i++) {
    if (i != target_class) {
      sum += probabilities[i];
    }
  }
  return sum;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss for one target class with
 * respect to each logit, as a double.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int count
 *   How many classes there are, at least 1.
 * @param int target_class
 *   The right answer: the index of the class, in the range [0, count - 1].
 * @param double *output
 *   The pointer to a vector of at least count values, where the gradient is written. It can be
 *   the one of the logits. Another place that shares values with them is refused.
 *
 * @return double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1, a class
 *   outside the vector, an output that the parameter above refuses, and logits without an
 *   answer: one is NaN or +infinity, or all are -infinity. Nothing is written then.
 */
static inline double* loss_softmax_cross_entropy_derivative(const double *logits, int count, int target_class, double *output) {
  if (target_class < 0 || target_class >= count) {
    return NULL;
  }

  // It refuses the rest: a missing array, an output that shares only a part of the logits, and
  // logits without an answer.
  double *gradient = activation_softmax(logits, output, count);
  if (gradient == NULL) {
    return NULL;
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  double other_probability = loss_internal_probability_without_target(gradient, count, target_class);
  gradient[target_class] = 0 - other_probability;
  return gradient;
}

/**
 * Add up the exponentials of some logits, each less the largest one, and leave out the one of the
 * largest itself; a step of the two softmax losses.
 *
 * Without that difference, expf() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33. The one that is left out
 * is 1, and the loss adds it with log1p(). So a sum that is far below 1 keeps its digits.
 *
 * @param const float *logits
 *   The logits.
 * @param int count
 *   How many there are.
 * @param float largest
 *   The largest one of them, which is finite.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_exponential_sum_without_largestf(const float *logits, int count, float largest) {
  int largest_count = 0;

  // A float would lose too much of the sum for a million classes.
  double sum = 0;
  for (int i = 0; i < count; i++) {
    if (logits[i] == largest) {
      largest_count++;
    } else {
      sum += (double)expf(logits[i] - largest);
    }
  }

  // Of several largest ones, only one is left out.
  return sum + (largest_count - 1);
}

/**
 * Calculate the softmax cross-entropy loss for one target class, as a float.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int count
 *   How many classes there are, at least 1.
 * @param int target_class
 *   The right answer: the index of the class, in the range [0, count - 1].
 *
 * @return float
 *   The loss, which is infinite when it doesn't fit into the type, as for a target whose logit is
 *   -infinity. NAN for a NULL pointer, a count below 1, a class outside the vector, and logits
 *   without an answer: one is NaN or +infinity, or all are -infinity.
 */
static inline float loss_softmax_cross_entropyf(const float *logits, int count, int target_class) {
  // No class fits a count below 1, so that one is refused here too.
  if (logits == NULL || target_class < 0 || target_class >= count) {
    return NAN;
  }
  float largest = num_largestf(logits, (size_t)count);

  // Only a finite number less itself is 0. isfinite() would take an infinity of a long double
  // for a finite number under Valgrind, which has no long double of its own.
  int is_finite = (largest - largest == 0);
  if (is_finite == 0) {
    return NAN;
  }
  double sum = loss_internal_exponential_sum_without_largestf(logits, count, largest);
  double distance = (double)largest - (double)logits[target_class];
  double loss = log1p(sum) + distance;
  return (float)loss;
}

/**
 * Give the probability of all classes but the target; a step of the derivative below.
 *
 * @param const float *probabilities
 *   The probabilities.
 * @param int count
 *   How many there are.
 * @param int target_class
 *   The class that is left out.
 *
 * @return double
 *   The sum.
 */
static inline double loss_internal_probability_without_targetf(const float *probabilities, int count, int target_class) {
  // Only a probability close to 1 loses digits in this difference. The others need no sum.
  if (probabilities[target_class] < 0.5F) {
    return 1 - (double)probabilities[target_class];
  }

  // A float would lose too much of the sum for a million classes.
  double sum = 0;
  for (int i = 0; i < count; i++) {
    if (i != target_class) {
      sum += (double)probabilities[i];
    }
  }
  return sum;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss for one target class with
 * respect to each logit, as a float.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int count
 *   How many classes there are, at least 1.
 * @param int target_class
 *   The right answer: the index of the class, in the range [0, count - 1].
 * @param float *output
 *   The pointer to a vector of at least count values, where the gradient is written. It can be
 *   the one of the logits. Another place that shares values with them is refused.
 *
 * @return float*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1, a class
 *   outside the vector, an output that the parameter above refuses, and logits without an
 *   answer: one is NaN or +infinity, or all are -infinity. Nothing is written then.
 */
static inline float* loss_softmax_cross_entropy_derivativef(const float *logits, int count, int target_class, float *output) {
  if (target_class < 0 || target_class >= count) {
    return NULL;
  }

  // It refuses the rest: a missing array, an output that shares only a part of the logits, and
  // logits without an answer.
  float *gradient = activation_softmaxf(logits, output, count);
  if (gradient == NULL) {
    return NULL;
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  double other_probability = loss_internal_probability_without_targetf(gradient, count, target_class);
  gradient[target_class] = (float)(0 - other_probability);
  return gradient;
}

/**
 * Add up the exponentials of some logits, each less the largest one, and leave out the one of the
 * largest itself; a step of the two softmax losses.
 *
 * Without that difference, expl() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33. The one that is left out
 * is 1, and the loss adds it with log1pl(). So a sum that is far below 1 keeps its digits.
 *
 * @param const long double *logits
 *   The logits.
 * @param int count
 *   How many there are.
 * @param long double largest
 *   The largest one of them, which is finite.
 *
 * @return long double
 *   The sum.
 */
static inline long double loss_internal_exponential_sum_without_largestl(const long double *logits, int count, long double largest) {
  int largest_count = 0;
  long double sum = 0;
  for (int i = 0; i < count; i++) {
    if (logits[i] == largest) {
      largest_count++;
    } else {
      sum += expl(logits[i] - largest);
    }
  }

  // Of several largest ones, only one is left out.
  return sum + (largest_count - 1);
}

/**
 * Calculate the softmax cross-entropy loss for one target class, as a long double.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int count
 *   How many classes there are, at least 1.
 * @param int target_class
 *   The right answer: the index of the class, in the range [0, count - 1].
 *
 * @return long double
 *   The loss, which is infinite when it doesn't fit into the type, as for a target whose logit is
 *   -infinity. NAN for a NULL pointer, a count below 1, a class outside the vector, and logits
 *   without an answer: one is NaN or +infinity, or all are -infinity.
 */
static inline long double loss_softmax_cross_entropyl(const long double *logits, int count, int target_class) {
  // No class fits a count below 1, so that one is refused here too.
  if (logits == NULL || target_class < 0 || target_class >= count) {
    return NAN;
  }
  long double largest = num_largestl(logits, (size_t)count);

  // Only a finite number less itself is 0. isfinite() would take an infinity of a long double
  // for a finite number under Valgrind, which has no long double of its own.
  int is_finite = (largest - largest == 0);
  if (is_finite == 0) {
    return NAN;
  }
  long double sum = loss_internal_exponential_sum_without_largestl(logits, count, largest);
  long double distance = largest - logits[target_class];
  return log1pl(sum) + distance;
}

/**
 * Give the probability of all classes but the target; a step of the derivative below.
 *
 * @param const long double *probabilities
 *   The probabilities.
 * @param int count
 *   How many there are.
 * @param int target_class
 *   The class that is left out.
 *
 * @return long double
 *   The sum.
 */
static inline long double loss_internal_probability_without_targetl(const long double *probabilities, int count, int target_class) {
  // Only a probability close to 1 loses digits in this difference. The others need no sum.
  if (probabilities[target_class] < 0.5L) {
    return 1 - probabilities[target_class];
  }
  long double sum = 0;
  for (int i = 0; i < count; i++) {
    if (i != target_class) {
      sum += probabilities[i];
    }
  }
  return sum;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss for one target class with
 * respect to each logit, as a long double.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int count
 *   How many classes there are, at least 1.
 * @param int target_class
 *   The right answer: the index of the class, in the range [0, count - 1].
 * @param long double *output
 *   The pointer to a vector of at least count values, where the gradient is written. It can be
 *   the one of the logits. Another place that shares values with them is refused.
 *
 * @return long double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1, a class
 *   outside the vector, an output that the parameter above refuses, and logits without an
 *   answer: one is NaN or +infinity, or all are -infinity. Nothing is written then.
 */
static inline long double* loss_softmax_cross_entropy_derivativel(const long double *logits, int count, int target_class, long double *output) {
  if (target_class < 0 || target_class >= count) {
    return NULL;
  }

  // It refuses the rest: a missing array, an output that shares only a part of the logits, and
  // logits without an answer.
  long double *gradient = activation_softmaxl(logits, output, count);
  if (gradient == NULL) {
    return NULL;
  }

  // The probability of the target less 1 is the one of all others, with the other sign. A minus in
  // place of the 0 would give -0 for a single class.
  long double other_probability = loss_internal_probability_without_targetl(gradient, count, target_class);
  gradient[target_class] = 0 - other_probability;
  return gradient;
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
 *    loss_softmax_cross_entropy_distribution(logits, targets, count)
 *      = -sum_i targets[i] * log(softmax(logits)[i])
 *
 * 2. The derivative of the loss with respect to the logits is:
 *    loss_softmax_cross_entropy_distribution_derivative(logits, targets, count, output)[i]
 *      = S * softmax(logits)[i] - targets[i]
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
 * The derivative is a difference, and has few digits where both sides are nearly equal. That is
 * near the smallest loss, where the gradient is nearly 0. For a row with a single 1, the
 * function of the part above has all digits.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: each term is equation 6.30 with the other sign,
 *   and the largest logit is subtracted as in equation 6.33.
 */

/**
 * Calculate the softmax cross-entropy loss against a target distribution, as a double.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const double *targets
 *   The right answer: a vector with a probability for each class, each one in
 *   the range [0, 1]. They need not sum to 1.
 * @param int count
 *   How many classes there are, at least 1.
 *
 * @return double
 *   The loss, which is infinite when it doesn't fit into the type, as for a target above 0 whose
 *   logit is -infinity. NAN for a NULL pointer, a count below 1, a target outside the range
 *   [0, 1], NaN included, and logits without an answer: one is NaN or +infinity, or all are
 *   -infinity.
 */
static inline double loss_softmax_cross_entropy_distribution(const double *logits, const double *targets, int count) {
  if (logits == NULL || targets == NULL || count < 1) {
    return NAN;
  }
  if (!num_are_probabilities(targets, (size_t)count)) {
    return NAN;
  }
  double largest = num_largest(logits, (size_t)count);

  // Only a finite number less itself is 0. isfinite() would take an infinity of a long double
  // for a finite number under Valgrind, which has no long double of its own.
  int is_finite = (largest - largest == 0);
  if (is_finite == 0) {
    return NAN;
  }
  double sum = loss_internal_exponential_sum_without_largest(logits, count, largest);
  double log_sum = log1p(sum);
  double loss = 0;
  for (int i = 0; i < count; i++) {
    double distance = largest - logits[i];
    loss += num_weigh(log_sum + distance, targets[i]);
  }
  return loss;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss against a target distribution
 * with respect to each logit, as a double.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const double *targets
 *   The right answer: a vector with a probability for each class, each one in
 *   the range [0, 1]. They need not sum to 1.
 * @param int count
 *   How many classes there are, at least 1.
 * @param double *output
 *   The pointer to a vector of at least count values, where the gradient is written. It can be
 *   the one of the logits. Another place that shares values with them is refused, and so is each
 *   place that shares values with the targets.
 *
 * @return double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1, a target
 *   outside the range [0, 1], NaN included, an output that the parameter above refuses, and
 *   logits without an answer: one is NaN or +infinity, or all are -infinity. Nothing is
 *   written then.
 */
static inline double* loss_softmax_cross_entropy_distribution_derivative(const double *logits, const double *targets, int count, double *output) {
  if (targets == NULL || output == NULL || count < 1) {
    return NULL;
  }
  if (!num_are_probabilities(targets, (size_t)count)) {
    return NULL;
  }

  // The targets are read after the softmax is written.
  if (output == targets || num_are_shifted(targets, output, (size_t)count)) {
    return NULL;
  }

  // It refuses the rest: no logits, an output that shares only a part of them, and logits without
  // an answer.
  double *gradient = activation_softmax(logits, output, count);
  if (gradient == NULL) {
    return NULL;
  }
  double target_sum = num_sum(targets, (size_t)count);
  for (int i = 0; i < count; i++) {
    double scaled_probability = target_sum * gradient[i];
    gradient[i] = scaled_probability - targets[i];
  }
  return gradient;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution, as a float.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const float *targets
 *   The right answer: a vector with a probability for each class, each one in
 *   the range [0, 1]. They need not sum to 1.
 * @param int count
 *   How many classes there are, at least 1.
 *
 * @return float
 *   The loss, which is infinite when it doesn't fit into the type, as for a target above 0 whose
 *   logit is -infinity. NAN for a NULL pointer, a count below 1, a target outside the range
 *   [0, 1], NaN included, and logits without an answer: one is NaN or +infinity, or all are
 *   -infinity.
 */
static inline float loss_softmax_cross_entropy_distributionf(const float *logits, const float *targets, int count) {
  if (logits == NULL || targets == NULL || count < 1) {
    return NAN;
  }
  if (!num_are_probabilitiesf(targets, (size_t)count)) {
    return NAN;
  }
  float largest = num_largestf(logits, (size_t)count);

  // Only a finite number less itself is 0. isfinite() would take an infinity of a long double
  // for a finite number under Valgrind, which has no long double of its own.
  int is_finite = (largest - largest == 0);
  if (is_finite == 0) {
    return NAN;
  }
  double sum = loss_internal_exponential_sum_without_largestf(logits, count, largest);
  double log_sum = log1p(sum);
  double loss = 0;
  for (int i = 0; i < count; i++) {
    double distance = (double)largest - (double)logits[i];
    loss += num_weigh(log_sum + distance, (double)targets[i]);
  }
  return (float)loss;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss against a target distribution
 * with respect to each logit, as a float.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const float *targets
 *   The right answer: a vector with a probability for each class, each one in
 *   the range [0, 1]. They need not sum to 1.
 * @param int count
 *   How many classes there are, at least 1.
 * @param float *output
 *   The pointer to a vector of at least count values, where the gradient is written. It can be
 *   the one of the logits. Another place that shares values with them is refused, and so is each
 *   place that shares values with the targets.
 *
 * @return float*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1, a target
 *   outside the range [0, 1], NaN included, an output that the parameter above refuses, and
 *   logits without an answer: one is NaN or +infinity, or all are -infinity. Nothing is
 *   written then.
 */
static inline float* loss_softmax_cross_entropy_distribution_derivativef(const float *logits, const float *targets, int count, float *output) {
  if (targets == NULL || output == NULL || count < 1) {
    return NULL;
  }
  if (!num_are_probabilitiesf(targets, (size_t)count)) {
    return NULL;
  }

  // The targets are read after the softmax is written.
  if (output == targets || num_are_shiftedf(targets, output, (size_t)count)) {
    return NULL;
  }

  // It refuses the rest: no logits, an output that shares only a part of them, and logits without
  // an answer.
  float *gradient = activation_softmaxf(logits, output, count);
  if (gradient == NULL) {
    return NULL;
  }
  double target_sum = num_sumf(targets, (size_t)count);
  for (int i = 0; i < count; i++) {
    double scaled_probability = target_sum * (double)gradient[i];
    gradient[i] = (float)(scaled_probability - (double)targets[i]);
  }
  return gradient;
}

/**
 * Calculate the softmax cross-entropy loss against a target distribution, as a long double.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const long double *targets
 *   The right answer: a vector with a probability for each class, each one in
 *   the range [0, 1]. They need not sum to 1.
 * @param int count
 *   How many classes there are, at least 1.
 *
 * @return long double
 *   The loss, which is infinite when it doesn't fit into the type, as for a target above 0 whose
 *   logit is -infinity. NAN for a NULL pointer, a count below 1, a target outside the range
 *   [0, 1], NaN included, and logits without an answer: one is NaN or +infinity, or all are
 *   -infinity.
 */
static inline long double loss_softmax_cross_entropy_distributionl(const long double *logits, const long double *targets, int count) {
  if (logits == NULL || targets == NULL || count < 1) {
    return NAN;
  }
  if (!num_are_probabilitiesl(targets, (size_t)count)) {
    return NAN;
  }
  long double largest = num_largestl(logits, (size_t)count);

  // Only a finite number less itself is 0. isfinite() would take an infinity of a long double
  // for a finite number under Valgrind, which has no long double of its own.
  int is_finite = (largest - largest == 0);
  if (is_finite == 0) {
    return NAN;
  }
  long double sum = loss_internal_exponential_sum_without_largestl(logits, count, largest);
  long double log_sum = log1pl(sum);
  long double loss = 0;
  for (int i = 0; i < count; i++) {
    long double distance = largest - logits[i];
    loss += num_weighl(log_sum + distance, targets[i]);
  }
  return loss;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss against a target distribution
 * with respect to each logit, as a long double.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const long double *targets
 *   The right answer: a vector with a probability for each class, each one in
 *   the range [0, 1]. They need not sum to 1.
 * @param int count
 *   How many classes there are, at least 1.
 * @param long double *output
 *   The pointer to a vector of at least count values, where the gradient is written. It can be
 *   the one of the logits. Another place that shares values with them is refused, and so is each
 *   place that shares values with the targets.
 *
 * @return long double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1, a target
 *   outside the range [0, 1], NaN included, an output that the parameter above refuses, and
 *   logits without an answer: one is NaN or +infinity, or all are -infinity. Nothing is
 *   written then.
 */
static inline long double* loss_softmax_cross_entropy_distribution_derivativel(const long double *logits, const long double *targets, int count, long double *output) {
  if (targets == NULL || output == NULL || count < 1) {
    return NULL;
  }
  if (!num_are_probabilitiesl(targets, (size_t)count)) {
    return NULL;
  }

  // The targets are read after the softmax is written.
  if (output == targets || num_are_shiftedl(targets, output, (size_t)count)) {
    return NULL;
  }

  // It refuses the rest: no logits, an output that shares only a part of them, and logits without
  // an answer.
  long double *gradient = activation_softmaxl(logits, output, count);
  if (gradient == NULL) {
    return NULL;
  }
  long double target_sum = num_suml(targets, (size_t)count);
  for (int i = 0; i < count; i++) {
    long double scaled_probability = target_sum * gradient[i];
    gradient[i] = scaled_probability - targets[i];
  }
  return gradient;
}

#endif // LOSS_H
