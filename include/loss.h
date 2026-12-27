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
 * - The prediction comes first, and the right answer second. Both can be numbers of one type,
 *   and the compiler can't notice when they are swapped.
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

/**
 * What libloss assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(CHAR_BIT == 8, "libloss needs bytes of 8 bits: the sizes of its numbers are counted in them");
_Static_assert(INT_MAX == 2147483647, "libloss needs an int of 32 bits: the length of a vector is one");
_Static_assert(FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "libloss needs the usual float of 32 bits (IEEE 754): its results would be rounded in another way");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libloss needs the usual double of 64 bits (IEEE 754): its results would be rounded in another way");

/**
 * Mean Square Error / Quadratic Loss Function.
 *
 * The quadratic loss function, often referred to as "squared error loss", measures
 * how far off predictions are from the actual values. It calculates the quadratic
 * loss between the prediction and the target, which is the right answer.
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
  return 0.5f * difference * difference;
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
 *    loss_binary_cross_entropy(logit, target) = -[target * log(sigmoid(logit)) + (1 - target) * log(1 - sigmoid(logit))]
 *
 * 2. The derivative of the binary cross-entropy loss with respect to the logit is:
 *    loss_binary_cross_entropy_derivative(logit, target) = sigmoid(logit) - target
 *
 * The loss computes from the logit in the numerically stable form
 * max(logit, 0) - logit * target + log1p(exp(-|logit|)): the exponential's argument
 * is never positive, so it stays finite for any logit. The derivative uses the
 * activation library's isigmoid: for a large negative logit, its exponential
 * overflows to infinity and the division gives 0, so the derivative stays
 * finite too. The loss keeps its own stable form, because
 * log1p(exp(-|logit|)) is neither a sigmoid nor a softmax.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.2: equations 6.24 to 6.26, for a target of 0 or 1. The
 *   section also says why the loss is computed from the logit.
 */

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
  if (target < 0 || target > 1) {
    return NAN;
  }
  double absolute_logit = fabs(logit);
  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  double exponential = exp(-absolute_logit);
  double positive_logit = fmax(logit, 0);
  double linear_term = positive_logit - logit * target;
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
  if (target < 0 || target > 1) {
    return NAN;
  }
  return isigmoid(logit) - target;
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
  if (target < 0 || target > 1) {
    return NAN;
  }
  float absolute_logit = fabsf(logit);
  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  float exponential = expf(-absolute_logit);
  float positive_logit = fmaxf(logit, 0);
  float linear_term = positive_logit - logit * target;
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
  if (target < 0 || target > 1) {
    return NAN;
  }
  return isigmoidf(logit) - target;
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
  if (target < 0 || target > 1) {
    return NAN;
  }
  long double absolute_logit = fabsl(logit);
  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  long double exponential = expl(-absolute_logit);
  long double positive_logit = fmaxl(logit, 0);
  long double linear_term = positive_logit - logit * target;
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
  if (target < 0 || target > 1) {
    return NAN;
  }
  return isigmoidl(logit) - target;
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
 *    loss_softmax_cross_entropy_derivative(logits, count, target_class, output) = softmax(logits) - onehot(target_class)
 *
 * Both functions compute from the logits with the largest logit subtracted before
 * exponentiating, so they stay finite for large logits.
 *
 * The loss keeps its own stable form, because -log(softmax(logits)[target_class])
 * would lose the stability: for the logits {1000, -1000} and the class 1, the
 * softmax underflows to 0 and its log gives infinity, where the loss is 2000;
 * only the derivative reuses the activation library's isoftmax.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: the loss is equation 6.30 with the other sign,
 *   and the largest logit is subtracted as in equation 6.33.
 */

/**
 * Give the largest of some logits; a step of the two softmax losses.
 *
 * @param const double *logits
 *   The logits.
 * @param int count
 *   How many there are, at least 1.
 *
 * @return double
 *   The largest one.
 */
static inline double loss_internal_largest_logit(const double *logits, int count) {
  double largest = logits[0];
  for (int i = 1; i < count; i++) {
    if (logits[i] > largest) {
      largest = logits[i];
    }
  }
  return largest;
}

/**
 * Calculate the logarithm of the sum of the exponentials of some logits, each less the
 * largest one; a step of the two softmax losses.
 *
 * Without that difference, exp() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33.
 *
 * @param const double *logits
 *   The logits.
 * @param int count
 *   How many there are.
 * @param double largest
 *   The largest one of them.
 *
 * @return double
 *   The logarithm.
 */
static inline double loss_internal_log_exponential_sum(const double *logits, int count, double largest) {
  double sum = 0;
  for (int i = 0; i < count; i++) {
    sum += exp(logits[i] - largest);
  }
  return log(sum);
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
 *   The loss; NAN for a NULL pointer, a count below 1 or a class outside the vector.
 */
static inline double loss_softmax_cross_entropy(const double *logits, int count, int target_class) {
  // No class fits a count below 1, so that one is refused here too.
  if (logits == NULL || target_class < 0 || target_class >= count) {
    return NAN;
  }
  double largest = loss_internal_largest_logit(logits, count);
  double log_sum = loss_internal_log_exponential_sum(logits, count, largest);
  double shifted_target_logit = logits[target_class] - largest;
  return log_sum - shifted_target_logit;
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
 *   The pointer to a vector of at least count values, where the gradient is written.
 *
 * @return double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1 or a
 *   class outside the vector; nothing is written then.
 */
static inline double *loss_softmax_cross_entropy_derivative(const double *logits, int count, int target_class, double *output) {
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // No class fits a count below 1, so that one is refused here too.
  if (target_class < 0 || target_class >= count) {
    return NULL;
  }
  double *gradient = isoftmax(logits, output, count);
  gradient[target_class] -= 1;
  return gradient;
}

/**
 * Give the largest of some logits; a step of the two softmax losses.
 *
 * @param const float *logits
 *   The logits.
 * @param int count
 *   How many there are, at least 1.
 *
 * @return float
 *   The largest one.
 */
static inline float loss_internal_largest_logitf(const float *logits, int count) {
  float largest = logits[0];
  for (int i = 1; i < count; i++) {
    if (logits[i] > largest) {
      largest = logits[i];
    }
  }
  return largest;
}

/**
 * Calculate the logarithm of the sum of the exponentials of some logits, each less the
 * largest one; a step of the two softmax losses.
 *
 * Without that difference, exp() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33.
 *
 * @param const float *logits
 *   The logits.
 * @param int count
 *   How many there are.
 * @param float largest
 *   The largest one of them.
 *
 * @return float
 *   The logarithm.
 */
static inline float loss_internal_log_exponential_sumf(const float *logits, int count, float largest) {
  float sum = 0;
  for (int i = 0; i < count; i++) {
    sum += expf(logits[i] - largest);
  }
  return logf(sum);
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
 *   The loss; NAN for a NULL pointer, a count below 1 or a class outside the vector.
 */
static inline float loss_softmax_cross_entropyf(const float *logits, int count, int target_class) {
  // No class fits a count below 1, so that one is refused here too.
  if (logits == NULL || target_class < 0 || target_class >= count) {
    return NAN;
  }
  float largest = loss_internal_largest_logitf(logits, count);
  float log_sum = loss_internal_log_exponential_sumf(logits, count, largest);
  float shifted_target_logit = logits[target_class] - largest;
  return log_sum - shifted_target_logit;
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
 *   The pointer to a vector of at least count values, where the gradient is written.
 *
 * @return float*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1 or a
 *   class outside the vector; nothing is written then.
 */
static inline float *loss_softmax_cross_entropy_derivativef(const float *logits, int count, int target_class, float *output) {
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // No class fits a count below 1, so that one is refused here too.
  if (target_class < 0 || target_class >= count) {
    return NULL;
  }
  float *gradient = isoftmaxf(logits, output, count);
  gradient[target_class] -= 1;
  return gradient;
}

/**
 * Give the largest of some logits; a step of the two softmax losses.
 *
 * @param const long double *logits
 *   The logits.
 * @param int count
 *   How many there are, at least 1.
 *
 * @return long double
 *   The largest one.
 */
static inline long double loss_internal_largest_logitl(const long double *logits, int count) {
  long double largest = logits[0];
  for (int i = 1; i < count; i++) {
    if (logits[i] > largest) {
      largest = logits[i];
    }
  }
  return largest;
}

/**
 * Calculate the logarithm of the sum of the exponentials of some logits, each less the
 * largest one; a step of the two softmax losses.
 *
 * Without that difference, exp() overflows for a large logit. With it, no exponential is
 * above 1, and the loss stays the same: Deep Learning, equation 6.33.
 *
 * @param const long double *logits
 *   The logits.
 * @param int count
 *   How many there are.
 * @param long double largest
 *   The largest one of them.
 *
 * @return long double
 *   The logarithm.
 */
static inline long double loss_internal_log_exponential_suml(const long double *logits, int count, long double largest) {
  long double sum = 0;
  for (int i = 0; i < count; i++) {
    sum += expl(logits[i] - largest);
  }
  return logl(sum);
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
 *   The loss; NAN for a NULL pointer, a count below 1 or a class outside the vector.
 */
static inline long double loss_softmax_cross_entropyl(const long double *logits, int count, int target_class) {
  // No class fits a count below 1, so that one is refused here too.
  if (logits == NULL || target_class < 0 || target_class >= count) {
    return NAN;
  }
  long double largest = loss_internal_largest_logitl(logits, count);
  long double log_sum = loss_internal_log_exponential_suml(logits, count, largest);
  long double shifted_target_logit = logits[target_class] - largest;
  return log_sum - shifted_target_logit;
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
 *   The pointer to a vector of at least count values, where the gradient is written.
 *
 * @return long double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1 or a
 *   class outside the vector; nothing is written then.
 */
static inline long double *loss_softmax_cross_entropy_derivativel(const long double *logits, int count, int target_class, long double *output) {
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // No class fits a count below 1, so that one is refused here too.
  if (target_class < 0 || target_class >= count) {
    return NULL;
  }
  long double *gradient = isoftmaxl(logits, output, count);
  gradient[target_class] -= 1;
  return gradient;
}

/**
 * Softmax Cross-Entropy Against a Target Distribution Loss Function.
 *
 * The softmax cross-entropy against a target distribution measures the
 * difference between a row of target probabilities, one class per entry, and
 * the probability distribution that the softmax of the logits assigns to every
 * class. It is the general form of the softmax cross-entropy loss: the class
 * form is the special case of a one-hot row.
 *
 * 1. Definition:
 *    loss_softmax_cross_entropy_distribution(logits, targets, count) = sum_i targets[i] * (L - (logits[i] - max_logit))
 *    with L = log(sum_j exp(logits[j] - max_logit)) and max_logit the largest logit.
 *
 * 2. The derivative of the loss with respect to the logits is:
 *    loss_softmax_cross_entropy_distribution_derivative(logits, targets, count, output)[i] = S * softmax(logits)[i] - targets[i]
 *    with S the sum of the targets in index order.
 *
 * Both functions compute from the logits with the largest logit subtracted
 * before exponentiating, so they stay finite for large logits. Each target
 * must be a probability, in [0, 1]; the targets need not sum to 1, both
 * formulas are exact for any such row. The loss skips a term whose target is
 * 0, so 0 * log(0) counts as 0 and a logit far below the largest cannot turn
 * the loss into NaN. The derivative checks every target before it writes
 * anything.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: each term is equation 6.30 with the other sign,
 *   and the largest logit is subtracted as in equation 6.33.
 */

/**
 * Tell whether each target is a probability; a step of the two functions below.
 *
 * @param const double *targets
 *   The targets.
 * @param int count
 *   How many there are.
 *
 * @return int
 *   1 when each one is in the range [0, 1]; 0 when one is outside, or NaN.
 */
static inline int loss_internal_are_probabilities(const double *targets, int count) {
  for (int i = 0; i < count; i++) {
    // NaN is neither below 0 nor above 1, so it has a question of its own.
    if (targets[i] < 0 || targets[i] > 1 || isnan(targets[i])) {
      return 0;
    }
  }
  return 1;
}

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
 *   The loss; NAN for a NULL pointer, a count below 1 or a target outside the range
 *   [0, 1], NaN included.
 */
static inline double loss_softmax_cross_entropy_distribution(const double *logits, const double *targets, int count) {
  if (logits == NULL || targets == NULL || count < 1) {
    return NAN;
  }
  if (!loss_internal_are_probabilities(targets, count)) {
    return NAN;
  }
  double largest = loss_internal_largest_logit(logits, count);
  double log_sum = loss_internal_log_exponential_sum(logits, count, largest);
  double loss = 0;
  for (int i = 0; i < count; i++) {
    // The loss of a class may be infinite, and infinity times a target of 0 is NaN.
    if (targets[i] > 0) {
      double shifted_logit = logits[i] - largest;
      double class_loss = log_sum - shifted_logit;
      loss += targets[i] * class_loss;
    }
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
 *   The pointer to a vector of at least count values, where the gradient is written; it must
 *   not overlap targets.
 *
 * @return double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1 or a
 *   target outside the range [0, 1], NaN included; nothing is written then.
 */
static inline double *loss_softmax_cross_entropy_distribution_derivative(const double *logits, const double *targets, int count, double *output) {
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  if (count < 1 || !loss_internal_are_probabilities(targets, count)) {
    return NULL;
  }
  double target_sum = 0;
  for (int i = 0; i < count; i++) {
    target_sum += targets[i];
  }
  double *gradient = isoftmax(logits, output, count);
  for (int i = 0; i < count; i++) {
    double scaled_probability = target_sum * gradient[i];
    gradient[i] = scaled_probability - targets[i];
  }
  return gradient;
}

/**
 * Tell whether each target is a probability; a step of the two functions below.
 *
 * @param const float *targets
 *   The targets.
 * @param int count
 *   How many there are.
 *
 * @return int
 *   1 when each one is in the range [0, 1]; 0 when one is outside, or NaN.
 */
static inline int loss_internal_are_probabilitiesf(const float *targets, int count) {
  for (int i = 0; i < count; i++) {
    // NaN is neither below 0 nor above 1, so it has a question of its own.
    if (targets[i] < 0 || targets[i] > 1 || isnan(targets[i])) {
      return 0;
    }
  }
  return 1;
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
 *   The loss; NAN for a NULL pointer, a count below 1 or a target outside the range
 *   [0, 1], NaN included.
 */
static inline float loss_softmax_cross_entropy_distributionf(const float *logits, const float *targets, int count) {
  if (logits == NULL || targets == NULL || count < 1) {
    return NAN;
  }
  if (!loss_internal_are_probabilitiesf(targets, count)) {
    return NAN;
  }
  float largest = loss_internal_largest_logitf(logits, count);
  float log_sum = loss_internal_log_exponential_sumf(logits, count, largest);
  float loss = 0;
  for (int i = 0; i < count; i++) {
    // The loss of a class may be infinite, and infinity times a target of 0 is NaN.
    if (targets[i] > 0) {
      float shifted_logit = logits[i] - largest;
      float class_loss = log_sum - shifted_logit;
      loss += targets[i] * class_loss;
    }
  }
  return loss;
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
 *   The pointer to a vector of at least count values, where the gradient is written; it must
 *   not overlap targets.
 *
 * @return float*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1 or a
 *   target outside the range [0, 1], NaN included; nothing is written then.
 */
static inline float *loss_softmax_cross_entropy_distribution_derivativef(const float *logits, const float *targets, int count, float *output) {
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  if (count < 1 || !loss_internal_are_probabilitiesf(targets, count)) {
    return NULL;
  }
  float target_sum = 0;
  for (int i = 0; i < count; i++) {
    target_sum += targets[i];
  }
  float *gradient = isoftmaxf(logits, output, count);
  for (int i = 0; i < count; i++) {
    float scaled_probability = target_sum * gradient[i];
    gradient[i] = scaled_probability - targets[i];
  }
  return gradient;
}

/**
 * Tell whether each target is a probability; a step of the two functions below.
 *
 * @param const long double *targets
 *   The targets.
 * @param int count
 *   How many there are.
 *
 * @return int
 *   1 when each one is in the range [0, 1]; 0 when one is outside, or NaN.
 */
static inline int loss_internal_are_probabilitiesl(const long double *targets, int count) {
  for (int i = 0; i < count; i++) {
    // NaN is neither below 0 nor above 1, so it has a question of its own.
    if (targets[i] < 0 || targets[i] > 1 || isnan(targets[i])) {
      return 0;
    }
  }
  return 1;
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
 *   The loss; NAN for a NULL pointer, a count below 1 or a target outside the range
 *   [0, 1], NaN included.
 */
static inline long double loss_softmax_cross_entropy_distributionl(const long double *logits, const long double *targets, int count) {
  if (logits == NULL || targets == NULL || count < 1) {
    return NAN;
  }
  if (!loss_internal_are_probabilitiesl(targets, count)) {
    return NAN;
  }
  long double largest = loss_internal_largest_logitl(logits, count);
  long double log_sum = loss_internal_log_exponential_suml(logits, count, largest);
  long double loss = 0;
  for (int i = 0; i < count; i++) {
    // The loss of a class may be infinite, and infinity times a target of 0 is NaN.
    if (targets[i] > 0) {
      long double shifted_logit = logits[i] - largest;
      long double class_loss = log_sum - shifted_logit;
      loss += targets[i] * class_loss;
    }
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
 *   The pointer to a vector of at least count values, where the gradient is written; it must
 *   not overlap targets.
 *
 * @return long double*
 *   The output vector with the gradient. NULL for a NULL pointer, a count below 1 or a
 *   target outside the range [0, 1], NaN included; nothing is written then.
 */
static inline long double *loss_softmax_cross_entropy_distribution_derivativel(const long double *logits, const long double *targets, int count, long double *output) {
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  if (count < 1 || !loss_internal_are_probabilitiesl(targets, count)) {
    return NULL;
  }
  long double target_sum = 0;
  for (int i = 0; i < count; i++) {
    target_sum += targets[i];
  }
  long double *gradient = isoftmaxl(logits, output, count);
  for (int i = 0; i < count; i++) {
    long double scaled_probability = target_sum * gradient[i];
    gradient[i] = scaled_probability - targets[i];
  }
  return gradient;
}

#endif // LOSS_H
