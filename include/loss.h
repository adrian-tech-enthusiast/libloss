/**
 * @file loss.h
 * @brief The loss functions of neural networks, and their derivatives.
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
 * loss between the true value 'y' and the prediction 'y_hat'.
 *
 * 1. Definition:
 *    iquadratic_loss(y, y_hat) = (1/2) * (y - y_hat)^2
 *
 * 2. The derivative of the quadratic loss function with respect to the predicted value y_hat is:
 *    iquadratic_loss'(y, y_hat) = y_hat - y
 *
 * @see https://www.deeplearningbook.org/contents/ml.html
 *   Deep Learning, section 5.1.4: the mean squared error, equation 5.4. This is one
 *   term of it, times 1/2.
 */

/**
 * Calculate the quadratic loss of one prediction, as a double.
 *
 * @param double y
 *   The expected double value.
 * @param double y_hat
 *   The predicted double value.
 *
 * @return double
 *   The quadratic loss.
 */
static inline double iquadratic_loss(double y, double y_hat) {
  double difference = y - y_hat;
  return 0.5 * difference * difference;
}

/**
 * Calculate the derivative of the quadratic loss with respect to the prediction, as a double.
 *
 * @param double y
 *   The expected double value.
 * @param double y_hat
 *   The predicted double value.
 *
 * @return double
 *   The derivative.
 */
static inline double iquadratic_loss_derivative(double y, double y_hat) {
  return y_hat - y;
}

/**
 * Calculate the quadratic loss of one prediction, as a float.
 *
 * @param float y
 *   The expected float value.
 * @param float y_hat
 *   The predicted float value.
 *
 * @return float
 *   The quadratic loss.
 */
static inline float iquadratic_lossf(float y, float y_hat) {
  float difference = y - y_hat;
  return 0.5f * difference * difference;
}

/**
 * Calculate the derivative of the quadratic loss with respect to the prediction, as a float.
 *
 * @param float y
 *   The expected float value.
 * @param float y_hat
 *   The predicted float value.
 *
 * @return float
 *   The derivative.
 */
static inline float iquadratic_lossf_derivative(float y, float y_hat) {
  return y_hat - y;
}

/**
 * Calculate the quadratic loss of one prediction, as a long double.
 *
 * @param long double y
 *   The expected long double value.
 * @param long double y_hat
 *   The predicted long double value.
 *
 * @return long double
 *   The quadratic loss.
 */
static inline long double iquadratic_lossl(long double y, long double y_hat) {
  long double difference = y - y_hat;
  return 0.5L * difference * difference;
}

/**
 * Calculate the derivative of the quadratic loss with respect to the prediction, as a long double.
 *
 * @param long double y
 *   The expected long double value.
 * @param long double y_hat
 *   The predicted long double value.
 *
 * @return long double
 *   The derivative.
 */
static inline long double iquadratic_lossl_derivative(long double y, long double y_hat) {
  return y_hat - y;
}

/**
 * Binary Cross-Entropy Loss Function.
 *
 * The binary cross-entropy loss measures the difference between the expected
 * value y and the probability that the sigmoid of the logit assigns to class 1.
 * It is the loss of binary classification problems trained on logits.
 *
 * 1. Definition:
 *    ibinary_cross_entropy(y, logit) = -[y * log(sigmoid(logit)) + (1 - y) * log(1 - sigmoid(logit))]
 *
 * 2. The derivative of the binary cross-entropy loss with respect to the logit is:
 *    ibinary_cross_entropy_derivative(y, logit) = sigmoid(logit) - y
 *
 * The loss computes from the logit in the numerically stable form
 * max(logit, 0) - logit * y + log1p(exp(-|logit|)): the exponential's argument
 * is never positive, so it stays finite for any logit. The derivative uses the
 * activation library's isigmoid: for a large negative logit, its exponential
 * overflows to infinity and the division gives 0, so the derivative stays
 * finite too. The loss keeps its own stable form, because
 * log1p(exp(-|logit|)) is neither a sigmoid nor a softmax.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.2: equations 6.24 to 6.26, for a y of 0 or 1. The
 *   section also says why the loss is computed from the logit.
 */

/**
 * Calculate the binary cross-entropy loss, as a double.
 *
 * @param double y
 *   The expected value, in the range [0, 1].
 * @param double logit
 *   The predicted logit: the raw score before the sigmoid.
 *
 * @return double
 *   The loss; NAN for a y outside the range [0, 1].
 */
static inline double ibinary_cross_entropy(double y, double logit) {
  if (y < 0 || y > 1) {
    return NAN;
  }
  double absolute_logit = fabs(logit);
  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  double exponential = exp(-absolute_logit);
  double positive_logit = fmax(logit, 0);
  double linear_term = positive_logit - logit * y;
  return linear_term + log1p(exponential);
}

/**
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit, as
 * a double.
 *
 * @param double y
 *   The expected value, in the range [0, 1].
 * @param double logit
 *   The predicted logit: the raw score before the sigmoid.
 *
 * @return double
 *   The derivative; NAN for a y outside the range [0, 1].
 */
static inline double ibinary_cross_entropy_derivative(double y, double logit) {
  if (y < 0 || y > 1) {
    return NAN;
  }
  return isigmoid(logit) - y;
}

/**
 * Calculate the binary cross-entropy loss, as a float.
 *
 * @param float y
 *   The expected value, in the range [0, 1].
 * @param float logit
 *   The predicted logit: the raw score before the sigmoid.
 *
 * @return float
 *   The loss; NAN for a y outside the range [0, 1].
 */
static inline float ibinary_cross_entropyf(float y, float logit) {
  if (y < 0 || y > 1) {
    return NAN;
  }
  float absolute_logit = fabsf(logit);
  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  float exponential = expf(-absolute_logit);
  float positive_logit = fmaxf(logit, 0);
  float linear_term = positive_logit - logit * y;
  return linear_term + log1pf(exponential);
}

/**
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit, as
 * a float.
 *
 * @param float y
 *   The expected value, in the range [0, 1].
 * @param float logit
 *   The predicted logit: the raw score before the sigmoid.
 *
 * @return float
 *   The derivative; NAN for a y outside the range [0, 1].
 */
static inline float ibinary_cross_entropyf_derivative(float y, float logit) {
  if (y < 0 || y > 1) {
    return NAN;
  }
  return isigmoidf(logit) - y;
}

/**
 * Calculate the binary cross-entropy loss, as a long double.
 *
 * @param long double y
 *   The expected value, in the range [0, 1].
 * @param long double logit
 *   The predicted logit: the raw score before the sigmoid.
 *
 * @return long double
 *   The loss; NAN for a y outside the range [0, 1].
 */
static inline long double ibinary_cross_entropyl(long double y, long double logit) {
  if (y < 0 || y > 1) {
    return NAN;
  }
  long double absolute_logit = fabsl(logit);
  // This exponential is at most 1. log1p() keeps the digits of a tiny one.
  long double exponential = expl(-absolute_logit);
  long double positive_logit = fmaxl(logit, 0);
  long double linear_term = positive_logit - logit * y;
  return linear_term + log1pl(exponential);
}

/**
 * Calculate the derivative of the binary cross-entropy loss with respect to the logit, as
 * a long double.
 *
 * @param long double y
 *   The expected value, in the range [0, 1].
 * @param long double logit
 *   The predicted logit: the raw score before the sigmoid.
 *
 * @return long double
 *   The derivative; NAN for a y outside the range [0, 1].
 */
static inline long double ibinary_cross_entropyl_derivative(long double y, long double logit) {
  if (y < 0 || y > 1) {
    return NAN;
  }
  return isigmoidl(logit) - y;
}

/**
 * Softmax Cross-Entropy Loss Function.
 *
 * The softmax cross-entropy loss measures the difference between the target class
 * and the probability distribution that the softmax of the logits assigns to every
 * class. It is the loss of multiclass classification problems trained on logits.
 *
 * 1. Definition:
 *    isoftmax_cross_entropy(logits, len, target) = -log(softmax(logits)[target])
 *
 * 2. The derivative of the softmax cross-entropy loss with respect to the logits is:
 *    isoftmax_cross_entropy_derivative(logits, len, target, output) = softmax(logits) - onehot(target)
 *
 * Both functions compute from the logits with the largest logit subtracted before
 * exponentiating, so they stay finite for large logits.
 *
 * The loss keeps its own stable form, because -log(softmax(logits)[target])
 * would lose the stability: for the logits {1000, -1000} and target 1, the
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
 * @param int len
 *   How many there are, at least 1.
 *
 * @return double
 *   The largest one.
 */
static inline double loss_largest_logit(const double *logits, int len) {
  double largest = logits[0];
  for (int i = 1; i < len; i++) {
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
 * @param int len
 *   How many there are.
 * @param double largest
 *   The largest one of them.
 *
 * @return double
 *   The logarithm.
 */
static inline double loss_log_exponential_sum(const double *logits, int len, double largest) {
  double sum = 0;
  for (int i = 0; i < len; i++) {
    sum += exp(logits[i] - largest);
  }
  return log(sum);
}

/**
 * Calculate the softmax cross-entropy loss for one target class, as a double.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 *
 * @return double
 *   The loss; NAN for a NULL pointer, a length below 1 or a target outside the vector.
 */
static inline double isoftmax_cross_entropy(const double *logits, int len, int target) {
  // No target fits a length below 1, so that one is refused here too.
  if (logits == NULL || target < 0 || target >= len) {
    return NAN;
  }
  double largest = loss_largest_logit(logits, len);
  double log_sum = loss_log_exponential_sum(logits, len, largest);
  double shifted_target_logit = logits[target] - largest;
  return log_sum - shifted_target_logit;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss for one target class with
 * respect to each logit, as a double.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 * @param double *output
 *   The pointer to a vector of at least len values, where the gradient is written.
 *
 * @return double*
 *   The output vector with the gradient. NULL for a NULL pointer, a length below 1 or a
 *   target outside the vector; nothing is written then.
 */
static inline double *isoftmax_cross_entropy_derivative(const double *logits, int len, int target, double *output) {
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // No target fits a length below 1, so that one is refused here too.
  if (target < 0 || target >= len) {
    return NULL;
  }
  double *gradient = isoftmax(logits, output, len);
  gradient[target] -= 1;
  return gradient;
}

/**
 * Give the largest of some logits; a step of the two softmax losses.
 *
 * @param const float *logits
 *   The logits.
 * @param int len
 *   How many there are, at least 1.
 *
 * @return float
 *   The largest one.
 */
static inline float loss_largest_logitf(const float *logits, int len) {
  float largest = logits[0];
  for (int i = 1; i < len; i++) {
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
 * @param int len
 *   How many there are.
 * @param float largest
 *   The largest one of them.
 *
 * @return float
 *   The logarithm.
 */
static inline float loss_log_exponential_sumf(const float *logits, int len, float largest) {
  float sum = 0;
  for (int i = 0; i < len; i++) {
    sum += expf(logits[i] - largest);
  }
  return logf(sum);
}

/**
 * Calculate the softmax cross-entropy loss for one target class, as a float.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 *
 * @return float
 *   The loss; NAN for a NULL pointer, a length below 1 or a target outside the vector.
 */
static inline float isoftmax_cross_entropyf(const float *logits, int len, int target) {
  // No target fits a length below 1, so that one is refused here too.
  if (logits == NULL || target < 0 || target >= len) {
    return NAN;
  }
  float largest = loss_largest_logitf(logits, len);
  float log_sum = loss_log_exponential_sumf(logits, len, largest);
  float shifted_target_logit = logits[target] - largest;
  return log_sum - shifted_target_logit;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss for one target class with
 * respect to each logit, as a float.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 * @param float *output
 *   The pointer to a vector of at least len values, where the gradient is written.
 *
 * @return float*
 *   The output vector with the gradient. NULL for a NULL pointer, a length below 1 or a
 *   target outside the vector; nothing is written then.
 */
static inline float *isoftmax_cross_entropyf_derivative(const float *logits, int len, int target, float *output) {
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // No target fits a length below 1, so that one is refused here too.
  if (target < 0 || target >= len) {
    return NULL;
  }
  float *gradient = isoftmaxf(logits, output, len);
  gradient[target] -= 1;
  return gradient;
}

/**
 * Give the largest of some logits; a step of the two softmax losses.
 *
 * @param const long double *logits
 *   The logits.
 * @param int len
 *   How many there are, at least 1.
 *
 * @return long double
 *   The largest one.
 */
static inline long double loss_largest_logitl(const long double *logits, int len) {
  long double largest = logits[0];
  for (int i = 1; i < len; i++) {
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
 * @param int len
 *   How many there are.
 * @param long double largest
 *   The largest one of them.
 *
 * @return long double
 *   The logarithm.
 */
static inline long double loss_log_exponential_suml(const long double *logits, int len, long double largest) {
  long double sum = 0;
  for (int i = 0; i < len; i++) {
    sum += expl(logits[i] - largest);
  }
  return logl(sum);
}

/**
 * Calculate the softmax cross-entropy loss for one target class, as a long double.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 *
 * @return long double
 *   The loss; NAN for a NULL pointer, a length below 1 or a target outside the vector.
 */
static inline long double isoftmax_cross_entropyl(const long double *logits, int len, int target) {
  // No target fits a length below 1, so that one is refused here too.
  if (logits == NULL || target < 0 || target >= len) {
    return NAN;
  }
  long double largest = loss_largest_logitl(logits, len);
  long double log_sum = loss_log_exponential_suml(logits, len, largest);
  long double shifted_target_logit = logits[target] - largest;
  return log_sum - shifted_target_logit;
}

/**
 * Calculate the derivative of the softmax cross-entropy loss for one target class with
 * respect to each logit, as a long double.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 * @param long double *output
 *   The pointer to a vector of at least len values, where the gradient is written.
 *
 * @return long double*
 *   The output vector with the gradient. NULL for a NULL pointer, a length below 1 or a
 *   target outside the vector; nothing is written then.
 */
static inline long double *isoftmax_cross_entropyl_derivative(const long double *logits, int len, int target, long double *output) {
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // No target fits a length below 1, so that one is refused here too.
  if (target < 0 || target >= len) {
    return NULL;
  }
  long double *gradient = isoftmaxl(logits, output, len);
  gradient[target] -= 1;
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
 *    isoftmax_cross_entropy_distribution(logits, targets, len) = sum_i targets[i] * (L - (logits[i] - max_logit))
 *    with L = log(sum_j exp(logits[j] - max_logit)) and max_logit the largest logit.
 *
 * 2. The derivative of the loss with respect to the logits is:
 *    isoftmax_cross_entropy_distribution_derivative(logits, targets, len, output)[i] = S * softmax(logits)[i] - targets[i]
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
 * @param int len
 *   How many there are.
 *
 * @return int
 *   1 when each one is in the range [0, 1]; 0 when one is outside, or NaN.
 */
static inline int loss_are_targets_valid(const double *targets, int len) {
  for (int i = 0; i < len; i++) {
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
 *   The pointer to a vector with the target probabilities: one class per entry, each in
 *   the range [0, 1]. They need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 *
 * @return double
 *   The loss; NAN for a NULL pointer, a length below 1 or a target outside the range
 *   [0, 1], NaN included.
 */
static inline double isoftmax_cross_entropy_distribution(const double *logits, const double *targets, int len) {
  if (logits == NULL || targets == NULL || len < 1) {
    return NAN;
  }
  if (!loss_are_targets_valid(targets, len)) {
    return NAN;
  }
  double largest = loss_largest_logit(logits, len);
  double log_sum = loss_log_exponential_sum(logits, len, largest);
  double loss = 0;
  for (int i = 0; i < len; i++) {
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
 *   The pointer to a vector with the target probabilities: one class per entry, each in
 *   the range [0, 1]. They need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 * @param double *output
 *   The pointer to a vector of at least len values, where the gradient is written; it must
 *   not overlap targets.
 *
 * @return double*
 *   The output vector with the gradient. NULL for a NULL pointer, a length below 1 or a
 *   target outside the range [0, 1], NaN included; nothing is written then.
 */
static inline double *isoftmax_cross_entropy_distribution_derivative(const double *logits, const double *targets, int len, double *output) {
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  if (len < 1 || !loss_are_targets_valid(targets, len)) {
    return NULL;
  }
  double target_sum = 0;
  for (int i = 0; i < len; i++) {
    target_sum += targets[i];
  }
  double *gradient = isoftmax(logits, output, len);
  for (int i = 0; i < len; i++) {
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
 * @param int len
 *   How many there are.
 *
 * @return int
 *   1 when each one is in the range [0, 1]; 0 when one is outside, or NaN.
 */
static inline int loss_are_targets_validf(const float *targets, int len) {
  for (int i = 0; i < len; i++) {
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
 *   The pointer to a vector with the target probabilities: one class per entry, each in
 *   the range [0, 1]. They need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 *
 * @return float
 *   The loss; NAN for a NULL pointer, a length below 1 or a target outside the range
 *   [0, 1], NaN included.
 */
static inline float isoftmax_cross_entropy_distributionf(const float *logits, const float *targets, int len) {
  if (logits == NULL || targets == NULL || len < 1) {
    return NAN;
  }
  if (!loss_are_targets_validf(targets, len)) {
    return NAN;
  }
  float largest = loss_largest_logitf(logits, len);
  float log_sum = loss_log_exponential_sumf(logits, len, largest);
  float loss = 0;
  for (int i = 0; i < len; i++) {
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
 *   The pointer to a vector with the target probabilities: one class per entry, each in
 *   the range [0, 1]. They need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 * @param float *output
 *   The pointer to a vector of at least len values, where the gradient is written; it must
 *   not overlap targets.
 *
 * @return float*
 *   The output vector with the gradient. NULL for a NULL pointer, a length below 1 or a
 *   target outside the range [0, 1], NaN included; nothing is written then.
 */
static inline float *isoftmax_cross_entropy_distributionf_derivative(const float *logits, const float *targets, int len, float *output) {
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  if (len < 1 || !loss_are_targets_validf(targets, len)) {
    return NULL;
  }
  float target_sum = 0;
  for (int i = 0; i < len; i++) {
    target_sum += targets[i];
  }
  float *gradient = isoftmaxf(logits, output, len);
  for (int i = 0; i < len; i++) {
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
 * @param int len
 *   How many there are.
 *
 * @return int
 *   1 when each one is in the range [0, 1]; 0 when one is outside, or NaN.
 */
static inline int loss_are_targets_validl(const long double *targets, int len) {
  for (int i = 0; i < len; i++) {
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
 *   The pointer to a vector with the target probabilities: one class per entry, each in
 *   the range [0, 1]. They need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 *
 * @return long double
 *   The loss; NAN for a NULL pointer, a length below 1 or a target outside the range
 *   [0, 1], NaN included.
 */
static inline long double isoftmax_cross_entropy_distributionl(const long double *logits, const long double *targets, int len) {
  if (logits == NULL || targets == NULL || len < 1) {
    return NAN;
  }
  if (!loss_are_targets_validl(targets, len)) {
    return NAN;
  }
  long double largest = loss_largest_logitl(logits, len);
  long double log_sum = loss_log_exponential_suml(logits, len, largest);
  long double loss = 0;
  for (int i = 0; i < len; i++) {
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
 *   The pointer to a vector with the target probabilities: one class per entry, each in
 *   the range [0, 1]. They need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 * @param long double *output
 *   The pointer to a vector of at least len values, where the gradient is written; it must
 *   not overlap targets.
 *
 * @return long double*
 *   The output vector with the gradient. NULL for a NULL pointer, a length below 1 or a
 *   target outside the range [0, 1], NaN included; nothing is written then.
 */
static inline long double *isoftmax_cross_entropy_distributionl_derivative(const long double *logits, const long double *targets, int len, long double *output) {
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  if (len < 1 || !loss_are_targets_validl(targets, len)) {
    return NULL;
  }
  long double target_sum = 0;
  for (int i = 0; i < len; i++) {
    target_sum += targets[i];
  }
  long double *gradient = isoftmaxl(logits, output, len);
  for (int i = 0; i < len; i++) {
    long double scaled_probability = target_sum * gradient[i];
    gradient[i] = scaled_probability - targets[i];
  }
  return gradient;
}

#endif // LOSS_H
