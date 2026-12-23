/**
 * @file loss.h
 * @brief The loss functions of neural networks, and their derivatives.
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
 * Note: We define the function as 'static inline' to enhance performance
 * and reduce execution time. This choice is made because the function is
 * lightweight and frequently utilized, allowing it to be seamlessly integrated
 * into the code where it is invoked. Consequently, this approach minimizes the
 * overhead typically incurred by function calls.
 *
 * @see https://www.deeplearningbook.org/contents/ml.html
 *   Deep Learning, section 5.1.4: the mean squared error, equation 5.4. This is one
 *   term of it, times 1/2.
 */

/**
 * Calculates the quadratic loss for given predicted and expected double values.
 *
 * @param double y
 *   The expected double value.
 * @param double y_hat
 *   The predicted double value.
 *
 * @return double
 *   The quadratic loss value as a double.
 */
static inline double iquadratic_loss(double y, double y_hat) {
  double diff = y - y_hat;
  return 0.5 * diff * diff;
}

/**
 * Calculates the derivative of the quadratic loss for the given predicted and expected double values.
 *
 * @param double y
 *   The expected double value.
 * @param double y_hat
 *   The predicted double value.
 *
 * @return double
 *   The derivative of the quadratic loss function as a double.
 */
static inline double iquadratic_loss_derivative(double y, double y_hat) {
  return y_hat - y;
}

/**
 * Calculates the quadratic loss for given predicted and expected float values.
 *
 * @param float y
 *   The expected float value.
 * @param float y_hat
 *   The predicted float value.
 *
 * @return float
 *   The quadratic loss value as a float.
 */
static inline float iquadratic_lossf(float y, float y_hat) {
  float diff = y - y_hat;
  return 0.5f * diff * diff;
}

/**
 * Calculates the derivative of the quadratic loss for the given predicted and expected float values.
 *
 * @param float y
 *   The expected float value.
 * @param float y_hat
 *   The predicted float value.
 *
 * @return float
 *   The derivative of the quadratic loss function as a float.
 */
static inline float iquadratic_lossf_derivative(float y, float y_hat) {
  return y_hat - y;
}

/**
 * Calculates the quadratic loss for given predicted and expected long double values.
 *
 * @param long double y
 *   The expected long double value.
 * @param long double y_hat
 *   The predicted long double value.
 *
 * @return long double
 *   The quadratic loss value as a long double.
 */
static inline long double iquadratic_lossl(long double y, long double y_hat) {
  long double diff = y - y_hat;
  return 0.5 * diff * diff;
}

/**
 * Calculates the derivative of the quadratic loss for the given predicted and expected long double values.
 *
 * @param long double y
 *   The expected long double value.
 * @param long double y_hat
 *   The predicted long double value.
 *
 * @return long double
 *   The derivative of the quadratic loss function as a long double.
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
 * Calculates the binary cross-entropy loss for the given expected value and logit, as a double.
 *
 * Formula: ibinary_cross_entropy(y, logit) = max(logit, 0) - logit * y + log1p(exp(-|logit|))
 *
 * @param double y
 *   The expected value, in the range [0, 1].
 * @param double logit
 *   The predicted logit: the raw score before the sigmoid activation.
 *
 * @return double
 *   The binary cross-entropy loss value as a double; otherwise NAN for a y
 *   outside the range [0, 1].
 */
static inline double ibinary_cross_entropy(double y, double logit) {
  // A y outside the range [0, 1] is not a probability; return NAN instead.
  if (y < 0.0 || y > 1.0) {
    return NAN;
  }
  // The stable form of the binary cross-entropy; see the section's definition.
  // The exponential's argument is never positive, so it cannot overflow.
  double absolute_logit = fabs(logit);
  // The decay term exp(-|logit|): it vanishes for large |logit|.
  double negative_absolute_logit = -absolute_logit;
  double decay_term = exp(negative_absolute_logit);
  // log1p keeps full accuracy when the decay term is tiny.
  double decay_log = log1p(decay_term);
  // max(logit, 0): the first term of the stable formula.
  double positive_logit = fmax(logit, 0.0);
  // The stable formula: max(logit, 0) - logit * y + log1p(exp(-|logit|)).
  double linear_term = positive_logit - logit * y;
  double loss = linear_term + decay_log;
  return loss;
}

/**
 * Calculates the derivative of the binary cross-entropy loss with respect to the logit, as a double.
 *
 * Formula: ibinary_cross_entropy_derivative(y, logit) = sigmoid(logit) - y
 *
 * The sigmoid comes from the activation library's isigmoid.
 *
 * @param double y
 *   The expected value, in the range [0, 1].
 * @param double logit
 *   The predicted logit: the raw score before the sigmoid activation.
 *
 * @return double
 *   The derivative of the binary cross-entropy loss as a double; otherwise NAN
 *   for a y outside the range [0, 1].
 */
static inline double ibinary_cross_entropy_derivative(double y, double logit) {
  // A y outside the range [0, 1] is not a probability; return NAN instead.
  if (y < 0.0 || y > 1.0) {
    return NAN;
  }
  // The derivative with respect to the logit is sigmoid(logit) - y, with the
  // activation library's sigmoid: for a large negative logit, the exponential
  // overflows to infinity, and the division gives zero, so the sigmoid stays
  // finite.
  double sigmoid_of_logit = isigmoid(logit);
  double derivative = sigmoid_of_logit - y;
  return derivative;
}

/**
 * Calculates the binary cross-entropy loss for the given expected value and logit, as a float.
 *
 * Formula: ibinary_cross_entropyf(y, logit) = max(logit, 0) - logit * y + log1pf(expf(-|logit|))
 *
 * @param float y
 *   The expected value, in the range [0, 1].
 * @param float logit
 *   The predicted logit: the raw score before the sigmoid activation.
 *
 * @return float
 *   The binary cross-entropy loss value as a float; otherwise NAN for a y
 *   outside the range [0, 1].
 */
static inline float ibinary_cross_entropyf(float y, float logit) {
  // A y outside the range [0, 1] is not a probability; return NAN instead.
  if (y < 0.0f || y > 1.0f) {
    return NAN;
  }
  // The stable form of the binary cross-entropy; see the section's definition.
  // The exponential's argument is never positive, so it cannot overflow.
  float absolute_logit = fabsf(logit);
  // The decay term expf(-|logit|): it vanishes for large |logit|.
  float negative_absolute_logit = -absolute_logit;
  float decay_term = expf(negative_absolute_logit);
  // log1pf keeps full accuracy when the decay term is tiny.
  float decay_log = log1pf(decay_term);
  // max(logit, 0): the first term of the stable formula.
  float positive_logit = fmaxf(logit, 0.0f);
  // The stable formula: max(logit, 0) - logit * y + log1pf(expf(-|logit|)).
  float linear_term = positive_logit - logit * y;
  float loss = linear_term + decay_log;
  return loss;
}

/**
 * Calculates the derivative of the binary cross-entropy loss with respect to the logit, as a float.
 *
 * Formula: ibinary_cross_entropyf_derivative(y, logit) = sigmoidf(logit) - y
 *
 * The sigmoid comes from the activation library's isigmoidf.
 *
 * @param float y
 *   The expected value, in the range [0, 1].
 * @param float logit
 *   The predicted logit: the raw score before the sigmoid activation.
 *
 * @return float
 *   The derivative of the binary cross-entropy loss as a float; otherwise NAN
 *   for a y outside the range [0, 1].
 */
static inline float ibinary_cross_entropyf_derivative(float y, float logit) {
  // A y outside the range [0, 1] is not a probability; return NAN instead.
  if (y < 0.0f || y > 1.0f) {
    return NAN;
  }
  // The derivative with respect to the logit is sigmoid(logit) - y, with the
  // activation library's sigmoid: for a large negative logit, the exponential
  // overflows to infinity, and the division gives zero, so the sigmoid stays
  // finite.
  float sigmoid_of_logit = isigmoidf(logit);
  float derivative = sigmoid_of_logit - y;
  return derivative;
}

/**
 * Calculates the binary cross-entropy loss for the given expected value and logit, as a long double.
 *
 * Formula: ibinary_cross_entropyl(y, logit) = max(logit, 0) - logit * y + log1pl(expl(-|logit|))
 *
 * @param long double y
 *   The expected value, in the range [0, 1].
 * @param long double logit
 *   The predicted logit: the raw score before the sigmoid activation.
 *
 * @return long double
 *   The binary cross-entropy loss value as a long double; otherwise NAN for a y
 *   outside the range [0, 1].
 */
static inline long double ibinary_cross_entropyl(long double y, long double logit) {
  // A y outside the range [0, 1] is not a probability; return NAN instead.
  if (y < 0.0L || y > 1.0L) {
    return NAN;
  }
  // The stable form of the binary cross-entropy; see the section's definition.
  // The exponential's argument is never positive, so it cannot overflow.
  long double absolute_logit = fabsl(logit);
  // The decay term exp(-|logit|): it vanishes for large |logit|.
  long double negative_absolute_logit = -absolute_logit;
  long double decay_term = expl(negative_absolute_logit);
  // log1pl keeps full accuracy when the decay term is tiny.
  long double decay_log = log1pl(decay_term);
  // max(logit, 0): the first term of the stable formula.
  long double positive_logit = fmaxl(logit, 0.0L);
  // The stable formula: max(logit, 0) - logit * y + log1pl(expl(-|logit|)).
  long double linear_term = positive_logit - logit * y;
  long double loss = linear_term + decay_log;
  return loss;
}

/**
 * Calculates the derivative of the binary cross-entropy loss with respect to the logit, as a long double.
 *
 * Formula: ibinary_cross_entropyl_derivative(y, logit) = sigmoidl(logit) - y
 *
 * The sigmoid comes from the activation library's isigmoidl.
 *
 * @param long double y
 *   The expected value, in the range [0, 1].
 * @param long double logit
 *   The predicted logit: the raw score before the sigmoid activation.
 *
 * @return long double
 *   The derivative of the binary cross-entropy loss as a long double; otherwise
 *   NAN for a y outside the range [0, 1].
 */
static inline long double ibinary_cross_entropyl_derivative(long double y, long double logit) {
  // A y outside the range [0, 1] is not a probability; return NAN instead.
  if (y < 0.0L || y > 1.0L) {
    return NAN;
  }
  // The derivative with respect to the logit is sigmoid(logit) - y, with the
  // activation library's sigmoid: for a large negative logit, the exponential
  // overflows to infinity, and the division gives zero, so the sigmoid stays
  // finite.
  long double sigmoid_of_logit = isigmoidl(logit);
  long double derivative = sigmoid_of_logit - y;
  return derivative;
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
 * Calculates the softmax cross-entropy loss for the given logits and target, as a double.
 *
 * Formula: isoftmax_cross_entropy(logits, len, target) = log(sum of exp(logits[i] - max_logit)) - (logits[target] - max_logit)
 *
 * The largest logit is subtracted before exponentiating, so the loss stays finite
 * for large logits. The arguments must satisfy a non-NULL logits pointer,
 * len >= 1 and 0 <= target < len.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 *
 * @return double
 *   The softmax cross-entropy loss value as a double; otherwise NAN for a NULL
 *   logits pointer, a length below 1 or a target outside the vector.
 */
static inline double isoftmax_cross_entropy(const double *logits, int len, int target) {
  // A NULL vector would read out of bounds; return NAN instead.
  if (logits == NULL) {
    return NAN;
  }
  // A bad length or target would read out of bounds; return NAN instead.
  if (len < 1 || target < 0 || target >= len) {
    return NAN;
  }
  // Subtract the largest logit so no exponential overflows.
  double max_logit = logits[0];
  for (int i = 1; i < len; i++) {
    if (logits[i] > max_logit) {
      max_logit = logits[i];
    }
  }
  // Sum the exponentials of the shifted logits.
  double exponential_sum = 0.0;
  for (int i = 0; i < len; i++) {
    double shifted_logit = logits[i] - max_logit;
    double shifted_exponential = exp(shifted_logit);
    exponential_sum += shifted_exponential;
  }
  // The loss is the negative log of the target's probability:
  // log(exponential_sum) - (logits[target] - max_logit).
  double sum_log = log(exponential_sum);
  double shifted_target_logit = logits[target] - max_logit;
  double loss = sum_log - shifted_target_logit;
  return loss;
}

/**
 * Calculates the derivative of the softmax cross-entropy loss with respect to the logits, as a double.
 *
 * Formula: isoftmax_cross_entropy_derivative(logits, len, target, output)[i] = softmax(logits)[i] - (i == target)
 *
 * The gradient, softmax(logits) - onehot(target), is written into output. The
 * softmax comes from the activation library's isoftmax, which subtracts the
 * largest logit before exponentiating, so the gradient stays finite for large
 * logits. The arguments must satisfy non-NULL logits and output pointers,
 * len >= 1 and 0 <= target < len.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 * @param double *output
 *   The pointer to a vector of at least len doubles, where the gradient is written.
 *
 * @return double*
 *   The output vector with the gradient; otherwise NULL for a NULL logits or
 *   output pointer, a length below 1 or a target outside the vector, leaving
 *   output untouched.
 */
static inline double *isoftmax_cross_entropy_derivative(const double *logits, int len, int target, double *output) {
  // A NULL vector would read or write out of bounds; return NULL and leave
  // output untouched instead.
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // A bad length or target would read or write out of bounds; return NULL and
  // leave output untouched instead.
  if (len < 1 || target < 0 || target >= len) {
    return NULL;
  }
  // The gradient is the softmax of the logits, minus one at the target's index;
  // the activation library's softmax subtracts the largest logit before
  // exponentiating, so no exponential overflows.
  double *probabilities = isoftmax(logits, output, len);
  probabilities[target] -= 1.0;
  return probabilities;
}

/**
 * Calculates the softmax cross-entropy loss for the given logits and target, as a float.
 *
 * Formula: isoftmax_cross_entropyf(logits, len, target) = logf(sum of expf(logits[i] - max_logit)) - (logits[target] - max_logit)
 *
 * The largest logit is subtracted before exponentiating, so the loss stays finite
 * for large logits. The arguments must satisfy a non-NULL logits pointer,
 * len >= 1 and 0 <= target < len.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 *
 * @return float
 *   The softmax cross-entropy loss value as a float; otherwise NAN for a NULL
 *   logits pointer, a length below 1 or a target outside the vector.
 */
static inline float isoftmax_cross_entropyf(const float *logits, int len, int target) {
  // A NULL vector would read out of bounds; return NAN instead.
  if (logits == NULL) {
    return NAN;
  }
  // A bad length or target would read out of bounds; return NAN instead.
  if (len < 1 || target < 0 || target >= len) {
    return NAN;
  }
  // Subtract the largest logit so no exponential overflows.
  float max_logit = logits[0];
  for (int i = 1; i < len; i++) {
    if (logits[i] > max_logit) {
      max_logit = logits[i];
    }
  }
  // Sum the exponentials of the shifted logits.
  float exponential_sum = 0.0f;
  for (int i = 0; i < len; i++) {
    float shifted_logit = logits[i] - max_logit;
    float shifted_exponential = expf(shifted_logit);
    exponential_sum += shifted_exponential;
  }
  // The loss is the negative log of the target's probability:
  // logf(exponential_sum) - (logits[target] - max_logit).
  float sum_log = logf(exponential_sum);
  float shifted_target_logit = logits[target] - max_logit;
  float loss = sum_log - shifted_target_logit;
  return loss;
}

/**
 * Calculates the derivative of the softmax cross-entropy loss with respect to the logits, as a float.
 *
 * Formula: isoftmax_cross_entropyf_derivative(logits, len, target, output)[i] = softmax(logits)[i] - (i == target)
 *
 * The gradient, softmax(logits) - onehot(target), is written into output. The
 * softmax comes from the activation library's isoftmaxf, which subtracts the
 * largest logit before exponentiating, so the gradient stays finite for large
 * logits. The arguments must satisfy non-NULL logits and output pointers,
 * len >= 1 and 0 <= target < len.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 * @param float *output
 *   The pointer to a vector of at least len floats, where the gradient is written.
 *
 * @return float*
 *   The output vector with the gradient; otherwise NULL for a NULL logits or
 *   output pointer, a length below 1 or a target outside the vector, leaving
 *   output untouched.
 */
static inline float *isoftmax_cross_entropyf_derivative(const float *logits, int len, int target, float *output) {
  // A NULL vector would read or write out of bounds; return NULL and leave
  // output untouched instead.
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // A bad length or target would read or write out of bounds; return NULL and
  // leave output untouched instead.
  if (len < 1 || target < 0 || target >= len) {
    return NULL;
  }
  // The gradient is the softmax of the logits, minus one at the target's index;
  // the activation library's softmax subtracts the largest logit before
  // exponentiating, so no exponential overflows.
  float *probabilities = isoftmaxf(logits, output, len);
  probabilities[target] -= 1.0f;
  return probabilities;
}

/**
 * Calculates the softmax cross-entropy loss for the given logits and target, as a long double.
 *
 * Formula: isoftmax_cross_entropyl(logits, len, target) = logl(sum of expl(logits[i] - max_logit)) - (logits[target] - max_logit)
 *
 * The largest logit is subtracted before exponentiating, so the loss stays finite
 * for large logits. The arguments must satisfy a non-NULL logits pointer,
 * len >= 1 and 0 <= target < len.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 *
 * @return long double
 *   The softmax cross-entropy loss value as a long double; otherwise NAN for a
 *   NULL logits pointer, a length below 1 or a target outside the vector.
 */
static inline long double isoftmax_cross_entropyl(const long double *logits, int len, int target) {
  // A NULL vector would read out of bounds; return NAN instead.
  if (logits == NULL) {
    return NAN;
  }
  // A bad length or target would read out of bounds; return NAN instead.
  if (len < 1 || target < 0 || target >= len) {
    return NAN;
  }
  // Subtract the largest logit so no exponential overflows.
  long double max_logit = logits[0];
  for (int i = 1; i < len; i++) {
    if (logits[i] > max_logit) {
      max_logit = logits[i];
    }
  }
  // Sum the exponentials of the shifted logits.
  long double exponential_sum = 0.0L;
  for (int i = 0; i < len; i++) {
    long double shifted_logit = logits[i] - max_logit;
    long double shifted_exponential = expl(shifted_logit);
    exponential_sum += shifted_exponential;
  }
  // The loss is the negative log of the target's probability:
  // logl(exponential_sum) - (logits[target] - max_logit).
  long double sum_log = logl(exponential_sum);
  long double shifted_target_logit = logits[target] - max_logit;
  long double loss = sum_log - shifted_target_logit;
  return loss;
}

/**
 * Calculates the derivative of the softmax cross-entropy loss with respect to the logits, as a long double.
 *
 * Formula: isoftmax_cross_entropyl_derivative(logits, len, target, output)[i] = softmax(logits)[i] - (i == target)
 *
 * The gradient, softmax(logits) - onehot(target), is written into output. The
 * softmax comes from the activation library's isoftmaxl, which subtracts the
 * largest logit before exponentiating, so the gradient stays finite for large
 * logits. The arguments must satisfy non-NULL logits and output pointers,
 * len >= 1 and 0 <= target < len.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param int len
 *   The vector length, at least 1.
 * @param int target
 *   The index of the target class, in the range [0, len - 1].
 * @param long double *output
 *   The pointer to a vector of at least len long doubles, where the gradient is written.
 *
 * @return long double*
 *   The output vector with the gradient; otherwise NULL for a NULL logits or
 *   output pointer, a length below 1 or a target outside the vector, leaving
 *   output untouched.
 */
static inline long double *isoftmax_cross_entropyl_derivative(const long double *logits, int len, int target, long double *output) {
  // A NULL vector would read or write out of bounds; return NULL and leave
  // output untouched instead.
  if (logits == NULL || output == NULL) {
    return NULL;
  }
  // A bad length or target would read or write out of bounds; return NULL and
  // leave output untouched instead.
  if (len < 1 || target < 0 || target >= len) {
    return NULL;
  }
  // The gradient is the softmax of the logits, minus one at the target's index;
  // the activation library's softmax subtracts the largest logit before
  // exponentiating, so no exponential overflows.
  long double *probabilities = isoftmaxl(logits, output, len);
  probabilities[target] -= 1.0L;
  return probabilities;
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
 * Calculates the softmax cross-entropy loss against the target distribution, as a double.
 *
 * Formula: isoftmax_cross_entropy_distribution(logits, targets, len) = sum_i targets[i] * (log(sum_j exp(logits[j] - max_logit)) - (logits[i] - max_logit))
 *
 * The largest logit is subtracted before exponentiating, so the loss stays
 * finite for large logits, and a term whose target is 0 is skipped, so
 * 0 * log(0) counts as 0. The arguments must satisfy non-NULL logits and
 * targets pointers, len >= 1 and every target in the range [0, 1].
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const double *targets
 *   The pointer to a vector with the target probabilities: one class per
 *   entry, each in the range [0, 1]; the targets need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 *
 * @return double
 *   The loss value as a double; otherwise NAN for a NULL logits or targets
 *   pointer, a length below 1 or a target outside the range [0, 1], NaN
 *   included.
 */
static inline double isoftmax_cross_entropy_distribution(const double *logits, const double *targets, int len) {
  // A NULL vector would read out of bounds; return NAN instead.
  if (logits == NULL || targets == NULL) {
    return NAN;
  }
  // A length below 1 would read out of bounds; return NAN instead.
  if (len < 1) {
    return NAN;
  }
  // A target outside the range [0, 1] is not a probability; a NaN target
  // fails both comparisons, so it needs its own test. Return NAN instead.
  for (int i = 0; i < len; i++) {
    if (targets[i] < 0.0 || targets[i] > 1.0 || isnan(targets[i])) {
      return NAN;
    }
  }
  // Subtract the largest logit so no exponential overflows.
  double max_logit = logits[0];
  for (int i = 1; i < len; i++) {
    if (logits[i] > max_logit) {
      max_logit = logits[i];
    }
  }
  // Sum the exponentials of the shifted logits, in index order.
  double exponential_sum = 0.0;
  for (int i = 0; i < len; i++) {
    double shifted_logit = logits[i] - max_logit;
    double shifted_exponential = exp(shifted_logit);
    exponential_sum += shifted_exponential;
  }
  // L, the log of the sum of the shifted exponentials.
  double sum_log = log(exponential_sum);
  // Add the term targets[i] * (L - (logits[i] - max_logit)) of every entry
  // whose target is not 0, in index order; a zero target adds nothing, so
  // 0 * log(0) counts as 0 and a logit far below the largest cannot turn the
  // loss into NaN.
  double loss = 0.0;
  for (int i = 0; i < len; i++) {
    if (targets[i] != 0.0) {
      double shifted_logit = logits[i] - max_logit;
      double shifted_term = sum_log - shifted_logit;
      double weighted_term = targets[i] * shifted_term;
      loss += weighted_term;
    }
  }
  return loss;
}

/**
 * Calculates the derivative of the softmax cross-entropy loss against the target distribution, as a double.
 *
 * Formula: isoftmax_cross_entropy_distribution_derivative(logits, targets, len, output)[i] = S * softmax(logits)[i] - targets[i]
 *
 * The gradient, S * softmax(logits) - targets, is written into output, with S
 * the sum of the targets in index order. The softmax comes from the activation
 * library's isoftmax, which subtracts the largest logit before exponentiating,
 * so the gradient stays finite for large logits. The arguments must satisfy
 * non-NULL logits, targets and output pointers, len >= 1 and every target in
 * the range [0, 1]; output must not overlap targets.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const double *targets
 *   The pointer to a vector with the target probabilities: one class per
 *   entry, each in the range [0, 1]; the targets need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 * @param double *output
 *   The pointer to a vector of at least len doubles, where the gradient is
 *   written; it must not overlap targets.
 *
 * @return double*
 *   The output vector with the gradient; otherwise NULL for a NULL logits,
 *   targets or output pointer, a length below 1 or a target outside the range
 *   [0, 1], NaN included, leaving output untouched.
 */
static inline double *isoftmax_cross_entropy_distribution_derivative(const double *logits, const double *targets, int len, double *output) {
  // A NULL vector would read or write out of bounds; return NULL and leave
  // output untouched instead.
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  // A length below 1 would read or write out of bounds; return NULL and
  // leave output untouched instead.
  if (len < 1) {
    return NULL;
  }
  // Every target must be a probability in the range [0, 1], and the function
  // checks all of them before it writes anything; a NaN target fails both
  // comparisons, so it needs its own test. Return NULL and leave output
  // untouched instead.
  for (int i = 0; i < len; i++) {
    if (targets[i] < 0.0 || targets[i] > 1.0 || isnan(targets[i])) {
      return NULL;
    }
  }
  // Sum the targets in index order: S of the gradient's formula.
  double targets_sum = 0.0;
  for (int i = 0; i < len; i++) {
    targets_sum += targets[i];
  }
  // The activation library's softmax writes the softmax of the logits into
  // output; it subtracts the largest logit before exponentiating, so no
  // exponential overflows.
  double *probabilities = isoftmax(logits, output, len);
  // The gradient is S * softmax(logits)[i] - targets[i], written over the
  // softmax values in output.
  for (int i = 0; i < len; i++) {
    double scaled_probability = targets_sum * probabilities[i];
    double gradient = scaled_probability - targets[i];
    output[i] = gradient;
  }
  return output;
}

/**
 * Calculates the softmax cross-entropy loss against the target distribution, as a float.
 *
 * Formula: isoftmax_cross_entropy_distributionf(logits, targets, len) = sum_i targets[i] * (logf(sum_j expf(logits[j] - max_logit)) - (logits[i] - max_logit))
 *
 * The largest logit is subtracted before exponentiating, so the loss stays
 * finite for large logits, and a term whose target is 0 is skipped, so
 * 0 * log(0) counts as 0. The arguments must satisfy non-NULL logits and
 * targets pointers, len >= 1 and every target in the range [0, 1].
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const float *targets
 *   The pointer to a vector with the target probabilities: one class per
 *   entry, each in the range [0, 1]; the targets need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 *
 * @return float
 *   The loss value as a float; otherwise NAN for a NULL logits or targets
 *   pointer, a length below 1 or a target outside the range [0, 1], NaN
 *   included.
 */
static inline float isoftmax_cross_entropy_distributionf(const float *logits, const float *targets, int len) {
  // A NULL vector would read out of bounds; return NAN instead.
  if (logits == NULL || targets == NULL) {
    return NAN;
  }
  // A length below 1 would read out of bounds; return NAN instead.
  if (len < 1) {
    return NAN;
  }
  // A target outside the range [0, 1] is not a probability; a NaN target
  // fails both comparisons, so it needs its own test. Return NAN instead.
  for (int i = 0; i < len; i++) {
    if (targets[i] < 0.0f || targets[i] > 1.0f || isnan(targets[i])) {
      return NAN;
    }
  }
  // Subtract the largest logit so no exponential overflows.
  float max_logit = logits[0];
  for (int i = 1; i < len; i++) {
    if (logits[i] > max_logit) {
      max_logit = logits[i];
    }
  }
  // Sum the exponentials of the shifted logits, in index order.
  float exponential_sum = 0.0f;
  for (int i = 0; i < len; i++) {
    float shifted_logit = logits[i] - max_logit;
    float shifted_exponential = expf(shifted_logit);
    exponential_sum += shifted_exponential;
  }
  // L, the log of the sum of the shifted exponentials.
  float sum_log = logf(exponential_sum);
  // Add the term targets[i] * (L - (logits[i] - max_logit)) of every entry
  // whose target is not 0, in index order; a zero target adds nothing, so
  // 0 * log(0) counts as 0 and a logit far below the largest cannot turn the
  // loss into NaN.
  float loss = 0.0f;
  for (int i = 0; i < len; i++) {
    if (targets[i] != 0.0f) {
      float shifted_logit = logits[i] - max_logit;
      float shifted_term = sum_log - shifted_logit;
      float weighted_term = targets[i] * shifted_term;
      loss += weighted_term;
    }
  }
  return loss;
}

/**
 * Calculates the derivative of the softmax cross-entropy loss against the target distribution, as a float.
 *
 * Formula: isoftmax_cross_entropy_distributionf_derivative(logits, targets, len, output)[i] = S * softmax(logits)[i] - targets[i]
 *
 * The gradient, S * softmax(logits) - targets, is written into output, with S
 * the sum of the targets in index order. The softmax comes from the activation
 * library's isoftmaxf, which subtracts the largest logit before exponentiating,
 * so the gradient stays finite for large logits. The arguments must satisfy
 * non-NULL logits, targets and output pointers, len >= 1 and every target in
 * the range [0, 1]; output must not overlap targets.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const float *targets
 *   The pointer to a vector with the target probabilities: one class per
 *   entry, each in the range [0, 1]; the targets need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 * @param float *output
 *   The pointer to a vector of at least len floats, where the gradient is
 *   written; it must not overlap targets.
 *
 * @return float*
 *   The output vector with the gradient; otherwise NULL for a NULL logits,
 *   targets or output pointer, a length below 1 or a target outside the range
 *   [0, 1], NaN included, leaving output untouched.
 */
static inline float *isoftmax_cross_entropy_distributionf_derivative(const float *logits, const float *targets, int len, float *output) {
  // A NULL vector would read or write out of bounds; return NULL and leave
  // output untouched instead.
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  // A length below 1 would read or write out of bounds; return NULL and
  // leave output untouched instead.
  if (len < 1) {
    return NULL;
  }
  // Every target must be a probability in the range [0, 1], and the function
  // checks all of them before it writes anything; a NaN target fails both
  // comparisons, so it needs its own test. Return NULL and leave output
  // untouched instead.
  for (int i = 0; i < len; i++) {
    if (targets[i] < 0.0f || targets[i] > 1.0f || isnan(targets[i])) {
      return NULL;
    }
  }
  // Sum the targets in index order: S of the gradient's formula.
  float targets_sum = 0.0f;
  for (int i = 0; i < len; i++) {
    targets_sum += targets[i];
  }
  // The activation library's softmax writes the softmax of the logits into
  // output; it subtracts the largest logit before exponentiating, so no
  // exponential overflows.
  float *probabilities = isoftmaxf(logits, output, len);
  // The gradient is S * softmax(logits)[i] - targets[i], written over the
  // softmax values in output.
  for (int i = 0; i < len; i++) {
    float scaled_probability = targets_sum * probabilities[i];
    float gradient = scaled_probability - targets[i];
    output[i] = gradient;
  }
  return output;
}

/**
 * Calculates the softmax cross-entropy loss against the target distribution, as a long double.
 *
 * Formula: isoftmax_cross_entropy_distributionl(logits, targets, len) = sum_i targets[i] * (logl(sum_j expl(logits[j] - max_logit)) - (logits[i] - max_logit))
 *
 * The largest logit is subtracted before exponentiating, so the loss stays
 * finite for large logits, and a term whose target is 0 is skipped, so
 * 0 * log(0) counts as 0. The arguments must satisfy non-NULL logits and
 * targets pointers, len >= 1 and every target in the range [0, 1].
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const long double *targets
 *   The pointer to a vector with the target probabilities: one class per
 *   entry, each in the range [0, 1]; the targets need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 *
 * @return long double
 *   The loss value as a long double; otherwise NAN for a NULL logits or
 *   targets pointer, a length below 1 or a target outside the range [0, 1],
 *   NaN included.
 */
static inline long double isoftmax_cross_entropy_distributionl(const long double *logits, const long double *targets, int len) {
  // A NULL vector would read out of bounds; return NAN instead.
  if (logits == NULL || targets == NULL) {
    return NAN;
  }
  // A length below 1 would read out of bounds; return NAN instead.
  if (len < 1) {
    return NAN;
  }
  // A target outside the range [0, 1] is not a probability; a NaN target
  // fails both comparisons, so it needs its own test. Return NAN instead.
  for (int i = 0; i < len; i++) {
    if (targets[i] < 0.0L || targets[i] > 1.0L || isnan(targets[i])) {
      return NAN;
    }
  }
  // Subtract the largest logit so no exponential overflows.
  long double max_logit = logits[0];
  for (int i = 1; i < len; i++) {
    if (logits[i] > max_logit) {
      max_logit = logits[i];
    }
  }
  // Sum the exponentials of the shifted logits, in index order.
  long double exponential_sum = 0.0L;
  for (int i = 0; i < len; i++) {
    long double shifted_logit = logits[i] - max_logit;
    long double shifted_exponential = expl(shifted_logit);
    exponential_sum += shifted_exponential;
  }
  // L, the log of the sum of the shifted exponentials.
  long double sum_log = logl(exponential_sum);
  // Add the term targets[i] * (L - (logits[i] - max_logit)) of every entry
  // whose target is not 0, in index order; a zero target adds nothing, so
  // 0 * log(0) counts as 0 and a logit far below the largest cannot turn the
  // loss into NaN.
  long double loss = 0.0L;
  for (int i = 0; i < len; i++) {
    if (targets[i] != 0.0L) {
      long double shifted_logit = logits[i] - max_logit;
      long double shifted_term = sum_log - shifted_logit;
      long double weighted_term = targets[i] * shifted_term;
      loss += weighted_term;
    }
  }
  return loss;
}

/**
 * Calculates the derivative of the softmax cross-entropy loss against the target distribution, as a long double.
 *
 * Formula: isoftmax_cross_entropy_distributionl_derivative(logits, targets, len, output)[i] = S * softmax(logits)[i] - targets[i]
 *
 * The gradient, S * softmax(logits) - targets, is written into output, with S
 * the sum of the targets in index order. The softmax comes from the activation
 * library's isoftmaxl, which subtracts the largest logit before exponentiating,
 * so the gradient stays finite for large logits. The arguments must satisfy
 * non-NULL logits, targets and output pointers, len >= 1 and every target in
 * the range [0, 1]; output must not overlap targets.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits: the raw scores before the softmax.
 * @param const long double *targets
 *   The pointer to a vector with the target probabilities: one class per
 *   entry, each in the range [0, 1]; the targets need not sum to 1.
 * @param int len
 *   The vector length, at least 1.
 * @param long double *output
 *   The pointer to a vector of at least len long doubles, where the gradient
 *   is written; it must not overlap targets.
 *
 * @return long double*
 *   The output vector with the gradient; otherwise NULL for a NULL logits,
 *   targets or output pointer, a length below 1 or a target outside the range
 *   [0, 1], NaN included, leaving output untouched.
 */
static inline long double *isoftmax_cross_entropy_distributionl_derivative(const long double *logits, const long double *targets, int len, long double *output) {
  // A NULL vector would read or write out of bounds; return NULL and leave
  // output untouched instead.
  if (logits == NULL || targets == NULL || output == NULL) {
    return NULL;
  }
  // A length below 1 would read or write out of bounds; return NULL and
  // leave output untouched instead.
  if (len < 1) {
    return NULL;
  }
  // Every target must be a probability in the range [0, 1], and the function
  // checks all of them before it writes anything; a NaN target fails both
  // comparisons, so it needs its own test. Return NULL and leave output
  // untouched instead.
  for (int i = 0; i < len; i++) {
    if (targets[i] < 0.0L || targets[i] > 1.0L || isnan(targets[i])) {
      return NULL;
    }
  }
  // Sum the targets in index order: S of the gradient's formula.
  long double targets_sum = 0.0L;
  for (int i = 0; i < len; i++) {
    targets_sum += targets[i];
  }
  // The activation library's softmax writes the softmax of the logits into
  // output; it subtracts the largest logit before exponentiating, so no
  // exponential overflows.
  long double *probabilities = isoftmaxl(logits, output, len);
  // The gradient is S * softmax(logits)[i] - targets[i], written over the
  // softmax values in output.
  for (int i = 0; i < len; i++) {
    long double scaled_probability = targets_sum * probabilities[i];
    long double gradient = scaled_probability - targets[i];
    output[i] = gradient;
  }
  return output;
}

#endif // LOSS_H
