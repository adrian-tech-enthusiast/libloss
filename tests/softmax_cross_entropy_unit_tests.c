#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/loss.h"
#include "softmax_cross_entropy_unit_tests.h"

/**
 * Unit testing for the isoftmax_cross_entropy(logits, len, target) function.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits.
 * @param int len
 *   The vector length.
 * @param int target
 *   The index of the target class.
 * @param double expected
 *   The expected loss value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy(const double *logits, int len, int target, double expected) {
  double result = isoftmax_cross_entropy(logits, len, target);
  printf("isoftmax_cross_entropy(len=%d, target=%d):\n", len, target);
  printf("  Expected: %.11f \n", expected);
  printf("  Got:      %.11f \n", result);
  // The tolerance matches the family's double comparison tolerance.
  printf("  Result:   ");
  double tolerance = 0.0000000000001;
  if (fabs(result - expected) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
}

/**
 * Unit testing for the isoftmax_cross_entropyf(logits, len, target) function.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits.
 * @param int len
 *   The vector length.
 * @param int target
 *   The index of the target class.
 * @param float expected
 *   The expected loss value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropyf(const float *logits, int len, int target, float expected) {
  float result = isoftmax_cross_entropyf(logits, len, target);
  // The format takes a double; the float is promoted, so cast it explicitly.
  printf("isoftmax_cross_entropyf(len=%d, target=%d):\n", len, target);
  printf("  Expected: %.11f \n", (double)expected);
  printf("  Got:      %.11f \n", (double)result);
  // The float results land within about 1 ulp of the expected value, which is
  // more than 1e-7 at these magnitudes, so the tolerance is 1e-6.
  printf("  Result:   ");
  float tolerance = 0.000001f;
  if (fabsf(result - expected) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
}

/**
 * Unit testing for the isoftmax_cross_entropyl(logits, len, target) function.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits.
 * @param int len
 *   The vector length.
 * @param int target
 *   The index of the target class.
 * @param long double expected
 *   The expected loss value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropyl(const long double *logits, int len, int target, long double expected) {
  long double result = isoftmax_cross_entropyl(logits, len, target);
  printf("isoftmax_cross_entropyl(len=%d, target=%d):\n", len, target);
  printf("  Expected: %.11Lf \n", expected);
  printf("  Got:      %.11Lf \n", result);
  // The tolerance matches the family's long double comparison tolerance.
  printf("  Result:   ");
  long double tolerance = 0.0000000000001L;
  // fabs would truncate the difference to a double; fabsl keeps it a long double.
  if (fabsl(result - expected) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
}

/**
 * Unit testing for the isoftmax_cross_entropy_derivative(logits, len, target, output) function.
 *
 * The gradient the function writes into output is compared, element by element,
 * with the expected gradient.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits.
 * @param int len
 *   The vector length.
 * @param int target
 *   The index of the target class.
 * @param double *output
 *   The pointer to a vector of at least len doubles, where the gradient is written.
 * @param const double *expected
 *   The pointer to a vector with the expected gradient values.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_gradient(const double *logits, int len, int target, double *output, const double *expected) {
  double *gradient = isoftmax_cross_entropy_derivative(logits, len, target, output);
  if (gradient == NULL) {
    printf("isoftmax_cross_entropy_derivative(len=%d, target=%d): Test Failed\n\n", len, target);
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropy_derivative(len=%d, target=%d):\n", len, target);
  // The tolerance matches the family's double comparison tolerance.
  double tolerance = 0.0000000000001;
  for (int i = 0; i < len; i++) {
    printf("  Element %d:\n", i);
    printf("    Expected: %.11f \n", expected[i]);
    printf("    Got:      %.11f \n", gradient[i]);
    printf("    Result:   ");
    if (fabs(gradient[i] - expected[i]) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the isoftmax_cross_entropyf_derivative(logits, len, target, output) function.
 *
 * The gradient the function writes into output is compared, element by element,
 * with the expected gradient.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits.
 * @param int len
 *   The vector length.
 * @param int target
 *   The index of the target class.
 * @param float *output
 *   The pointer to a vector of at least len floats, where the gradient is written.
 * @param const float *expected
 *   The pointer to a vector with the expected gradient values.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_gradientf(const float *logits, int len, int target, float *output, const float *expected) {
  float *gradient = isoftmax_cross_entropyf_derivative(logits, len, target, output);
  if (gradient == NULL) {
    // The format takes a double; the int is promoted, so cast it explicitly.
    printf("isoftmax_cross_entropyf_derivative(len=%d, target=%d): Test Failed\n\n", len, target);
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropyf_derivative(len=%d, target=%d):\n", len, target);
  // The tolerance matches the float tolerance of the family's array tests.
  float tolerance = 0.000001f;
  for (int i = 0; i < len; i++) {
    printf("  Element %d:\n", i);
    // The format takes a double; the floats are promoted, so cast them explicitly.
    printf("    Expected: %.11f \n", (double)expected[i]);
    printf("    Got:      %.11f \n", (double)gradient[i]);
    printf("    Result:   ");
    if (fabsf(gradient[i] - expected[i]) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the isoftmax_cross_entropyl_derivative(logits, len, target, output) function.
 *
 * The gradient the function writes into output is compared, element by element,
 * with the expected gradient.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits.
 * @param int len
 *   The vector length.
 * @param int target
 *   The index of the target class.
 * @param long double *output
 *   The pointer to a vector of at least len long doubles, where the gradient is written.
 * @param const long double *expected
 *   The pointer to a vector with the expected gradient values.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_gradientl(const long double *logits, int len, int target, long double *output, const long double *expected) {
  long double *gradient = isoftmax_cross_entropyl_derivative(logits, len, target, output);
  if (gradient == NULL) {
    printf("isoftmax_cross_entropyl_derivative(len=%d, target=%d): Test Failed\n\n", len, target);
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropyl_derivative(len=%d, target=%d):\n", len, target);
  // The tolerance matches the family's long double comparison tolerance.
  long double tolerance = 0.0000000000001L;
  for (int i = 0; i < len; i++) {
    printf("  Element %d:\n", i);
    printf("    Expected: %.11Lf \n", expected[i]);
    printf("    Got:      %.11Lf \n", gradient[i]);
    printf("    Result:   ");
    // fabs would truncate the difference to a double; fabsl keeps it a long double.
    if (fabsl(gradient[i] - expected[i]) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid arguments of the double softmax cross-entropy
 * functions: a length below 1 or a target outside the vector.
 *
 * The loss must give NAN, and the derivative must give NULL and leave the
 * output untouched, instead of reading or writing out of bounds.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_invalid_arguments_double(void) {
  printf("isoftmax_cross_entropy invalid arguments (double):\n");
  double logits[] = {1.0, 2.0, 3.0};
  // The sentinel marks the output elements the derivative must not write.
  double sentinel = 99.0;
  double output[] = {99.0, 99.0, 99.0};
  int output_len = sizeof(output) / sizeof(double);
  // The invalid (len, target) pairs: a length below 1, a target below 0, a
  // target at the end of the vector.
  int invalid_lens[] = {0, 3, 3};
  int invalid_targets[] = {0, -1, 3};
  int pairs_len = sizeof(invalid_lens) / sizeof(int);
  for (int i = 0; i < pairs_len; i++) {
    double loss = isoftmax_cross_entropy(logits, invalid_lens[i], invalid_targets[i]);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
    double *gradient = isoftmax_cross_entropy_derivative(logits, invalid_lens[i], invalid_targets[i], output);
    if (gradient != NULL) {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("Test Failed\n\n");
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid argument cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid arguments of the float softmax cross-entropy
 * functions: a length below 1 or a target outside the vector.
 *
 * The loss must give NAN, and the derivative must give NULL and leave the
 * output untouched, instead of reading or writing out of bounds.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_invalid_arguments_float(void) {
  printf("isoftmax_cross_entropyf invalid arguments (float):\n");
  float logits[] = {1.0f, 2.0f, 3.0f};
  // The sentinel marks the output elements the derivative must not write.
  float sentinel = 99.0f;
  float output[] = {99.0f, 99.0f, 99.0f};
  int output_len = sizeof(output) / sizeof(float);
  // The invalid (len, target) pairs: a length below 1, a target below 0, a
  // target at the end of the vector.
  int invalid_lens[] = {0, 3, 3};
  int invalid_targets[] = {0, -1, 3};
  int pairs_len = sizeof(invalid_lens) / sizeof(int);
  for (int i = 0; i < pairs_len; i++) {
    float loss = isoftmax_cross_entropyf(logits, invalid_lens[i], invalid_targets[i]);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
    float *gradient = isoftmax_cross_entropyf_derivative(logits, invalid_lens[i], invalid_targets[i], output);
    if (gradient != NULL) {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("Test Failed\n\n");
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid argument cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid arguments of the long double softmax
 * cross-entropy functions: a length below 1 or a target outside the vector.
 *
 * The loss must give NAN, and the derivative must give NULL and leave the
 * output untouched, instead of reading or writing out of bounds.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_invalid_arguments_long_double(void) {
  printf("isoftmax_cross_entropyl invalid arguments (long double):\n");
  long double logits[] = {1.0L, 2.0L, 3.0L};
  // The sentinel marks the output elements the derivative must not write.
  long double sentinel = 99.0L;
  long double output[] = {99.0L, 99.0L, 99.0L};
  int output_len = sizeof(output) / sizeof(long double);
  // The invalid (len, target) pairs: a length below 1, a target below 0, a
  // target at the end of the vector.
  int invalid_lens[] = {0, 3, 3};
  int invalid_targets[] = {0, -1, 3};
  int pairs_len = sizeof(invalid_lens) / sizeof(int);
  for (int i = 0; i < pairs_len; i++) {
    long double loss = isoftmax_cross_entropyl(logits, invalid_lens[i], invalid_targets[i]);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
    long double *gradient = isoftmax_cross_entropyl_derivative(logits, invalid_lens[i], invalid_targets[i], output);
    if (gradient != NULL) {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("Test Failed\n\n");
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid argument cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the NULL pointers of the softmax cross-entropy functions, in
 * double.
 *
 * The loss must give NAN for a NULL logits, and the derivative must give NULL
 * and write nothing for a NULL logits or a NULL output, instead of crashing.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_null_pointers_double(void) {
  printf("isoftmax_cross_entropy NULL pointers (double):\n");
  double logits[] = {1.0, 2.0, 3.0};
  // The sentinel marks the output elements the derivative must not write.
  double sentinel = 99.0;
  double output[] = {99.0, 99.0, 99.0};
  int output_len = sizeof(output) / sizeof(double);
  // The loss with a NULL logits must give NAN.
  double loss_at_null_logits = isoftmax_cross_entropy(NULL, 3, 0);
  int loss_is_nan = isnan(loss_at_null_logits);
  if (loss_is_nan == 0) {
    printf("  isoftmax_cross_entropy(NULL, 3, 0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL logits must give NULL and write nothing.
  double *gradient_at_null_logits = isoftmax_cross_entropy_derivative(NULL, 3, 0, output);
  if (gradient_at_null_logits != NULL) {
    printf("  isoftmax_cross_entropy_derivative(NULL, 3, 0, output): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL output must give NULL.
  double *gradient_at_null_output = isoftmax_cross_entropy_derivative(logits, 3, 0, NULL);
  if (gradient_at_null_output != NULL) {
    printf("  isoftmax_cross_entropy_derivative(logits, 3, 0, NULL): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The refused calls must leave the output untouched.
  for (int k = 0; k < output_len; k++) {
    if (output[k] != sentinel) {
      printf("  output untouched after the refused calls: Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("  All NULL pointer cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the NULL pointers of the softmax cross-entropy functions, in
 * float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_null_pointers_float(void) {
  printf("isoftmax_cross_entropyf NULL pointers (float):\n");
  float logits[] = {1.0f, 2.0f, 3.0f};
  // The sentinel marks the output elements the derivative must not write.
  float sentinel = 99.0f;
  float output[] = {99.0f, 99.0f, 99.0f};
  int output_len = sizeof(output) / sizeof(float);
  // The loss with a NULL logits must give NAN.
  float loss_at_null_logits = isoftmax_cross_entropyf(NULL, 3, 0);
  int loss_is_nan = isnan(loss_at_null_logits);
  if (loss_is_nan == 0) {
    printf("  isoftmax_cross_entropyf(NULL, 3, 0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL logits must give NULL and write nothing.
  float *gradient_at_null_logits = isoftmax_cross_entropyf_derivative(NULL, 3, 0, output);
  if (gradient_at_null_logits != NULL) {
    printf("  isoftmax_cross_entropyf_derivative(NULL, 3, 0, output): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL output must give NULL.
  float *gradient_at_null_output = isoftmax_cross_entropyf_derivative(logits, 3, 0, NULL);
  if (gradient_at_null_output != NULL) {
    printf("  isoftmax_cross_entropyf_derivative(logits, 3, 0, NULL): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The refused calls must leave the output untouched.
  for (int k = 0; k < output_len; k++) {
    if (output[k] != sentinel) {
      printf("  output untouched after the refused calls: Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("  All NULL pointer cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the NULL pointers of the softmax cross-entropy functions, in
 * long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_null_pointers_long_double(void) {
  printf("isoftmax_cross_entropyl NULL pointers (long double):\n");
  long double logits[] = {1.0L, 2.0L, 3.0L};
  // The sentinel marks the output elements the derivative must not write.
  long double sentinel = 99.0L;
  long double output[] = {99.0L, 99.0L, 99.0L};
  int output_len = sizeof(output) / sizeof(long double);
  // The loss with a NULL logits must give NAN.
  long double loss_at_null_logits = isoftmax_cross_entropyl(NULL, 3, 0);
  int loss_is_nan = isnan(loss_at_null_logits);
  if (loss_is_nan == 0) {
    printf("  isoftmax_cross_entropyl(NULL, 3, 0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL logits must give NULL and write nothing.
  long double *gradient_at_null_logits = isoftmax_cross_entropyl_derivative(NULL, 3, 0, output);
  if (gradient_at_null_logits != NULL) {
    printf("  isoftmax_cross_entropyl_derivative(NULL, 3, 0, output): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL output must give NULL.
  long double *gradient_at_null_output = isoftmax_cross_entropyl_derivative(logits, 3, 0, NULL);
  if (gradient_at_null_output != NULL) {
    printf("  isoftmax_cross_entropyl_derivative(logits, 3, 0, NULL): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The refused calls must leave the output untouched.
  for (int k = 0; k < output_len; k++) {
    if (output[k] != sentinel) {
      printf("  output untouched after the refused calls: Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("  All NULL pointer cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Check the softmax cross-entropy derivative against central finite differences
 * of the loss, in double.
 *
 * Every component of the gradient must equal the slope of the loss along that
 * logit, measured by the loss with the logit moved one step up and down. The
 * check runs at the logits {1, 2, 3} with target 2.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_finite_difference_double(void) {
  double logits[] = {1.0, 2.0, 3.0};
  int len = sizeof(logits) / sizeof(double);
  int target = 2;
  // The step is small enough that the truncation error stays far below the
  // tolerance, and large enough that the round-off error stays far below it too.
  double step = 0.00001;
  double perturbed_logits[] = {1.0, 2.0, 3.0};
  double analytic_gradient_buffer[] = {0.0, 0.0, 0.0};
  double *analytic_gradient = isoftmax_cross_entropy_derivative(logits, len, target, analytic_gradient_buffer);
  if (analytic_gradient == NULL) {
    printf("isoftmax_cross_entropy_derivative finite difference: Test Failed\n\n");
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropy_derivative finite difference:\n");
  // The tolerance leaves a wide margin over the measured finite-difference error.
  double tolerance = 0.000001;
  for (int i = 0; i < len; i++) {
    // Reset the perturbed vector, then move logits[i] one step up.
    for (int k = 0; k < len; k++) {
      perturbed_logits[k] = logits[k];
    }
    perturbed_logits[i] += step;
    double loss_at_plus_step = isoftmax_cross_entropy(perturbed_logits, len, target);
    // Move logits[i] down to one step below its original value.
    perturbed_logits[i] -= 2 * step;
    double loss_at_minus_step = isoftmax_cross_entropy(perturbed_logits, len, target);
    double loss_difference = loss_at_plus_step - loss_at_minus_step;
    double step_width = 2 * step;
    double difference_quotient = loss_difference / step_width;
    double difference = difference_quotient - analytic_gradient[i];
    printf("  Element %d:\n", i);
    printf("    Expected: %.11f \n", analytic_gradient[i]);
    printf("    Got:      %.11f \n", difference_quotient);
    printf("    Result:   ");
    if (fabs(difference) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Check the softmax cross-entropy derivative against central finite differences
 * of the loss, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_finite_difference_float(void) {
  float logits[] = {1.0f, 2.0f, 3.0f};
  int len = sizeof(logits) / sizeof(float);
  int target = 2;
  // The step is wide for float: the round-off error of the difference grows as
  // the step shrinks, and 0.01 keeps both error terms far below the tolerance.
  float step = 0.01f;
  float perturbed_logits[] = {1.0f, 2.0f, 3.0f};
  float analytic_gradient_buffer[] = {0.0f, 0.0f, 0.0f};
  float *analytic_gradient = isoftmax_cross_entropyf_derivative(logits, len, target, analytic_gradient_buffer);
  if (analytic_gradient == NULL) {
    printf("isoftmax_cross_entropyf_derivative finite difference: Test Failed\n\n");
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropyf_derivative finite difference:\n");
  float tolerance = 0.001f;
  for (int i = 0; i < len; i++) {
    // Reset the perturbed vector, then move logits[i] one step up.
    for (int k = 0; k < len; k++) {
      perturbed_logits[k] = logits[k];
    }
    perturbed_logits[i] += step;
    float loss_at_plus_step = isoftmax_cross_entropyf(perturbed_logits, len, target);
    // Move logits[i] down to one step below its original value.
    perturbed_logits[i] -= 2 * step;
    float loss_at_minus_step = isoftmax_cross_entropyf(perturbed_logits, len, target);
    float loss_difference = loss_at_plus_step - loss_at_minus_step;
    float step_width = 2 * step;
    float difference_quotient = loss_difference / step_width;
    float difference = difference_quotient - analytic_gradient[i];
    printf("  Element %d:\n", i);
    // The format takes a double; the floats are promoted, so cast them explicitly.
    printf("    Expected: %.11f \n", (double)analytic_gradient[i]);
    printf("    Got:      %.11f \n", (double)difference_quotient);
    printf("    Result:   ");
    if (fabsf(difference) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Check the softmax cross-entropy derivative against central finite differences
 * of the loss, in long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_finite_difference_long_double(void) {
  long double logits[] = {1.0L, 2.0L, 3.0L};
  int len = sizeof(logits) / sizeof(long double);
  int target = 2;
  long double step = 0.000001L;
  long double perturbed_logits[] = {1.0L, 2.0L, 3.0L};
  long double analytic_gradient_buffer[] = {0.0L, 0.0L, 0.0L};
  long double *analytic_gradient = isoftmax_cross_entropyl_derivative(logits, len, target, analytic_gradient_buffer);
  if (analytic_gradient == NULL) {
    printf("isoftmax_cross_entropyl_derivative finite difference: Test Failed\n\n");
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropyl_derivative finite difference:\n");
  long double tolerance = 0.00000001L;
  for (int i = 0; i < len; i++) {
    // Reset the perturbed vector, then move logits[i] one step up.
    for (int k = 0; k < len; k++) {
      perturbed_logits[k] = logits[k];
    }
    perturbed_logits[i] += step;
    long double loss_at_plus_step = isoftmax_cross_entropyl(perturbed_logits, len, target);
    // Move logits[i] down to one step below its original value.
    perturbed_logits[i] -= 2 * step;
    long double loss_at_minus_step = isoftmax_cross_entropyl(perturbed_logits, len, target);
    long double loss_difference = loss_at_plus_step - loss_at_minus_step;
    long double step_width = 2 * step;
    long double difference_quotient = loss_difference / step_width;
    long double difference = difference_quotient - analytic_gradient[i];
    printf("  Element %d:\n", i);
    printf("    Expected: %.11Lf \n", analytic_gradient[i]);
    printf("    Got:      %.11Lf \n", difference_quotient);
    printf("    Result:   ");
    // fabs would truncate the difference to a double; fabsl keeps it a long double.
    if (fabsl(difference) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy loss cases, in double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_loss_cases_double(void) {
  // The known answers are the closed forms named in the row comments.
  double logits_a[] = {1.0, 2.0, 3.0};
  double logits_b[] = {2.0, 1.0, 0.1};
  double logits_c[] = {5.0, 5.0, 5.0};
  double logits_d[] = {800.0, 800.0, 801.0};
  double logits_e[] = {1000.0, 1000.0, 1000.0};
  double logits_f[] = {-1000.0, -1000.0, -1000.0};
  double logits_g[] = {0.0};
  double logits_h[] = {1000.0, -1000.0};
  // Loss of {1, 2, 3} at target 2: ln(e + e^2 + e^3) - 3.
  if (unit_test_isoftmax_cross_entropy(logits_a, 3, 2, 0.407605964444380304) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {2, 1, 0.1} at target 0: ln(e^2 + e + e^0.1) - 2.
  if (unit_test_isoftmax_cross_entropy(logits_b, 3, 0, 0.417030016277833483) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {5, 5, 5} at target 1: ln 3.
  if (unit_test_isoftmax_cross_entropy(logits_c, 3, 1, 1.09861228866810969) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {800, 800, 801} at target 2: ln(2e^-1 + 1); a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy(logits_d, 3, 2, 0.551444713932051089) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, 1000, 1000} at target 0: ln 3; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy(logits_e, 3, 0, 1.09861228866810969) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {-1000, -1000, -1000} at target 1: ln 3.
  if (unit_test_isoftmax_cross_entropy(logits_f, 3, 1, 1.09861228866810969) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of the one-element vector {0} at target 0: 0.
  if (unit_test_isoftmax_cross_entropy(logits_g, 1, 0, 0.0) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, -1000} at target 1: 2000; -log(softmax(logits)[target])
  // would underflow to infinity here.
  if (unit_test_isoftmax_cross_entropy(logits_h, 2, 1, 2000.0) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy loss cases, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_loss_cases_float(void) {
  // The known answers are the closed forms named in the row comments, rounded
  // to float.
  float logits_a[] = {1.0f, 2.0f, 3.0f};
  float logits_b[] = {2.0f, 1.0f, 0.1f};
  float logits_c[] = {5.0f, 5.0f, 5.0f};
  float logits_d[] = {800.0f, 800.0f, 801.0f};
  float logits_e[] = {1000.0f, 1000.0f, 1000.0f};
  float logits_f[] = {-1000.0f, -1000.0f, -1000.0f};
  float logits_g[] = {0.0f};
  float logits_h[] = {1000.0f, -1000.0f};
  // Loss of {1, 2, 3} at target 2: ln(e + e^2 + e^3) - 3.
  if (unit_test_isoftmax_cross_entropyf(logits_a, 3, 2, 0.407605964f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {2, 1, 0.1} at target 0: ln(e^2 + e + e^0.1) - 2.
  if (unit_test_isoftmax_cross_entropyf(logits_b, 3, 0, 0.417030016f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {5, 5, 5} at target 1: ln 3.
  if (unit_test_isoftmax_cross_entropyf(logits_c, 3, 1, 1.098612289f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {800, 800, 801} at target 2: ln(2e^-1 + 1); a naive sum overflows.
  if (unit_test_isoftmax_cross_entropyf(logits_d, 3, 2, 0.551444714f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, 1000, 1000} at target 0: ln 3; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropyf(logits_e, 3, 0, 1.098612289f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {-1000, -1000, -1000} at target 1: ln 3.
  if (unit_test_isoftmax_cross_entropyf(logits_f, 3, 1, 1.098612289f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of the one-element vector {0} at target 0: 0.
  if (unit_test_isoftmax_cross_entropyf(logits_g, 1, 0, 0.0f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, -1000} at target 1: 2000; -log(softmax(logits)[target])
  // would underflow to infinity here.
  if (unit_test_isoftmax_cross_entropyf(logits_h, 2, 1, 2000.0f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy loss cases, in long
 * double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_loss_cases_long_double(void) {
  // The known answers are the closed forms named in the row comments.
  long double logits_a[] = {1.0L, 2.0L, 3.0L};
  long double logits_b[] = {2.0L, 1.0L, 0.1L};
  long double logits_c[] = {5.0L, 5.0L, 5.0L};
  long double logits_d[] = {800.0L, 800.0L, 801.0L};
  long double logits_e[] = {1000.0L, 1000.0L, 1000.0L};
  long double logits_f[] = {-1000.0L, -1000.0L, -1000.0L};
  long double logits_g[] = {0.0L};
  long double logits_h[] = {1000.0L, -1000.0L};
  // Loss of {1, 2, 3} at target 2: ln(e + e^2 + e^3) - 3.
  if (unit_test_isoftmax_cross_entropyl(logits_a, 3, 2, 0.4076059644443803044829L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {2, 1, 0.1} at target 0: ln(e^2 + e + e^0.1) - 2.
  if (unit_test_isoftmax_cross_entropyl(logits_b, 3, 0, 0.4170300162778334826078L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {5, 5, 5} at target 1: ln 3.
  if (unit_test_isoftmax_cross_entropyl(logits_c, 3, 1, 1.098612288668109691395L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {800, 800, 801} at target 2: ln(2e^-1 + 1); a naive sum overflows.
  if (unit_test_isoftmax_cross_entropyl(logits_d, 3, 2, 0.5514447139320510890555L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, 1000, 1000} at target 0: ln 3; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropyl(logits_e, 3, 0, 1.098612288668109691395L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {-1000, -1000, -1000} at target 1: ln 3.
  if (unit_test_isoftmax_cross_entropyl(logits_f, 3, 1, 1.098612288668109691395L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of the one-element vector {0} at target 0: 0.
  if (unit_test_isoftmax_cross_entropyl(logits_g, 1, 0, 0.0L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, -1000} at target 1: 2000; -log(softmax(logits)[target])
  // would underflow to infinity here.
  if (unit_test_isoftmax_cross_entropyl(logits_h, 2, 1, 2000.0L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy gradient cases, in
 * double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_gradient_cases_double(void) {
  // The known answers are the closed forms named in the row comments.
  double logits_a[] = {1.0, 2.0, 3.0};
  double logits_d[] = {800.0, 800.0, 801.0};
  double logits_e[] = {1000.0, 1000.0, 1000.0};
  double logits_g[] = {0.0};
  double expected_a[] = {0.090030573170380458, 0.244728471054797652, -0.334759044225178110};
  double expected_d[] = {0.211941557617085445, 0.211941557617085445, -0.423883115234170890};
  double expected_e[] = {-0.666666666666666667, 0.333333333333333333, 0.333333333333333333};
  double expected_g[] = {0.0};
  double output_a[] = {0.0, 0.0, 0.0};
  double output_d[] = {0.0, 0.0, 0.0};
  double output_e[] = {0.0, 0.0, 0.0};
  double output_g[] = {0.0};
  // Gradient of {1, 2, 3} at target 2: softmax minus the one-hot target.
  if (unit_test_isoftmax_cross_entropy_gradient(logits_a, 3, 2, output_a, expected_a) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {800, 800, 801} at target 2; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy_gradient(logits_d, 3, 2, output_d, expected_d) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1000, 1000, 1000} at target 0; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy_gradient(logits_e, 3, 0, output_e, expected_e) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of the one-element vector {0} at target 0: 0.
  if (unit_test_isoftmax_cross_entropy_gradient(logits_g, 1, 0, output_g, expected_g) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy gradient cases, in
 * float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_gradient_cases_float(void) {
  // The known answers are the closed forms named in the row comments, rounded
  // to float.
  float logits_a[] = {1.0f, 2.0f, 3.0f};
  float logits_d[] = {800.0f, 800.0f, 801.0f};
  float logits_e[] = {1000.0f, 1000.0f, 1000.0f};
  float logits_g[] = {0.0f};
  float expected_a[] = {0.0900305732f, 0.2447284711f, -0.3347590442f};
  float expected_d[] = {0.2119415576f, 0.2119415576f, -0.4238831152f};
  float expected_e[] = {-0.666666667f, 0.333333333f, 0.333333333f};
  float expected_g[] = {0.0f};
  float output_a[] = {0.0f, 0.0f, 0.0f};
  float output_d[] = {0.0f, 0.0f, 0.0f};
  float output_e[] = {0.0f, 0.0f, 0.0f};
  float output_g[] = {0.0f};
  // Gradient of {1, 2, 3} at target 2: softmax minus the one-hot target.
  if (unit_test_isoftmax_cross_entropy_gradientf(logits_a, 3, 2, output_a, expected_a) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {800, 800, 801} at target 2; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy_gradientf(logits_d, 3, 2, output_d, expected_d) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1000, 1000, 1000} at target 0; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy_gradientf(logits_e, 3, 0, output_e, expected_e) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of the one-element vector {0} at target 0: 0.
  if (unit_test_isoftmax_cross_entropy_gradientf(logits_g, 1, 0, output_g, expected_g) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy gradient cases, in
 * long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_gradient_cases_long_double(void) {
  // The known answers are the closed forms named in the row comments.
  long double logits_a[] = {1.0L, 2.0L, 3.0L};
  long double logits_d[] = {800.0L, 800.0L, 801.0L};
  long double logits_e[] = {1000.0L, 1000.0L, 1000.0L};
  long double logits_g[] = {0.0L};
  long double expected_a[] = {0.09003057317038045799802L, 0.2447284710547976524730L, -0.3347590442251781104710L};
  long double expected_d[] = {0.2119415576170854450708L, 0.2119415576170854450708L, -0.4238831152341708901417L};
  long double expected_e[] = {-0.6666666666666666666667L, 0.3333333333333333333333L, 0.3333333333333333333333L};
  long double expected_g[] = {0.0L};
  long double output_a[] = {0.0L, 0.0L, 0.0L};
  long double output_d[] = {0.0L, 0.0L, 0.0L};
  long double output_e[] = {0.0L, 0.0L, 0.0L};
  long double output_g[] = {0.0L};
  // Gradient of {1, 2, 3} at target 2: softmax minus the one-hot target.
  if (unit_test_isoftmax_cross_entropy_gradientl(logits_a, 3, 2, output_a, expected_a) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {800, 800, 801} at target 2; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy_gradientl(logits_d, 3, 2, output_d, expected_d) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1000, 1000, 1000} at target 0; a naive sum overflows.
  if (unit_test_isoftmax_cross_entropy_gradientl(logits_e, 3, 0, output_e, expected_e) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of the one-element vector {0} at target 0: 0.
  if (unit_test_isoftmax_cross_entropy_gradientl(logits_g, 1, 0, output_g, expected_g) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid arguments of the softmax cross-entropy
 * functions, in the three precisions: a length below 1, a target outside the
 * vector, and the NULL pointers.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_invalid_arguments_cases(void) {
  if (unit_test_softmax_cross_entropy_invalid_arguments_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_invalid_arguments_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_invalid_arguments_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_null_pointers_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_null_pointers_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_null_pointers_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * {@inheritdoc}
 */
int run_softmax_cross_entropy_unit_tests(void) {
  printf("Testing the Softmax Cross-Entropy functions:\n");
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_loss_cases_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_loss_cases_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_loss_cases_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_gradient_cases_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_gradient_cases_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_gradient_cases_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_invalid_arguments_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_finite_difference_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_finite_difference_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_finite_difference_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}
