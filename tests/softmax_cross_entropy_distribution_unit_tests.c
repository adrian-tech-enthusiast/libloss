#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include "../include/loss.h"
#include "softmax_cross_entropy_distribution_unit_tests.h"

/**
 * Unit testing for the isoftmax_cross_entropy_distribution(logits, targets, len) function.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits.
 * @param const double *targets
 *   The pointer to a vector with the target probabilities.
 * @param int len
 *   The vector length.
 * @param double expected
 *   The expected loss value.
 * @param const char *case_name
 *   The name of the case, printed on failure.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_distribution(const double *logits, const double *targets, int len, double expected, const char *case_name) {
  double result = isoftmax_cross_entropy_distribution(logits, targets, len);
  printf("isoftmax_cross_entropy_distribution (double), case %s:\n", case_name);
  printf("  Expected: %.11f \n", expected);
  printf("  Got:      %.11f \n", result);
  // The tolerance matches the family's double comparison tolerance: double
  // carries about 16 significant digits, the results run from O(1) to O(1e3),
  // and the few rounding steps between expected and result (the exponentials,
  // their sum, the log, the weighted sum) each stay within 1 ulp, far below
  // 1e-13 at these sizes, and the large-logit results are exact. 1e-13 sits
  // above every rounding step and below any wrong answer.
  printf("  Result:   ");
  double tolerance = 0.0000000000001;
  if (fabs(result - expected) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("isoftmax_cross_entropy_distribution(double, %s): Test Failed\n\n", case_name);
    return EXIT_FAILURE;
  }
}

/**
 * Unit testing for the isoftmax_cross_entropy_distributionf(logits, targets, len) function.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits.
 * @param const float *targets
 *   The pointer to a vector with the target probabilities.
 * @param int len
 *   The vector length.
 * @param float expected
 *   The expected loss value.
 * @param const char *case_name
 *   The name of the case, printed on failure.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_distributionf(const float *logits, const float *targets, int len, float expected, const char *case_name) {
  float result = isoftmax_cross_entropy_distributionf(logits, targets, len);
  // The format takes a double; the float is promoted, so cast it explicitly.
  printf("isoftmax_cross_entropy_distributionf (float), case %s:\n", case_name);
  printf("  Expected: %.11f \n", (double)expected);
  printf("  Got:      %.11f \n", (double)result);
  // Float carries about 7 significant digits, the results run from O(1) to
  // O(1e3), and the few rounding steps between expected and result (the
  // exponentials, their sum, the log, the weighted sum) each stay within
  // 1 ulp, about 1e-7 near 1, so the computed result lands within about 1e-6
  // of the expected value, and the large-logit results are exact. 1e-6 sits
  // above every rounding step and below any wrong answer.
  printf("  Result:   ");
  float tolerance = 0.000001f;
  if (fabsf(result - expected) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("isoftmax_cross_entropy_distributionf(float, %s): Test Failed\n\n", case_name);
    return EXIT_FAILURE;
  }
}

/**
 * Unit testing for the isoftmax_cross_entropy_distributionl(logits, targets, len) function.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits.
 * @param const long double *targets
 *   The pointer to a vector with the target probabilities.
 * @param int len
 *   The vector length.
 * @param long double expected
 *   The expected loss value.
 * @param const char *case_name
 *   The name of the case, printed on failure.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_distributionl(const long double *logits, const long double *targets, int len, long double expected, const char *case_name) {
  long double result = isoftmax_cross_entropy_distributionl(logits, targets, len);
  printf("isoftmax_cross_entropy_distributionl (long double), case %s:\n", case_name);
  printf("  Expected: %.21Lf \n", expected);
  printf("  Got:      %.21Lf \n", result);
  // The result is compared at long double precision, not at the family's
  // double tolerance: long double carries about 19 significant digits, the
  // results run from O(1) to O(1e3), and the few rounding steps between
  // expected and result (the exponentials, their sum, the log, the weighted
  // sum) each stay within 1 ulp, about 1e-19 near 1, so the computed result
  // lands within about 1e-18 of the expected value, and the large-logit
  // results are exact. 1e-17 sits above that rounding and below the
  // difference a double computation would leave (about 1e-16 near 1), so a
  // variant computed in double cannot pass the known answers.
  printf("  Result:   ");
  long double tolerance = 0.00000000000000001L;
  // fabs would truncate the difference to a double; fabsl keeps it a long double.
  if (fabsl(result - expected) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("isoftmax_cross_entropy_distributionl(long double, %s): Test Failed\n\n", case_name);
    return EXIT_FAILURE;
  }
}

/**
 * Unit testing for the isoftmax_cross_entropy_distribution_derivative(logits, targets, len, output) function.
 *
 * The gradient the function writes into output is compared, element by element,
 * with the expected gradient.
 *
 * @param const double *logits
 *   The pointer to a vector with the logits.
 * @param const double *targets
 *   The pointer to a vector with the target probabilities.
 * @param int len
 *   The vector length.
 * @param double *output
 *   The pointer to a vector of at least len doubles, where the gradient is written.
 * @param const double *expected
 *   The pointer to a vector with the expected gradient values.
 * @param const char *case_name
 *   The name of the case, printed on failure.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_distribution_gradient(const double *logits, const double *targets, int len, double *output, const double *expected, const char *case_name) {
  double *gradient = isoftmax_cross_entropy_distribution_derivative(logits, targets, len, output);
  if (gradient == NULL) {
    printf("isoftmax_cross_entropy_distribution_derivative(double, %s): Test Failed\n\n", case_name);
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropy_distribution_derivative (double), case %s:\n", case_name);
  // The tolerance matches the family's double comparison tolerance: double
  // carries about 16 significant digits, the gradient elements lie in [-1, 1],
  // and the few rounding steps between expected and result (the softmax's
  // exponentials, their sum and division, the product with S, the subtraction
  // of the target) each stay within 1 ulp, about 2e-16 near 1, far below
  // 1e-13. The tolerance sits above every rounding step and below any wrong
  // answer.
  double tolerance = 0.0000000000001;
  for (int i = 0; i < len; i++) {
    printf("  Element %d:\n", i);
    printf("    Expected: %.11f \n", expected[i]);
    printf("    Got:      %.11f \n", gradient[i]);
    printf("    Result:   ");
    if (fabs(gradient[i] - expected[i]) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("isoftmax_cross_entropy_distribution_derivative(double, %s, element %d): Test Failed\n\n", case_name, i);
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the isoftmax_cross_entropy_distributionf_derivative(logits, targets, len, output) function.
 *
 * The gradient the function writes into output is compared, element by element,
 * with the expected gradient.
 *
 * @param const float *logits
 *   The pointer to a vector with the logits.
 * @param const float *targets
 *   The pointer to a vector with the target probabilities.
 * @param int len
 *   The vector length.
 * @param float *output
 *   The pointer to a vector of at least len floats, where the gradient is written.
 * @param const float *expected
 *   The pointer to a vector with the expected gradient values.
 * @param const char *case_name
 *   The name of the case, printed on failure.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_distribution_gradientf(const float *logits, const float *targets, int len, float *output, const float *expected, const char *case_name) {
  float *gradient = isoftmax_cross_entropy_distributionf_derivative(logits, targets, len, output);
  if (gradient == NULL) {
    printf("isoftmax_cross_entropy_distributionf_derivative(float, %s): Test Failed\n\n", case_name);
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropy_distributionf_derivative (float), case %s:\n", case_name);
  // The tolerance matches the float tolerance of the family's array tests:
  // float carries about 7 significant digits, the gradient elements lie in
  // [-1, 1], and the few rounding steps between expected and result (the
  // softmax's exponentials, their sum and division, the product with S, the
  // subtraction of the target) each stay within 1 ulp, about 1e-7 near 1, so
  // the computed gradient lands within about 1e-6 of the expected value.
  // 1e-6 sits above every rounding step and below any wrong answer.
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
      printf("isoftmax_cross_entropy_distributionf_derivative(float, %s, element %d): Test Failed\n\n", case_name, i);
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the isoftmax_cross_entropy_distributionl_derivative(logits, targets, len, output) function.
 *
 * The gradient the function writes into output is compared, element by element,
 * with the expected gradient.
 *
 * @param const long double *logits
 *   The pointer to a vector with the logits.
 * @param const long double *targets
 *   The pointer to a vector with the target probabilities.
 * @param int len
 *   The vector length.
 * @param long double *output
 *   The pointer to a vector of at least len long doubles, where the gradient is written.
 * @param const long double *expected
 *   The pointer to a vector with the expected gradient values.
 * @param const char *case_name
 *   The name of the case, printed on failure.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_cross_entropy_distribution_gradientl(const long double *logits, const long double *targets, int len, long double *output, const long double *expected, const char *case_name) {
  long double *gradient = isoftmax_cross_entropy_distributionl_derivative(logits, targets, len, output);
  if (gradient == NULL) {
    printf("isoftmax_cross_entropy_distributionl_derivative(long double, %s): Test Failed\n\n", case_name);
    return EXIT_FAILURE;
  }
  printf("isoftmax_cross_entropy_distributionl_derivative (long double), case %s:\n", case_name);
  // The result is compared at long double precision, not at the family's
  // double tolerance: long double carries about 19 significant digits, the
  // gradient elements lie in [-1, 1], and the few rounding steps between
  // expected and result (the softmax's exponentials, their sum and division,
  // the product with S, the subtraction of the target) each stay within
  // 1 ulp, about 1e-19 near 1, so the computed gradient lands within about
  // 1e-18 of the expected value. 1e-17 sits above that rounding and below
  // the difference a double computation would leave (about 1e-16 near 1), so
  // a variant computed in double cannot pass the known answers.
  long double tolerance = 0.00000000000000001L;
  for (int i = 0; i < len; i++) {
    printf("  Element %d:\n", i);
    printf("    Expected: %.21Lf \n", expected[i]);
    printf("    Got:      %.21Lf \n", gradient[i]);
    printf("    Result:   ");
    // fabs would truncate the difference to a double; fabsl keeps it a long double.
    if (fabsl(gradient[i] - expected[i]) < tolerance) {
      printf("Test Passed\n\n");
    } else {
      printf("isoftmax_cross_entropy_distributionl_derivative(long double, %s, element %d): Test Failed\n\n", case_name, i);
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy distribution loss
 * and gradient cases, in double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_known_answers_double(void) {
  // The known answers are the closed forms named in the row comments, with
  // L = ln(1 + e^-1 + e^-2), the log of the sum of the shifted exponentials
  // of the logits {1, 2, 3}.
  double logits[] = {1.0, 2.0, 3.0};
  // Targets {0.2, 0.3, 0.5}: the loss is 0.2 * (L + 2) + 0.3 * (L + 1) + 0.5 * L,
  // which is L + 0.7 because the targets sum to 1.
  double targets_a[] = {0.2, 0.3, 0.5};
  // Gradient: softmax(logits) minus the targets.
  double expected_gradient_a[] = {-0.109969426829619542, -0.055271528945202348, 0.165240955774821890};
  // Targets {0.5, 0, 0}: a row that does not sum to 1; the loss is
  // 0.5 * (L + 2).
  double targets_b[] = {0.5, 0.0, 0.0};
  // Gradient: 0.5 * softmax(logits) minus the targets.
  double expected_gradient_b[] = {-0.454984713414809771, 0.122364235527398826, 0.332620477887410945};
  // The buffers start at 99.0, a value no expected result holds, so a write
  // the function skips or corrupts fails the check instead of passing by luck.
  double output_a[] = {99.0, 99.0, 99.0};
  double output_b[] = {99.0, 99.0, 99.0};
  // Loss of {1, 2, 3} with targets {0.2, 0.3, 0.5}: L + 0.7.
  if (unit_test_isoftmax_cross_entropy_distribution(logits, targets_a, 3, 1.107605964444380304, "loss of {1, 2, 3} with targets {0.2, 0.3, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1, 2, 3} with targets {0.2, 0.3, 0.5}: softmax minus the targets.
  if (unit_test_isoftmax_cross_entropy_distribution_gradient(logits, targets_a, 3, output_a, expected_gradient_a, "gradient of {1, 2, 3} with targets {0.2, 0.3, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1, 2, 3} with targets {0.5, 0, 0}: 0.5 * (L + 2).
  if (unit_test_isoftmax_cross_entropy_distribution(logits, targets_b, 3, 1.203802982222190152, "loss of {1, 2, 3} with targets {0.5, 0, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1, 2, 3} with targets {0.5, 0, 0}: 0.5 * softmax minus the targets.
  if (unit_test_isoftmax_cross_entropy_distribution_gradient(logits, targets_b, 3, output_b, expected_gradient_b, "gradient of {1, 2, 3} with targets {0.5, 0, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy distribution loss
 * and gradient cases, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_known_answers_float(void) {
  // The known answers are the closed forms named in the row comments, rounded
  // to float.
  float logits[] = {1.0f, 2.0f, 3.0f};
  // Targets {0.2, 0.3, 0.5}: the loss is L + 0.7, with L the log of the sum
  // of the shifted exponentials of the logits.
  float targets_a[] = {0.2f, 0.3f, 0.5f};
  // Gradient: softmax(logits) minus the targets.
  float expected_gradient_a[] = {-0.109969427f, -0.055271529f, 0.165240956f};
  // Targets {0.5, 0, 0}: a row that does not sum to 1; the loss is
  // 0.5 * (L + 2).
  float targets_b[] = {0.5f, 0.0f, 0.0f};
  // Gradient: 0.5 * softmax(logits) minus the targets.
  float expected_gradient_b[] = {-0.454984713f, 0.122364236f, 0.332620478f};
  // The buffers start at 99.0f, a value no expected result holds, so a write
  // the function skips or corrupts fails the check instead of passing by luck.
  float output_a[] = {99.0f, 99.0f, 99.0f};
  float output_b[] = {99.0f, 99.0f, 99.0f};
  // Loss of {1, 2, 3} with targets {0.2, 0.3, 0.5}: L + 0.7.
  if (unit_test_isoftmax_cross_entropy_distributionf(logits, targets_a, 3, 1.107605964f, "loss of {1, 2, 3} with targets {0.2, 0.3, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1, 2, 3} with targets {0.2, 0.3, 0.5}: softmax minus the targets.
  if (unit_test_isoftmax_cross_entropy_distribution_gradientf(logits, targets_a, 3, output_a, expected_gradient_a, "gradient of {1, 2, 3} with targets {0.2, 0.3, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1, 2, 3} with targets {0.5, 0, 0}: 0.5 * (L + 2).
  if (unit_test_isoftmax_cross_entropy_distributionf(logits, targets_b, 3, 1.203802982f, "loss of {1, 2, 3} with targets {0.5, 0, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1, 2, 3} with targets {0.5, 0, 0}: 0.5 * softmax minus the targets.
  if (unit_test_isoftmax_cross_entropy_distribution_gradientf(logits, targets_b, 3, output_b, expected_gradient_b, "gradient of {1, 2, 3} with targets {0.5, 0, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer softmax cross-entropy distribution loss
 * and gradient cases, in long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_known_answers_long_double(void) {
  // The known answers distinguish long double from double precision: they are
  // compared within 1e-17, under double's precision. Valgrind computes long
  // double arithmetic at double precision, so a long double computed there
  // lands about 1e-16 from the expected values and fails the tolerance for a
  // reason of the emulator, not of the function. The Valgrind job
  // sets UNDER_VALGRIND; when it is set the cases print one line and are
  // skipped, and every other case still runs.
  if (getenv("UNDER_VALGRIND") != NULL) {
    printf("isoftmax_cross_entropy_distributionl known answers: skipped under Valgrind, which computes long double arithmetic at double precision\n");
    return EXIT_SUCCESS;
  }
  // The known answers are the closed forms named in the row comments, with
  // L = ln(1 + e^-1 + e^-2), the log of the sum of the shifted exponentials
  // of the logits {1, 2, 3}.
  long double logits[] = {1.0L, 2.0L, 3.0L};
  // Targets {0.2, 0.3, 0.5}: the loss is 0.2 * (L + 2) + 0.3 * (L + 1) + 0.5 * L,
  // which is L + 0.7 because the targets sum to 1.
  long double targets_a[] = {0.2L, 0.3L, 0.5L};
  // Gradient: softmax(logits) minus the targets.
  long double expected_gradient_a[] = {-0.1099694268296195420020L, -0.0552715289452023475270L, 0.1652409557748218895290L};
  // Targets {0.5, 0, 0}: a row that does not sum to 1; the loss is
  // 0.5 * (L + 2).
  long double targets_b[] = {0.5L, 0.0L, 0.0L};
  // Gradient: 0.5 * softmax(logits) minus the targets.
  long double expected_gradient_b[] = {-0.4549847134148097710010L, 0.1223642355273988262365L, 0.3326204778874109447645L};
  // The buffers start at 99.0L, a value no expected result holds, so a write
  // the function skips or corrupts fails the check instead of passing by luck.
  long double output_a[] = {99.0L, 99.0L, 99.0L};
  long double output_b[] = {99.0L, 99.0L, 99.0L};
  // Loss of {1, 2, 3} with targets {0.2, 0.3, 0.5}: L + 0.7.
  if (unit_test_isoftmax_cross_entropy_distributionl(logits, targets_a, 3, 1.1076059644443803044829L, "loss of {1, 2, 3} with targets {0.2, 0.3, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1, 2, 3} with targets {0.2, 0.3, 0.5}: softmax minus the targets.
  if (unit_test_isoftmax_cross_entropy_distribution_gradientl(logits, targets_a, 3, output_a, expected_gradient_a, "gradient of {1, 2, 3} with targets {0.2, 0.3, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1, 2, 3} with targets {0.5, 0, 0}: 0.5 * (L + 2).
  if (unit_test_isoftmax_cross_entropy_distributionl(logits, targets_b, 3, 1.2038029822221901522415L, "loss of {1, 2, 3} with targets {0.5, 0, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Gradient of {1, 2, 3} with targets {0.5, 0, 0}: 0.5 * softmax minus the targets.
  if (unit_test_isoftmax_cross_entropy_distribution_gradientl(logits, targets_b, 3, output_b, expected_gradient_b, "gradient of {1, 2, 3} with targets {0.5, 0, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the large-logit softmax cross-entropy distribution loss
 * cases, in double: the results stay finite and exact.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_large_logits_double(void) {
  // The logits {1000, -1000}: a naive softmax overflows without the shift.
  double logits[] = {1000.0, -1000.0};
  // Targets {0, 1}: the loss is the gap between the logits, 2000.
  double targets_a[] = {0.0, 1.0};
  // Targets {0.5, 0.5}: the loss is half of the gap, 1000.
  double targets_b[] = {0.5, 0.5};
  // Loss of {1000, -1000} with targets {0, 1}: 2000.
  if (unit_test_isoftmax_cross_entropy_distribution(logits, targets_a, 2, 2000.0, "loss of {1000, -1000} with targets {0, 1}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, -1000} with targets {0.5, 0.5}: 1000.
  if (unit_test_isoftmax_cross_entropy_distribution(logits, targets_b, 2, 1000.0, "loss of {1000, -1000} with targets {0.5, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the large-logit softmax cross-entropy distribution loss
 * cases, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_large_logits_float(void) {
  // The logits {1000, -1000}: a naive softmax overflows without the shift.
  float logits[] = {1000.0f, -1000.0f};
  // Targets {0, 1}: the loss is the gap between the logits, 2000.
  float targets_a[] = {0.0f, 1.0f};
  // Targets {0.5, 0.5}: the loss is half of the gap, 1000.
  float targets_b[] = {0.5f, 0.5f};
  // Loss of {1000, -1000} with targets {0, 1}: 2000.
  if (unit_test_isoftmax_cross_entropy_distributionf(logits, targets_a, 2, 2000.0f, "loss of {1000, -1000} with targets {0, 1}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, -1000} with targets {0.5, 0.5}: 1000.
  if (unit_test_isoftmax_cross_entropy_distributionf(logits, targets_b, 2, 1000.0f, "loss of {1000, -1000} with targets {0.5, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the large-logit softmax cross-entropy distribution loss
 * cases, in long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_large_logits_long_double(void) {
  // The logits {1000, -1000}: a naive softmax overflows without the shift.
  long double logits[] = {1000.0L, -1000.0L};
  // Targets {0, 1}: the loss is the gap between the logits, 2000.
  long double targets_a[] = {0.0L, 1.0L};
  // Targets {0.5, 0.5}: the loss is half of the gap, 1000.
  long double targets_b[] = {0.5L, 0.5L};
  // Loss of {1000, -1000} with targets {0, 1}: 2000.
  if (unit_test_isoftmax_cross_entropy_distributionl(logits, targets_a, 2, 2000.0L, "loss of {1000, -1000} with targets {0, 1}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Loss of {1000, -1000} with targets {0.5, 0.5}: 1000.
  if (unit_test_isoftmax_cross_entropy_distributionl(logits, targets_b, 2, 1000.0L, "loss of {1000, -1000} with targets {0.5, 0.5}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the extreme-logit softmax cross-entropy distribution loss
 * case, in double: the precision's largest finite value and its negative, with
 * a zero target at the extreme logit, give 0, not NaN.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_extreme_logits_double(void) {
  // The largest finite double and its negative; the zero target at the extreme
  // logit adds nothing, so the loss is 0, not NaN.
  double logits[] = {DBL_MAX, -DBL_MAX};
  double targets[] = {1.0, 0.0};
  // Loss of {DBL_MAX, -DBL_MAX} with targets {1, 0}: 0.
  if (unit_test_isoftmax_cross_entropy_distribution(logits, targets, 2, 0.0, "loss of {DBL_MAX, -DBL_MAX} with targets {1, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the extreme-logit softmax cross-entropy distribution loss
 * case, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_extreme_logits_float(void) {
  // The largest finite float and its negative; the zero target at the extreme
  // logit adds nothing, so the loss is 0, not NaN.
  float logits[] = {FLT_MAX, -FLT_MAX};
  float targets[] = {1.0f, 0.0f};
  // Loss of {FLT_MAX, -FLT_MAX} with targets {1, 0}: 0.
  if (unit_test_isoftmax_cross_entropy_distributionf(logits, targets, 2, 0.0f, "loss of {FLT_MAX, -FLT_MAX} with targets {1, 0}") == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the extreme-logit softmax cross-entropy distribution loss
 * case, in long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_extreme_logits_long_double(void) {
  // Valgrind computes long double arithmetic at double precision, so
  // LDBL_MAX becomes an infinity there and the pair degenerates to
  // infinity minus infinity, which is NaN: the case would fail under
  // Valgrind for a reason of the emulator, not of the function.
  // The Valgrind job sets UNDER_VALGRIND; when it is set the case
  // prints one line and is skipped, and every other case still runs.
  if (getenv("UNDER_VALGRIND") != NULL) {
    printf("isoftmax_cross_entropy_distributionl extreme logit case: skipped under Valgrind, which computes long double arithmetic at double precision\n");
  } else {
    // The largest finite long double and its negative; the zero target at the
    // extreme logit adds nothing, so the loss is 0, not NaN.
    long double logits[] = {LDBL_MAX, -LDBL_MAX};
    long double targets[] = {1.0L, 0.0L};
    // Loss of {LDBL_MAX, -LDBL_MAX} with targets {1, 0}: 0.
    if (unit_test_isoftmax_cross_entropy_distributionl(logits, targets, 2, 0.0L, "loss of {LDBL_MAX, -LDBL_MAX} with targets {1, 0}") == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Tell whether two numbers are the same, bit for bit.
 *
 * Two numbers with the same value and the same sign have the same bits: 0.0 and
 * -0.0 differ in the sign, and "not a number" equals nothing. Their bytes can't
 * be compared, because a long double has some that hold no part of the number.
 * A float or a double keeps its value and its sign as a long double.
 *
 * @param long double first
 *   The one number.
 * @param long double second
 *   The other number.
 *
 * @return int
 *   1 when they are the same, otherwise 0.
 */
static int unit_test_same_number(long double first, long double second) {
  int same_sign = ((signbit(first) != 0) == (signbit(second) != 0));
  return (first == second) && same_sign;
}

/**
 * Unit testing for the one-hot rows of the two-logit row {1, 2} giving exactly
 * the class form's loss and gradient, in every class, in double.
 *
 * The comparison is bit for bit: a one-hot row at class k must give the
 * class form's bits, because the loss adds only the term at k, 1 * x is x,
 * and the targets' sum S is 1.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_one_hot_matches_class_form_double(void) {
  printf("isoftmax_cross_entropy_distribution one-hot rows match the class form exactly (double):\n");
  // The two-logit row.
  double logits[] = {1.0, 2.0};
  // The one-hot rows: the target 1 at each class.
  double one_hot_rows[][2] = {{1.0, 0.0}, {0.0, 1.0}};
  int classes_len = sizeof(one_hot_rows) / sizeof(one_hot_rows[0]);
  // The buffers start at 99.0, a value no expected result holds, so a write
  // the function skips or corrupts fails the check instead of passing by luck.
  double class_gradient[] = {99.0, 99.0};
  double distribution_gradient[] = {99.0, 99.0};
  for (int k = 0; k < classes_len; k++) {
    // The class form's loss and gradient for the one-hot row at class k.
    double class_loss = isoftmax_cross_entropy(logits, 2, k);
    double *class_output = isoftmax_cross_entropy_derivative(logits, 2, k, class_gradient);
    if (class_output == NULL) {
      printf("isoftmax_cross_entropy(double, class %d): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    // The distribution form's loss and gradient for the same row.
    double distribution_loss = isoftmax_cross_entropy_distribution(logits, one_hot_rows[k], 2);
    double *distribution_output = isoftmax_cross_entropy_distribution_derivative(logits, one_hot_rows[k], 2, distribution_gradient);
    if (distribution_output == NULL) {
      printf("isoftmax_cross_entropy_distribution_derivative(double, one-hot at class %d): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    // The one-hot row must give the class form's bits exactly.
    if (unit_test_same_number(distribution_loss, class_loss) == 0) {
      printf("isoftmax_cross_entropy_distribution(double, one-hot at class %d, loss): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    for (int i = 0; i < 2; i++) {
      if (unit_test_same_number(distribution_gradient[i], class_gradient[i]) == 0) {
        printf("isoftmax_cross_entropy_distribution_derivative(double, one-hot at class %d, element %d): Test Failed\n\n", k, i);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  Both classes: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the one-hot rows of the two-logit row {1, 2} giving exactly
 * the class form's loss and gradient, in every class, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_one_hot_matches_class_form_float(void) {
  printf("isoftmax_cross_entropy_distribution one-hot rows match the class form exactly (float):\n");
  // The two-logit row.
  float logits[] = {1.0f, 2.0f};
  // The one-hot rows: the target 1 at each class.
  float one_hot_rows[][2] = {{1.0f, 0.0f}, {0.0f, 1.0f}};
  int classes_len = sizeof(one_hot_rows) / sizeof(one_hot_rows[0]);
  // The buffers start at 99.0f, a value no expected result holds, so a write
  // the function skips or corrupts fails the check instead of passing by luck.
  float class_gradient[] = {99.0f, 99.0f};
  float distribution_gradient[] = {99.0f, 99.0f};
  for (int k = 0; k < classes_len; k++) {
    // The class form's loss and gradient for the one-hot row at class k.
    float class_loss = isoftmax_cross_entropyf(logits, 2, k);
    float *class_output = isoftmax_cross_entropyf_derivative(logits, 2, k, class_gradient);
    if (class_output == NULL) {
      printf("isoftmax_cross_entropyf(float, class %d): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    // The distribution form's loss and gradient for the same row.
    float distribution_loss = isoftmax_cross_entropy_distributionf(logits, one_hot_rows[k], 2);
    float *distribution_output = isoftmax_cross_entropy_distributionf_derivative(logits, one_hot_rows[k], 2, distribution_gradient);
    if (distribution_output == NULL) {
      printf("isoftmax_cross_entropy_distributionf_derivative(float, one-hot at class %d): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    // The one-hot row must give the class form's bits exactly.
    if (unit_test_same_number(distribution_loss, class_loss) == 0) {
      printf("isoftmax_cross_entropy_distributionf(float, one-hot at class %d, loss): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    for (int i = 0; i < 2; i++) {
      if (unit_test_same_number(distribution_gradient[i], class_gradient[i]) == 0) {
        printf("isoftmax_cross_entropy_distributionf_derivative(float, one-hot at class %d, element %d): Test Failed\n\n", k, i);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  Both classes: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the one-hot rows of the two-logit row {1, 2} giving exactly
 * the class form's loss and gradient, in every class, in long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_one_hot_matches_class_form_long_double(void) {
  printf("isoftmax_cross_entropy_distribution one-hot rows match the class form exactly (long double):\n");
  // The two-logit row.
  long double logits[] = {1.0L, 2.0L};
  // The one-hot rows: the target 1 at each class.
  long double one_hot_rows[][2] = {{1.0L, 0.0L}, {0.0L, 1.0L}};
  int classes_len = sizeof(one_hot_rows) / sizeof(one_hot_rows[0]);
  // The buffers start at 99.0L, a value no expected result holds, so a write
  // the function skips or corrupts fails the check instead of passing by luck.
  long double class_gradient[] = {99.0L, 99.0L};
  long double distribution_gradient[] = {99.0L, 99.0L};
  for (int k = 0; k < classes_len; k++) {
    // The class form's loss and gradient for the one-hot row at class k.
    long double class_loss = isoftmax_cross_entropyl(logits, 2, k);
    long double *class_output = isoftmax_cross_entropyl_derivative(logits, 2, k, class_gradient);
    if (class_output == NULL) {
      printf("isoftmax_cross_entropyl(long double, class %d): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    // The distribution form's loss and gradient for the same row.
    long double distribution_loss = isoftmax_cross_entropy_distributionl(logits, one_hot_rows[k], 2);
    long double *distribution_output = isoftmax_cross_entropy_distributionl_derivative(logits, one_hot_rows[k], 2, distribution_gradient);
    if (distribution_output == NULL) {
      printf("isoftmax_cross_entropy_distributionl_derivative(long double, one-hot at class %d): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    // The one-hot row must give the class form's bits exactly.
    if (unit_test_same_number(distribution_loss, class_loss) == 0) {
      printf("isoftmax_cross_entropy_distributionl(long double, one-hot at class %d, loss): Test Failed\n\n", k);
      return EXIT_FAILURE;
    }
    for (int i = 0; i < 2; i++) {
      if (unit_test_same_number(distribution_gradient[i], class_gradient[i]) == 0) {
        printf("isoftmax_cross_entropy_distributionl_derivative(long double, one-hot at class %d, element %d): Test Failed\n\n", k, i);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  Both classes: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the NULL pointers of the softmax cross-entropy distribution
 * functions, in double.
 *
 * The loss must give NAN for a NULL logits or targets, and the derivative must
 * give NULL and write nothing for a NULL logits, targets or output, instead of
 * crashing or writing the output.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_null_pointers_double(void) {
  printf("isoftmax_cross_entropy_distribution NULL pointers (double):\n");
  double logits[] = {1.0, 2.0, 3.0};
  double targets[] = {0.2, 0.3, 0.5};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0 is a value no expected result holds, so a write a refused call makes
  // fails the check.
  double sentinel = 99.0;
  double output[] = {99.0, 99.0, 99.0};
  int output_len = sizeof(output) / sizeof(double);
  // The loss with a NULL logits must give NAN.
  double loss_at_null_logits = isoftmax_cross_entropy_distribution(NULL, targets, 3);
  int loss_is_nan = isnan(loss_at_null_logits);
  if (loss_is_nan == 0) {
    printf("isoftmax_cross_entropy_distribution(double, NULL logits): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The loss with a NULL targets must give NAN.
  double loss_at_null_targets = isoftmax_cross_entropy_distribution(logits, NULL, 3);
  int targets_loss_is_nan = isnan(loss_at_null_targets);
  if (targets_loss_is_nan == 0) {
    printf("isoftmax_cross_entropy_distribution(double, NULL targets): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL logits must give NULL and write nothing.
  double *gradient_at_null_logits = isoftmax_cross_entropy_distribution_derivative(NULL, targets, 3, output);
  if (gradient_at_null_logits != NULL) {
    printf("isoftmax_cross_entropy_distribution_derivative(double, NULL logits): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL targets must give NULL and write nothing.
  double *gradient_at_null_targets = isoftmax_cross_entropy_distribution_derivative(logits, NULL, 3, output);
  if (gradient_at_null_targets != NULL) {
    printf("isoftmax_cross_entropy_distribution_derivative(double, NULL targets): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL output must give NULL.
  double *gradient_at_null_output = isoftmax_cross_entropy_distribution_derivative(logits, targets, 3, NULL);
  if (gradient_at_null_output != NULL) {
    printf("isoftmax_cross_entropy_distribution_derivative(double, NULL output): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The refused calls must leave the output untouched.
  for (int k = 0; k < output_len; k++) {
    if (output[k] != sentinel) {
      printf("isoftmax_cross_entropy_distribution_derivative(double, output untouched after the refused calls): Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("  All NULL pointer cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the NULL pointers of the softmax cross-entropy distribution
 * functions, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_null_pointers_float(void) {
  printf("isoftmax_cross_entropy_distribution NULL pointers (float):\n");
  float logits[] = {1.0f, 2.0f, 3.0f};
  float targets[] = {0.2f, 0.3f, 0.5f};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0f is a value no expected result holds, so a write a refused call makes
  // fails the check.
  float sentinel = 99.0f;
  float output[] = {99.0f, 99.0f, 99.0f};
  int output_len = sizeof(output) / sizeof(float);
  // The loss with a NULL logits must give NAN.
  float loss_at_null_logits = isoftmax_cross_entropy_distributionf(NULL, targets, 3);
  int loss_is_nan = isnan(loss_at_null_logits);
  if (loss_is_nan == 0) {
    printf("isoftmax_cross_entropy_distributionf(float, NULL logits): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The loss with a NULL targets must give NAN.
  float loss_at_null_targets = isoftmax_cross_entropy_distributionf(logits, NULL, 3);
  int targets_loss_is_nan = isnan(loss_at_null_targets);
  if (targets_loss_is_nan == 0) {
    printf("isoftmax_cross_entropy_distributionf(float, NULL targets): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL logits must give NULL and write nothing.
  float *gradient_at_null_logits = isoftmax_cross_entropy_distributionf_derivative(NULL, targets, 3, output);
  if (gradient_at_null_logits != NULL) {
    printf("isoftmax_cross_entropy_distributionf_derivative(float, NULL logits): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL targets must give NULL and write nothing.
  float *gradient_at_null_targets = isoftmax_cross_entropy_distributionf_derivative(logits, NULL, 3, output);
  if (gradient_at_null_targets != NULL) {
    printf("isoftmax_cross_entropy_distributionf_derivative(float, NULL targets): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL output must give NULL.
  float *gradient_at_null_output = isoftmax_cross_entropy_distributionf_derivative(logits, targets, 3, NULL);
  if (gradient_at_null_output != NULL) {
    printf("isoftmax_cross_entropy_distributionf_derivative(float, NULL output): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The refused calls must leave the output untouched.
  for (int k = 0; k < output_len; k++) {
    if (output[k] != sentinel) {
      printf("isoftmax_cross_entropy_distributionf_derivative(float, output untouched after the refused calls): Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("  All NULL pointer cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the NULL pointers of the softmax cross-entropy distribution
 * functions, in long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_null_pointers_long_double(void) {
  printf("isoftmax_cross_entropy_distribution NULL pointers (long double):\n");
  long double logits[] = {1.0L, 2.0L, 3.0L};
  long double targets[] = {0.2L, 0.3L, 0.5L};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0L is a value no expected result holds, so a write a refused call makes
  // fails the check.
  long double sentinel = 99.0L;
  long double output[] = {99.0L, 99.0L, 99.0L};
  int output_len = sizeof(output) / sizeof(long double);
  // The loss with a NULL logits must give NAN.
  long double loss_at_null_logits = isoftmax_cross_entropy_distributionl(NULL, targets, 3);
  int loss_is_nan = isnan(loss_at_null_logits);
  if (loss_is_nan == 0) {
    printf("isoftmax_cross_entropy_distributionl(long double, NULL logits): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The loss with a NULL targets must give NAN.
  long double loss_at_null_targets = isoftmax_cross_entropy_distributionl(logits, NULL, 3);
  int targets_loss_is_nan = isnan(loss_at_null_targets);
  if (targets_loss_is_nan == 0) {
    printf("isoftmax_cross_entropy_distributionl(long double, NULL targets): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL logits must give NULL and write nothing.
  long double *gradient_at_null_logits = isoftmax_cross_entropy_distributionl_derivative(NULL, targets, 3, output);
  if (gradient_at_null_logits != NULL) {
    printf("isoftmax_cross_entropy_distributionl_derivative(long double, NULL logits): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL targets must give NULL and write nothing.
  long double *gradient_at_null_targets = isoftmax_cross_entropy_distributionl_derivative(logits, NULL, 3, output);
  if (gradient_at_null_targets != NULL) {
    printf("isoftmax_cross_entropy_distributionl_derivative(long double, NULL targets): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative with a NULL output must give NULL.
  long double *gradient_at_null_output = isoftmax_cross_entropy_distributionl_derivative(logits, targets, 3, NULL);
  if (gradient_at_null_output != NULL) {
    printf("isoftmax_cross_entropy_distributionl_derivative(long double, NULL output): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The refused calls must leave the output untouched.
  for (int k = 0; k < output_len; k++) {
    if (output[k] != sentinel) {
      printf("isoftmax_cross_entropy_distributionl_derivative(long double, output untouched after the refused calls): Test Failed\n\n");
      return EXIT_FAILURE;
    }
  }
  printf("  All NULL pointer cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid lengths of the softmax cross-entropy
 * distribution functions, in double: a length of 0 and of -1.
 *
 * The loss must give NAN, and the derivative must give NULL and leave the
 * output untouched, instead of reading or writing out of bounds.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_invalid_lengths_double(void) {
  printf("isoftmax_cross_entropy_distribution invalid lengths (double):\n");
  double logits[] = {1.0, 2.0, 3.0};
  double targets[] = {0.2, 0.3, 0.5};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0 is a value no expected result holds, so a write a refused call makes
  // fails the check.
  double sentinel = 99.0;
  double output[] = {99.0, 99.0, 99.0};
  int output_len = sizeof(output) / sizeof(double);
  // The invalid lengths: a length of 0 and of -1.
  int invalid_lens[] = {0, -1};
  int lens_len = sizeof(invalid_lens) / sizeof(int);
  for (int i = 0; i < lens_len; i++) {
    double loss = isoftmax_cross_entropy_distribution(logits, targets, invalid_lens[i]);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("isoftmax_cross_entropy_distribution(double, len %d): Test Failed\n\n", invalid_lens[i]);
      return EXIT_FAILURE;
    }
    double *gradient = isoftmax_cross_entropy_distribution_derivative(logits, targets, invalid_lens[i], output);
    if (gradient != NULL) {
      printf("isoftmax_cross_entropy_distribution_derivative(double, len %d): Test Failed\n\n", invalid_lens[i]);
      return EXIT_FAILURE;
    }
    // The refused calls must leave the output untouched.
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("isoftmax_cross_entropy_distribution_derivative(double, len %d, output untouched): Test Failed\n\n", invalid_lens[i]);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid length cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid lengths of the softmax cross-entropy
 * distribution functions, in float: a length of 0 and of -1.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_invalid_lengths_float(void) {
  printf("isoftmax_cross_entropy_distribution invalid lengths (float):\n");
  float logits[] = {1.0f, 2.0f, 3.0f};
  float targets[] = {0.2f, 0.3f, 0.5f};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0f is a value no expected result holds, so a write a refused call makes
  // fails the check.
  float sentinel = 99.0f;
  float output[] = {99.0f, 99.0f, 99.0f};
  int output_len = sizeof(output) / sizeof(float);
  // The invalid lengths: a length of 0 and of -1. They are volatile because
  // gcc 15 at -O3 otherwise warns about reads that a refused length never
  // reaches.
  volatile int invalid_lens[] = {0, -1};
  int lens_len = sizeof(invalid_lens) / sizeof(int);
  for (int i = 0; i < lens_len; i++) {
    float loss = isoftmax_cross_entropy_distributionf(logits, targets, invalid_lens[i]);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("isoftmax_cross_entropy_distributionf(float, len %d): Test Failed\n\n", invalid_lens[i]);
      return EXIT_FAILURE;
    }
    float *gradient = isoftmax_cross_entropy_distributionf_derivative(logits, targets, invalid_lens[i], output);
    if (gradient != NULL) {
      printf("isoftmax_cross_entropy_distributionf_derivative(float, len %d): Test Failed\n\n", invalid_lens[i]);
      return EXIT_FAILURE;
    }
    // The refused calls must leave the output untouched.
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("isoftmax_cross_entropy_distributionf_derivative(float, len %d, output untouched): Test Failed\n\n", invalid_lens[i]);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid length cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid lengths of the softmax cross-entropy
 * distribution functions, in long double: a length of 0 and of -1.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_invalid_lengths_long_double(void) {
  printf("isoftmax_cross_entropy_distribution invalid lengths (long double):\n");
  long double logits[] = {1.0L, 2.0L, 3.0L};
  long double targets[] = {0.2L, 0.3L, 0.5L};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0L is a value no expected result holds, so a write a refused call makes
  // fails the check.
  long double sentinel = 99.0L;
  long double output[] = {99.0L, 99.0L, 99.0L};
  int output_len = sizeof(output) / sizeof(long double);
  // The invalid lengths: a length of 0 and of -1.
  int invalid_lens[] = {0, -1};
  int lens_len = sizeof(invalid_lens) / sizeof(int);
  for (int i = 0; i < lens_len; i++) {
    long double loss = isoftmax_cross_entropy_distributionl(logits, targets, invalid_lens[i]);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("isoftmax_cross_entropy_distributionl(long double, len %d): Test Failed\n\n", invalid_lens[i]);
      return EXIT_FAILURE;
    }
    long double *gradient = isoftmax_cross_entropy_distributionl_derivative(logits, targets, invalid_lens[i], output);
    if (gradient != NULL) {
      printf("isoftmax_cross_entropy_distributionl_derivative(long double, len %d): Test Failed\n\n", invalid_lens[i]);
      return EXIT_FAILURE;
    }
    // The refused calls must leave the output untouched.
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("isoftmax_cross_entropy_distributionl_derivative(long double, len %d, output untouched): Test Failed\n\n", invalid_lens[i]);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid length cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * One invalid target case for the double tests: the value and the index it
 * takes in the row.
 */
static const struct invalid_target_case_double {
  /**
   * The invalid target value.
   *
   * @var double value.
   */
  double value;

  /**
   * The index where the value takes its place: first, middle or last.
   *
   * @var int position.
   */
  int position;
} invalid_target_cases_double[] = {
  {-0.1, 0},
  {-0.1, 1},
  {-0.1, 2},
  {1.1, 0},
  {1.1, 1},
  {1.1, 2},
  {NAN, 0},
  {NAN, 1},
  {NAN, 2},
};

/**
 * One invalid target case for the float tests: the value and the index it
 * takes in the row.
 */
static const struct invalid_target_case_float {
  /**
   * The invalid target value.
   *
   * @var float value.
   */
  float value;

  /**
   * The index where the value takes its place: first, middle or last.
   *
   * @var int position.
   */
  int position;
} invalid_target_cases_float[] = {
  {-0.1f, 0},
  {-0.1f, 1},
  {-0.1f, 2},
  {1.1f, 0},
  {1.1f, 1},
  {1.1f, 2},
  {NAN, 0},
  {NAN, 1},
  {NAN, 2},
};

/**
 * One invalid target case for the long double tests: the value and the index
 * it takes in the row.
 */
static const struct invalid_target_case_long_double {
  /**
   * The invalid target value.
   *
   * @var long double value.
   */
  long double value;

  /**
   * The index where the value takes its place: first, middle or last.
   *
   * @var int position.
   */
  int position;
} invalid_target_cases_long_double[] = {
  {-0.1L, 0},
  {-0.1L, 1},
  {-0.1L, 2},
  {1.1L, 0},
  {1.1L, 1},
  {1.1L, 2},
  {NAN, 0},
  {NAN, 1},
  {NAN, 2},
};

/**
 * Unit testing for the invalid targets of the softmax cross-entropy
 * distribution functions, in double: -0.1, 1.1 and NaN, each at the first, a
 * middle and the last index.
 *
 * The loss must give NAN, and the derivative must give NULL and leave the
 * output untouched: the derivative checks every target before it writes
 * anything.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_invalid_targets_double(void) {
  printf("isoftmax_cross_entropy_distribution invalid targets (double):\n");
  double logits[] = {1.0, 2.0, 3.0};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0 is a value no expected result holds, so a write a refused call makes
  // fails the check.
  double sentinel = 99.0;
  double output[] = {99.0, 99.0, 99.0};
  int output_len = sizeof(output) / sizeof(double);
  int cases_len = sizeof(invalid_target_cases_double) / sizeof(invalid_target_cases_double[0]);
  for (int i = 0; i < cases_len; i++) {
    // Start from a valid row, then place the invalid value at its index.
    double targets[] = {0.2, 0.3, 0.5};
    targets[invalid_target_cases_double[i].position] = invalid_target_cases_double[i].value;
    double loss = isoftmax_cross_entropy_distribution(logits, targets, 3);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("isoftmax_cross_entropy_distribution(double, target %f at index %d): Test Failed\n\n", invalid_target_cases_double[i].value, invalid_target_cases_double[i].position);
      return EXIT_FAILURE;
    }
    double *gradient = isoftmax_cross_entropy_distribution_derivative(logits, targets, 3, output);
    if (gradient != NULL) {
      printf("isoftmax_cross_entropy_distribution_derivative(double, target %f at index %d): Test Failed\n\n", invalid_target_cases_double[i].value, invalid_target_cases_double[i].position);
      return EXIT_FAILURE;
    }
    // The refused calls must leave the output untouched.
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("isoftmax_cross_entropy_distribution_derivative(double, target %f at index %d, output untouched): Test Failed\n\n", invalid_target_cases_double[i].value, invalid_target_cases_double[i].position);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid target cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid targets of the softmax cross-entropy
 * distribution functions, in float: -0.1, 1.1 and NaN, each at the first, a
 * middle and the last index.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_invalid_targets_float(void) {
  printf("isoftmax_cross_entropy_distribution invalid targets (float):\n");
  float logits[] = {1.0f, 2.0f, 3.0f};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0f is a value no expected result holds, so a write a refused call makes
  // fails the check.
  float sentinel = 99.0f;
  float output[] = {99.0f, 99.0f, 99.0f};
  int output_len = sizeof(output) / sizeof(float);
  int cases_len = sizeof(invalid_target_cases_float) / sizeof(invalid_target_cases_float[0]);
  for (int i = 0; i < cases_len; i++) {
    // Start from a valid row, then place the invalid value at its index.
    float targets[] = {0.2f, 0.3f, 0.5f};
    targets[invalid_target_cases_float[i].position] = invalid_target_cases_float[i].value;
    float loss = isoftmax_cross_entropy_distributionf(logits, targets, 3);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("isoftmax_cross_entropy_distributionf(float, target %f at index %d): Test Failed\n\n", (double)invalid_target_cases_float[i].value, invalid_target_cases_float[i].position);
      return EXIT_FAILURE;
    }
    float *gradient = isoftmax_cross_entropy_distributionf_derivative(logits, targets, 3, output);
    if (gradient != NULL) {
      printf("isoftmax_cross_entropy_distributionf_derivative(float, target %f at index %d): Test Failed\n\n", (double)invalid_target_cases_float[i].value, invalid_target_cases_float[i].position);
      return EXIT_FAILURE;
    }
    // The refused calls must leave the output untouched.
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("isoftmax_cross_entropy_distributionf_derivative(float, target %f at index %d, output untouched): Test Failed\n\n", (double)invalid_target_cases_float[i].value, invalid_target_cases_float[i].position);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid target cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid targets of the softmax cross-entropy
 * distribution functions, in long double: -0.1, 1.1 and NaN, each at the
 * first, a middle and the last index.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_invalid_targets_long_double(void) {
  printf("isoftmax_cross_entropy_distribution invalid targets (long double):\n");
  long double logits[] = {1.0L, 2.0L, 3.0L};
  // The sentinel marks the output elements the derivative must not write;
  // 99.0L is a value no expected result holds, so a write a refused call makes
  // fails the check.
  long double sentinel = 99.0L;
  long double output[] = {99.0L, 99.0L, 99.0L};
  int output_len = sizeof(output) / sizeof(long double);
  int cases_len = sizeof(invalid_target_cases_long_double) / sizeof(invalid_target_cases_long_double[0]);
  for (int i = 0; i < cases_len; i++) {
    // Start from a valid row, then place the invalid value at its index.
    long double targets[] = {0.2L, 0.3L, 0.5L};
    targets[invalid_target_cases_long_double[i].position] = invalid_target_cases_long_double[i].value;
    long double loss = isoftmax_cross_entropy_distributionl(logits, targets, 3);
    int loss_is_nan = isnan(loss);
    if (loss_is_nan == 0) {
      printf("isoftmax_cross_entropy_distributionl(long double, target %Lf at index %d): Test Failed\n\n", invalid_target_cases_long_double[i].value, invalid_target_cases_long_double[i].position);
      return EXIT_FAILURE;
    }
    long double *gradient = isoftmax_cross_entropy_distributionl_derivative(logits, targets, 3, output);
    if (gradient != NULL) {
      printf("isoftmax_cross_entropy_distributionl_derivative(long double, target %Lf at index %d): Test Failed\n\n", invalid_target_cases_long_double[i].value, invalid_target_cases_long_double[i].position);
      return EXIT_FAILURE;
    }
    // The refused calls must leave the output untouched.
    for (int k = 0; k < output_len; k++) {
      if (output[k] != sentinel) {
        printf("isoftmax_cross_entropy_distributionl_derivative(long double, target %Lf at index %d, output untouched): Test Failed\n\n", invalid_target_cases_long_double[i].value, invalid_target_cases_long_double[i].position);
        return EXIT_FAILURE;
      }
    }
  }
  printf("  All invalid target cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer cases of the softmax cross-entropy
 * distribution functions, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_known_answers_cases(void) {
  if (unit_test_softmax_cross_entropy_distribution_known_answers_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_known_answers_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_known_answers_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the large-logit cases of the softmax cross-entropy
 * distribution functions, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_large_logits_cases(void) {
  if (unit_test_softmax_cross_entropy_distribution_large_logits_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_large_logits_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_large_logits_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the extreme-logit cases of the softmax cross-entropy
 * distribution functions, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_extreme_logits_cases(void) {
  if (unit_test_softmax_cross_entropy_distribution_extreme_logits_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_extreme_logits_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_extreme_logits_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the one-hot equality cases of the softmax cross-entropy
 * distribution functions, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_one_hot_cases(void) {
  if (unit_test_softmax_cross_entropy_distribution_one_hot_matches_class_form_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_one_hot_matches_class_form_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_one_hot_matches_class_form_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the invalid arguments of the softmax cross-entropy
 * distribution functions, in the three precisions: the NULL pointers, the
 * invalid lengths and the invalid targets.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_softmax_cross_entropy_distribution_invalid_arguments_cases(void) {
  if (unit_test_softmax_cross_entropy_distribution_null_pointers_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_null_pointers_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_null_pointers_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_invalid_lengths_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_invalid_lengths_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_invalid_lengths_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_invalid_targets_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_invalid_targets_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_softmax_cross_entropy_distribution_invalid_targets_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/** {@inheritdoc} */
int run_softmax_cross_entropy_distribution_unit_tests(void) {
  printf("Testing the Softmax Cross-Entropy Against a Target Distribution functions:\n");
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_distribution_known_answers_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_distribution_large_logits_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_distribution_extreme_logits_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_distribution_one_hot_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("---------------------------------------------\n");
  if (unit_test_softmax_cross_entropy_distribution_invalid_arguments_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}
