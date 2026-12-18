#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/loss.h"
#include "binary_cross_entropy_unit_tests.h"

/**
 * Unit testing for the ibinary_cross_entropy(x1, x2) function.
 *
 * @param double x1
 *   The first input value.
 * @param double x2
 *   The second input value.
 * @param double expected
 *   The expected output value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_ibinary_cross_entropy(double x1, double x2, double expected) {
  double result = ibinary_cross_entropy(x1, x2);
  printf("ibinary_cross_entropy(%.1f, %.1f):\n", x1, x2);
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
 * Unit testing for the ibinary_cross_entropyf(x1, x2) function.
 *
 * @param float x1
 *   The first input value.
 * @param float x2
 *   The second input value.
 * @param float expected
 *   The expected output value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_ibinary_cross_entropyf(float x1, float x2, float expected) {
  float result = ibinary_cross_entropyf(x1, x2);
  // The format takes a double; the float is promoted, so cast it explicitly.
  printf("ibinary_cross_entropyf(%.1f, %.1f):\n", (double)x1, (double)x2);
  printf("  Expected: %.11f \n", (double)expected);
  printf("  Got:      %.11f \n", (double)result);
  // The tolerance matches the float tolerance of the family's array tests: the
  // float results of these formulas sit within about 1 ulp of the expected
  // value, which is wider than 1e-7 carries across platforms.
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
 * Unit testing for the ibinary_cross_entropyl(x1, x2) function.
 *
 * @param long double x1
 *   The first input value.
 * @param long double x2
 *   The second input value.
 * @param long double expected
 *   The expected output value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_ibinary_cross_entropyl(long double x1, long double x2, long double expected) {
  long double result = ibinary_cross_entropyl(x1, x2);
  printf("ibinary_cross_entropyl(%.1Lf, %.1Lf):\n", x1, x2);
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
 * Unit testing for the ibinary_cross_entropy_derivative(x1, x2) function.
 *
 * @param double x1
 *   The first input value.
 * @param double x2
 *   The second input value.
 * @param double expected
 *   The expected output value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_ibinary_cross_entropy_derivative(double x1, double x2, double expected) {
  double result = ibinary_cross_entropy_derivative(x1, x2);
  printf("ibinary_cross_entropy_derivative(%.1f, %.1f):\n", x1, x2);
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
 * Unit testing for the ibinary_cross_entropyf_derivative(x1, x2) function.
 *
 * @param float x1
 *   The first input value.
 * @param float x2
 *   The second input value.
 * @param float expected
 *   The expected output value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_ibinary_cross_entropyf_derivative(float x1, float x2, float expected) {
  float result = ibinary_cross_entropyf_derivative(x1, x2);
  // The format takes a double; the float is promoted, so cast it explicitly.
  printf("ibinary_cross_entropyf_derivative(%.1f, %.1f):\n", (double)x1, (double)x2);
  printf("  Expected: %.11f \n", (double)expected);
  printf("  Got:      %.11f \n", (double)result);
  // The tolerance matches the float tolerance of the family's array tests.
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
 * Unit testing for the ibinary_cross_entropyl_derivative(x1, x2) function.
 *
 * @param long double x1
 *   The first input value.
 * @param long double x2
 *   The second input value.
 * @param long double expected
 *   The expected output value.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_ibinary_cross_entropyl_derivative(long double x1, long double x2, long double expected) {
  long double result = ibinary_cross_entropyl_derivative(x1, x2);
  printf("ibinary_cross_entropyl_derivative(%.1Lf, %.1Lf):\n", x1, x2);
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
 * Check the binary cross-entropy derivative against a central finite difference
 * of the loss, in double.
 *
 * The derivative of the loss at the logit must equal the slope of the loss at
 * the logit, measured by the loss at the logit plus and minus a small step.
 *
 * @param double y
 *   The expected value, in the range [0, 1].
 * @param double logit
 *   The predicted logit.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_finite_difference_double(double y, double logit) {
  // The step is small enough that the truncation error stays far below the
  // tolerance, and large enough that the round-off error stays far below it too.
  double step = 0.00001;
  double logit_at_plus_step = logit + step;
  double loss_at_plus_step = ibinary_cross_entropy(y, logit_at_plus_step);
  double logit_at_minus_step = logit - step;
  double loss_at_minus_step = ibinary_cross_entropy(y, logit_at_minus_step);
  double loss_difference = loss_at_plus_step - loss_at_minus_step;
  double step_width = 2 * step;
  double difference_quotient = loss_difference / step_width;
  double derivative = ibinary_cross_entropy_derivative(y, logit);
  double difference = difference_quotient - derivative;
  printf("ibinary_cross_entropy_derivative finite difference(%.1f, %.1f):\n", y, logit);
  printf("  Expected: %.11f \n", derivative);
  printf("  Got:      %.11f \n", difference_quotient);
  printf("  Result:   ");
  // The tolerance leaves a wide margin over the measured finite-difference error.
  double tolerance = 0.000001;
  if (fabs(difference) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
}

/**
 * Check the binary cross-entropy derivative against a central finite difference
 * of the loss, in float.
 *
 * @param float y
 *   The expected value, in the range [0, 1].
 * @param float logit
 *   The predicted logit.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_finite_difference_float(float y, float logit) {
  // The step is wide for float: the round-off error of the difference grows as
  // the step shrinks, and 0.01 keeps both error terms far below the tolerance.
  float step = 0.01f;
  float logit_at_plus_step = logit + step;
  float loss_at_plus_step = ibinary_cross_entropyf(y, logit_at_plus_step);
  float logit_at_minus_step = logit - step;
  float loss_at_minus_step = ibinary_cross_entropyf(y, logit_at_minus_step);
  float loss_difference = loss_at_plus_step - loss_at_minus_step;
  float step_width = 2 * step;
  float difference_quotient = loss_difference / step_width;
  float derivative = ibinary_cross_entropyf_derivative(y, logit);
  float difference = difference_quotient - derivative;
  // The format takes a double; the float is promoted, so cast it explicitly.
  printf("ibinary_cross_entropyf_derivative finite difference(%.1f, %.1f):\n", (double)y, (double)logit);
  printf("  Expected: %.11f \n", (double)derivative);
  printf("  Got:      %.11f \n", (double)difference_quotient);
  printf("  Result:   ");
  float tolerance = 0.001f;
  if (fabsf(difference) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
}

/**
 * Check the binary cross-entropy derivative against a central finite difference
 * of the loss, in long double.
 *
 * @param long double y
 *   The expected value, in the range [0, 1].
 * @param long double logit
 *   The predicted logit.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_finite_difference_long_double(long double y, long double logit) {
  long double step = 0.000001L;
  long double logit_at_plus_step = logit + step;
  long double loss_at_plus_step = ibinary_cross_entropyl(y, logit_at_plus_step);
  long double logit_at_minus_step = logit - step;
  long double loss_at_minus_step = ibinary_cross_entropyl(y, logit_at_minus_step);
  long double loss_difference = loss_at_plus_step - loss_at_minus_step;
  long double step_width = 2 * step;
  long double difference_quotient = loss_difference / step_width;
  long double derivative = ibinary_cross_entropyl_derivative(y, logit);
  long double difference = difference_quotient - derivative;
  printf("ibinary_cross_entropyl_derivative finite difference(%.1Lf, %.1Lf):\n", y, logit);
  printf("  Expected: %.11Lf \n", derivative);
  printf("  Got:      %.11Lf \n", difference_quotient);
  printf("  Result:   ");
  long double tolerance = 0.00000001L;
  // fabs would truncate the difference to a double; fabsl keeps it a long double.
  if (fabsl(difference) < tolerance) {
    printf("Test Passed\n\n");
    return EXIT_SUCCESS;
  } else {
    printf("Test Failed\n\n");
    return EXIT_FAILURE;
  }
}

/**
 * Unit testing for the known-answer binary cross-entropy loss cases, in the
 * three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_loss_cases(void) {
  // Known answers and large-logit stability cases; every expected value is the
  // closed form named in the row's comment.
  long double inputs[][3] = {
      // Binary Cross-Entropy(1, 0) = ln 2.
      {1.0L, 0.0L, 0.6931471805599453094172L},
      // Binary Cross-Entropy(1, 2) = ln(1 + e^-2).
      {1.0L, 2.0L, 0.1269280110429724964437L},
      // Binary Cross-Entropy(0, -2) = ln(1 + e^-2).
      {0.0L, -2.0L, 0.1269280110429724964437L},
      // Binary Cross-Entropy(0, 2) = ln(1 + e^2).
      {0.0L, 2.0L, 2.126928011042972496444L},
      // Binary Cross-Entropy(1, -1) = ln(1 + e).
      {1.0L, -1.0L, 1.313261687518222834049L},
      // Binary Cross-Entropy(1, 1000) = 0: the naive form overflows here.
      {1.0L, 1000.0L, 0.0L},
      // Binary Cross-Entropy(0, -1000) = 0.
      {0.0L, -1000.0L, 0.0L},
      // Binary Cross-Entropy(1, -1000) = 1000: the naive form overflows here.
      {1.0L, -1000.0L, 1000.0L},
      // Binary Cross-Entropy(0, 1000) = 1000: the naive form overflows here.
      {0.0L, 1000.0L, 1000.0L},
  };
  int len = sizeof(inputs) / sizeof(inputs[0]);
  for (int i = 0; i < len; i++) {
    if (unit_test_ibinary_cross_entropyl(inputs[i][0], inputs[i][1], inputs[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_ibinary_cross_entropyf((float)inputs[i][0], (float)inputs[i][1], (float)inputs[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_ibinary_cross_entropy((double)inputs[i][0], (double)inputs[i][1], (double)inputs[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the known-answer binary cross-entropy derivative cases, in
 * the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_derivative_cases(void) {
  // Known answers and large-logit stability cases; every expected value is the
  // closed form named in the row's comment.
  long double inputs[][3] = {
      // Binary Cross-Entropy'(1, 0) = sigmoid(0) - 1 = -0.5.
      {1.0L, 0.0L, -0.5L},
      // Binary Cross-Entropy'(0, 0) = sigmoid(0) - 0 = 0.5.
      {0.0L, 0.0L, 0.5L},
      // Binary Cross-Entropy'(0, 1) = sigmoid(1).
      {0.0L, 1.0L, 0.7310585786300048792512L},
      // Binary Cross-Entropy'(1, -2) = sigmoid(-2) - 1.
      {1.0L, -2.0L, -0.8807970779778824440597L},
      // Binary Cross-Entropy'(1, 2) = sigmoid(2) - 1.
      {1.0L, 2.0L, -0.1192029220221175559403L},
      // Binary Cross-Entropy'(0, -1) = sigmoid(-1).
      {0.0L, -1.0L, 0.2689414213699951207488L},
      // Binary Cross-Entropy'(1, 1000) = 0: the naive sigmoid overflows here.
      {1.0L, 1000.0L, 0.0L},
      // Binary Cross-Entropy'(0, -1000) = 0.
      {0.0L, -1000.0L, 0.0L},
      // Binary Cross-Entropy'(0, 1000) = 1.
      {0.0L, 1000.0L, 1.0L},
      // Binary Cross-Entropy'(1, -1000) = -1.
      {1.0L, -1000.0L, -1.0L},
  };
  int len = sizeof(inputs) / sizeof(inputs[0]);
  for (int i = 0; i < len; i++) {
    if (unit_test_ibinary_cross_entropyl_derivative(inputs[i][0], inputs[i][1], inputs[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_ibinary_cross_entropyf_derivative((float)inputs[i][0], (float)inputs[i][1], (float)inputs[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_ibinary_cross_entropy_derivative((double)inputs[i][0], (double)inputs[i][1], (double)inputs[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the finite-difference checks of the binary cross-entropy
 * derivative, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_finite_difference_cases(void) {
  if (unit_test_binary_cross_entropy_finite_difference_double(1.0, 0.5) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_double(0.0, -0.5) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_double(0.5, 2.0) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_float(1.0f, 0.5f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_float(0.0f, -0.5f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_float(0.5f, 2.0f) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_long_double(1.0L, 0.5L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_long_double(0.0L, -0.5L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_finite_difference_long_double(0.5L, 2.0L) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the y outside the range [0, 1] of the binary cross-entropy
 * functions, in double.
 *
 * The loss and the derivative must give NAN for a y outside [0, 1], as their
 * doc blocks' range promises.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_invalid_y_double(void) {
  printf("ibinary_cross_entropy y outside [0, 1] (double):\n");
  // The loss at y = -0.5 must give NAN.
  double loss_at_minus_half = ibinary_cross_entropy(-0.5, 0.0);
  int loss_at_minus_half_is_nan = isnan(loss_at_minus_half);
  if (loss_at_minus_half_is_nan == 0) {
    printf("  ibinary_cross_entropy(-0.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The loss at y = 1.5 must give NAN.
  double loss_at_one_and_a_half = ibinary_cross_entropy(1.5, 0.0);
  int loss_at_one_and_a_half_is_nan = isnan(loss_at_one_and_a_half);
  if (loss_at_one_and_a_half_is_nan == 0) {
    printf("  ibinary_cross_entropy(1.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative at y = -0.5 must give NAN.
  double derivative_at_minus_half = ibinary_cross_entropy_derivative(-0.5, 0.0);
  int derivative_at_minus_half_is_nan = isnan(derivative_at_minus_half);
  if (derivative_at_minus_half_is_nan == 0) {
    printf("  ibinary_cross_entropy_derivative(-0.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative at y = 1.5 must give NAN.
  double derivative_at_one_and_a_half = ibinary_cross_entropy_derivative(1.5, 0.0);
  int derivative_at_one_and_a_half_is_nan = isnan(derivative_at_one_and_a_half);
  if (derivative_at_one_and_a_half_is_nan == 0) {
    printf("  ibinary_cross_entropy_derivative(1.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  printf("  All out-of-range y cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the y outside the range [0, 1] of the binary cross-entropy
 * functions, in float.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_invalid_y_float(void) {
  printf("ibinary_cross_entropyf y outside [0, 1] (float):\n");
  // The loss at y = -0.5f must give NAN.
  float loss_at_minus_half = ibinary_cross_entropyf(-0.5f, 0.0f);
  int loss_at_minus_half_is_nan = isnan(loss_at_minus_half);
  if (loss_at_minus_half_is_nan == 0) {
    printf("  ibinary_cross_entropyf(-0.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The loss at y = 1.5f must give NAN.
  float loss_at_one_and_a_half = ibinary_cross_entropyf(1.5f, 0.0f);
  int loss_at_one_and_a_half_is_nan = isnan(loss_at_one_and_a_half);
  if (loss_at_one_and_a_half_is_nan == 0) {
    printf("  ibinary_cross_entropyf(1.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative at y = -0.5f must give NAN.
  float derivative_at_minus_half = ibinary_cross_entropyf_derivative(-0.5f, 0.0f);
  int derivative_at_minus_half_is_nan = isnan(derivative_at_minus_half);
  if (derivative_at_minus_half_is_nan == 0) {
    printf("  ibinary_cross_entropyf_derivative(-0.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative at y = 1.5f must give NAN.
  float derivative_at_one_and_a_half = ibinary_cross_entropyf_derivative(1.5f, 0.0f);
  int derivative_at_one_and_a_half_is_nan = isnan(derivative_at_one_and_a_half);
  if (derivative_at_one_and_a_half_is_nan == 0) {
    printf("  ibinary_cross_entropyf_derivative(1.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  printf("  All out-of-range y cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the y outside the range [0, 1] of the binary cross-entropy
 * functions, in long double.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_invalid_y_long_double(void) {
  printf("ibinary_cross_entropyl y outside [0, 1] (long double):\n");
  // The loss at y = -0.5 must give NAN.
  long double loss_at_minus_half = ibinary_cross_entropyl(-0.5L, 0.0L);
  int loss_at_minus_half_is_nan = isnan(loss_at_minus_half);
  if (loss_at_minus_half_is_nan == 0) {
    printf("  ibinary_cross_entropyl(-0.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The loss at y = 1.5 must give NAN.
  long double loss_at_one_and_a_half = ibinary_cross_entropyl(1.5L, 0.0L);
  int loss_at_one_and_a_half_is_nan = isnan(loss_at_one_and_a_half);
  if (loss_at_one_and_a_half_is_nan == 0) {
    printf("  ibinary_cross_entropyl(1.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative at y = -0.5 must give NAN.
  long double derivative_at_minus_half = ibinary_cross_entropyl_derivative(-0.5L, 0.0L);
  int derivative_at_minus_half_is_nan = isnan(derivative_at_minus_half);
  if (derivative_at_minus_half_is_nan == 0) {
    printf("  ibinary_cross_entropyl_derivative(-0.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  // The derivative at y = 1.5 must give NAN.
  long double derivative_at_one_and_a_half = ibinary_cross_entropyl_derivative(1.5L, 0.0L);
  int derivative_at_one_and_a_half_is_nan = isnan(derivative_at_one_and_a_half);
  if (derivative_at_one_and_a_half_is_nan == 0) {
    printf("  ibinary_cross_entropyl_derivative(1.5, 0.0): Test Failed\n\n");
    return EXIT_FAILURE;
  }
  printf("  All out-of-range y cases: Test Passed\n\n");
  return EXIT_SUCCESS;
}

/**
 * Unit testing for the y outside the range [0, 1] of the binary cross-entropy
 * functions, in the three precisions.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_binary_cross_entropy_invalid_y_cases(void) {
  if (unit_test_binary_cross_entropy_invalid_y_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_invalid_y_float() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_binary_cross_entropy_invalid_y_long_double() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * {@inheritdoc}
 */
int run_binary_cross_entropy_unit_tests() {
  printf("Testing the Binary Cross-Entropy functions:\n");
  printf("-------------------------------------------\n");
  if (unit_test_binary_cross_entropy_loss_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("-------------------------------------------\n");
  if (unit_test_binary_cross_entropy_derivative_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("-------------------------------------------\n");
  if (unit_test_binary_cross_entropy_finite_difference_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  printf("-------------------------------------------\n");
  if (unit_test_binary_cross_entropy_invalid_y_cases() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}