#include <stdio.h>
#include <stdlib.h>
#include "../include/loss.h"
#include "quadratic_loss_unit_tests.h"
#include "unit_test_callbacks.h"

/**
 * Unit testing for the iquadratic_loss(x) function.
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
static int unit_test_iquadratic_loss(double x1, double x2, double expected) {
  return unit_test_callback(x1, x2, expected, "iquadratic_loss", iquadratic_loss);
}

/**
 * Unit testing for the iquadratic_lossf(x) function.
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
static int unit_test_iquadratic_lossf(float x1, float x2, float expected) {
  return unit_test_callbackf(x1, x2, expected, "iquadratic_lossf", iquadratic_lossf);
}

/**
 * Unit testing for the iquadratic_lossl(x) function.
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
static int unit_test_iquadratic_lossl(long double x1, long double x2, long double expected) {
  return unit_test_callbackl(x1, x2, expected, "iquadratic_lossl", iquadratic_lossl);
}

/**
 * Unit testing for the iquadratic_loss_derivative(x) function.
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
static int unit_test_iquadratic_loss_derivative(double x1, double x2, double expected) {
  return unit_test_callback(x1, x2, expected, "iquadratic_loss_derivative", iquadratic_loss_derivative);
}

/**
 * Unit testing for the iquadratic_lossf_derivative(x) function.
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
static int unit_test_iquadratic_lossf_derivative(float x1, float x2, float expected) {
  return unit_test_callbackf(x1, x2, expected, "iquadratic_lossf_derivative", iquadratic_lossf_derivative);
}

/**
 * Unit testing for the iquadratic_lossl_derivative(x) function.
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
static int unit_test_iquadratic_lossl_derivative(long double x1, long double x2, long double expected) {
  return unit_test_callbackl(x1, x2, expected, "iquadratic_lossl_derivative", iquadratic_lossl_derivative);
}

/** {@inheritdoc} */
int run_quadratic_loss_unit_tests(void) {
  printf("Testing the Quadratic Loss functions:\n");
  printf("-------------------------------------\n");
  long double inputs_a[][3] = {
      // Quadratic Loss(3.0, 2.0) approx 0.5.
      {3.0, 2.0, 0.5},
      // Quadratic Loss(3.0, 3.0) approx 0.0.
      {3.0, 3.0, 0.0},
      // Quadratic Loss(1.0, 4.0) approx 4.5.
      {1.0, 4.0, 4.5},
  };
  int loss_row_count = sizeof(inputs_a) / sizeof(inputs_a[0]);
  for (int i = 0; i < loss_row_count; i++) {
    if (unit_test_iquadratic_lossl(inputs_a[i][0], inputs_a[i][1], inputs_a[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_iquadratic_lossf((float)inputs_a[i][0], (float)inputs_a[i][1], (float)inputs_a[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_iquadratic_loss((double)inputs_a[i][0], (double)inputs_a[i][1], (double)inputs_a[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  printf("-------------------------------------\n");
  double inputs_b[][3] = {
      // Quadratic Loss'(3.0, 2.0) approx -1.0.
      {3.0, 2.0, -1.0},
      // Quadratic Loss'(3.0, 3.0) approx 0.0.
      {3.0, 3.0, 0.0},
      // Quadratic Loss'(1.0, 4.0) approx 3.0.
      {1.0, 4.0, 3.0},
  };
  int derivative_row_count = sizeof(inputs_b) / sizeof(inputs_b[0]);
  for (int j = 0; j < derivative_row_count; j++) {
    if (unit_test_iquadratic_lossl_derivative(inputs_b[j][0], inputs_b[j][1], inputs_b[j][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_iquadratic_lossf_derivative((float)inputs_b[j][0], (float)inputs_b[j][1], (float)inputs_b[j][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_iquadratic_loss_derivative((double)inputs_b[j][0], (double)inputs_b[j][1], (double)inputs_b[j][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  // A known-answer case that distinguishes long double from double precision.
  // The literal is the largest long double under the 1e-13 tolerance: the
  // derivative of the quadratic loss between 0.0 and it is that value, below
  // the tolerance at long double precision but rounding up to exactly the
  // tolerance when converted to double. The long double comparison passes the
  // case; a comparison through fabs fails it. This case fails with fabs and
  // passes with fabsl.
  // Valgrind computes long double arithmetic at double precision, so it
  // cannot tell the two precisions apart and the case would fail there.
  // The Valgrind job sets UNDER_VALGRIND; when it is set the case
  // prints one line and is skipped, and every other case still runs.
  if (getenv("UNDER_VALGRIND") != NULL) {
    printf("iquadratic_lossl_derivative precision boundary case: skipped under Valgrind, which computes long double arithmetic at double precision\n");
  } else {
    long double below_tolerance = 0xe.12e13424bb40fffp-47L;
    if (unit_test_iquadratic_lossl_derivative(0.0L, below_tolerance, 0.0L) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}
