#include <stdio.h>
#include <stdlib.h>
#include "../include/loss.h"
#include "quadratic_loss_unit_tests.h"
#include "unit_test_callbacks.h"

/**
 * Unit testing for the loss_quadratic(x) function.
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
static int unit_test_loss_quadratic(double x1, double x2, double expected) {
  return unit_test_callback(x1, x2, expected, "loss_quadratic", loss_quadratic);
}

/**
 * Unit testing for the loss_quadraticf(x) function.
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
static int unit_test_loss_quadraticf(float x1, float x2, float expected) {
  return unit_test_callbackf(x1, x2, expected, "loss_quadraticf", loss_quadraticf);
}

/**
 * Unit testing for the loss_quadraticl(x) function.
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
static int unit_test_loss_quadraticl(long double x1, long double x2, long double expected) {
  return unit_test_callbackl(x1, x2, expected, "loss_quadraticl", loss_quadraticl);
}

/**
 * Unit testing for the loss_quadratic_derivative(x) function.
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
static int unit_test_loss_quadratic_derivative(double x1, double x2, double expected) {
  return unit_test_callback(x1, x2, expected, "loss_quadratic_derivative", loss_quadratic_derivative);
}

/**
 * Unit testing for the loss_quadratic_derivativef(x) function.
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
static int unit_test_loss_quadratic_derivativef(float x1, float x2, float expected) {
  return unit_test_callbackf(x1, x2, expected, "loss_quadratic_derivativef", loss_quadratic_derivativef);
}

/**
 * Unit testing for the loss_quadratic_derivativel(x) function.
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
static int unit_test_loss_quadratic_derivativel(long double x1, long double x2, long double expected) {
  return unit_test_callbackl(x1, x2, expected, "loss_quadratic_derivativel", loss_quadratic_derivativel);
}

/** {@inheritdoc} */
int run_quadratic_loss_unit_tests(void) {
  printf("Testing the Quadratic Loss functions:\n");
  printf("-------------------------------------\n");
  long double inputs_a[][3] = {
      // Quadratic Loss(2.0, 3.0) approx 0.5.
      {2.0, 3.0, 0.5},
      // Quadratic Loss(3.0, 3.0) approx 0.0.
      {3.0, 3.0, 0.0},
      // Quadratic Loss(4.0, 1.0) approx 4.5.
      {4.0, 1.0, 4.5},
  };
  int loss_row_count = sizeof(inputs_a) / sizeof(inputs_a[0]);
  for (int i = 0; i < loss_row_count; i++) {
    if (unit_test_loss_quadraticl(inputs_a[i][0], inputs_a[i][1], inputs_a[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_loss_quadraticf((float)inputs_a[i][0], (float)inputs_a[i][1], (float)inputs_a[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_loss_quadratic((double)inputs_a[i][0], (double)inputs_a[i][1], (double)inputs_a[i][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  printf("-------------------------------------\n");
  double inputs_b[][3] = {
      // Quadratic Loss'(2.0, 3.0) approx -1.0.
      {2.0, 3.0, -1.0},
      // Quadratic Loss'(3.0, 3.0) approx 0.0.
      {3.0, 3.0, 0.0},
      // Quadratic Loss'(4.0, 1.0) approx 3.0.
      {4.0, 1.0, 3.0},
  };
  int derivative_row_count = sizeof(inputs_b) / sizeof(inputs_b[0]);
  for (int j = 0; j < derivative_row_count; j++) {
    if (unit_test_loss_quadratic_derivativel(inputs_b[j][0], inputs_b[j][1], inputs_b[j][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_loss_quadratic_derivativef((float)inputs_b[j][0], (float)inputs_b[j][1], (float)inputs_b[j][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
    if (unit_test_loss_quadratic_derivative((double)inputs_b[j][0], (double)inputs_b[j][1], (double)inputs_b[j][2]) == EXIT_FAILURE) {
      return EXIT_FAILURE;
    }
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}
