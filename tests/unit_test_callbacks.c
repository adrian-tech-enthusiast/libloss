#include <stdio.h>
#include <test.h>
#include "unit_test_callbacks.h"

/**
 * The room for a check's name: the name of a function and its two inputs.
 */
#define NAME_SIZE 96

/**
 * The largest difference that passes. A float carries about seven digits, so its
 * tolerance is larger.
 */
#define TOLERANCE 1e-13
#define TOLERANCE_F 1e-7f
#define TOLERANCE_L 1e-13L

/** {@inheritdoc} */
int unit_test_callback(double input1, double input2, double expected_output, const char *callback_name, double (*callback)(double, double)) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%g, %g)", callback_name, input1, input2);  // A name that is cut still names the function.
  double result = callback(input1, input2);
  return unit_test_value(name, result, expected_output, TOLERANCE);
}

/** {@inheritdoc} */
int unit_test_callbackf(float input1, float input2, float expected_output, const char *callback_name, float (*callback)(float, float)) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%g, %g)", callback_name, (double)input1, (double)input2);  // A name that is cut still names the function.
  float result = callback(input1, input2);
  return unit_test_valuef(name, result, expected_output, TOLERANCE_F);
}

/** {@inheritdoc} */
int unit_test_callbackl(long double input1, long double input2, long double expected_output, const char *callback_name, long double (*callback)(long double, long double)) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg, %Lg)", callback_name, input1, input2);  // A name that is cut still names the function.
  long double result = callback(input1, input2);
  return unit_test_valuel(name, result, expected_output, TOLERANCE_L);
}
