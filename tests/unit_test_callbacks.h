#ifndef UNIT_TEST_CALLBACKS_H
#define UNIT_TEST_CALLBACKS_H

/**
 * Call a function with two numbers of the type double, and compare its result. The
 * check is named after the function and the inputs.
 *
 * @param double input1
 *   The first input value.
 * @param double input2
 *   The second input value.
 * @param double expected_output
 *   The expected output value.
 * @param const char *callback_name
 *   The callback name.
 * @param double (*callback)(double, double)
 *   The pointer to the callback function.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int unit_test_callback(double input1, double input2, double expected_output, const char *callback_name, double (*callback)(double, double));

/**
 * Call a function with two numbers of the type float, and compare its result. The
 * check is named after the function and the inputs.
 *
 * @param float input1
 *   The first input value.
 * @param float input2
 *   The second input value.
 * @param float expected_output
 *   The expected output value.
 * @param const char *callback_name
 *   The callback name.
 * @param float (*callback)(float, float)
 *   The pointer to the callback function.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int unit_test_callbackf(float input1, float input2, float expected_output, const char *callback_name, float (*callback)(float, float));

/**
 * Call a function with two numbers of the type long double, and compare its result. The
 * check is named after the function and the inputs.
 *
 * @param long double input1
 *   The first input value.
 * @param long double input2
 *   The second input value.
 * @param long double expected_output
 *   The expected output value.
 * @param const char *callback_name
 *   The callback name.
 * @param long double (*callback)(long double, long double)
 *   The pointer to the callback function.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int unit_test_callbackl(long double input1, long double input2, long double expected_output, const char *callback_name, long double (*callback)(long double, long double));

#endif // UNIT_TEST_CALLBACKS_H
