/**
 * @file test_precision.h
 * @brief How exact a long double is on the machine that runs the tests.
 */
#ifndef TEST_PRECISION_H
#define TEST_PRECISION_H

/**
 * Give the epsilon that a result in long double can be measured with.
 *
 * The compiler knows how many digits a long double has, but not how many are kept while
 * the program runs: Valgrind calculates with those of a double. So the program tries it.
 *
 * @return double
 *   The epsilon of a long double, or of a double when no more digits are kept.
 */
double long_double_epsilon(void);

#endif // TEST_PRECISION_H
