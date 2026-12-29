/**
 * @file softmax_cross_entropy_distribution_unit_tests.h
 * @brief The tests of the softmax cross-entropy against a probability for each class.
 */

#ifndef SOFTMAX_CROSS_ENTROPY_DISTRIBUTION_UNIT_TESTS_H
#define SOFTMAX_CROSS_ENTROPY_DISTRIBUTION_UNIT_TESTS_H

/**
 * Test the softmax cross-entropy against a probability for each class and its derivative, in the
 * three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_softmax_cross_entropy_distribution_unit_tests(void);

#endif // SOFTMAX_CROSS_ENTROPY_DISTRIBUTION_UNIT_TESTS_H
