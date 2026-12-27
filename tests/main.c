/**
 * @file main.c
 * @brief Run all unit tests of libloss.
 */

#include <stddef.h>
#include <test.h>
#include "binary_cross_entropy_unit_tests.h"
#include "quadratic_unit_tests.h"
#include "softmax_cross_entropy_distribution_unit_tests.h"
#include "softmax_cross_entropy_unit_tests.h"

/**
 * The groups of tests, in the order in which they run.
 */
static const struct unit_test_group groups[] = {
  {"the quadratic loss", run_quadratic_unit_tests},
  {"the binary cross-entropy", run_binary_cross_entropy_unit_tests},
  {"the softmax cross-entropy against one class", run_softmax_cross_entropy_unit_tests},
  {"the softmax cross-entropy against a probability for each class", run_softmax_cross_entropy_distribution_unit_tests},
};

/**
 * Run every group.
 *
 * @return int
 *   EXIT_SUCCESS when all of them pass; otherwise EXIT_FAILURE.
 */
int main(void) {
  return unit_test_run_groups(groups, sizeof(groups) / sizeof(groups[0]), NULL, NULL);
}
