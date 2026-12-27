/**
 * @file softmax_cross_entropy_distribution_unit_tests.c
 * @brief The tests of the softmax cross-entropy against a probability for each class.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include "../include/loss.h"
#include "softmax_case.h"
#include "softmax_cross_entropy_distribution_unit_tests.h"
#include "test_precision.h"

/**
 * A number that no result has. It stands in each place that a call mustn't write to.
 */
#define UNTOUCHED 9.0L

/**
 * The calls, with what is right for them. In most of them, the room has the logits first, then
 * the targets, and then the gradient.
 */
static const struct softmax_case cases[] = {
  {{"a probability for each class", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 1.107605964444380304482919904545070451473L, 0, {-0.1099694268296195420019778985155082021321L, -0.05527152894520234752704038165923720280070L, 0.1652409557748218895290182801747454049328L}, 8},
  {{"targets that don't add up to 1", {1.0L, 2.0L, 3.0L, 0.5L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 1.203802982222190152241459952272535225736L, 0, {-0.4549847134148097710009889492577541010660L, 0.1223642355273988262364798091703813985997L, 0.3326204778874109447645091400873727024664L}, 8},
  {{"targets that add up to 3", {1.0L, 2.0L, 3.0L, 1.0L, 1.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 4.222817893333140913448759713635211354419L, 0, {-0.7299082804888586260059336955465246063962L, -0.2658145868356070425811211449777116084021L, 0.9957228673244656685870548405242362147983L}, 8},
  {{"all of the probability at the first class", {1.0L, 2.0L, UNTOUCHED, 1.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 1.313261687518222834048995494967855641915L, 0, {-0.7310585786300048792511592418218362743651L, 0.7310585786300048792511592418218362743651L, 0.0L}, 8},
  {{"all of the probability at the second class", {1.0L, 2.0L, UNTOUCHED, 0.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 0.3132616875182228340489954949678556419153L, 0, {0.2689414213699951207488407581781637256349L, -0.2689414213699951207488407581781637256349L, 0.0L}, 8},
  {{"targets that are all 0", {1.0L, 2.0L, 3.0L, 0.0L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.0L, 0, {0.0L, 0.0L, 0.0L}, 0},
  {{"two logits that are far apart, and the target at the smaller one", {1000.0L, -1000.0L, UNTOUCHED, 0.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 2000.0L, 0, {1.0L, -1.0L, 0.0L}, 8},
  {{"two logits that are far apart, and a target of one half for each", {1000.0L, -1000.0L, UNTOUCHED, 0.5L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 1000.0L, 0, {0.5L, -0.5L, 0.0L}, 8},
  {{"three logits that are far apart, and the largest one last", {-20000.0L, 0.0L, 20000.0L, 0.5L, 0.0L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 20000.0L, 0, {-0.5L, 0.0L, 0.5L}, 8},
  {{"a target of 0 for a logit of -infinity", {-INFINITY, 1.0L, 2.0L, 0.0L, 0.5L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.8132616875182228340489954949678556419153L, 0, {0.0L, -0.2310585786300048792511592418218362743651L, 0.2310585786300048792511592418218362743651L}, 8},
  {{"a target of one half for a logit of -infinity", {1.0L, -INFINITY, 2.0L, 0.5L, 0.5L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, INFINITY, 0, {-0.2310585786300048792511592418218362743651L, -0.5L, 0.7310585786300048792511592418218362743651L}, 8},
  {{"the gradient in the place of the logits", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0, 3, 0}, 1.107605964444380304482919904545070451473L, 0, {-0.1099694268296195420019778985155082021321L, -0.05527152894520234752704038165923720280070L, 0.1652409557748218895290182801747454049328L}, 8},
  {{"no logits", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, MISSING, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"no targets", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"no place for the gradient", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, MISSING, 3, 0}, 1.107605964444380304482919904545070451473L, 1, {0.0L, 0.0L, 0.0L}, 8},
  {{"a count of 0", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 0, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a count of -1", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, -1, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target below 0, in the first place", {1.0L, 2.0L, 3.0L, -0.1L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target below 0, in the second place", {1.0L, 2.0L, 3.0L, 0.2L, -0.1L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target below 0, in the last place", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, -0.1L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target above 1, in the first place", {1.0L, 2.0L, 3.0L, 1.1L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target above 1, in the second place", {1.0L, 2.0L, 3.0L, 0.2L, 1.1L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target above 1, in the last place", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 1.1L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target that is NaN, in the first place", {1.0L, 2.0L, 3.0L, NAN, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target that is NaN, in the second place", {1.0L, 2.0L, 3.0L, 0.2L, NAN, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target that is NaN, in the last place", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, NAN, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, 1, {0.0L, 0.0L, 0.0L}, 0},
};

/**
 * Call the loss for double and its derivative.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param struct softmax_answer *answer
 *   What they gave.
 */
static void call_double_loss(const struct softmax_call *call, struct softmax_answer *answer) {
  double room[SOFTMAX_ROOM_SIZE];
  for (int i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    room[i] = (double)call->room[i];
  }
  const double *logits = (call->logit_place == MISSING) ? NULL : &room[call->logit_place];
  const double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  double *output = (call->output_place == MISSING) ? NULL : &room[call->output_place];
  answer->loss = (long double)loss_softmax_cross_entropy_distribution(logits, targets, call->count);
  const double *gradient = loss_softmax_cross_entropy_distribution_derivative(logits, targets, call->count, output);
  answer->refusal = (gradient == NULL) ? 1 : 0;
  if (gradient != NULL && gradient != output) {
    answer->refusal = -1;
  }
  for (int i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the loss for float and its derivative.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param struct softmax_answer *answer
 *   What they gave.
 */
static void call_float_loss(const struct softmax_call *call, struct softmax_answer *answer) {
  float room[SOFTMAX_ROOM_SIZE];
  for (int i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    room[i] = (float)call->room[i];
  }
  const float *logits = (call->logit_place == MISSING) ? NULL : &room[call->logit_place];
  const float *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  float *output = (call->output_place == MISSING) ? NULL : &room[call->output_place];
  answer->loss = (long double)loss_softmax_cross_entropy_distributionf(logits, targets, call->count);
  const float *gradient = loss_softmax_cross_entropy_distribution_derivativef(logits, targets, call->count, output);
  answer->refusal = (gradient == NULL) ? 1 : 0;
  if (gradient != NULL && gradient != output) {
    answer->refusal = -1;
  }
  for (int i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the loss for long double and its derivative.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param struct softmax_answer *answer
 *   What they gave.
 */
static void call_long_double_loss(const struct softmax_call *call, struct softmax_answer *answer) {
  long double room[SOFTMAX_ROOM_SIZE];
  for (int i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    room[i] = call->room[i];
  }
  const long double *logits = (call->logit_place == MISSING) ? NULL : &room[call->logit_place];
  const long double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  long double *output = (call->output_place == MISSING) ? NULL : &room[call->output_place];
  answer->loss = loss_softmax_cross_entropy_distributionl(logits, targets, call->count);
  const long double *gradient = loss_softmax_cross_entropy_distribution_derivativel(logits, targets, call->count, output);
  answer->refusal = (gradient == NULL) ? 1 : 0;
  if (gradient != NULL && gradient != output) {
    answer->refusal = -1;
  }
  for (int i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    answer->room[i] = room[i];
  }
}

/** {@inheritdoc} */
int run_softmax_cross_entropy_distribution_unit_tests(void) {
  double long_epsilon = long_double_epsilon();
  // Where a long double keeps no more digits than a double, it has no larger numbers either.
  long double long_largest = (long_epsilon == DBL_EPSILON) ? (long double)DBL_MAX : LDBL_MAX;
  const struct softmax_loss losses[] = {
    {"loss_softmax_cross_entropy_distribution()", "loss_softmax_cross_entropy_distribution_derivative()", call_double_loss, DBL_EPSILON, 1e-5, DBL_MAX},
    {"loss_softmax_cross_entropy_distributionf()", "loss_softmax_cross_entropy_distribution_derivativef()", call_float_loss, (double)FLT_EPSILON, 1e-2, (long double)FLT_MAX},
    {"loss_softmax_cross_entropy_distributionl()", "loss_softmax_cross_entropy_distribution_derivativel()", call_long_double_loss, long_epsilon, 1e-6, long_largest},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(losses) / sizeof(losses[0]); i++) {
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
      failure_count += check_softmax_case(&losses[i], &cases[k]);
    }
    failure_count += check_softmax_slopes(&losses[i], &cases[0].call);
    failure_count += check_largest_logits(&losses[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
