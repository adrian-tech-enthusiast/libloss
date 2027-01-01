/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file softmax_cross_entropy_distribution_unit_tests.c
 * @brief The tests of the softmax cross-entropy against a probability for each class.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/loss.h"
#include "../include/loss_float.h"
#include "../include/loss_long_double.h"
#include "softmax_case.h"
#include "softmax_cross_entropy_distribution_unit_tests.h"

/**
 * A number that no result has. It stands in each place that a call mustn't write to.
 */
#define UNTOUCHED 9.0L

/**
 * The calls, with what is right for them. In most of them, the room has the logits first, then
 * the targets, and then the gradient.
 */
static const struct softmax_case cases[] = {
  {{"a probability for each class", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_OK, {-0.1099694268296195420019778985155082021321L, -0.05527152894520234752704038165923720280070L, 0.1652409557748218895290182801747454049328L}, 8},
  {{"targets that don't add up to 1", {1.0L, 2.0L, 3.0L, 0.5L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 1.203802982222190152241459952272535225736L, LOSS_OK, LOSS_OK, {-0.4549847134148097710009889492577541010660L, 0.1223642355273988262364798091703813985997L, 0.3326204778874109447645091400873727024664L}, 8},
  {{"targets that add up to 3", {1.0L, 2.0L, 3.0L, 1.0L, 1.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 4.222817893333140913448759713635211354419L, LOSS_OK, LOSS_OK, {-0.7299082804888586260059336955465246063962L, -0.2658145868356070425811211449777116084021L, 0.9957228673244656685870548405242362147983L}, 8},
  {{"all of the probability at the first class", {1.0L, 2.0L, UNTOUCHED, 1.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 1.313261687518222834048995494967855641915L, LOSS_OK, LOSS_OK, {-0.7310585786300048792511592418218362743651L, 0.7310585786300048792511592418218362743651L, 0.0L}, 8},
  {{"all of the probability at the second class", {1.0L, 2.0L, UNTOUCHED, 0.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 0.3132616875182228340489954949678556419153L, LOSS_OK, LOSS_OK, {0.2689414213699951207488407581781637256349L, -0.2689414213699951207488407581781637256349L, 0.0L}, 8},
  {{"targets that are all 0", {1.0L, 2.0L, 3.0L, 0.0L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.0L, LOSS_OK, LOSS_OK, {0.0L, 0.0L, 0.0L}, 0},
  {{"two logits that are far apart, and the target at the smaller one", {1000.0L, -1000.0L, UNTOUCHED, 0.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 2000.0L, LOSS_OK, LOSS_OK, {1.0L, -1.0L, 0.0L}, 8},
  {{"two logits that are far apart, and a target of one half for each", {1000.0L, -1000.0L, UNTOUCHED, 0.5L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 2, 0}, 1000.0L, LOSS_OK, LOSS_OK, {0.5L, -0.5L, 0.0L}, 8},
  {{"three logits that are far apart, and the largest one last", {-20000.0L, 0.0L, 20000.0L, 0.5L, 0.0L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 20000.0L, LOSS_OK, LOSS_OK, {-0.5L, 0.0L, 0.5L}, 8},
  {{"a target of 0 for a logit of -infinity", {-INFINITY, 1.0L, 2.0L, 0.0L, 0.5L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 0.8132616875182228340489954949678556419153L, LOSS_OK, LOSS_OK, {0.0L, -0.2310585786300048792511592418218362743651L, 0.2310585786300048792511592418218362743651L}, 8},
  {{"a target of one half for a logit of -infinity", {1.0L, -INFINITY, 2.0L, 0.5L, 0.5L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, INFINITY, LOSS_OK, LOSS_OK, {-0.2310585786300048792511592418218362743651L, -0.5L, 0.7310585786300048792511592418218362743651L}, 8},
  {{"the gradient in the place of the logits", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_OK, {-0.1099694268296195420019778985155082021321L, -0.05527152894520234752704038165923720280070L, 0.1652409557748218895290182801747454049328L}, 8},
  {{"no logits", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, MISSING, 3, 6, 3, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"no targets", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"no place for the gradient", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, MISSING, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a count of 0", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 0, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target below 0, in the first place", {1.0L, 2.0L, 3.0L, -0.1L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target below 0, in the second place", {1.0L, 2.0L, 3.0L, 0.2L, -0.1L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target below 0, in the last place", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, -0.1L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target above 1, in the first place", {1.0L, 2.0L, 3.0L, 1.1L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target above 1, in the second place", {1.0L, 2.0L, 3.0L, 0.2L, 1.1L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target above 1, in the last place", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 1.1L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target that is NaN, in the first place", {1.0L, 2.0L, 3.0L, NAN, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target that is NaN, in the second place", {1.0L, 2.0L, 3.0L, 0.2L, NAN, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target that is NaN, in the last place", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, NAN, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a very sure and right prediction", {60.0L, 0.0L, 1.0L, 1.0L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 3.255917484964052639743197815871419590071e-26L, LOSS_OK, LOSS_OK, {-3.255917484964052639743197762866426245597E-26L, 8.756510762696520338488732515634401041162E-27L, 2.380266408694400605894324511302986141481E-26L}, 8},
  {{"a sure and right prediction", {0.0L, 1.0L, 20.0L, 0.0L, 0.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 7.663950030607760257127450718181653858196e-09L, LOSS_OK, LOSS_OK, {2.061153606641979520722752663773394595984E-9L, 5.602796394597715775603480863035634989660E-9L, -7.663950001239695296326233526809029585644E-9L}, 8},
  {{"NaN in the first place", {NAN, 1.0L, 2.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN in the first place, and targets that are all 0", {NAN, 1.0L, 2.0L, 0.0L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN in the last place", {1.0L, 2.0L, NAN, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN in the last place, and targets that are all 0", {1.0L, 2.0L, NAN, 0.0L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a logit of +infinity", {1.0L, INFINITY, 2.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a logit of +infinity, and targets that are all 0", {1.0L, INFINITY, 2.0L, 0.0L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"logits that are all -infinity", {-INFINITY, -INFINITY, -INFINITY, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"logits that are all -infinity, and targets that are all 0", {-INFINITY, -INFINITY, -INFINITY, 0.0L, 0.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a gradient in the place of the targets", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the second target", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 4, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the last target", {1.0L, 2.0L, 3.0L, 0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 5, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a single target just below 1", {1.0L, 2.0L, 3.0L, 0.0L, 0.0L, 0x0.FFFFFp0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 4.076055757210407998782899273951981054814E-1L, LOSS_OK, LOSS_OK, {9.003048731053513407256700998697375006615E-2L, 2.447282376635403141420685117737439633114E-1L, -3.347587249740754482146355217607177133776E-1L}, 8},
  {{"a gradient that ends at the first target", {UNTOUCHED, UNTOUCHED, UNTOUCHED, 0.2L, 0.3L, 0.5L, 1.0L, 2.0L, 3.0L}, 6, 3, 1, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the second target", {UNTOUCHED, UNTOUCHED, UNTOUCHED, 0.2L, 0.3L, 0.5L, 1.0L, 2.0L, 3.0L}, 6, 3, 2, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the second logit", {0.2L, 0.3L, 0.5L, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 3, 0, 4, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the last logit", {0.2L, 0.3L, 0.5L, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 3, 0, 5, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the first logit", {0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED}, 5, 0, 3, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the second logit", {0.2L, 0.3L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED, 1.0L, 2.0L, 3.0L}, 6, 0, 5, 3, 0}, 1.107605964444380304482919904545070451473L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"one class whose logit is NaN, and a target of 1", {NAN, UNTOUCHED, UNTOUCHED, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 1, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"one class whose logit is +infinity, and a target of one half", {INFINITY, UNTOUCHED, UNTOUCHED, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 1, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target of 1 and one above it", {1.0L, 2.0L, 3.0L, 0.0L, 1.0L, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, NAN, LOSS_NO_PROBABILITY, LOSS_NO_PROBABILITY, {0.0L, 0.0L, 0.0L}, 0},
  {{"a target of 1, and a small one behind it", {1.0L, 2.0L, 3.0L, 0.0L, 1.0L, 0.5L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 6, 3, 0}, 1.611408946666570456724379856817605677209L, LOSS_OK, LOSS_OK, {0.1350458597555706869970331522267376968019L, -0.6329072934178035212905605724888558042010L, 0.4978614336622328342935274202621181073992L}, 8},
};

/**
 * Call the loss for double alone, and the function that gives its gradient.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param struct softmax_answer *answer
 *   What they gave.
 */
static void call_double_loss(const struct softmax_call *call, struct softmax_answer *answer) {
  double room[SOFTMAX_ROOM_SIZE];
  for (size_t i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    room[i] = (double)call->room[i];
  }
  const double *logits = (call->logit_place == MISSING) ? NULL : &room[call->logit_place];
  const double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  double loss = 7;
  answer->status = loss_softmax_cross_entropy_distribution(logits, targets, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_softmax_cross_entropy_distribution_with_gradient(logits, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the loss for float alone, and the function that gives its gradient.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param struct softmax_answer *answer
 *   What they gave.
 */
static void call_float_loss(const struct softmax_call *call, struct softmax_answer *answer) {
  float room[SOFTMAX_ROOM_SIZE];
  for (size_t i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    room[i] = (float)call->room[i];
  }
  const float *logits = (call->logit_place == MISSING) ? NULL : &room[call->logit_place];
  const float *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  float *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  float loss = 7;
  answer->status = loss_softmax_cross_entropy_distributionf(logits, targets, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_softmax_cross_entropy_distribution_with_gradientf(logits, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the loss for long double alone, and the function that gives its gradient.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param struct softmax_answer *answer
 *   What they gave.
 */
static void call_long_double_loss(const struct softmax_call *call, struct softmax_answer *answer) {
  long double room[SOFTMAX_ROOM_SIZE];
  for (size_t i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    room[i] = call->room[i];
  }
  const long double *logits = (call->logit_place == MISSING) ? NULL : &room[call->logit_place];
  const long double *targets = (call->target_place == MISSING) ? NULL : &room[call->target_place];
  long double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  long double loss = 7;
  answer->status = loss_softmax_cross_entropy_distributionl(logits, targets, call->count, &loss);
  answer->loss = loss;
  loss = 7;
  answer->gradient_status = loss_softmax_cross_entropy_distribution_with_gradientl(logits, targets, gradient, call->count, &loss);
  answer->loss_beside_gradient = loss;
  for (size_t i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    answer->room[i] = room[i];
  }
}

/**
 * How many classes the check of a long vector has.
 */
#define MANY_CLASSES 1048576

/**
 * Check a million classes for float. A sum that is kept in a float loses many digits there.
 *
 * @return int
 *   The number of failures.
 */
static int check_many_classes(void) {
  static float logits[MANY_CLASSES];
  static float gradient[MANY_CLASSES];
  static float targets[MANY_CLASSES];
  for (size_t i = 0; i < MANY_CLASSES; i++) {
    logits[i] = (float)(i % 4) / 8.0F;
    targets[i] = 0.1F;
  }
  float loss = 0.0F;
  enum loss_status status = loss_softmax_cross_entropy_distribution_with_gradientf(logits, targets, gradient, MANY_CLASSES, &loss);

  // Each expected value was calculated with 1,300 digits. Four times the epsilon passes.
  int failure_count = unit_test_valuef("loss_softmax_cross_entropy_distributionf() of a million classes", loss, 1454656.76F, 1454656.76F * 4 * FLT_EPSILON);
  failure_count += unit_test_report("loss_softmax_cross_entropy_distribution_with_gradientf() of a million classes", status == LOSS_OK, "works");
  return failure_count + unit_test_valuef("loss_softmax_cross_entropy_distribution_with_gradientf() of a million classes, at the first one", gradient[0], -0.0179009793F, 0.0179009793F * 4 * FLT_EPSILON);
}

/**
 * Leave out the place for the loss: each function refuses the call, and writes no gradient.
 *
 * @return int
 *   The number of failures.
 */
static int check_missing_place(void) {
  const double logits[] = {1, 2};
  const double targets[] = {0.5, 0.5};
  double gradient[] = {7, 7};
  const float logitsf[] = {1, 2};
  const float targetsf[] = {0.5F, 0.5F};
  float gradientf[] = {7, 7};
  const long double logitsl[] = {1, 2};
  const long double targetsl[] = {0.5L, 0.5L};
  long double gradientl[] = {7, 7};
  enum loss_status status = loss_softmax_cross_entropy_distribution(logits, targets, 2, NULL);
  enum loss_status statusf = loss_softmax_cross_entropy_distributionf(logitsf, targetsf, 2, NULL);
  enum loss_status statusl = loss_softmax_cross_entropy_distributionl(logitsl, targetsl, 2, NULL);
  bool is_refused = (status == LOSS_BAD_ARGUMENT && statusf == LOSS_BAD_ARGUMENT && statusl == LOSS_BAD_ARGUMENT);
  int failure_count = unit_test_report("loss_softmax_cross_entropy_distribution() without a place for the loss", is_refused, "is refused in each precision");
  status = loss_softmax_cross_entropy_distribution_with_gradient(logits, targets, gradient, 2, NULL);
  statusf = loss_softmax_cross_entropy_distribution_with_gradientf(logitsf, targetsf, gradientf, 2, NULL);
  statusl = loss_softmax_cross_entropy_distribution_with_gradientl(logitsl, targetsl, gradientl, 2, NULL);
  is_refused = (status == LOSS_BAD_ARGUMENT && statusf == LOSS_BAD_ARGUMENT && statusl == LOSS_BAD_ARGUMENT);
  bool is_untouched = unit_test_is_same_number(gradient[0], 7) && unit_test_is_same_numberf(gradientf[0], 7) && unit_test_is_same_numberl(gradientl[0], 7);
  return failure_count + unit_test_report("loss_softmax_cross_entropy_distribution_with_gradient() without a place for the loss", is_refused && is_untouched, "is refused in each precision");
}

/** {@inheritdoc} */
int run_softmax_cross_entropy_distribution_unit_tests(void) {
  double long_epsilon = unit_test_long_double_epsilon();

  // Where a long double keeps no more digits than a double, it has no larger numbers either.
  long double long_largest = (long_epsilon == DBL_EPSILON) ? (long double)DBL_MAX : LDBL_MAX;
  const struct softmax_loss losses[] = {
    {"loss_softmax_cross_entropy_distribution()", "loss_softmax_cross_entropy_distribution_with_gradient()", call_double_loss, DBL_EPSILON, 1e-4, 1e-9, DBL_MAX},
    {"loss_softmax_cross_entropy_distributionf()", "loss_softmax_cross_entropy_distribution_with_gradientf()", call_float_loss, (double)FLT_EPSILON, 1e-2, 1e-4, (long double)FLT_MAX},
    {"loss_softmax_cross_entropy_distributionl()", "loss_softmax_cross_entropy_distribution_with_gradientl()", call_long_double_loss, long_epsilon, 1e-4, 1e-9, long_largest},
  };
  int failure_count = check_many_classes();
  failure_count += check_missing_place();
  for (size_t i = 0; i < sizeof(losses) / sizeof(losses[0]); i++) {
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
      failure_count += check_softmax_case(&losses[i], &cases[k]);
    }
    failure_count += check_softmax_slopes(&losses[i], &cases[0].call);
    failure_count += check_largest_logits(&losses[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
