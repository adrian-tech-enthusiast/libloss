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
 * @file softmax_cross_entropy_unit_tests.c
 * @brief The tests of the softmax cross-entropy against one class.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <test.h>
#include <test_float.h>
#include <test_long_double.h>
#include "../include/loss.h"
#include "../include/loss_float.h"
#include "../include/loss_long_double.h"
#include "array_case.h"
#include "softmax_cross_entropy_unit_tests.h"

/**
 * A number that no result has. It stands in each place that a call mustn't write to.
 */
#define UNTOUCHED 9.0L

/**
 * The calls, with what is right for them. In most of them, the room has the logits first, then
 * three numbers that nothing reads, and then the gradient.
 */
static const struct array_case cases[] = {
  {{"the target as the largest class, in the last place", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, 0.4076059644443803044829199045450704514729L, LOSS_OK, LOSS_OK, {0.09003057317038045799802210148449179786793L, 0.2447284710547976524729596183407627971993L, -0.3347590442251781104709817198252545950672L}, 8},
  {{"the target as the smallest class", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, 2.407605964444380304482919904545070451473L, LOSS_OK, LOSS_OK, {-0.9099694268296195420019778985155082021321L, 0.2447284710547976524729596183407627971993L, 0.6652409557748218895290182801747454049328L}, 8},
  {{"the target between the two others", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 1}, 1.407605964444380304482919904545070451473L, LOSS_OK, LOSS_OK, {0.09003057317038045799802210148449179786793L, -0.7552715289452023475270403816592372028007L, 0.6652409557748218895290182801747454049328L}, 8},
  {{"the target as the largest class, in the first place", {2.0L, 1.0L, 0.1L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, 0.4170300162778334826077878649511097074005L, LOSS_OK, LOSS_OK, {-0.3409988611140320930859860242386571880282L, 0.2424329707047139215241720315321889500653L, 0.09856589040931817156181399270646823796294L}, 8},
  {{"three equal logits", {5.0L, 5.0L, 5.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 1}, 1.098612288668109691395245236922525704647L, LOSS_OK, LOSS_OK, {0.3333333333333333333333333333333333333333L, -0.6666666666666666666666666666666666666667L, 0.3333333333333333333333333333333333333333L}, 8},
  {{"logits that are too large for the exponential", {800.0L, 800.0L, 801.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, 0.5514447139320510890554705471741321990711L, LOSS_OK, LOSS_OK, {0.2119415576170854450708405381807498237937L, 0.2119415576170854450708405381807498237937L, -0.4238831152341708901416810763614996475874L}, 8},
  {{"equal logits that are too large for the exponential", {1000.0L, 1000.0L, 1000.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, 1.098612288668109691395245236922525704647L, LOSS_OK, LOSS_OK, {-0.6666666666666666666666666666666666666667L, 0.3333333333333333333333333333333333333333L, 0.3333333333333333333333333333333333333333L}, 8},
  {{"equal logits that are too small for the exponential", {-1000.0L, -1000.0L, -1000.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 1}, 1.098612288668109691395245236922525704647L, LOSS_OK, LOSS_OK, {0.3333333333333333333333333333333333333333L, -0.6666666666666666666666666666666666666667L, 0.3333333333333333333333333333333333333333L}, 8},
  {{"one class", {0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 1, 0}, 0.0L, LOSS_OK, LOSS_OK, {0.0L, 0.0L, 0.0L}, 0},
  {{"two logits that are far apart", {1000.0L, -1000.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 2, 1}, 2000.0L, LOSS_OK, LOSS_OK, {1.0L, -1.0L, 0.0L}, 8},
  {{"a class with a logit of -infinity", {-INFINITY, 1.0L, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, 0.3132616875182228340489954949678556419153L, LOSS_OK, LOSS_OK, {0.0L, 0.2689414213699951207488407581781637256349L, -0.2689414213699951207488407581781637256349L}, 8},
  {{"the target has a logit of -infinity", {1.0L, -INFINITY, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 1}, INFINITY, LOSS_OK, LOSS_OK, {0.2689414213699951207488407581781637256349L, -1.0L, 0.7310585786300048792511592418218362743651L}, 8},
  {{"three logits that are far apart, and the target at the smallest one", {-20000.0L, 0.0L, 20000.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, 40000.0L, LOSS_OK, LOSS_OK, {-1.0L, 0.0L, 1.0L}, 8},
  {{"the gradient in the place of the logits", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 0, 3, 2}, 0.4076059644443803044829199045450704514729L, LOSS_OK, LOSS_OK, {0.09003057317038045799802210148449179786793L, 0.2447284710547976524729596183407627971993L, -0.3347590442251781104709817198252545950672L}, 8},
  {{"no logits", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, MISSING, MISSING, 6, 3, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"no place for the gradient", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, MISSING, 3, 2}, 0.4076059644443803044829199045450704514729L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a count of 0", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 0, 0}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"the largest class that a size_t can name", {UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 1, MISSING, 6, 3, SIZE_MAX}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"a class behind the last one", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 3}, NAN, LOSS_BAD_ARGUMENT, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 0},
  {{"a sure and right prediction, in the first place", {20.0L, 0.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 2, 0}, 2.061153620314380703238982798877915235603e-09L, LOSS_OK, LOSS_OK, {-2.061153618190203581430862129474592690752e-09L, 2.061153618190203581430862129474592690752e-09L, 0.0L}, 8},
  {{"a very sure and right prediction, in the last place", {0.0L, 1.0L, 60.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, 3.255917484964052639743197815871419590071e-26L, LOSS_OK, LOSS_OK, {8.756510762696520338488732515634401041162e-27L, 2.380266408694400605894324511302986141481e-26L, -3.255917484964052639743197762866426245597e-26L}, 8},
  {{"a sure and right prediction between two others", {0.0L, 40.0L, 10.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 1}, 9.358047804265265898521830563376773046812e-14L, LOSS_OK, LOSS_OK, {4.248354255291191432307130076927865045425e-18L, -9.358047804264828033228296007213649141033e-14L, 9.357622968839298914085065294205956354528e-14L}, 8},
  {{"two logits that are the largest, and the target is the first of them", {50.0L, 50.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, 0.6931471805599453094174942657413447412724L, LOSS_OK, LOSS_OK, {-0.5000000000000000000001310721415840865984L, 0.4999999999999999999998689278584159134016L, 2.621442831681731968585215455164194282064e-22L}, 8},
  {{"NaN in the first place, and the target in the first", {NAN, 1.0L, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN in the first place, and the target in the last", {NAN, 1.0L, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN in the last place, and the target in the first", {1.0L, 2.0L, NAN, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"NaN in the last place, and the target in the last", {1.0L, 2.0L, NAN, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a logit of +infinity, and the target in the first", {1.0L, INFINITY, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a logit of +infinity, and the target in the last", {1.0L, INFINITY, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"logits that are all -infinity, and the target in the first", {-INFINITY, -INFINITY, -INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"logits that are all -infinity, and the target in the last", {-INFINITY, -INFINITY, -INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 3, 2}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"a gradient that begins at the second logit", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 1, 3, 2}, 0.4076059644443803044829199045450704514729L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that begins at the last logit", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 2, 3, 2}, 0.4076059644443803044829199045450704514729L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the first logit", {UNTOUCHED, UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 2, MISSING, 0, 3, 2}, 0.4076059644443803044829199045450704514729L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"a gradient that ends at the second logit", {UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 1, MISSING, 0, 3, 2}, 0.4076059644443803044829199045450704514729L, LOSS_OK, LOSS_BAD_ARGUMENT, {0.0L, 0.0L, 0.0L}, 8},
  {{"one class whose logit is NaN", {NAN, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 1, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"one class whose logit is +infinity", {INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 1, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
  {{"one class whose logit is -infinity", {-INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 6, 1, 0}, NAN, LOSS_NOT_FINITE, LOSS_NOT_FINITE, {0.0L, 0.0L, 0.0L}, 0},
};

/**
 * Call the loss for double alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_double_loss(const struct array_call *call, struct array_answer *answer) {
  double room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = (double)call->room[i];
  }
  const double *logits = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  double loss = 7;
  answer->status = loss_softmax_cross_entropy(call->target_class, logits, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_softmax_cross_entropy_with_gradient(call->target_class, logits, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the loss for float alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_float_loss(const struct array_call *call, struct array_answer *answer) {
  float room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = (float)call->room[i];
  }
  const float *logits = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  float *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  float loss = 7;
  answer->status = loss_softmax_cross_entropyf(call->target_class, logits, call->count, &loss);
  answer->loss = (long double)loss;
  loss = 7;
  answer->gradient_status = loss_softmax_cross_entropy_with_gradientf(call->target_class, logits, gradient, call->count, &loss);
  answer->loss_beside_gradient = (long double)loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    answer->room[i] = (long double)room[i];
  }
}

/**
 * Call the loss for long double alone, and the function that gives its gradient.
 *
 * @param const struct array_call *call
 *   The call.
 * @param struct array_answer *answer
 *   What they gave.
 */
static void call_long_double_loss(const struct array_call *call, struct array_answer *answer) {
  long double room[ARRAY_ROOM_SIZE];
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
    room[i] = call->room[i];
  }
  const long double *logits = (call->prediction_place == MISSING) ? NULL : &room[call->prediction_place];
  long double *gradient = (call->gradient_place == MISSING) ? NULL : &room[call->gradient_place];
  long double loss = 7;
  answer->status = loss_softmax_cross_entropyl(call->target_class, logits, call->count, &loss);
  answer->loss = loss;
  loss = 7;
  answer->gradient_status = loss_softmax_cross_entropy_with_gradientl(call->target_class, logits, gradient, call->count, &loss);
  answer->loss_beside_gradient = loss;
  for (size_t i = 0; i < ARRAY_ROOM_SIZE; i++) {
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
 * @return size_t
 *   The number of failures.
 */
static size_t check_many_classes(void) {
  struct unit_test_tolerance tolerance = unit_test_within_part(4 * (double)FLT_EPSILON);
  static float logits[MANY_CLASSES];
  static float gradient[MANY_CLASSES];
  for (size_t i = 0; i < MANY_CLASSES; i++) {
    logits[i] = (float)(i % 4) / 8.0F;
  }
  float loss = 0.0F;
  enum loss_status status = loss_softmax_cross_entropy_with_gradientf(0, logits, gradient, MANY_CLASSES, &loss);

  // Each expected value was calculated with 1,300 digits. Four times the epsilon passes.
  size_t failure_count = unit_test_close_valuef("loss_softmax_cross_entropyf() of a million classes", tolerance, loss, 14.0601877F);
  failure_count += unit_test_report("loss_softmax_cross_entropy_with_gradientf() of a million classes", "works", status == LOSS_OK);
  return failure_count + unit_test_close_valuef("loss_softmax_cross_entropy_with_gradientf() of a million classes, at the first one", tolerance, gradient[0], -0.999999217F);
}

/**
 * Check a million classes for float, with a target whose probability is above one half. The
 * gradient there is the sum of the others, which loses many digits in a float.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_likely_class_of_many(void) {
  struct unit_test_tolerance tolerance = unit_test_within_part(4 * (double)FLT_EPSILON);
  static float logits[MANY_CLASSES];
  static float gradient[MANY_CLASSES];
  size_t target_class = MANY_CLASSES / 2;
  logits[target_class] = 15.0F;
  float loss = 0.0F;
  enum loss_status status = loss_softmax_cross_entropy_with_gradientf(target_class, logits, gradient, MANY_CLASSES, &loss);

  // Each expected value was calculated with 1,300 digits. Four times the epsilon passes.
  size_t failure_count = unit_test_close_valuef("loss_softmax_cross_entropyf() of a million classes, a likely one", tolerance, loss, 0.278208484F);
  failure_count += unit_test_report("loss_softmax_cross_entropy_with_gradientf() of a million classes, a likely one", "works", status == LOSS_OK);
  failure_count += unit_test_close_valuef("loss_softmax_cross_entropy_with_gradientf() of a million classes, at the likely one", tolerance, gradient[target_class], -0.242861046F);
  return failure_count + unit_test_close_valuef("loss_softmax_cross_entropy_with_gradientf() of a million classes, beside the likely one", tolerance, gradient[0], 2.31610563e-7F);
}

/**
 * Check the gradient of a single class: it is 0, and not -0. The table can't show it, because
 * there, both are the same number.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_single_class(void) {
  double gradient = 1;
  float gradientf = 1;
  long double gradientl = 1;
  double loss = 1;
  float lossf = 1;
  long double lossl = 1;
  enum loss_status status = loss_softmax_cross_entropy_with_gradient(0, &gradient, &gradient, 1, &loss);
  enum loss_status statusf = loss_softmax_cross_entropy_with_gradientf(0, &gradientf, &gradientf, 1, &lossf);
  enum loss_status statusl = loss_softmax_cross_entropy_with_gradientl(0, &gradientl, &gradientl, 1, &lossl);
  bool has_answer = (status == LOSS_OK && statusf == LOSS_OK && statusl == LOSS_OK);
  bool has_sign = signbit(gradient) || signbit(gradientf) || signbit(gradientl);
  return unit_test_report("the gradient of a single class", "is 0 in each precision, and not -0", has_answer && !has_sign);
}

/**
 * Leave out the place for the loss: each function refuses the call, and writes no gradient.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_missing_place(void) {
  const double logits[] = {1, 2};
  double gradient[] = {7, 7};
  const float logitsf[] = {1, 2};
  float gradientf[] = {7, 7};
  const long double logitsl[] = {1, 2};
  long double gradientl[] = {7, 7};
  enum loss_status status = loss_softmax_cross_entropy(0, logits, 2, NULL);
  enum loss_status statusf = loss_softmax_cross_entropyf(0, logitsf, 2, NULL);
  enum loss_status statusl = loss_softmax_cross_entropyl(0, logitsl, 2, NULL);
  bool is_refused = (status == LOSS_BAD_ARGUMENT && statusf == LOSS_BAD_ARGUMENT && statusl == LOSS_BAD_ARGUMENT);
  size_t failure_count = unit_test_report("loss_softmax_cross_entropy() without a place for the loss", "is refused in each precision", is_refused);
  status = loss_softmax_cross_entropy_with_gradient(0, logits, gradient, 2, NULL);
  statusf = loss_softmax_cross_entropy_with_gradientf(0, logitsf, gradientf, 2, NULL);
  statusl = loss_softmax_cross_entropy_with_gradientl(0, logitsl, gradientl, 2, NULL);
  is_refused = (status == LOSS_BAD_ARGUMENT && statusf == LOSS_BAD_ARGUMENT && statusl == LOSS_BAD_ARGUMENT);
  bool is_untouched = unit_test_is_same_number(gradient[0], 7) && unit_test_is_same_numberf(gradientf[0], 7) && unit_test_is_same_numberl(gradientl[0], 7);
  return failure_count + unit_test_report("loss_softmax_cross_entropy_with_gradient() without a place for the loss", "is refused in each precision", is_refused && is_untouched);
}

/** {@inheritdoc} */
size_t run_softmax_cross_entropy_unit_tests(void) {
  double long_epsilon = unit_test_long_double_epsilon();

  // Where a long double keeps no more digits than a double, it has no larger numbers either.
  long double long_largest = (long_epsilon == DBL_EPSILON) ? (long double)DBL_MAX : LDBL_MAX;
  const struct array_loss losses[] = {
    {"loss_softmax_cross_entropy()", "loss_softmax_cross_entropy_with_gradient()", call_double_loss, DBL_EPSILON, 2e-3, 1e-11, DBL_MAX},
    {"loss_softmax_cross_entropyf()", "loss_softmax_cross_entropy_with_gradientf()", call_float_loss, (double)FLT_EPSILON, 0.05, 1e-4, (long double)FLT_MAX},
    {"loss_softmax_cross_entropyl()", "loss_softmax_cross_entropy_with_gradientl()", call_long_double_loss, long_epsilon, 2e-3, 1e-11, long_largest},
  };
  size_t failure_count = check_many_classes();
  failure_count += check_missing_place();
  failure_count += check_likely_class_of_many();
  failure_count += check_single_class();
  for (size_t i = 0; i < sizeof(losses) / sizeof(losses[0]); i++) {
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
      failure_count += check_array_case(&losses[i], &cases[k]);
    }
    failure_count += check_array_slopes(&losses[i], &cases[0].call);
    failure_count += check_largest_logits(&losses[i]);
  }
  return failure_count;
}
