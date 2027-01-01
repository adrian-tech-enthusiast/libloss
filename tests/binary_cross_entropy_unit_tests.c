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
 * @file binary_cross_entropy_unit_tests.c
 * @brief The tests of the binary cross-entropy.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
 */

#include <math.h>
#include <stddef.h>
#include <test.h>
#include <test_float.h>
#include <test_long_double.h>
#include "../include/loss.h"
#include "../include/loss_float.h"
#include "../include/loss_long_double.h"
#include "number_case.h"
#include "binary_cross_entropy_unit_tests.h"

/**
 * The loss with its derivative, in the three precisions.
 */
static const struct number_loss binary_cross_entropy = {"loss_binary_cross_entropy", loss_binary_cross_entropy, loss_binary_cross_entropyf, loss_binary_cross_entropyl, loss_binary_cross_entropy_with_derivative, loss_binary_cross_entropy_with_derivativef, loss_binary_cross_entropy_with_derivativel};

/**
 * Logits and targets, with the loss and its derivative. Both are NaN for a target that is no
 * probability.
 */
static const struct number_case cases[] = {
  {0.0L, 1.0L, 0.6931471805599453094172321214581765680755L, -0.5L, 4},
  {0.0L, 0.0L, 0.6931471805599453094172321214581765680755L, 0.5L, 4},
  {0.0L, 0.5L, 0.6931471805599453094172321214581765680755L, 0.0L, 4},
  {1.0L, 0.0L, 1.313261687518222834048995494967855641915L, 0.7310585786300048792511592418218362743651L, 4},
  {-1.0L, 0.0L, 0.3132616875182228340489954949678556419153L, 0.2689414213699951207488407581781637256349L, 4},
  {-1.0L, 1.0L, 1.313261687518222834048995494967855641915L, -0.7310585786300048792511592418218362743651L, 4},
  {2.0L, 1.0L, 0.1269280110429724964437268063583044314343L, -0.1192029220221175559402708586976032047936L, 4},
  {2.0L, 0.0L, 2.126928011042972496443726806358304431434L, 0.8807970779778824440597291413023967952064L, 4},
  {-2.0L, 1.0L, 2.126928011042972496443726806358304431434L, -0.8807970779778824440597291413023967952064L, 4},
  {-2.0L, 0.0L, 0.1269280110429724964437268063583044314343L, 0.1192029220221175559402708586976032047936L, 4},
  {1.0L, 0.25L, 1.063261687518222834048995494967855641915L, 0.4810585786300048792511592418218362743651L, 4},
  {-3.0L, 0.75L, 2.298587351573742058758925919854689997942L, -0.7025741268224332191211518482282477986138L, 4},
  {0.1L, 0.7L, 0.6743966600735708948300991083156580419055L, -0.1750208125210600139008068173958578401786L, 8},
  {1000.0L, 0.0L, 1000.0L, 1.0L, 4},
  {-1000.0L, 1.0L, 1000.0L, -1.0L, 4},
  {12000.0L, 1.0L, 0.0L, 0.0L, 0},
  {-12000.0L, 0.0L, 0.0L, 0.0L, 0},
  {0.0L, -0.5L, NAN, NAN, 0},
  {0.0L, 1.5L, NAN, NAN, 0},
  {1.0L, NAN, NAN, NAN, 0},
  {NAN, 0.0L, NAN, NAN, 0},
  {NAN, 1.0L, NAN, NAN, 0},
  {1000.0L, 1.0L, 5.075958897549456765291809479574336919306e-435L, -5.075958897549456765291809479574336919306e-435L, 4},
  {-1000.0L, 0.0L, 5.075958897549456765291809479574336919306e-435L, 5.075958897549456765291809479574336919306e-435L, 4},
  {20.0L, 1.0L, 2.061153620314380703238982798877915235603e-09L, -2.061153618190203581430862129474592690752e-09L, 4},
  {-20.0L, 0.0L, 2.061153620314380703238982798877915235603e-09L, 2.061153618190203581430862129474592690752e-09L, 4},
  {40.0L, 1.0L, 4.248354255291588986304977843631582181878e-18L, -4.248354255291588977280720904404506371435e-18L, 4},
  {-40.0L, 0.0L, 4.248354255291588986304977843631582181878e-18L, 4.248354255291588977280720904404506371435e-18L, 4},
  {80.0L, 1.0L, 1.804851387845415172312128357350027404884e-35L, -1.804851387845415172312128357350027388596e-35L, 8},
  {-80.0L, 0.0L, 1.804851387845415172312128357350027404884e-35L, 1.804851387845415172312128357350027388596e-35L, 8},
  {500.0L, 1.0L, 7.124576406741285531549157377122755246928e-218L, -7.124576406741285531549157377122755246928e-218L, 4},
  {-500.0L, 0.0L, 7.124576406741285531549157377122755246928e-218L, 7.124576406741285531549157377122755246928e-218L, 4},
  {10.0L, 1.0L, 0.00004539889921686464676948782930710559678150L, -0.00004539786870243439450477623276348945509369L, 4},
  {22.1L, 0.9990234375L, 0.02158203150240151065266776045018429723920L, 0.0009765622475984893791855008370101441503048L, 8},
  {-22.1L, 0.0009765625L, 0.02158203150240151065266776045018429723920L, -0.0009765622475984893791855008370101441503048L, 8},
  {INFINITY, 1.0L, 0.0L, 0.0L, 0},
  {-INFINITY, 0.0L, 0.0L, 0.0L, 0},
  {INFINITY, 0.0L, INFINITY, 1.0L, 0},
  {-INFINITY, 1.0L, INFINITY, -1.0L, 0},
  {INFINITY, 0.5L, INFINITY, 0.5L, 0},
  {-INFINITY, 0.5L, INFINITY, -0.5L, 0},
};

/**
 * Check the loss and its derivative where a number has only a few digits left. The table can't
 * show it: a part of such a result is less than the distance to the next number.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_small_results(void) {
  struct unit_test_tolerance tolerance_1 = unit_test_within(0x1p-1073);
  struct unit_test_tolerance tolerance_2 = unit_test_within(0x1p-148F);
  double derivative = 0.0;
  double loss = loss_binary_cross_entropy_with_derivative(740.0, 1.0, &derivative);
  float derivativef = 0.0F;
  float lossf = loss_binary_cross_entropy_with_derivativef(-90.0F, 0.0F, &derivativef);

  // exp(-|logit|) is all of the derivative there, because 1 + exp(-|logit|) is rounded to 1.
  long double derivativel = 0.0L;
  long double lossl = loss_binary_cross_entropy_with_derivativel(11390.0L, 1.0L, &derivativel);
  long double expected = 0.0L - expl(-11390.0L);

  // The distance between two numbers there is 0x1p-1074, and 0x1p-149 for a float.
  size_t failure_count = unit_test_close_value("loss_binary_cross_entropy(740, 1)", tolerance_1, loss, 4.188739880048049e-322);
  failure_count += unit_test_close_value("the derivative of loss_binary_cross_entropy(740, 1)", tolerance_1, derivative, -4.188739880048049e-322);
  failure_count += unit_test_close_valuef("loss_binary_cross_entropyf(-90, 0)", tolerance_2, lossf, 8.194012623990515e-40F);
  failure_count += unit_test_close_valuef("the derivative of loss_binary_cross_entropyf(-90, 0)", tolerance_2, derivativef, 8.194012623990515e-40F);
  failure_count += unit_test_valuel("loss_binary_cross_entropyl(11390, 1)", lossl, 0.0L - expected);
  return failure_count + unit_test_valuel("the derivative of loss_binary_cross_entropyl(11390, 1)", derivativel, expected);
}

/** {@inheritdoc} */
size_t run_binary_cross_entropy_unit_tests(void) {
  size_t failure_count = check_small_results();
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failure_count += check_number_case(&binary_cross_entropy, &cases[i]);
  }
  failure_count += check_number_slope(&binary_cross_entropy, 0.5, 1.0);
  failure_count += check_number_slope(&binary_cross_entropy, -0.5, 0.0);
  failure_count += check_number_slope(&binary_cross_entropy, 2.0, 0.5);
  return failure_count;
}
