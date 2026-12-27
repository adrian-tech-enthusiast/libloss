/**
 * @file binary_cross_entropy_unit_tests.c
 * @brief The tests of the binary cross-entropy.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include "../include/loss.h"
#include "number_case.h"
#include "binary_cross_entropy_unit_tests.h"

/**
 * The loss with its derivative, in the three precisions.
 */
static const struct number_loss binary_cross_entropy = {"loss_binary_cross_entropy", loss_binary_cross_entropy, loss_binary_cross_entropyf, loss_binary_cross_entropyl, loss_binary_cross_entropy_derivative, loss_binary_cross_entropy_derivativef, loss_binary_cross_entropy_derivativel};

/**
 * Logits and targets, with the loss and its derivative. Both are NaN for a target that is no probability.
 */
static const struct number_case cases[] = {
  {0.0L, 1.0L, 0.6931471805599453094172321214581765680755L, -0.5L, 4},
  {0.0L, 0.0L, 0.6931471805599453094172321214581765680755L, 0.5L, 4},
  {0.0L, 0.5L, 0.6931471805599453094172321214581765680755L, 0.0L, 4},
  {1.0L, 0.0L, 1.313261687518222834048995494967855641915L, 0.7310585786300048792511592418218362743651L, 4},
  {-1.0L, 0.0L, 0.3132616875182228340489954949678556419153L, 0.2689414213699951207488407581781637256349L, 4},
  {-1.0L, 1.0L, 1.313261687518222834048995494967855641915L, -0.7310585786300048792511592418218362743651L, 4},
  {2.0L, 1.0L, 0.1269280110429724964437268063583044314343L, -0.1192029220221175559402708586976032047936L, 8},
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
};

/** {@inheritdoc} */
int run_binary_cross_entropy_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failure_count += check_number_case(&binary_cross_entropy, &cases[i]);
  }
  failure_count += check_number_slope(&binary_cross_entropy, 0.5, 1.0);
  failure_count += check_number_slope(&binary_cross_entropy, -0.5, 0.0);
  failure_count += check_number_slope(&binary_cross_entropy, 2.0, 0.5);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
