# libloss

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libloss/actions/workflows/unit-tests.yml) |

A C library with the loss functions of neural networks and their derivatives: the squared error,
binary cross-entropy, softmax cross-entropy and the log loss. Both cross-entropies follow
[section 6.2.2](https://www.deeplearningbook.org/contents/mlp.html) of the book Deep Learning. The
library is headers alone.

## Features

- **One call gives the loss and its derivative,** so the two always belong to the same prediction.
- **Three precisions:** each function comes for `double`, for `float` with the suffix `f`, and for
  `long double` with the suffix `l`. Each precision has a header of its own.
- **Two names for two losses:** the mean of the squared errors and half their sum are other numbers,
  and so are their gradients. Each one has a function of its own.
- **A loss in bits:** the log loss measures a prediction that is given as a probability. The sum
  over several predictions names the first one that had ruled out what happened.
- **Finite for large scores:** both cross-entropies are computed from the logits, not from
  probabilities. So a loss is only infinite when it doesn't fit into its type.
- **A reason for each refusal:** a loss of an array answers with a status, and `loss_status_text()`
  has a sentence for it. The loss is NaN then, so no program goes on with an old one.
- **All digits for a sure prediction:** a loss or a gradient that is close to 0 isn't rounded to 0.
  Only the gradient against a row of probabilities is a difference, which can be 0 there. A row
  with a single 1 has all digits: the library finds it, and calculates it as one right class.
- **Nothing to link:** no library file, no global state, no allocation.
- **Several threads** can use it at the same time: no function keeps a state.

## Standards and papers

Nearly all of it comes from one book: Ian Goodfellow, Yoshua Bengio and Aaron Courville,
[Deep Learning](https://www.deeplearningbook.org) (MIT Press, 2016).

| Place in the book | What the library takes from it | Where |
|---|---|---|
| [section 6.2.2.2](https://www.deeplearningbook.org/contents/mlp.html), equations 6.24 to 6.26 | the cross-entropy of a sigmoid, computed from the logit | `loss_binary_cross_entropy()` |
| [section 6.2.2.3](https://www.deeplearningbook.org/contents/mlp.html), equation 6.30 | the logarithm of a softmax; the loss is the same with the other sign | `loss_softmax_cross_entropy()`, `loss_softmax_cross_entropy_distribution()` |
| the same, equation 6.33 | the largest logit is subtracted first, so that large logits stay finite | the same two |
| [section 5.1.4](https://www.deeplearningbook.org/contents/ml.html), equation 5.4 | the squared error, and the mean over many | `loss_quadratic()`, `loss_mean_squared_error()` |

The log loss is the logarithm of a probability as a measure of a prediction: I. J. Good,
[Rational Decisions](https://doi.org/10.1111/j.2517-6161.1952.tb00104.x) (Journal of the Royal
Statistical Society, Series B, 1952).

What is different:

- **More than one right answer:** the book's cross-entropies are for a label, which is 0 or 1, or
  one class. `loss_binary_cross_entropy()` also takes a probability between 0 and 1, and
  `loss_softmax_cross_entropy_distribution()` one for each class.
- **Half of a square:** the book's equation 5.4 is the mean over many, which is
  `loss_mean_squared_error()`. `loss_quadratic()` gives one term of it, times 1/2, so that its
  derivative is the plain difference. `loss_half_squared_error_sum()` adds these terms up.

## Requirements

You need a C compiler, such as `gcc` or `clang`, and the math library that comes with it. These
libraries come first, because this one includes headers of each:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.2.1](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.2.1) or later | small questions about numbers and arrays, such as whether each target is a probability, header only |
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.3.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.3.0) or later | whether an array can have so many numbers, and whether two places overlap, only its headers |
| [libactivation](https://github.com/adrian-tech-enthusiast/libactivation#installation) | [4.0.1](https://github.com/adrian-tech-enthusiast/libactivation/releases/tag/v4.0.1) or later | sigmoid and softmax for the derivatives, header only |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The library is four headers: each function is `static inline`, so there is nothing to link. The
newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libloss/releases). These commands install
version 3.0.0:

```bash
VERSION=v3.0.0
for header in loss loss_float loss_long_double loss_status_codes; do
  sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libloss/$VERSION/include/$header.h -o /usr/local/include/$header.h
done
```

## Usage

### Example 1: a loss and its derivative

The quadratic loss of one prediction, and the loss of a classifier with three classes:

```c
#include <stdio.h>
#include <loss.h>

int main(void) {
  // The prediction is 0.9, and the right answer 1.
  double derivative;
  double quadratic_loss = loss_quadratic_with_derivative(0.9, 1.0, &derivative);
  printf("quadratic loss: %f\n", quadratic_loss);
  printf("its derivative: %f\n", derivative);

  // The scores of three classes; the right one is class 2.
  const double logits[] = {1.0, 2.0, 3.0};
  double gradient[3];
  double class_loss;
  enum loss_status status = loss_softmax_cross_entropy_with_gradient(2, logits, gradient, 3, &class_loss);
  if (status != LOSS_OK) {
    const char *text = loss_status_text(status);
    fprintf(stderr, "cross-entropy: %s\n", text);
    return 1;
  }
  printf("cross-entropy:  %f\n", class_loss);
  printf("its gradient:   %f %f %f\n", gradient[0], gradient[1], gradient[2]);
  return 0;
}
```

It prints:

```text
quadratic loss: 0.005000
its derivative: -0.100000
cross-entropy:  0.407606
its gradient:   0.090031 0.244728 -0.334759
```

### Example 2: a loss in bits

Three predictions of what happened. The last one was wrong, and quite sure:

```c
#include <stdbool.h>
#include <stdio.h>
#include <loss.h>

int main(void) {
  const double probabilities[] = {0.5, 0.75, 0.125};
  const bool happened[] = {true, true, true};
  double bits;
  size_t refused;
  enum loss_status status = loss_log_loss_bits_sum(probabilities, happened, 3, &bits, &refused);
  if (status != LOSS_OK) {
    const char *text = loss_status_text(status);
    fprintf(stderr, "prediction %zu: %s\n", refused, text);
    return 1;
  }
  printf("three predictions: %f bits\n", bits);

  // A prediction that says 1/2 each time has a loss of 1 bit each time.
  printf("without knowing:   %f bits\n", 3.0);
  return 0;
}
```

It prints:

```text
three predictions: 4.415037 bits
without knowing:   3.000000 bits
```

### Compiling

Save an example as `my_program.c`, and compile it:

```bash
gcc -o my_program my_program.c -lm
```

## API

A program includes `loss.h`, and the two others only when it calculates with these types. Each
header describes its functions:

| Header | What it has |
|---|---|
| [`loss.h`](include/loss.h) | the functions for `double`, with their definitions and sources |
| [`loss_float.h`](include/loss_float.h) | the same for `float`, with the suffix `f` |
| [`loss_long_double.h`](include/loss_long_double.h) | the same for `long double`, with the suffix `l` |
| [`loss_status_codes.h`](include/loss_status_codes.h) | what a loss of an array can answer; the three others include it |

The ones for `double`:

| Function | What it does |
|---|---|
| `double loss_quadratic(double prediction, double target)` | the quadratic loss of one value |
| `double loss_quadratic_with_derivative(double prediction, double target, double *derivative_out)` | the same, and its derivative |
| `enum loss_status loss_half_squared_error_sum(const double *predictions, const double *targets, size_t count, double *loss_out)` | half the sum of the squared errors of an array |
| `enum loss_status loss_half_squared_error_sum_with_gradient(const double *predictions, const double *targets, double *gradient_out, size_t count, double *loss_out)` | the same, and its gradient |
| `enum loss_status loss_mean_squared_error(const double *predictions, const double *targets, size_t count, double *loss_out)` | the mean of the squared errors of an array |
| `enum loss_status loss_mean_squared_error_with_gradient(const double *predictions, const double *targets, double *gradient_out, size_t count, double *loss_out)` | the same, and its gradient |
| `double loss_binary_cross_entropy(double logit, double target)` | binary cross-entropy, from the logit |
| `double loss_binary_cross_entropy_with_derivative(double logit, double target, double *derivative_out)` | the same, and its derivative |
| `enum loss_status loss_softmax_cross_entropy(size_t target_class, const double *logits, size_t count, double *loss_out)` | softmax cross-entropy, for the class with the number `target_class` |
| `enum loss_status loss_softmax_cross_entropy_with_gradient(size_t target_class, const double *logits, double *gradient_out, size_t count, double *loss_out)` | the same, and its gradient |
| `enum loss_status loss_softmax_cross_entropy_distribution(const double *logits, const double *targets, size_t count, double *loss_out)` | softmax cross-entropy against a probability for each class. Each is in [0, 1], and they need not add up to 1. |
| `enum loss_status loss_softmax_cross_entropy_distribution_with_gradient(const double *logits, const double *targets, double *gradient_out, size_t count, double *loss_out)` | the same, and its gradient |
| `double loss_log_loss(bool happened, double probability)` | the log loss of a prediction that is given as a probability |
| `double loss_log_loss_bits(bool happened, double probability)` | the same in bits: a prediction of 1/2 has a loss of 1 |
| `enum loss_status loss_log_loss_bits_sum(const double *probabilities, const bool *happened, size_t count, double *loss_out, size_t *refused_out)` | the sum over several predictions, or the index of the first one without a finite loss |
| `const char* loss_status_text(enum loss_status status)` | the sentence for a status |

The names for the three types. Each function takes and gives numbers of its own type:

| `double` | `float` | `long double` |
|---|---|---|
| `loss_quadratic()` | `loss_quadraticf()` | `loss_quadraticl()` |
| `loss_quadratic_with_derivative()` | `loss_quadratic_with_derivativef()` | `loss_quadratic_with_derivativel()` |
| `loss_half_squared_error_sum()` | `loss_half_squared_error_sumf()` | `loss_half_squared_error_suml()` |
| `loss_half_squared_error_sum_with_gradient()` | `loss_half_squared_error_sum_with_gradientf()` | `loss_half_squared_error_sum_with_gradientl()` |
| `loss_mean_squared_error()` | `loss_mean_squared_errorf()` | `loss_mean_squared_errorl()` |
| `loss_mean_squared_error_with_gradient()` | `loss_mean_squared_error_with_gradientf()` | `loss_mean_squared_error_with_gradientl()` |
| `loss_binary_cross_entropy()` | `loss_binary_cross_entropyf()` | `loss_binary_cross_entropyl()` |
| `loss_binary_cross_entropy_with_derivative()` | `loss_binary_cross_entropy_with_derivativef()` | `loss_binary_cross_entropy_with_derivativel()` |
| `loss_softmax_cross_entropy()` | `loss_softmax_cross_entropyf()` | `loss_softmax_cross_entropyl()` |
| `loss_softmax_cross_entropy_with_gradient()` | `loss_softmax_cross_entropy_with_gradientf()` | `loss_softmax_cross_entropy_with_gradientl()` |
| `loss_softmax_cross_entropy_distribution()` | `loss_softmax_cross_entropy_distributionf()` | `loss_softmax_cross_entropy_distributionl()` |
| `loss_softmax_cross_entropy_distribution_with_gradient()` | `loss_softmax_cross_entropy_distribution_with_gradientf()` | `loss_softmax_cross_entropy_distribution_with_gradientl()` |
| `loss_log_loss()` | `loss_log_lossf()` | `loss_log_lossl()` |
| `loss_log_loss_bits()` | `loss_log_loss_bitsf()` | `loss_log_loss_bitsl()` |
| `loss_log_loss_bits_sum()` | `loss_log_loss_bits_sumf()` | `loss_log_loss_bits_suml()` |

A gradient has the derivative with respect to each number of the array, and may be written over the
predictions. The answer of a function for an array says whether it worked:

| Status | When | What stands in the outputs |
|---|---|---|
| `LOSS_OK` | it worked | the results |
| `LOSS_BAD_ARGUMENT` | a pointer is NULL, the count is 0 or too large for any array, there is no such class, two arrays share a part of their values, or the place for the loss lies in the gradient | NaN for the loss. A gradient stays as it is. |
| `LOSS_NOT_FINITE` | the predictions have no answer: a logit is NaN or +infinity, every logit is -infinity, or the error of a prediction isn't finite | NaN for the loss and for each derivative |
| `LOSS_NO_PROBABILITY` | a number that has to be a probability is outside [0, 1], or NaN | the same |
| `LOSS_RULED_OUT` | a prediction gave the probability 0 to what happened | infinity for the loss |

A function for one number has no status: it gives NaN when there is no answer.

The prediction comes before the right answer in each function, and only the number of a class stands
in front of both. The functions whose names begin with `loss_internal_` are steps of others, and can
change in each version.

## How it is built

Each of the three headers with functions has the same six parts, in this order. In each one,
the loss alone comes first, and the one with its derivative behind it:

| Part | Its functions | What it takes from libactivation | What it takes from libnum and liballocator |
|---|---|---|---|
| quadratic loss | `loss_quadratic()` | nothing | nothing |
| squared errors of an array | `loss_half_squared_error_sum()`, `loss_mean_squared_error()` | nothing | whether an array can have so many numbers, and whether two places overlap |
| binary cross-entropy | `loss_binary_cross_entropy()` | the sigmoid for the derivative | whether the target is a probability, and `num_weigh()`, where a weight of 0 gives 0 also for an infinity |
| softmax cross-entropy against one class | `loss_softmax_cross_entropy()` | softmax for the derivative | the largest logit, and the two questions of the squared errors |
| softmax cross-entropy against a probability for each class | `loss_softmax_cross_entropy_distribution()` | softmax for the derivative | the largest logit, whether the targets are probabilities, their sum, `num_weigh()`, and the two questions of the squared errors |
| log loss | `loss_log_loss()`, `loss_log_loss_bits()`, `loss_log_loss_bits_sum()` | nothing | whether a number is a probability, and whether an array can have so many |

The part with a probability for each class also calls a step of the one before it,
`loss_internal_exponential_sum_without_largest()`. For a row with a single 1, it hands the call over
to `loss_softmax_cross_entropy_with_gradient()`.

This is the way of `loss_softmax_cross_entropy()`:

1. It refuses missing logits, no place for the loss, a class that isn't there, and a count that no
   array can have. With a count of 0, there is no class.
2. It finds the largest logit. When that isn't a finite number, there is no loss, and NaN stands in
   its place.
3. It adds up the exponential of each logit less the largest one. So no exponential is above 1,
   however large the logits are. The one of the largest logit itself is 1, and it is left out.
4. The loss is `log1p()` of this sum, which adds the 1 without losing the digits of a small sum, and
   how far the logit of the target lies below the largest one.

Each function stands in all three, once for each precision. So a change in one of them belongs into
the two others too.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 2.3.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> libloss by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/libloss

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
