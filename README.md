# libloss

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libloss/actions/workflows/unit-tests.yml) |

A C library with the loss functions of neural networks and their derivatives: the quadratic loss,
binary cross-entropy and softmax cross-entropy. Both cross-entropies follow
[section 6.2.2](https://www.deeplearningbook.org/contents/mlp.html) of the book Deep Learning. The
library is one header.

## Features

- **Every loss has its derivative,** which is what training needs.
- **Three precisions:** each function comes for `double`, for `float` with the suffix `f`, and for
  `long double` with the suffix `l`.
- **Finite for large scores:** both cross-entropies are computed from the logits, not from
  probabilities. So a loss is only infinite when it doesn't fit into its type.
- **All digits for a sure prediction:** a loss or a gradient that is close to 0 isn't rounded to 0.
  Only the gradient against a row of probabilities is a difference, which can be 0 there. For one
  right class, `loss_softmax_cross_entropy_derivative()` has all digits.
- **Nothing to link:** no library file, no global state, no allocation.

## Standards and papers

All of it comes from one book: Ian Goodfellow, Yoshua Bengio and Aaron Courville,
[Deep Learning](https://www.deeplearningbook.org) (MIT Press, 2016).

| Place in the book | What the library takes from it | Where |
|---|---|---|
| [section 6.2.2.2](https://www.deeplearningbook.org/contents/mlp.html), equations 6.24 to 6.26 | the cross-entropy of a sigmoid, computed from the logit | `loss_binary_cross_entropy()` |
| [section 6.2.2.3](https://www.deeplearningbook.org/contents/mlp.html), equation 6.30 | the logarithm of a softmax; the loss is the same with the other sign | `loss_softmax_cross_entropy()`, `loss_softmax_cross_entropy_distribution()` |
| the same, equation 6.33 | the largest logit is subtracted first, so that large logits stay finite | the same two |
| [section 5.1.4](https://www.deeplearningbook.org/contents/ml.html), equation 5.4 | the squared error | `loss_quadratic()` |

What is different:

- **More than one right answer:** the book's cross-entropies are for a label, which is 0 or 1, or
  one class. `loss_binary_cross_entropy()` also takes a probability between 0 and 1, and
  `loss_softmax_cross_entropy_distribution()` one for each class.
- **One prediction at a time:** the book's equation 5.4 is the mean over many. `loss_quadratic()`
  gives one term of it, times 1/2, so that its derivative is the plain difference.

## Requirements

You need a C compiler, such as `gcc` or `clang`, and the math library that comes with it. These
libraries come first, because `loss.h` includes the headers of both:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.9.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.9.0) or later | small questions about numbers and arrays, such as whether each target is a probability, header only |
| [libactivation](https://github.com/adrian-tech-enthusiast/libactivation#installation) | [3.1.0](https://github.com/adrian-tech-enthusiast/libactivation/releases/tag/v3.1.0) or later | sigmoid and softmax for the derivatives, header only |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The library is one header, `loss.h`: each function is `static inline`, so there is nothing to link.
The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libloss/releases). These commands install
version 2.2.1:

```bash
VERSION=v2.2.1
sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libloss/$VERSION/include/loss.h -o /usr/local/include/loss.h
```

## Usage

### Example

The quadratic loss of one prediction, and the loss of a classifier with three classes:

```c
#include <stdio.h>
#include <loss.h>

int main(void) {
  // The prediction is 0.9, and the right answer 1.
  double quadratic_loss = loss_quadratic(0.9, 1.0);
  printf("quadratic loss: %f\n", quadratic_loss);

  // The scores of three classes; the right one is class 2.
  const double logits[] = {1.0, 2.0, 3.0};
  double gradient[3];
  double class_loss = loss_softmax_cross_entropy(logits, 3, 2);
  printf("cross-entropy:  %f\n", class_loss);
  if (loss_softmax_cross_entropy_derivative(logits, 3, 2, gradient) == NULL) {
    return 1;
  }
  printf("its gradient:   %f %f %f\n", gradient[0], gradient[1], gradient[2]);
  return 0;
}
```

It prints:

```text
quadratic loss: 0.005000
cross-entropy:  0.407606
its gradient:   0.090031 0.244728 -0.334759
```

### Compiling

Save an example as `my_program.c`, and compile it:

```bash
gcc -o my_program my_program.c -lm
```

## API

Each function is described in [`include/loss.h`](include/loss.h). The ones for `double`:

| Function | What it does |
|---|---|
| `loss_quadratic(prediction, target)` | the quadratic loss of one value |
| `loss_binary_cross_entropy(logit, target)` | binary cross-entropy, from the logit |
| `loss_softmax_cross_entropy(logits, count, target_class)` | softmax cross-entropy, for the class with the number `target_class` |
| `loss_softmax_cross_entropy_distribution(logits, targets, count)` | the same against a row of class probabilities. Each is in [0, 1], and they need not add up to 1. |

Each has its derivative under the same name with `_derivative` behind it, and the suffix of the
precision comes last: `loss_quadratic_derivativef()`. The two for softmax write the gradient into an
`output` array, which is their last parameter.

The prediction comes before the right answer in each function. The functions whose names
begin with `loss_internal_` are steps of others, and can change in each version.

## How it is built

The library is one header, so a program installs it by copying one file. It has four parts, in this
order, and in each one the loss comes first and its derivative behind it:

| Part | Its functions | What it takes from libactivation | What it takes from libnum |
|---|---|---|---|
| quadratic loss | `loss_quadratic()` | nothing | nothing |
| binary cross-entropy | `loss_binary_cross_entropy()` | the sigmoid for the derivative | whether the target is a probability, and `num_weigh()`, where a weight of 0 gives 0 also for an infinity |
| softmax cross-entropy against one class | `loss_softmax_cross_entropy()` | softmax for the derivative | the largest logit |
| softmax cross-entropy against a probability for each class | `loss_softmax_cross_entropy_distribution()` | softmax for the derivative | the largest logit, whether the targets are probabilities, their sum, `num_weigh()`, and whether two arrays overlap |

The last part also calls a step of the one before it,
`loss_internal_exponential_sum_without_largest()`.

This is the way of `loss_softmax_cross_entropy()`:

1. It refuses missing logits, a count below 1, and a class that isn't there.
2. It finds the largest logit. When that isn't a finite number, there is no loss, and the answer is
   NaN.
3. It adds up the exponential of each logit less the largest one. So no exponential is above 1,
   however large the logits are. The one of the largest logit itself is 1, and it is left out.
4. The loss is `log1p()` of this sum, which adds the 1 without losing the digits of a small sum, and
   how far the logit of the target lies below the largest one.

Each function stands there three times, once for each precision. So a change in one of them belongs
into the two others too.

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
