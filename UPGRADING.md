# Upgrading libloss

What a program has to change for each new major version of libloss, with the newest first.

## From version 2 to version 3

The compiler finds each call that has to change, because the number of its arguments or their types
are others. A loss of an array gives an `enum loss_status` now, and writes the loss through a
pointer.

| Version 2 | Version 3 |
|---|---|
| `loss_quadratic(p, t)` and `loss_quadratic_derivative(p, t)` | `loss_quadratic_with_derivative(p, t, &derivative)` |
| `loss_binary_cross_entropy(logit, t)` and its `_derivative` | `loss_binary_cross_entropy_with_derivative(logit, t, &derivative)` |
| `loss = loss_softmax_cross_entropy(logits, count, target_class)` | `status = loss_softmax_cross_entropy(target_class, logits, count, &loss)` |
| `loss_softmax_cross_entropy_derivative(logits, count, target_class, gradient) == NULL` | `loss_softmax_cross_entropy_with_gradient(target_class, logits, gradient, count, &loss) != LOSS_OK` |
| `loss = loss_softmax_cross_entropy_distribution(logits, targets, count)` | `status = loss_softmax_cross_entropy_distribution(logits, targets, count, &loss)` |
| `loss_softmax_cross_entropy_distribution_derivative(logits, targets, count, gradient) == NULL` | `loss_softmax_cross_entropy_distribution_with_gradient(logits, targets, gradient, count, &loss) != LOSS_OK` |
| a loop over `loss_quadratic()` | `loss_half_squared_error_sum()`, or `loss_mean_squared_error()` when the program divides by the count |
| an `int` as the count or as the class | a `size_t` |
| `loss_quadraticf()`, `loss_quadraticl()` and each other function for `float` or `long double` | the same, with `#include <loss_float.h>` or `#include <loss_long_double.h>` |

When the numbers have no answer, each derivative is NaN. Version 2 left what was there before. A
call with a wrong argument still leaves the gradient as it is.

**One result is better, so its bits are others:** the gradient against a row with a single 1 has all
digits now. For the logits 60, 0 and 1 with the first class right, its first number was 0, and is
-3.3e-26. A program that searched for that 1 itself, to call the function for one class, can leave
the search out, and gets the same bits.

Every other result that is a number has the same bits as before. The library is four headers now.
Install all of them, with version 2 of
[libnum](https://github.com/adrian-tech-enthusiast/libnum) and version 4 of
[libactivation](https://github.com/adrian-tech-enthusiast/libactivation) first.

## From version 1 to version 2

Every function begins with the name of the library now, and the prediction comes first. **In the
first two rows, the arguments change their places.** Both are numbers of one type, so the compiler
can't notice a call that gets only the new name: its derivative then has the wrong sign, and a
training goes away from the right answer.

| Version 1 | Version 2 |
|---|---|
| `iquadratic_loss(y, y_hat)` | `loss_quadratic(prediction, target)`, where `y_hat` is the prediction |
| `ibinary_cross_entropy(y, logit)` | `loss_binary_cross_entropy(logit, target)` |
| `isoftmax_cross_entropy(logits, len, target)` | `loss_softmax_cross_entropy(logits, count, target_class)`, in the same order |
| `isoftmax_cross_entropy_distribution(logits, targets, len)` | `loss_softmax_cross_entropy_distribution(logits, targets, count)`, in the same order |
| `iquadratic_lossf_derivative()`, with the suffix in the middle | `loss_quadratic_derivativef()`, and so on for each `f` and `l` |

Some calls answer otherwise now. The first three rows change what a training sees:

| Call | Version 1 | Version 2 |
|---|---|---|
| a prediction that is sure and right, such as the logits 40 and 0 for the first class | a loss of 0, and 0 as the gradient of this class | 4.2e-18 and -4.2e-18, with all their digits |
| `loss_binary_cross_entropy()` with a target close to 0 or 1 | wrong by more than half of its value in the worst case | right |
| the softmax losses of many classes for `float` | wrong by 0.01 % for a million, and by up to 16 % for 30 million | right |
| `loss_binary_cross_entropy()` with an infinite logit | NaN | 0 when the logit is right, otherwise infinity |
| a gradient for a logit that is NaN or +infinity, or for logits that are all -infinity | an array of NaN | NULL, and nothing is written |
| a gradient that overlaps the targets, or a part of the logits | wrong numbers | NULL, and nothing is written |
| targets that are all 0, with logits that are no numbers | a loss of 0 | NaN |

So look for NULL when you ask for a gradient. All other results can differ in their last digits, so
a training that starts again from the same numbers doesn't end with the same bits.
