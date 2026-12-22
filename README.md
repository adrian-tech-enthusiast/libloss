## Lib Loss: A C Library for Neural Network Loss Functions.

`Lib Loss` is a high-performance C library designed to provide developers and researchers with a comprehensive collection of essential loss functions. These functions are crucial for the training, evaluation, and experimentation of neural networks across various applications. Whether you're developing deep learning models or conducting academic research, Lib Loss offers efficient and accurate tools to implement loss functions.

## Key Features

- **Comprehensive Loss Functions**: Includes a broad range of loss functions such as Mean Squared Error, Cross-Entropy Loss, Hinge Loss, and many others.
- **Optimized for Performance**: Engineered for maximum computational efficiency with highly optimized C code.
- **Extensive Unit Testing**: Each loss function is accompanied by robust unit tests covering a variety of input scenarios to ensure reliability and correctness.
- **Easy Integration**: Simple design for easy integration into existing projects or for use in new neural network developments.
- **Cross-Platform Compatibility**: Works across multiple operating systems, offering flexibility in development environments.
- **Extensibility**: Framework designed to be easily extendible for adding custom loss functions.
- **Open Source**: Actively maintained and welcoming community contributions.

## Target Audience

`Lib Loss` is suited for computer science students, AI researchers, and professional developers involved in machine learning projects that necessitate efficient and effective implementation of loss functions in C.

### Prerequisites

Ensure you have a C compiler installed on your system, such as `gcc` or `clang`.

## Getting Started

To start using `Lib Loss`, clone the repository, include it in your project and refer to the documentation for
guidance on how to implement each function within your neural networks.

## Installation

`Lib Loss` is a header-only library: every function is defined inline in the public header
`loss.h`. There is no library binary to download, link or load, so installing `Lib Loss`
means copying that header into one of the C compiler's search paths.

The cross-entropy derivatives call the activation functions of `Lib Activation`, a header-only
library like this one, so building against `loss.h` needs its `activation.h` as well. `Lib Loss`
pins `Lib Activation` v1.2.0, and the
[v1.2.0 release](https://github.com/adrian-tech-enthusiast/libactivation/releases/tag/v1.2.0)
attaches the header: install it into the compiler's search path the same way as `loss.h`. In this
repository, `.github/deps.txt` pins it, and the build fetches it for the tests and the CI jobs.

First, confirm the latest version available in
their [releases page](https://github.com/adrian-tech-enthusiast/libloss/releases). At the time of this writing,
the most current stable version is `1.2.0`.

1. Copy the library header file(`loss.h`) to where it can be included in one of the C compiler's search path.
   Typical locations are `/usr/include` and `/usr/local/include`; releases attach the header, and the repository
   at the tag holds it at `include/loss.h`. For the version named above:

    ```bash
    sudo curl -L "https://raw.githubusercontent.com/adrian-tech-enthusiast/libloss/v1.2.0/include/loss.h" -o /usr/local/include/loss.h;
    ```

   This allows the library header file to be included in your C project as follows:

    ```c
    #include <stdio.h>  /* standard input/output functions */
    #include <loss.h> /* C Loss Library functions */
    ```
   Without this `#include`, the compiler would complain about missing declarations for functions provided by the C
   Loss Library.

2. Finally, in order to compile your code with the library, compile your C project as usual; the header-only
   library needs no link flag:

    ```bash
    gcc -o tester tester.c
    ```

## Example Usage

This section provides basic examples of how to integrate `Lib Loss` functions into your neural network projects.
Here we demonstrate the usage of the popular loss function: Mean Squared Error.

#### Including the Library

First, ensure that the `Lib Loss` library is correctly included in your C source files:

```c
#include <loss.h> /* C Loss Library functions */
```

#### Example 1: Using the Mean Squared Error Loss Function

The Mean Squared Error function is commonly used in neural networks for binary classification. Here's how you can use it:

```c
#include <stdio.h>
#include <loss.h> /* C Loss Library functions */

int main() {
    double y_true = 1.0;
    double y_pred = 0.9;
    double output;

    output = iquadratic_loss(y_true, y_pred);
    printf("Mean Square Error / Quadratic Loss Function: %f\n", output);

    return 0;
}
```

#### Compiling the Code

To compile your program, you might use a command like this, depending on your setup:

```bash
gcc -o my_neural_network my_neural_network.c
```

Replace `my_neural_network.c` with the name of your source file. The header-only library
needs no link flag.

#### Additional Tips

- Always test loss functions with different inputs to understand their behavior.
- Refer to the `Lib Loss` documentation for more advanced usage, including other available loss functions
  and performance considerations.

## Available Loss Functions

Every loss function comes in three precisions: `double` (no suffix), `float` (`f` suffix) and `long double` (`l` suffix),
and every loss has its derivative under the `_derivative` suffix.

- **Quadratic loss**: `iquadratic_loss(y, y_hat)` and `iquadratic_loss_derivative(y, y_hat)`.
- **Binary cross-entropy**: `ibinary_cross_entropy(y, logit)` and `ibinary_cross_entropy_derivative(y, logit)`,
  computed from the logit, so they stay finite for large logits.
- **Softmax cross-entropy**: `isoftmax_cross_entropy(logits, len, target)` and
  `isoftmax_cross_entropy_derivative(logits, len, target, output)`, computed from the logits, so they stay
  finite for large logits; the derivative writes the gradient into `output`.
- **Softmax cross-entropy against a target distribution**: `isoftmax_cross_entropy_distribution(logits, targets, len)` and
  `isoftmax_cross_entropy_distribution_derivative(logits, targets, len, output)`, the general form of the loss: the targets are
  a row of class probabilities, one per class, each in [0, 1], and they need not sum to 1; a one-hot row gives the class
  form's result; computed from the logits, so they stay finite for large logits; the derivative writes the gradient into
  `output`.

Each function has known-answer tests in `tests/`; `.github/build.sh` builds the library and runs them.

## Contributions

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any
contributions you make are greatly appreciated.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This library is licensed under the `GNU General Public License v3.0` License. See the LICENSE file for details.

## Contact

For any inquiries, please reach out to Mr. Adrián Morelos via email at adrian.tech.enthusiast@gmail.com.
