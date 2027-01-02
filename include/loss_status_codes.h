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
 * @file loss_status_codes.h
 * @brief Everything that a loss of an array can answer, and a sentence for each answer.
 */

#ifndef LOSS_STATUS_CODES_H
#define LOSS_STATUS_CODES_H

/**
 * How a call ended.
 */
enum loss_status {

  /**
   * It worked.
   */
  LOSS_OK = 0,

  /**
   * The call is wrong: a pointer is NULL, a count is 0 or too large for any array, such as one that
   * went below 0, there is no such class, or the gradient shares a part of the arrays that it is
   * made of, or the place for the loss. The loss is NaN, and the gradient stays as it is.
   */
  LOSS_BAD_ARGUMENT = 1,

  /**
   * The numbers have no answer: a prediction is NaN or +infinity, or all logits are -infinity. A
   * squared error has none for -infinity either. The loss and the gradient are NaN.
   */
  LOSS_NOT_FINITE = 2,

  /**
   * A probability is outside the range [0, 1], or NaN. The loss and the gradient are NaN.
   */
  LOSS_NO_PROBABILITY = 3,

  /**
   * A prediction gave the probability 0 to what happened. The loss is infinite.
   */
  LOSS_RULED_OUT = 4,
};

/**
 * Give the sentence for a status, for a message of the program.
 *
 * @param enum loss_status status
 *   The status.
 *
 * @return const char*
 *   The sentence, in English and with its point. It stays as long as the program. A number that
 *   is no status has a sentence too, so the answer is never NULL.
 */
static inline const char* loss_status_text(enum loss_status status) {
  switch (status) {
    case LOSS_OK:
      return "It worked.";
    case LOSS_BAD_ARGUMENT:
      return "The call is wrong: a pointer is NULL, a count is 0 or too large for any array, there is no such class, or two places share a part.";
    case LOSS_NOT_FINITE:
      return "The predictions have no answer: one is NaN or infinite.";
    case LOSS_NO_PROBABILITY:
      return "A probability is outside the range from 0 to 1, or NaN.";
    case LOSS_RULED_OUT:
      return "A prediction gave the probability 0 to what happened.";
    default:
      return "This number is no status of libloss.";
  }
}

#endif // LOSS_STATUS_CODES_H
