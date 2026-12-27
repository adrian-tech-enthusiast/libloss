/**
 * @file softmax_case.c
 * @brief A softmax loss and its derivative, checked in one precision; for the tests of the loss
 * against one class, and of the one against a probability for each class.
 */

#include <math.h>
#include <stdio.h>
#include <test.h>
#include "softmax_case.h"

/**
 * The room for a check's name: the name of a function and of a case.
 */
#define NAME_SIZE 192

/**
 * Tell whether a result is close enough to the right one.
 *
 * @param long double result
 *   The result.
 * @param long double expected
 *   The right one.
 * @param double error
 *   The largest error that passes, as a part of the right one.
 *
 * @return int
 *   1 when it is; otherwise 0.
 */
static int is_close(long double result, long double expected, double error) {
  if (unit_test_is_same_numberl(result, expected)) {
    return 1;
  }
  // For an infinity and for NaN, no comparison below is true.
  long double difference = fabsl(result - expected);
  return isfinite(expected) && difference <= fabsl(expected) * (long double)error;
}

/**
 * Tell whether the right number stands at a place of the room after a call: a number of the
 * gradient, or what stood there before.
 *
 * @param const struct softmax_case *test
 *   The case.
 * @param const struct softmax_answer *answer
 *   What the call gave.
 * @param int place
 *   The place.
 * @param double epsilon
 *   The epsilon of the precision.
 *
 * @return int
 *   1 when it does; otherwise 0.
 */
static int is_right_at(const struct softmax_case *test, const struct softmax_answer *answer, int place, double epsilon) {
  int class_index = place - test->call.output_place;
  if (test->refusal != 0 || class_index < 0 || class_index >= test->call.count) {
    // The number was rounded to the precision before the call.
    return is_close(answer->room[place], test->call.room[place], epsilon);
  }
  return is_close(answer->room[place], test->gradient[class_index], epsilon * test->epsilon_count);
}

/** {@inheritdoc} */
int check_softmax_case(const struct softmax_loss *loss, const struct softmax_case *test) {
  struct softmax_answer answer;
  loss->run(&test->call, &answer);
  double error = loss->epsilon * test->epsilon_count;
  int is_right_loss = is_close(answer.loss, test->loss, error);
  int failure_count = unit_test_report(loss->name, is_right_loss != 0, test->call.name);
  int right_count = 0;
  for (int i = 0; i < SOFTMAX_ROOM_SIZE; i++) {
    right_count += is_right_at(test, &answer, i, loss->epsilon);
  }
  int has_passed = answer.refusal == test->refusal && right_count == SOFTMAX_ROOM_SIZE;
  return failure_count + unit_test_report(loss->derivative_name, has_passed, test->call.name);
}

/**
 * Calculate the slope of a loss between two calls: one with a logit that is a step larger, and one
 * with the same logit a step smaller.
 *
 * @param const struct softmax_loss *loss
 *   The loss.
 * @param const struct softmax_call *call
 *   The call between the two.
 * @param int class_index
 *   The class of the logit.
 *
 * @return double
 *   The slope.
 */
static double slope_at(const struct softmax_loss *loss, const struct softmax_call *call, int class_index) {
  struct softmax_call above = *call;
  struct softmax_call below = *call;
  int place = call->logit_place + class_index;
  above.room[place] += (long double)loss->step;
  below.room[place] -= (long double)loss->step;
  struct softmax_answer answer_above;
  struct softmax_answer answer_below;
  loss->run(&above, &answer_above);
  loss->run(&below, &answer_below);
  long double difference = answer_above.loss - answer_below.loss;
  return (double)difference / (2 * loss->step);
}

/** {@inheritdoc} */
int check_softmax_slopes(const struct softmax_loss *loss, const struct softmax_call *call) {
  struct softmax_answer answer;
  loss->run(call, &answer);
  int failure_count = 0;
  for (int i = 0; i < call->count; i++) {
    double slope = slope_at(loss, call, i);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%s, %s: the slope at class %d", loss->derivative_name, call->name, i);  // The room is enough for each name.
    failure_count += unit_test_value(name, slope, (double)answer.room[call->output_place + i], loss->step / 10);
  }
  return failure_count;
}

/** {@inheritdoc} */
int check_largest_logits(const struct softmax_loss *loss) {
  long double largest = loss->largest;
  const struct softmax_case test = {{"the largest logit and the smallest one", {largest, -largest, 0, 1, 0, 0, 0, 0, 0}, 0, 3, 6, 2, 0}, 0, 0, {0, 0, 0}, 0};
  return check_softmax_case(loss, &test);
}
