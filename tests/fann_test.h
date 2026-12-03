/*
 * Common definitions for the FANN C tests.
 *
 * Every test file is compiled once per library variant. The build defines FANN_TEST_FLOAT or
 * FANN_TEST_FIXED to select floatfann or fixedfann, doublefann is used otherwise.
 */
#ifndef FANN_TEST_H
#define FANN_TEST_H

#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <cmocka.h>

#if defined(FANN_TEST_FIXED)
#include "fixedfann.h"
#elif defined(FANN_TEST_FLOAT)
#include "floatfann.h"
#else
#include "doublefann.h"
#endif

/*
 * FANN_TEST_ONE is the value 1.0 as fann_type (a new fixed point network has 8 fractional bits)
 * and FANN_TEST_EPSILON is the precision that values of that type are compared with.
 */
#if defined(FIXEDFANN)
#define FANN_TEST_ONE 256
#define FANN_TEST_EPSILON 0.0
#elif defined(FANN_TEST_FLOAT)
#define FANN_TEST_ONE 1
#define FANN_TEST_EPSILON 1e-6
#else
#define FANN_TEST_ONE 1
#define FANN_TEST_EPSILON 1e-12
#endif

/* Convert a real number to fann_type. */
#define FANN_NUM(x) ((fann_type)((x)*FANN_TEST_ONE))

/* File that a test can write to, the build makes it unique for each test executable. */
#ifndef FANN_TEST_TMP_FILE
#define FANN_TEST_TMP_FILE "fann_test.tmp"
#endif

/* Assert that two numbers of any arithmetic type differ by no more than epsilon. */
#define assert_fann_near(expected, actual, epsilon)                                             \
  do {                                                                                          \
    const double fann_test_expected_ = (double)(expected);                                      \
    const double fann_test_actual_ = (double)(actual);                                          \
    if (!(fabs(fann_test_expected_ - fann_test_actual_) <= (double)(epsilon))) {                \
      fail_msg("%s is %.17g, expected %.17g", #actual, fann_test_actual_, fann_test_expected_); \
    }                                                                                           \
  } while (0)

/* Assert that two fann_type values are equal. */
#define assert_fann_equal(expected, actual) assert_fann_near(expected, actual, FANN_TEST_EPSILON)

/* Test setup that makes the random numbers used by the library reproducible. */
static inline int fann_test_setup(void **state) {
  (void)state;
  srand(0);
  fann_disable_seed_rand();
  return 0;
}

#endif /* FANN_TEST_H */
