/*
 * Tests that compare the weight changes made by one step of gradient descent with slopes of the
 * network output that are measured by changing each weight a little. Training is not available in
 * fixed point builds.
 */

#include "fann_test.h"

#define MAX_CONNECTIONS 64
#define MAX_OUTPUT 2

/* How much a weight is changed to measure a slope, and how exact the result has to be. */
#ifdef FANN_TEST_FLOAT
#define SLOPE_STEP 0.015625
#define SLOPE_EPSILON 2e-3
#else
#define SLOPE_STEP 1e-5
#define SLOPE_EPSILON 1e-7
#endif

#define LEARNING_RATE 0.5

static fann_type input[] = {0.3, -0.6};

/* How far each desired output is from the actual output. */
static const double output_diff[MAX_OUTPUT] = {0.5, -0.25};

/* The library halves the error of output neurons that have a symmetric activation function. */
static double get_error_scale(struct fann *ann, unsigned int output) {
  switch (fann_get_activation_function(ann, fann_get_num_layers(ann) - 1, output)) {
    case FANN_LINEAR_PIECE_SYMMETRIC:
    case FANN_THRESHOLD_SYMMETRIC:
    case FANN_SIGMOID_SYMMETRIC:
    case FANN_SIGMOID_SYMMETRIC_STEPWISE:
    case FANN_ELLIOT_SYMMETRIC:
    case FANN_GAUSSIAN_SYMMETRIC:
    case FANN_SIN_SYMMETRIC:
    case FANN_COS_SYMMETRIC:
      return 0.5;
    default:
      return 1.0;
  }
}

/* Give the network weights that follow a fixed pattern, so they are the same on all platforms. */
static void set_fixed_weights(struct fann *ann) {
  fann_type weights[MAX_CONNECTIONS];
  unsigned int num_connections = fann_get_total_connections(ann);

  assert_true(num_connections <= MAX_CONNECTIONS);
  for (unsigned int i = 0; i < num_connections; i++) {
    weights[i] = (fann_type)(((int)(i * 7 % 11) - 5) / 5.0 + 0.03);
  }
  fann_set_weights(ann, weights);
}

/*
 * Train the network once with the given algorithm on a single input and check the change of every
 * weight. The network is destroyed at the end.
 */
static void assert_gradient(struct fann *ann, enum fann_train_enum algorithm) {
  fann_type weights[MAX_CONNECTIONS], trained[MAX_CONNECTIONS], desired_output[MAX_OUTPUT];
  double slopes[MAX_CONNECTIONS];
  fann_type *output;
  unsigned int num_connections, num_output;

  assert_non_null(ann);
  num_connections = fann_get_total_connections(ann);
  num_output = fann_get_num_output(ann);
  assert_int_equal(2, fann_get_num_input(ann));
  assert_true(num_output <= MAX_OUTPUT);

  set_fixed_weights(ann);
  fann_get_weights(ann, weights);

  /* measure how the error changes with each weight */
  for (unsigned int i = 0; i < num_connections; i++) {
    const fann_type weight = weights[i];
    const fann_type weight_above = (fann_type)(weight + SLOPE_STEP);
    const fann_type weight_below = (fann_type)(weight - SLOPE_STEP);
    double output_above[MAX_OUTPUT];

    weights[i] = weight_above;
    fann_set_weights(ann, weights);
    output = fann_run(ann, input);
    for (unsigned int j = 0; j < num_output; j++) output_above[j] = output[j];

    weights[i] = weight_below;
    fann_set_weights(ann, weights);
    output = fann_run(ann, input);

    slopes[i] = 0;
    for (unsigned int j = 0; j < num_output; j++) {
      slopes[i] += get_error_scale(ann, j) * output_diff[j] * (output_above[j] - output[j]) /
                   ((double)weight_above - (double)weight_below);
    }
    weights[i] = weight;
  }

  fann_set_weights(ann, weights);
  output = fann_run(ann, input);
  for (unsigned int i = 0; i < num_output; i++) {
    desired_output[i] = (fann_type)(output[i] + output_diff[i]);
  }

  fann_set_training_algorithm(ann, algorithm);
  fann_set_train_error_function(ann, FANN_ERRORFUNC_LINEAR);
  fann_set_learning_rate(ann, (float)LEARNING_RATE);
  fann_set_learning_momentum(ann, 0.0f);
  if (algorithm == FANN_TRAIN_INCREMENTAL) {
    fann_train(ann, input, desired_output);
  } else {
    struct fann_train_data *data = fann_create_train_array(1, 2, input, num_output, desired_output);

    assert_non_null(data);
    fann_train_epoch(ann, data);
    fann_destroy_train(data);
  }

  fann_get_weights(ann, trained);
  for (unsigned int i = 0; i < num_connections; i++) {
    const double expected = LEARNING_RATE * slopes[i];
    const double actual = (double)trained[i] - (double)weights[i];

    if (!(fabs(expected - actual) <= SLOPE_EPSILON)) {
      fail_msg("weight %u of %u changed by %.9g, expected %.9g", i, num_connections, actual,
               expected);
    }
  }
  fann_destroy(ann);
}

/* Check the gradient of networks that use the activation function in hidden and output neurons. */
static void assert_gradient_of_function(enum fann_activationfunc_enum function) {
  struct fann *ann = fann_create_standard(3, 2, 3, 2);

  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, function);
  fann_set_activation_steepness_hidden(ann, 0.75);
  fann_set_activation_function_output(ann, FANN_LINEAR);
  fann_set_activation_steepness_output(ann, 0.5);
  assert_gradient(ann, FANN_TRAIN_INCREMENTAL);

  ann = fann_create_standard(3, 2, 3, 2);
  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, FANN_SIGMOID_SYMMETRIC);
  fann_set_activation_steepness_hidden(ann, 0.5);
  fann_set_activation_function_output(ann, function);
  fann_set_activation_steepness_output(ann, 0.75);
  assert_gradient(ann, FANN_TRAIN_INCREMENTAL);
}

/*
 * The functions that are left out can not be checked this way: the threshold functions can not be
 * trained, the stepwise functions are trained with the derivative of the function that they
 * approximate, and the piecewise linear functions are trained as if they were not limited.
 */
#define GRADIENT_TEST(name, function)              \
  static void test_gradient_##name(void **state) { \
    (void)state;                                   \
    assert_gradient_of_function(function);         \
  }

GRADIENT_TEST(linear, FANN_LINEAR)
GRADIENT_TEST(sigmoid, FANN_SIGMOID)
GRADIENT_TEST(sigmoid_symmetric, FANN_SIGMOID_SYMMETRIC)
GRADIENT_TEST(gaussian, FANN_GAUSSIAN)
GRADIENT_TEST(gaussian_symmetric, FANN_GAUSSIAN_SYMMETRIC)
GRADIENT_TEST(elliot, FANN_ELLIOT)
GRADIENT_TEST(elliot_symmetric, FANN_ELLIOT_SYMMETRIC)
GRADIENT_TEST(sin_symmetric, FANN_SIN_SYMMETRIC)
GRADIENT_TEST(cos_symmetric, FANN_COS_SYMMETRIC)
GRADIENT_TEST(sin, FANN_SIN)
GRADIENT_TEST(cos, FANN_COS)
GRADIENT_TEST(relu, FANN_LINEAR_PIECE_RECT)
GRADIENT_TEST(leaky_relu, FANN_LINEAR_PIECE_RECT_LEAKY)

/* Networks of different structure, the default activation functions are stepwise. */
static struct fann *set_sigmoid(struct fann *ann) {
  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, FANN_SIGMOID_SYMMETRIC);
  fann_set_activation_function_output(ann, FANN_SIGMOID);
  return ann;
}

static struct fann *create_deep(void) { return set_sigmoid(fann_create_standard(4, 2, 3, 3, 2)); }

static struct fann *create_shortcut(void) {
  return set_sigmoid(fann_create_shortcut(4, 2, 3, 3, 2));
}

static struct fann *create_sparse(void) {
  return set_sigmoid(fann_create_sparse(0.5f, 4, 2, 4, 4, 2));
}

static void test_gradient_incremental(void **state) {
  (void)state;
  assert_gradient(create_deep(), FANN_TRAIN_INCREMENTAL);
}

static void test_gradient_batch(void **state) {
  (void)state;
  assert_gradient(create_deep(), FANN_TRAIN_BATCH);
}

static void test_gradient_shortcut_incremental(void **state) {
  (void)state;
  assert_gradient(create_shortcut(), FANN_TRAIN_INCREMENTAL);
}

static void test_gradient_shortcut_batch(void **state) {
  (void)state;
  assert_gradient(create_shortcut(), FANN_TRAIN_BATCH);
}

static void test_gradient_sparse_incremental(void **state) {
  (void)state;
  assert_gradient(create_sparse(), FANN_TRAIN_INCREMENTAL);
}

static void test_gradient_sparse_batch(void **state) {
  (void)state;
  assert_gradient(create_sparse(), FANN_TRAIN_BATCH);
}

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_gradient_linear, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_sigmoid, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_sigmoid_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_gaussian, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_gaussian_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_elliot, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_elliot_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_sin_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_cos_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_sin, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_cos, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_relu, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_leaky_relu, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_incremental, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_batch, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_shortcut_incremental, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_shortcut_batch, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_sparse_incremental, fann_test_setup),
      cmocka_unit_test_setup(test_gradient_sparse_batch, fann_test_setup),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
