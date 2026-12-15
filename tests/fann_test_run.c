/* Tests for the output that a network calculates. */

#include "fann_test.h"

#define MAX_NEURONS 32
#define MAX_LAYERS 4
#define MAX_CONNECTIONS 256

/* The fixed point library works with 8 decimal bits and approximates the sigmoid functions. */
#ifdef FIXEDFANN
#define EXACT_EPSILON 0.02
#else
#define EXACT_EPSILON FANN_TEST_EPSILON
#endif
#define STEPWISE_EPSILON 0.07

static double clamp(double value, double min, double max) {
  return value < min ? min : value > max ? max : value;
}

static double expected_linear(double sum) { return sum; }
static double expected_threshold(double sum) { return sum < 0 ? 0 : 1; }
static double expected_threshold_symmetric(double sum) { return sum < 0 ? -1 : 1; }
static double expected_sigmoid(double sum) { return 1 / (1 + exp(-2 * sum)); }
static double expected_sigmoid_symmetric(double sum) { return tanh(sum); }
static double expected_linear_piece(double sum) { return clamp(sum, 0, 1); }
static double expected_linear_piece_symmetric(double sum) { return clamp(sum, -1, 1); }
static double expected_relu(double sum) { return sum < 0 ? 0 : sum; }
static double expected_leaky_relu(double sum) { return sum < 0 ? 0.01 * sum : sum; }
#ifndef FIXEDFANN
static double expected_gaussian(double sum) { return exp(-sum * sum); }
static double expected_gaussian_symmetric(double sum) { return 2 * exp(-sum * sum) - 1; }
static double expected_gaussian_stepwise(double sum) {
  /* this function has never been implemented */
  (void)sum;
  return 0;
}
static double expected_elliot(double sum) { return sum / 2 / (1 + fabs(sum)) + 0.5; }
static double expected_elliot_symmetric(double sum) { return sum / (1 + fabs(sum)); }
static double expected_sin_symmetric(double sum) { return sin(sum); }
static double expected_cos_symmetric(double sum) { return cos(sum); }
static double expected_sin(double sum) { return sin(sum) / 2 + 0.5; }
static double expected_cos(double sum) { return cos(sum) / 2 + 0.5; }
#endif

/* A network of one input and one output neuron, with a weight of 3 and a bias weight of -0.25. */
static struct fann *create_neuron(enum fann_activationfunc_enum function) {
  fann_type weights[] = {FANN_NUM(3.0), FANN_NUM(-0.25)};
  struct fann *ann = fann_create_standard(2, 1, 1);

  assert_non_null(ann);
  assert_int_equal(2, fann_get_total_connections(ann));
  fann_set_weights(ann, weights);
  fann_set_activation_function_output(ann, function);
  fann_set_activation_steepness_output(ann, FANN_NUM(0.5));
  return ann;
}

/* Check the output of a neuron for inputs that give sums between -1.625 and 1.375. */
static void assert_activation(enum fann_activationfunc_enum function, double (*expected)(double),
                              double epsilon) {
  const double inputs[] = {-1.0, -0.5, 0.0, 0.125, 0.25, 0.5, 1.0};
  struct fann *ann = create_neuron(function);

  for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); i++) {
    fann_type input[] = {FANN_NUM(inputs[i])};
    const double sum = 0.5 * (3.0 * inputs[i] - 0.25);
    const double output = (double)fann_run(ann, input)[0] / FANN_TEST_ONE;

    if (!(fabs(expected(sum) - output) <= epsilon)) {
      fail_msg("the output for the input %g is %.17g, expected %.17g", inputs[i], output,
               expected(sum));
    }
  }
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno((struct fann_error *)ann));
  fann_destroy(ann);
}

#define ACTIVATION_TEST(name, function, epsilon)           \
  static void test_activation_##name(void **state) {       \
    (void)state;                                           \
    assert_activation(function, expected_##name, epsilon); \
  }

ACTIVATION_TEST(linear, FANN_LINEAR, EXACT_EPSILON)
ACTIVATION_TEST(threshold, FANN_THRESHOLD, EXACT_EPSILON)
ACTIVATION_TEST(threshold_symmetric, FANN_THRESHOLD_SYMMETRIC, EXACT_EPSILON)
ACTIVATION_TEST(linear_piece, FANN_LINEAR_PIECE, EXACT_EPSILON)
ACTIVATION_TEST(linear_piece_symmetric, FANN_LINEAR_PIECE_SYMMETRIC, EXACT_EPSILON)
ACTIVATION_TEST(relu, FANN_LINEAR_PIECE_RECT, EXACT_EPSILON)
ACTIVATION_TEST(leaky_relu, FANN_LINEAR_PIECE_RECT_LEAKY, EXACT_EPSILON)

static void test_activation_sigmoid_stepwise(void **state) {
  (void)state;
  assert_activation(FANN_SIGMOID_STEPWISE, expected_sigmoid, STEPWISE_EPSILON);
}

static void test_activation_sigmoid_symmetric_stepwise(void **state) {
  (void)state;
  assert_activation(FANN_SIGMOID_SYMMETRIC_STEPWISE, expected_sigmoid_symmetric, STEPWISE_EPSILON);
}

#ifdef FIXEDFANN

/* The fixed point library uses the stepwise functions for these. */
ACTIVATION_TEST(sigmoid, FANN_SIGMOID, STEPWISE_EPSILON)
ACTIVATION_TEST(sigmoid_symmetric, FANN_SIGMOID_SYMMETRIC, STEPWISE_EPSILON)

static void test_activation_not_available(void **state) {
  const enum fann_activationfunc_enum functions[] = {
      FANN_GAUSSIAN,
      FANN_GAUSSIAN_SYMMETRIC,
      FANN_GAUSSIAN_STEPWISE,
      FANN_ELLIOT,
      FANN_ELLIOT_SYMMETRIC,
      FANN_SIN_SYMMETRIC,
      FANN_COS_SYMMETRIC,
      FANN_SIN,
      FANN_COS,
  };
  fann_type input[] = {FANN_NUM(0.5)};
  (void)state;

  for (size_t i = 0; i < sizeof(functions) / sizeof(functions[0]); i++) {
    struct fann *ann = create_neuron(functions[i]);

    fann_set_error_log((struct fann_error *)ann, NULL);
    fann_run(ann, input);
    assert_int_equal(FANN_E_CANT_USE_ACTIVATION, fann_get_errno((struct fann_error *)ann));
    fann_destroy(ann);
  }
}

#else

ACTIVATION_TEST(sigmoid, FANN_SIGMOID, EXACT_EPSILON)
ACTIVATION_TEST(sigmoid_symmetric, FANN_SIGMOID_SYMMETRIC, EXACT_EPSILON)
ACTIVATION_TEST(gaussian, FANN_GAUSSIAN, EXACT_EPSILON)
ACTIVATION_TEST(gaussian_symmetric, FANN_GAUSSIAN_SYMMETRIC, EXACT_EPSILON)
ACTIVATION_TEST(gaussian_stepwise, FANN_GAUSSIAN_STEPWISE, EXACT_EPSILON)
ACTIVATION_TEST(elliot, FANN_ELLIOT, EXACT_EPSILON)
ACTIVATION_TEST(elliot_symmetric, FANN_ELLIOT_SYMMETRIC, EXACT_EPSILON)
ACTIVATION_TEST(sin_symmetric, FANN_SIN_SYMMETRIC, EXACT_EPSILON)
ACTIVATION_TEST(cos_symmetric, FANN_COS_SYMMETRIC, EXACT_EPSILON)
ACTIVATION_TEST(sin, FANN_SIN, EXACT_EPSILON)
ACTIVATION_TEST(cos, FANN_COS, EXACT_EPSILON)

static void test_activation_of_large_sum(void **state) {
  fann_type input[] = {1000.0};
  struct fann *ann = create_neuron(FANN_SIGMOID);
  (void)state;

  /* the sum is limited, so the functions do not overflow */
  assert_fann_equal(1, fann_run(ann, input)[0]);
  input[0] = -1000.0;
  assert_fann_equal(0, fann_run(ann, input)[0]);

  fann_set_activation_function_output(ann, FANN_LINEAR);
  assert_fann_equal(-300, fann_run(ann, input)[0]);
  fann_destroy(ann);
}

#endif

/*
 * The type and the precision of the calculation that the output of a network is compared with. A
 * fixed point network rounds every product down, which the calculation does as well.
 */
#if defined(FIXEDFANN)
typedef int reference_type;
#define REFERENCE_MULT(ann, x, y) (((x) * (y)) >> fann_get_decimal_point(ann))
#define REFERENCE_EPSILON 0.0
#elif defined(FANN_TEST_FLOAT)
typedef double reference_type;
#define REFERENCE_MULT(ann, x, y) ((double)(x) * (y))
#define REFERENCE_EPSILON 1e-5
#else
typedef double reference_type;
#define REFERENCE_MULT(ann, x, y) ((double)(x) * (y))
#define REFERENCE_EPSILON 1e-12
#endif

/*
 * Compare the output of a network with a calculation that only uses the list of its connections.
 * All neurons are made linear for that. The network is destroyed at the end.
 */
static void assert_run(struct fann *ann) {
  struct fann_connection connections[MAX_CONNECTIONS];
  unsigned int layers[MAX_LAYERS], bias[MAX_LAYERS];
  fann_type input[MAX_NEURONS];
  reference_type values[MAX_NEURONS];
  fann_type *output;
  unsigned int num_layers, num_connections, num_output, neuron = 0;

  assert_non_null(ann);
  num_layers = fann_get_num_layers(ann);
  num_connections = fann_get_total_connections(ann);
  num_output = fann_get_num_output(ann);
  assert_true(num_layers <= MAX_LAYERS);
  assert_true(num_connections <= MAX_CONNECTIONS);
  assert_true(fann_get_total_neurons(ann) <= MAX_NEURONS);

  fann_set_activation_function_hidden(ann, FANN_LINEAR);
  fann_set_activation_function_output(ann, FANN_LINEAR);
  fann_set_activation_steepness_hidden(ann, FANN_NUM(1.0));
  fann_set_activation_steepness_output(ann, FANN_NUM(1.0));
  fann_randomize_weights(ann, FANN_NUM(-1.0), FANN_NUM(1.0));

  fann_get_layer_array(ann, layers);
  fann_get_bias_array(ann, bias);
  fann_get_connection_array(ann, connections);

  /* the neurons of a layer are followed by its bias neuron, which always has the value one */
  for (unsigned int layer = 0; layer < num_layers; layer++) {
    for (unsigned int i = 0; i < layers[layer]; i++, neuron++) {
      if (layer == 0) {
        input[i] = FANN_NUM(i % 2 ? -0.125 * i : 0.125 * (i + 1));
        values[neuron] = input[i];
        continue;
      }
      values[neuron] = 0;
      for (unsigned int j = 0; j < num_connections; j++) {
        if (connections[j].to_neuron == neuron) {
          assert_true(connections[j].from_neuron < neuron);
          values[neuron] +=
              REFERENCE_MULT(ann, connections[j].weight, values[connections[j].from_neuron]);
        }
      }
    }
    for (unsigned int i = 0; i < bias[layer]; i++, neuron++) values[neuron] = FANN_TEST_ONE;
  }
  assert_int_equal(fann_get_total_neurons(ann), neuron);

  output = fann_run(ann, input);
  for (unsigned int i = 0; i < num_output; i++) {
    assert_fann_near(values[neuron - num_output + i], output[i], REFERENCE_EPSILON);
  }
  fann_destroy(ann);
}

static void test_run_standard(void **state) {
  (void)state;
  assert_run(fann_create_standard(3, 5, 6, 3));
  assert_run(fann_create_standard(4, 1, 2, 3, 4));
  assert_run(fann_create_standard(2, 7, 1));
}

static void test_run_shortcut(void **state) {
  (void)state;
  assert_run(fann_create_shortcut(4, 3, 2, 2, 2));
  assert_run(fann_create_shortcut(3, 1, 4, 1));
  assert_run(fann_create_shortcut(2, 6, 2));
}

static void test_run_sparse(void **state) {
  (void)state;
  assert_run(fann_create_sparse(0.5f, 3, 4, 5, 3));
  assert_run(fann_create_sparse(0.3f, 4, 6, 7, 5, 2));
  assert_run(fann_create_sparse(0.8f, 3, 7, 3, 2));
}

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_activation_linear, fann_test_setup),
      cmocka_unit_test_setup(test_activation_threshold, fann_test_setup),
      cmocka_unit_test_setup(test_activation_threshold_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_activation_sigmoid, fann_test_setup),
      cmocka_unit_test_setup(test_activation_sigmoid_stepwise, fann_test_setup),
      cmocka_unit_test_setup(test_activation_sigmoid_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_activation_sigmoid_symmetric_stepwise, fann_test_setup),
      cmocka_unit_test_setup(test_activation_linear_piece, fann_test_setup),
      cmocka_unit_test_setup(test_activation_linear_piece_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_activation_relu, fann_test_setup),
      cmocka_unit_test_setup(test_activation_leaky_relu, fann_test_setup),
#ifdef FIXEDFANN
      cmocka_unit_test_setup(test_activation_not_available, fann_test_setup),
#else
      cmocka_unit_test_setup(test_activation_gaussian, fann_test_setup),
      cmocka_unit_test_setup(test_activation_gaussian_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_activation_gaussian_stepwise, fann_test_setup),
      cmocka_unit_test_setup(test_activation_elliot, fann_test_setup),
      cmocka_unit_test_setup(test_activation_elliot_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_activation_sin_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_activation_cos_symmetric, fann_test_setup),
      cmocka_unit_test_setup(test_activation_sin, fann_test_setup),
      cmocka_unit_test_setup(test_activation_cos, fann_test_setup),
      cmocka_unit_test_setup(test_activation_of_large_sum, fann_test_setup),
#endif
      cmocka_unit_test_setup(test_run_standard, fann_test_setup),
      cmocka_unit_test_setup(test_run_shortcut, fann_test_setup),
      cmocka_unit_test_setup(test_run_sparse, fann_test_setup),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
