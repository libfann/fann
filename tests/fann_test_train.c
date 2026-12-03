/* Tests for training a network. Training is not available in fixed point builds. */

#include "fann_test.h"

static fann_type xor_input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
static fann_type xor_output[] = {0.0, 1.0, 1.0, 0.0};

/* Train the network on the XOR data and destroy it. */
static void assert_train_on_xor(struct fann *ann, unsigned int max_epochs) {
  struct fann_train_data *data = fann_create_train_array(4, 2, xor_input, 1, xor_output);

  assert_non_null(data);
  fann_train_on_data(ann, data, max_epochs, 0, 0.001f);

  assert_true(fann_get_MSE(ann) < 0.001);
  assert_true(fann_test_data(ann, data) < 0.001);

  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_train_on_data_xor(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  assert_train_on_xor(ann, 100);
}

static void test_train_on_data_xor_sin(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, FANN_SIN);
  fann_set_activation_steepness_hidden(ann, 1.0);
  assert_train_on_xor(ann, 100);
}

static void test_train_on_data_xor_cos(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, FANN_COS);
  fann_set_activation_steepness_hidden(ann, 1.0);
  assert_train_on_xor(ann, 100);
}

static void test_train_incremental_xor(void **state) {
  fann_type input[][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}};
  fann_type output[][1] = {{0.0}, {1.0}, {1.0}, {0.0}};
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  for (unsigned int i = 0; i < 100000; i++) {
    for (unsigned int j = 0; j < 4; j++) fann_train(ann, input[j], output[j]);
  }

  assert_true(fann_get_MSE(ann) < 0.01);
  fann_destroy(ann);
}

/*
 * Train a network with hidden neurons of the given activation function on the XOR data by gradient
 * descent. The initial weights follow a fixed pattern instead of being random, so the result does
 * not depend on the random number generator of the platform.
 */
static void assert_train_on_xor_from_fixed_weights(enum fann_activationfunc_enum hidden_function) {
  fann_type weights[33];
  struct fann *ann = fann_create_standard(3, 2, 8, 1);

  assert_non_null(ann);
  assert_int_equal(33, fann_get_total_connections(ann));
  for (int i = 0; i < 33; i++) weights[i] = (fann_type)((i * 7 % 11 - 5) / 5.0);
  fann_set_weights(ann, weights);

  fann_set_activation_function_hidden(ann, hidden_function);
  fann_set_activation_steepness_hidden(ann, 1.0);
  fann_set_training_algorithm(ann, FANN_TRAIN_INCREMENTAL);
  fann_set_learning_rate(ann, 0.1f);
  assert_train_on_xor(ann, 5000);
}

static void test_train_on_data_xor_relu(void **state) {
  (void)state;
  assert_train_on_xor_from_fixed_weights(FANN_LINEAR_PIECE_RECT);
}

static void test_train_on_data_xor_leaky_relu(void **state) {
  (void)state;
  assert_train_on_xor_from_fixed_weights(FANN_LINEAR_PIECE_RECT_LEAKY);
}

/* Neurons of a network with one input, one hidden and one output neuron. */
#define INPUT_NEURON 0
#define INPUT_BIAS_NEURON 1
#define HIDDEN_NEURON 2
#define HIDDEN_BIAS_NEURON 3
#define OUTPUT_NEURON 4

static fann_type get_weight(struct fann *ann, unsigned int from_neuron, unsigned int to_neuron) {
  struct fann_connection connections[4];

  assert_int_equal(4, fann_get_total_connections(ann));
  fann_get_connection_array(ann, connections);
  for (unsigned int i = 0; i < 4; i++) {
    if (connections[i].from_neuron == from_neuron && connections[i].to_neuron == to_neuron)
      return connections[i].weight;
  }
  fail_msg("no connection from neuron %u to neuron %u", from_neuron, to_neuron);
  return 0;
}

/*
 * Do one step of gradient descent on a network that has one input, one hidden neuron with the
 * given activation function and weights, and a linear output neuron. The input is 1 and the
 * desired output is 1 above the actual output. Then check the output that the network had and
 * the weights that it ends up with, in the order hidden, hidden bias, output and output bias.
 */
static void assert_train_hidden_neuron(enum fann_activationfunc_enum hidden_function,
                                       fann_type hidden_weight, fann_type hidden_bias_weight,
                                       fann_type expected_output,
                                       const fann_type expected_weights[4]) {
  fann_type input[] = {1.0};
  fann_type desired_output[1];
  struct fann *ann = fann_create_standard(3, 1, 1, 1);

  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, hidden_function);
  fann_set_activation_steepness_hidden(ann, 1.0);
  fann_set_activation_function_output(ann, FANN_LINEAR);
  fann_set_activation_steepness_output(ann, 1.0);
  fann_set_train_error_function(ann, FANN_ERRORFUNC_LINEAR);
  fann_set_learning_rate(ann, 0.5f);
  fann_set_learning_momentum(ann, 0.0f);

  fann_set_weight(ann, INPUT_NEURON, HIDDEN_NEURON, hidden_weight);
  fann_set_weight(ann, INPUT_BIAS_NEURON, HIDDEN_NEURON, hidden_bias_weight);
  fann_set_weight(ann, HIDDEN_NEURON, OUTPUT_NEURON, 2.0);
  fann_set_weight(ann, HIDDEN_BIAS_NEURON, OUTPUT_NEURON, 0.25);

  desired_output[0] = fann_run(ann, input)[0] + 1;
  assert_fann_equal(expected_output + 1, desired_output[0]);

  fann_train(ann, input, desired_output);

  assert_fann_equal(expected_weights[0], get_weight(ann, INPUT_NEURON, HIDDEN_NEURON));
  assert_fann_equal(expected_weights[1], get_weight(ann, INPUT_BIAS_NEURON, HIDDEN_NEURON));
  assert_fann_equal(expected_weights[2], get_weight(ann, HIDDEN_NEURON, OUTPUT_NEURON));
  assert_fann_equal(expected_weights[3], get_weight(ann, HIDDEN_BIAS_NEURON, OUTPUT_NEURON));
  fann_destroy(ann);
}

static void test_train_relu_active(void **state) {
  /* the hidden neuron outputs 1.5 and has a derivative of 1 */
  const fann_type expected_weights[] = {2.0, 1.5, 2.75, 0.75};
  (void)state;

  assert_train_hidden_neuron(FANN_LINEAR_PIECE_RECT, 1.0, 0.5, 3.25, expected_weights);
}

static void test_train_relu_inactive(void **state) {
  /* the hidden neuron outputs 0 and has a derivative of 0, so its weights must not change */
  const fann_type expected_weights[] = {-1.0, -0.5, 2.0, 0.75};
  (void)state;

  assert_train_hidden_neuron(FANN_LINEAR_PIECE_RECT, -1.0, -0.5, 0.25, expected_weights);
}

static void test_train_leaky_relu_active(void **state) {
  /* the hidden neuron outputs 1.5 and has a derivative of 1 */
  const fann_type expected_weights[] = {2.0, 1.5, 2.75, 0.75};
  (void)state;

  assert_train_hidden_neuron(FANN_LINEAR_PIECE_RECT_LEAKY, 1.0, 0.5, 3.25, expected_weights);
}

static void test_train_leaky_relu_inactive(void **state) {
  /* the hidden neuron outputs -0.015 and has a derivative of 0.01 */
  const fann_type expected_weights[] = {-0.99, -0.49, 1.9925, 0.75};
  (void)state;

  assert_train_hidden_neuron(FANN_LINEAR_PIECE_RECT_LEAKY, -1.0, -0.5, 0.22, expected_weights);
}

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_train_on_data_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_on_data_xor_sin, fann_test_setup),
      cmocka_unit_test_setup(test_train_on_data_xor_cos, fann_test_setup),
      cmocka_unit_test_setup(test_train_incremental_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_on_data_xor_relu, fann_test_setup),
      cmocka_unit_test_setup(test_train_on_data_xor_leaky_relu, fann_test_setup),
      cmocka_unit_test_setup(test_train_relu_active, fann_test_setup),
      cmocka_unit_test_setup(test_train_relu_inactive, fann_test_setup),
      cmocka_unit_test_setup(test_train_leaky_relu_active, fann_test_setup),
      cmocka_unit_test_setup(test_train_leaky_relu_inactive, fann_test_setup),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
