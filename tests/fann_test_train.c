/* Tests for training a network. Training is not available in fixed point builds. */

#include "fann_test.h"

static fann_type xor_input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
static fann_type xor_output[] = {0.0, 1.0, 1.0, 0.0};

/* The most weights that a network of these tests has. */
#define MAX_WEIGHTS 33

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

/*
 * Give the weights of the network a fixed pattern instead of the random values that it was created
 * with, so the result of training does not depend on the random number generator of the platform.
 */
static void set_fixed_weights(struct fann *ann) {
  fann_type weights[MAX_WEIGHTS];
  const unsigned int num_weights = fann_get_total_connections(ann);

  assert_true(num_weights <= MAX_WEIGHTS);
  for (unsigned int i = 0; i < num_weights; i++) {
    weights[i] = (fann_type)(((int)(i * 7 % 11) - 5) / 5.0);
  }
  fann_set_weights(ann, weights);
}

static void test_train_on_data_xor(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  set_fixed_weights(ann);
  assert_train_on_xor(ann, 100);
}

static void test_train_on_data_xor_sin(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  set_fixed_weights(ann);
  fann_set_activation_function_hidden(ann, FANN_SIN);
  fann_set_activation_steepness_hidden(ann, 1.0);
  assert_train_on_xor(ann, 100);
}

static void test_train_on_data_xor_cos(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  set_fixed_weights(ann);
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
  set_fixed_weights(ann);
  for (unsigned int i = 0; i < 100000; i++) {
    for (unsigned int j = 0; j < 4; j++) fann_train(ann, input[j], output[j]);
  }

  assert_true(fann_get_MSE(ann) < 0.01);
  fann_destroy(ann);
}

/* Create a network for the XOR data that has hidden neurons of the given activation function. */
static struct fann *create_xor_network(enum fann_activationfunc_enum hidden_function) {
  struct fann *ann = fann_create_standard(3, 2, 8, 1);

  assert_non_null(ann);
  set_fixed_weights(ann);
  fann_set_activation_function_hidden(ann, hidden_function);
  fann_set_activation_steepness_hidden(ann, 1.0);
  return ann;
}

/* Train a network with hidden neurons of the given activation function by gradient descent. */
static void assert_train_on_xor_from_fixed_weights(enum fann_activationfunc_enum hidden_function) {
  struct fann *ann = create_xor_network(hidden_function);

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

/* Train a network on the XOR data with the given algorithm, starting from fixed weights. */
static void assert_train_algorithm_on_xor(enum fann_train_enum algorithm, float learning_rate,
                                          unsigned int max_epochs) {
  struct fann *ann = create_xor_network(FANN_SIGMOID_SYMMETRIC);

  fann_set_training_algorithm(ann, algorithm);
  assert_int_equal(algorithm, fann_get_training_algorithm(ann));
  fann_set_learning_rate(ann, learning_rate);
  assert_train_on_xor(ann, max_epochs);
}

static void test_train_batch_xor(void **state) {
  (void)state;
  assert_train_algorithm_on_xor(FANN_TRAIN_BATCH, 0.7f, 10000);
}

static void test_train_rprop_xor(void **state) {
  (void)state;
  assert_train_algorithm_on_xor(FANN_TRAIN_RPROP, 0.7f, 500);
}

static void test_train_quickprop_xor(void **state) {
  (void)state;
  assert_train_algorithm_on_xor(FANN_TRAIN_QUICKPROP, 0.7f, 500);
}

static void test_train_sarprop_xor(void **state) {
  (void)state;
  assert_train_algorithm_on_xor(FANN_TRAIN_SARPROP, 0.7f, 5000);
}

static void test_train_adam_xor(void **state) {
  (void)state;
  assert_train_algorithm_on_xor(FANN_TRAIN_ADAM, 0.01f, 5000);
}

static void test_train_on_file(void **state) {
  struct fann_train_data *data = fann_create_train_array(4, 2, xor_input, 1, xor_output);
  struct fann *ann = create_xor_network(FANN_SIGMOID_SYMMETRIC);
  (void)state;

  assert_non_null(data);
  assert_int_equal(0, fann_save_train(data, FANN_TEST_TMP_FILE));

  fann_train_on_file(ann, FANN_TEST_TMP_FILE, 500, 0, 0.001f);
  assert_true(fann_get_MSE(ann) < 0.001);
  assert_true(fann_test_data(ann, data) < 0.001);

  remove(FANN_TEST_TMP_FILE);
  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_train_stop_function_bit(void **state) {
  struct fann_train_data *data = fann_create_train_array(4, 2, xor_input, 1, xor_output);
  struct fann *ann = create_xor_network(FANN_SIGMOID_SYMMETRIC);
  (void)state;

  assert_non_null(data);
  assert_int_equal(FANN_STOPFUNC_MSE, fann_get_train_stop_function(ann));
  fann_set_train_stop_function(ann, FANN_STOPFUNC_BIT);
  assert_int_equal(FANN_STOPFUNC_BIT, fann_get_train_stop_function(ann));
  fann_set_bit_fail_limit(ann, (fann_type)0.1);
  assert_fann_equal((fann_type)0.1, fann_get_bit_fail_limit(ann));

  /* the desired error is the number of outputs that may be off by the limit or more */
  fann_train_on_data(ann, data, 1000, 0, 0);
  assert_int_equal(0, fann_get_bit_fail(ann));
  for (unsigned int i = 0; i < 4; i++) {
    assert_fann_near(xor_output[i], fann_run(ann, xor_input + 2 * i)[0], 0.1);
  }

  fann_destroy_train(data);
  fann_destroy(ann);
}

/* What the callback has seen and the epoch that it stops the training at. */
struct callback_state {
  struct fann_train_data *data;
  unsigned int calls;
  unsigned int last_epoch;
  unsigned int stop_epoch;
};

static int FANN_API count_epochs_callback(struct fann *ann, struct fann_train_data *data,
                                          unsigned int max_epochs,
                                          unsigned int epochs_between_reports, float desired_error,
                                          unsigned int epochs) {
  struct callback_state *callback_state = fann_get_user_data(ann);

  (void)desired_error;
  assert_ptr_equal(callback_state->data, data);
  assert_int_equal(25, max_epochs);
  assert_int_equal(10, epochs_between_reports);
  callback_state->calls++;
  callback_state->last_epoch = epochs;
  return epochs == callback_state->stop_epoch ? -1 : 0;
}

static void test_train_callback(void **state) {
  struct callback_state callback_state = {NULL, 0, 0, 0};
  struct fann_train_data *data = fann_create_train_array(4, 2, xor_input, 1, xor_output);
  struct fann *ann = create_xor_network(FANN_SIGMOID_SYMMETRIC);
  (void)state;

  assert_non_null(data);
  callback_state.data = data;
  fann_set_user_data(ann, &callback_state);
  fann_set_callback(ann, count_epochs_callback);

  /* the error can not get below zero, so the callback gets epochs 1, 10, 20 and 25 */
  fann_train_on_data(ann, data, 25, 10, -1.0f);
  assert_int_equal(4, callback_state.calls);
  assert_int_equal(25, callback_state.last_epoch);

  callback_state.calls = 0;
  callback_state.stop_epoch = 10;
  fann_train_on_data(ann, data, 25, 10, -1.0f);
  assert_int_equal(2, callback_state.calls);
  assert_int_equal(10, callback_state.last_epoch);

  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_train_epoch_data_mismatch(void **state) {
  struct fann_train_data *wrong_input = fann_create_train(1, 3, 1);
  struct fann_train_data *wrong_output = fann_create_train(1, 2, 2);
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(wrong_input);
  assert_non_null(wrong_output);
  assert_non_null(ann);
  fann_set_error_log((struct fann_error *)ann, NULL);

  assert_fann_equal(0, fann_train_epoch(ann, wrong_input));
  assert_int_equal(FANN_E_INPUT_NO_MATCH, fann_get_errno((struct fann_error *)ann));
  assert_fann_equal(0, fann_test_data(ann, wrong_output));
  assert_int_equal(FANN_E_OUTPUT_NO_MATCH, fann_get_errno((struct fann_error *)ann));

  fann_destroy_train(wrong_input);
  fann_destroy_train(wrong_output);
  fann_destroy(ann);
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
 * Create a network that has one input, one hidden neuron with the given activation function and
 * weights, and a linear output neuron.
 */
static struct fann *create_hidden_neuron_network(enum fann_activationfunc_enum hidden_function,
                                                 fann_type hidden_weight,
                                                 fann_type hidden_bias_weight) {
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
  return ann;
}

/* Check the weights in the order hidden, hidden bias, output and output bias. */
static void assert_hidden_neuron_weights(struct fann *ann, const fann_type expected_weights[4],
                                         double epsilon) {
  assert_fann_near(expected_weights[0], get_weight(ann, INPUT_NEURON, HIDDEN_NEURON), epsilon);
  assert_fann_near(expected_weights[1], get_weight(ann, INPUT_BIAS_NEURON, HIDDEN_NEURON), epsilon);
  assert_fann_near(expected_weights[2], get_weight(ann, HIDDEN_NEURON, OUTPUT_NEURON), epsilon);
  assert_fann_near(expected_weights[3], get_weight(ann, HIDDEN_BIAS_NEURON, OUTPUT_NEURON),
                   epsilon);
}

/*
 * Do one step of gradient descent on a network that has a hidden neuron with the given activation
 * function and weights. The input is 1 and the desired output is 1 above the actual output. Then
 * check the output that the network had and the weights that it ends up with.
 */
static void assert_train_hidden_neuron(enum fann_activationfunc_enum hidden_function,
                                       fann_type hidden_weight, fann_type hidden_bias_weight,
                                       fann_type expected_output,
                                       const fann_type expected_weights[4]) {
  fann_type input[] = {1.0};
  fann_type desired_output[1];
  struct fann *ann =
      create_hidden_neuron_network(hidden_function, hidden_weight, hidden_bias_weight);

  desired_output[0] = fann_run(ann, input)[0] + 1;
  assert_fann_equal(expected_output + 1, desired_output[0]);

  fann_train(ann, input, desired_output);

  assert_hidden_neuron_weights(ann, expected_weights, FANN_TEST_EPSILON);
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

static void test_train_rprop_zero_slope(void **state) {
  /* the hidden neuron is not active, so only the bias weight of the output has a slope */
  const fann_type expected_weights[] = {-1.0, -0.5, 2.0, 0.37};
  fann_type input[] = {1.0};
  fann_type desired_output[] = {1.25};
  struct fann_train_data *data = fann_create_train_array(1, 1, input, 1, desired_output);
  struct fann *ann = create_hidden_neuron_network(FANN_LINEAR_PIECE_RECT, -1.0, -0.5);
  (void)state;

  assert_non_null(data);
  fann_set_training_algorithm(ann, FANN_TRAIN_RPROP);
  assert_fann_near(0.1, fann_get_rprop_delta_zero(ann), 1e-6);
  assert_fann_near(1.2, fann_get_rprop_increase_factor(ann), 1e-6);
  fann_train_epoch(ann, data);

  assert_hidden_neuron_weights(ann, expected_weights, 1e-6);
  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_train_rprop_xor_relu(void **state) {
  struct fann *ann = create_xor_network(FANN_LINEAR_PIECE_RECT);
  (void)state;

  fann_set_training_algorithm(ann, FANN_TRAIN_RPROP);
  assert_train_on_xor(ann, 1000);
}

static void test_train_momentum(void **state) {
  /* the first step changes the weights by 1, 1, 0.75 and 0.5, half of that is added to the second
   */
  const fann_type expected_weights[] = {3.875, 3.375, 4.875, 1.5};
  fann_type input[] = {1.0};
  fann_type desired_output[1];
  struct fann *ann = create_hidden_neuron_network(FANN_LINEAR_PIECE_RECT, 1.0, 0.5);
  (void)state;

  fann_set_learning_momentum(ann, 0.5f);
  assert_fann_equal(0.5, fann_get_learning_momentum(ann));
  for (int i = 0; i < 2; i++) {
    desired_output[0] = fann_run(ann, input)[0] + 1;
    fann_train(ann, input, desired_output);
  }

  assert_hidden_neuron_weights(ann, expected_weights, FANN_TEST_EPSILON);
  fann_destroy(ann);
}

static void test_test(void **state) {
  fann_type input[] = {1.0};
  fann_type desired_output[1];
  struct fann *ann = create_hidden_neuron_network(FANN_LINEAR_PIECE_RECT, 1.0, 0.5);
  (void)state;

  assert_fann_equal(0, fann_get_MSE(ann));
  assert_int_equal(0, fann_get_bit_fail(ann));

  /* the output is 3.25, an output counts as a bit fail when it is off by 0.35 or more */
  desired_output[0] = 3.75;
  assert_fann_equal(3.25, fann_test(ann, input, desired_output)[0]);
  assert_fann_equal(0.25, fann_get_MSE(ann));
  assert_int_equal(1, fann_get_bit_fail(ann));

  desired_output[0] = 3.5;
  assert_fann_equal(3.25, fann_test(ann, input, desired_output)[0]);
  assert_fann_equal(0.15625, fann_get_MSE(ann));
  assert_int_equal(1, fann_get_bit_fail(ann));

  fann_reset_MSE(ann);
  assert_fann_equal(0, fann_get_MSE(ann));
  assert_int_equal(0, fann_get_bit_fail(ann));
  fann_destroy(ann);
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
      cmocka_unit_test_setup(test_train_batch_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_rprop_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_quickprop_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_sarprop_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_adam_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_on_file, fann_test_setup),
      cmocka_unit_test_setup(test_train_stop_function_bit, fann_test_setup),
      cmocka_unit_test_setup(test_train_callback, fann_test_setup),
      cmocka_unit_test_setup(test_train_epoch_data_mismatch, fann_test_setup),
      cmocka_unit_test_setup(test_train_rprop_zero_slope, fann_test_setup),
      cmocka_unit_test_setup(test_train_rprop_xor_relu, fann_test_setup),
      cmocka_unit_test_setup(test_train_momentum, fann_test_setup),
      cmocka_unit_test_setup(test_test, fann_test_setup),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
