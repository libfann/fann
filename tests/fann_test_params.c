/* Tests for the parameters and the structure of a network, and for keeping them in copies and
 * files. */

#include "fann_test.h"

#define MAX_CONNECTIONS 64

/* Precision of the parameters that are stored as float in all variants of the library. */
#define PARAM_EPSILON 1e-6

#ifndef FIXEDFANN
static enum fann_activationfunc_enum cascade_functions[] = {FANN_SIGMOID, FANN_ELLIOT};
static fann_type cascade_steepnesses[] = {0.5, 1.0, 1.5};
#endif
static int user_data;

static void test_default_params(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  assert_fann_near(0.7, fann_get_learning_rate(ann), PARAM_EPSILON);
  assert_fann_near(0.0, fann_get_learning_momentum(ann), PARAM_EPSILON);
  assert_int_equal(FANN_TRAIN_RPROP, fann_get_training_algorithm(ann));
  assert_int_equal(FANN_ERRORFUNC_TANH, fann_get_train_error_function(ann));
  assert_int_equal(FANN_STOPFUNC_MSE, fann_get_train_stop_function(ann));
  assert_fann_near(-0.0001, fann_get_quickprop_decay(ann), PARAM_EPSILON);
  assert_fann_near(1.75, fann_get_quickprop_mu(ann), PARAM_EPSILON);
  assert_fann_near(1.2, fann_get_rprop_increase_factor(ann), PARAM_EPSILON);
  assert_fann_near(0.5, fann_get_rprop_decrease_factor(ann), PARAM_EPSILON);
  assert_fann_near(0.0, fann_get_rprop_delta_min(ann), PARAM_EPSILON);
  assert_fann_near(50.0, fann_get_rprop_delta_max(ann), PARAM_EPSILON);
  assert_fann_near(0.1, fann_get_rprop_delta_zero(ann), PARAM_EPSILON);
  assert_fann_near(-6.644, fann_get_sarprop_weight_decay_shift(ann), PARAM_EPSILON);
  assert_fann_near(0.1, fann_get_sarprop_step_error_threshold_factor(ann), PARAM_EPSILON);
  assert_fann_near(1.385, fann_get_sarprop_step_error_shift(ann), PARAM_EPSILON);
  assert_fann_near(0.015, fann_get_sarprop_temperature(ann), PARAM_EPSILON);
  assert_fann_near(0.9, fann_get_adam_beta1(ann), PARAM_EPSILON);
  assert_fann_near(0.999, fann_get_adam_beta2(ann), PARAM_EPSILON);
  assert_fann_near(1e-8, fann_get_adam_epsilon(ann), 1e-12);
  assert_null(fann_get_user_data(ann));
#ifndef FIXEDFANN
  /* the limit is not converted to fixed point and cascade training is not available there */
  assert_fann_near(0.35, fann_get_bit_fail_limit(ann), PARAM_EPSILON);
  assert_fann_near(0.01, fann_get_cascade_output_change_fraction(ann), PARAM_EPSILON);
  assert_int_equal(12, fann_get_cascade_output_stagnation_epochs(ann));
  assert_fann_near(0.01, fann_get_cascade_candidate_change_fraction(ann), PARAM_EPSILON);
  assert_int_equal(12, fann_get_cascade_candidate_stagnation_epochs(ann));
  assert_int_equal(2, fann_get_cascade_num_candidate_groups(ann));
  assert_int_equal(150, fann_get_cascade_max_out_epochs(ann));
  assert_int_equal(150, fann_get_cascade_max_cand_epochs(ann));
  assert_int_equal(50, fann_get_cascade_min_out_epochs(ann));
  assert_int_equal(50, fann_get_cascade_min_cand_epochs(ann));
  assert_int_equal(10, fann_get_cascade_activation_functions_count(ann));
  assert_int_equal(FANN_SIGMOID, fann_get_cascade_activation_functions(ann)[0]);
  assert_int_equal(FANN_COS, fann_get_cascade_activation_functions(ann)[9]);
  assert_int_equal(4, fann_get_cascade_activation_steepnesses_count(ann));
  assert_int_equal(80, fann_get_cascade_num_candidates(ann));
  assert_fann_near(0.4, fann_get_cascade_weight_multiplier(ann), PARAM_EPSILON);
  assert_fann_near(1000.0, fann_get_cascade_candidate_limit(ann), PARAM_EPSILON);
  assert_fann_near(0.25, fann_get_cascade_activation_steepnesses(ann)[0], PARAM_EPSILON);
  assert_fann_near(1.0, fann_get_cascade_activation_steepnesses(ann)[3], PARAM_EPSILON);
#endif

  assert_int_equal(FANN_SIGMOID_STEPWISE, fann_get_activation_function(ann, 1, 0));
  assert_int_equal(FANN_SIGMOID_STEPWISE, fann_get_activation_function(ann, 2, 0));
  assert_fann_equal(FANN_NUM(0.5), fann_get_activation_steepness(ann, 1, 0));
  assert_fann_equal(FANN_NUM(0.5), fann_get_activation_steepness(ann, 2, 0));
  fann_destroy(ann);
}

/* Create a network that has a different value than the default for every parameter. */
static struct fann *create_network_with_params(void) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);

  assert_non_null(ann);
  fann_set_learning_rate(ann, 0.25f);
  fann_set_learning_momentum(ann, 0.125f);
  fann_set_training_algorithm(ann, FANN_TRAIN_QUICKPROP);
  fann_set_train_error_function(ann, FANN_ERRORFUNC_LINEAR);
  fann_set_train_stop_function(ann, FANN_STOPFUNC_BIT);
  fann_set_bit_fail_limit(ann, FANN_NUM(0.5));
  fann_set_quickprop_decay(ann, -0.002f);
  fann_set_quickprop_mu(ann, 1.5f);
  fann_set_rprop_increase_factor(ann, 1.3f);
  fann_set_rprop_decrease_factor(ann, 0.25f);
  fann_set_rprop_delta_min(ann, 0.001f);
  fann_set_rprop_delta_max(ann, 40.0f);
  fann_set_rprop_delta_zero(ann, 0.2f);
  fann_set_sarprop_weight_decay_shift(ann, -5.5f);
  fann_set_sarprop_step_error_threshold_factor(ann, 0.2f);
  fann_set_sarprop_step_error_shift(ann, 1.5f);
  fann_set_sarprop_temperature(ann, 0.02f);
  fann_set_adam_beta1(ann, 0.8f);
  fann_set_adam_beta2(ann, 0.99f);
  fann_set_adam_epsilon(ann, 1e-6f);
  fann_set_user_data(ann, &user_data);
#ifndef FIXEDFANN
  fann_set_cascade_output_change_fraction(ann, 0.02f);
  fann_set_cascade_output_stagnation_epochs(ann, 10);
  fann_set_cascade_candidate_change_fraction(ann, 0.03f);
  fann_set_cascade_candidate_stagnation_epochs(ann, 11);
  fann_set_cascade_num_candidate_groups(ann, 3);
  fann_set_cascade_weight_multiplier(ann, 0.5);
  fann_set_cascade_candidate_limit(ann, 500.0);
  fann_set_cascade_max_out_epochs(ann, 140);
  fann_set_cascade_max_cand_epochs(ann, 130);
  fann_set_cascade_min_out_epochs(ann, 40);
  fann_set_cascade_min_cand_epochs(ann, 30);
  fann_set_cascade_activation_functions(ann, cascade_functions, 2);
  fann_set_cascade_activation_steepnesses(ann, cascade_steepnesses, 3);
#endif

  fann_set_activation_function_hidden(ann, FANN_SIGMOID_SYMMETRIC);
  fann_set_activation_function(ann, FANN_LINEAR_PIECE_RECT, 1, 1);
  fann_set_activation_function_output(ann, FANN_LINEAR);
  fann_set_activation_steepness_hidden(ann, FANN_NUM(0.75));
  fann_set_activation_steepness(ann, FANN_NUM(0.25), 1, 2);
  fann_set_activation_steepness_output(ann, FANN_NUM(1.0));
  return ann;
}

/*
 * Check the parameters that are set by create_network_with_params. The parameters of the SARPROP
 * algorithm and the user data are not saved to a file.
 */
static void assert_params(struct fann *ann, int from_file) {
  assert_non_null(ann);
  assert_fann_near(0.25, fann_get_learning_rate(ann), PARAM_EPSILON);
  assert_fann_near(0.125, fann_get_learning_momentum(ann), PARAM_EPSILON);
  assert_int_equal(FANN_TRAIN_QUICKPROP, fann_get_training_algorithm(ann));
  assert_int_equal(FANN_ERRORFUNC_LINEAR, fann_get_train_error_function(ann));
  assert_int_equal(FANN_STOPFUNC_BIT, fann_get_train_stop_function(ann));
  assert_fann_equal(FANN_NUM(0.5), fann_get_bit_fail_limit(ann));
  assert_fann_near(-0.002, fann_get_quickprop_decay(ann), PARAM_EPSILON);
  assert_fann_near(1.5, fann_get_quickprop_mu(ann), PARAM_EPSILON);
  assert_fann_near(1.3, fann_get_rprop_increase_factor(ann), PARAM_EPSILON);
  assert_fann_near(0.25, fann_get_rprop_decrease_factor(ann), PARAM_EPSILON);
  assert_fann_near(0.001, fann_get_rprop_delta_min(ann), PARAM_EPSILON);
  assert_fann_near(40.0, fann_get_rprop_delta_max(ann), PARAM_EPSILON);
  assert_fann_near(0.2, fann_get_rprop_delta_zero(ann), PARAM_EPSILON);
  assert_fann_near(0.8, fann_get_adam_beta1(ann), PARAM_EPSILON);
  assert_fann_near(0.99, fann_get_adam_beta2(ann), PARAM_EPSILON);
  assert_fann_near(1e-6, fann_get_adam_epsilon(ann), 1e-10);
#ifndef FIXEDFANN
  assert_fann_near(0.02, fann_get_cascade_output_change_fraction(ann), PARAM_EPSILON);
  assert_int_equal(10, fann_get_cascade_output_stagnation_epochs(ann));
  assert_fann_near(0.03, fann_get_cascade_candidate_change_fraction(ann), PARAM_EPSILON);
  assert_int_equal(11, fann_get_cascade_candidate_stagnation_epochs(ann));
  assert_int_equal(3, fann_get_cascade_num_candidate_groups(ann));
  assert_fann_equal(0.5, fann_get_cascade_weight_multiplier(ann));
  assert_fann_equal(500.0, fann_get_cascade_candidate_limit(ann));
  assert_int_equal(140, fann_get_cascade_max_out_epochs(ann));
  assert_int_equal(130, fann_get_cascade_max_cand_epochs(ann));
  assert_int_equal(40, fann_get_cascade_min_out_epochs(ann));
  assert_int_equal(30, fann_get_cascade_min_cand_epochs(ann));

  assert_int_equal(2, fann_get_cascade_activation_functions_count(ann));
  assert_int_equal(FANN_SIGMOID, fann_get_cascade_activation_functions(ann)[0]);
  assert_int_equal(FANN_ELLIOT, fann_get_cascade_activation_functions(ann)[1]);
  assert_int_equal(3, fann_get_cascade_activation_steepnesses_count(ann));
  assert_fann_equal(0.5, fann_get_cascade_activation_steepnesses(ann)[0]);
  assert_fann_equal(1.0, fann_get_cascade_activation_steepnesses(ann)[1]);
  assert_fann_equal(1.5, fann_get_cascade_activation_steepnesses(ann)[2]);
  assert_int_equal(18, fann_get_cascade_num_candidates(ann));
#endif

  if (!from_file) {
    assert_fann_near(-5.5, fann_get_sarprop_weight_decay_shift(ann), PARAM_EPSILON);
    assert_fann_near(0.2, fann_get_sarprop_step_error_threshold_factor(ann), PARAM_EPSILON);
    assert_fann_near(1.5, fann_get_sarprop_step_error_shift(ann), PARAM_EPSILON);
    assert_fann_near(0.02, fann_get_sarprop_temperature(ann), PARAM_EPSILON);
    assert_ptr_equal(&user_data, fann_get_user_data(ann));
  }

  assert_int_equal(FANN_SIGMOID_SYMMETRIC, fann_get_activation_function(ann, 1, 0));
  assert_int_equal(FANN_LINEAR_PIECE_RECT, fann_get_activation_function(ann, 1, 1));
  assert_int_equal(FANN_SIGMOID_SYMMETRIC, fann_get_activation_function(ann, 1, 2));
  assert_int_equal(FANN_LINEAR, fann_get_activation_function(ann, 2, 0));
  assert_fann_equal(FANN_NUM(0.75), fann_get_activation_steepness(ann, 1, 0));
  assert_fann_equal(FANN_NUM(0.75), fann_get_activation_steepness(ann, 1, 1));
  assert_fann_equal(FANN_NUM(0.25), fann_get_activation_steepness(ann, 1, 2));
  assert_fann_equal(FANN_NUM(1.0), fann_get_activation_steepness(ann, 2, 0));
}

/* Check that two networks have the same connections and give the same output. */
static void assert_same_network(struct fann *expected, struct fann *actual) {
  struct fann_connection expected_connections[MAX_CONNECTIONS];
  struct fann_connection actual_connections[MAX_CONNECTIONS];
  fann_type input[] = {FANN_NUM(0.25), FANN_NUM(-0.5)};
  unsigned int num_connections = fann_get_total_connections(expected);

  assert_true(num_connections <= MAX_CONNECTIONS);
  assert_int_equal(num_connections, fann_get_total_connections(actual));
  assert_int_equal(fann_get_total_neurons(expected), fann_get_total_neurons(actual));
  assert_int_equal(fann_get_network_type(expected), fann_get_network_type(actual));
  assert_fann_near(fann_get_connection_rate(expected), fann_get_connection_rate(actual),
                   PARAM_EPSILON);

  fann_get_connection_array(expected, expected_connections);
  fann_get_connection_array(actual, actual_connections);
  for (unsigned int i = 0; i < num_connections; i++) {
    assert_int_equal(expected_connections[i].from_neuron, actual_connections[i].from_neuron);
    assert_int_equal(expected_connections[i].to_neuron, actual_connections[i].to_neuron);
    assert_fann_equal(expected_connections[i].weight, actual_connections[i].weight);
  }

  assert_int_equal(1, fann_get_num_output(expected));
  assert_fann_equal(fann_run(expected, input)[0], fann_run(actual, input)[0]);
}

static void test_set_params(void **state) {
  struct fann *ann = create_network_with_params();
  (void)state;

  assert_params(ann, 0);
  fann_destroy(ann);
}

static void test_copy_params(void **state) {
  struct fann *ann = create_network_with_params();
  struct fann *copy = fann_copy(ann);
  (void)state;

  assert_params(copy, 0);
  assert_same_network(ann, copy);

  /* the copy does not share anything with the original */
  fann_destroy(ann);
  assert_params(copy, 0);
  fann_destroy(copy);
}

static void test_save_params(void **state) {
  struct fann *ann = create_network_with_params();
  struct fann *loaded;
  (void)state;

  assert_int_equal(0, fann_save(ann, FANN_TEST_TMP_FILE));
  loaded = fann_create_from_file(FANN_TEST_TMP_FILE);
  remove(FANN_TEST_TMP_FILE);

  assert_params(loaded, 1);
  assert_same_network(ann, loaded);
  fann_destroy(ann);
  fann_destroy(loaded);
}

static void test_save_sparse_and_shortcut(void **state) {
  struct fann *networks[] = {fann_create_sparse(0.5f, 4, 2, 4, 3, 1),
                             fann_create_shortcut(4, 2, 4, 3, 1)};
  (void)state;

  for (int i = 0; i < 2; i++) {
    struct fann *loaded, *copy;

    assert_non_null(networks[i]);
    assert_int_equal(0, fann_save(networks[i], FANN_TEST_TMP_FILE));
    loaded = fann_create_from_file(FANN_TEST_TMP_FILE);
    remove(FANN_TEST_TMP_FILE);
    assert_non_null(loaded);
    assert_same_network(networks[i], loaded);

    copy = fann_copy(loaded);
    assert_non_null(copy);
    assert_same_network(networks[i], copy);

    fann_destroy(copy);
    fann_destroy(loaded);
    fann_destroy(networks[i]);
  }
}

static void test_activation_function(void **state) {
  struct fann *ann = fann_create_standard(4, 2, 3, 2, 1);
  (void)state;

  assert_non_null(ann);
  fann_set_activation_function(ann, FANN_ELLIOT, 1, 2);
  assert_int_equal(FANN_SIGMOID_STEPWISE, fann_get_activation_function(ann, 1, 1));
  assert_int_equal(FANN_ELLIOT, fann_get_activation_function(ann, 1, 2));
  assert_int_equal(FANN_SIGMOID_STEPWISE, fann_get_activation_function(ann, 2, 0));

  fann_set_activation_function_layer(ann, FANN_GAUSSIAN, 2);
  assert_int_equal(FANN_ELLIOT, fann_get_activation_function(ann, 1, 2));
  assert_int_equal(FANN_GAUSSIAN, fann_get_activation_function(ann, 2, 0));
  assert_int_equal(FANN_GAUSSIAN, fann_get_activation_function(ann, 2, 1));
  assert_int_equal(FANN_SIGMOID_STEPWISE, fann_get_activation_function(ann, 3, 0));

  fann_set_activation_function_hidden(ann, FANN_SIGMOID);
  assert_int_equal(FANN_SIGMOID, fann_get_activation_function(ann, 1, 0));
  assert_int_equal(FANN_SIGMOID, fann_get_activation_function(ann, 1, 2));
  assert_int_equal(FANN_SIGMOID, fann_get_activation_function(ann, 2, 1));
  assert_int_equal(FANN_SIGMOID_STEPWISE, fann_get_activation_function(ann, 3, 0));

  fann_set_activation_function_output(ann, FANN_LINEAR);
  assert_int_equal(FANN_SIGMOID, fann_get_activation_function(ann, 2, 1));
  assert_int_equal(FANN_LINEAR, fann_get_activation_function(ann, 3, 0));
  fann_destroy(ann);
}

static void test_activation_steepness(void **state) {
  struct fann *ann = fann_create_standard(4, 2, 3, 2, 1);
  (void)state;

  assert_non_null(ann);
  fann_set_activation_steepness(ann, FANN_NUM(0.25), 1, 2);
  assert_fann_equal(FANN_NUM(0.5), fann_get_activation_steepness(ann, 1, 1));
  assert_fann_equal(FANN_NUM(0.25), fann_get_activation_steepness(ann, 1, 2));
  assert_fann_equal(FANN_NUM(0.5), fann_get_activation_steepness(ann, 2, 0));

  fann_set_activation_steepness_layer(ann, FANN_NUM(0.75), 2);
  assert_fann_equal(FANN_NUM(0.25), fann_get_activation_steepness(ann, 1, 2));
  assert_fann_equal(FANN_NUM(0.75), fann_get_activation_steepness(ann, 2, 0));
  assert_fann_equal(FANN_NUM(0.75), fann_get_activation_steepness(ann, 2, 1));
  assert_fann_equal(FANN_NUM(0.5), fann_get_activation_steepness(ann, 3, 0));

  fann_set_activation_steepness_hidden(ann, FANN_NUM(1.0));
  assert_fann_equal(FANN_NUM(1.0), fann_get_activation_steepness(ann, 1, 0));
  assert_fann_equal(FANN_NUM(1.0), fann_get_activation_steepness(ann, 1, 2));
  assert_fann_equal(FANN_NUM(1.0), fann_get_activation_steepness(ann, 2, 1));
  assert_fann_equal(FANN_NUM(0.5), fann_get_activation_steepness(ann, 3, 0));

  fann_set_activation_steepness_output(ann, FANN_NUM(1.5));
  assert_fann_equal(FANN_NUM(1.0), fann_get_activation_steepness(ann, 2, 1));
  assert_fann_equal(FANN_NUM(1.5), fann_get_activation_steepness(ann, 3, 0));
  fann_destroy(ann);
}

/* Check that the neuron is not found, the layer and the neuron are counted from 0. */
static void assert_no_neuron(struct fann *ann, int layer, int neuron) {
  struct fann_error *error = (struct fann_error *)ann;

  assert_int_equal(-1, (int)fann_get_activation_function(ann, layer, neuron));
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));
  fann_reset_errno(error);

  assert_fann_equal(-1, fann_get_activation_steepness(ann, layer, neuron));
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));
  fann_reset_errno(error);

  fann_set_activation_function(ann, FANN_LINEAR, layer, neuron);
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));
  fann_reset_errno(error);

  fann_set_activation_steepness(ann, FANN_NUM(1.0), layer, neuron);
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));
  fann_reset_errno(error);
}

static void test_activation_of_missing_neuron(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann_error *error = (struct fann_error *)ann;
  (void)state;

  assert_non_null(ann);
  fann_set_error_log(error, NULL);

  /* the neurons of the input layer do not have an activation function */
  assert_no_neuron(ann, 0, 0);
  assert_no_neuron(ann, 3, 0);
  assert_no_neuron(ann, -1, 0);
  assert_no_neuron(ann, 1, 5);
  assert_no_neuron(ann, 1, -1);
  assert_no_neuron(ann, 2, -1);

  fann_set_activation_function_layer(ann, FANN_LINEAR, 0);
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));
  fann_reset_errno(error);
  fann_set_activation_steepness_layer(ann, FANN_NUM(1.0), 3);
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));

  /* nothing has been changed */
  for (int layer = 1; layer < 3; layer++) {
    assert_int_equal(FANN_SIGMOID_STEPWISE, fann_get_activation_function(ann, layer, 0));
    assert_fann_equal(FANN_NUM(0.5), fann_get_activation_steepness(ann, layer, 0));
  }
  fann_destroy(ann);
}

static void test_structure(void **state) {
  unsigned int layers[3], bias[3];
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann *shortcut = fann_create_shortcut(3, 2, 3, 1);
  struct fann *sparse = fann_create_sparse(0.5f, 3, 4, 4, 2);
  (void)state;

  assert_non_null(ann);
  assert_non_null(shortcut);
  assert_non_null(sparse);

  assert_fann_near(1.0, fann_get_connection_rate(ann), PARAM_EPSILON);
  assert_fann_near(1.0, fann_get_connection_rate(shortcut), PARAM_EPSILON);
  assert_fann_near(0.5, fann_get_connection_rate(sparse), PARAM_EPSILON);

  /* every layer but the last one has a bias neuron */
  fann_get_layer_array(ann, layers);
  fann_get_bias_array(ann, bias);
  assert_int_equal(2, layers[0]);
  assert_int_equal(3, layers[1]);
  assert_int_equal(1, layers[2]);
  assert_int_equal(1, bias[0]);
  assert_int_equal(1, bias[1]);
  assert_int_equal(0, bias[2]);
  assert_int_equal(8, fann_get_total_neurons(ann));

  /* the bias neuron of the first layer is connected to all other layers */
  fann_get_layer_array(shortcut, layers);
  fann_get_bias_array(shortcut, bias);
  assert_int_equal(2, layers[0]);
  assert_int_equal(3, layers[1]);
  assert_int_equal(1, layers[2]);
  assert_int_equal(1, bias[0]);
  assert_int_equal(0, bias[1]);
  assert_int_equal(0, bias[2]);
  assert_int_equal(7, fann_get_total_neurons(shortcut));

  fann_destroy(ann);
  fann_destroy(shortcut);
  fann_destroy(sparse);
}

static void test_connections(void **state) {
  /* the neurons are 2 inputs and their bias, 2 hidden neurons and their bias, and the output */
  const unsigned int from_neurons[] = {0, 1, 2, 0, 1, 2, 3, 4, 5};
  const unsigned int to_neurons[] = {3, 3, 3, 4, 4, 4, 6, 6, 6};
  struct fann_connection connections[9];
  struct fann *ann = fann_create_standard(3, 2, 2, 1);
  (void)state;

  assert_non_null(ann);
  assert_int_equal(9, fann_get_total_connections(ann));
  fann_get_connection_array(ann, connections);
  for (unsigned int i = 0; i < 9; i++) {
    assert_int_equal(from_neurons[i], connections[i].from_neuron);
    assert_int_equal(to_neurons[i], connections[i].to_neuron);
    connections[i].weight = FANN_NUM(i + 1);
  }

  fann_set_weight_array(ann, connections, 9);
  fann_set_weight(ann, 1, 4, FANN_NUM(-2));
  /* there is no connection between these neurons */
  fann_set_weight(ann, 0, 6, FANN_NUM(-3));
  fann_set_weight(ann, 3, 4, FANN_NUM(-4));

  fann_get_connection_array(ann, connections);
  for (unsigned int i = 0; i < 9; i++) {
    assert_int_equal(from_neurons[i], connections[i].from_neuron);
    assert_int_equal(to_neurons[i], connections[i].to_neuron);
    assert_fann_equal(i == 4 ? FANN_NUM(-2) : FANN_NUM(i + 1), connections[i].weight);
  }
  fann_destroy(ann);
}

static void test_weights(void **state) {
  fann_type weights[9], weights_res[9];
  struct fann_connection connections[9];
  struct fann *ann = fann_create_standard(3, 2, 2, 1);
  (void)state;

  assert_non_null(ann);
  assert_int_equal(9, fann_get_total_connections(ann));
  for (unsigned int i = 0; i < 9; i++) weights[i] = FANN_NUM(0.25 * i - 1);
  fann_set_weights(ann, weights);

  fann_get_weights(ann, weights_res);
  fann_get_connection_array(ann, connections);
  for (unsigned int i = 0; i < 9; i++) {
    assert_fann_equal(weights[i], weights_res[i]);
    assert_fann_equal(weights[i], connections[i].weight);
  }
  fann_destroy(ann);
}

static void test_print(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann *shortcut = fann_create_shortcut(3, 2, 3, 1);
  (void)state;

  /* this only shows that the functions can be called */
  assert_non_null(ann);
  assert_non_null(shortcut);
  fann_randomize_weights(ann, FANN_NUM(-30.0), FANN_NUM(30.0));
  fann_print_connections(ann);
  fann_print_parameters(ann);
  fann_print_connections(shortcut);
  fann_print_parameters(shortcut);
  fann_destroy(ann);
  fann_destroy(shortcut);
}

#ifndef FIXEDFANN
static void test_init_weights(void **state) {
  fann_type input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
  fann_type output[] = {0.0, 1.0, 1.0, 0.0};
  struct fann_connection connections[13];
  struct fann_train_data *data = fann_create_train_array(4, 2, input, 1, output);
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  /* 0.7 times the number of hidden neurons, to the power of one divided by the number of inputs,
   * divided by the range of the input */
  const double limit = sqrt(0.7 * 3) + 1e-6;
  double largest = 0;
  (void)state;

  assert_non_null(data);
  assert_non_null(ann);
  assert_int_equal(13, fann_get_total_connections(ann));
  fann_init_weights(ann, data);

  fann_get_connection_array(ann, connections);
  for (unsigned int i = 0; i < 13; i++) {
    /* neurons 2 and 6 are the bias neurons, only their weights can be negative */
    const int from_bias = connections[i].from_neuron == 2 || connections[i].from_neuron == 6;

    assert_true(connections[i].weight >= (from_bias ? -limit : 0.0));
    assert_true(connections[i].weight <= limit);
    if (fabs(connections[i].weight) > largest) largest = fabs(connections[i].weight);
  }
  /* new weights are not above 0.1 */
  assert_true(largest > 0.2);

  fann_destroy_train(data);
  fann_destroy(ann);
}
#endif

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_default_params, fann_test_setup),
      cmocka_unit_test_setup(test_set_params, fann_test_setup),
      cmocka_unit_test_setup(test_copy_params, fann_test_setup),
      cmocka_unit_test_setup(test_save_params, fann_test_setup),
      cmocka_unit_test_setup(test_save_sparse_and_shortcut, fann_test_setup),
      cmocka_unit_test_setup(test_activation_function, fann_test_setup),
      cmocka_unit_test_setup(test_activation_steepness, fann_test_setup),
      cmocka_unit_test_setup(test_activation_of_missing_neuron, fann_test_setup),
      cmocka_unit_test_setup(test_structure, fann_test_setup),
      cmocka_unit_test_setup(test_connections, fann_test_setup),
      cmocka_unit_test_setup(test_weights, fann_test_setup),
      cmocka_unit_test_setup(test_print, fann_test_setup),
#ifndef FIXEDFANN
      cmocka_unit_test_setup(test_init_weights, fann_test_setup),
#endif
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
