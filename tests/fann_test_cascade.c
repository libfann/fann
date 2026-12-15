/* Tests for cascade training. It is not available in fixed point builds. */

#include "fann_test.h"

static fann_type xor_input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
static fann_type xor_output[] = {0.0, 1.0, 1.0, 0.0};

static struct fann_train_data *create_xor_data(void) {
  struct fann_train_data *data = fann_create_train_array(4, 2, xor_input, 1, xor_output);

  assert_non_null(data);
  return data;
}

/* Cascade training starts with a network that has no hidden neurons. */
static struct fann *create_network(void) {
  struct fann *ann = fann_create_shortcut(2, 2, 1);

  assert_non_null(ann);
  assert_int_equal(4, fann_get_total_neurons(ann));
  assert_int_equal(3, fann_get_total_connections(ann));
  return ann;
}

/* Check a network that has learned the XOR data by adding hidden neurons. */
static void assert_trained(struct fann *ann, struct fann_train_data *data) {
  unsigned int layers[16];
  unsigned int num_layers = fann_get_num_layers(ann);
  unsigned int num_hidden = num_layers - 2;

  assert_true(fann_test_data(ann, data) < 0.001);
  assert_int_equal(FANN_NETTYPE_SHORTCUT, fann_get_network_type(ann));
  assert_int_equal(2, fann_get_num_input(ann));
  assert_int_equal(1, fann_get_num_output(ann));

  /* every hidden neuron is a layer of its own that is connected to all neurons before it */
  assert_true(num_hidden >= 1);
  assert_true(num_layers <= 16);
  fann_get_layer_array(ann, layers);
  assert_int_equal(2, layers[0]);
  for (unsigned int i = 1; i < num_layers; i++) assert_int_equal(1, layers[i]);
  assert_int_equal(4 + num_hidden, fann_get_total_neurons(ann));
  assert_int_equal(3 + num_hidden * (num_hidden + 7) / 2, fann_get_total_connections(ann));
}

static void test_cascadetrain_on_data(void **state) {
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();
  (void)state;

  fann_cascadetrain_on_data(ann, data, 10, 0, 0.001f);
  assert_true(fann_get_MSE(ann) < 0.001);
  assert_trained(ann, data);

  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_cascadetrain_on_file(void **state) {
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();
  (void)state;

  assert_int_equal(0, fann_save_train(data, FANN_TEST_TMP_FILE));
  fann_cascadetrain_on_file(ann, FANN_TEST_TMP_FILE, 10, 0, 0.001f);
  remove(FANN_TEST_TMP_FILE);
  assert_trained(ann, data);

  fann_destroy_train(data);
  fann_destroy(ann);
}

static void assert_cascadetrain_with_algorithm(enum fann_train_enum algorithm) {
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();

  fann_set_training_algorithm(ann, algorithm);
  fann_cascadetrain_on_data(ann, data, 10, 0, 0.001f);
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno((struct fann_error *)ann));
  assert_trained(ann, data);

  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_cascadetrain_quickprop(void **state) {
  (void)state;
  assert_cascadetrain_with_algorithm(FANN_TRAIN_QUICKPROP);
}

static void test_cascadetrain_sarprop(void **state) {
  (void)state;
  assert_cascadetrain_with_algorithm(FANN_TRAIN_SARPROP);
}

/* The weights are not updated one by one in cascade training. */
static void assert_cascadetrain_without_algorithm(enum fann_train_enum algorithm) {
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();

  fann_set_error_log((struct fann_error *)ann, NULL);
  fann_set_training_algorithm(ann, algorithm);
  fann_set_cascade_max_out_epochs(ann, 2);
  fann_set_cascade_max_cand_epochs(ann, 2);
  fann_cascadetrain_on_data(ann, data, 1, 0, 0.001f);
  assert_int_equal(FANN_E_CANT_USE_TRAIN_ALG, fann_get_errno((struct fann_error *)ann));

  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_cascadetrain_incremental(void **state) {
  (void)state;
  assert_cascadetrain_without_algorithm(FANN_TRAIN_INCREMENTAL);
}

static void test_cascadetrain_batch(void **state) {
  (void)state;
  assert_cascadetrain_without_algorithm(FANN_TRAIN_BATCH);
}

static void test_cascadetrain_adam(void **state) {
  (void)state;
  assert_cascadetrain_without_algorithm(FANN_TRAIN_ADAM);
}

/* What the callback has seen and the call that it stops the training at. */
struct callback_state {
  struct fann_train_data *data;
  unsigned int calls;
  unsigned int stop_call;
};

static int FANN_API count_calls_callback(struct fann *ann, struct fann_train_data *data,
                                         unsigned int max_neurons,
                                         unsigned int neurons_between_reports, float desired_error,
                                         unsigned int epochs) {
  struct callback_state *callback_state = fann_get_user_data(ann);

  (void)desired_error;
  assert_ptr_equal(callback_state->data, data);
  assert_int_equal(5, max_neurons);
  assert_int_equal(1, neurons_between_reports);
  assert_true(epochs >= 1);
  callback_state->calls++;
  return callback_state->calls == callback_state->stop_call ? -1 : 0;
}

static void test_cascadetrain_callback(void **state) {
  struct callback_state callback_state = {NULL, 0, 0};
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();
  (void)state;

  callback_state.data = data;
  fann_set_user_data(ann, &callback_state);
  fann_set_callback(ann, count_calls_callback);

  /* the error can not get below zero, so a neuron is added after each of the 5 calls */
  fann_cascadetrain_on_data(ann, data, 5, 1, -1.0f);
  assert_int_equal(5, callback_state.calls);
  assert_int_equal(9, fann_get_total_neurons(ann));
  fann_destroy(ann);

  /* no neuron is added after the call that stops the training */
  ann = create_network();
  callback_state.calls = 0;
  callback_state.stop_call = 3;
  fann_set_user_data(ann, &callback_state);
  fann_set_callback(ann, count_calls_callback);
  fann_cascadetrain_on_data(ann, data, 5, 1, -1.0f);
  assert_int_equal(3, callback_state.calls);
  assert_int_equal(6, fann_get_total_neurons(ann));

  fann_destroy_train(data);
  fann_destroy(ann);
}

/* Check that both networks give the same output for the XOR data. */
static void assert_same_output(struct fann *expected, struct fann *actual) {
  assert_non_null(actual);
  assert_int_equal(fann_get_total_neurons(expected), fann_get_total_neurons(actual));
  assert_int_equal(fann_get_total_connections(expected), fann_get_total_connections(actual));
  for (unsigned int i = 0; i < 4; i++) {
    const fann_type output = fann_run(expected, xor_input + 2 * i)[0];

    assert_fann_equal(output, fann_run(actual, xor_input + 2 * i)[0]);
  }
}

static void test_copy_and_save_after_cascadetrain(void **state) {
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();
  struct fann *other;
  (void)state;

  fann_cascadetrain_on_data(ann, data, 3, 0, -1.0f);
  assert_int_equal(7, fann_get_total_neurons(ann));

  other = fann_copy(ann);
  assert_same_output(ann, other);
  fann_destroy(other);

  assert_int_equal(0, fann_save(ann, FANN_TEST_TMP_FILE));
  other = fann_create_from_file(FANN_TEST_TMP_FILE);
  remove(FANN_TEST_TMP_FILE);
  assert_same_output(ann, other);

  /* the loaded network can be trained more, in both ways */
  fann_cascadetrain_on_data(other, data, 2, 0, -1.0f);
  assert_int_equal(9, fann_get_total_neurons(other));
  fann_train_on_data(other, data, 10, 0, -1.0f);
  fann_destroy(other);

  fann_destroy_train(data);
  fann_destroy(ann);
}

/* Train a network with the algorithm before and after it has grown by cascade training. */
static void assert_train_around_cascadetrain(enum fann_train_enum algorithm) {
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();
  struct fann *copy;

  fann_set_training_algorithm(ann, algorithm);
  fann_set_learning_rate(ann, 0.01f);
  fann_set_learning_momentum(ann, 0.5f);
  fann_train_on_data(ann, data, 5, 0, -1.0f);

  fann_set_training_algorithm(ann, FANN_TRAIN_RPROP);
  fann_cascadetrain_on_data(ann, data, 3, 0, -1.0f);
  assert_int_equal(7, fann_get_total_neurons(ann));
  assert_int_equal(18, fann_get_total_connections(ann));

  fann_set_training_algorithm(ann, algorithm);
  fann_train_on_data(ann, data, 5, 0, -1.0f);

  copy = fann_copy(ann);
  assert_same_output(ann, copy);
  fann_train_on_data(copy, data, 5, 0, -1.0f);

  fann_destroy(copy);
  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_train_incremental_around_cascadetrain(void **state) {
  (void)state;
  assert_train_around_cascadetrain(FANN_TRAIN_INCREMENTAL);
}

static void test_train_batch_around_cascadetrain(void **state) {
  (void)state;
  assert_train_around_cascadetrain(FANN_TRAIN_BATCH);
}

static void test_train_rprop_around_cascadetrain(void **state) {
  (void)state;
  assert_train_around_cascadetrain(FANN_TRAIN_RPROP);
}

static void test_train_quickprop_around_cascadetrain(void **state) {
  (void)state;
  assert_train_around_cascadetrain(FANN_TRAIN_QUICKPROP);
}

static void test_train_sarprop_around_cascadetrain(void **state) {
  (void)state;
  assert_train_around_cascadetrain(FANN_TRAIN_SARPROP);
}

static void test_train_adam_around_cascadetrain(void **state) {
  (void)state;
  assert_train_around_cascadetrain(FANN_TRAIN_ADAM);
}

static void test_cascadetrain_with_more_candidates(void **state) {
  enum fann_activationfunc_enum functions[] = {FANN_SIGMOID_SYMMETRIC, FANN_GAUSSIAN};
  fann_type steepnesses[] = {0.5, 1.0};
  struct fann_train_data *data = create_xor_data();
  struct fann *ann = create_network();
  struct fann *copy;
  (void)state;

  fann_set_cascade_activation_functions(ann, functions, 2);
  fann_set_cascade_activation_steepnesses(ann, steepnesses, 2);
  fann_set_cascade_num_candidate_groups(ann, 1);
  assert_int_equal(4, fann_get_cascade_num_candidates(ann));
  fann_cascadetrain_on_data(ann, data, 1, 0, -1.0f);
  assert_int_equal(5, fann_get_total_neurons(ann));
  assert_true(fann_get_activation_function(ann, 1, 0) == FANN_SIGMOID_SYMMETRIC ||
              fann_get_activation_function(ann, 1, 0) == FANN_GAUSSIAN);

  /* the next training has more candidates than the one before */
  fann_set_cascade_num_candidate_groups(ann, 4);
  assert_int_equal(16, fann_get_cascade_num_candidates(ann));
  copy = fann_copy(ann);
  assert_same_output(ann, copy);
  fann_cascadetrain_on_data(ann, data, 1, 0, -1.0f);
  assert_int_equal(6, fann_get_total_neurons(ann));
  fann_cascadetrain_on_data(copy, data, 1, 0, -1.0f);
  assert_int_equal(6, fann_get_total_neurons(copy));

  fann_destroy(copy);
  fann_destroy_train(data);
  fann_destroy(ann);
}

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_cascadetrain_on_data, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_on_file, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_quickprop, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_sarprop, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_incremental, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_batch, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_adam, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_callback, fann_test_setup),
      cmocka_unit_test_setup(test_copy_and_save_after_cascadetrain, fann_test_setup),
      cmocka_unit_test_setup(test_train_incremental_around_cascadetrain, fann_test_setup),
      cmocka_unit_test_setup(test_train_batch_around_cascadetrain, fann_test_setup),
      cmocka_unit_test_setup(test_train_rprop_around_cascadetrain, fann_test_setup),
      cmocka_unit_test_setup(test_train_quickprop_around_cascadetrain, fann_test_setup),
      cmocka_unit_test_setup(test_train_sarprop_around_cascadetrain, fann_test_setup),
      cmocka_unit_test_setup(test_train_adam_around_cascadetrain, fann_test_setup),
      cmocka_unit_test_setup(test_cascadetrain_with_more_candidates, fann_test_setup),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
