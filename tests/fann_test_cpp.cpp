/*
 * Test of the C++ wrapper.
 *
 * The library itself is covered by the C tests, so this only checks what the wrapper adds on top
 * of the C API: the constructors, the ownership of the wrapped structures and the forwarding of
 * callbacks. It needs no test framework, a failed check is reported and makes the program fail.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "doublefann.h"
#include "fann_cpp.h"

/* File that a test can write to, the build makes it unique for each test executable. */
#ifndef FANN_TEST_TMP_FILE
#define FANN_TEST_TMP_FILE "fann_test_cpp.tmp"
#endif

using namespace FANN;

static const char *current_test = "";
static int failures = 0;

#define CHECK(condition)                                                                      \
  do {                                                                                        \
    if (!(condition)) {                                                                       \
      std::fprintf(stderr, "%s:%d: %s: check failed: %s\n", __FILE__, __LINE__, current_test, \
                   #condition);                                                               \
      failures++;                                                                             \
    }                                                                                         \
  } while (0)

#define RUN(test)                               \
  do {                                          \
    current_test = #test;                       \
    /* make the initial weights reproducible */ \
    srand(0);                                   \
    fann_disable_seed_rand();                   \
    test();                                     \
  } while (0)

static fann_type xor_input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
static fann_type xor_output[] = {0.0, 1.0, 1.0, 0.0};

static void check_structure(neural_net &net, network_type_enum type,
                            const std::vector<unsigned int> &layers, unsigned int neurons,
                            unsigned int connections) {
  CHECK(net.get_network_type() == type);
  CHECK(net.get_num_layers() == layers.size());
  CHECK(net.get_total_neurons() == neurons);
  CHECK(net.get_total_connections() == connections);

  if (net.get_num_layers() == layers.size()) {
    std::vector<unsigned int> layers_res(layers.size());
    net.get_layer_array(layers_res.data());
    CHECK(layers_res == layers);
  }
}

static std::vector<fann_type> get_weights(neural_net &net) {
  std::vector<connection> connections(net.get_total_connections());
  std::vector<fann_type> weights;

  net.get_connection_array(connections.data());
  for (const connection &c : connections) weights.push_back(c.weight);
  return weights;
}

/* The wrapper passes the values of its enums straight to the C API. */
#define CHECK_ENUM(wrapper_value, c_value) \
  CHECK(static_cast<int>(wrapper_value) == static_cast<int>(c_value))

static void test_enum_values() {
  CHECK_ENUM(LINEAR, FANN_LINEAR);
  CHECK_ENUM(THRESHOLD, FANN_THRESHOLD);
  CHECK_ENUM(THRESHOLD_SYMMETRIC, FANN_THRESHOLD_SYMMETRIC);
  CHECK_ENUM(SIGMOID, FANN_SIGMOID);
  CHECK_ENUM(SIGMOID_STEPWISE, FANN_SIGMOID_STEPWISE);
  CHECK_ENUM(SIGMOID_SYMMETRIC, FANN_SIGMOID_SYMMETRIC);
  CHECK_ENUM(SIGMOID_SYMMETRIC_STEPWISE, FANN_SIGMOID_SYMMETRIC_STEPWISE);
  CHECK_ENUM(GAUSSIAN, FANN_GAUSSIAN);
  CHECK_ENUM(GAUSSIAN_SYMMETRIC, FANN_GAUSSIAN_SYMMETRIC);
  CHECK_ENUM(GAUSSIAN_STEPWISE, FANN_GAUSSIAN_STEPWISE);
  CHECK_ENUM(ELLIOT, FANN_ELLIOT);
  CHECK_ENUM(ELLIOT_SYMMETRIC, FANN_ELLIOT_SYMMETRIC);
  CHECK_ENUM(LINEAR_PIECE, FANN_LINEAR_PIECE);
  CHECK_ENUM(LINEAR_PIECE_SYMMETRIC, FANN_LINEAR_PIECE_SYMMETRIC);
  CHECK_ENUM(SIN_SYMMETRIC, FANN_SIN_SYMMETRIC);
  CHECK_ENUM(COS_SYMMETRIC, FANN_COS_SYMMETRIC);
  CHECK_ENUM(SIN, FANN_SIN);
  CHECK_ENUM(COS, FANN_COS);
  CHECK_ENUM(LINEAR_PIECE_RECT, FANN_LINEAR_PIECE_RECT);
  CHECK_ENUM(LINEAR_PIECE_RECT_LEAKY, FANN_LINEAR_PIECE_RECT_LEAKY);

  CHECK_ENUM(TRAIN_INCREMENTAL, FANN_TRAIN_INCREMENTAL);
  CHECK_ENUM(TRAIN_BATCH, FANN_TRAIN_BATCH);
  CHECK_ENUM(TRAIN_RPROP, FANN_TRAIN_RPROP);
  CHECK_ENUM(TRAIN_QUICKPROP, FANN_TRAIN_QUICKPROP);
  CHECK_ENUM(TRAIN_SARPROP, FANN_TRAIN_SARPROP);
  CHECK_ENUM(TRAIN_ADAM, FANN_TRAIN_ADAM);

  CHECK_ENUM(ERRORFUNC_LINEAR, FANN_ERRORFUNC_LINEAR);
  CHECK_ENUM(ERRORFUNC_TANH, FANN_ERRORFUNC_TANH);

  CHECK_ENUM(STOPFUNC_MSE, FANN_STOPFUNC_MSE);
  CHECK_ENUM(STOPFUNC_BIT, FANN_STOPFUNC_BIT);

  CHECK_ENUM(LAYER, FANN_NETTYPE_LAYER);
  CHECK_ENUM(SHORTCUT, FANN_NETTYPE_SHORTCUT);
}

static void test_constructors() {
  const std::vector<unsigned int> three_layers{2, 3, 4};
  const std::vector<unsigned int> four_layers{2, 3, 4, 5};

  neural_net standard(LAYER, 3, 2, 3, 4);
  check_structure(standard, LAYER, three_layers, 11, 25);

  neural_net standard_array(LAYER, 4, four_layers.data());
  check_structure(standard_array, LAYER, four_layers, 17, 50);

  neural_net standard_iterators(LAYER, four_layers.begin(), four_layers.end());
  check_structure(standard_iterators, LAYER, four_layers, 17, 50);

  neural_net sparse(0.5f, 4, 2, 3, 4, 5);
  check_structure(sparse, LAYER, four_layers, 17, 31);

  neural_net sparse_array(0.5f, 4, four_layers.data());
  check_structure(sparse_array, LAYER, four_layers, 17, 31);

  neural_net shortcut(SHORTCUT, 4, 2, 3, 4, 5);
  check_structure(shortcut, SHORTCUT, four_layers, 15, 83);

  neural_net shortcut_array(SHORTCUT, 4, four_layers.data());
  check_structure(shortcut_array, SHORTCUT, four_layers, 15, 83);

  neural_net shortcut_iterators(SHORTCUT, four_layers.begin(), four_layers.end());
  check_structure(shortcut_iterators, SHORTCUT, four_layers, 15, 83);

  CHECK(standard.save(FANN_TEST_TMP_FILE));
  neural_net from_file(std::string(FANN_TEST_TMP_FILE));
  check_structure(from_file, LAYER, three_layers, 11, 25);
  CHECK(get_weights(from_file) == get_weights(standard));
  std::remove(FANN_TEST_TMP_FILE);
}

static void test_create_methods() {
  const std::vector<unsigned int> three_layers{2, 3, 4};
  const std::vector<unsigned int> four_layers{2, 3, 4, 5};
  neural_net net;

  CHECK(net.get_num_layers() == 0);

  /* each create method replaces the network made by the previous one */
  CHECK(net.create_standard(3, 2, 3, 4));
  check_structure(net, LAYER, three_layers, 11, 25);

  CHECK(net.create_standard_array(4, four_layers.data()));
  check_structure(net, LAYER, four_layers, 17, 50);

  CHECK(net.create_sparse(0.5f, 4, 2, 3, 4, 5));
  check_structure(net, LAYER, four_layers, 17, 31);

  CHECK(net.create_sparse_array(0.5f, 4, four_layers.data()));
  check_structure(net, LAYER, four_layers, 17, 31);

  CHECK(net.create_shortcut(4, 2, 3, 4, 5));
  check_structure(net, SHORTCUT, four_layers, 15, 83);

  CHECK(net.create_shortcut_array(4, four_layers.data()));
  check_structure(net, SHORTCUT, four_layers, 15, 83);

  neural_net saved(LAYER, 3, 2, 3, 4);
  CHECK(saved.save(FANN_TEST_TMP_FILE));
  CHECK(net.create_from_file(FANN_TEST_TMP_FILE));
  check_structure(net, LAYER, three_layers, 11, 25);
  std::remove(FANN_TEST_TMP_FILE);

  net.destroy();
  CHECK(net.get_num_layers() == 0);
  /* destroying an empty network does nothing */
  net.destroy();
}

static void test_network_copy() {
  const std::vector<unsigned int> three_layers{2, 3, 4};
  neural_net *original = new neural_net(LAYER, 3, 2, 3, 4);
  neural_net copy(*original);
  const std::vector<fann_type> weights = get_weights(*original);

  check_structure(copy, LAYER, three_layers, 11, 25);
  CHECK(get_weights(copy) == weights);

  /* the copy owns its own network */
  original->randomize_weights(2.0, 3.0);
  CHECK(get_weights(*original) != weights);
  CHECK(get_weights(copy) == weights);
  delete original;
  check_structure(copy, LAYER, three_layers, 11, 25);
  CHECK(get_weights(copy) == weights);

  neural_net empty;
  neural_net empty_copy(empty);
  CHECK(empty_copy.get_num_layers() == 0);
}

static void test_network_copy_from_struct() {
  const std::vector<unsigned int> three_layers{2, 3, 4};
  struct fann *original = fann_create_standard(3, 2, 3, 4);
  /* construct the network in memory that is not zero to catch members that are not initialized */
  alignas(neural_net) unsigned char storage[sizeof(neural_net)];
  std::memset(storage, 0xff, sizeof(storage));
  neural_net *copy = new (storage) neural_net(original);

  /* the copy owns its own network */
  fann_destroy(original);
  check_structure(*copy, LAYER, three_layers, 11, 25);
  copy->~neural_net();
}

static void test_training_data_ownership() {
  training_data *original = new training_data();
  original->set_train_data(4, 2, xor_input, 1, xor_output);
  CHECK(original->length_train_data() == 4);

  /* the copy owns its own data */
  training_data copy(*original);
  original->get_input()[3][0] = 5.0;
  delete original;
  CHECK(copy.length_train_data() == 4);
  CHECK(copy.num_input_train_data() == 2);
  CHECK(copy.num_output_train_data() == 1);
  CHECK(copy.get_input()[3][0] == 1.0);
  CHECK(copy.get_output()[2][0] == 1.0);

  /* these replace the wrapped data, also when the data is combined with itself */
  copy.merge_train_data(copy);
  CHECK(copy.length_train_data() == 8);
  copy.subset_train_data(2, 5);
  CHECK(copy.length_train_data() == 5);
  CHECK(copy.get_input()[1][0] == 1.0);
  copy.set_train_data(4, 2, xor_input, 1, xor_output);
  CHECK(copy.length_train_data() == 4);

  copy.destroy_train();
  CHECK(copy.length_train_data() == 0);
  /* destroying empty data does nothing */
  copy.destroy_train();

  training_data empty_copy(copy);
  CHECK(empty_copy.length_train_data() == 0);
}

struct callback_log {
  neural_net *net;
  unsigned int calls;
  unsigned int last_epoch;
  unsigned int data_length;
  unsigned int stop_at_epoch;
};

static int log_callback(neural_net &net, training_data &train, unsigned int max_epochs,
                        unsigned int epochs_between_reports, float desired_error,
                        unsigned int epochs, void *user_data) {
  callback_log *log = static_cast<callback_log *>(user_data);
  (void)max_epochs;
  (void)epochs_between_reports;
  (void)desired_error;

  log->net = &net;
  log->calls++;
  log->last_epoch = epochs;
  log->data_length = train.length_train_data();
  return epochs == log->stop_at_epoch ? -1 : 0;
}

static void test_training_callback() {
  neural_net net(LAYER, 3, 2, 3, 1);
  training_data data;
  callback_log first = {NULL, 0, 0, 0, 0};
  callback_log second = {NULL, 0, 0, 0, 3};

  data.set_train_data(4, 2, xor_input, 1, xor_output);

  /* the callback gets the wrapper objects and the user data, and is called for every report */
  net.set_callback(log_callback, &first);
  net.train_on_data(data, 5, 1, 0.0f);
  CHECK(first.net == &net);
  CHECK(first.calls == 5);
  CHECK(first.last_epoch == 5);
  CHECK(first.data_length == 4);
  /* the training data passed to the callback is not destroyed with its wrapper */
  CHECK(data.length_train_data() == 4);

  /* setting another callback replaces the first one, and returning -1 stops the training */
  net.set_callback(log_callback, &second);
  net.train_on_data(data, 5, 1, 0.0f);
  CHECK(first.calls == 5);
  CHECK(second.net == &net);
  CHECK(second.calls == 3);
  CHECK(second.last_epoch == 3);

  /* no callback is called once it is removed */
  net.set_callback(NULL, NULL);
  net.train_on_data(data, 5, 0, 0.0f);
  CHECK(first.calls == 5);
  CHECK(second.calls == 3);
}

static void test_network_copy_with_callback() {
  neural_net *original = new neural_net(LAYER, 3, 2, 3, 1);
  training_data data;
  callback_log log = {NULL, 0, 0, 0, 0};

  data.set_train_data(4, 2, xor_input, 1, xor_output);
  original->set_callback(log_callback, &log);

  /* the copy has the same callback and user data but the callback gets the copy */
  neural_net copy(*original);
  copy.train_on_data(data, 2, 1, 0.0f);
  CHECK(log.net == &copy);
  CHECK(log.calls == 2);

  original->train_on_data(data, 2, 1, 0.0f);
  CHECK(log.net == original);
  CHECK(log.calls == 4);

  /* the callback of the copy still works once the original is gone */
  delete original;
  copy.train_on_data(data, 2, 1, 0.0f);
  CHECK(log.net == &copy);
  CHECK(log.calls == 6);
}

static void FANN_API fill_train_data(unsigned int pos, unsigned int num_input,
                                     unsigned int num_output, fann_type *input, fann_type *output) {
  for (unsigned int i = 0; i < num_input; i++) input[i] = pos + 0.5;
  for (unsigned int i = 0; i < num_output; i++) output[i] = pos + 0.25;
}

static void test_training_data_callback() {
  training_data data;

  data.create_train_from_callback(3, 2, 1, fill_train_data);
  CHECK(data.length_train_data() == 3);
  CHECK(data.num_input_train_data() == 2);
  CHECK(data.num_output_train_data() == 1);
  for (unsigned int i = 0; i < data.length_train_data(); i++) {
    CHECK(data.get_train_input(i)[0] == i + 0.5);
    CHECK(data.get_train_input(i)[1] == i + 0.5);
    CHECK(data.get_train_output(i)[0] == i + 0.25);
  }
}

static void test_network_assignment() {
  const std::vector<unsigned int> two_layers{5, 1};
  const std::vector<unsigned int> three_layers{2, 3, 1};
  neural_net *original = new neural_net(LAYER, 3, 2, 3, 1);
  neural_net assigned(LAYER, 2, 5, 1);
  const std::vector<fann_type> weights = get_weights(*original);
  training_data data;
  callback_log original_log = {NULL, 0, 0, 0, 0};
  callback_log assigned_log = {NULL, 0, 0, 0, 0};

  data.set_train_data(4, 2, xor_input, 1, xor_output);
  original->set_callback(log_callback, &original_log);
  assigned.set_callback(log_callback, &assigned_log);
  check_structure(assigned, LAYER, two_layers, 7, 6);

  /* the network and its callback are replaced by copies of the ones of the original */
  assigned = *original;
  check_structure(assigned, LAYER, three_layers, 8, 13);
  CHECK(get_weights(assigned) == weights);
  assigned.train_on_data(data, 2, 1, 0.0f);
  CHECK(assigned_log.calls == 0);
  CHECK(original_log.net == &assigned);
  CHECK(original_log.calls == 2);

  /* assigning a network to itself changes nothing */
  const std::vector<fann_type> trained_weights = get_weights(assigned);
  neural_net &same = assigned;
  assigned = same;
  check_structure(assigned, LAYER, three_layers, 8, 13);
  CHECK(get_weights(assigned) == trained_weights);

  /* the assigned network owns its own network and callback information */
  CHECK(get_weights(*original) == weights);
  delete original;
  assigned.train_on_data(data, 2, 1, 0.0f);
  CHECK(original_log.net == &assigned);
  CHECK(original_log.calls == 4);

  neural_net empty;
  assigned = empty;
  CHECK(assigned.get_num_layers() == 0);
}

static void test_training_data_assignment() {
  training_data *original = new training_data();
  training_data assigned;

  original->set_train_data(4, 2, xor_input, 1, xor_output);
  assigned.create_train_from_callback(3, 2, 1, fill_train_data);
  CHECK(assigned.length_train_data() == 3);

  /* the data is replaced by a copy of the data of the original */
  assigned = *original;
  CHECK(assigned.length_train_data() == 4);
  CHECK(assigned.get_input()[3][0] == 1.0);

  /* assigning data to itself changes nothing */
  training_data &same = assigned;
  assigned = same;
  CHECK(assigned.length_train_data() == 4);
  CHECK(assigned.get_input()[3][0] == 1.0);

  /* the assigned data owns its own data */
  original->get_input()[3][0] = 5.0;
  delete original;
  CHECK(assigned.length_train_data() == 4);
  CHECK(assigned.get_input()[3][0] == 1.0);

  training_data empty;
  assigned = empty;
  CHECK(assigned.length_train_data() == 0);
}

/* Set a parameter to a value that is not its default and read it back. */
#define CHECK_PARAM(name, value)        \
  do {                                  \
    CHECK(net.get_##name() != (value)); \
    net.set_##name(value);              \
    CHECK(net.get_##name() == (value)); \
  } while (0)

static void test_parameters() {
  neural_net net(LAYER, 3, 2, 3, 1);

  CHECK_PARAM(training_algorithm, TRAIN_QUICKPROP);
  CHECK_PARAM(train_error_function, ERRORFUNC_LINEAR);
  CHECK_PARAM(train_stop_function, STOPFUNC_BIT);
  CHECK_PARAM(learning_rate, 0.25f);
  CHECK_PARAM(learning_momentum, 0.125f);
  CHECK_PARAM(bit_fail_limit, 0.5);
  CHECK_PARAM(quickprop_decay, -0.002f);
  CHECK_PARAM(quickprop_mu, 1.5f);
  CHECK_PARAM(rprop_increase_factor, 1.3f);
  CHECK_PARAM(rprop_decrease_factor, 0.25f);
  CHECK_PARAM(rprop_delta_min, 0.001f);
  CHECK_PARAM(rprop_delta_max, 40.0f);
  CHECK_PARAM(rprop_delta_zero, 0.2f);
  CHECK_PARAM(sarprop_weight_decay_shift, -5.5f);
  CHECK_PARAM(sarprop_step_error_threshold_factor, 0.2f);
  CHECK_PARAM(sarprop_step_error_shift, 1.5f);
  CHECK_PARAM(sarprop_temperature, 0.02f);
  CHECK_PARAM(adam_beta1, 0.8f);
  CHECK_PARAM(adam_beta2, 0.99f);
  CHECK_PARAM(adam_epsilon, 1e-6f);
  CHECK_PARAM(cascade_output_change_fraction, 0.02f);
  CHECK_PARAM(cascade_output_stagnation_epochs, 10u);
  CHECK_PARAM(cascade_candidate_change_fraction, 0.03f);
  CHECK_PARAM(cascade_candidate_stagnation_epochs, 11u);
  CHECK_PARAM(cascade_weight_multiplier, 0.5);
  CHECK_PARAM(cascade_candidate_limit, 500.0);
  CHECK_PARAM(cascade_max_out_epochs, 140u);
  CHECK_PARAM(cascade_max_cand_epochs, 130u);
  CHECK_PARAM(cascade_num_candidate_groups, 3u);

  /* the other parameters have kept their values */
  CHECK(net.get_rprop_delta_max() == 40.0f);
  CHECK(net.get_sarprop_weight_decay_shift() == -5.5f);
  CHECK(net.get_sarprop_step_error_threshold_factor() == 0.2f);
  CHECK(net.get_sarprop_step_error_shift() == 1.5f);
}

static void test_train_with_adam() {
  neural_net net(LAYER, 3, 2, 8, 1);
  training_data data;

  data.set_train_data(4, 2, xor_input, 1, xor_output);
  net.set_activation_function_hidden(SIGMOID_SYMMETRIC);
  net.set_training_algorithm(TRAIN_ADAM);
  net.set_learning_rate(0.01f);
  net.train_on_data(data, 5000, 0, 0.001f);
  CHECK(net.get_MSE() < 0.001f);
}

static void test_error_string() {
  neural_net net(LAYER, 3, 2, 3, 1);

  net.set_error_log(NULL);
  CHECK(net.get_errno() == FANN_E_NO_ERROR);
  CHECK(net.get_errstr() == "");

  /* the network does not have this layer */
  CHECK(net.get_activation_steepness(5, 0) == -1);
  CHECK(net.get_errno() == FANN_E_INDEX_OUT_OF_BOUND);
  CHECK(net.get_errstr() == "Index 5 is out of bound.\n");
  CHECK(net.get_errno() == FANN_E_NO_ERROR);
  CHECK(net.get_errstr() == "");
}

int main() {
  RUN(test_enum_values);
  RUN(test_constructors);
  RUN(test_create_methods);
  RUN(test_network_copy);
  RUN(test_network_copy_from_struct);
  RUN(test_training_data_ownership);
  RUN(test_training_callback);
  RUN(test_network_copy_with_callback);
  RUN(test_training_data_callback);
  RUN(test_network_assignment);
  RUN(test_training_data_assignment);
  RUN(test_parameters);
  RUN(test_train_with_adam);
  RUN(test_error_string);

  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return EXIT_FAILURE;
  }

  std::printf("All C++ wrapper tests passed\n");
  return EXIT_SUCCESS;
}
