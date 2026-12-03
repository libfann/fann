/* Tests for creating, copying, saving and loading networks. */

#include "fann_test.h"

#define MAX_LAYERS 8
#define MAX_CONNECTIONS 256

/* Smallest, largest and average weight of a network, as real numbers. */
struct weight_stats {
  double min;
  double max;
  double avg;
};

static struct weight_stats get_weight_stats(struct fann *ann) {
  struct fann_connection connections[MAX_CONNECTIONS];
  unsigned int num_connections = fann_get_total_connections(ann);
  struct weight_stats stats;
  double scale = 1.0;
  double total;

#ifdef FIXEDFANN
  scale = fann_get_multiplier(ann);
#endif

  assert_true(num_connections > 0);
  assert_true(num_connections <= MAX_CONNECTIONS);
  fann_get_connection_array(ann, connections);

  stats.min = stats.max = total = connections[0].weight / scale;
  for (unsigned int i = 1; i < num_connections; i++) {
    double weight = connections[i].weight / scale;
    if (weight < stats.min) stats.min = weight;
    if (weight > stats.max) stats.max = weight;
    total += weight;
  }
  stats.avg = total / num_connections;
  return stats;
}

/* Check that the smallest, largest and average weight are roughly as given. */
static void assert_weights(struct fann *ann, double min, double max, double avg) {
  struct weight_stats stats = get_weight_stats(ann);

  assert_fann_near(min, stats.min, 0.05);
  assert_fann_near(max, stats.max, 0.05);
  assert_fann_near(avg, stats.avg, 0.5);
}

/* Check the weights of a network that has just been created. */
static void assert_initial_weights(struct fann *ann) {
#ifndef FIXEDFANN
  assert_weights(ann, -0.09, 0.09, 0.0);
#else
  /* Only the bias weights of a fixed point network can be negative, so the smallest weight is not
   * always close to the lower limit. */
  struct weight_stats stats = get_weight_stats(ann);

  assert_true(stats.min >= -0.1);
  assert_true(stats.max <= 0.1);
#endif
}

static void assert_structure(struct fann *ann, enum fann_nettype_enum type, unsigned int num_layers,
                             const unsigned int *layers, unsigned int neurons,
                             unsigned int connections) {
  unsigned int layers_res[MAX_LAYERS];

  assert_non_null(ann);
  assert_int_equal(type, fann_get_network_type(ann));
  assert_int_equal(num_layers, fann_get_num_layers(ann));
  assert_int_equal(layers[0], fann_get_num_input(ann));
  assert_int_equal(layers[num_layers - 1], fann_get_num_output(ann));

  assert_true(num_layers <= MAX_LAYERS);
  fann_get_layer_array(ann, layers_res);
  for (unsigned int i = 0; i < num_layers; i++) assert_int_equal(layers[i], layers_res[i]);

  assert_int_equal(neurons, fann_get_total_neurons(ann));
  assert_int_equal(connections, fann_get_total_connections(ann));
}

/* Check a new network and a copy of it, the network is destroyed at the end. */
static void assert_create_and_copy(struct fann *ann, enum fann_nettype_enum type,
                                   unsigned int num_layers, const unsigned int *layers,
                                   unsigned int neurons, unsigned int connections) {
  struct fann *copy;

  assert_structure(ann, type, num_layers, layers, neurons, connections);
  assert_initial_weights(ann);

  copy = fann_copy(ann);
  fann_destroy(ann);

  assert_structure(copy, type, num_layers, layers, neurons, connections);
  assert_initial_weights(copy);
  fann_destroy(copy);
}

static void test_create_standard(void **state) {
  const unsigned int layers[] = {2, 3, 4};
  (void)state;

  assert_create_and_copy(fann_create_standard(3, 2, 3, 4), FANN_NETTYPE_LAYER, 3, layers, 11, 25);
}

static void test_create_standard_array(void **state) {
  const unsigned int layers[] = {2, 3, 4, 5};
  (void)state;

  assert_create_and_copy(fann_create_standard_array(4, layers), FANN_NETTYPE_LAYER, 4, layers, 17,
                         50);
}

static void test_create_sparse(void **state) {
  const unsigned int layers[] = {2, 3, 4, 5};
  (void)state;

  assert_create_and_copy(fann_create_sparse(0.5f, 4, 2, 3, 4, 5), FANN_NETTYPE_LAYER, 4, layers, 17,
                         31);
}

static void test_create_sparse_array(void **state) {
  const unsigned int layers[] = {2, 3, 4, 5};
  (void)state;

  assert_create_and_copy(fann_create_sparse_array(0.5f, 4, layers), FANN_NETTYPE_LAYER, 4, layers,
                         17, 31);
}

static void test_create_sparse_array_with_minimal_connectivity(void **state) {
  const unsigned int layers[] = {2, 2, 2};
  (void)state;

  assert_create_and_copy(fann_create_sparse_array(0.01f, 3, layers), FANN_NETTYPE_LAYER, 3, layers,
                         8, 8);
}

static void test_create_shortcut(void **state) {
  const unsigned int layers[] = {2, 3, 4, 5};
  (void)state;

  assert_create_and_copy(fann_create_shortcut(4, 2, 3, 4, 5), FANN_NETTYPE_SHORTCUT, 4, layers, 15,
                         83);
}

static void test_create_shortcut_array(void **state) {
  const unsigned int layers[] = {2, 3, 4, 5};
  (void)state;

  assert_create_and_copy(fann_create_shortcut_array(4, layers), FANN_NETTYPE_SHORTCUT, 4, layers,
                         15, 83);
}

static void test_create_from_file(void **state) {
  const unsigned int layers[] = {2, 3, 4};
  struct fann *saved = fann_create_standard(3, 2, 3, 4);
  (void)state;

  assert_non_null(saved);
  assert_int_equal(0, fann_save(saved, FANN_TEST_TMP_FILE));
  fann_destroy(saved);

  assert_create_and_copy(fann_create_from_file(FANN_TEST_TMP_FILE), FANN_NETTYPE_LAYER, 3, layers,
                         11, 25);
  remove(FANN_TEST_TMP_FILE);
}

static void test_randomize_weights(void **state) {
  struct fann *ann = fann_create_standard(2, 20, 10);
  (void)state;

  assert_non_null(ann);
  fann_randomize_weights(ann, FANN_NUM(-1.0), FANN_NUM(1.0));
  assert_weights(ann, -1.0, 1.0, 0.0);
  fann_destroy(ann);
}

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_create_standard, fann_test_setup),
      cmocka_unit_test_setup(test_create_standard_array, fann_test_setup),
      cmocka_unit_test_setup(test_create_sparse, fann_test_setup),
      cmocka_unit_test_setup(test_create_sparse_array, fann_test_setup),
      cmocka_unit_test_setup(test_create_sparse_array_with_minimal_connectivity, fann_test_setup),
      cmocka_unit_test_setup(test_create_shortcut, fann_test_setup),
      cmocka_unit_test_setup(test_create_shortcut_array, fann_test_setup),
      cmocka_unit_test_setup(test_create_from_file, fann_test_setup),
      cmocka_unit_test_setup(test_randomize_weights, fann_test_setup),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
