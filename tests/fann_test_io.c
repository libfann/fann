/* Tests for the file formats of networks and training data. */

#include <string.h>

#include "fann_test.h"

#define MAX_FILE_SIZE 8192

#ifdef FIXEDFANN
#define VERSION_PREFIX "FANN_FIX_"
#else
#define VERSION_PREFIX "FANN_FLO_"
#endif

/* Keep the errors that the tests cause on purpose out of the output. */
static int quiet_setup(void **state) {
  fann_set_error_log(NULL, NULL);
  return fann_test_setup(state);
}

static int quiet_teardown(void **state) {
  (void)state;
  fann_set_error_log(NULL, stderr);
  remove(FANN_TEST_TMP_FILE);
  return 0;
}

/* Read the test file as a string and return its length. */
static size_t read_file(char *content) {
  FILE *file = fopen(FANN_TEST_TMP_FILE, "r");
  size_t length;

  assert_non_null(file);
  length = fread(content, 1, MAX_FILE_SIZE - 1, file);
  assert_true(feof(file));
  content[length] = '\0';
  fclose(file);
  return length;
}

static void write_file(const char *content, size_t length) {
  FILE *file = fopen(FANN_TEST_TMP_FILE, "w");

  assert_non_null(file);
  assert_int_equal(length, fwrite(content, 1, length, file));
  fclose(file);
}

/* Replace the first place where the test file has the text from. */
static void replace_in_file(const char *from, const char *to) {
  char content[MAX_FILE_SIZE];
  size_t length = read_file(content);
  char *found = strstr(content, from);
  FILE *file;

  assert_non_null(found);
  file = fopen(FANN_TEST_TMP_FILE, "w");
  assert_non_null(file);
  fwrite(content, 1, (size_t)(found - content), file);
  fwrite(to, 1, strlen(to), file);
  found += strlen(from);
  fwrite(found, 1, length - (size_t)(found - content), file);
  fclose(file);
}

/* Remove the line of the test file that starts with the text. */
static void remove_line_from_file(const char *start) {
  char line[MAX_FILE_SIZE];
  char content[MAX_FILE_SIZE];
  char *found, *end;

  read_file(content);
  found = strstr(content, start);
  assert_non_null(found);
  assert_true(found == content || found[-1] == '\n');
  end = strchr(found, '\n');
  assert_non_null(end);

  memcpy(line, found, (size_t)(end - found) + 1);
  line[end - found + 1] = '\0';
  replace_in_file(line, "");
}

/*
 * A network with two inputs, two hidden neurons and one output that gives about -0.4935 for the
 * input 0.5 and -0.5. Fixed point networks use a rough approximation of the sigmoid function, so
 * they give about -0.428.
 */
static const double known_weights[] = {1, 2, -1, 0.5, -0.5, 0.25, 1, -1, 0.5};

#ifdef FIXEDFANN
#define KNOWN_OUTPUT -0.428
#define KNOWN_OUTPUT_EPSILON 0.005
#else
#define KNOWN_OUTPUT -0.493506
#define KNOWN_OUTPUT_EPSILON 1e-6
#endif

static struct fann *create_known_network(void) {
  fann_type weights[9];
  struct fann *ann = fann_create_standard(3, 2, 2, 1);

  assert_non_null(ann);
  assert_int_equal(9, fann_get_total_connections(ann));
  for (int i = 0; i < 9; i++) weights[i] = FANN_NUM(known_weights[i]);
  fann_set_weights(ann, weights);

  fann_set_activation_function_hidden(ann, FANN_SIGMOID_SYMMETRIC);
  fann_set_activation_steepness_hidden(ann, FANN_NUM(0.5));
  fann_set_activation_function_output(ann, FANN_LINEAR);
  fann_set_activation_steepness_output(ann, FANN_NUM(1.0));
  return ann;
}

/* Check a network that should be like the one of create_known_network and destroy it. */
static void assert_known_network(struct fann *ann) {
  unsigned int layers[3];
  fann_type weights[9], input[2];
  double one = 1.0;

  assert_non_null(ann);
#ifdef FIXEDFANN
  one = fann_get_multiplier(ann);
#endif

  assert_int_equal(FANN_NETTYPE_LAYER, fann_get_network_type(ann));
  assert_int_equal(3, fann_get_num_layers(ann));
  fann_get_layer_array(ann, layers);
  assert_int_equal(2, layers[0]);
  assert_int_equal(2, layers[1]);
  assert_int_equal(1, layers[2]);

  assert_int_equal(9, fann_get_total_connections(ann));
  fann_get_weights(ann, weights);
  for (int i = 0; i < 9; i++) assert_fann_equal(known_weights[i], weights[i] / one);

  for (int i = 0; i < 2; i++) {
    assert_int_equal(FANN_SIGMOID_SYMMETRIC, fann_get_activation_function(ann, 1, i));
    assert_fann_equal(0.5, fann_get_activation_steepness(ann, 1, i) / one);
  }
  assert_int_equal(FANN_LINEAR, fann_get_activation_function(ann, 2, 0));
  assert_fann_equal(1.0, fann_get_activation_steepness(ann, 2, 0) / one);

  input[0] = (fann_type)(0.5 * one);
  input[1] = (fann_type)(-0.5 * one);
  assert_fann_near(KNOWN_OUTPUT, fann_run(ann, input)[0] / one, KNOWN_OUTPUT_EPSILON);
  fann_destroy(ann);
}

static void save_known_network(void) {
  struct fann *ann = create_known_network();

  assert_int_equal(0, fann_save(ann, FANN_TEST_TMP_FILE));
  fann_destroy(ann);
}

static void test_save_and_load(void **state) {
  (void)state;

  save_known_network();
  assert_known_network(fann_create_from_file(FANN_TEST_TMP_FILE));
}

static void test_load_missing_file(void **state) {
  (void)state;

  remove(FANN_TEST_TMP_FILE);
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));
}

static void test_save_to_missing_directory(void **state) {
  struct fann *ann = create_known_network();
  (void)state;

  assert_int_equal(-1, fann_save(ann, FANN_TEST_TMP_FILE ".missing/file"));
  assert_int_equal(FANN_E_CANT_OPEN_CONFIG_W, fann_get_errno((struct fann_error *)ann));
  fann_destroy(ann);
}

static void test_load_wrong_version(void **state) {
  (void)state;

  save_known_network();
  replace_in_file(VERSION_PREFIX "2.2\n", VERSION_PREFIX "9.9\n");
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));

  /* a file of the other kind of library */
  save_known_network();
#ifdef FIXEDFANN
  replace_in_file(VERSION_PREFIX "2.2\n", "FANN_FLO_2.2\n");
#else
  replace_in_file(VERSION_PREFIX "2.2\n", "FANN_FIX_2.2\n");
#endif
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));
}

static void test_load_invalid_layers(void **state) {
  (void)state;

  save_known_network();
  replace_in_file("num_layers=3\n", "num_layers=0\n");
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));

  save_known_network();
  replace_in_file("num_layers=3\n", "num_layers=1\n");
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));

  save_known_network();
  replace_in_file("layer_sizes=3 3 2 \n", "layer_sizes=3 0 2 \n");
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));

  save_known_network();
  replace_in_file("layer_sizes=3 3 2 \n", "layer_sizes=3 3 \n");
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));
}

static void test_load_truncated_file(void **state) {
  char content[MAX_FILE_SIZE];
  struct fann *ann = create_known_network();
  size_t length, last_connection;
  (void)state;

#ifndef FIXEDFANN
  {
    fann_type input[] = {0.0, 1.0, 2.0, 5.0};
    fann_type output[] = {1.0, 3.0};
    struct fann_train_data *data = fann_create_train_array(2, 2, input, 1, output);

    /* this adds the scaling parameters to the file */
    assert_non_null(data);
    assert_int_equal(0, fann_set_scaling_params(ann, data, -1.0f, 1.0f, 0.0f, 1.0f));
    fann_destroy_train(data);
  }
#endif
  assert_int_equal(0, fann_save(ann, FANN_TEST_TMP_FILE));
  fann_destroy(ann);

  length = read_file(content);
  last_connection = (size_t)(strrchr(content, '(') - content);

  /* no part of the file can be read as a network, the weight is what the last connection has */
  for (size_t i = 0; i <= last_connection; i++) {
    write_file(content, i);
    ann = fann_create_from_file(FANN_TEST_TMP_FILE);
    if (ann != NULL) {
      fann_destroy(ann);
      fail_msg("the first %u of %u characters were read as a network", (unsigned int)i,
               (unsigned int)length);
    }
  }

  write_file(content, length);
  assert_known_network(fann_create_from_file(FANN_TEST_TMP_FILE));
}

/* Files that were saved by older versions do not have the parameters of the Adam algorithm. */
static void assert_load_previous_version(const char *version, int has_scale_line) {
  struct fann *ann = create_known_network();

  fann_set_adam_beta1(ann, 0.5f);
  assert_int_equal(0, fann_save(ann, FANN_TEST_TMP_FILE));
  fann_destroy(ann);

  replace_in_file(VERSION_PREFIX "2.2\n", version);
  remove_line_from_file("adam_beta1=");
  remove_line_from_file("adam_beta2=");
  remove_line_from_file("adam_epsilon=");
#ifndef FIXEDFANN
  if (!has_scale_line) remove_line_from_file("scale_included=");
#else
  (void)has_scale_line;
#endif

  ann = fann_create_from_file(FANN_TEST_TMP_FILE);
  assert_non_null(ann);
  assert_fann_near(0.9, fann_get_adam_beta1(ann), 1e-6);
  assert_fann_near(0.999, fann_get_adam_beta2(ann), 1e-6);
  assert_known_network(ann);
}

static void test_load_version_2_1(void **state) {
  (void)state;
  assert_load_previous_version(VERSION_PREFIX "2.1\n", 1);
}

static void test_load_version_2_0(void **state) {
  (void)state;
  assert_load_previous_version(VERSION_PREFIX "2.0\n", 0);
}

static void test_load_version_1_1(void **state) {
  /* the parameters, the sizes of the layers with their bias neurons, the number of connections of
   * each neuron and the connections */
#ifdef FIXEDFANN
  const char *content =
      "FANN_FIX_1.1\n13\n3 0.7 1.0 0 5 0 4096 8192\n3 3 2 \n0 0 0 3 3 0 3 0 \n"
      "(0 8192) (1 16384) (2 -8192) (0 4096) (1 -4096) (2 2048) (3 8192) (4 -8192) (5 4096) \n";
#else
  const char *content =
      "FANN_FLO_1.1\n3 0.7 1.0 0 5 0 0.5 1.0\n3 3 2 \n0 0 0 3 3 0 3 0 \n"
      "(0 1.0) (1 2.0) (2 -1.0) (0 0.5) (1 -0.5) (2 0.25) (3 1.0) (4 -1.0) (5 0.5) \n";
#endif
  (void)state;

  write_file(content, strlen(content));
  assert_known_network(fann_create_from_file(FANN_TEST_TMP_FILE));

  /* without the last connection */
  write_file(content, (size_t)(strrchr(content, '(') - content));
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));
}

#ifdef FIXEDFANN

static void test_load_fixed_file(void **state) {
  /* the file that fann_save_to_fixed makes of the network in the other kinds of the library */
  const char *content =
      "FANN_FIX_2.2\ndecimal_point=13\nnum_layers=3\nlearning_rate=0.700000\n"
      "connection_rate=1.000000\nnetwork_type=0\nlearning_momentum=0.000000\n"
      "training_algorithm=2\ntrain_error_function=1\ntrain_stop_function=0\n"
      "cascade_output_change_fraction=0.010000\nquickprop_decay=-0.000100\n"
      "quickprop_mu=1.750000\nrprop_increase_factor=1.200000\nrprop_decrease_factor=0.500000\n"
      "rprop_delta_min=0.000000\nrprop_delta_max=50.000000\nrprop_delta_zero=0.100000\n"
      "adam_beta1=0.900000\nadam_beta2=0.999000\nadam_epsilon=0.00000001\n"
      "cascade_output_stagnation_epochs=12\ncascade_candidate_change_fraction=0.010000\n"
      "cascade_candidate_stagnation_epochs=12\ncascade_max_out_epochs=150\n"
      "cascade_min_out_epochs=50\ncascade_max_cand_epochs=150\ncascade_min_cand_epochs=50\n"
      "cascade_num_candidate_groups=2\nbit_fail_limit=2867\ncascade_candidate_limit=8192000\n"
      "cascade_weight_multiplier=3277\ncascade_activation_functions_count=10\n"
      "cascade_activation_functions=3 5 7 8 10 11 14 15 16 17 \n"
      "cascade_activation_steepnesses_count=4\n"
      "cascade_activation_steepnesses=2048 4096 6144 8192 \nlayer_sizes=3 3 2 \n"
      "neurons (num_inputs, activation_function, activation_steepness)=(0, 0, 0) (0, 0, 0) "
      "(0, 0, 0) (3, 5, 4096) (3, 5, 4096) (0, 5, 4096) (3, 0, 8192) (0, 0, 8192) \n"
      "connections (connected_to_neuron, weight)=(0, 8192) (1, 16384) (2, -8192) (0, 4096) "
      "(1, -4096) (2, 2048) (3, 8192) (4, -8192) (5, 4096) \n";
  struct fann *ann;
  (void)state;

  write_file(content, strlen(content));
  ann = fann_create_from_file(FANN_TEST_TMP_FILE);
  assert_non_null(ann);
  assert_int_equal(13, fann_get_decimal_point(ann));
  assert_int_equal(8192, fann_get_multiplier(ann));
  assert_int_equal(2867, fann_get_bit_fail_limit(ann));
  assert_known_network(ann);
}

#else

static void test_save_to_fixed(void **state) {
  char content[MAX_FILE_SIZE];
  struct fann *ann = create_known_network();
  (void)state;

  /*
   * The weights of the first hidden neuron add up to 4, that takes 3 bits. A fixed point number
   * has 32 bits, one is for the sign, one is spare and half of the rest are for the decimals.
   */
  assert_int_equal(13, fann_save_to_fixed(ann, FANN_TEST_TMP_FILE));
  fann_destroy(ann);

  read_file(content);
  assert_ptr_equal(content, strstr(content, "FANN_FIX_2.2\ndecimal_point=13\nnum_layers=3\n"));
  assert_non_null(strstr(content, "\nbit_fail_limit=2867\n"));
  assert_non_null(strstr(content,
                         "=(0, 0, 0) (0, 0, 0) (0, 0, 0) (3, 5, 4096) (3, 5, 4096) "
                         "(0, 5, 4096) (3, 0, 8192) (0, 0, 8192) \n"));
  assert_non_null(strstr(content,
                         "=(0, 8192) (1, 16384) (2, -8192) (0, 4096) (1, -4096) "
                         "(2, 2048) (3, 8192) (4, -8192) (5, 4096) \n"));

  /* a fixed point file is not read by this kind of the library */
  assert_null(fann_create_from_file(FANN_TEST_TMP_FILE));
}

static void test_save_scaling(void **state) {
  fann_type input[] = {0.0, 1.0, 2.0, 5.0};
  fann_type output[] = {1.0, 3.0};
  fann_type vector[2], loaded_vector[2];
  struct fann_train_data *data = fann_create_train_array(2, 2, input, 1, output);
  struct fann *ann = create_known_network();
  struct fann *loaded;
  (void)state;

  assert_non_null(data);
  assert_int_equal(0, fann_set_scaling_params(ann, data, -1.0f, 1.0f, 0.0f, 1.0f));
  assert_int_equal(0, fann_save(ann, FANN_TEST_TMP_FILE));
  loaded = fann_create_from_file(FANN_TEST_TMP_FILE);
  assert_non_null(loaded);

  /* the scaling parameters are saved with six decimals */
  for (int i = 0; i < 2; i++) vector[i] = loaded_vector[i] = input[i + 2];
  fann_scale_input(ann, vector);
  fann_scale_input(loaded, loaded_vector);
  for (int i = 0; i < 2; i++) {
    assert_fann_near(1.0, vector[i], 1e-6);
    assert_fann_near(vector[i], loaded_vector[i], 1e-5);
  }

  vector[0] = loaded_vector[0] = output[0];
  fann_scale_output(ann, vector);
  fann_scale_output(loaded, loaded_vector);
  assert_fann_near(0.0, vector[0], 1e-6);
  assert_fann_near(vector[0], loaded_vector[0], 1e-5);

  fann_destroy_train(data);
  fann_destroy(ann);
  fann_destroy(loaded);
}

static void test_save_train_values(void **state) {
  /* numbers that are whole, or less than a millionth from it, are saved without decimals */
  fann_type input[] = {
      (fann_type)0.9999999, (fann_type)2.9999999, (fann_type)-0.9999999, 3000.0, 1.5, -2.0,
      3000000000.0};
  fann_type output[] = {(fann_type)-0.000001};
  char content[MAX_FILE_SIZE];
  struct fann_train_data *data = fann_create_train_array(1, 7, input, 1, output);
  struct fann_train_data *loaded;
  (void)state;

  assert_non_null(data);
  assert_int_equal(0, fann_save_train(data, FANN_TEST_TMP_FILE));
  read_file(content);
  assert_string_equal("1 7 1\n1 3 -1 3000 1.500000 -2 3000000000.000000 \n-0.000001 \n", content);

  loaded = fann_read_train_from_file(FANN_TEST_TMP_FILE);
  assert_non_null(loaded);
  assert_int_equal(1, fann_length_train_data(loaded));
  assert_int_equal(7, fann_num_input_train_data(loaded));
  assert_int_equal(1, fann_num_output_train_data(loaded));
  for (int i = 0; i < 7; i++) {
    assert_fann_near(input[i], fann_get_train_input(loaded, 0)[i], 1e-6);
  }
  assert_fann_near(output[0], fann_get_train_output(loaded, 0)[0], 1e-9);

  fann_destroy_train(data);
  fann_destroy_train(loaded);
}

static void test_save_train_to_fixed(void **state) {
  fann_type input[] = {0.5, -0.25, 1.0, 0.0, 0.125, -1.0};
  fann_type output[] = {2.0, -0.5};
  char content[MAX_FILE_SIZE];
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  (void)state;

  assert_non_null(data);
  assert_int_equal(0, fann_save_train_to_fixed(data, FANN_TEST_TMP_FILE, 8));
  read_file(content);
  assert_string_equal("2 3 1\n128 -64 256 \n512 \n0 32 -256 \n-128 \n", content);
  fann_destroy_train(data);
}

#endif

static void test_read_train_from_invalid_file(void **state) {
  const char *contents[] = {
      "",
      "x",
      "2 2\n",
      "2 2 1\n",
      "2 2 1\n1 2\n",
      "2 2 1\n1 2\n3\n4\n",
      "2 2 1\n1 2\n3\n4 5\n",
      "2 2 1\n1 2\n3\n4 x\n6\n",
  };
  (void)state;

  for (size_t i = 0; i < sizeof(contents) / sizeof(contents[0]); i++) {
    write_file(contents[i], strlen(contents[i]));
    assert_null(fann_read_train_from_file(FANN_TEST_TMP_FILE));
  }
}

static void test_read_train_from_file(void **state) {
  const char *content = "2 2 1\n1 2\n3\n4 5\n6\n";
  struct fann_train_data *data;
  (void)state;

  write_file(content, strlen(content));
  data = fann_read_train_from_file(FANN_TEST_TMP_FILE);
  assert_non_null(data);
  assert_int_equal(2, fann_length_train_data(data));
  assert_int_equal(2, fann_num_input_train_data(data));
  assert_int_equal(1, fann_num_output_train_data(data));
  assert_fann_equal(1, fann_get_train_input(data, 0)[0]);
  assert_fann_equal(2, fann_get_train_input(data, 0)[1]);
  assert_fann_equal(3, fann_get_train_output(data, 0)[0]);
  assert_fann_equal(4, fann_get_train_input(data, 1)[0]);
  assert_fann_equal(5, fann_get_train_input(data, 1)[1]);
  assert_fann_equal(6, fann_get_train_output(data, 1)[0]);
  fann_destroy_train(data);
}

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup_teardown(test_save_and_load, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_load_missing_file, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_save_to_missing_directory, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_load_wrong_version, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_load_invalid_layers, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_load_truncated_file, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_load_version_2_1, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_load_version_2_0, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_load_version_1_1, quiet_setup, quiet_teardown),
#ifdef FIXEDFANN
      cmocka_unit_test_setup_teardown(test_load_fixed_file, quiet_setup, quiet_teardown),
#else
      cmocka_unit_test_setup_teardown(test_save_to_fixed, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_save_scaling, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_save_train_values, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_save_train_to_fixed, quiet_setup, quiet_teardown),
#endif
      cmocka_unit_test_setup_teardown(test_read_train_from_invalid_file, quiet_setup,
                                      quiet_teardown),
      cmocka_unit_test_setup_teardown(test_read_train_from_file, quiet_setup, quiet_teardown),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
