/* Tests for training a network. Training is not available in fixed point builds. */

#include "fann_test.h"

static fann_type xor_input[] = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0};
static fann_type xor_output[] = {0.0, 1.0, 1.0, 0.0};

/* Train the network on the XOR data and destroy it. */
static void assert_train_on_xor(struct fann *ann) {
  struct fann_train_data *data = fann_create_train_array(4, 2, xor_input, 1, xor_output);

  assert_non_null(data);
  fann_train_on_data(ann, data, 100, 0, 0.001f);

  assert_true(fann_get_MSE(ann) < 0.001);
  assert_true(fann_test_data(ann, data) < 0.001);

  fann_destroy_train(data);
  fann_destroy(ann);
}

static void test_train_on_data_xor(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  assert_train_on_xor(ann);
}

static void test_train_on_data_xor_sin(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, FANN_SIN);
  fann_set_activation_steepness_hidden(ann, 1.0);
  assert_train_on_xor(ann);
}

static void test_train_on_data_xor_cos(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  (void)state;

  assert_non_null(ann);
  fann_set_activation_function_hidden(ann, FANN_COS);
  fann_set_activation_steepness_hidden(ann, 1.0);
  assert_train_on_xor(ann);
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

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_train_on_data_xor, fann_test_setup),
      cmocka_unit_test_setup(test_train_on_data_xor_sin, fann_test_setup),
      cmocka_unit_test_setup(test_train_on_data_xor_cos, fann_test_setup),
      cmocka_unit_test_setup(test_train_incremental_xor, fann_test_setup),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
