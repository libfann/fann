/* Tests for creating, storing, combining and scaling training data. */

#include "fann_test.h"

#define NUM_DATA 2
#define NUM_INPUT 3
#define NUM_OUTPUT 1
#define INPUT_VALUE FANN_NUM(1.1)
#define OUTPUT_VALUE FANN_NUM(2.2)

/* Training data rows that every test starts with, reset by setup(). */
static fann_type input_values[NUM_DATA][NUM_INPUT];
static fann_type output_values[NUM_DATA][NUM_OUTPUT];
static fann_type *input_rows[NUM_DATA];
static fann_type *output_rows[NUM_DATA];

static int setup(void **state) {
  for (unsigned int i = 0; i < NUM_DATA; i++) {
    for (unsigned int j = 0; j < NUM_INPUT; j++) input_values[i][j] = INPUT_VALUE;
    for (unsigned int j = 0; j < NUM_OUTPUT; j++) output_values[i][j] = OUTPUT_VALUE;
    input_rows[i] = input_values[i];
    output_rows[i] = output_values[i];
  }

  return fann_test_setup(state);
}

/* Create training data from the rows above. */
static struct fann_train_data *create_train_data(void) {
  struct fann_train_data *data =
      fann_create_train_pointer_array(NUM_DATA, NUM_INPUT, input_rows, NUM_OUTPUT, output_rows);

  assert_non_null(data);
  return data;
}

/* Check the size of the data and that all inputs and all outputs have the given value. */
static void assert_train_data(struct fann_train_data *data, unsigned int num_data,
                              unsigned int num_input, unsigned int num_output,
                              fann_type input_value, fann_type output_value) {
  assert_non_null(data);
  assert_int_equal(num_data, fann_length_train_data(data));
  assert_int_equal(num_input, fann_num_input_train_data(data));
  assert_int_equal(num_output, fann_num_output_train_data(data));

  for (unsigned int i = 0; i < num_data; i++) {
    for (unsigned int j = 0; j < num_input; j++) assert_fann_equal(input_value, data->input[i][j]);
    for (unsigned int j = 0; j < num_output; j++)
      assert_fann_equal(output_value, data->output[i][j]);
  }
}

/* Check the smallest and largest value of the inputs and of the outputs. */
static void assert_train_data_range(struct fann_train_data *data, fann_type min_input,
                                    fann_type max_input, fann_type min_output,
                                    fann_type max_output) {
#ifndef FIXEDFANN
  assert_fann_equal(min_input, fann_get_min_train_input(data));
  assert_fann_equal(max_input, fann_get_max_train_input(data));
  assert_fann_equal(min_output, fann_get_min_train_output(data));
  assert_fann_equal(max_output, fann_get_max_train_output(data));
#else
  /* The functions above do not exist in fixed point builds. */
  fann_type min_in = data->input[0][0], max_in = data->input[0][0];
  fann_type min_out = data->output[0][0], max_out = data->output[0][0];

  for (unsigned int i = 0; i < data->num_data; i++) {
    for (unsigned int j = 0; j < data->num_input; j++) {
      if (data->input[i][j] < min_in) min_in = data->input[i][j];
      if (data->input[i][j] > max_in) max_in = data->input[i][j];
    }
    for (unsigned int j = 0; j < data->num_output; j++) {
      if (data->output[i][j] < min_out) min_out = data->output[i][j];
      if (data->output[i][j] > max_out) max_out = data->output[i][j];
    }
  }

  assert_fann_equal(min_input, min_in);
  assert_fann_equal(max_input, max_in);
  assert_fann_equal(min_output, min_out);
  assert_fann_equal(max_output, max_out);
#endif
}

static void test_create_train_pointer_array(void **state) {
  struct fann_train_data *data = create_train_data();
  (void)state;

  assert_train_data(data, NUM_DATA, NUM_INPUT, NUM_OUTPUT, INPUT_VALUE, OUTPUT_VALUE);
  fann_destroy_train(data);
}

static void test_create_train_array(void **state) {
  fann_type input[] = {INPUT_VALUE, INPUT_VALUE, INPUT_VALUE,
                       INPUT_VALUE, INPUT_VALUE, INPUT_VALUE};
  fann_type output[] = {OUTPUT_VALUE, OUTPUT_VALUE};
  struct fann_train_data *data =
      fann_create_train_array(NUM_DATA, NUM_INPUT, input, NUM_OUTPUT, output);
  (void)state;

  assert_train_data(data, NUM_DATA, NUM_INPUT, NUM_OUTPUT, INPUT_VALUE, OUTPUT_VALUE);
  fann_destroy_train(data);
}

static void test_duplicate_train_data(void **state) {
  struct fann_train_data *data = create_train_data();
  struct fann_train_data *copy = fann_duplicate_train_data(data);
  (void)state;

  fann_destroy_train(data);

  assert_train_data(copy, NUM_DATA, NUM_INPUT, NUM_OUTPUT, INPUT_VALUE, OUTPUT_VALUE);
  fann_destroy_train(copy);
}

static void test_save_and_read_train(void **state) {
  struct fann_train_data *data = create_train_data();
  struct fann_train_data *loaded;
  (void)state;

  assert_int_equal(0, fann_save_train(data, FANN_TEST_TMP_FILE));
  fann_destroy_train(data);

  loaded = fann_read_train_from_file(FANN_TEST_TMP_FILE);
  remove(FANN_TEST_TMP_FILE);

  assert_train_data(loaded, NUM_DATA, NUM_INPUT, NUM_OUTPUT, INPUT_VALUE, OUTPUT_VALUE);
  fann_destroy_train(loaded);
}

static void FANN_API fill_train_data(unsigned int pos, unsigned int num_input,
                                     unsigned int num_output, fann_type *input, fann_type *output) {
  (void)pos;

  for (unsigned int i = 0; i < num_input; i++) input[i] = FANN_NUM(1.2);
  for (unsigned int i = 0; i < num_output; i++) output[i] = FANN_NUM(2.3);
}

static void test_create_train_from_callback(void **state) {
  struct fann_train_data *data =
      fann_create_train_from_callback(NUM_DATA, NUM_INPUT, NUM_OUTPUT, fill_train_data);
  (void)state;

  assert_train_data(data, NUM_DATA, NUM_INPUT, NUM_OUTPUT, FANN_NUM(1.2), FANN_NUM(2.3));
  fann_destroy_train(data);
}

static void test_shuffle_train_data(void **state) {
  /* This only ensures that the data doesn't get corrupted, a more complete test would need to
   * check that the result is a permutation of the original data. */
  struct fann_train_data *data = create_train_data();
  (void)state;

  fann_shuffle_train_data(data);

  assert_train_data(data, NUM_DATA, NUM_INPUT, NUM_OUTPUT, INPUT_VALUE, OUTPUT_VALUE);
  fann_destroy_train(data);
}

static void test_merge_train_data(void **state) {
  struct fann_train_data *data = create_train_data();
  struct fann_train_data *copy = fann_duplicate_train_data(data);
  struct fann_train_data *merged = fann_merge_train_data(data, copy);
  (void)state;

  fann_destroy_train(data);
  fann_destroy_train(copy);

  assert_train_data(merged, NUM_DATA * 2, NUM_INPUT, NUM_OUTPUT, INPUT_VALUE, OUTPUT_VALUE);
  fann_destroy_train(merged);
}

static void test_subset_train_data(void **state) {
  struct fann_train_data *data = create_train_data();
  struct fann_train_data *merged, *subset;
  (void)state;

  /* Merge the data with itself two times to get 8 samples. */
  merged = fann_merge_train_data(data, data);
  fann_destroy_train(data);
  data = merged;
  merged = fann_merge_train_data(data, data);
  fann_destroy_train(data);
  assert_non_null(merged);
  assert_int_equal(NUM_DATA * 4, fann_length_train_data(merged));

  subset = fann_subset_train_data(merged, 2, 5);
  fann_destroy_train(merged);

  assert_train_data(subset, 5, NUM_INPUT, NUM_OUTPUT, INPUT_VALUE, OUTPUT_VALUE);
  fann_destroy_train(subset);
}

static void test_scale_output_train_data(void **state) {
  fann_type input[] = {FANN_NUM(0.0), FANN_NUM(1.0), FANN_NUM(0.5),
                       FANN_NUM(0.0), FANN_NUM(1.0), FANN_NUM(0.5)};
  fann_type output[] = {FANN_NUM(0.0), FANN_NUM(1.0)};
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  (void)state;

  assert_non_null(data);
  fann_scale_output_train_data(data, FANN_NUM(-1.0), FANN_NUM(2.0));

  assert_train_data_range(data, FANN_NUM(0.0), FANN_NUM(1.0), FANN_NUM(-1.0), FANN_NUM(2.0));
  fann_destroy_train(data);
}

static void test_scale_input_train_data(void **state) {
  fann_type input[] = {FANN_NUM(0.0), FANN_NUM(1.0), FANN_NUM(0.5),
                       FANN_NUM(0.0), FANN_NUM(1.0), FANN_NUM(0.5)};
  fann_type output[] = {FANN_NUM(0.0), FANN_NUM(1.0)};
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  (void)state;

  assert_non_null(data);
  fann_scale_input_train_data(data, FANN_NUM(-1.0), FANN_NUM(2.0));

  assert_train_data_range(data, FANN_NUM(-1.0), FANN_NUM(2.0), FANN_NUM(0.0), FANN_NUM(1.0));
  fann_destroy_train(data);
}

static void test_scale_train_data(void **state) {
  fann_type input[] = {FANN_NUM(0.0), FANN_NUM(1.0), FANN_NUM(0.5),
                       FANN_NUM(0.0), FANN_NUM(1.0), FANN_NUM(0.5)};
  fann_type output[] = {FANN_NUM(0.0), FANN_NUM(1.0)};
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  (void)state;

  assert_non_null(data);
  fann_scale_train_data(data, FANN_NUM(-1.0), FANN_NUM(2.0));

  for (unsigned int i = 0; i < 2; i++) {
    fann_type *train_input = fann_get_train_input(data, i);
    assert_fann_equal(FANN_NUM(-1.0), train_input[0]);
    assert_fann_equal(FANN_NUM(2.0), train_input[1]);
    assert_fann_equal(FANN_NUM(0.5), train_input[2]);
  }

  assert_fann_equal(FANN_NUM(-1.0), fann_get_train_output(data, 0)[0]);
  assert_fann_equal(FANN_NUM(2.0), fann_get_train_output(data, 1)[0]);
  fann_destroy_train(data);
}

#ifndef FIXEDFANN

static void test_scale_train(void **state) {
  /* Input 0, input 1, and the output are scaled normally. Input 2 has a standard deviation of 0
   * and so is not scaled at all. */
  fann_type input[] = {0.0, 1.0, 0.5, 1.0, 2.0, 0.5};
  fann_type output[] = {0.0, 1.5};
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  struct fann *ann = fann_create_standard(2, 3, 1);
  (void)state;

  assert_non_null(data);
  assert_non_null(ann);
  assert_int_equal(0, fann_set_scaling_params(ann, data, -1.0, 1.0, 0.0, 1.0));
  fann_scale_train(ann, data);

  assert_fann_equal(-1.0, fann_get_train_input(data, 0)[0]);
  assert_fann_equal(-1.0, fann_get_train_input(data, 0)[1]);
  assert_fann_equal(0.5, fann_get_train_input(data, 0)[2]);
  assert_fann_equal(0.0, fann_get_train_output(data, 0)[0]);

  assert_fann_equal(1.0, fann_get_train_input(data, 1)[0]);
  assert_fann_equal(1.0, fann_get_train_input(data, 1)[1]);
  assert_fann_equal(0.5, fann_get_train_input(data, 1)[2]);
  assert_fann_equal(1.0, fann_get_train_output(data, 1)[0]);

  fann_destroy(ann);
  fann_destroy_train(data);
}

static void test_descale_train(void **state) {
  fann_type input[] = {0.0, 1.0, 0.5, 1.0, 2.0, 0.5};
  fann_type output[] = {0.0, 1.5};
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  struct fann *ann = fann_create_standard(2, 3, 1);
  (void)state;

  assert_non_null(data);
  assert_non_null(ann);
  assert_int_equal(0, fann_set_scaling_params(ann, data, -1.0, 1.0, 0.0, 1.0));
  fann_scale_train(ann, data);
  fann_descale_train(ann, data);

  for (unsigned int i = 0; i < 2; i++) {
    for (unsigned int j = 0; j < 3; j++) {
      assert_fann_near(input[i * 3 + j], fann_get_train_input(data, i)[j], 1e-6);
    }
    assert_fann_near(output[i], fann_get_train_output(data, i)[0], 1e-6);
  }

  fann_destroy(ann);
  fann_destroy_train(data);
}

static void test_scale_input_and_output(void **state) {
  fann_type input[] = {0.0, 1.0, 0.5, 1.0, 2.0, 0.5};
  fann_type output[] = {0.0, 1.5};
  /* in the middle of the range of each input and a quarter into the range of the output */
  fann_type input_vector[] = {0.5, 1.5, 0.5};
  fann_type output_vector[] = {0.375};
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  struct fann *ann = fann_create_standard(2, 3, 1);
  (void)state;

  assert_non_null(data);
  assert_non_null(ann);
  assert_int_equal(0, fann_set_input_scaling_params(ann, data, -1.0, 1.0));
  assert_int_equal(0, fann_set_output_scaling_params(ann, data, 0.0, 1.0));

  fann_scale_input(ann, input_vector);
  assert_fann_near(0.0, input_vector[0], 1e-6);
  assert_fann_near(0.0, input_vector[1], 1e-6);
  assert_fann_near(0.5, input_vector[2], 1e-6);
  fann_descale_input(ann, input_vector);
  assert_fann_near(0.5, input_vector[0], 1e-6);
  assert_fann_near(1.5, input_vector[1], 1e-6);
  assert_fann_near(0.5, input_vector[2], 1e-6);

  fann_scale_output(ann, output_vector);
  assert_fann_near(0.25, output_vector[0], 1e-6);
  fann_descale_output(ann, output_vector);
  assert_fann_near(0.375, output_vector[0], 1e-6);

  fann_destroy(ann);
  fann_destroy_train(data);
}

static void test_clear_scaling_params(void **state) {
  fann_type input[] = {0.0, 1.0, 0.5, 1.0, 2.0, 0.5};
  fann_type output[] = {0.0, 1.5};
  struct fann_train_data *data = fann_create_train_array(2, 3, input, 1, output);
  struct fann *ann = fann_create_standard(2, 3, 1);
  (void)state;

  assert_non_null(data);
  assert_non_null(ann);
  assert_int_equal(0, fann_set_scaling_params(ann, data, -1.0, 1.0, 0.0, 1.0));
  assert_int_equal(0, fann_clear_scaling_params(ann));

  /* the cleared parameters do not change the data */
  fann_scale_train(ann, data);
  for (unsigned int i = 0; i < 2; i++) {
    for (unsigned int j = 0; j < 3; j++) {
      assert_fann_near(input[i * 3 + j], fann_get_train_input(data, i)[j], 1e-6);
    }
    assert_fann_near(output[i], fann_get_train_output(data, i)[0], 1e-6);
  }
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno((struct fann_error *)ann));

  fann_destroy(ann);
  fann_destroy_train(data);
}

static void test_scale_without_scaling_params(void **state) {
  /* Scaling without setting the scaling parameters should fail and leave the data alone. */
  fann_type input[] = {0.0, 1.0, 0.5};
  fann_type output[] = {1.5};
  struct fann_train_data *data;
  struct fann *ann = fann_create_standard(2, 3, 1);
  struct fann_error *error = (struct fann_error *)ann;
  (void)state;

  assert_non_null(ann);

  /* Silence error messages. */
  fann_set_error_log(error, NULL);

  fann_scale_input(ann, input);
  assert_int_equal(FANN_E_SCALE_NOT_PRESENT, fann_get_errno(error));
  assert_fann_equal(0.0, input[0]);
  assert_fann_equal(1.0, input[1]);
  assert_fann_equal(0.5, input[2]);

  fann_reset_errno(error);
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno(error));

  fann_scale_output(ann, output);
  assert_int_equal(FANN_E_SCALE_NOT_PRESENT, fann_get_errno(error));
  assert_fann_equal(1.5, output[0]);

  fann_reset_errno(error);
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno(error));

  data = fann_create_train_array(1, 3, input, 1, output);
  assert_non_null(data);
  fann_scale_train(ann, data);
  assert_int_equal(FANN_E_SCALE_NOT_PRESENT, fann_get_errno(error));
  assert_fann_equal(0.0, data->input[0][0]);
  assert_fann_equal(1.0, data->input[0][1]);
  assert_fann_equal(0.5, data->input[0][2]);
  assert_fann_equal(1.5, data->output[0][0]);

  fann_destroy(ann);
  fann_destroy_train(data);
}

#endif /* NOT FIXEDFANN */

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup(test_create_train_pointer_array, setup),
      cmocka_unit_test_setup(test_create_train_array, setup),
      cmocka_unit_test_setup(test_duplicate_train_data, setup),
      cmocka_unit_test_setup(test_save_and_read_train, setup),
      cmocka_unit_test_setup(test_create_train_from_callback, setup),
      cmocka_unit_test_setup(test_shuffle_train_data, setup),
      cmocka_unit_test_setup(test_merge_train_data, setup),
      cmocka_unit_test_setup(test_subset_train_data, setup),
      cmocka_unit_test_setup(test_scale_output_train_data, setup),
      cmocka_unit_test_setup(test_scale_input_train_data, setup),
      cmocka_unit_test_setup(test_scale_train_data, setup),
#ifndef FIXEDFANN
      cmocka_unit_test_setup(test_scale_train, setup),
      cmocka_unit_test_setup(test_descale_train, setup),
      cmocka_unit_test_setup(test_scale_input_and_output, setup),
      cmocka_unit_test_setup(test_clear_scaling_params, setup),
      cmocka_unit_test_setup(test_scale_without_scaling_params, setup),
#endif
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
