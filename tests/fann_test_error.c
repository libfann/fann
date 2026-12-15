/* Tests for the error state of networks and training data, and for the error log. */

#include <limits.h>
#include <string.h>

#include "fann_test.h"

#define MISSING_FILE FANN_TEST_TMP_FILE ".missing"

/* A file in a directory that does not exist, with a name of 150 characters. */
#define LONG_MISSING_FILE                                                   \
  MISSING_FILE                                                              \
  "/0123456789012345678901234567890123456789012345678901234567890123456789" \
  "01234567890123456789012345678901234567890123456789012345678901234567890123456789"

/* Keep the errors that the tests cause on purpose out of the output. */
static int quiet_setup(void **state) {
  fann_set_error_log(NULL, NULL);
  return fann_test_setup(state);
}

static int quiet_teardown(void **state) {
  (void)state;
  fann_set_error_log(NULL, stderr);
  return 0;
}

/* Ask for a layer that the network does not have. */
static void cause_error(struct fann *ann) {
  assert_fann_equal(-1, fann_get_activation_steepness(ann, 5, 0));
}

/* Read the file that the tests log errors to. */
static void assert_log_equal(const char *expected) {
  char log[512];
  FILE *file = fopen(FANN_TEST_TMP_FILE, "r");
  size_t length;

  assert_non_null(file);
  length = fread(log, 1, sizeof(log) - 1, file);
  log[length] = '\0';
  fclose(file);
  remove(FANN_TEST_TMP_FILE);

  assert_string_equal(expected, log);
}

static void test_no_error(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann_error *error = (struct fann_error *)ann;
  (void)state;

  assert_non_null(ann);
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno(error));
  assert_null(fann_get_errstr(error));
  fann_print_error(error);
  fann_destroy(ann);
}

static void test_error(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann_error *error = (struct fann_error *)ann;
  (void)state;

  assert_non_null(ann);
  cause_error(ann);
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));

  /* the error stays until it is reset or the message is read */
  assert_int_equal(FANN_E_INDEX_OUT_OF_BOUND, fann_get_errno(error));
  fann_print_error(error);
  fann_reset_errno(error);
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno(error));
  fann_destroy(ann);
}

static void test_get_errstr(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann_error *error = (struct fann_error *)ann;
  (void)state;

  assert_non_null(ann);
  cause_error(ann);
  assert_string_equal("Index 5 is out of bound.\n", fann_get_errstr(error));

  /* reading the message resets the error */
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno(error));
  assert_null(fann_get_errstr(error));
  fann_destroy(ann);
}

static void test_reset_errstr(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann_error *error = (struct fann_error *)ann;
  (void)state;

  assert_non_null(ann);
  cause_error(ann);
  fann_reset_errstr(error);
  assert_null(fann_get_errstr(error));

  /* a longer message than the one before */
  cause_error(ann);
  assert_int_equal(-1, fann_save(ann, MISSING_FILE "/file"));
  assert_int_equal(FANN_E_CANT_OPEN_CONFIG_W, fann_get_errno(error));
  assert_string_equal("Unable to open configuration file \"" MISSING_FILE "/file\" for writing.\n",
                      fann_get_errstr(error));
  fann_destroy(ann);
}

static void test_error_of_copy(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  struct fann *copy;
  (void)state;

  /* a message with a file name can be long */
  assert_non_null(ann);
  assert_int_equal(-1, fann_save(ann, LONG_MISSING_FILE));
  copy = fann_copy(ann);
  assert_non_null(copy);
  fann_destroy(ann);

  assert_int_equal(FANN_E_CANT_OPEN_CONFIG_W, fann_get_errno((struct fann_error *)copy));
  assert_string_equal("Unable to open configuration file \"" LONG_MISSING_FILE "\" for writing.\n",
                      fann_get_errstr((struct fann_error *)copy));
  fann_destroy(copy);
}

static void test_error_log(void **state) {
  struct fann *ann = fann_create_standard(3, 2, 3, 1);
  FILE *log = fopen(FANN_TEST_TMP_FILE, "w");
  (void)state;

  assert_non_null(ann);
  assert_non_null(log);
  fann_set_error_log((struct fann_error *)ann, log);
  cause_error(ann);
  fclose(log);
  fann_destroy(ann);

  assert_log_equal("FANN Error 17: Index 5 is out of bound.\n");
}

static void test_default_error_log(void **state) {
  FILE *log = fopen(FANN_TEST_TMP_FILE, "w");
  struct fann *ann;
  (void)state;

  /* errors that do not belong to a network go to the default log */
  assert_non_null(log);
  fann_set_error_log(NULL, log);
  assert_null(fann_create_from_file(MISSING_FILE));

  /* and new networks use it too */
  ann = fann_create_standard(3, 2, 3, 1);
  assert_non_null(ann);
  cause_error(ann);
  fann_destroy(ann);
  fann_set_error_log(NULL, NULL);
  fclose(log);

  assert_log_equal("FANN Error 1: Unable to open configuration file \"" MISSING_FILE
                   "\" for reading.\n"
                   "FANN Error 17: Index 5 is out of bound.\n");
}

static void test_missing_train_file(void **state) {
  FILE *log = fopen(FANN_TEST_TMP_FILE, "w");
  (void)state;

  assert_non_null(log);
  fann_set_error_log(NULL, log);
  assert_null(fann_read_train_from_file(MISSING_FILE));
  fann_set_error_log(NULL, NULL);
  fclose(log);

  assert_log_equal("FANN Error 9: Unable to open train data file \"" MISSING_FILE
                   "\" for reading.\n");
}

static void test_train_data_error(void **state) {
  struct fann_train_data *data = fann_create_train(2, 3, 1);
  struct fann_error *error = (struct fann_error *)data;
  (void)state;

  assert_non_null(data);
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno(error));

  assert_int_equal(-1, fann_save_train(data, MISSING_FILE "/file"));
  assert_int_equal(FANN_E_CANT_OPEN_TD_W, fann_get_errno(error));
  assert_string_equal("Unable to open train data file \"" MISSING_FILE "/file\" for writing.\n",
                      fann_get_errstr(error));
  assert_int_equal(FANN_E_NO_ERROR, fann_get_errno(error));

  /* the data is destroyed while it has an error message */
  assert_int_equal(-1, fann_save_train(data, MISSING_FILE "/file"));
  assert_int_equal(FANN_E_CANT_OPEN_TD_W, fann_get_errno(error));
  fann_destroy_train(data);
}

static void test_subset_train_data_error(void **state) {
  struct fann_train_data *data = fann_create_train(2, 3, 1);
  struct fann_error *error = (struct fann_error *)data;
  (void)state;

  assert_non_null(data);
  assert_null(fann_subset_train_data(data, 1, 2));
  assert_int_equal(FANN_E_TRAIN_DATA_SUBSET, fann_get_errno(error));
  assert_string_equal("Subset from 1 of length 2 not valid in training set of length 2.\n",
                      fann_get_errstr(error));

  /* the end of the subset does not fit in an unsigned int */
  assert_null(fann_subset_train_data(data, 1, UINT_MAX));
  assert_int_equal(FANN_E_TRAIN_DATA_SUBSET, fann_get_errno(error));
  fann_reset_errno(error);

  assert_null(fann_subset_train_data(data, 3, 0));
  assert_int_equal(FANN_E_TRAIN_DATA_SUBSET, fann_get_errno(error));
  fann_destroy_train(data);
}

static void test_merge_train_data_mismatch(void **state) {
  struct fann_train_data *data = fann_create_train(2, 3, 1);
  struct fann_train_data *other_input = fann_create_train(2, 2, 1);
  struct fann_train_data *other_output = fann_create_train(2, 3, 2);
  struct fann_error *error = (struct fann_error *)data;
  (void)state;

  assert_non_null(data);
  assert_non_null(other_input);
  assert_non_null(other_output);

  assert_null(fann_merge_train_data(data, other_input));
  assert_int_equal(FANN_E_TRAIN_DATA_MISMATCH, fann_get_errno(error));
  assert_string_equal("Training data must be of equivalent structure.\n", fann_get_errstr(error));

  assert_null(fann_merge_train_data(data, other_output));
  assert_int_equal(FANN_E_TRAIN_DATA_MISMATCH, fann_get_errno(error));

  fann_destroy_train(data);
  fann_destroy_train(other_input);
  fann_destroy_train(other_output);
}

int main(void) {
  const struct CMUnitTest tests[] = {
      cmocka_unit_test_setup_teardown(test_no_error, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_error, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_get_errstr, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_reset_errstr, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_error_of_copy, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_error_log, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_default_error_log, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_missing_train_file, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_train_data_error, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_subset_train_data_error, quiet_setup, quiet_teardown),
      cmocka_unit_test_setup_teardown(test_merge_train_data_mismatch, quiet_setup, quiet_teardown),
  };

  return cmocka_run_group_tests(tests, NULL, NULL);
}
