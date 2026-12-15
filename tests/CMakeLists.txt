# FANN tests, built when FANN_BUILD_TESTS is ON and run with ctest.
#
# The library is tested through its C API with cmocka. Each C test is built once for every variant
# of the library that it applies to. The C++ wrapper has one test that needs no test framework.

find_package(cmocka CONFIG QUIET)
if(NOT cmocka_FOUND)
  message(FATAL_ERROR "FANN_BUILD_TESTS is ON but cmocka was not found. Install it (for example "
                      "the libcmocka-dev package or 'brew install cmocka') or set cmocka_DIR.")
endif()

if(TARGET cmocka::cmocka)
  set(FANN_TEST_CMOCKA cmocka::cmocka)
else()
  # Older cmocka releases only set variables.
  set(FANN_TEST_CMOCKA ${CMOCKA_LIBRARIES})
  include_directories(${CMOCKA_INCLUDE_DIR})
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../src/include)

# Add the C test in <name>.c for one variant of the library: double, float or fixed.
function(fann_add_c_test name variant)
  set(target ${name}_${variant})
  string(TOUPPER ${variant} variant_upper)

  add_executable(${target} ${name}.c)
  set_target_properties(${target} PROPERTIES C_STANDARD 99)
  target_compile_definitions(${target} PRIVATE
    FANN_TEST_${variant_upper}
    FANN_TEST_TMP_FILE="${CMAKE_CURRENT_BINARY_DIR}/${target}.tmp")
  target_link_libraries(${target} ${variant}fann ${FANN_TEST_CMOCKA})

  add_test(NAME ${target} COMMAND ${target})
endfunction()

foreach(variant double float fixed)
  fann_add_c_test(fann_test_create ${variant})
  fann_add_c_test(fann_test_data ${variant})
  fann_add_c_test(fann_test_error ${variant})
  fann_add_c_test(fann_test_io ${variant})
  fann_add_c_test(fann_test_params ${variant})
  fann_add_c_test(fann_test_run ${variant})
endforeach()

# Training is not available in the fixed point library.
foreach(variant double float)
  fann_add_c_test(fann_test_train ${variant})
  fann_add_c_test(fann_test_gradient ${variant})
  fann_add_c_test(fann_test_cascade ${variant})
endforeach()

# The C++ wrapper needs C++11.
if(MSVC)
  if(MSVC_VERSION LESS 1800)
    set(COMPILER_SUPPORTS_CXX11 OFF)
  else()
    set(COMPILER_SUPPORTS_CXX11 ON)
  endif()
else()
  include(CheckCXXCompilerFlag)
  CHECK_CXX_COMPILER_FLAG(-std=c++11 COMPILER_SUPPORTS_CXX11)
endif()

if(COMPILER_SUPPORTS_CXX11)
  add_executable(fann_test_cpp fann_test_cpp.cpp)
  set_target_properties(fann_test_cpp PROPERTIES CXX_STANDARD 11)
  target_compile_definitions(fann_test_cpp PRIVATE
    FANN_TEST_TMP_FILE="${CMAKE_CURRENT_BINARY_DIR}/fann_test_cpp.tmp")
  target_link_libraries(fann_test_cpp doublefann)

  add_test(NAME fann_test_cpp COMMAND fann_test_cpp)
else()
  message(WARNING "The compiler ${CMAKE_CXX_COMPILER} has no C++11 support. The test of the C++ "
                  "wrapper will not be built.")
endif()
