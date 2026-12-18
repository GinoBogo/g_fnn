cmake_minimum_required(VERSION 3.10)

set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)

project(g_nnet VERSION 1.0)

enable_testing()

# Add examples
add_subdirectory(examples/g_mlp_7segment_led)
add_subdirectory(examples/g_mlp_iris)
add_subdirectory(examples/g_mlp_cnn_shapes)

# Add tests
add_subdirectory(tests)
