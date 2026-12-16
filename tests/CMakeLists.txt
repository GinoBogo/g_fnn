cmake_minimum_required(VERSION 3.10)

project(test_g_fnn VERSION 1.0)

set(CMAKE_C_STANDARD 11)

add_compile_options(-Wall -Wextra -pedantic)

include_directories(
    ../src
)

option(G_FNN_TEST_SANITIZERS "Build test_g_fnn with ASan/UBSan" ON)

add_executable(
    "test_g_fnn"
    "test_g_fnn.c"
    "../src/g_page.c"
    "../src/g_neuron.c"
    "../src/g_layer.c"
    "../src/g_network.c"
    "../src/g_random.c"
)

target_link_libraries("test_g_fnn" PRIVATE m)

if(G_FNN_TEST_SANITIZERS)
    target_compile_options("test_g_fnn" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_fnn" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_fnn COMMAND test_g_fnn)

add_executable(
    "test_g_cnn"
    "test_g_cnn.c"
    "../src/g_page.c"
    "../src/g_neuron.c"
    "../src/g_layer.c"
    "../src/g_network.c"
    "../src/g_random.c"
    "../src/g_conv.c"
    "../src/g_pool.c"
    "../src/g_cnn.c"
)

target_link_libraries("test_g_cnn" PRIVATE m)

if(G_FNN_TEST_SANITIZERS)
    target_compile_options("test_g_cnn" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_cnn" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_cnn COMMAND test_g_cnn)
