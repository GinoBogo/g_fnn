cmake_minimum_required(VERSION 3.10)

project(test_g_mlp VERSION 1.0)

set(CMAKE_C_STANDARD 11)

add_compile_options(-Wall -Wextra -pedantic)

include_directories(
    ../src
)

option(G_MLP_TEST_SANITIZERS "Build test_g_mlp with ASan/UBSan" ON)

add_executable(
    "test_g_mlp"
    "test_g_mlp.c"
    "../src/g_page.c"
    "../src/g_neuron.c"
    "../src/g_layer.c"
    "../src/g_mlp.c"
    "../src/g_random.c"
)

target_link_libraries("test_g_mlp" PRIVATE m)

if(G_MLP_TEST_SANITIZERS)
    target_compile_options("test_g_mlp" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_mlp" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_mlp COMMAND test_g_mlp)

add_executable(
    "test_g_cnn"
    "test_g_cnn.c"
    "../src/g_page.c"
    "../src/g_neuron.c"
    "../src/g_layer.c"
    "../src/g_mlp.c"
    "../src/g_random.c"
    "../src/g_conv.c"
    "../src/g_pool.c"
    "../src/g_cnn.c"
)

target_link_libraries("test_g_cnn" PRIVATE m)

if(G_MLP_TEST_SANITIZERS)
    target_compile_options("test_g_cnn" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_cnn" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_cnn COMMAND test_g_cnn)
