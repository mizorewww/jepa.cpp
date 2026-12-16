cmake_minimum_required(VERSION 3.24)
project(jepa LANGUAGES C CXX)

option(JEPA_TOOLS "Build command line tools" ${PROJECT_IS_TOP_LEVEL})
option(JEPA_TESTS "Build runtime tests" ${PROJECT_IS_TOP_LEVEL})
option(BUILD_SHARED_LIBS "Build shared libraries" ON)

include(FetchContent)
FetchContent_Declare(ggml
    URL https://codeload.github.com/ggml-org/ggml/tar.gz/1b7fc2e968acd728a254926a97e673ce375e0942
    URL_HASH SHA256=599f23a93a771419598462322a404708e2d41a243600f31dca6fd79bb43d7c5a)
set(GGML_BUILD_TESTS OFF)
set(GGML_BUILD_EXAMPLES OFF)
FetchContent_MakeAvailable(ggml)

add_library(jepa src/model.cpp src/graph.cpp src/encoder.cpp src/rollout.cpp src/plan.cpp)
target_compile_features(jepa PRIVATE cxx_std_17)
target_include_directories(jepa PUBLIC include)
target_link_libraries(jepa PRIVATE ggml)
set_target_properties(jepa PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(JEPA_TOOLS)
    add_executable(jepa-info tools/info.c)
    target_link_libraries(jepa-info PRIVATE jepa)
endif()

if(JEPA_TESTS)
    enable_testing()
    add_executable(test-plan tests/test-plan.cpp src/plan.cpp)
    target_include_directories(test-plan PRIVATE include)
    target_compile_features(test-plan PRIVATE cxx_std_17)
    add_test(NAME plan COMMAND test-plan)

    add_executable(jepa-parity tests/parity.cpp)
    target_compile_features(jepa-parity PRIVATE cxx_std_17)
    target_link_libraries(jepa-parity PRIVATE jepa)
    if(JEPA_TOOLS)
        find_package(Python3 COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME loader COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_loader.py $<TARGET_FILE:jepa-info>)
        endif()
    endif()
endif()
