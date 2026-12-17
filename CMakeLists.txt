cmake_minimum_required(VERSION 3.24)
project(jepa VERSION 1.0.0 LANGUAGES C CXX)

option(JEPA_TOOLS "Build command line tools" ${PROJECT_IS_TOP_LEVEL})
option(JEPA_TESTS "Build runtime tests" ${PROJECT_IS_TOP_LEVEL})
option(JEPA_PARITY "Generate and compare reference tensors with PyTorch" OFF)
option(JEPA_AVX512 "Enable runtime dispatch to x86 AVX-512 FP32 kernels" ON)
option(BUILD_SHARED_LIBS "Build shared libraries" ON)

include(cmake/ggml.cmake)

add_library(jepa src/model.cpp src/runtime/specialized.cpp src/graph.cpp src/encoder.cpp src/hierarchy.cpp src/rollout.cpp src/plan.cpp)
target_compile_features(jepa PRIVATE cxx_std_17)
add_library(jepa::jepa ALIAS jepa)
target_include_directories(jepa PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(jepa PRIVATE ggml)
if(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$"
        AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    if(GGML_NATIVE)
        set(jepa_native_x86 ON)
        set_source_files_properties(src/graph.cpp PROPERTIES
            COMPILE_OPTIONS "-march=native")
    endif()
    if(JEPA_AVX512)
        set(jepa_x86_kernels ON)
        target_sources(jepa PRIVATE src/ggml/avx512.cpp)
        target_compile_definitions(jepa PRIVATE JEPA_AVX512)
        set_source_files_properties(src/ggml/avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mfma")
    endif()
endif()
if(TARGET ggml-blas)
    target_link_libraries(jepa PRIVATE ggml-blas)
    target_compile_definitions(jepa PRIVATE JEPA_BLAS)
endif()
set_target_properties(jepa PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON
    VERSION ${PROJECT_VERSION} SOVERSION 1)
if(JEPA_TOOLS)
    add_subdirectory(tools)
endif()

if(JEPA_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(cmake/install.cmake)
endif()
