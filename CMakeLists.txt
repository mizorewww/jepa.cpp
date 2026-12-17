cmake_minimum_required(VERSION 3.24)
project(jepa VERSION 1.0.0 LANGUAGES C CXX)

option(JEPA_TOOLS "Build command line tools" ${PROJECT_IS_TOP_LEVEL})
option(JEPA_TESTS "Build runtime tests" ${PROJECT_IS_TOP_LEVEL})
option(JEPA_PARITY "Generate and compare reference tensors with PyTorch" OFF)
option(JEPA_AVX512 "Enable runtime dispatch to x86 AVX-512 FP32 kernels" ON)
option(BUILD_SHARED_LIBS "Build shared libraries" ON)

include(FetchContent)
FetchContent_Declare(ggml
    URL https://codeload.github.com/ggml-org/ggml/tar.gz/1b7fc2e968acd728a254926a97e673ce375e0942
    URL_HASH SHA256=599f23a93a771419598462322a404708e2d41a243600f31dca6fd79bb43d7c5a)
set(GGML_BUILD_TESTS OFF)
set(GGML_BUILD_EXAMPLES OFF)
# ggml backends have their own shared-library dependencies on Linux.
if(PROJECT_IS_TOP_LEVEL AND UNIX AND NOT APPLE AND NOT CMAKE_INSTALL_RPATH)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif()
FetchContent_MakeAvailable(ggml)

add_library(jepa src/model.cpp src/graph.cpp src/encoder.cpp src/hierarchy.cpp src/rollout.cpp src/plan.cpp)
target_compile_features(jepa PRIVATE cxx_std_17)
add_library(jepa::jepa ALIAS jepa)
target_include_directories(jepa PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(jepa PRIVATE ggml)
if(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$"
        AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    if(GGML_NATIVE)
        set_source_files_properties(src/graph.cpp tests/gelu.cpp PROPERTIES
            COMPILE_OPTIONS "-march=native")
    endif()
    if(JEPA_AVX512)
        set(jepa_x86_kernels ON)
        target_sources(jepa PRIVATE src/avx512.cpp)
        target_compile_definitions(jepa PRIVATE JEPA_AVX512)
        set_source_files_properties(src/avx512.cpp PROPERTIES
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
    add_executable(jepa-bench tools/bench.cpp)
    target_compile_features(jepa-bench PRIVATE cxx_std_17)
    target_link_libraries(jepa-bench PRIVATE jepa)
    add_executable(jepa-cli tools/infer.cpp)
    target_compile_features(jepa-cli PRIVATE cxx_std_17)
    target_link_libraries(jepa-cli PRIVATE jepa)
    add_executable(jepa-info tools/info.c)
    target_link_libraries(jepa-info PRIVATE jepa)
endif()

if(JEPA_TESTS)
    enable_testing()
    add_executable(test-dispatch tests/dispatch.cpp)
    target_compile_features(test-dispatch PRIVATE cxx_std_17)
    add_test(NAME dispatch COMMAND test-dispatch)

    add_executable(test-abi tests/abi.c)
    target_compile_features(test-abi PRIVATE c_std_11)
    target_link_libraries(test-abi PRIVATE jepa)
    add_test(NAME abi COMMAND test-abi)

    add_executable(test-attention tests/short_attention.cpp)
    target_compile_features(test-attention PRIVATE cxx_std_17)
    add_test(NAME short_attention COMMAND test-attention)

    add_executable(test-gelu tests/gelu.cpp)
    target_compile_features(test-gelu PRIVATE cxx_std_17)
    add_test(NAME gelu COMMAND test-gelu)

    if(jepa_x86_kernels)
        add_executable(test-projection tests/projection_main.cpp tests/projection.cpp)
        target_compile_features(test-projection PRIVATE cxx_std_17)
        set_source_files_properties(tests/projection.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mfma")
        add_test(NAME projection COMMAND test-projection)
        set_tests_properties(projection PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(test-plan tests/test-plan.cpp src/plan.cpp)
    target_include_directories(test-plan PRIVATE include)
    target_compile_features(test-plan PRIVATE cxx_std_17)
    add_test(NAME plan COMMAND test-plan)

    add_executable(jepa-parity tests/parity.cpp)
    target_compile_features(jepa-parity PRIVATE cxx_std_17)
    target_link_libraries(jepa-parity PRIVATE jepa)
    if(JEPA_PARITY)
        find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
        set(sample "${CMAKE_CURRENT_BINARY_DIR}/sample")
        add_test(NAME reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/reference.py ${sample})
        set_tests_properties(reference PROPERTIES FIXTURES_SETUP reference)
        add_test(NAME reference64 COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/reference.py ${sample}/lewm64 --width 64)
        set_tests_properties(reference64 PROPERTIES FIXTURES_SETUP reference64)
        add_test(NAME lewm64 COMMAND jepa-parity ${sample}/lewm64)
        set_tests_properties(lewm64 PROPERTIES FIXTURES_REQUIRED reference64)
        add_test(NAME work_count COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/bound.py ${sample}/model.gguf)
        set_tests_properties(work_count PROPERTIES FIXTURES_REQUIRED reference)
        add_test(NAME parity COMMAND jepa-parity ${sample})
        set_tests_properties(parity PROPERTIES FIXTURES_REQUIRED reference)
        add_test(NAME encoders COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/encoders.py ${sample})
        set_tests_properties(encoders PROPERTIES FIXTURES_SETUP encoders)
        foreach(model ijepa lejepa vjepa vjepa2 long-video)
            add_test(NAME ${model} COMMAND jepa-parity ${sample}/${model})
            set_tests_properties(${model} PROPERTIES FIXTURES_REQUIRED encoders)
        endforeach()
        add_test(NAME patches COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/patch_worlds.py ${sample})
        set_tests_properties(patches PROPERTIES FIXTURES_SETUP patches)
        foreach(model ac-block ac-interleaved token factorized)
            add_test(NAME ${model} COMMAND jepa-parity ${sample}/${model})
            set_tests_properties(${model} PROPERTIES FIXTURES_REQUIRED patches)
        endforeach()
        if(BUILD_SHARED_LIBS)
            # Python dlopens the instrumented library. Load the same sanitizer runtime first.
            set(binding_env "JEPA_LIB=$<TARGET_FILE:jepa>")
            if(APPLE AND CMAKE_CXX_FLAGS MATCHES "fsanitize=[^ ]*address")
                execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-resource-dir
                    OUTPUT_VARIABLE clang_resource OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
                list(APPEND binding_env
                    "DYLD_INSERT_LIBRARIES=${clang_resource}/lib/darwin/libclang_rt.asan_osx_dynamic.dylib")
            endif()
            add_test(NAME hierarchy COMMAND ${CMAKE_COMMAND} -E env
                ${binding_env} ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/hierarchy.py ${sample}/hjepa)
            add_test(NAME python_api COMMAND ${CMAKE_COMMAND} -E env
                ${binding_env} ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/python_api.py ${sample})
            set_tests_properties(python_api PROPERTIES FIXTURES_REQUIRED "reference;encoders;patches")
            add_test(NAME quantization COMMAND ${CMAKE_COMMAND} -E env
                ${binding_env} ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/bench/quantize.py ${sample}/bundle ${sample}/quantized)
            set_tests_properties(quantization PROPERTIES FIXTURES_REQUIRED reference)
        endif()
        if(JEPA_TOOLS)
            add_test(NAME score_reference COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/bench/score_reference.py ${sample}/bundle
                64 8 ${sample}/bench-reference.bin)
            set_tests_properties(score_reference PROPERTIES FIXTURES_REQUIRED reference
                FIXTURES_SETUP score_reference)
            add_test(NAME checked_bench COMMAND jepa-bench ${sample}/model.gguf CPU
                2 64 8 3 ${sample}/bench-reference.bin)
            set_tests_properties(checked_bench PROPERTIES FIXTURES_REQUIRED "reference;score_reference")
            add_test(NAME cli COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.py $<TARGET_FILE:jepa-cli> ${sample})
            set_tests_properties(cli PROPERTIES FIXTURES_REQUIRED reference)
            add_test(NAME loader COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_loader.py $<TARGET_FILE:jepa-info>)
        endif()
    endif()
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(cmake/install.cmake)
endif()
