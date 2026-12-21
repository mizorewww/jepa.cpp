set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

add_executable(test-dispatch dispatch.cpp)
target_compile_features(test-dispatch PRIVATE cxx_std_17)
add_test(NAME dispatch COMMAND test-dispatch)

add_executable(test-device-plan device_plan.cpp)
target_compile_features(test-device-plan PRIVATE cxx_std_17)
add_test(NAME device_plan_math COMMAND test-device-plan)

find_package(Threads REQUIRED)
add_executable(test-team team.cpp)
target_compile_features(test-team PRIVATE cxx_std_17)
target_link_libraries(test-team PRIVATE Threads::Threads)
add_test(NAME team COMMAND test-team)
set_tests_properties(team PROPERTIES TIMEOUT 30)

add_executable(test-abi abi.c)
target_compile_features(test-abi PRIVATE c_std_11)
target_link_libraries(test-abi PRIVATE jepa)
add_test(NAME abi COMMAND test-abi)

add_executable(test-attention short_attention.cpp)
target_compile_features(test-attention PRIVATE cxx_std_17)
add_test(NAME short_attention COMMAND test-attention)

add_executable(test-activation-storage activation_storage.cpp)
target_compile_features(test-activation-storage PRIVATE cxx_std_17)
add_test(NAME activation_storage COMMAND test-activation-storage)

add_executable(test-normalize normalize.cpp)
target_compile_features(test-normalize PRIVATE cxx_std_17)
add_test(NAME normalize COMMAND test-normalize)

add_executable(test-gelu gelu.cpp)
if(jepa_native_x86)
    set_source_files_properties(gelu.cpp PROPERTIES COMPILE_OPTIONS "-march=native")
endif()
target_compile_features(test-gelu PRIVATE cxx_std_17)
add_test(NAME gelu COMMAND test-gelu)

if(APPLE AND JEPA_APPLE_SCORE)
    add_executable(test-apple-mlp apple_mlp.cpp)
    target_compile_features(test-apple-mlp PRIVATE cxx_std_17)
    target_compile_definitions(test-apple-mlp PRIVATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(test-apple-mlp PRIVATE "-framework Accelerate")
    add_test(NAME apple_mlp COMMAND test-apple-mlp)
    set_tests_properties(apple_mlp PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(jepa_x86_kernels)
    add_executable(test-projection projection_main.cpp projection.cpp)
    target_compile_features(test-projection PRIVATE cxx_std_17)
    set_source_files_properties(projection.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mfma")
    add_test(NAME projection COMMAND test-projection)
    set_tests_properties(projection PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(jepa_avx2_kernels)
    add_executable(test-avx2 test_avx2_main.cpp test_avx2.cpp)
    target_compile_features(test-avx2 PRIVATE cxx_std_17)
    set_source_files_properties(test_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    add_test(NAME avx2 COMMAND test-avx2)
    set_tests_properties(avx2 PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(test-plan test-plan.cpp ../src/plan.cpp)
target_include_directories(test-plan PRIVATE ../include)
target_compile_features(test-plan PRIVATE cxx_std_17)
add_test(NAME plan COMMAND test-plan)

add_executable(jepa-parity parity.cpp)
target_compile_features(jepa-parity PRIVATE cxx_std_17)
target_link_libraries(jepa-parity PRIVATE jepa)
if(JEPA_PARITY)
    find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
    if(APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(NAME package_paths COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/package_paths.py)
    endif()
    set(sample "${PROJECT_BINARY_DIR}/sample")
    add_test(NAME reference COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/reference.py ${sample})
    set_tests_properties(reference PROPERTIES FIXTURES_SETUP reference)
    add_test(NAME reference64 COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/reference.py ${sample}/lewm64 --width 64)
    set_tests_properties(reference64 PROPERTIES FIXTURES_SETUP reference64)
    add_test(NAME lewm64 COMMAND jepa-parity ${sample}/lewm64)
    set_tests_properties(lewm64 PROPERTIES FIXTURES_REQUIRED reference64)
    add_test(NAME toy_cases COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/toy_cases.py)
    add_test(NAME work_count COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/bound.py ${sample}/model.gguf)
    set_tests_properties(work_count PROPERTIES FIXTURES_REQUIRED reference)
    add_test(NAME parity COMMAND jepa-parity ${sample})
    set_tests_properties(parity PROPERTIES FIXTURES_REQUIRED reference)
    add_test(NAME encoders COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/encoders.py ${sample})
    set_tests_properties(encoders PROPERTIES FIXTURES_SETUP encoders)
    foreach(model ijepa lejepa vjepa vjepa2 long-video)
        add_test(NAME ${model} COMMAND jepa-parity ${sample}/${model})
        set_tests_properties(${model} PROPERTIES FIXTURES_REQUIRED encoders)
    endforeach()
    add_test(NAME patches COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/patch_worlds.py ${sample})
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
        function(check_trajectory device name folder fixture)
            add_test(NAME trajectory_${device}_${name} COMMAND ${CMAKE_COMMAND} -E env
                ${binding_env} JEPA_TRACE_DISPATCH=1 NVIDIA_TF32_OVERRIDE=0 ${Python3_EXECUTABLE}
                ${PROJECT_SOURCE_DIR}/tests/resident_rollout.py ${folder}/model.gguf ${device})
            set_tests_properties(trajectory_${device}_${name} PROPERTIES FIXTURES_REQUIRED ${fixture})
        endfunction()
        check_trajectory(CPU lewm ${sample} reference)
        if(JEPA_METAL_SCORE)
            check_trajectory(MTL0 lewm ${sample} reference)
        endif()
        foreach(kind token factorized ac-block ac-interleaved)
            check_trajectory(CPU ${kind} ${sample}/${kind} patches)
            if(JEPA_METAL_SCORE)
                check_trajectory(MTL0 ${kind} ${sample}/${kind} patches)
            endif()
        endforeach()
        add_test(NAME hierarchy COMMAND ${CMAKE_COMMAND} -E env
            ${binding_env} ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/hierarchy.py ${sample}/hjepa)
        add_test(NAME python_api COMMAND ${CMAKE_COMMAND} -E env
            ${binding_env} ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/python_api.py ${sample})
        set_tests_properties(python_api PROPERTIES FIXTURES_REQUIRED "reference;encoders;patches")
        add_test(NAME quantization COMMAND ${CMAKE_COMMAND} -E env
            ${binding_env} ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/bench/quantize.py ${sample}/bundle ${sample}/quantized)
        set_tests_properties(quantization PROPERTIES FIXTURES_REQUIRED reference)
    endif()
    if(JEPA_TOOLS)
        add_test(NAME score_reference COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/bench/score_reference.py ${sample}/bundle
            64 8 ${sample}/bench-reference.bin)
        set_tests_properties(score_reference PROPERTIES FIXTURES_REQUIRED reference
            FIXTURES_SETUP score_reference)
        add_test(NAME checked_bench COMMAND jepa-bench ${sample}/model.gguf CPU
            2 64 8 3 ${sample}/bench-reference.bin)
        set_tests_properties(checked_bench PROPERTIES FIXTURES_REQUIRED "reference;score_reference")
        add_test(NAME reject_team_cycles COMMAND ${CMAKE_COMMAND} -E env
            JEPA_BENCH_TEAM_CYCLES=1 JEPA_SCORE_MODE=step $<TARGET_FILE:jepa-bench>
            ${sample}/model.gguf CPU 2 64 8 3)
        set_tests_properties(reject_team_cycles PROPERTIES FIXTURES_REQUIRED reference
            PASS_REGULAR_EXPRESSION "team cycles require specialized CPU with multiple workers")
        add_test(NAME reject_single_cycles COMMAND ${CMAKE_COMMAND} -E env
            JEPA_BENCH_CYCLES=1 $<TARGET_FILE:jepa-bench> ${sample}/model.gguf CPU 2 64 8 3)
        set_tests_properties(reject_single_cycles PROPERTIES FIXTURES_REQUIRED reference
            PASS_REGULAR_EXPRESSION "cycle counting requires CPU with one worker")
        if(BUILD_SHARED_LIBS AND (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
            set_tests_properties(checked_bench PROPERTIES
                ENVIRONMENT "JEPA_BENCH_EXPECT_LIBRARY=$<TARGET_FILE:jepa>"
                PASS_REGULAR_EXPRESSION "verified_library=1")
            add_test(NAME wrong_bench_library COMMAND ${CMAKE_COMMAND} -E env
                JEPA_BENCH_EXPECT_LIBRARY=$<TARGET_FILE:jepa-bench> $<TARGET_FILE:jepa-bench>
                ${sample}/model.gguf CPU 2 64 8 3)
            set_tests_properties(wrong_bench_library PROPERTIES FIXTURES_REQUIRED reference
                PASS_REGULAR_EXPRESSION "unexpected scoring library")
        endif()
        add_test(NAME cli COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/cli.py $<TARGET_FILE:jepa-cli> ${sample})
        set_tests_properties(cli PROPERTIES FIXTURES_REQUIRED reference)
        add_test(NAME loader COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test_loader.py $<TARGET_FILE:jepa-info>)
    endif()
endif()

if(JEPA_PARITY AND JEPA_TOOLS)
    add_test(NAME reject_specialized_shape COMMAND ${CMAKE_COMMAND} -E env
        JEPA_SCORE_MODE=specialized $<TARGET_FILE:jepa-bench> ${sample}/model.gguf CPU 1 4 2 1)
    set_tests_properties(reject_specialized_shape PROPERTIES FIXTURES_REQUIRED reference
        PASS_REGULAR_EXPRESSION "unsupported specialized score shape or model")
endif()

if(JEPA_PARITY AND JEPA_TOOLS AND (JEPA_APPLE_SCORE OR JEPA_GPU_SCORE OR JEPA_METAL_SCORE OR jepa_x86_kernels OR jepa_avx2_kernels))
    set(special "${sample}/score64")
    add_test(NAME score_model COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/reference.py ${special} --width 64 --heads 4)
    set_tests_properties(score_model PROPERTIES FIXTURES_SETUP score_model)
    add_test(NAME specialized_work COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/bound.py ${sample}/model.gguf ${special}/model.gguf)
    set_tests_properties(specialized_work PROPERTIES FIXTURES_REQUIRED "reference;score_model")
    add_test(NAME score_oracle COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/bench/score_reference.py ${special}/bundle 64 8 ${special}/oracle.bin)
    set_tests_properties(score_oracle PROPERTIES FIXTURES_REQUIRED score_model FIXTURES_SETUP score_oracle)
    add_test(NAME reject_persistent_cpu COMMAND ${CMAKE_COMMAND} -E env JEPA_SCORE_MODE=persistent
        $<TARGET_FILE:jepa-bench> ${special}/model.gguf CPU 4 64 8 5)
    set_tests_properties(reject_persistent_cpu PROPERTIES FIXTURES_REQUIRED score_model
        PASS_REGULAR_EXPRESSION "persistent scoring requires FP32 Metal")
    function(check_scorer device threads)
        add_test(NAME score_${device} COMMAND ${CMAKE_COMMAND} -E env JEPA_SCORE_MODE=specialized
            JEPA_TRACE_DISPATCH=1 NVIDIA_TF32_OVERRIDE=0 $<TARGET_FILE:jepa-bench>
            ${special}/model.gguf ${device} ${threads} 64 8 5 ${special}/oracle.bin)
        set_tests_properties(score_${device} PROPERTIES FIXTURES_REQUIRED score_oracle)
    endfunction()
    if(APPLE AND JEPA_APPLE_SCORE)
        check_scorer(CPU 4)
        if(BUILD_SHARED_LIBS)
            add_test(NAME apple_workers COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
                JEPA_SCORE_MODE=specialized JEPA_TRACE_DISPATCH=1
                ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/apple_workers.py
                ${special}/model.gguf ${special}/bundle)
            set_tests_properties(apple_workers PROPERTIES FIXTURES_REQUIRED score_model TIMEOUT 120)
        endif()
    elseif(jepa_x86_kernels OR jepa_avx2_kernels)
        check_scorer(CPU 8)
        set_tests_properties(score_CPU PROPERTIES SKIP_REGULAR_EXPRESSION
            "specialized score unavailable for this build or device")
    endif()
    if(BUILD_SHARED_LIBS AND (JEPA_APPLE_SCORE OR jepa_x86_kernels OR jepa_avx2_kernels))
        add_test(NAME cpu_contexts COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
            ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/cpu_contexts.py ${special}/model.gguf)
        set_tests_properties(cpu_contexts PROPERTIES FIXTURES_REQUIRED score_model TIMEOUT 120
            SKIP_REGULAR_EXPRESSION "specialized score unavailable for this build or device")
    endif()
    if(APPLE AND JEPA_METAL_SCORE)
        check_scorer(MTL0 1)
        add_test(NAME score_persistent COMMAND ${CMAKE_COMMAND} -E env JEPA_SCORE_MODE=persistent
            JEPA_TRACE_DISPATCH=1 $<TARGET_FILE:jepa-bench>
            ${special}/model.gguf MTL0 1 64 8 5 ${special}/oracle.bin)
        set_tests_properties(score_persistent PROPERTIES FIXTURES_REQUIRED score_oracle)
    endif()
    if(JEPA_GPU_SCORE AND GGML_CUDA)
        check_scorer(CUDA0 1)
    elseif(JEPA_GPU_SCORE AND GGML_HIP)
        check_scorer(ROCm0 1)
    endif()
endif()

if(APPLE AND JEPA_METAL_SCORE AND JEPA_PARITY AND JEPA_TOOLS AND BUILD_SHARED_LIBS)
    add_test(NAME metal_history COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        JEPA_PLAN_MODE=host
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/gpu_history.py ${special}/model.gguf MTL0)
    add_test(NAME metal_planning COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        JEPA_SCORE_MODE=specialized JEPA_PLAN_MODE=resident
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/device_plan.py ${special}/model.gguf MTL0)
    add_test(NAME metal_packed_score COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        JEPA_SCORE_MODE=specialized
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/packed_score.py ${special}/bundle)
    add_test(NAME persistent_planning COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        JEPA_SCORE_MODE=persistent JEPA_PLAN_MODE=resident
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/device_plan.py ${special}/model.gguf MTL0)
    add_test(NAME persistent_inputs COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/persistent_score.py ${special}/model.gguf)
    add_test(NAME metal_contexts COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/metal_contexts.py ${special}/model.gguf)
    set_tests_properties(metal_contexts PROPERTIES FIXTURES_REQUIRED score_model TIMEOUT 120)
    set_tests_properties(metal_history metal_planning metal_packed_score persistent_planning persistent_inputs
        PROPERTIES FIXTURES_REQUIRED score_model)
endif()

if(JEPA_GPU_SCORE AND JEPA_PARITY AND JEPA_TOOLS AND BUILD_SHARED_LIBS)
    if(GGML_CUDA)
        set(plan_device CUDA0)
    else()
        set(plan_device ROCm0)
    endif()
    add_test(NAME gpu_planning COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        JEPA_SCORE_MODE=specialized JEPA_PLAN_MODE=resident NVIDIA_TF32_OVERRIDE=0
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/device_plan.py ${special}/model.gguf ${plan_device})
    add_test(NAME gpu_history COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        NVIDIA_TF32_OVERRIDE=0 JEPA_PLAN_MODE=host
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/gpu_history.py ${special}/model.gguf ${plan_device})
    add_test(NAME gpu_contexts COMMAND ${CMAKE_COMMAND} -E env ${binding_env}
        ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/gpu_contexts.py ${plan_device} ${special}/model.gguf)
    set_tests_properties(gpu_planning gpu_history gpu_contexts PROPERTIES FIXTURES_REQUIRED score_model)
    set_tests_properties(gpu_contexts PROPERTIES TIMEOUT 150)
endif()

if(APPLE AND JEPA_METAL_SCORE)
    add_executable(test-metal-projection metal_projection.mm)
    set_target_properties(test-metal-projection PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    target_compile_options(test-metal-projection PRIVATE -fobjc-arc)
    target_include_directories(test-metal-projection PRIVATE "${PROJECT_BINARY_DIR}")
    target_link_libraries(test-metal-projection PRIVATE "-framework Metal" "-framework Foundation")
    if(JEPA_PARITY)
        add_test(NAME metal_projection COMMAND test-metal-projection)
    endif()
endif()

if(JEPA_GPU_SCORE)
    add_executable(test-gpu-projection gpu_projection.cu)
    if(GGML_HIP)
        set_source_files_properties(gpu_projection.cu PROPERTIES LANGUAGE HIP)
        set_target_properties(test-gpu-projection PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
    else()
        set_target_properties(test-gpu-projection PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    endif()
    if(JEPA_PARITY)
        add_test(NAME gpu_projection COMMAND test-gpu-projection)
    endif()
endif()
