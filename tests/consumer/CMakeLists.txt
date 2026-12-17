cmake_minimum_required(VERSION 3.24)
project(jepa_consumer LANGUAGES C)
find_package(jepa CONFIG REQUIRED)
add_executable(check-install main.c)
target_link_libraries(check-install PRIVATE jepa::jepa)

# Link the frozen ABI 1 signatures and symbols against the relocated runtime.
add_executable(check-abi ../abi.c)
target_compile_features(check-abi PRIVATE c_std_11)
target_link_libraries(check-abi PRIVATE jepa::jepa)
