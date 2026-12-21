#include <cstdio>

int run_avx2_tests();

int main() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        std::puts("test-avx2: SKIPPED (CPU lacks AVX2+FMA)");
        return 77;
    }
    return run_avx2_tests();
}
