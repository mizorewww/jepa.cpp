#include <cstdio>
#include <cstring>

int check_projection(bool profile);

int main(int argc, char **argv) {
    const bool profile = argc == 2 && std::strcmp(argv[1], "--profile") == 0;
    if (argc != 1 && !profile) {
        std::fprintf(stderr, "usage: test-projection [--profile]\n");
        return 2;
    }
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("fma"))
        return 77;
    return check_projection(profile);
}
