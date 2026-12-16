int check_projection();

int main() {
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("fma"))
        return 77;
    return check_projection();
}
