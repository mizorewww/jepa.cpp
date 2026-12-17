#pragma once
#import <Metal/Metal.h>
#include <array>

namespace jepa::kernels::metal {
inline constexpr unsigned attention_threads = 16 * 32;

// Each of the 12 projection heads transposes its own dense 64 x 64 FP32
// matrix. Both disjoint, float-aligned buffers are owned by the caller.
inline void pack_qkv(const float *src, float *dst) {
    for (unsigned head = 0; head < 12; ++head)
        for (unsigned k = 0; k < 64; ++k)
            for (unsigned c = 0; c < 64; ++c)
                dst[(head * 64 + k) * 64 + c] = src[(head * 64 + c) * 64 + k];
}

// Rows, output width, reduction width and split count. Zero splits tag
// the final-query grid. The same four words select and specialize the kernel.
using projection_shape = std::array<unsigned, 4>;
inline constexpr std::array<projection_shape, 6> projections{{
    {192, 768, 64, 1},
    {192, 768, 64, 0},
    {192, 64, 256, 4},
    {64, 64, 256, 8},
    {640, 64, 64, 1},
    {640, 384, 64, 1},
}};

inline id<MTLFunction> fixed_product(id<MTLLibrary> lib, const projection_shape &shape,
                                     NSError **error) {
    static_assert(sizeof(projection_shape) == 16);
    auto constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:shape.data() type:MTLDataTypeUInt4 atIndex:0];
    return [lib newFunctionWithName:@"fixed_product" constantValues:constants error:error];
}
} // namespace jepa::kernels::metal
