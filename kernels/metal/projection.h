#pragma once
#import <Metal/Metal.h>
#include <array>

namespace jepa::kernels::metal {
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
