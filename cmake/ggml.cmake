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
