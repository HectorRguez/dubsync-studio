cmake_minimum_required(VERSION 3.22)
project(dubsync_tbdub LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio objdetect)
find_package(OpenMP REQUIRED)
find_package(nlohmann_json REQUIRED)

set(SD_CPP_ROOT "/src/stable-diffusion.cpp" CACHE PATH "Path to leejet/stable-diffusion.cpp source")
set(SD_CPP_BUILD "/src/stable-diffusion.cpp/build" CACHE PATH "Path to stable-diffusion.cpp build dir")
set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "Path to ONNX Runtime C++ SDK")

add_executable(dubsync_tbdub src/dubsync_tbdub.cpp)
target_include_directories(dubsync_tbdub PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../common
    ${SD_CPP_ROOT}/include
    ${SD_CPP_ROOT}/src
    ${SD_CPP_ROOT}/src/core
    ${SD_CPP_ROOT}/thirdparty
    ${SD_CPP_ROOT}/ggml/include
    ${SD_CPP_BUILD}/generated
    ${ONNXRUNTIME_ROOT}/include
    ${OpenCV_INCLUDE_DIRS}
)
file(GLOB_RECURSE SD_ALL_STATIC_LIBS "${SD_CPP_BUILD}/*.a")
message(STATUS "Linking stable-diffusion.cpp static libs: ${SD_ALL_STATIC_LIBS}")

target_link_directories(dubsync_tbdub PRIVATE
    ${ONNXRUNTIME_ROOT}/lib
    /usr/local/cuda/lib64
    /usr/local/cuda/lib64/stubs
)
target_link_libraries(dubsync_tbdub PRIVATE
    -Wl,--start-group
    ${SD_ALL_STATIC_LIBS}
    -Wl,--end-group
    onnxruntime
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
    nlohmann_json::nlohmann_json
    cuda
    cudart
    cublas
    cublasLt
    pthread
    dl
)
target_compile_options(dubsync_tbdub PRIVATE -O3 -march=x86-64-v3)
target_compile_definitions(dubsync_tbdub PRIVATE SD_USE_CUDA=1 GGML_MAX_NAME=160)

add_executable(test_tbdub_math tests/test_tbdub_math.cpp)
target_include_directories(test_tbdub_math PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common)
target_compile_options(test_tbdub_math PRIVATE -O2)
