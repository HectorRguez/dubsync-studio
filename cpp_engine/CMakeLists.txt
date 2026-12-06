cmake_minimum_required(VERSION 3.22)
project(dubsync_cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED)
find_package(CURL REQUIRED)
find_package(OpenMP)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3F REQUIRED fftw3f)

# TensorRT paths (auto-detected or passed via -DTENSORRT_INCLUDE_DIR=... -DTENSORRT_LIB_DIR=...)
set(TENSORRT_INCLUDE_DIR "/usr/include/x86_64-linux-gnu" CACHE PATH "Path to NvInfer.h")
set(TENSORRT_LIB_DIR "/usr/lib/x86_64-linux-gnu" CACHE PATH "Path to libnvinfer.so")

# ONNX Runtime C++ SDK paths
set(ONNXRUNTIME_ROOT "/content/cpp_deps/onnxruntime" CACHE PATH "Path to ONNX Runtime C++ SDK")

find_library(NVINFER_LIB NAMES nvinfer HINTS ${TENSORRT_LIB_DIR} /usr/local/lib /usr/lib/x86_64-linux-gnu)
find_library(ORT_LIB NAMES onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib /usr/local/lib)

message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}, lib: ${NVINFER_LIB}")
message(STATUS "ONNX Runtime root: ${ONNXRUNTIME_ROOT}, lib: ${ORT_LIB}")

# Stage 3: Gemma 4 12B Multimodal Director + Explicit Isochrony
add_executable(dubsync_director src/dubsync_director.cpp)
target_include_directories(dubsync_director PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(dubsync_director PRIVATE ${OpenCV_LIBS} CURL::libcurl)

# Stage 1: BS-RoFormer TensorRT Stem Separator
add_executable(dubsync_stems src/dubsync_stems.cpp)
target_include_directories(dubsync_stems PRIVATE
    include
    ${TENSORRT_INCLUDE_DIR}
    ${FFTW3F_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(dubsync_stems PRIVATE
    ${NVINFER_LIB}
    CUDA::cudart
    ${FFTW3F_LIBRARIES}
)
set_target_properties(dubsync_stems PROPERTIES BUILD_RPATH "${TENSORRT_LIB_DIR}")

# Stage 5: LatentSync v1.6 (512x512) TensorRT + CUDA DDIM Kernels + ORT Apache-2.0 FaceMesh Lip-Sync Engine
add_executable(dubsync_lipsync src/dubsync_lipsync.cpp src/ddim_kernels.cu)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set_target_properties(dubsync_lipsync PROPERTIES CUDA_ARCHITECTURES "native")
endif()
target_include_directories(dubsync_lipsync PRIVATE
    include
    ${TENSORRT_INCLUDE_DIR}
    ${ONNXRUNTIME_ROOT}/include
    ${OpenCV_INCLUDE_DIRS}
    ${FFTW3F_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(dubsync_lipsync PRIVATE
    ${NVINFER_LIB}
    ${ORT_LIB}
    CUDA::cudart
    ${OpenCV_LIBS}
    ${FFTW3F_LIBRARIES}
    $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)
set_target_properties(dubsync_lipsync PROPERTIES BUILD_RPATH "${TENSORRT_LIB_DIR};${ONNXRUNTIME_ROOT}/lib")

# Stage 2 & 4 helper: Zero-PyTorch C++ WavLM-SV acoustic diarization + timeline mixer + subtitles
add_executable(dubsync_audio_tools src/dubsync_audio_tools.cpp)
target_include_directories(dubsync_audio_tools PRIVATE
    include
    ${ONNXRUNTIME_ROOT}/include
)
target_link_libraries(dubsync_audio_tools PRIVATE
    ${ORT_LIB}
)
set_target_properties(dubsync_audio_tools PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")

# Unified Zero-PyTorch C++20 End-to-End Orchestrator
add_executable(dubsync_cli src/dubsync_cli.cpp)
target_include_directories(dubsync_cli PRIVATE include)
target_link_libraries(dubsync_cli PRIVATE CURL::libcurl)
