cmake_minimum_required(VERSION 3.22)
project(dubsync_stems LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)

set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "Path to ONNX Runtime C++ SDK")

add_executable(dubsync_stems src/dubsync_stems.cpp)
target_include_directories(dubsync_stems PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../common
    ${ONNXRUNTIME_ROOT}/include
)
target_link_directories(dubsync_stems PRIVATE ${ONNXRUNTIME_ROOT}/lib)
target_link_libraries(dubsync_stems PRIVATE
    PkgConfig::FFTW3F
    onnxruntime
)
target_compile_options(dubsync_stems PRIVATE -O3 -march=x86-64-v3)

add_executable(test_stems_dsp tests/test_stems_dsp.cpp)
target_include_directories(test_stems_dsp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common)
target_compile_options(test_stems_dsp PRIVATE -O2)
