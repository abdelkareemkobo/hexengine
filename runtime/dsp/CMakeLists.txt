cmake_minimum_required(VERSION 3.22.2)
project(hexrt-dsp C ASM)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)

add_library(hexrt_dsp_skel SHARED
    hexrt_dsp_impl.c
    hexrt_dsp_skel.c
)

build_idl(hexrt_dsp.idl hexrt_dsp_skel)

install(TARGETS hexrt_dsp_skel)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/hexrt_dsp.h
    ${CMAKE_CURRENT_BINARY_DIR}/hexrt_dsp_stub.c
    DESTINATION .
)
