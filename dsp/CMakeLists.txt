cmake_minimum_required(VERSION 3.22.2)
project(hex2-dsp C ASM)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_BINARY_DIR}
)

add_library(hex2_skel SHARED
    hex2_vm.c
    hex2_hvx_pool.c
    hex2_skel.c
)

# Hardware isolation:
#   - hex2_vm.c       : VM + DMA64 + HMX owner thread (-fno-vectorize: never executes HVX; -mhmx)
#   - hex2_hvx_pool.c : 8x HVX worker pool (-mhvx-length=128B)
set_source_files_properties(hex2_vm.c PROPERTIES
    COMPILE_OPTIONS "-O3;-DNDEBUG;-fno-vectorize;-fno-slp-vectorize;-mhmx"
)
set_source_files_properties(hex2_hvx_pool.c PROPERTIES
    COMPILE_OPTIONS "-O3;-DNDEBUG;-mhvx-length=128B"
)
set_source_files_properties(hex2_skel.c PROPERTIES
    COMPILE_OPTIONS "-O3;-DNDEBUG"
)

build_idl(hex2.idl hex2_skel)

install(TARGETS hex2_skel)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/hex2.h
    ${CMAKE_CURRENT_BINARY_DIR}/hex2_stub.c
    DESTINATION .
)
