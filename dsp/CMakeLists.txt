cmake_minimum_required(VERSION 3.22.2)
# The SDK selects its compiler flags from DSP_VERSION during project().
if(HEXAGON_ARCH)
    set(DSP_VERSION "${HEXAGON_ARCH}")
endif()
if(DSP_VERSION AND NOT PREBUILT_LIB_DIR)
    set(PREBUILT_LIB_DIR "toolv21_${DSP_VERSION}")
endif()
project(hex2-dsp C ASM)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_BINARY_DIR}
)

# Native Blood produces the ABI and IR together. An SDK container without
# host tools can import that same pair, verified against this checkout.
set(BLOOD_VM_CORE_DIR "" CACHE PATH "Directory from generate_vm_core.sh (empty: build with host Blood)")
set(vm_pkg "${CMAKE_CURRENT_SOURCE_DIR}/../experiments/blood-dsp")
set(vm_gen "${vm_pkg}/scripts/generate_vm_core.sh")
set(vm_header "${CMAKE_CURRENT_BINARY_DIR}/vm_core_blood.h")
set(vm_ir "${CMAKE_CURRENT_BINARY_DIR}/vm_core_hexagon.ll")
set(vm_obj "${CMAKE_CURRENT_BINARY_DIR}/vm_core_${DSP_VERSION}.o")
if(BLOOD_VM_CORE_DIR)
    if(BLOOD_VM_CORE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
        message(FATAL_ERROR "BLOOD_VM_CORE_DIR must differ from the CMake binary directory")
    endif()
    set(vm_inputs
        "${BLOOD_VM_CORE_DIR}/vm_core_blood.h"
        "${BLOOD_VM_CORE_DIR}/vm_core_hexagon.ll"
        "${BLOOD_VM_CORE_DIR}/vm_core.sha256")
else()
    set(vm_blood_name blood)
    if(NOT "$ENV{BLOOD_BIN}" STREQUAL "")
        set(vm_blood_name "$ENV{BLOOD_BIN}")
    endif()
    find_program(BLOOD_BIN NAMES "${vm_blood_name}" NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    set(vm_inputs "${BLOOD_BIN}")
endif()

add_custom_command(
    OUTPUT "${vm_header}" "${vm_ir}"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/vm_core.sha256"
    COMMAND "${CMAKE_COMMAND}" -E env "BLOOD_BIN=${BLOOD_BIN}"
            bash "${vm_gen}" "${CMAKE_CURRENT_BINARY_DIR}" "${BLOOD_VM_CORE_DIR}"
    DEPENDS "${vm_gen}" "${vm_pkg}/scripts/ir_to_hexagon.py"
            "${vm_pkg}/package.blood" "${vm_pkg}/src/vm_core.blood" ${vm_inputs}
    VERBATIM
)

# Do not inherit the SDK's C flags (-mhvx) or force clang's C frontend on IR.
add_custom_command(
    OUTPUT "${vm_obj}"
    COMMAND "${CMAKE_C_COMPILER}" "-m${DSP_VERSION}" -mhmx -fno-vectorize
            -fno-slp-vectorize -G0 -fPIC -O3 -Wall -Werror -c "${vm_ir}" -o "${vm_obj}"
    DEPENDS "${vm_ir}" "${CMAKE_C_COMPILER}"
    VERBATIM
)
set_source_files_properties("${vm_obj}" PROPERTIES EXTERNAL_OBJECT TRUE)
set_source_files_properties(hex2_vm.c PROPERTIES OBJECT_DEPENDS "${vm_header}")

add_library(hex2_skel SHARED
    hex2_vm.c
    hex2_hvx_pool.c
    hex2_skel.c
    "${vm_header}"
    "${vm_obj}"
)

# Hardware isolation:
#   - hex2_vm.c       : VM + DMA64 + HMX owner thread (-fno-vectorize: never executes HVX; -mhmx)
#   - hex2_hvx_pool.c : HVX worker pool (-mhvx-length=128B)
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
if(HEXAGON_ARCH STREQUAL "v79" OR HEXAGON_ARCH STREQUAL "v73")
    # Unsigned v79/v73 shells lack some compiler-rt/libgcc soft-FP helpers (e.g. __qf_convert_hf_to_h_rne).
    target_link_libraries(hex2_skel PRIVATE "${HEXAGON_LIB_DIR}/${HEXAGON_ARCH}/G0/pic/libgcc.a")
endif()

install(TARGETS hex2_skel)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/hex2.h
    ${CMAKE_CURRENT_BINARY_DIR}/hex2_stub.c
    DESTINATION .
)
