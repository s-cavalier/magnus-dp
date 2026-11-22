cmake_minimum_required(VERSION 3.20)

project(magnus LANGUAGES CXX)

option(MAGNUS_ENABLE_JAX_FFI "Build JAX FFI registration hooks" ON)
option(MAGNUS_ENABLE_OPENMP "Enable OpenMP support when available" ON)
option(MAGNUS_ENABLE_VJP "Compile VJP and forward VJP-recording kernels" ON)

find_package(BLAS REQUIRED)
find_package(TBB REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

if(MAGNUS_ENABLE_OPENMP)
    find_package(OpenMP)
endif()

set(MAGNUS_GL_MAX_ORDER 64 CACHE STRING "Maximum generated Gauss-Legendre order")

set(MAGNUS_FIXED_DIMS "2;3;4" CACHE STRING
    "Matrix dimensions to instantiate as Fixed<N> backends")

set(MAGNUS_NUMERIC_TYPES "f32;f64;c32;c64" CACHE STRING
    "Numeric types to compile (f32, f64, c32, c64)")
set(MAGNUS_MATRIX_BACKENDS "Fixed;Manual;Blas;SpaceCurve" CACHE STRING
    "Matrix backends to compile (Fixed, Fixed2..Fixed8, Manual, Blas, SpaceCurve)")
set(MAGNUS_INTEGRATORS "Boole;Simpson;Trapezoid;Riemann" CACHE STRING
    "Integrator backends to compile")
set(MAGNUS_GL_BACKENDS "threadpool;openmp;serial" CACHE STRING
    "Gauss-Legendre execution backends to compile")
set(MAGNUS_KERNEL_OPS "one;many;sum" CACHE STRING
    "Kernel operations to compile")

function(magnus_validate_selection variable)
    set(allowed_values ${ARGN})
    if("${${variable}}" STREQUAL "")
        message(FATAL_ERROR "${variable} must contain at least one value")
    endif()

    foreach(value IN LISTS ${variable})
        if(NOT value IN_LIST allowed_values)
            list(JOIN allowed_values ", " allowed_text)
            message(FATAL_ERROR
                "Invalid ${variable} entry '${value}'. Allowed values: ${allowed_text}")
        endif()
    endforeach()
endfunction()

foreach(MAGNUS_FIXED_DIM IN LISTS MAGNUS_FIXED_DIMS)
    if(NOT MAGNUS_FIXED_DIM MATCHES "^[2-8]$")
        message(FATAL_ERROR
            "MAGNUS_FIXED_DIMS entries must be integers in the range 2..8; "
            "got '${MAGNUS_FIXED_DIM}'")
    endif()
endforeach()

magnus_validate_selection(MAGNUS_NUMERIC_TYPES f32 f64 c32 c64)
magnus_validate_selection(MAGNUS_MATRIX_BACKENDS
    Fixed Fixed2 Fixed3 Fixed4 Fixed5 Fixed6 Fixed7 Fixed8 Manual Blas SpaceCurve)
magnus_validate_selection(MAGNUS_INTEGRATORS Boole Simpson Trapezoid Riemann)
magnus_validate_selection(MAGNUS_GL_BACKENDS threadpool openmp serial)
magnus_validate_selection(MAGNUS_KERNEL_OPS one many sum)

set(MAGNUS_NUMERIC_BACKEND_TYPE_LIST "")
foreach(numeric_type IN LISTS MAGNUS_NUMERIC_TYPES)
    set(MAGNUS_NUMERIC_ENABLE_${numeric_type} ON)
    if(numeric_type STREQUAL "f32")
        list(APPEND MAGNUS_NUMERIC_BACKEND_TYPE_LIST "NumBackend<f32>")
    elseif(numeric_type STREQUAL "f64")
        list(APPEND MAGNUS_NUMERIC_BACKEND_TYPE_LIST "NumBackend<f64>")
    elseif(numeric_type STREQUAL "c32")
        list(APPEND MAGNUS_NUMERIC_BACKEND_TYPE_LIST "NumBackend<c32>")
    elseif(numeric_type STREQUAL "c64")
        list(APPEND MAGNUS_NUMERIC_BACKEND_TYPE_LIST "NumBackend<c64>")
    endif()
endforeach()
string(JOIN ", " MAGNUS_NUMERIC_BACKEND_TYPES ${MAGNUS_NUMERIC_BACKEND_TYPE_LIST})

set(MAGNUS_MATRIX_BACKEND_TYPE_LIST "")
foreach(matrix_backend IN LISTS MAGNUS_MATRIX_BACKENDS)
    if(matrix_backend STREQUAL "Fixed")
        foreach(fixed_dim IN LISTS MAGNUS_FIXED_DIMS)
            list(APPEND MAGNUS_MATRIX_BACKEND_TYPE_LIST "FixedBackend<${fixed_dim}>")
        endforeach()
    elseif(matrix_backend MATCHES "^Fixed([2-8])$")
        set(fixed_dim "${CMAKE_MATCH_1}")
        if(NOT fixed_dim IN_LIST MAGNUS_FIXED_DIMS)
            message(FATAL_ERROR
                "${matrix_backend} is selected in MAGNUS_MATRIX_BACKENDS, but ${fixed_dim} "
                "is not selected in MAGNUS_FIXED_DIMS")
        endif()
        list(APPEND MAGNUS_MATRIX_BACKEND_TYPE_LIST "FixedBackend<${fixed_dim}>")
    elseif(matrix_backend STREQUAL "Manual")
        list(APPEND MAGNUS_MATRIX_BACKEND_TYPE_LIST "ManualBackend")
    elseif(matrix_backend STREQUAL "Blas")
        list(APPEND MAGNUS_MATRIX_BACKEND_TYPE_LIST "BlasBackend")
    elseif(matrix_backend STREQUAL "SpaceCurve")
        list(APPEND MAGNUS_MATRIX_BACKEND_TYPE_LIST "SpaceCurve::Backend")
    endif()
endforeach()
list(REMOVE_DUPLICATES MAGNUS_MATRIX_BACKEND_TYPE_LIST)
if(NOT MAGNUS_MATRIX_BACKEND_TYPE_LIST)
    message(FATAL_ERROR
        "MAGNUS_MATRIX_BACKENDS did not select a backend. "
        "The Fixed selection requires at least one MAGNUS_FIXED_DIMS entry.")
endif()
string(JOIN ", " MAGNUS_MATRIX_BACKEND_TYPES ${MAGNUS_MATRIX_BACKEND_TYPE_LIST})

set(MAGNUS_INTEGRATOR_BACKEND_TYPE_LIST "")
foreach(integrator IN LISTS MAGNUS_INTEGRATORS)
    if(integrator STREQUAL "Riemann")
        list(APPEND MAGNUS_INTEGRATOR_BACKEND_TYPE_LIST "DefaultIntBackend")
    else()
        list(APPEND MAGNUS_INTEGRATOR_BACKEND_TYPE_LIST "${integrator}Backend")
    endif()
endforeach()
string(JOIN ", " MAGNUS_INTEGRATOR_BACKEND_TYPES ${MAGNUS_INTEGRATOR_BACKEND_TYPE_LIST})

set(MAGNUS_GL_BACKEND_TYPE_LIST "")
foreach(gl_backend IN LISTS MAGNUS_GL_BACKENDS)
    if(gl_backend STREQUAL "threadpool")
        list(APPEND MAGNUS_GL_BACKEND_TYPE_LIST "GLThreadPoolBackend")
    elseif(gl_backend STREQUAL "openmp")
        list(APPEND MAGNUS_GL_BACKEND_TYPE_LIST "GLOpenMPBackend")
    elseif(gl_backend STREQUAL "serial")
        list(APPEND MAGNUS_GL_BACKEND_TYPE_LIST "GLForLoopBackend")
    endif()
endforeach()
string(JOIN ", " MAGNUS_GL_BACKEND_TYPES ${MAGNUS_GL_BACKEND_TYPE_LIST})

foreach(kernel_op IN LISTS MAGNUS_KERNEL_OPS)
    string(TOUPPER "${kernel_op}" kernel_op_upper)
    set(MAGNUS_KERNEL_ENABLE_${kernel_op_upper} ON)
endforeach()

message(STATUS "Magnus numeric types: ${MAGNUS_NUMERIC_TYPES}")
message(STATUS "Magnus matrix backends: ${MAGNUS_MATRIX_BACKENDS}")
message(STATUS "Magnus integrators: ${MAGNUS_INTEGRATORS}")
message(STATUS "Magnus GL backends: ${MAGNUS_GL_BACKENDS}")
message(STATUS "Magnus kernel operations: ${MAGNUS_KERNEL_OPS}")
message(STATUS "Magnus VJP support: ${MAGNUS_ENABLE_VJP}")

set(MAGNUS_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${MAGNUS_GENERATED_INCLUDE_DIR}")
configure_file(
    src/pyapi/build_config.hpp.in
    "${MAGNUS_GENERATED_INCLUDE_DIR}/magnus_build_config.hpp"
)

set(MAGNUS_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/magnus")
set(MAGNUS_GENERATED_TYPING_FILE "${CMAKE_CURRENT_BINARY_DIR}/_generated_typing.pyi")

set(MAGNUS_POET_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/extern/poet"
    CACHE PATH "Path to the POET git submodule"
)

if(NOT EXISTS "${MAGNUS_POET_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "POET submodule not found at ${MAGNUS_POET_DIR}. "
        "Run: git submodule update --init --recursive"
    )
endif()

set(POET_BUILD_TESTS OFF CACHE BOOL "Build POET tests" FORCE)
set(POET_BUILD_EXAMPLES OFF CACHE BOOL "Build POET examples" FORCE)
set(POET_BUILD_BENCHMARKS OFF CACHE BOOL "Build POET benchmarks" FORCE)
set(POET_BUILD_DEVEL OFF CACHE BOOL "Build POET development utilities" FORCE)
add_subdirectory(
    "${MAGNUS_POET_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/extern/poet"
    EXCLUDE_FROM_ALL
)

add_custom_target(magnus_package_stage
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/src/pyapi/magnus"
        "${MAGNUS_PACKAGE_DIR}"
    COMMENT "Staging magnus Python package"
)

add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gl-nodes.cpp

    COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/src/gen_nodes.py
        ${MAGNUS_GL_MAX_ORDER}
        ${CMAKE_CURRENT_BINARY_DIR}/gl-nodes.cpp

    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/gen_nodes.py
    VERBATIM
)

add_library(magnus_core STATIC
    src/gausslegendre.cpp
    src/pyapi/backends.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/gl-nodes.cpp
)

target_sources(magnus_core PRIVATE
    include/gausslegendre.hpp
    include/gausslegendre_backends.hpp
    include/grad.hpp
    include/graddata.hpp
    include/magnus.hpp
    include/memory.hpp
    include/linalg/backends.hpp
    include/linalg/blas.hpp
    include/linalg/fixed.hpp
    include/linalg/generic.hpp
    include/linalg/manual.hpp
    include/linalg/matrix.hpp
    include/linalg/spacecurve.hpp
    include/integration/backends.hpp
    include/integration/boole.hpp
    include/integration/default.hpp
    include/integration/integrate.hpp
    include/integration/simpson.hpp
    include/integration/trapezoid.hpp
    src/pyapi/backends.hpp
    src/pyapi/dispatch.hpp
)

set_source_files_properties(
    ${CMAKE_CURRENT_BINARY_DIR}/gl-nodes.cpp
    PROPERTIES
    GENERATED TRUE
)

target_compile_features(magnus_core PUBLIC cxx_std_23)
target_compile_options(magnus_core PUBLIC
    -O3
    -march=native
    -fcx-limited-range
    -fno-signed-zeros
)

target_include_directories(magnus_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/pyapi"
        "${MAGNUS_GENERATED_INCLUDE_DIR}"
)
target_link_libraries(magnus_core PUBLIC BLAS::BLAS TBB::tbb poet::poet)
target_link_libraries(magnus_core PUBLIC atomic)

if(OpenMP_CXX_FOUND)
    target_link_libraries(magnus_core PUBLIC OpenMP::OpenMP_CXX)
endif()

set_target_properties(magnus_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(magnus_typing_gen
    src/pyapi/typing_gen.cpp
)

target_include_directories(magnus_typing_gen PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pyapi"
    "${MAGNUS_GENERATED_INCLUDE_DIR}"
)
target_link_libraries(magnus_typing_gen PRIVATE magnus_core)
target_compile_features(magnus_typing_gen PRIVATE cxx_std_23)
target_compile_options(magnus_typing_gen PRIVATE
    -O3
    -march=native
    -fcx-limited-range
    -fno-signed-zeros
)

add_custom_command(
    OUTPUT ${MAGNUS_GENERATED_TYPING_FILE}
    COMMAND $<TARGET_FILE:magnus_typing_gen> ${MAGNUS_GENERATED_TYPING_FILE}
    DEPENDS magnus_typing_gen magnus_package_stage
    VERBATIM
)

add_custom_target(magnus_generated_typing DEPENDS ${MAGNUS_GENERATED_TYPING_FILE})

set(MAGNUS_PYBIND11_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/extern/pybind11"
    CACHE PATH "Path to the pybind11 git submodule"
)

if(NOT EXISTS "${MAGNUS_PYBIND11_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "pybind11 submodule not found at ${MAGNUS_PYBIND11_DIR}. "
        "Run: git submodule update --init --recursive"
    )
endif()

set(PYBIND11_FINDPYTHON ON CACHE BOOL "Use CMake FindPython for pybind11" FORCE)
add_subdirectory("${MAGNUS_PYBIND11_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/extern/pybind11" EXCLUDE_FROM_ALL)

pybind11_add_module(magnus_python
    src/pyapi/pybind.cpp
)

target_include_directories(magnus_python PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pyapi"
    "${MAGNUS_GENERATED_INCLUDE_DIR}"
)

if(MAGNUS_ENABLE_JAX_FFI)
    set(MAGNUS_JAX_INCLUDE_DIR "" CACHE PATH "Path to JAX's bundled XLA FFI include directory")

    if(NOT MAGNUS_JAX_INCLUDE_DIR)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" "-c" "from jax import ffi; print(ffi.include_dir())"
            RESULT_VARIABLE MAGNUS_JAX_INCLUDE_RESULT
            OUTPUT_VARIABLE MAGNUS_JAX_INCLUDE_DIR
            ERROR_VARIABLE MAGNUS_JAX_INCLUDE_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )

        if(NOT MAGNUS_JAX_INCLUDE_RESULT EQUAL 0)
            message(FATAL_ERROR
                "MAGNUS_ENABLE_JAX_FFI=ON requires JAX to be importable by "
                "${Python3_EXECUTABLE}.\n${MAGNUS_JAX_INCLUDE_ERROR}"
            )
        endif()
    endif()

    if(NOT EXISTS "${MAGNUS_JAX_INCLUDE_DIR}/xla/ffi/api/ffi.h")
        message(FATAL_ERROR
            "Could not find xla/ffi/api/ffi.h under MAGNUS_JAX_INCLUDE_DIR="
            "${MAGNUS_JAX_INCLUDE_DIR}"
        )
    endif()

    target_sources(magnus_python PRIVATE src/pyapi/jax_ffi.cpp)
    target_include_directories(magnus_python PRIVATE "${MAGNUS_JAX_INCLUDE_DIR}")
    target_compile_definitions(magnus_python PRIVATE MAGNUS_ENABLE_JAX_FFI=1)
endif()

target_link_libraries(magnus_python PRIVATE magnus_core)
target_link_libraries(magnus_python PRIVATE atomic)
target_compile_features(magnus_python PRIVATE cxx_std_23)
target_compile_options(magnus_python PRIVATE
    -O3
    -march=native
)
set_target_properties(magnus_python PROPERTIES OUTPUT_NAME _core)
add_dependencies(magnus_python magnus_generated_typing)

add_custom_command(TARGET magnus_python POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${MAGNUS_GENERATED_TYPING_FILE}"
        "${MAGNUS_PACKAGE_DIR}/_generated_typing.pyi"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:magnus_python>
        "${MAGNUS_PACKAGE_DIR}/$<TARGET_FILE_NAME:magnus_python>"
)
