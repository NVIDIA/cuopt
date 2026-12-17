# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

# Add our custom Find modules to the module path
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/thirdparty")

include(GNUInstallDirs)

set(RAFT_NVTX ON)
include(../cmake/rapids_config.cmake)
include(rapids-cmake)
include(rapids-cpm)
include(rapids-cuda)
include(rapids-export)
include(rapids-find)

rapids_cuda_init_architectures(CUOPT)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../cmake")
message(STATUS "CMAKE_MODULE_PATH = ${CMAKE_MODULE_PATH}")

project(
        CUOPT
        VERSION "${RAPIDS_VERSION}"
        LANGUAGES CXX CUDA C
)

# Find CMake packages provided by installed wheels.
find_package(Python COMPONENTS Interpreter)
if(Python_FOUND)
  include(${rapids-cmake-dir}/cython-core/find_prefix_paths.cmake)
  rapids_cython_find_prefix_paths("${Python_EXECUTABLE}" wheel_prefix_paths)
  set_property(GLOBAL PROPERTY FIND_LIBRARY_USE_LIB64_PATHS TRUE)
  list(APPEND CMAKE_PREFIX_PATH ${wheel_prefix_paths})
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Disable C++20 module scanning as the codebase doesn't use modules
set(CMAKE_CXX_SCAN_FOR_MODULES OFF CACHE BOOL "Disable C++20 module scanning")

rapids_cmake_write_version_file(include/cuopt/version_config.hpp)
# ##################################################################################################
# - build type ------------------------------------------------------------------------------------

# Set a default build type if none was specified
rapids_cmake_build_type(Release)

# #############################################################################
# - User Options  ------------------------------------------------------------
option(CMAKE_CUDA_LINEINFO "Enable the -lineinfo option for nvcc useful for cuda-memcheck / profiler" ON)
option(BUILD_TESTS "Configure CMake to build tests" ON)
option(BUILD_LP_ONLY "Build only linear programming components, exclude routing and MIP-specific files" OFF)
option(BUILD_MIP_BENCHMARKS "Build MIP benchmarks" OFF)
option(SKIP_C_PYTHON_ADAPTERS "Skip building C and Python adapter files (cython_solve.cu and cuopt_c.cpp)" OFF)
option(SKIP_ROUTING_BUILD "Skip building routing components" OFF)
option(SKIP_MATHOPT_BUILD "Skip building mathopt (LP/MIP) components" OFF)
option(SKIP_GRPC_BUILD "Skip building gRPC and protobuf components" OFF)
option(CUOPT_BUILD_STATIC_LIB "Build libcuopt_static.a for embedding into a self-contained consumer" OFF)
option(WRITE_FATBIN "Enable fatbin writing" ON)
option(HOST_LINEINFO "Build with debug line information for host code" OFF)
option(EXPORT_DEBUG_SYMBOLS "Expose internal symbols for debugging and profiling" OFF)

message(VERBOSE "cuOpt: Enable nvcc -lineinfo: ${CMAKE_CUDA_LINEINFO}")
message(VERBOSE "cuOpt: Build cuOpt unit-tests: ${BUILD_TESTS}")
message(VERBOSE "cuOpt: Build cuOpt multigpu tests: ${BUILD_TESTS}")
message(VERBOSE "cuOpt: Disable OpenMP: ${DISABLE_OPENMP}")
message(VERBOSE "cuOpt: Build LP-only mode: ${BUILD_LP_ONLY}")
message(VERBOSE "cuOpt: Skip C/Python adapters: ${SKIP_C_PYTHON_ADAPTERS}")
message(VERBOSE "cuOpt: Skip routing build: ${SKIP_ROUTING_BUILD}")
message(VERBOSE "cuOpt: Skip mathopt build: ${SKIP_MATHOPT_BUILD}")
message(VERBOSE "cuOpt: Build with debug line information for host code: ${HOST_LINEINFO}")
message(VERBOSE "cuOpt: Export debug symbols: ${EXPORT_DEBUG_SYMBOLS}")

if (EXPORT_DEBUG_SYMBOLS)
    set(CUOPT_SYMBOL_VISIBILITY default)
    set(CUOPT_VISIBILITY_INLINES_HIDDEN OFF)
else ()
    set(CUOPT_SYMBOL_VISIBILITY hidden)
    set(CUOPT_VISIBILITY_INLINES_HIDDEN ON)
endif ()
message(VERBOSE "cuOpt: fatbin: ${WRITE_FATBIN}")

# ##################################################################################################
# - compiler options ------------------------------------------------------------------------------

# CUDA runtime
rapids_cuda_init_runtime(USE_STATIC ON)

# CUDAToolkit, CCCL, rmm and raft are not exported to the install tree; see FINAL_CODE_BLOCK.
rapids_find_package(CUDAToolkit REQUIRED
        BUILD_EXPORT_SET cuopt-exports
)

set(CUOPT_CXX_FLAGS "")
set(CUOPT_CUDA_FLAGS "")

if (CMAKE_COMPILER_IS_GNUCXX)
    list(APPEND CUOPT_CXX_FLAGS -Werror -Wno-error=deprecated-declarations)
endif (CMAKE_COMPILER_IS_GNUCXX)

# Papilo pulls in Boost.Multiprecision float128 support, which expects quadmath.h from the GCC
# toolchain internals. Conda clang ships libquadmath, but does not surface the matching GCC
# internal include directory by default. Add it late in the search order so clang still prefers its
# own builtin intrinsic headers.
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} --print-file-name=libquadmath.a
            OUTPUT_VARIABLE CUOPT_QUADMATH_LIB
            OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    if (IS_ABSOLUTE "${CUOPT_QUADMATH_LIB}")
        get_filename_component(CUOPT_QUADMATH_LIBDIR "${CUOPT_QUADMATH_LIB}" DIRECTORY)
        set(CUOPT_QUADMATH_INCLUDEDIR "${CUOPT_QUADMATH_LIBDIR}/include")

        if (EXISTS "${CUOPT_QUADMATH_INCLUDEDIR}/quadmath.h")
            message(STATUS "Adding clang fallback include for quadmath: ${CUOPT_QUADMATH_INCLUDEDIR}")
            add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-idirafter${CUOPT_QUADMATH_INCLUDEDIR}>")
        endif ()
    endif ()
endif ()

# To use sanitizer with cuda runtime, one must follow a few steps:
# 1. Run the binary with env var set: LD_PRELOAD="$(gcc -print-file-name=libasan.so)" ASAN_OPTIONS='protect_shadow_gap=0:replace_intrin=0'
# 2. (Optional) To run with a debugger (gdb or cuda-gdb) use the additional ASAN option alloc_dealloc_mismatch=0
if (BUILD_SANITIZER)
    list(APPEND CUOPT_CXX_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    if (NOT "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
        list(APPEND CUOPT_CXX_FLAGS -Wno-error=maybe-uninitialized)
    endif ()
    add_link_options(-fsanitize=address,undefined)
endif (BUILD_SANITIZER)

# To use ThreadSanitizer:
# 1. Install clangxx and llvm-openmp into the conda environment. For some reason: libarcher.so was renamed to libarcher.so.bak
# 2. Build with clang and the -tsan flag
# 3. Run the binary with env var set: OMP_TOOL_LIBRARIES=<conda env path>/lib/libarcher.so.bak ARCHER_OPTIONS='verbose=1' TSAN_OPTIONS='suppressions=cpp/utilities/tsan_suppressions.txt:ignore_noninstrumented_modules=1:halt_on_error=1'
#     Replace with local llvm install path. libarcher.so must be presetn
if (BUILD_TSAN)
    message(STATUS "Building with ThreadSanitizer enabled")
    list(APPEND CUOPT_CXX_FLAGS -fsanitize=thread -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=thread)
endif (BUILD_TSAN)

# To use MemorySanitizer:
# 1. Build with clang and the -msan flag (MemorySanitizer requires clang)
# 2. Run the binary with env var set: MSAN_OPTIONS='halt_on_error=1'
# Note: MemorySanitizer requires all code (including libraries) to be instrumented for accurate results
if (BUILD_MSAN)
    message(STATUS "Building with MemorySanitizer enabled")
    list(APPEND CUOPT_CXX_FLAGS -fsanitize=memory -fno-omit-frame-pointer -g -fsanitize-memory-track-origins=1)
    add_link_options(-fsanitize=memory)
endif (BUILD_MSAN)

if (EXPORT_DEBUG_SYMBOLS)
    list(APPEND CUOPT_CXX_FLAGS -g)
    list(APPEND CUOPT_CUDA_FLAGS -g)
endif (EXPORT_DEBUG_SYMBOLS)

# Note: -UNDEBUG is applied via CUOPT_CXX_FLAGS / CUOPT_CUDA_FLAGS (not add_definitions)
# to avoid leaking into dependencies that are built in-tree.
#
# For CXX: -UNDEBUG is applied per-source-file (not target-wide) to exclude gRPC
# infrastructure files. Those files include abseil headers, and abseil's shared library
# on conda-forge doesn't export Mutex::Dtor() in NDEBUG builds (abseil-cpp#1624).
# Keeping NDEBUG defined for gRPC files makes the header inline an empty Dtor(),
# avoiding the missing symbol at runtime.  Additionally, gRPC files are always
# compiled with -DNDEBUG (see below) so Debug builds also avoid the missing symbol.
if (DEFINE_ASSERT)
    add_definitions(-DASSERT_MODE)
    list(APPEND CUOPT_CUDA_FLAGS -UNDEBUG)
endif (DEFINE_ASSERT)

if (DEFINE_BENCHMARK)
    add_definitions(-DBENCHMARK)
endif (DEFINE_BENCHMARK)

if (DEFINE_PDLP_VERBOSE_MODE)
    add_definitions(-DPDLP_VERBOSE_MODE)
endif (DEFINE_PDLP_VERBOSE_MODE)

# Set logging level
set(LIBCUOPT_LOGGING_LEVEL
        "INFO"
        CACHE STRING "Choose the logging level."
)
set_property(
        CACHE LIBCUOPT_LOGGING_LEVEL PROPERTY STRINGS "TRACE" "DEBUG" "INFO" "WARN" "ERROR" "CRITICAL"
        "OFF")
message(VERBOSE "CUOPT: LIBCUOPT_LOGGING_LEVEL = '${LIBCUOPT_LOGGING_LEVEL}'.")

message("-- Building with logging level = ${LIBCUOPT_LOGGING_LEVEL}")

message("-- Building for GPU_ARCHS = '${CMAKE_CUDA_ARCHITECTURES}'")
message("-- Host target architecture = '${CMAKE_SYSTEM_PROCESSOR}'")

# make the flags global in order to propagate flags to test cmake files
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --expt-extended-lambda")
list(APPEND CUOPT_CUDA_FLAGS
        --Werror=all-warnings
        # Unused declarations are handled in a follow-up change.
        --diag-suppress=177
        -Werror=cross-execution-space-call
        -Wno-deprecated-declarations
        -Xcompiler=-Werror
        --default-stream=per-thread)
if ("${CMAKE_CUDA_HOST_COMPILER}" MATCHES "clang" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    list(APPEND CUOPT_CUDA_FLAGS -Xcompiler=-Wall)
else ()
    list(APPEND CUOPT_CUDA_FLAGS -Xcompiler=-Wall -Wno-error=non-template-friend)
endif ()
list(APPEND CUOPT_CUDA_FLAGS -Xfatbin=-compress-all)
if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
    list(APPEND CUOPT_CUDA_FLAGS -Xfatbin=--compress-level=3)
endif ()

# Add jobserver flags for parallel compilation if PARALLEL_LEVEL is set
if (PARALLEL_LEVEL AND NOT "${PARALLEL_LEVEL}" STREQUAL "")
    message(STATUS "Enabling nvcc parallel compilation support")
    list(APPEND CUOPT_CUDA_FLAGS --threads=0)
    if (USE_NVCC_JOBSERVER AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        message(STATUS "Enabling nvcc jobserver support (NVCC >= 13.0)")
        list(APPEND CUOPT_CUDA_FLAGS --jobserver)
    endif ()
endif ()

# The MIP solver requires OpenMP for both C++ and CUDA host code.
find_package(OpenMP REQUIRED COMPONENTS CXX CUDA)
message(VERBOSE "cuOpt: OpenMP found in ${OpenMP_CXX_INCLUDE_DIRS}")

# MPS/QPS parser supports compressed inputs via bzip2, zlib and lz4
option(CUOPT_PARSER_WITH_BZIP2 "Build MPS parser with bzip2 decompression" ON)
option(CUOPT_PARSER_WITH_ZLIB "Build MPS parser with zlib decompression" ON)
option(CUOPT_PARSER_WITH_LZ4 "Build parallel MPS parser with LZ4 decompression" ON)
if (CUOPT_PARSER_WITH_BZIP2)
    find_package(BZip2 REQUIRED)
    add_compile_definitions(MPS_PARSER_WITH_BZIP2)
endif ()
if (CUOPT_PARSER_WITH_ZLIB)
    find_package(ZLIB REQUIRED)
    add_compile_definitions(MPS_PARSER_WITH_ZLIB)
endif ()
if (CUOPT_PARSER_WITH_LZ4)
    # No headers or link target needed; the parallel reader loads one liblz4 symbol at runtime.
    add_compile_definitions(MPS_PARSER_WITH_LZ4)
endif ()

# Debug options
if (CMAKE_BUILD_TYPE MATCHES Debug)
    message(STATUS "Building with debugging flags")
    list(APPEND CUOPT_CUDA_FLAGS -G -Xcompiler=-rdynamic -O0)

    # Option to enable line info in CUDA device compilation to allow introspection when profiling /
    # memchecking
elseif (CMAKE_CUDA_LINEINFO)
    message(STATUS "Enabling line info")
    list(APPEND CUOPT_CUDA_FLAGS -lineinfo)
    set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -lineinfo")
endif (CMAKE_BUILD_TYPE MATCHES Debug)

# ##################################################################################################
# - find CPM based dependencies  ------------------------------------------------------------------
rapids_cpm_init()
rapids_cmake_install_lib_dir(lib_dir)

option(FETCH_RAPIDS "Fetch RAPIDS dependencies" ON)

if (FETCH_RAPIDS)
    include(cmake/thirdparty/get_cccl.cmake)
    include(cmake/thirdparty/get_rmm.cmake)
    include(cmake/thirdparty/get_raft.cmake)
    # Source-built RMM can hide out-of-line utility symbols such as
    # rmm::align_up / rmm::get_current_cuda_device when built with hidden visibility on clang.
    # Force default visibility on the fetched rmm target until this is fixed upstream/figured out.
    if (TARGET rmm)
        set_target_properties(rmm PROPERTIES CXX_VISIBILITY_PRESET default)
    endif ()
else ()
    find_package(CCCL REQUIRED)
    find_package(RMM REQUIRED)
    find_package(RAFT REQUIRED)
endif ()

rapids_cpm_find(simde 0.8.2
        CPM_ARGS
        GIT_REPOSITORY https://github.com/simd-everywhere/simde.git
        GIT_TAG v0.8.2
        GIT_SHALLOW TRUE
        DOWNLOAD_ONLY TRUE
)

if (NOT TARGET simde::simde)
    add_library(simde::simde INTERFACE IMPORTED GLOBAL)
    set_target_properties(simde::simde
            PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${simde_SOURCE_DIR}")
endif ()

FetchContent_Declare(
        papilo
        GIT_REPOSITORY "https://github.com/scipopt/papilo.git"
        GIT_TAG "815a2cc77597d9a07d6d6aadf0ba23fb52ae5117"
        GIT_PROGRESS TRUE
        EXCLUDE_FROM_ALL
        SYSTEM
)

find_package(TBB REQUIRED)
set(BUILD_TESTING OFF CACHE BOOL "Disable test build for papilo")
set(PAPILO_NO_BINARIES ON)
option(LUSOL "Disable LUSOL" OFF)

FetchContent_MakeAvailable(papilo)

# PSLP - Lightweight C presolver for linear programs
# Adds 64-bit CSR row offsets (Ap64) for larger datasets.
# https://github.com/dance858/PSLP
FetchContent_Declare(
        pslp
        GIT_REPOSITORY "https://github.com/dance858/PSLP.git"
        GIT_TAG "5dc0db92b38ff1f8fdb921f8a324befc48c81d58"
        GIT_PROGRESS TRUE
        EXCLUDE_FROM_ALL
        SYSTEM
)

# Build PSLP as static to embed in cuopt (avoids runtime library path issues)
set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
FetchContent_MakeAvailable(pslp)
set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})

FetchContent_Declare(
        highway
        GIT_REPOSITORY "https://github.com/google/highway.git"
        GIT_TAG "1.4.0"
        GIT_PROGRESS TRUE
        EXCLUDE_FROM_ALL
        SYSTEM
)

set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
FetchContent_MakeAvailable(highway)
set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})


# dejavu - header-only graph automorphism library for MIP symmetry detection
# https://github.com/markusa4/dejavu (header-only, skip its CMakeLists.txt)
FetchContent_Declare(
        dejavu
        GIT_REPOSITORY "https://github.com/markusa4/dejavu.git"
        GIT_TAG "v2.1"
        GIT_PROGRESS TRUE
        EXCLUDE_FROM_ALL
        SYSTEM
        SOURCE_SUBDIR _nonexistent
)
FetchContent_MakeAvailable(dejavu)
message(STATUS "dejavu (graph automorphism): ${dejavu_SOURCE_DIR}")

include(${rapids-cmake-dir}/cpm/rapids_logger.cmake)
# generate logging macros
rapids_cpm_rapids_logger(BUILD_EXPORT_SET cuopt-exports INSTALL_EXPORT_SET cuopt-exports)
create_logger_macros(CUOPT "cuopt::default_logger()" include/cuopt)

find_package(CUDSS REQUIRED)

# ##################################################################################################
# - NCCL (multi-GPU PDLP) -------------------------------------------------------------------------
# NCCL is shipped via the conda env; no canonical CMake config target, so look it
# up by name in the standard lib paths (plus CONDA_PREFIX as a hint).
set(NCCL_HINT_PREFIXES "")
if (DEFINED ENV{CONDA_PREFIX} AND NOT "$ENV{CONDA_PREFIX}" STREQUAL "")
    list(APPEND NCCL_HINT_PREFIXES "$ENV{CONDA_PREFIX}")
endif ()
find_path(NCCL_INCLUDE_DIR
    NAMES nccl.h
    HINTS ${NCCL_HINT_PREFIXES}
    PATH_SUFFIXES include
)
find_library(NCCL_LIBRARY
    NAMES nccl
    HINTS ${NCCL_HINT_PREFIXES}
    PATH_SUFFIXES lib lib64
)
if (NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
    message(FATAL_ERROR "NCCL not found. Looked in ${NCCL_HINT_PREFIXES}. Install nccl-dev / libnccl-dev in the active env.")
endif ()
add_library(nccl_external UNKNOWN IMPORTED GLOBAL)
set_target_properties(nccl_external PROPERTIES
    IMPORTED_LOCATION "${NCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}"
)
message(STATUS "Using NCCL: ${NCCL_LIBRARY}")

# ##################################################################################################
# - MPI (multi-process PDLP driver) ---------------------------------------------------------------
# Required: the multi-process (mpirun / srun) PDLP path uses MPI for problem bcast, status
# bcast, and solution gather; it co-exists with NCCL (NCCL does GPU collectives inside the
# solver iteration loop, MPI does the launcher-side control/data plumbing). CMake's shipped
# FindMPI pulls include dirs + libs from mpicxx; the conda env must have an MPI implementation
# installed (e.g. `conda install -c conda-forge openmpi`).
find_package(MPI REQUIRED COMPONENTS CXX)
message(STATUS "Using MPI: ${MPI_CXX_LIBRARIES}")

# ##################################################################################################
# - KaMinPar (multi-threaded partitioning for multi-GPU PDLP) --------------------------------------
# Brought in the RAPIDS way (rapids_cpm_find): uses an installed KaMinPar (deb/rpm/conda,
# discovered via its CMake config) if present, otherwise builds the pinned source via CPM.
include(cmake/thirdparty/get_kaminpar.cmake)
if (NOT TARGET KaMinPar::KaMinPar)
    message(FATAL_ERROR "KaMinPar::KaMinPar was not made available by get_kaminpar.cmake")
endif ()
message(STATUS "Using KaMinPar (multi-GPU PDLP graph partitioner)")

# ##################################################################################################
# - gRPC and Protobuf setup -----------------------------------------------------------------------

# A gRPC-enabled cuopt_client.so (local or externally resolved) always links OpenSSL, so
# anything linking cuopt::client needs it resolvable regardless of SKIP_GRPC_BUILD here.
if (NOT TARGET OpenSSL::SSL)
    find_package(OpenSSL CONFIG QUIET)
    if (NOT OpenSSL_FOUND AND NOT OPENSSL_FOUND)
        find_package(OpenSSL REQUIRED)
    endif ()
endif ()

if (NOT SKIP_GRPC_BUILD)
    # gRPC can come from either:
    # - an installed CMake package (gRPCConfig.cmake), or
    # - an in-tree build (e.g. python/libcuopt uses FetchContent(grpc), which defines gRPC::grpc++).

    if (NOT TARGET gRPC::grpc++)
        find_package(gRPC CONFIG REQUIRED)
    endif ()

    # Find Protobuf (should come with gRPC, but verify)
    if (NOT TARGET protobuf::libprotobuf)
        find_package(protobuf CONFIG REQUIRED)
    endif ()

    set(CUOPT_ENABLE_GRPC ON)
    add_compile_definitions(CUOPT_ENABLE_GRPC)
    message(STATUS "gRPC enabled (target gRPC::grpc++ is available)")

    # The routing arm of the gRPC layer needs the routing engine. The wire
    # protocol (including the routing protos) is always generated so LP-only
    # builds still speak the same protocol; only the mappers and the VRP
    # client/worker paths are dropped.
    #
    # This only gates which sources are compiled (see GRPC_ROUTING_FILES below).
    # The matching -D is attached to cuopt_grpc_server alone, the one target
    # whose sources test the macro, rather than to every target in the tree.
    if (NOT SKIP_ROUTING_BUILD)
        set(CUOPT_ENABLE_GRPC_ROUTING ON)
        message(STATUS "gRPC routing (VRP) support enabled")
    else ()
        message(STATUS "gRPC routing (VRP) support disabled (SKIP_ROUTING_BUILD)")
    endif ()

    # Find protoc compiler (provided by config package or target)
    if (TARGET protobuf::protoc)
        get_target_property(_PROTOBUF_PROTOC protobuf::protoc IMPORTED_LOCATION_RELEASE)
        if (NOT _PROTOBUF_PROTOC)
            get_target_property(_PROTOBUF_PROTOC protobuf::protoc IMPORTED_LOCATION)
        endif ()
    else ()
        find_package(protobuf CONFIG REQUIRED)
        get_target_property(_PROTOBUF_PROTOC protobuf::protoc IMPORTED_LOCATION_RELEASE)
        if (NOT _PROTOBUF_PROTOC)
            get_target_property(_PROTOBUF_PROTOC protobuf::protoc IMPORTED_LOCATION)
        endif ()
    endif ()

    if (NOT _PROTOBUF_PROTOC)
        message(FATAL_ERROR "protoc not found (Protobuf_PROTOC_EXECUTABLE is empty)")
    endif ()

    # Find grpc_cpp_plugin
    if (TARGET grpc_cpp_plugin)
        set(_GRPC_CPP_PLUGIN_EXECUTABLE "$<TARGET_FILE:grpc_cpp_plugin>")
    else ()
        find_program(_GRPC_CPP_PLUGIN_EXECUTABLE grpc_cpp_plugin)
        if (NOT _GRPC_CPP_PLUGIN_EXECUTABLE)
            message(FATAL_ERROR "grpc_cpp_plugin not found")
        endif ()
    endif ()

    # Proto search paths: LP/protocol protos in src/grpc, routing protos in
    # src/grpc/routing, generated data proto in src/grpc/codegen/generated.
    # Routing protos live under their own search root so the routing gRPC layer
    # stays a self-contained directory; their import names are unchanged.
    set(PROTO_PATH_MANUAL "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc")
    set(PROTO_PATH_GEN "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc/codegen/generated")
    set(PROTO_PATH_ROUTING "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc/routing")

    # Routing solution proto (leaf; no imports). Embedded structurally by the
    # generated data proto and by cuopt_remote.proto, so it is generated first.
    set(ROUTING_SOLUTION_PROTO_FILE "${PROTO_PATH_ROUTING}/cuopt_routing_solution.proto")
    set(ROUTING_SOLUTION_PROTO_SRCS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_routing_solution.pb.cc")
    set(ROUTING_SOLUTION_PROTO_HDRS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_routing_solution.pb.h")

    add_custom_command(
            OUTPUT "${ROUTING_SOLUTION_PROTO_SRCS}" "${ROUTING_SOLUTION_PROTO_HDRS}"
            COMMAND ${_PROTOBUF_PROTOC}
            ARGS --cpp_out ${CMAKE_CURRENT_BINARY_DIR}
            --proto_path ${PROTO_PATH_ROUTING}
            ${ROUTING_SOLUTION_PROTO_FILE}
            DEPENDS ${ROUTING_SOLUTION_PROTO_FILE}
            COMMENT "Generating C++ code from cuopt_routing_solution.proto"
            VERBATIM
    )

    # Generate C++ code from cuopt_remote_data.proto (auto-generated data definitions)
    set(DATA_PROTO_FILE "${PROTO_PATH_GEN}/cuopt_remote_data.proto")
    set(DATA_PROTO_SRCS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote_data.pb.cc")
    set(DATA_PROTO_HDRS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote_data.pb.h")

    add_custom_command(
            OUTPUT "${DATA_PROTO_SRCS}" "${DATA_PROTO_HDRS}"
            COMMAND ${_PROTOBUF_PROTOC}
            ARGS --cpp_out ${CMAKE_CURRENT_BINARY_DIR}
            --proto_path ${PROTO_PATH_GEN}
            --proto_path ${PROTO_PATH_MANUAL}
            --proto_path ${PROTO_PATH_ROUTING}
            ${DATA_PROTO_FILE}
            DEPENDS ${DATA_PROTO_FILE} ${ROUTING_SOLUTION_PROTO_FILE}
            COMMENT "Generating C++ code from cuopt_remote_data.proto"
            VERBATIM
    )

    # Generate C++ code from cuopt_remote.proto (control/protocol messages, imports data proto)
    set(PROTO_FILE "${PROTO_PATH_MANUAL}/cuopt_remote.proto")
    set(PROTO_SRCS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote.pb.cc")
    set(PROTO_HDRS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote.pb.h")

    add_custom_command(
            OUTPUT "${PROTO_SRCS}" "${PROTO_HDRS}"
            COMMAND ${_PROTOBUF_PROTOC}
            ARGS --cpp_out ${CMAKE_CURRENT_BINARY_DIR}
            --proto_path ${PROTO_PATH_MANUAL}
            --proto_path ${PROTO_PATH_GEN}
            --proto_path ${PROTO_PATH_ROUTING}
            ${PROTO_FILE}
            DEPENDS ${PROTO_FILE} ${DATA_PROTO_FILE} ${ROUTING_SOLUTION_PROTO_FILE}
            COMMENT "Generating C++ code from cuopt_remote.proto"
            VERBATIM
    )

    # Generate gRPC service code from cuopt_remote_service.proto
    set(GRPC_PROTO_FILE "${PROTO_PATH_MANUAL}/cuopt_remote_service.proto")
    set(GRPC_PROTO_SRCS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote_service.pb.cc")
    set(GRPC_PROTO_HDRS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote_service.pb.h")
    set(GRPC_SERVICE_SRCS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote_service.grpc.pb.cc")
    set(GRPC_SERVICE_HDRS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_remote_service.grpc.pb.h")

    # Routing proto (standalone VRP messages; imported by service proto)
    set(ROUTING_PROTO_FILE "${PROTO_PATH_GEN}/cuopt_routing.proto")
    set(ROUTING_PROTO_SRCS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_routing.pb.cc")
    set(ROUTING_PROTO_HDRS "${CMAKE_CURRENT_BINARY_DIR}/cuopt_routing.pb.h")

    add_custom_command(
            OUTPUT "${ROUTING_PROTO_SRCS}" "${ROUTING_PROTO_HDRS}"
            COMMAND ${_PROTOBUF_PROTOC}
            ARGS --cpp_out ${CMAKE_CURRENT_BINARY_DIR}
            --proto_path ${PROTO_PATH_GEN}
            --proto_path ${PROTO_PATH_ROUTING}
            --proto_path ${PROTO_PATH_MANUAL}
            ${ROUTING_PROTO_FILE}
            DEPENDS ${ROUTING_PROTO_FILE} ${PROTO_FILE} ${DATA_PROTO_FILE} ${ROUTING_SOLUTION_PROTO_FILE}
            COMMENT "Generating C++ code from cuopt_routing.proto"
            VERBATIM
    )

    add_custom_command(
            OUTPUT "${GRPC_PROTO_SRCS}" "${GRPC_PROTO_HDRS}" "${GRPC_SERVICE_SRCS}" "${GRPC_SERVICE_HDRS}"
            COMMAND ${_PROTOBUF_PROTOC}
            ARGS --cpp_out ${CMAKE_CURRENT_BINARY_DIR}
            --grpc_out ${CMAKE_CURRENT_BINARY_DIR}
            --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN_EXECUTABLE}
            --proto_path ${PROTO_PATH_MANUAL}
            --proto_path ${PROTO_PATH_GEN}
            --proto_path ${PROTO_PATH_ROUTING}
            ${GRPC_PROTO_FILE}
            DEPENDS ${GRPC_PROTO_FILE} ${PROTO_FILE} ${DATA_PROTO_FILE} ${ROUTING_PROTO_FILE} ${ROUTING_SOLUTION_PROTO_FILE}
            COMMENT "Generating gRPC C++ code from cuopt_remote_service.proto"
            VERBATIM
    )

    message(STATUS "gRPC protobuf code generation configured")

else ()
    message(STATUS "gRPC disabled")
endif ()

if (BUILD_TESTS)
    include(cmake/thirdparty/get_gtest.cmake)
endif ()

set(CUOPT_SRC_FILES)
set(CUOPT_ROUTING_SRC_FILES)
set(CUOPT_MATHOPT_SRC_FILES)
set(CUOPT_CLIENT_SRC_FILES)
set(MPS_FAST_SRC_FILES)
add_subdirectory(src)

if (HOST_LINEINFO)
    set_source_files_properties(
            ${CUOPT_ROUTING_SRC_FILES} ${CUOPT_MATHOPT_SRC_FILES} ${CUOPT_CLIENT_SRC_FILES}
            DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTIES COMPILE_OPTIONS "-g1")
endif ()

# Needed for the fast MPS parser, available on all x86-64-v3 compliant x86 CPUs (essentially since Haswell ~2013)
# x86-64-v3 also implies hardware FMA support
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND
        CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    list(APPEND CUOPT_CXX_FLAGS -march=x86-64-v3 -fno-math-errno)
    list(APPEND CUOPT_CUDA_FLAGS -Xcompiler=-march=x86-64-v3 -Xcompiler=-fno-math-errno)
    if (NOT DEFINE_ASSERT)
        list(APPEND CUOPT_CXX_FLAGS -fno-trapping-math)
        list(APPEND CUOPT_CUDA_FLAGS -Xcompiler=-fno-trapping-math)
    endif ()
endif ()

# TODO: figure out a set of flags for ARM that fits the range of CPUs we wish to support (neoverse?)
# NEON should be universal on aarch64 and enough for our purposes (parsing) though

# Apply -UNDEBUG to solver and parser source files (not gRPC infrastructure).
# Must happen before gRPC files are appended to CUOPT_CLIENT_SRC_FILES.
# Uses APPEND to preserve any existing per-file options (e.g. -g1 from HOST_LINEINFO).
if (DEFINE_ASSERT)
    set_property(
            SOURCE ${CUOPT_ROUTING_SRC_FILES} ${CUOPT_MATHOPT_SRC_FILES} ${CUOPT_CLIENT_SRC_FILES}
            DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            APPEND PROPERTY COMPILE_OPTIONS "-UNDEBUG")
endif ()

if (NOT SKIP_GRPC_BUILD)
    # Generated protobuf sources. The whole wire protocol is generated in every
    # gRPC build, routing messages included: cuopt_remote.proto embeds
    # RoutingSolution, so these carry no dependency on the routing engine.
    set(GRPC_PROTO_GENERATED_FILES
            ${ROUTING_SOLUTION_PROTO_SRCS}
            ${DATA_PROTO_SRCS}
            ${PROTO_SRCS}
            ${ROUTING_PROTO_SRCS}
            ${GRPC_PROTO_SRCS}
            ${GRPC_SERVICE_SRCS}
    )

    # LP/MIP arm: proto <-> mathematical_optimization, plus the shared client
    # infrastructure (connection, chunking, polling, Cython shim).
    set(GRPC_MATHOPT_FILES
            src/grpc/grpc_problem_mapper.cpp
            src/grpc/grpc_solution_mapper.cpp
            src/grpc/grpc_settings_mapper.cpp
            src/grpc/grpc_service_mapper.cpp
            src/grpc/client/grpc_client.cpp
            src/grpc/client/grpc_client_env.cpp
            src/grpc/client/cython_grpc_client.cpp
            src/grpc/client/solve_remote.cpp
    )

    # Routing (VRP) arm: everything that depends on the routing engine. Kept as
    # its own list so a routing-only gRPC client can be split out of the
    # routing arm without moving code around again.
    set(GRPC_ROUTING_FILES
            src/grpc/routing/grpc_routing_problem_mapper.cpp
            src/grpc/routing/grpc_routing_settings_mapper.cpp
            src/grpc/routing/grpc_routing_solution_mapper.cpp
            src/grpc/routing/grpc_client_vrp.cpp
            src/grpc/routing/cython_grpc_client_vrp.cpp
    )

    # GRPC_INFRA_FILES exists only to carry the -DNDEBUG property below; it is not a target
    # source list.
    set(GRPC_INFRA_FILES ${GRPC_PROTO_GENERATED_FILES} ${GRPC_MATHOPT_FILES} ${GRPC_ROUTING_FILES})

    # The protocol and the LP/MIP arm are CUDA-free, so they build into cuopt_client. The
    # routing arm's mappers only touch routing::solver_settings_t and assignment_t accessors,
    # which are host-only and build there too, so this doesn't drag in the routing engine --
    # it builds into cuopt_client regardless of SKIP_ROUTING_BUILD, same as the LP/MIP arm.
    list(APPEND CUOPT_CLIENT_SRC_FILES ${GRPC_PROTO_GENERATED_FILES} ${GRPC_MATHOPT_FILES} ${GRPC_ROUTING_FILES})


    # Always keep NDEBUG defined for gRPC infrastructure files so that abseil
    # headers inline Mutex::Dtor() instead of emitting an external call.
    # The conda-forge abseil shared library is built with NDEBUG and does not
    # export that symbol (abseil-cpp#1624).  Without this, Debug builds fail
    # at runtime with "undefined symbol: absl::…::Mutex::Dtor".
    set_property(SOURCE ${GRPC_INFRA_FILES} DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            APPEND PROPERTY COMPILE_OPTIONS "-DNDEBUG")
    # Generated protobuf symbols must stay visible in libcuopt.so: cuopt_grpc_server
    # links them from the library rather than compiling the protos itself.
    set_property(SOURCE ${GRPC_PROTO_GENERATED_FILES} DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            APPEND PROPERTY COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-fvisibility=default>")

    # cuopt_grpc_server only needs the generated headers (it links the generated symbols from
    # cuopt_client.so rather than compiling the protos itself), but those headers are otherwise
    # only generated as a side effect of compiling cuopt_client_objs, which is skipped when
    # CUOPT_FIND_CLIENT_EXTERNALLY resolves cuopt::client externally.
    add_custom_target(cuopt_grpc_proto_headers DEPENDS ${GRPC_PROTO_GENERATED_FILES})

endif (NOT SKIP_GRPC_BUILD)

# ##################################################################################################
# - cuopt component libraries (SHARED) -----------------------------------------------------------

# Helper: apply compile options, RPATH, and common include paths to all cuOpt component libs
function(cuopt_configure_component target)
    set_target_properties(${target} PROPERTIES
            CXX_SCAN_FOR_MODULES OFF
            BUILD_RPATH_USE_ORIGIN TRUE
            INSTALL_RPATH "\$ORIGIN"
            # Same hidden-by-default visibility that #1625 applies to the *_objs libraries.
            CXX_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
            CUDA_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
            VISIBILITY_INLINES_HIDDEN ${CUOPT_VISIBILITY_INLINES_HIDDEN}
    )
    target_compile_options(${target}
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUOPT_CUDA_FLAGS}>"
    )
    target_compile_definitions(${target}
            PUBLIC "CUOPT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${LIBCUOPT_LOGGING_LEVEL}"
    )
    target_include_directories(${target}
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_BINARY_DIR}"
            PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
            INTERFACE
            "$<INSTALL_INTERFACE:include>"
    )
endfunction()

# Compute git hash and generate build_info.hpp before any component is defined
execute_process(
        COMMAND git rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE GIT_COMMIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _git_hash_result
        ERROR_QUIET
)
if(NOT _git_hash_result EQUAL 0 OR GIT_COMMIT_HASH STREQUAL "")
    set(GIT_COMMIT_HASH "unknown")
endif()
message("-- Building with GIT_COMMIT_HASH = '${GIT_COMMIT_HASH}'")

configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/src/utilities/build_info.hpp.in
        ${CMAKE_CURRENT_BINARY_DIR}/include/utilities/build_info.hpp
        @ONLY
)

list(JOIN CMAKE_CUDA_ARCHITECTURES "," JOINED_CUDA_ARCHITECTURES)

set(CUOPT_PRIVATE_CUDA_LIBS
        CUDA::cublasLt
        TBB::tbb
        OpenMP::OpenMP_CXX)

get_filename_component(CUDSS_MT_LIB_FILE_NAME "${CUDSS_MT_LIB_FILE}" NAME)

option(CUOPT_FIND_CLIENT_EXTERNALLY "Resolve cuopt::client via find_package(cuopt) instead of building it" OFF)
option(CUOPT_FIND_MATHOPT_EXTERNALLY "Resolve cuopt::mathopt via find_package(cuopt) instead of building it" OFF)
option(CUOPT_FIND_ROUTING_EXTERNALLY "Resolve cuopt::routing via find_package(cuopt) instead of building it" OFF)
if((CUOPT_FIND_CLIENT_EXTERNALLY AND NOT TARGET cuopt::client) OR
   (CUOPT_FIND_MATHOPT_EXTERNALLY AND NOT TARGET cuopt::mathopt) OR
   (CUOPT_FIND_ROUTING_EXTERNALLY AND NOT TARGET cuopt::routing))
    find_package(cuopt "${RAPIDS_VERSION}" QUIET)
endif()

# A requested external component must not silently fall back to a local build.
if(CUOPT_FIND_CLIENT_EXTERNALLY AND NOT TARGET cuopt::client)
    message(FATAL_ERROR "CUOPT_FIND_CLIENT_EXTERNALLY=ON but find_package(cuopt) did not provide cuopt::client")
endif()
if(CUOPT_FIND_MATHOPT_EXTERNALLY AND NOT TARGET cuopt::mathopt)
    message(FATAL_ERROR "CUOPT_FIND_MATHOPT_EXTERNALLY=ON but find_package(cuopt) did not provide cuopt::mathopt")
endif()
if(CUOPT_FIND_ROUTING_EXTERNALLY AND NOT TARGET cuopt::routing)
    message(FATAL_ERROR "CUOPT_FIND_ROUTING_EXTERNALLY=ON but find_package(cuopt) did not provide cuopt::routing")
endif()

# - cuopt_client - CPU-only support library ----------------------------------------------------------
#
# Host-side problem representation (parsers, data_model_view, mps_data_model, writers), the
# gRPC wire protocol, and the gRPC client. None of it touches CUDA, so Python extension
# modules that never call the GPU can link this instead of libcuopt.so.
#
# LANGUAGES is deliberately not CUDA: adding a .cu file here should fail loudly rather than
# quietly reintroduce a CUDA dependency. Built as an OBJECT library first (mirrored below by
# cuopt_routing_objs / cuopt_mathopt_objs) so cuopt_static can link the objects directly.
if(NOT (CUOPT_FIND_CLIENT_EXTERNALLY AND TARGET cuopt::client))
add_library(cuopt_client_objs OBJECT ${CUOPT_CLIENT_SRC_FILES})
# Default visibility, deliberately unlike the other *_objs: carved out of the internals rather
# than designed as an export surface, so libcuopt resolves ~239 symbols from it.
set_target_properties(cuopt_client_objs
        PROPERTIES POSITION_INDEPENDENT_CODE ON
        CXX_SCAN_FOR_MODULES OFF
        # Visibility is decided when the objects are compiled, so it has to be set here
        # rather than on the cuopt_client library built from them. Without it the client
        # exported cuopt::default_logger() and cuopt::global_log_buffer(), which collapses
        # the per-component loggers into one -- the case ci/check_symbols.sh rejects.
        CXX_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
        CUDA_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
        VISIBILITY_INLINES_HIDDEN ${CUOPT_VISIBILITY_INLINES_HIDDEN}
)

add_library(cuopt_client SHARED $<TARGET_OBJECTS:cuopt_client_objs>)
add_library(cuopt::cuopt_client ALIAS cuopt_client)
add_library(cuopt::client ALIAS cuopt_client)

target_include_directories(cuopt_client
        PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
        INTERFACE
        "$<INSTALL_INTERFACE:include>"
)

target_compile_definitions(cuopt_client
        PUBLIC "CUOPT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${LIBCUOPT_LOGGING_LEVEL}"
)

set_target_properties(cuopt_client
        PROPERTIES POSITION_INDEPENDENT_CODE ON
        CXX_SCAN_FOR_MODULES OFF
        BUILD_RPATH "\$ORIGIN"
        INSTALL_RPATH "\$ORIGIN"
        LINKER_LANGUAGE CXX
)

target_compile_definitions(cuopt_client_objs
        PUBLIC "CUOPT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${LIBCUOPT_LOGGING_LEVEL}"
)

target_compile_options(cuopt_client_objs
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
)

target_include_directories(cuopt_client_objs
        PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/io"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc/client"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc/codegen/generated"
        "${CMAKE_CURRENT_BINARY_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}/include"
        $<$<BOOL:${CUOPT_PARSER_WITH_BZIP2}>:${BZIP2_INCLUDE_DIRS}>
        $<$<BOOL:${CUOPT_PARSER_WITH_ZLIB}>:${ZLIB_INCLUDE_DIRS}>
        PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
        INTERFACE
        "$<INSTALL_INTERFACE:include>"
)

# CCCL is a compile-time (header-only) dependency here: the fast MPS parser uses
# host helpers from <cuda/cmath> (ceil_div, round_up). It pulls in no CUDA runtime.
# bzip2 / zlib / lz4 are dlopen'd at runtime by file_to_string.cpp, so they are
# header-only here too and deliberately absent from the link line.
# The OBJECT library needs these for their INTERFACE include dirs / defines at compile time.
target_link_libraries(cuopt_client_objs
        PUBLIC
        rapids_logger::rapids_logger
        CCCL::CCCL
        # Header-only here, exactly like CCCL: the client sources transitively include
        # <rmm/device_uvector.hpp> and <raft/core/device_span.hpp> via pdlp/solver_settings.hpp.
        # No CUDA runtime is linked -- the device getters those headers declare only ever
        # throw -- but without these the build relies on conda happening to put the headers on
        # the default include path, and a CPM/fetched-rmm build fails to find them.
        rmm::rmm
        raft::raft
        PRIVATE
        simde::simde
        OpenMP::OpenMP_CXX
        $<$<BOOL:${CUOPT_ENABLE_GRPC}>:protobuf::libprotobuf>
        $<$<BOOL:${CUOPT_ENABLE_GRPC}>:gRPC::grpc++>
)

target_link_libraries(cuopt_client
        PUBLIC
        rapids_logger::rapids_logger
        # Build tree only: a client-only install needs none of these (error.hpp needs raft).
        $<BUILD_INTERFACE:CCCL::CCCL>
        $<BUILD_INTERFACE:$<COMPILE_ONLY:rmm::rmm>>
        $<BUILD_INTERFACE:$<COMPILE_ONLY:raft::raft>>
        # dl is PUBLIC because the public headers pull in nvtx, whose inline init calls
        # dlopen/dlsym, so a consumer compiling them needs -ldl on its own link line.
        # rmm::rmm used to supply that transitively; dropping it broke the arm64 link of
        # the routing gRPC mapper tests, which name cuopt_client alone.
        ${CMAKE_DL_LIBS}
        PRIVATE
        simde::simde
        OpenMP::OpenMP_CXX
        $<$<BOOL:${CUOPT_ENABLE_GRPC}>:protobuf::libprotobuf>
        $<$<BOOL:${CUOPT_ENABLE_GRPC}>:gRPC::grpc++>
)
endif()


# ##################################################################################################
# - cuDSS threading layer --------------------------------------------------------------------------
message(STATUS "target include directories CUDSS_INCLUDES = ${CUDSS_INCLUDE}")

# Build our own cuDSS threading layer against our own libgomp instead of cuDSS's prebuilt one,
# which can resolve a different libgomp instance (#1219). Off by default; enabled for wheel
# builds (ci/build_wheel_libcuopt.sh).
option(CUOPT_BUILD_CUSTOM_CUDSS_MTLAYER "Build a cuDSS threading layer linked against our own libgomp" OFF)

if (CUOPT_BUILD_CUSTOM_CUDSS_MTLAYER)
    add_library(cudss_mtlayer_cuopt SHARED src/barrier/cudss_mtlayer_cuopt.cpp)
    target_include_directories(cudss_mtlayer_cuopt PRIVATE "${CUDSS_INCLUDE}")
    target_link_libraries(cudss_mtlayer_cuopt PRIVATE OpenMP::OpenMP_CXX CUDA::cudart)
    set_target_properties(cudss_mtlayer_cuopt
            PROPERTIES BUILD_RPATH "\$ORIGIN"
            INSTALL_RPATH "\$ORIGIN"
    )
    set(CUDSS_MT_LIB_FILE_NAME "libcudss_mtlayer_cuopt.so")
endif ()
# else: keep the basename already computed above (line 740) -- glibc's dlopen matches an
# already-loaded library by name before searching paths, so the runtime pin (sparse_cholesky.cuh)
# and cudssSetThreadingLayer()'s own dlopen still resolve to the same mapping. A full,
# build-time-resolved path isn't needed for that, and can go stale after install.

# cuopt_routing: VRP / routing engine (omitted when SKIP_ROUTING_BUILD=ON)
#
# OBJECT library first, mirroring cuopt_client_objs, so cuopt_static links the same compiled
# objects instead of recompiling routing a second time.
if(NOT SKIP_ROUTING_BUILD AND NOT (CUOPT_FIND_ROUTING_EXTERNALLY AND TARGET cuopt::routing))
    add_library(cuopt_routing_objs OBJECT ${CUOPT_ROUTING_SRC_FILES})
    set_target_properties(cuopt_routing_objs
            PROPERTIES POSITION_INDEPENDENT_CODE ON
            CXX_SCAN_FOR_MODULES OFF
            CXX_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
            CUDA_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
            VISIBILITY_INLINES_HIDDEN ${CUOPT_VISIBILITY_INLINES_HIDDEN}
    )
    target_compile_options(cuopt_routing_objs
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUOPT_CUDA_FLAGS}>"
    )
    target_compile_definitions(cuopt_routing_objs
            PUBLIC "CUOPT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${LIBCUOPT_LOGGING_LEVEL}"
    )
    target_include_directories(cuopt_routing_objs
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_BINARY_DIR}"
            PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
            INTERFACE
            "$<INSTALL_INTERFACE:include>"
    )
    # Repeated on cuopt_routing below: $<TARGET_OBJECTS:...> doesn't inherit an OBJECT
    # library's PUBLIC link interface.
    target_link_libraries(cuopt_routing_objs
            PUBLIC
            cuopt::client
            rmm::rmm
            rapids_logger::rapids_logger
            CCCL::CCCL
            raft::raft
            CUDA::cublas
            CUDA::cusparse
            PRIVATE simde::simde OpenMP::OpenMP_CXX OpenMP::OpenMP_CUDA
    )

    add_library(cuopt_routing SHARED $<TARGET_OBJECTS:cuopt_routing_objs>)
    cuopt_configure_component(cuopt_routing)
    target_link_libraries(cuopt_routing
            PUBLIC
            # The routing engine reads its own assignment_t and solver_settings_t accessors,
            # and those are host-only so they build into cuopt_client. Without this the
            # symbols resolve only because something else pulled cuopt_client in, which a
            # routing-only install would not do.
            cuopt::client
            rmm::rmm
            rapids_logger::rapids_logger
            CCCL::CCCL
            raft::raft
            CUDA::cublas
            CUDA::cusparse
            PRIVATE simde::simde OpenMP::OpenMP_CXX OpenMP::OpenMP_CUDA
    )
    add_library(cuopt::routing ALIAS cuopt_routing)
endif()

# cuopt_mathopt: LP / MIP / numerical optimization engine (omitted when SKIP_MATHOPT_BUILD=ON)
#
# OBJECT library first, same reason as cuopt_routing_objs above.
if(NOT SKIP_MATHOPT_BUILD AND NOT (CUOPT_FIND_MATHOPT_EXTERNALLY AND TARGET cuopt::mathopt))
add_library(cuopt_mathopt_objs OBJECT ${CUOPT_MATHOPT_SRC_FILES})
set_target_properties(cuopt_mathopt_objs
        PROPERTIES POSITION_INDEPENDENT_CODE ON
        CXX_SCAN_FOR_MODULES OFF
        CXX_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
        CUDA_VISIBILITY_PRESET ${CUOPT_SYMBOL_VISIBILITY}
        VISIBILITY_INLINES_HIDDEN ${CUOPT_VISIBILITY_INLINES_HIDDEN}
)

# The multi-process (MPI) PDLP driver symbols -- mp_context_t::ctor/dtor and
# run_mp_solve() -- must stay default-visible in libcuopt_mathopt.so because
# cuopt_cli links them from the shared library. Target-wide visibility is
# hidden (CUOPT_SYMBOL_VISIBILITY above), so override on just these files.
#
# Same mechanism as the gRPC-generated protobuf sources (see the matching
# set_property call above near GRPC_PROTO_GENERATED_FILES).
#
# Must live in this CMakeLists.txt (not in src/pdlp/CMakeLists.txt where
# the files are added to LP_CORE_FILES): CMake SOURCE properties are only
# visible to a target when set in the same directory scope as the target
# definition. The source files are referenced with full paths so the
# property lookup matches what add_library sees.
set_property(
    SOURCE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/pdlp/distributed_pdlp/mp_solver.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/src/pdlp/distributed_pdlp/mpi_helpers.cu
    APPEND PROPERTY COMPILE_OPTIONS
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=default>"
        "$<$<COMPILE_LANGUAGE:CXX>:-fvisibility=default>"
)
target_compile_options(cuopt_mathopt_objs
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
        "$<$<COMPILE_LANGUAGE:CUDA>:${CUOPT_CUDA_FLAGS}>"
)
target_compile_definitions(cuopt_mathopt_objs
        PUBLIC "CUOPT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${LIBCUOPT_LOGGING_LEVEL}"
)
target_include_directories(cuopt_mathopt_objs
        PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_BINARY_DIR}"
        PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
        INTERFACE
        "$<INSTALL_INTERFACE:include>"
)
target_include_directories(cuopt_mathopt_objs PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/io"
        "${CUDSS_INCLUDE}"
        $<$<BOOL:${CUOPT_PARSER_WITH_BZIP2}>:${BZIP2_INCLUDE_DIRS}>
        $<$<BOOL:${CUOPT_PARSER_WITH_ZLIB}>:${ZLIB_INCLUDE_DIRS}>
)
# Adding Papilo as a system include messes up clang's include resolution if papilo is already installed as a conda package
target_include_directories(cuopt_mathopt_objs PRIVATE
        "${papilo_SOURCE_DIR}/src"
        "${papilo_BINARY_DIR}"
)
target_include_directories(cuopt_mathopt_objs SYSTEM PRIVATE
        "${pslp_SOURCE_DIR}/include"
        "${dejavu_SOURCE_DIR}"
        # utilities/version_info.cpp includes highway, and utilities builds into this
        # component since cuopt_base was removed.
        "${highway_SOURCE_DIR}"
)
target_compile_definitions(cuopt_mathopt_objs
        PUBLIC CUSPARSE_ENABLE_EXPERIMENTAL_API
        # utilities/version_info.cpp reports these; it builds here now that cuopt_base is gone.
        CUOPT_CUDA_ARCHITECTURES="${JOINED_CUDA_ARCHITECTURES}"
        CUOPT_CPU_ARCHITECTURE="${CMAKE_SYSTEM_PROCESSOR}"
        PRIVATE CUDSS_MT_LIB_FILE_NAME="${CUDSS_MT_LIB_FILE_NAME}"
)
# Repeated on cuopt_mathopt below -- see the note on cuopt_routing_objs above.
target_link_libraries(cuopt_mathopt_objs
        PUBLIC
        cuopt::client
        rmm::rmm
        rapids_logger::rapids_logger
        CCCL::CCCL
        raft::raft
        CUDA::cublas
        CUDA::cusparse
        ${CUDSS_LIB_FILE}
        PRIVATE
        ${CUOPT_PRIVATE_CUDA_LIBS}
        OpenMP::OpenMP_CUDA
        simde::simde
        nccl_external
        # MPI brings <mpi.h> + libmpi for the multi-process PDLP driver
        # (mp_solver.cu, mpi_helpers.cu). PRIVATE: no PUBLIC cuopt_mathopt
        # header exposes MPI_* types; the CLI picks MPI up directly below.
        MPI::MPI_CXX
        ${CMAKE_DL_LIBS}
)
# partitioner.cpp includes <kaminpar.h>; KaMinPar is linked by file below so its PUBLIC
# defines aren't inherited -- replicate the ones <kaminpar.h> needs. KAMINPAR_64BIT_EDGE_IDS
# must stay in sync with get_kaminpar.cmake or the prebuilt archive's ABI mismatches.
target_include_directories(cuopt_mathopt_objs SYSTEM PRIVATE
        $<TARGET_PROPERTY:KaMinPar::KaMinPar,INTERFACE_INCLUDE_DIRECTORIES>)
target_compile_definitions(cuopt_mathopt_objs PRIVATE TBB_PREVIEW_GLOBAL_CONTROL KAMINPAR_64BIT_EDGE_IDS)
if (TARGET KaMinPar)
    add_dependencies(cuopt_mathopt_objs KaMinPar)
endif ()

add_library(cuopt_mathopt SHARED $<TARGET_OBJECTS:cuopt_mathopt_objs>)
cuopt_configure_component(cuopt_mathopt)
target_include_directories(cuopt_mathopt PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/io"
        "${CUDSS_INCLUDE}"
        $<$<BOOL:${CUOPT_PARSER_WITH_BZIP2}>:${BZIP2_INCLUDE_DIRS}>
        $<$<BOOL:${CUOPT_PARSER_WITH_ZLIB}>:${ZLIB_INCLUDE_DIRS}>
)
target_compile_definitions(cuopt_mathopt
        PUBLIC CUSPARSE_ENABLE_EXPERIMENTAL_API
        CUOPT_CUDA_ARCHITECTURES="${JOINED_CUDA_ARCHITECTURES}"
        CUOPT_CPU_ARCHITECTURE="${CMAKE_SYSTEM_PROCESSOR}"
        PRIVATE CUDSS_MT_LIB_FILE_NAME="${CUDSS_MT_LIB_FILE_NAME}"
)
target_link_libraries(cuopt_mathopt
        PUBLIC
        # The parsers and the host-side problem representation live in cuopt_client.
        cuopt::client
        rmm::rmm
        rapids_logger::rapids_logger
        CCCL::CCCL
        raft::raft
        CUDA::cublas
        CUDA::cusparse
        # Build tree only: the installed target must not carry this build-machine path.
        $<BUILD_INTERFACE:${CUDSS_LIB_FILE}>
        PRIVATE
        ${CUOPT_PRIVATE_CUDA_LIBS}
        OpenMP::OpenMP_CUDA
        simde::simde
        nccl_external
        MPI::MPI_CXX
        ${CMAKE_DL_LIBS}
)
# Linked by file (not target_link_libraries(... KaMinPar)) so it doesn't leak into cuopt's
# exported link interface -- headers are already visible via cuopt_mathopt_objs above.
target_link_libraries(cuopt_mathopt PRIVATE $<TARGET_FILE:PSLP>)
add_dependencies(cuopt_mathopt PSLP)
target_link_libraries(cuopt_mathopt PRIVATE $<TARGET_FILE:hwy>)
add_dependencies(cuopt_mathopt hwy)
target_link_libraries(cuopt_mathopt PRIVATE $<TARGET_FILE:KaMinPar::KaMinPar>)
if (TARGET KaMinPar)
    add_dependencies(cuopt_mathopt KaMinPar)
endif ()
add_library(cuopt::mathopt ALIAS cuopt_mathopt)
endif()


# ##################################################################################################
# - generate tests --------------------------------------------------------------------------------
if (BUILD_TESTS)
    include(CTest)
endif ()

# ##################################################################################################
# - static library --------------------------------------------------------------------------------
# Built for the internal tests, the MIP benchmarks, and for consumers that embed cuOpt into a
# single self-contained shared object rather than linking the shared libcuopt (see the Java
# classifier JARs).
if ((BUILD_TESTS OR (BUILD_MIP_BENCHMARKS AND NOT BUILD_LP_ONLY) OR CUOPT_BUILD_STATIC_LIB)
    AND (CUOPT_FIND_CLIENT_EXTERNALLY OR CUOPT_FIND_MATHOPT_EXTERNALLY OR CUOPT_FIND_ROUTING_EXTERNALLY))
    message(FATAL_ERROR "cuopt_static embeds *_objs directly, which an externally-resolved "
                         "component doesn't have; it is incompatible with CUOPT_FIND_*_EXTERNALLY")
endif()

if (BUILD_TESTS OR (BUILD_MIP_BENCHMARKS AND NOT BUILD_LP_ONLY) OR CUOPT_BUILD_STATIC_LIB)
    # Embeds the *_objs directly rather than linking the shared component libraries: internal
    # tests and the Java classifier JAR reach internals the shared libraries don't export.
    if(NOT SKIP_ROUTING_BUILD)
        set(_cuopt_static_routing_objs $<TARGET_OBJECTS:cuopt_routing_objs>)
    endif()
    if(NOT SKIP_MATHOPT_BUILD)
        set(_cuopt_static_mathopt_objs $<TARGET_OBJECTS:cuopt_mathopt_objs>)
    endif()
    add_library(cuopt_static STATIC
            $<TARGET_OBJECTS:cuopt_client_objs>
            ${_cuopt_static_mathopt_objs}
            ${_cuopt_static_routing_objs}
    )
    target_link_libraries(cuopt_static
            PUBLIC
            CUDA::cublas
            CUDA::cusparse
            rmm::rmm
            rapids_logger::rapids_logger
            CCCL::CCCL
            raft::raft
            ${CUDSS_LIB_FILE}
            OpenMP::OpenMP_CXX
            PRIVATE
            ${CUOPT_PRIVATE_CUDA_LIBS}
            nccl_external
            $<$<BOOL:${CUOPT_ENABLE_GRPC}>:protobuf::libprotobuf>
            $<$<BOOL:${CUOPT_ENABLE_GRPC}>:gRPC::grpc++>
    )
    # Internal test sources include OMP-dependent headers (omp_helpers.hpp, omp_atomic_t).
    # Propagate -fopenmp for CUDA TUs since OpenMP::OpenMP_CXX only covers CXX.
    target_compile_options(cuopt_static INTERFACE
            "$<$<COMPILE_LANGUAGE:CUDA>:-fopenmp>"
    )
    target_include_directories(cuopt_static
            PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
            "$<INSTALL_INTERFACE:include>"
    )
    target_compile_definitions(cuopt_static PUBLIC
            CUOPT_CUDA_ARCHITECTURES="${JOINED_CUDA_ARCHITECTURES}"
            CUOPT_CPU_ARCHITECTURE="${CMAKE_SYSTEM_PROCESSOR}"
            "CUOPT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${LIBCUOPT_LOGGING_LEVEL}"
            CUSPARSE_ENABLE_EXPERIMENTAL_API
    )
    target_link_libraries(cuopt_static PRIVATE $<TARGET_FILE:PSLP>)
    add_dependencies(cuopt_static PSLP)
    target_link_libraries(cuopt_static PRIVATE $<TARGET_FILE:hwy>)
    add_dependencies(cuopt_static hwy)
    target_link_libraries(cuopt_static PRIVATE $<TARGET_FILE:KaMinPar::KaMinPar>)
    if (TARGET KaMinPar)
        add_dependencies(cuopt_static KaMinPar)
    endif ()
endif ()

if (BUILD_TESTS)
    add_subdirectory(tests)
endif (BUILD_TESTS)

# ##################################################################################################
# - cuopt: linker script + INTERFACE target -------------------------------------------------------
# libcuopt.so is a GNU ld script naming the component libraries, so -lcuopt keeps resolving
# for consumers that linked the pre-split library. cuopt::cuopt is the CMake equivalent.
# See cmake/libcuopt.so.in for why a real ELF cannot serve this purpose.

# cuopt_client is named explicitly rather than left to arrive through the engines'
# DT_NEEDED. That transitive resolution is exactly what --no-copy-dt-needed-entries
# forbids, so without it a -lcuopt consumer calling anything the client owns -- the
# parsers, the host problem representation, the gRPC client -- fails to link with
# "DSO missing from command line".
set(CUOPT_LINKER_SCRIPT_INPUTS "libcuopt_client.so")
if(NOT SKIP_MATHOPT_BUILD)
    string(APPEND CUOPT_LINKER_SCRIPT_INPUTS " libcuopt_mathopt.so")
endif()
if(NOT SKIP_ROUTING_BUILD)
    string(APPEND CUOPT_LINKER_SCRIPT_INPUTS " libcuopt_routing.so")
endif()

set(CUOPT_LINKER_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/libcuopt.so")
configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/libcuopt.so.in"
        "${CUOPT_LINKER_SCRIPT}"
        @ONLY
)

if(NOT TARGET cuopt::cuopt)
add_library(cuopt INTERFACE)
add_library(cuopt::cuopt ALIAS cuopt)

target_include_directories(cuopt
        INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
        "$<INSTALL_INTERFACE:include>"
)
endif()

# Deliberately no component links. CMake will not export a target that references
# targets outside its own export set, and each component exports separately now so its
# targets file can compute its own _IMPORT_PREFIX. The installed config rebuilds these
# links from whichever components are present -- see the FINAL_CODE_BLOCK below -- and
# the one in-tree consumer, ConfigureTest, names the components directly.

if (WRITE_FATBIN)
    file(WRITE "${CUOPT_BINARY_DIR}/fatbin.ld"
            [=[
  SECTIONS
  {
    .nvFatBinSegment : { *(.nvFatBinSegment) }
    .nv_fatbin : { *(.nv_fatbin) }
  }
  ]=])
    # Applies to the components that actually carry CUDA fatbins. Before the split this
    # was set on libcuopt.so, which held all the device code; it now holds none.
    set(_CUOPT_FATBIN_TARGETS "")
    if(TARGET cuopt_mathopt)
        list(APPEND _CUOPT_FATBIN_TARGETS cuopt_mathopt)
    endif()
    if(NOT SKIP_ROUTING_BUILD AND TARGET cuopt_routing)
        list(APPEND _CUOPT_FATBIN_TARGETS cuopt_routing)
    endif()
    foreach(_target ${_CUOPT_FATBIN_TARGETS})
        target_link_options(${_target} PRIVATE "${CUOPT_BINARY_DIR}/fatbin.ld")
    endforeach()
endif ()

# ##################################################################################################
# - install targets -------------------------------------------------------------------------------

# allows for CPack component builds and install location
set(CPACK_DEB_COMPONENT_INSTALL ON)

# CPack silently drops any component missing from this list, which would leave the
# runtime .deb empty now that nothing installs under `runtime`.
# `cuopt` is rapids_export's own component, holding cuopt-config.cmake and the export
# set. It is easy to miss because it is named after the project rather than a library.
set(CPACK_COMPONENTS_ALL runtime dev cuopt client client-dev)
if(NOT SKIP_MATHOPT_BUILD)
    list(APPEND CPACK_COMPONENTS_ALL mathopt mathopt-dev)
endif()
if(NOT SKIP_ROUTING_BUILD)
    list(APPEND CPACK_COMPONENTS_ALL routing routing-dev)
endif()
if(NOT SKIP_GRPC_BUILD AND NOT SKIP_MATHOPT_BUILD)
    list(APPEND CPACK_COMPONENTS_ALL grpc-server)
endif()
set(CPACK_PACKAGING_INSTALL_PREFIX "/usr/local")

#If using cpack to create a deb package
if (CPACK_GENERATOR STREQUAL "DEB")
    set(_BIN_DEST "bin")
    set(_LIB_DEST "lib")
    set(_INCLUDE_DEST "lib/cuopt")

    #If building locally use the Default install paths(e.g. for local development or other package types)
else ()
    set(_BIN_DEST "${CMAKE_INSTALL_BINDIR}")
    set(_LIB_DEST "${lib_dir}")
    set(_INCLUDE_DEST include/cuopt/)
endif ()

set(CUOPT_COMPONENT_TARGETS "")
foreach(_c cuopt_mathopt cuopt_client)
    if(TARGET ${_c})
        list(APPEND CUOPT_COMPONENT_TARGETS ${_c})
    endif()
endforeach()
if(NOT SKIP_ROUTING_BUILD AND TARGET cuopt_routing)
    list(APPEND CUOPT_COMPONENT_TARGETS cuopt_routing)
endif()

# Export as cuopt::routing / cuopt::mathopt, matching the
# build-tree aliases.
set(CUOPT_COMPONENT_EXPORT_NAMES "")
foreach(_component ${CUOPT_COMPONENT_TARGETS})
    string(REPLACE "cuopt_" "" _export_name "${_component}")
    set_target_properties(${_component} PROPERTIES EXPORT_NAME ${_export_name})
    list(APPEND CUOPT_COMPONENT_EXPORT_NAMES ${_export_name})
endforeach()

# One install component per library, so the per-solver packages in #1635 can stage
# them separately. A plain `cmake --install` still installs everything.
# Each component exports to its own set, so install(EXPORT) writes one targets file per
# component and each computes _IMPORT_PREFIX from its own install location. A single
# shared set hardcodes one prefix for all three, which only resolves while they sit in
# the same tree -- splitting them across wheels then breaks find_package (#1635).
foreach(_component ${CUOPT_COMPONENT_TARGETS})
    string(REPLACE "cuopt_" "" _install_component "${_component}")
    install(TARGETS ${_component}
            DESTINATION ${_LIB_DEST}
            COMPONENT ${_install_component}
            EXPORT ${_component}-exports
    )
    install(EXPORT ${_component}-exports
            FILE ${_component}-targets.cmake
            NAMESPACE cuopt::
            DESTINATION "${_LIB_DEST}/cmake/cuopt"
            COMPONENT ${_install_component}-dev
    )
    # The same file in the build tree. rapids_export(BUILD) and rapids_export(INSTALL)
    # share one FINAL_CODE_BLOCK, which includes these by name; without this a build-tree
    # or CPM consumer gets cuopt::cuopt defined, found, and linking nothing.
    export(EXPORT ${_component}-exports
           FILE "${CMAKE_CURRENT_BINARY_DIR}/${_component}-targets.cmake"
           NAMESPACE cuopt::
    )
endforeach()

# cuopt::cuopt carries no artifact; it is exported only so the export set exists and
# find_package(cuopt) has something to define. Its component links are BUILD_INTERFACE
# only -- CMake requires everything an exported target references to share its export set,
# which would defeat the split -- so the installed config synthesises them instead, from
# whichever components that installation actually has. See the FINAL_CODE_BLOCK below.
if(TARGET cuopt)
install(TARGETS cuopt
        EXPORT cuopt-exports
)
endif()

# libcuopt.so is the ld script that keeps -lcuopt working. It is a link-time artifact,
# so it belongs to the dev component; nothing loads it at runtime.
install(FILES "${CUOPT_LINKER_SCRIPT}"
        DESTINATION ${_LIB_DEST}
        COMPONENT dev
)

if (CUOPT_BUILD_CUSTOM_CUDSS_MTLAYER)
    # mathopt, not a component of its own: the barrier solver is the only thing that
    # dlopens it, and any install without it silently drops to single-threaded cuDSS.
    install(TARGETS cudss_mtlayer_cuopt
            DESTINATION ${_LIB_DEST}
            COMPONENT mathopt
    )
endif ()

# Headers follow their component. Shared ones go to client-dev, the leaf every
# other component links.
install(FILES include/cuopt/error.hpp include/cuopt/export.hpp include/cuopt/status_codes.h
        DESTINATION ${_INCLUDE_DEST}
        COMPONENT client-dev
)

# constants.h sits under mathematical_optimization/ but error.hpp includes it, so it is
# shared and follows error.hpp into client-dev. The mathopt directory install below
# excludes it to keep exactly one component shipping the file.
install(FILES include/cuopt/mathematical_optimization/constants.h
        DESTINATION ${_INCLUDE_DEST}/mathematical_optimization
        COMPONENT client-dev
)

install(DIRECTORY include/cuopt/utilities/
        DESTINATION ${_INCLUDE_DEST}/utilities
        COMPONENT client-dev
)

install(DIRECTORY include/cuopt/grpc/
        DESTINATION ${_INCLUDE_DEST}/grpc
        COMPONENT client-dev
)

if(NOT SKIP_GRPC_BUILD)
    install(FILES
            ${PROTO_PATH_MANUAL}/cuopt_remote_service.proto
            ${PROTO_PATH_MANUAL}/cuopt_remote.proto
            ${PROTO_PATH_GEN}/cuopt_remote_data.proto
            ${PROTO_PATH_GEN}/cuopt_routing.proto
            ${PROTO_PATH_ROUTING}/cuopt_routing_solution.proto
            DESTINATION ${CMAKE_INSTALL_DATADIR}/cuopt/proto
            COMPONENT client-dev
    )
endif()

# linear_programming/cuopt_c.h forwards to the C API that mathopt provides.
install(DIRECTORY include/cuopt/mathematical_optimization/
        DESTINATION ${_INCLUDE_DEST}/mathematical_optimization
        COMPONENT mathopt-dev
        PATTERN "constants.h" EXCLUDE
)

install(DIRECTORY include/cuopt/linear_programming/
        DESTINATION ${_INCLUDE_DEST}/linear_programming
        COMPONENT mathopt-dev
)

if(NOT SKIP_ROUTING_BUILD)
    install(DIRECTORY include/cuopt/routing/
            DESTINATION ${_INCLUDE_DEST}/routing
            COMPONENT routing-dev
    )
endif()

# logger_macros.hpp is installed again here on purpose: create_logger_macros installs
# it with no COMPONENT, so no --component install would otherwise pick it up.
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/cuopt/version_config.hpp
              ${CMAKE_CURRENT_BINARY_DIR}/include/cuopt/logger_macros.hpp
        DESTINATION ${_INCLUDE_DEST}
        COMPONENT client-dev
)
# ###############################################################################################
# - install export -------------------------------------------------------------------------------
set(doc_string
        [=[
Provide targets for cuOpt.

cuOpt library is a collection of GPU accelerated combinatorial optimization algorithms.

Prefer linking the component you use:
  cuopt::mathopt   LP / MIP / QP / SOCP
  cuopt::routing   VRP / TSP / PDP
  cuopt::client    host-side problem representation and gRPC client (no CUDA)

cuopt::cuopt links every component and exists for backward compatibility with -lcuopt.
It pulls both solver engines whether or not you use them, so prefer a component target.

]=])

# Exported for third-party consumers. CUOPT_HAS_GRPC_ROUTING stays distinct from
# CUOPT_HAS_GRPC because grpc_client.pyx cimports cuopt::routing headers unconditionally,
# available only when SKIP_ROUTING_BUILD is off.
if(SKIP_GRPC_BUILD)
    set(cuopt_code_string "set(CUOPT_HAS_GRPC OFF)\nset(CUOPT_HAS_GRPC_ROUTING OFF)")
elseif(NOT SKIP_ROUTING_BUILD)
    set(cuopt_code_string "set(CUOPT_HAS_GRPC ON)\nset(CUOPT_HAS_GRPC_ROUTING ON)")
else()
    set(cuopt_code_string "set(CUOPT_HAS_GRPC ON)\nset(CUOPT_HAS_GRPC_ROUTING OFF)")
endif()

# Each component installs its own targets file, so the umbrella has to pull them in. They
# sit beside this config when everything shares a prefix, and are found through
# CMAKE_PREFIX_PATH when the components are installed separately -- which is what lets a
# wheel install resolve them from sibling package directories (#1635).
string(APPEND cuopt_code_string [=[

include(CMakeFindDependencyMacro)

foreach(_cuopt_component cuopt_client cuopt_mathopt cuopt_routing)
  set(_cuopt_targets "${CMAKE_CURRENT_LIST_DIR}/${_cuopt_component}-targets.cmake")
  if(NOT EXISTS "${_cuopt_targets}")
    unset(_cuopt_found_targets CACHE)
    find_file(_cuopt_found_targets "${_cuopt_component}-targets.cmake"
              PATH_SUFFIXES lib/cmake/cuopt lib64/cmake/cuopt)
    set(_cuopt_targets "${_cuopt_found_targets}")
  endif()
  if(_cuopt_targets AND EXISTS "${_cuopt_targets}")
    # GPU components only; each is found unless the consumer already has it.
    if(NOT _cuopt_component STREQUAL "cuopt_client")
      if(NOT TARGET CUDA::cudart)
        find_dependency(CUDAToolkit)
      endif()
      # CCCL comes in through rmm, which ships its own copy.
      if(NOT TARGET rmm::rmm)
        find_dependency(rmm)
      endif()
      if(NOT TARGET raft::raft)
        find_dependency(raft)
      endif()
    endif()
    include("${_cuopt_targets}")
  endif()
endforeach()

# Backwards compatibility: target_link_libraries(app cuopt::cuopt) keeps pulling in every
# component that this installation actually has.
set(_cuopt_umbrella_links "")
foreach(_cuopt_component cuopt::client cuopt::mathopt cuopt::routing)
  if(TARGET ${_cuopt_component})
    list(APPEND _cuopt_umbrella_links ${_cuopt_component})
  endif()
endforeach()
if(NOT TARGET cuopt::cuopt)
  add_library(cuopt::cuopt INTERFACE IMPORTED)
endif()
# Set unconditionally: the exported umbrella carries no component links -- it cannot,
# since they are in other export sets -- so guarding on the target's absence would leave
# cuopt::cuopt defined but linking nothing.
set_property(TARGET cuopt::cuopt APPEND PROPERTY
  INTERFACE_LINK_LIBRARIES "${_cuopt_umbrella_links}")
]=])

if(TARGET cuopt)
rapids_export(INSTALL cuopt
        EXPORT_SET cuopt-exports
        GLOBAL_TARGETS ${CUOPT_COMPONENT_EXPORT_NAMES}
        NAMESPACE cuopt::
        DOCUMENTATION doc_string
        FINAL_CODE_BLOCK cuopt_code_string
)

# ###############################################################################################
# - build export -------------------------------------------------------------------------------
rapids_export(BUILD cuopt
        EXPORT_SET cuopt-exports
        GLOBAL_TARGETS ${CUOPT_COMPONENT_EXPORT_NAMES}
        NAMESPACE cuopt::
        DOCUMENTATION doc_string
        FINAL_CODE_BLOCK cuopt_code_string
)
endif()

# ##################################################################################################
# - make documentation ----------------------------------------------------------------------------
# requires doxygen and graphviz to be installed
# from build directory, run make docs_cuopt

# doc targets for cuOpt
find_package(Doxygen 1.18.0)

if (Doxygen_FOUND)
    add_custom_command(OUTPUT CUOPT_DOXYGEN
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/doxygen
            COMMAND doxygen Doxyfile
            VERBATIM)

    add_custom_target(docs_cuopt DEPENDS CUOPT_DOXYGEN)
endif ()


rapids_cpm_find(
        argparse 3.2.0
        GLOBAL_TARGETS argparse::argparse
        CPM_ARGS
        GIT_REPOSITORY https://github.com/p-ranav/argparse.git
        GIT_TAG v3.2
        GIT_SHALLOW TRUE
)

if (NOT BUILD_LP_ONLY AND NOT SKIP_MATHOPT_BUILD)
    add_executable(cuopt_cli cuopt_cli.cpp)

    # PIE executable: auditwheel/patchelf expands .dynstr/RPATH when repairing wheels; non-PIE
    # (ET_EXEC) binaries are prone to corrupt segment layout. PIE (ET_DYN) survives RPATH edits.
    set_target_properties(cuopt_cli
            PROPERTIES
            CXX_SCAN_FOR_MODULES OFF
            POSITION_INDEPENDENT_CODE ON
    )

    target_compile_options(cuopt_cli
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUOPT_CUDA_FLAGS}>"
    )

    target_link_options(cuopt_cli PRIVATE -pie)

    target_include_directories(cuopt_cli
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
            ${CUDSS_INCLUDE}
            "$<INSTALL_INTERFACE:include>"
    )

    # The CLI solves LP/MIP and parses problems; it never calls the routing engine, so it
    # names mathopt and client rather than the cuopt umbrella. Both are named explicitly
    # because --no-copy-dt-needed-entries will not let it reach client through mathopt.
    target_link_libraries(cuopt_cli
            PUBLIC
            cuopt::mathopt
            cuopt::client
            OpenMP::OpenMP_CXX
            ${CUDSS_LIBRARIES}
            TBB::tbb
            PRIVATE
            argparse::argparse
            # cuopt_cli.cpp includes <pdlp/distributed_pdlp/mpi_helpers.hpp>
            # which pulls in <mpi.h>; it also instantiates mp_context_t which
            # calls MPI_Init_thread. cuopt_mathopt links MPI PRIVATE, so the
            # include/link flags do not propagate to this executable -- name
            # the imported target explicitly.
            MPI::MPI_CXX
    )
    # Use RUNPATH when building locally in order to allow LD_LIBRARY_PATH to override the conda env path
    if (NOT DEFINED INSTALL_TARGET OR "${INSTALL_TARGET}" STREQUAL "")
        target_link_options(cuopt_cli PRIVATE -Wl,--enable-new-dtags)
    endif ()
    set_property(TARGET cuopt_cli PROPERTY INSTALL_RPATH "$ORIGIN/../${lib_dir}")

    # Ships with mathopt: the CLI resolves no routing symbols.
    install(TARGETS cuopt_cli
            COMPONENT mathopt
            RUNTIME DESTINATION ${_BIN_DEST}
    )
endif ()


if (BUILD_MIP_BENCHMARKS AND NOT BUILD_LP_ONLY)
    add_executable(solve_MIP ../benchmarks/linear_programming/cuopt/run_mip.cpp)
    target_include_directories(solve_MIP
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    )

    set_target_properties(solve_MIP
            PROPERTIES
            CXX_SCAN_FOR_MODULES OFF
    )

    target_compile_options(solve_MIP
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUOPT_CUDA_FLAGS}>"
    )
    # LP/MIP benchmark driver: mathopt only, no routing.
    target_link_libraries(solve_MIP
            PUBLIC
            cuopt_mathopt
            OpenMP::OpenMP_CXX
            PRIVATE
    )
    if (NOT DEFINED INSTALL_TARGET OR "${INSTALL_TARGET}" STREQUAL "")
        target_link_options(solve_MIP PRIVATE -Wl,--enable-new-dtags)
    endif ()

    target_include_directories(solve_MIP
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    # CPU FJ standalone portfolio benchmark
    add_executable(solve_CPUFJ ../benchmarks/linear_programming/cuopt/run_cpufj.cu)
    set_target_properties(solve_CPUFJ PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    target_compile_options(solve_CPUFJ
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUOPT_CUDA_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-fopenmp>"
    )
    target_link_libraries(solve_CPUFJ
            PUBLIC
            cuopt_static
            OpenMP::OpenMP_CXX
            OpenMP::OpenMP_CUDA
    )
    target_include_directories(solve_CPUFJ
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${papilo_SOURCE_DIR}/src"
            "${papilo_BINARY_DIR}"
    )
    target_include_directories(solve_CPUFJ SYSTEM PRIVATE
            "${pslp_SOURCE_DIR}/include"
            "${dejavu_SOURCE_DIR}"
    )

endif ()

option(BUILD_LP_BENCHMARKS "Build LP benchmarks" OFF)
if (BUILD_LP_BENCHMARKS)
    add_executable(solve_LP ../benchmarks/linear_programming/cuopt/run_pdlp.cu)

    set_target_properties(solve_LP
            PROPERTIES
            CXX_SCAN_FOR_MODULES OFF
    )

    target_compile_options(solve_LP
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUOPT_CUDA_FLAGS}>"
    )
    # LP/MIP benchmark driver: mathopt only, no routing.
    target_link_libraries(solve_LP
            PUBLIC
            cuopt_mathopt
            OpenMP::OpenMP_CXX
            PRIVATE
    )
    if (NOT DEFINED INSTALL_TARGET OR "${INSTALL_TARGET}" STREQUAL "")
        target_link_options(solve_LP PRIVATE -Wl,--enable-new-dtags)
    endif ()
endif ()

# ##################################################################################################
# - cuopt_grpc_server - gRPC-based remote server --------------------------------------------------

if (NOT SKIP_GRPC_BUILD AND NOT SKIP_MATHOPT_BUILD)
    add_executable(cuopt_grpc_server
            src/grpc/server/grpc_server_main.cpp
            src/grpc/server/grpc_server_logger.cpp
            src/grpc/server/grpc_worker.cpp
            src/grpc/server/grpc_worker_infra.cpp
            src/grpc/server/grpc_server_threads.cpp
            src/grpc/server/grpc_pipe_io.cpp
            src/grpc/server/grpc_job_management.cpp
            src/grpc/server/grpc_service_impl.cpp
    )
    add_dependencies(cuopt_grpc_server cuopt_grpc_proto_headers)

    set_target_properties(cuopt_grpc_server
            PROPERTIES
            CXX_SCAN_FOR_MODULES OFF
            POSITION_INDEPENDENT_CODE ON
    )

    # grpc_worker.cpp is the only source that tests this macro, so scope it to
    # this target instead of leaking a -D into every target in the directory.
    if (CUOPT_ENABLE_GRPC_ROUTING)
        target_compile_definitions(cuopt_grpc_server PRIVATE CUOPT_ENABLE_GRPC_ROUTING)
    endif ()

    # GPU-health failure injection is compiled only into test builds.
    # A test opts in by setting CUOPT_GRPC_TEST_GPU_FAILURE.
    if (BUILD_TESTS)
        target_compile_definitions(cuopt_grpc_server PRIVATE CUOPT_GRPC_TESTING)
    endif ()

    target_compile_options(cuopt_grpc_server
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUOPT_CXX_FLAGS}>"
    )

    target_link_options(cuopt_grpc_server PRIVATE -pie)

    target_include_directories(cuopt_grpc_server
            PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc/server"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/grpc/codegen/generated"
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_BINARY_DIR}"
            PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
    )

    find_library(UUID_LIBRARY uuid REQUIRED)

    # Links both engines directly. It used to reach cuopt_routing transitively through
    # cuopt_grpc; that component is gone, and the server is the one artifact that solves
    # both VRP and LP/MIP, so the dependency is now explicit.
    target_link_libraries(cuopt_grpc_server
            PUBLIC
            cuopt::mathopt
            $<$<NOT:$<BOOL:${SKIP_ROUTING_BUILD}>>:cuopt::routing>
            OpenMP::OpenMP_CXX
            PRIVATE
            protobuf::libprotobuf
            gRPC::grpc++
            ${UUID_LIBRARY}
            argparse::argparse
    )

    # Use RUNPATH when building locally
    target_link_options(cuopt_grpc_server PRIVATE -Wl,--enable-new-dtags)
    set_property(TARGET cuopt_grpc_server PROPERTY INSTALL_RPATH "$ORIGIN/../${lib_dir}")

    # Its own component: the one artifact needing every engine, with its own lifecycle.
    install(TARGETS cuopt_grpc_server
            COMPONENT grpc-server
            RUNTIME DESTINATION ${_BIN_DEST}
    )

    message(STATUS "Building cuopt_grpc_server (gRPC-based remote solve server)")
elseif (SKIP_MATHOPT_BUILD)
    message(STATUS "cuopt_grpc_server disabled (SKIP_MATHOPT_BUILD)")
endif (NOT SKIP_GRPC_BUILD AND NOT SKIP_MATHOPT_BUILD)

# ##################################################################################################
# - CPack has to be the last item in the cmake file-------------------------------------------------
# Used to create an installable deb package for cuOpt

set(CPACK_GENERATOR "DEB")

# Runtime package metadata
execute_process(COMMAND dpkg --print-architecture OUTPUT_VARIABLE DEB_ARCH OUTPUT_STRIP_TRAILING_WHITESPACE)

# general package metadata
set(CPACK_DEBIAN_PACKAGE_NAME "cuOpt")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "Nvidia")
set(CPACK_PACKAGE_FILE_NAME "cuOpt_${CPACK_PACKAGE_VERSION}_${DEB_ARCH}")

# runtime package metadata
set(CPACK_COMPONENT_RUNTIME_DESCRIPTION "cuOpt runtime components (binaries and shared libraries)")
set(CPACK_COMPONENT_RUNTIME_DISPLAY_NAME "cuOpt Runtime")
set(CPACK_COMPONENT_RUNTIME_GROUP "Runtime")
set(CPACK_DEBIAN_RUNTIME_PACKAGE_MAINTAINER "NVIDIA")
set(CPACK_DEBIAN_RUNTIME_PACKAGE_NAME "cuopt")
set(CPACK_DEBIAN_RUNTIME_PACKAGE_FILE_NAME "cuopt_${PROJECT_VERSION}_${DEB_ARCH}")

# Grouped so the output stays two .debs. CPack uppercases the component name
# verbatim, so the hyphens have to survive the lookup.
foreach(_runtime_component client mathopt routing grpc-server)
    string(TOUPPER "${_runtime_component}" _uc)
    set(CPACK_COMPONENT_${_uc}_GROUP "Runtime")
endforeach()
foreach(_dev_component client-dev mathopt-dev routing-dev cuopt)
    string(TOUPPER "${_dev_component}" _uc)
    set(CPACK_COMPONENT_${_uc}_GROUP "Development")
endforeach()

# Dev package metadata
set(CPACK_COMPONENT_DEV_DESCRIPTION "cuOpt development files (headers, symlinks, etc.)")
set(CPACK_COMPONENT_DEV_DISPLAY_NAME "cuOpt Development")
set(CPACK_COMPONENT_DEV_GROUP "Development")
set(CPACK_DEBIAN_DEV_PACKAGE_MAINTAINER "NVIDIA")
set(CPACK_DEBIAN_DEV_PACKAGE_NAME "cuopt-dev")
set(CPACK_DEBIAN_DEV_PACKAGE_FILE_NAME "cuopt-dev_${PROJECT_VERSION}_${DEB_ARCH}")

# MUST BE THE LAST ITEM IN THE CMAKE FILE!!!
include(CPack)
