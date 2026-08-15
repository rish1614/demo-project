cmake_minimum_required(VERSION 3.18)
project(matmul LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# ── Options ───────────────────────────────────────────────────────────────────
option(WITH_CUDA "Build GPU target (requires CUDA toolkit)" OFF)

# ── CPU target ────────────────────────────────────────────────────────────────
add_executable(matmul_cpu example.cpp)
target_compile_options(matmul_cpu PRIVATE -O3 -march=native)

# ── GPU target ────────────────────────────────────────────────────────────────
if(WITH_CUDA)
    enable_language(CUDA)

    add_executable(matmul_gpu example.cpp)
    target_compile_definitions(matmul_gpu PRIVATE WITH_CUDA)
    target_compile_options(matmul_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    )
    set_source_files_properties(example.cpp
        TARGET_DIRECTORY matmul_gpu
        PROPERTIES LANGUAGE CUDA
    )

    # ── Architectures present in the WSAI cluster ────────────────────────────
    #   sm_37 = Tesla K80     (WSAI-01, WSAI-02)   Kepler
    #   sm_61 = GTX 1080Ti    (WSAI-03)            Pascal
    #   sm_70 = Tesla V100    (WSAI-04)            Volta
    #
    # Listing all three makes one binary that runs on any GPU node, at the cost
    # of a longer compile. Building for just the node you target is faster:
    #   cmake .. -DWITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
    #
    # NOTE: sm_37 (K80) was removed from newer CUDA toolkits. If nvcc rejects
    # it, you are on a toolkit that no longer supports Kepler — drop 37 from
    # this list and stop targeting WSAI-01/02 for GPU work.
    set_target_properties(matmul_gpu PROPERTIES
        CUDA_ARCHITECTURES "37;61;70"
    )

    # matmul_cpu has no device code; silence the CUDA_ARCHITECTURES requirement
    set_target_properties(matmul_cpu PROPERTIES CUDA_ARCHITECTURES OFF)

    message(STATUS "CUDA enabled — building matmul_gpu for sm_37, sm_61, sm_70")
else()
    message(STATUS "CPU-only build — pass -DWITH_CUDA=ON for the GPU target")
endif()
