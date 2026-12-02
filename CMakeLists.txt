cmake_minimum_required(VERSION 3.21)

# gfx90a = MI210/MI250, gfx942 = MI300. Matrix cores (MFMA) need gfx908 or newer.
# Set CMAKE_HIP_ARCHITECTURES before project() so CMake does not fail HIP detection
# on a build node without a visible GPU.
if(NOT DEFINED GPU_ARCH)
  set(GPU_ARCH gfx90a)
endif()
set(CMAKE_HIP_ARCHITECTURES ${GPU_ARCH})

project(spmm_vcsr LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)

set(SPMM_SOURCES
  src/main.cpp
  src/kernels.cu
  src/vcsr_mc.cu
)

set_source_files_properties(src/kernels.cu src/vcsr_mc.cu PROPERTIES LANGUAGE HIP)

add_executable(spmm_vcsr ${SPMM_SOURCES})
target_include_directories(spmm_vcsr PRIVATE include)

find_package(OpenMP)
target_compile_options(spmm_vcsr PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math>
)
if(OpenMP_CXX_FOUND)
  target_compile_options(spmm_vcsr PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>
    $<$<COMPILE_LANGUAGE:HIP>:-fopenmp>
  )
  target_link_libraries(spmm_vcsr PRIVATE OpenMP::OpenMP_CXX)
endif()

find_package(hip REQUIRED)
target_link_libraries(spmm_vcsr PRIVATE hip::device)


option(USE_ROCSPARSE "Build the hipSPARSE vendor baseline" ON)
if(USE_ROCSPARSE)
  find_package(hipsparse QUIET)
  if(hipsparse_FOUND)
    target_compile_definitions(spmm_vcsr PRIVATE HAVE_ROCSPARSE=1)
    target_link_libraries(spmm_vcsr PRIVATE roc::hipsparse)
    # Native rocsparse_spmm: the only way to reach nnz-split and merge-path.
    find_package(rocsparse QUIET)
    if(rocsparse_FOUND)
      target_compile_definitions(spmm_vcsr PRIVATE HAVE_ROCSPARSE_NATIVE=1)
      target_link_libraries(spmm_vcsr PRIVATE roc::rocsparse)
    else()
      message(WARNING "rocSPARSE not found -- --rocsparse-alg limited to hipsparse")
    endif()
  else()
    message(WARNING "hipSPARSE not found -- building without a vendor baseline")
  endif()
endif()
