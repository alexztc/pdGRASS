cmake_minimum_required(VERSION 3.14)
project(pdgrass CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Release build defaults ────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ── OpenMP (required) ─────────────────────────────────────────────────────────
find_package(OpenMP REQUIRED)

# ── Eigen (header-only, bundled under ../Eigen or system-installed) ───────────
# Priority: 1) user-specified EIGEN_DIR, 2) sibling ../Eigen directory,
#           3) system CMake find_package
if(DEFINED EIGEN_DIR)
  message(STATUS "Using Eigen from: ${EIGEN_DIR}")
  set(EIGEN_INCLUDE ${EIGEN_DIR})
else()
  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(NOT Eigen3_FOUND)
    # Fall back to the bundled copy one level up
    set(BUNDLED_EIGEN "${CMAKE_SOURCE_DIR}/../Eigen")
    if(EXISTS "${BUNDLED_EIGEN}/Eigen/Sparse")
      message(STATUS "Using bundled Eigen: ${BUNDLED_EIGEN}")
      set(EIGEN_INCLUDE ${BUNDLED_EIGEN})
    else()
      message(FATAL_ERROR
        "Eigen not found. Install it (e.g. apt install libeigen3-dev) or pass "
        "-DEIGEN_DIR=/path/to/eigen to cmake.")
    endif()
  endif()
endif()

# ── Common compile options ────────────────────────────────────────────────────
add_compile_options(-O3 -march=native -Wall -Wextra)

# ── Library: pdgrass core ─────────────────────────────────────────────────────
add_library(pdgrass_core STATIC src/pdgrass.cpp)
target_include_directories(pdgrass_core PUBLIC include)
if(DEFINED EIGEN_INCLUDE)
  target_include_directories(pdgrass_core PUBLIC ${EIGEN_INCLUDE})
else()
  target_link_libraries(pdgrass_core PUBLIC Eigen3::Eigen)
endif()
target_link_libraries(pdgrass_core PUBLIC OpenMP::OpenMP_CXX)

# ── Executable: pdgrass (sparsification CLI) ──────────────────────────────────
add_executable(pdgrass src/main.cpp)
target_link_libraries(pdgrass PRIVATE pdgrass_core)

# ── Executable: pcg_solver ────────────────────────────────────────────────────
add_executable(pcg_solver src/pcg_solver.cpp)
target_include_directories(pcg_solver PRIVATE include)
if(DEFINED EIGEN_INCLUDE)
  target_include_directories(pcg_solver PRIVATE ${EIGEN_INCLUDE})
else()
  target_link_libraries(pcg_solver PRIVATE Eigen3::Eigen)
endif()
target_link_libraries(pcg_solver PRIVATE OpenMP::OpenMP_CXX)

# ── Install ───────────────────────────────────────────────────────────────────
install(TARGETS pdgrass pcg_solver DESTINATION bin)
install(FILES include/pdgrass.hpp DESTINATION include)
