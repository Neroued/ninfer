cmake_minimum_required(VERSION 3.25)
project(ninfer LANGUAGES C CXX)

set(NINFER_TARGET "cpu-only" CACHE STRING "Hardware target")
option(NINFER_BUILD_TESTS "Enable testing" ON)

include(cmake/NinferPlatform.cmake)
include(cmake/NinferCompiler.cmake)
include(cmake/NinferTargets.cmake)
include(cmake/NinferTargetTraits.cmake)
include(cmake/Dependencies.cmake)

add_subdirectory(src)
add_subdirectory(apps)

if(NINFER_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
