cmake_minimum_required(VERSION 3.25)
project(ninfer LANGUAGES C CXX)

set(NINFER_TARGET "cpu-only" CACHE STRING "Hardware target")
option(NINFER_BUILD_TESTS "Enable testing" ON)

include(cmake/NinferCompiler.cmake)
include(cmake/NinferTargetTraits.cmake)
include(cmake/Dependencies.cmake)

if(NINFER_BUILD_TESTS)
  enable_testing()
endif()
