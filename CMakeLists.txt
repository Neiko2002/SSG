cmake_minimum_required(VERSION 3.15)

project(ssg)

# Suppress deprecation warnings
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()
if(POLICY CMP0148)
  cmake_policy(SET CMP0148 NEW)
endif()

# Boost
find_package(Boost REQUIRED)

# OpenMP
find_package(OpenMP REQUIRED COMPONENTS CXX)

# Python binding
set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 REQUIRED)

# Source codes
add_subdirectory(src)
add_subdirectory(tests)
