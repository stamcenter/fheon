# The FHEON examples built against an INSTALLED FHEON, the way another project uses it.
#
# This is a CMake project of its own; the FHEON build (the top-level CMakeLists.txt) builds the same examples in-tree and
# never includes this file. Use it to check an installed FHEON, or as a template for your own project:
#
#   cmake -S <FHEON> -B build-lib -DFHEON_BUILD_EXAMPLES=OFF
#   cmake --build build-lib -j && sudo cmake --install build-lib       (system-wide, /usr/local)
#   cmake -S <FHEON>/examples -B build-examples [-DMODEL=LeNet5]
#   cmake --build build-examples -j
#   ./build-examples/LeNet5 --test-size 10
#
# FHEON installed elsewhere (-DCMAKE_INSTALL_PREFIX=<prefix>): add -DCMAKE_PREFIX_PATH=<prefix> when configuring here.
# Weights, datasets and results are found under the data root of the package (FHEON_DATA_ROOT, the FHEON repository
# by default); --root or the FHEON_ROOT environment variable override it at run time.

cmake_minimum_required(VERSION 3.16)
project(FHEONExamples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

find_package(FHEON 1.0 QUIET)
if(NOT FHEON_FOUND)
    message(FATAL_ERROR "FHEON is not installed (no FHEONConfig.cmake found). Install it first:\n"
                        "  cmake -S <FHEON> -B build-lib -DFHEON_BUILD_EXAMPLES=OFF\n"
                        "  cmake --build build-lib -j && sudo cmake --install build-lib   (system-wide, /usr/local)\n"
                        "If FHEON is installed elsewhere (-DCMAKE_INSTALL_PREFIX=<prefix>), configure this project with\n"
                        "-DCMAKE_PREFIX_PATH=<prefix> (or -DFHEON_DIR=<prefix>/lib/cmake/FHEON).\n"
                        "To build the examples without installing FHEON, configure the FHEON repository itself (cmake -S <FHEON>).")
endif()
message(STATUS "FHEON ${FHEON_VERSION} found at ${FHEON_DIR} (OpenFHE ${FHEON_OPENFHE_VERSION}, security level "
               "${FHEON_SECURITY_LEVEL}, data root ${FHEON_DATA_ROOT})")

set(MODEL "ALL" CACHE STRING "Model of the examples: ALL, BasicMLP, LeNet5, ResNet20, ResNet34, VGG11 or VGG16")
set(TEST_SIZE "10" CACHE STRING "Default number of test images of the single-input examples")

# fheon_package_example(<folder> <source> <default test size>)
function(fheon_package_example folder source test_size)
    string(REPLACE ".cpp" "" name ${source})
    string(REGEX MATCH "^[A-Za-z]+[0-9]+" base ${name})
    if(name MATCHES "MLP")
        set(base "BasicMLP")
    endif()
    if(NOT MODEL STREQUAL "ALL" AND NOT MODEL STREQUAL base)
        return()
    endif()
    add_executable(${name} ${CMAKE_CURRENT_SOURCE_DIR}/${folder}/${source})
    target_link_libraries(${name} PRIVATE FHEON::fheon)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})  # ReluScales.h
    target_compile_definitions(${name} PRIVATE DEFAULT_TEST_SIZE=${test_size})
endfunction()

file(GLOB _single_standard RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/single/standard ${CMAKE_CURRENT_SOURCE_DIR}/single/standard/*.cpp)
foreach(src ${_single_standard})
    fheon_package_example(single/standard ${src} ${TEST_SIZE})
endforeach()
file(GLOB _single_diagonal RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/single/diagonal ${CMAKE_CURRENT_SOURCE_DIR}/single/diagonal/*.cpp)
foreach(src ${_single_diagonal})
    fheon_package_example(single/diagonal ${src} ${TEST_SIZE})
endforeach()

# batch programs (multithreaded StandardBatchController): <source>:<default test size>
foreach(entry LeNet5N16.cpp:16 LeNet5Pipeline.cpp:64 ResNet20Pipeline.cpp:256 ResNet34Pipeline.cpp:64
              VGG11Pipeline.cpp:64 VGG16Pipeline.cpp:64)
    string(REPLACE ":" ";" parts ${entry})
    list(GET parts 0 src)
    list(GET parts 1 size)
    fheon_package_example(batch/standard ${src} ${size})
endforeach()

# encrypted training (ResNet-20)
fheon_package_example(training ResNet20FineTune.cpp 16)
fheon_package_example(training ValidateTrainingPrimitives.cpp 1)
