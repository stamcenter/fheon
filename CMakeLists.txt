cmake_minimum_required(VERSION 3.25.2)

project(FHEON VERSION 1.0.0 LANGUAGES C CXX
        DESCRIPTION "Homomorphic encryption framework for privacy-preserving neural networks (OpenFHE, CKKS)")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

################################################################################
# Build options
################################################################################

# The FHEON library (libfheon) is always built first, and installed by `cmake --install`; the examples are then built
# against it. MODE selects the examples:
#   STANDARD_SINGLE_INPUT : examples/single/standard/*  one input at a time, StandardController
#   DIAGONAL_SINGLE_INPUT : examples/single/diagonal/*  one input at a time, DiagonalController
#   SINGLE_INPUTS         : both of the above
#   STANDARD_BATCH_INPUTS : examples/batch/standard/*   batches of inputs, StandardBatchController (multithreaded)
#                           (BATCH_INPUTS is accepted as well)
#   TRAINING              : examples/training/*         encrypted training (ResNet20FineTune, ValidateTrainingPrimitives)
#   LIBRARY, ALL          : the library and every example
# FHEON_BUILD_EXAMPLES=OFF builds the library only, whatever MODE is.
set(MODE "ALL" CACHE STRING "What to build: ALL, STANDARD_SINGLE_INPUT, DIAGONAL_SINGLE_INPUT, SINGLE_INPUTS, STANDARD_BATCH_INPUTS, TRAINING or LIBRARY")
set_property(CACHE MODE PROPERTY STRINGS "ALL" "STANDARD_SINGLE_INPUT" "DIAGONAL_SINGLE_INPUT" "SINGLE_INPUTS" "STANDARD_BATCH_INPUTS" "TRAINING" "LIBRARY")

# Model of the examples, by the base name of the source (ResNet20 for ResNet20Optimized.cpp, ResNet20Pipeline.cpp, ...)
set(MODEL "ALL" CACHE STRING "Model of the examples: ALL, BasicMLP, LeNet5, ResNet20, ResNet34, VGG11 or VGG16")
set_property(CACHE MODEL PROPERTY STRINGS "ALL" "BasicMLP" "LeNet5" "ResNet20" "ResNet34" "VGG11" "VGG16")

# Default number of test images of the single-input examples (--test-size overrides it at run time)
set(TEST_SIZE "10" CACHE STRING "Default number of test images of the single-input examples")

# Security level of the CKKS contexts, compiled into the library (FHEON_SECURITY_LEVEL, fheon/core/HEController.h):
#   PERFORMANCE : the parameters FHEON was tuned with (ring dimension and slots of each model, sparse ternary secret).
#                 NOT a standard security level (HEStd_NotSet): use it for experiments only
#   128|192|256 : the HE security standard level (HEORG24_<n>, or HEStd_<n>_classic with OpenFHE 1.6.1 and older);
#                 OpenFHE picks the smallest ring dimension for the modulus chain of each model
set(SECURITY_LEVEL "PERFORMANCE" CACHE STRING "Security level: PERFORMANCE (not standard), 128, 192 or 256")
set_property(CACHE SECURITY_LEVEL PROPERTY STRINGS "PERFORMANCE" "128" "192" "256")

set(OPENFHE_PREFIX "" CACHE PATH "Install prefix of OpenFHE (empty: the default CMake search)")
set(FHEON_DATA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH
    "Default root of weights/, datasets/ and runtime/ for programs built against the installed package")

# Almost all of the run time is spent inside OpenFHE, so how OpenFHE was built (Release, OpenMP, WITH_NATIVEOPT)
# matters far more than these flags
option(FHEON_NATIVE "Compile FHEON for the CPU of the build machine (-march=native)" OFF)
option(FHEON_LTO "Link-time optimization of the library and the examples" OFF)
option(FHEON_WERROR "Treat compiler warnings as errors (keeps the -Werror of OpenFHE_CXX_FLAGS)" OFF)
option(BUILD_SHARED_LIBS "Build libfheon as a shared library" OFF)
option(FHEON_BUILD_EXAMPLES "Build the examples MODE selects (OFF: the library only)" ON)

if(MODE STREQUAL "BATCH_INPUTS")
    set(MODE "STANDARD_BATCH_INPUTS")
endif()
if(NOT MODE MATCHES "^(ALL|STANDARD_SINGLE_INPUT|DIAGONAL_SINGLE_INPUT|SINGLE_INPUTS|STANDARD_BATCH_INPUTS|TRAINING|LIBRARY)$")
    message(FATAL_ERROR "MODE must be ALL, STANDARD_SINGLE_INPUT, DIAGONAL_SINGLE_INPUT, SINGLE_INPUTS, "
                        "STANDARD_BATCH_INPUTS, TRAINING or LIBRARY (got ${MODE})")
endif()
if(NOT MODEL MATCHES "^(ALL|BasicMLP|LeNet5|ResNet20|ResNet34|VGG11|VGG16)$")
    message(FATAL_ERROR "MODEL must be ALL, BasicMLP, LeNet5, ResNet20, ResNet34, VGG11 or VGG16 (got ${MODEL})")
endif()

string(TOUPPER "${SECURITY_LEVEL}" _fheon_sec)
if(_fheon_sec MATCHES "^(PERFORMANCE|NOTSET|0)$")
    set(FHEON_SECURITY_BITS 0)
elseif(_fheon_sec MATCHES "^(128|192|256)$")
    set(FHEON_SECURITY_BITS ${_fheon_sec})
else()
    message(FATAL_ERROR "SECURITY_LEVEL must be PERFORMANCE, 128, 192 or 256 (got ${SECURITY_LEVEL})")
endif()

set(BUILD_STANDARD_SINGLE OFF)
set(BUILD_DIAGONAL_SINGLE OFF)
set(BUILD_STANDARD_BATCH OFF)
set(BUILD_TRAINING OFF)
if(MODE MATCHES "^(ALL|LIBRARY|STANDARD_SINGLE_INPUT|SINGLE_INPUTS)$")
    set(BUILD_STANDARD_SINGLE ON)
endif()
if(MODE MATCHES "^(ALL|LIBRARY|DIAGONAL_SINGLE_INPUT|SINGLE_INPUTS)$")
    set(BUILD_DIAGONAL_SINGLE ON)
endif()
if(MODE MATCHES "^(ALL|LIBRARY|STANDARD_BATCH_INPUTS)$")
    set(BUILD_STANDARD_BATCH ON)
endif()
if(MODE MATCHES "^(ALL|LIBRARY|TRAINING)$")
    set(BUILD_TRAINING ON)
endif()
if(NOT FHEON_BUILD_EXAMPLES)
    set(BUILD_STANDARD_SINGLE OFF)
    set(BUILD_DIAGONAL_SINGLE OFF)
    set(BUILD_STANDARD_BATCH OFF)
    set(BUILD_TRAINING OFF)
endif()

################################################################################
# OpenFHE
################################################################################

if(OPENFHE_PREFIX)
    find_package(OpenFHE CONFIG PATHS "${OPENFHE_PREFIX}" NO_DEFAULT_PATH)
else()
    find_package(OpenFHE CONFIG)
endif()
if(NOT OpenFHE_FOUND)
    message(FATAL_ERROR "OpenFHE not found: install it (https://github.com/openfheorg/openfhe-development) or give its "
                        "install prefix with -DOPENFHE_PREFIX=<path> (or CMAKE_PREFIX_PATH)")
endif()
if(OpenFHE_WITH_INTEL_HEXL)
    find_package(HEXL CONFIG REQUIRED)
endif()
find_package(Threads REQUIRED)

# The flags OpenFHE was built with (MATHBACKEND, -fopenmp, ...) come first; -Werror only with FHEON_WERROR
set(FHEON_OPENFHE_CXX_FLAGS "${OpenFHE_CXX_FLAGS}")
if(NOT FHEON_WERROR)
    string(REGEX REPLACE "(^| )-Werror( |$)" " " FHEON_OPENFHE_CXX_FLAGS "${FHEON_OPENFHE_CXX_FLAGS}")
endif()
set(CMAKE_CXX_FLAGS "${FHEON_OPENFHE_CXX_FLAGS} ${CMAKE_CXX_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${OpenFHE_EXE_LINKER_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}")

if(FHEON_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" FHEON_HAS_MARCH_NATIVE)
    check_cxx_compiler_flag("-mcpu=native" FHEON_HAS_MCPU_NATIVE)
    if(FHEON_HAS_MARCH_NATIVE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
    elseif(FHEON_HAS_MCPU_NATIVE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mcpu=native")
    else()
        message(STATUS "FHEON_NATIVE: the compiler supports neither -march=native nor -mcpu=native, ignored")
    endif()
endif()
if(FHEON_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT FHEON_HAS_IPO OUTPUT _fheon_ipo_output LANGUAGES CXX)
    if(FHEON_HAS_IPO)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    else()
        message(STATUS "FHEON_LTO: link-time optimization is not supported here, ignored")
    endif()
endif()

# HYBRID_TERNARY secrets and the HEORG24_* security levels came after OpenFHE 1.6.1: FHEON uses them when the OpenFHE
# headers declare them, else SPARSE_ENCAPSULATED and HEStd_*_classic (src/core/HEController.cpp)
set(FHEON_HAS_HYBRID_TERNARY OFF)
set(FHEON_HAS_HEORG24 OFF)
if(EXISTS "${OpenFHE_INCLUDE}/core/lattice/constants-lattice.h")
    file(STRINGS "${OpenFHE_INCLUDE}/core/lattice/constants-lattice.h" _fheon_match REGEX "^[ \t]*HYBRID_TERNARY[ \t]*=")
    if(_fheon_match)
        set(FHEON_HAS_HYBRID_TERNARY ON)
    endif()
endif()
if(EXISTS "${OpenFHE_INCLUDE}/core/lattice/stdlatticeparms.h")
    file(STRINGS "${OpenFHE_INCLUDE}/core/lattice/stdlatticeparms.h" _fheon_match REGEX "^[ \t]*HEORG24_128[ \t]*,")
    if(_fheon_match)
        set(FHEON_HAS_HEORG24 ON)
    endif()
endif()

# OpenFHE's package config gives variables, not targets: its usage requirements in one interface target
add_library(fheon_openfhe INTERFACE)
set(_fheon_openfhe_includes "")
foreach(_fheon_dir "" "/third-party/include" "/core" "/pke" "/binfhe")
    if(IS_DIRECTORY "${OpenFHE_INCLUDE}${_fheon_dir}")
        list(APPEND _fheon_openfhe_includes "${OpenFHE_INCLUDE}${_fheon_dir}")
    endif()
endforeach()
set(_fheon_openfhe_libs ${OpenFHE_SHARED_LIBRARIES})
if(NOT OpenFHE_WITH_INTEL_HEXL)
    # OpenFHE_SHARED_LIBRARIES can name HEXL::hexl although this OpenFHE was built without it
    list(REMOVE_ITEM _fheon_openfhe_libs HEXL::hexl)
endif()
target_include_directories(fheon_openfhe SYSTEM INTERFACE ${_fheon_openfhe_includes})
target_link_directories(fheon_openfhe INTERFACE ${OpenFHE_LIBDIR})
target_link_libraries(fheon_openfhe INTERFACE ${_fheon_openfhe_libs})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # DT_RPATH to the OpenFHE the programs were built with: another OpenFHE in LD_LIBRARY_PATH does not replace it
    target_link_options(fheon_openfhe INTERFACE "LINKER:--disable-new-dtags")
endif()
list(APPEND CMAKE_BUILD_RPATH "${OpenFHE_LIBDIR}")
list(APPEND CMAKE_INSTALL_RPATH "${OpenFHE_LIBDIR}")

################################################################################
# Library: libfheon (FHEON::fheon)
################################################################################

configure_file(templates/version.h.in "${CMAKE_CURRENT_BINARY_DIR}/include/fheon/version.h" @ONLY)

add_library(fheon
    src/core/HEController.cpp
    src/inference/ANNController.cpp
    src/inference/StandardController.cpp
    src/inference/DiagonalController.cpp
    src/inference/StandardBatchController.cpp
    src/training/TrainSupportController.cpp
    src/training/TrainForwardPassController.cpp
    src/training/TrainBackwardPassController.cpp
    src/training/TrainStandardForwardPassController.cpp
    src/training/TrainStandardBackwardPassController.cpp
)
add_library(FHEON::fheon ALIAS fheon)
set_target_properties(fheon PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
target_compile_features(fheon PUBLIC cxx_std_17)
target_include_directories(fheon PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
# the security level is compiled into the library: the consumers see the same value in HEController.h
target_compile_definitions(fheon PUBLIC FHEON_SECURITY_LEVEL=${FHEON_SECURITY_BITS})
target_compile_definitions(fheon PRIVATE
    $<$<BOOL:${FHEON_HAS_HYBRID_TERNARY}>:FHEON_HAS_HYBRID_TERNARY>
    $<$<BOOL:${FHEON_HAS_HEORG24}>:FHEON_HAS_HEORG24>
    FHEON_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
# OpenFHE: fheon_openfhe in this build; FHEONConfig.cmake rebuilds it from the OpenFHE package for the consumers
target_link_libraries(fheon PUBLIC $<BUILD_INTERFACE:fheon_openfhe> Threads::Threads)
# std::filesystem needs libstdc++fs with GCC older than 9.1
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.1)
    target_link_libraries(fheon PUBLIC stdc++fs)
endif()

################################################################################
# Examples (in-tree; examples/CMakeLists.txt builds the same programs against an installed FHEON)
################################################################################

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# fheon_example(<folder> <source> <default test size>): one program, filtered by MODEL
function(fheon_example folder source test_size)
    string(REPLACE ".cpp" "" name ${source})
    string(REGEX MATCH "^[A-Za-z]+[0-9]+" base ${name})
    if(name MATCHES "MLP")
        set(base "BasicMLP")
    endif()
    if(NOT MODEL STREQUAL "ALL" AND NOT MODEL STREQUAL base)
        return()
    endif()
    add_executable(${name} examples/${folder}/${source})
    target_link_libraries(${name} PRIVATE fheon)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples)
    target_compile_definitions(${name} PRIVATE DEFAULT_TEST_SIZE=${test_size} FHEON_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

if(BUILD_STANDARD_SINGLE)
    foreach(source BasicMLP.cpp LeNet5.cpp ResNet20Basic.cpp ResNet20DataPreprocessed.cpp ResNet20MultiChannels.cpp
                   ResNet20MultiChannelsAndSlots.cpp ResNet20Optimized.cpp ResNet34.cpp ResNet34Optimized.cpp
                   VGG11.cpp VGG11Optimized.cpp VGG16.cpp VGG16Optimized.cpp)
        fheon_example(single/standard ${source} ${TEST_SIZE})
    endforeach()
endif()
if(BUILD_DIAGONAL_SINGLE)
    foreach(source MLPDiagonal.cpp LeNet5Diagonal.cpp LeNet5KeyOptimizedDiagonal.cpp ResNet20Diagonal.cpp
                   ResNet20OptimizedDiagonal.cpp ResNet34Diagonal.cpp VGG11Diagonal.cpp VGG16Diagonal.cpp)
        fheon_example(single/diagonal ${source} ${TEST_SIZE})
    endforeach()
endif()
if(BUILD_STANDARD_BATCH)
    # LeNet5N16 evaluates one batch of 16 images, the pipelines any number of images (--test-size)
    foreach(entry LeNet5N16.cpp:16 LeNet5Pipeline.cpp:64 ResNet20Pipeline.cpp:256 ResNet34Pipeline.cpp:64
                  VGG11Pipeline.cpp:64 VGG16Pipeline.cpp:64)
        string(REPLACE ":" ";" entry ${entry})
        list(GET entry 0 source)
        list(GET entry 1 size)
        fheon_example(batch/standard ${source} ${size})
    endforeach()
endif()
if(BUILD_TRAINING AND MODEL MATCHES "^(ALL|ResNet20)$")
    foreach(name ResNet20FineTune ValidateTrainingPrimitives)
        add_executable(${name} examples/training/${name}.cpp)
        target_link_libraries(${name} PRIVATE fheon)
        target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples)
        target_compile_definitions(${name} PRIVATE DEFAULT_TEST_SIZE=16 FHEON_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    endforeach()
endif()

################################################################################
# Install: cmake --install <build>  (CMAKE_INSTALL_PREFIX, /usr/local by default)
################################################################################

set(FHEON_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/FHEON")
install(TARGETS fheon EXPORT FHEONTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/fheon DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.h")
install(FILES include/fheon.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/fheon/version.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/fheon)
install(FILES LICENSE README.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(EXPORT FHEONTargets NAMESPACE FHEON:: DESTINATION ${FHEON_INSTALL_CMAKEDIR})

set(FHEON_OPENFHE_DIR "${OpenFHE_DIR}")
set(FHEON_OPENFHE_VERSION "${BASE_OPENFHE_VERSION}")
configure_package_config_file(templates/FHEONConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/FHEONConfig.cmake"
    INSTALL_DESTINATION ${FHEON_INSTALL_CMAKEDIR})
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/FHEONConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/FHEONConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/FHEONConfigVersion.cmake"
        DESTINATION ${FHEON_INSTALL_CMAKEDIR})

# cmake --build <build> --target uninstall: removes the files of the last install
if(NOT TARGET uninstall)
    configure_file(templates/uninstall.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/uninstall.cmake" @ONLY)
    add_custom_target(uninstall COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_BINARY_DIR}/uninstall.cmake")
endif()

################################################################################
# Summary
################################################################################

string(TOUPPER "${CMAKE_BUILD_TYPE}" _fheon_build_type)
if(FHEON_SECURITY_BITS EQUAL 0)
    set(_fheon_security "PERFORMANCE (not a standard security level)")
else()
    set(_fheon_security "${FHEON_SECURITY_BITS}-bit")
endif()
message(STATUS "FHEON ${PROJECT_VERSION}")
if(FHEON_BUILD_EXAMPLES)
    message(STATUS "  Examples: mode ${MODE}, model ${MODEL}")
else()
    message(STATUS "  Examples: off (library only)")
endif()
message(STATUS "  Security level: ${_fheon_security}")
message(STATUS "  OpenFHE ${BASE_OPENFHE_VERSION} at ${OpenFHE_LIBDIR} (HYBRID_TERNARY: ${FHEON_HAS_HYBRID_TERNARY}, HEORG24: ${FHEON_HAS_HEORG24})")
message(STATUS "  C++ flags: ${CMAKE_CXX_FLAGS} (${CMAKE_BUILD_TYPE}: ${CMAKE_CXX_FLAGS_${_fheon_build_type}})")
message(STATUS "  Library: libfheon (${CMAKE_BINARY_DIR}/lib), installed to ${CMAKE_INSTALL_PREFIX} by cmake --install")
