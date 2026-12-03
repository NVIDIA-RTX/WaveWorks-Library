cmake_minimum_required(VERSION 3.16)

# WAVEWORKS_DXC_CUSTOM_PATH="custom/path/to/dxc"
# WAVEWORKS_SHADER_OUTPUT_PATH="custom/path/to/shaders"
# WAVEWORKS_PROJECT_FOLDER="WaveWorks"
option(WAVEWORKS_STATIC_LIBRARY "build static library instead of shared library" OFF)
option(WAVEWORKS_DISABLE_INTERPROCEDURAL_OPTIMIZATION "disable interprocedural optimization" OFF)
option(WAVEWORKS_DISABLE_SHADER_COMPILATION "disable compilation of shaders" OFF)
option(WAVEWORKS_USE_PRECOMPILED_SHADERS "use precompiled shaders" ON)
option(WAVEWORKS_CROSSCOMPILE_AARCH64 "cross compilation for aarch64" OFF)
option(WAVEWORKS_CROSSCOMPILE_X86_64 "cross compilation for x86_64" OFF)
option(WAVEWORKS_BUILD_TESTS "build the checks of the API and of the CPU backend, which ctest runs" OFF)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/Include/WaveWorks.h" ver_h)
string(REGEX MATCH "WAVEWORKS_VERSION_MAJOR ([0-9]*)" _ ${ver_h})
set(ver_major ${CMAKE_MATCH_1})
string(REGEX MATCH "WAVEWORKS_VERSION_MINOR ([0-9]*)" _ ${ver_h})
set(ver_minor ${CMAKE_MATCH_1})
string(REGEX MATCH "WAVEWORKS_VERSION_BUILD ([0-9]*)" _ ${ver_h})
set(ver_patch ${CMAKE_MATCH_1})

project(WaveWorks VERSION ${ver_major}.${ver_minor}.${ver_patch} LANGUAGES CXX)

message(STATUS "${PROJECT_NAME} version: ${ver_major}.${ver_minor}.${ver_patch}")

if (WAVEWORKS_CROSSCOMPILE_AARCH64)
    set(CMAKE_SYSTEM_PROCESSOR "aarch64")
    message(STATUS "CROSSCOMPILE_AARCH64 enabled.")
endif()
if (WAVEWORKS_CROSSCOMPILE_X86_64)
    set(CMAKE_SYSTEM_PROCESSOR "x86_64")
    message(STATUS "CROSSCOMPILE_X86_64 enabled.")
endif()

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_POSITION_INDEPENDENT_BINARIES ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if (NOT WAVEWORKS_DISABLE_INTERPROCEDURAL_OPTIMIZATION)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT WAVEWORKS_IPO_SUPPORTED LANGUAGES CXX)
    if (WAVEWORKS_IPO_SUPPORTED)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ON)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ON)
    endif()
endif()

if ("${WAVEWORKS_SHADER_OUTPUT_PATH}" STREQUAL "")
    set(WAVEWORKS_SHADER_OUTPUT_PATH "${PROJECT_BINARY_DIR}/Shaders")
endif()

# The Vulkan binding offsets of the textures, samplers, constant buffers and storage resources: the SPIR-V shaders are compiled
# with them, and GetLibraryDesc reports them
set(WAVEWORKS_VK_T_SHIFT 0)
set(WAVEWORKS_VK_S_SHIFT 128)
set(WAVEWORKS_VK_B_SHIFT 256)
set(WAVEWORKS_VK_U_SHIFT 384)

if (NOT WAVEWORKS_DISABLE_SHADER_COMPILATION)
    # include path for DXC (used in ShaderCompilation.cmake)
    set(WAVEWORKS_SHADER_INCLUDE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Source/Shaders")

    # list HLSL shaders and headers
    file(GLOB_RECURSE WAVEWORKS_HLSL_FILES CONFIGURE_DEPENDS "Source/Shaders/*.hlsl")

    include(ShaderCompilation.cmake)

    file(MAKE_DIRECTORY "${WAVEWORKS_SHADER_OUTPUT_PATH}")

    # define build rules for the shaders
    list_hlsl_headers("${WAVEWORKS_HLSL_FILES}" WAVEWORKS_HEADER_FILES)
    list_hlsl_shaders("${WAVEWORKS_HLSL_FILES}" "${WAVEWORKS_HEADER_FILES}" WAVEWORKS_SHADER_FILES)
    add_custom_target(WaveWorks_Shaders ALL DEPENDS ${WAVEWORKS_SHADER_FILES} SOURCES "${WAVEWORKS_HEADER_FILES}")
    set_target_properties(WaveWorks_Shaders PROPERTIES FOLDER "WaveWorks") 
endif()

if (${CMAKE_SOURCE_DIR} STREQUAL ${CMAKE_CURRENT_SOURCE_DIR})
    set(WAVEWORKS_IS_SUBMODULE OFF)
    message(STATUS "WAVEWORKS_IS_SUBMODULE = OFF")
else()
    set(WAVEWORKS_IS_SUBMODULE ON)
    message(STATUS "WAVEWORKS_IS_SUBMODULE = ON")
endif()

# list C/C++ files and add them to WAVEWORKS project
file(GLOB WAVEWORKS_SOURCE CONFIGURE_DEPENDS "Source/*.cpp" "Source/*.h" "Source/*.hpp")
source_group("Source" FILES ${WAVEWORKS_SOURCE})
file(GLOB WAVEWORKS_SOURCE_SIMULATIONS CONFIGURE_DEPENDS "Source/Simulations/*.cpp" "Source/Simulations/*.h" "Source/Simulations/*.hpp")
source_group("Simulations" FILES ${WAVEWORKS_SOURCE_SIMULATIONS})
file(GLOB WAVEWORKS_RESOURCE CONFIGURE_DEPENDS "Source/*.rc")
source_group("Source" FILES ${WAVEWORKS_RESOURCE})
file(GLOB WAVEWORKS_HEADERS CONFIGURE_DEPENDS "Include/*")
source_group("Include" FILES ${WAVEWORKS_HEADERS})

if (NOT WAVEWORKS_IS_SUBMODULE)
    set(WAVEWORKS_OUTPUT_BIN_PATH "${CMAKE_SOURCE_DIR}/_Build")
    message(STATUS "WAVEWORKS_OUTPUT_BIN_PATH = ${CMAKE_SOURCE_DIR}/_Build")
endif()

if ((CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64") OR (CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64"))
    set(WAVEWORKS_ARCHITECTURE_COMPILE_OPTIONS -msse4.1)
endif()

message(STATUS "WAVEWORKS_STATIC_LIBRARY = ${WAVEWORKS_STATIC_LIBRARY}")
if (WAVEWORKS_STATIC_LIBRARY)
    add_library(WaveWorks STATIC ${WAVEWORKS_SOURCE} ${WAVEWORKS_SOURCE_SIMULATIONS} ${WAVEWORKS_RESOURCE} ${WAVEWORKS_HEADERS})
else()
    add_library(WaveWorks SHARED ${WAVEWORKS_SOURCE} ${WAVEWORKS_SOURCE_SIMULATIONS} ${WAVEWORKS_RESOURCE} ${WAVEWORKS_HEADERS})
    if(WIN32)
        target_compile_definitions(WaveWorks PRIVATE "WAVEWORKS_API=__declspec(dllexport)")
    else()
        target_compile_definitions(WaveWorks PRIVATE "WAVEWORKS_API=__attribute__((visibility(\"default\")))")
    endif()
endif()
target_compile_definitions(WaveWorks PUBLIC WAVEWORKS_STATIC_LIBRARY=$<BOOL:${WAVEWORKS_STATIC_LIBRARY}>)
target_compile_definitions(WaveWorks PRIVATE WAVEWORKS_VK_T_SHIFT=${WAVEWORKS_VK_T_SHIFT} WAVEWORKS_VK_S_SHIFT=${WAVEWORKS_VK_S_SHIFT}
    WAVEWORKS_VK_B_SHIFT=${WAVEWORKS_VK_B_SHIFT} WAVEWORKS_VK_U_SHIFT=${WAVEWORKS_VK_U_SHIFT})

set_target_properties(WaveWorks PROPERTIES VERSION ${PROJECT_VERSION})
target_include_directories(WaveWorks PUBLIC "Include")
set_property(TARGET WaveWorks PROPERTY FOLDER "${WAVEWORKS_PROJECT_FOLDER}")
set_target_properties(WaveWorks PROPERTIES FOLDER "WaveWorks")

if (NOT WAVEWORKS_DISABLE_SHADER_COMPILATION)
    add_dependencies(WaveWorks WaveWorks_Shaders)
endif()

if (WAVEWORKS_USE_PRECOMPILED_SHADERS)
    target_compile_definitions(WaveWorks PRIVATE WAVEWORKS_USE_PRECOMPILED_SHADERS)
    target_include_directories(WaveWorks PRIVATE "${WAVEWORKS_SHADER_OUTPUT_PATH}")
endif()

if(WIN32)
    target_compile_definitions(WaveWorks PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS _UNICODE UNICODE)
else()
    # on non-Windows, VulkanSDK DXC does not produce signed DXIL
    target_compile_definitions(WaveWorks PRIVATE WAVEWORKS_ONLY_SPIRV_SHADERS_AVAILABLE=1)
endif()

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(WaveWorks PRIVATE ${WAVEWORKS_ARCHITECTURE_COMPILE_OPTIONS} -Wno-missing-braces)
elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    target_compile_options(WaveWorks PRIVATE ${WAVEWORKS_ARCHITECTURE_COMPILE_OPTIONS})
endif()

if (NOT "${WAVEWORKS_OUTPUT_BIN_PATH}" STREQUAL "")
    message(STATUS "WaveWorks output path: '${WAVEWORKS_OUTPUT_BIN_PATH}'")
    set_target_properties(WaveWorks PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${WAVEWORKS_OUTPUT_BIN_PATH}/$<CONFIG>")
    set_target_properties(WaveWorks PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${WAVEWORKS_OUTPUT_BIN_PATH}/$<CONFIG>")
    set_target_properties(WaveWorks PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${WAVEWORKS_OUTPUT_BIN_PATH}/$<CONFIG>")
endif()

if (WAVEWORKS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(Tests)
endif()
