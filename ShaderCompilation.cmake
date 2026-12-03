message(STATUS "ShaderCompilation.cmake invoked")

# DXC on Windows does not like forward slashes
if (WIN32)
    string(REPLACE "/" "\\" WAVEWORKS_SHADER_INCLUDE_PATH "${WAVEWORKS_SHADER_INCLUDE_PATH}")
endif()

# Find DXC
if (WIN32)
    if (DEFINED CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION)
        set (WAVEWORKS_WINDOWS_SDK_VERSION ${CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION})
    elseif (DEFINED ENV{WindowsSDKLibVersion})
        string (REGEX REPLACE "\\\\$" "" WAVEWORKS_WINDOWS_SDK_VERSION "$ENV{WindowsSDKLibVersion}")
    else()
        message(FATAL_ERROR "WindowsSDK is not installed. (CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION is not defined; WindowsSDKLibVersion is '$ENV{WindowsSDKLibVersion}')")
    endif()

    get_filename_component(WAVEWORKS_WINDOWS_SDK_ROOT
        "[HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Windows Kits\\Installed Roots;KitsRoot10]" ABSOLUTE)

    # the DXC built for the host comes first: on ARM64, the x64 one runs emulated
    set(WAVEWORKS_WINDOWS_SDK_BIN_DIRS "${WAVEWORKS_WINDOWS_SDK_ROOT}/bin/${WAVEWORKS_WINDOWS_SDK_VERSION}/x64")
    if (CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "ARM64")
        list(INSERT WAVEWORKS_WINDOWS_SDK_BIN_DIRS 0 "${WAVEWORKS_WINDOWS_SDK_ROOT}/bin/${WAVEWORKS_WINDOWS_SDK_VERSION}/arm64")
    endif()

    # on Windows, DXC is part of WindowsSDK and there's also DXC in VulkanSDK which supports SPIR-V
    find_program(WAVEWORKS_DXC_PATH dxc PATHS ${WAVEWORKS_WINDOWS_SDK_BIN_DIRS} NO_DEFAULT_PATH)
    if (NOT WAVEWORKS_DXC_PATH)
        message(FATAL_ERROR "Can't find DXC in '${WAVEWORKS_WINDOWS_SDK_BIN_DIRS}'")
    endif()

    find_program(WAVEWORKS_DXC_SPIRV_PATH "$ENV{VULKAN_SDK}/Bin/dxc")
    if (NOT WAVEWORKS_DXC_SPIRV_PATH)
        message(FATAL_ERROR "Can't find VulkanSDK DXC. '$ENV{VULKAN_SDK}/Bin/dxc'")
    endif()
else()
    if (NOT WAVEWORKS_DXC_CUSTOM_PATH)
        # on Linux, VulkanSDK does not set VULKAN_SDK, but DXC can be called directly
        find_program(WAVEWORKS_DXC_SPIRV_PATH "dxc")
        if (NOT WAVEWORKS_DXC_SPIRV_PATH)
            message(FATAL_ERROR "Can't find DXC: VulkanSDK is not installed. Custom path can be specified using 'DXC_CUSTOM_PATH' parameter.")
        endif()
    else()
        find_program(WAVEWORKS_DXC_SPIRV_PATH "${WAVEWORKS_DXC_CUSTOM_PATH}")
        message("Using custom DXC path: '${WAVEWORKS_DXC_CUSTOM_PATH}'")
        if (NOT WAVEWORKS_DXC_SPIRV_PATH)
            message(FATAL_ERROR "Can't find DXC. (Custom path: '${WAVEWORKS_DXC_CUSTOM_PATH}')")
        endif()
    endif()
endif()

function(get_shader_profile_from_name FILE_NAME DXC_PROFILE)
    get_filename_component(EXTENSION ${FILE_NAME} EXT)
    if ("${EXTENSION}" STREQUAL ".cs.hlsl")
        set(DXC_PROFILE "cs_6_3" PARENT_SCOPE)
    endif()
endfunction()

macro(list_hlsl_headers WAVEWORKS_HLSL_FILES WAVEWORKS_HEADER_FILES)
    foreach(FILE_NAME ${WAVEWORKS_HLSL_FILES})
        set(DXC_PROFILE "")
        get_shader_profile_from_name(${FILE_NAME} DXC_PROFILE)
        if ("${DXC_PROFILE}" STREQUAL "")
            list(APPEND WAVEWORKS_HEADER_FILES ${FILE_NAME})
            set_source_files_properties(${FILE_NAME} PROPERTIES VS_TOOL_OVERRIDE "None")
        endif()
    endforeach() 
endmacro()

# The shifts are set in CMakeLists.txt
set (WAVEWORKS_DXC_VK_SHIFTS 
    -fvk-s-shift ${WAVEWORKS_VK_S_SHIFT} 0 -fvk-s-shift ${WAVEWORKS_VK_S_SHIFT} 1 -fvk-s-shift ${WAVEWORKS_VK_S_SHIFT} 2
    -fvk-t-shift ${WAVEWORKS_VK_T_SHIFT} 0 -fvk-t-shift ${WAVEWORKS_VK_T_SHIFT} 1 -fvk-t-shift ${WAVEWORKS_VK_T_SHIFT} 2
    -fvk-b-shift ${WAVEWORKS_VK_B_SHIFT} 0 -fvk-b-shift ${WAVEWORKS_VK_B_SHIFT} 1 -fvk-b-shift ${WAVEWORKS_VK_B_SHIFT} 2
    -fvk-u-shift ${WAVEWORKS_VK_U_SHIFT} 0 -fvk-u-shift ${WAVEWORKS_VK_U_SHIFT} 1 -fvk-u-shift ${WAVEWORKS_VK_U_SHIFT} 2)

macro(list_hlsl_shaders WAVEWORKS_HLSL_FILES WAVEWORKS_HEADER_FILES WAVEWORKS_SHADER_FILES)
    foreach(FILE_NAME ${WAVEWORKS_HLSL_FILES})
        message(STATUS "Found HLSL file: " ${FILE_NAME})
        get_filename_component(NAME_ONLY ${FILE_NAME} NAME)
        string(REGEX REPLACE "\\.[^.]*$" "" NAME_ONLY ${NAME_ONLY})
        string(REPLACE "." "_" BYTECODE_ARRAY_NAME "${NAME_ONLY}")
        set(DXC_PROFILE "")
        set(OUTPUT_PATH_DXIL "${WAVEWORKS_SHADER_OUTPUT_PATH}/${NAME_ONLY}.dxil")
        set(OUTPUT_PATH_SPIRV "${WAVEWORKS_SHADER_OUTPUT_PATH}/${NAME_ONLY}.spirv")
        get_shader_profile_from_name(${FILE_NAME} DXC_PROFILE)
        # add DXC compilation step (DXIL)
        if (NOT "${DXC_PROFILE}" STREQUAL "" AND NOT "${WAVEWORKS_DXC_PATH}" STREQUAL "")
            add_custom_command(
                    OUTPUT ${OUTPUT_PATH_DXIL} ${OUTPUT_PATH_DXIL}.h
                    COMMAND ${WAVEWORKS_DXC_PATH} -E main -T ${DXC_PROFILE} -I "${WAVEWORKS_SHADER_INCLUDE_PATH}" ${FILE_NAME}
                        -Vn g_${BYTECODE_ARRAY_NAME}_dxil -Fh ${OUTPUT_PATH_DXIL}.h -Fo ${OUTPUT_PATH_DXIL}
                    MAIN_DEPENDENCY ${FILE_NAME}
                    DEPENDS ${WAVEWORKS_HEADER_FILES}
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/Source/Shaders"
                    VERBATIM
            )
            list(APPEND WAVEWORKS_SHADER_FILES ${OUTPUT_PATH_DXIL} ${OUTPUT_PATH_DXIL}.h)
        endif()
        # add one more DXC compilation step (SPIR-V)
        # storage images get the 'Unknown' format to match any image view format (needs shaderStorageImageWriteWithoutFormat)
        if (NOT "${DXC_PROFILE}" STREQUAL "" AND NOT "${WAVEWORKS_DXC_SPIRV_PATH}" STREQUAL "")
            add_custom_command(
                    OUTPUT ${OUTPUT_PATH_SPIRV} ${OUTPUT_PATH_SPIRV}.h
                    COMMAND ${WAVEWORKS_DXC_SPIRV_PATH} -E main -DVULKAN=1 -T ${DXC_PROFILE} -I "${WAVEWORKS_SHADER_INCLUDE_PATH}"
                        ${FILE_NAME} -spirv -fspv-use-unknown-image-format -Vn g_${BYTECODE_ARRAY_NAME}_spirv -Fh ${OUTPUT_PATH_SPIRV}.h
                        -Fo ${OUTPUT_PATH_SPIRV} ${WAVEWORKS_DXC_VK_SHIFTS}
                    MAIN_DEPENDENCY ${FILE_NAME}
                    DEPENDS ${WAVEWORKS_HEADER_FILES}
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/Source/Shaders"
                    VERBATIM
            )
            list(APPEND WAVEWORKS_SHADER_FILES ${OUTPUT_PATH_SPIRV} ${OUTPUT_PATH_SPIRV}.h)
        endif()
    endforeach()
endmacro()