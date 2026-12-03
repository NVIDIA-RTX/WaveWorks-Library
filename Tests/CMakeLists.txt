# The checks of the API and of the CPU backend, which need no GPU: ctest runs them
foreach (TEST_NAME ApiTest CpuBackendTest)
    add_executable(WaveWorks_${TEST_NAME} ${TEST_NAME}.cpp TestRuntime.h)
    target_link_libraries(WaveWorks_${TEST_NAME} PRIVATE WaveWorks)
    set_target_properties(WaveWorks_${TEST_NAME} PROPERTIES FOLDER "WaveWorks/Tests")
    add_test(NAME WaveWorks.${TEST_NAME} COMMAND WaveWorks_${TEST_NAME})
endforeach()

# Prints what the API returns, to compare two builds on the same machine
add_executable(WaveWorks_ApiDump ApiDump.cpp)
target_link_libraries(WaveWorks_ApiDump PRIVATE WaveWorks)
set_target_properties(WaveWorks_ApiDump PROPERTIES FOLDER "WaveWorks/Tests")
if (MSVC)
    target_compile_definitions(WaveWorks_ApiDump PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# The executables load the shared library from their own folder
if (NOT WAVEWORKS_STATIC_LIBRARY)
    foreach (TARGET_NAME WaveWorks_ApiTest WaveWorks_CpuBackendTest WaveWorks_ApiDump)
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:WaveWorks> $<TARGET_FILE_DIR:${TARGET_NAME}>)
    endforeach()
endif()
