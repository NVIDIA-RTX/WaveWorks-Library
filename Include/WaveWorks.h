/*
Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
*/

/*
CREDITS:
    Developed by:
        API:
            Ivan Fedorov (NVIDIA) - interface
            Dmitry Zhdan (dzhdan@nvidia.com)

        Simulation:
            Tim Cheblokov (ttcheblokov@nvidia.com)

*/

#pragma once

#include <cstdint>
#include <cstddef>

#define WAVEWORKS_VERSION_MAJOR 2
#define WAVEWORKS_VERSION_MINOR 2
#define WAVEWORKS_VERSION_BUILD 0

#if defined(_MSC_VER)
    #define WAVEWORKS_CALL __fastcall
#elif !defined(__aarch64__) && !defined(__x86_64) && (defined(__GNUC__)  || defined (__clang__))
    #define WAVEWORKS_CALL __attribute__((fastcall))
#else
    #define WAVEWORKS_CALL 
#endif

// Defined by the WaveWorks CMake target. Without it, define WAVEWORKS_STATIC_LIBRARY to 1 when linking the static library
#ifndef WAVEWORKS_STATIC_LIBRARY
    #define WAVEWORKS_STATIC_LIBRARY 0
#endif

// C++ linkage keeps the namespace in the exported names, extern "C" would make them clash with other libraries,
// such as nrd::GetLibraryDesc in NRD
#ifndef WAVEWORKS_API
    #if defined(_WIN32) && !WAVEWORKS_STATIC_LIBRARY
        #define WAVEWORKS_API __declspec(dllimport)
    #else
        #define WAVEWORKS_API
    #endif
#endif

#include "WaveWorks_FloatTypes.h"
#include "WaveWorks_Descs.h"
#include "WaveWorks_Settings.h"

namespace WaveWorks
{
    WAVEWORKS_API const LibraryDesc&               WAVEWORKS_CALL GetLibraryDesc();
    WAVEWORKS_API Result                           WAVEWORKS_CALL CreateSimulationLibrary(const LibraryCreationDesc& creationDesc, SimulationLibrary*& simulationLibrary);
    // Pipelines, samplers, resource pools, constant buffer and descriptor set sizes to create once for the library.
    // The wind waves pipelines of the GPU backend use double precision: they need the shaderFloat64 device feature on Vulkan and
    // DoublePrecisionFloatShaderOps in D3D12_FEATURE_DATA_D3D12_OPTIONS on D3D12
    WAVEWORKS_API const ImplementationDesc&        WAVEWORKS_CALL GetImplementationDesc(const SimulationLibrary& simulationLibrary);
    WAVEWORKS_API Result                           WAVEWORKS_CALL SetSimulationSettings(SimulationLibrary& simulationLibrary, SimulationType type, const void* settings);
    WAVEWORKS_API const OutputDetails              WAVEWORKS_CALL GetOutputDetails(const SimulationLibrary& simulationLibrary, SimulationDesc desc);

    // The dispatches of the next simulation step, to record in order. The library owns the descriptions, their resources
    // and constant data: they stay valid until the next call or until the library is destroyed
    WAVEWORKS_API Result                           WAVEWORKS_CALL GetSimulationDispatches(SimulationLibrary& simulationLibrary, const DispatchDesc*& dispatchDescs, uint32_t& dispatchDescNum);
    WAVEWORKS_API void                             WAVEWORKS_CALL DestroySimulationLibrary(SimulationLibrary& simulationLibrary);

    // Simulations with the CPU backend, before the dispatches of each simulation step: the CPU work of the step, for the settings set last.
    // The stages run in order, a stage starting when all the tasks of the previous one have completed; the tasks of a stage can run on any
    // threads in any order. The library owns the descriptions: they stay valid until the next call or until the library is destroyed
    WAVEWORKS_API Result                           WAVEWORKS_CALL GetCPUSimulationStages(SimulationLibrary& simulationLibrary, const CPUStageDesc*& stageDescs, uint32_t& stageDescNum);

    // Runs a task of a stage from the last GetCPUSimulationStages call. Tasks can run concurrently with each other, but not with the
    // other functions of the library. A task needs up to 40 KB of stack
    WAVEWORKS_API Result                           WAVEWORKS_CALL RunCPUSimulationTask(SimulationLibrary& simulationLibrary, uint32_t stageIndex, uint32_t taskIndex);

    // Simulations with the CPU backend: the results of the CPU tasks, to copy into the pool textures before recording the dispatches of the
    // same step. Returns NOT_READY while tasks of the step haven't run. The library owns the data: it stays valid until the next
    // GetCPUSimulationStages call or until the library is destroyed
    WAVEWORKS_API Result                           WAVEWORKS_CALL GetSimulationUploads(SimulationLibrary& simulationLibrary, const UploadDesc*& uploadDescs, uint32_t& uploadDescNum);

    // Simulations with the CPU backend: reads the water surface at world space positions in meters on the CPU, from the results of the
    // last simulation step. The results are those of OUT_WIND_READBACK_RESULTS for readbackIterations = iterations, except that the CPU
    // interpolates the cascades exactly where GPU texture filtering rounds to 1/256 of a texel, a few millimeters at most. Returns NOT_READY
    // while tasks of the step haven't run. Queries can run concurrently with each other, but not with the CPU tasks or the other functions
    WAVEWORKS_API Result                           WAVEWORKS_CALL QueryDisplacements(const SimulationLibrary& simulationLibrary, SimulationType type, const float2* positions, float4* results, uint32_t positionNum, uint32_t iterations);

    // Wind waves simulation only: the Gaussian noise for the quality the library was created with, to upload once into the
    // IN_GAUSS_BUFFER_CASCADE0..3 buffers. The library owns the data, it stays valid until the next call or until the library is destroyed
    WAVEWORKS_API Result                           WAVEWORKS_CALL GetGaussData(const SimulationLibrary& simulationLibrary, SimulationType type, PrecalculatedGaussData& gaussData);

    // Local waves simulation only: adds disturbances to the water surface. Positions outside of the simulation domain are ignored,
    // the others are distributed bilinearly between the 4 nearest simulation grid cells. Disturbances accumulate over multiple calls;
    // each GetSimulationDispatches call applies up to 32768 grid cell updates and keeps the rest for the next calls. When 131072
    // updates are waiting, the call drops the disturbances that don't fit and returns FAILURE
    WAVEWORKS_API Result                           WAVEWORKS_CALL AddLocalWavesDisturbances(SimulationLibrary& simulationLibrary, const LocalWavesDisturbance* disturbances, uint32_t disturbanceNum);

    // Local waves simulation only: brings the water surface back to rest, takes effect in the next GetSimulationDispatches call
    WAVEWORKS_API Result                           WAVEWORKS_CALL ResetSimulation(SimulationLibrary& simulationLibrary, SimulationType type);
}
