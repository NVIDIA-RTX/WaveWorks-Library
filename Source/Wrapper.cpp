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

#include "WaveWorks.h"
#include "WaveWorksImpl.h"
#include "Version.h"

#include <array>

namespace WaveWorks
{

    static const std::array<SimulationType, 2> g_WaveWorksSupportedSimulations =
    {
        SimulationType::WIND_WAVES,
        SimulationType::LOCAL_WAVES,
    };

    static_assert(g_WaveWorksSupportedSimulations.size() == (uint32_t)SimulationType::MAX_NUM);
    static_assert(VERSION_MAJOR == WAVEWORKS_VERSION_MAJOR, "VERSION_MAJOR & WAVEWORKS_VERSION_MAJOR don't match!");
    static_assert(VERSION_MINOR == WAVEWORKS_VERSION_MINOR, "VERSION_MINOR & WAVEWORKS_VERSION_MINOR don't match!");
    static_assert(VERSION_BUILD == WAVEWORKS_VERSION_BUILD, "VERSION_BUILD & WAVEWORKS_VERSION_BUILD don't match!");

    static const LibraryDesc g_SimulationLibraryDesc =
    {
        { WAVEWORKS_VK_T_SHIFT, WAVEWORKS_VK_S_SHIFT, WAVEWORKS_VK_B_SHIFT, WAVEWORKS_VK_U_SHIFT }, // the shifts of the SPIR-V shader compilation
        g_WaveWorksSupportedSimulations.data(),
        (uint32_t)g_WaveWorksSupportedSimulations.size(),
        VERSION_MAJOR,
        VERSION_MINOR,
        VERSION_BUILD
    };

    WAVEWORKS_API const LibraryDesc& WAVEWORKS_CALL GetLibraryDesc()
    {
        return g_SimulationLibraryDesc;
    }

    WAVEWORKS_API Result WAVEWORKS_CALL CreateSimulationLibrary(const LibraryCreationDesc& libraryCreationDesc, SimulationLibrary*& simulationLibrary)
    {
        // A custom allocator sets both Allocate and Free
        const MemoryAllocatorInterface& memoryAllocatorInterface = libraryCreationDesc.memoryAllocatorInterface;
        if ((memoryAllocatorInterface.Allocate == nullptr) != (memoryAllocatorInterface.Free == nullptr))
            return Result::INVALID_ARGUMENT;

        LibraryCreationDesc modifiedLibraryCreationDesc = libraryCreationDesc;
        CheckAndSetDefaultAllocator(modifiedLibraryCreationDesc.memoryAllocatorInterface);

        StdAllocator<uint8_t> memoryAllocator(modifiedLibraryCreationDesc.memoryAllocatorInterface);

        WaveWorksImpl* implementation = nullptr;
        Result result = Result::FAILURE;
        try
        {
            implementation = Allocate<WaveWorksImpl>(memoryAllocator, memoryAllocator);
            result = implementation->Create(modifiedLibraryCreationDesc);
        }
        catch (const std::bad_alloc&)
        {
            result = Result::FAILURE;
        }

        if (result == Result::SUCCESS)
        {
            simulationLibrary = (SimulationLibrary*)implementation;
            return Result::SUCCESS;
        }

        Deallocate(memoryAllocator, implementation);
        return result;
    }

    WAVEWORKS_API const ImplementationDesc& WAVEWORKS_CALL GetImplementationDesc(const SimulationLibrary& simulationLibrary)
    {
        return ((WaveWorksImpl&)simulationLibrary).GetDesc();
    }

    WAVEWORKS_API const OutputDetails WAVEWORKS_CALL GetOutputDetails(const SimulationLibrary& simulationLibrary, SimulationDesc desc)
    {
        if (desc.type == SimulationType::WIND_WAVES)
            return ((const WaveWorksImpl&)simulationLibrary).GetOutputDetails_WindWaves((WindWavesSimulationQuality)desc.quality);
        else if (desc.type == SimulationType::LOCAL_WAVES)
            return ((const WaveWorksImpl&)simulationLibrary).GetOutputDetails_LocalWaves((LocalWavesSimulationQuality)desc.quality);
        else
            return {};
    }

    WAVEWORKS_API Result WAVEWORKS_CALL SetSimulationSettings(SimulationLibrary& simulationLibrary, SimulationType type, const void* settings)
    {
        return ((WaveWorksImpl&)simulationLibrary).SetSimulationSettings(type, settings);
    }

    WAVEWORKS_API Result WAVEWORKS_CALL GetGaussData(const SimulationLibrary& simulationLibrary, SimulationType type, PrecalculatedGaussData& gaussData)
    {
        if (type != SimulationType::WIND_WAVES)
            return Result::INVALID_ARGUMENT;

        try
        {
            return ((WaveWorksImpl&)simulationLibrary).GetGaussData_WindWaves(gaussData);
        }
        catch (const std::bad_alloc&)
        {
            return Result::FAILURE;
        }
    }

    WAVEWORKS_API Result WAVEWORKS_CALL GetSimulationDispatches(SimulationLibrary& simulationLibrary, const DispatchDesc*& dispatchDescs, uint32_t& dispatchDescNum)
    {
        return ((WaveWorksImpl&)simulationLibrary).GetComputeDispatches(dispatchDescs, dispatchDescNum);
    }

    WAVEWORKS_API void WAVEWORKS_CALL DestroySimulationLibrary(SimulationLibrary& simulationLibrary)
    {
        StdAllocator<uint8_t> memoryAllocator = ((WaveWorksImpl&)simulationLibrary).GetStdAllocator();
        Deallocate(memoryAllocator, (WaveWorksImpl*)&simulationLibrary);
    }

    WAVEWORKS_API Result WAVEWORKS_CALL GetCPUSimulationStages(SimulationLibrary& simulationLibrary, const CPUStageDesc*& stageDescs, uint32_t& stageDescNum)
    {
        // The first step generates the Gauss maps
        try
        {
            return ((WaveWorksImpl&)simulationLibrary).GetCPUSimulationStages(stageDescs, stageDescNum);
        }
        catch (const std::bad_alloc&)
        {
            stageDescs = nullptr;
            stageDescNum = 0;
            return Result::FAILURE;
        }
    }

    WAVEWORKS_API Result WAVEWORKS_CALL RunCPUSimulationTask(SimulationLibrary& simulationLibrary, uint32_t stageIndex, uint32_t taskIndex)
    {
        return ((WaveWorksImpl&)simulationLibrary).RunCPUSimulationTask(stageIndex, taskIndex);
    }

    WAVEWORKS_API Result WAVEWORKS_CALL GetSimulationUploads(SimulationLibrary& simulationLibrary, const UploadDesc*& uploadDescs, uint32_t& uploadDescNum)
    {
        return ((WaveWorksImpl&)simulationLibrary).GetSimulationUploads(uploadDescs, uploadDescNum);
    }

    WAVEWORKS_API Result WAVEWORKS_CALL QueryDisplacements(const SimulationLibrary& simulationLibrary, SimulationType type, const float2* positions, float4* results, uint32_t positionNum, uint32_t iterations)
    {
        return ((const WaveWorksImpl&)simulationLibrary).QueryDisplacements(type, positions, results, positionNum, iterations);
    }

    WAVEWORKS_API Result WAVEWORKS_CALL AddLocalWavesDisturbances(SimulationLibrary& simulationLibrary, const LocalWavesDisturbance* disturbances, uint32_t disturbanceNum)
    {
        return ((WaveWorksImpl&)simulationLibrary).AddLocalWavesDisturbances(disturbances, disturbanceNum);
    }

    WAVEWORKS_API Result WAVEWORKS_CALL ResetSimulation(SimulationLibrary& simulationLibrary, SimulationType type)
    {
        return ((WaveWorksImpl&)simulationLibrary).ResetSimulation(type);
    }
}