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

#pragma once

#include "WaveWorks.h"
#include "Internal.h"

#define WAVEWORKS_CS_MAIN "main"

typedef WaveWorks::MemoryAllocatorInterface MemoryAllocatorInterface;
#include "StdAllocator.h"
#include "assert.h"
#include <atomic>
#include <string.h>

#if defined(_WIN32) || defined(_WIN64) || defined(__CYGWIN__)
    #define WAVEWORKS_ONLY_SPIRV_SHADERS_AVAILABLE 0
#else
    #define WAVEWORKS_ONLY_SPIRV_SHADERS_AVAILABLE 1
#endif    

#ifdef WAVEWORKS_USE_PRECOMPILED_SHADERS
    #if !WAVEWORKS_ONLY_SPIRV_SHADERS_AVAILABLE
        #define AddDispatch(shaderName, workgroupWidth, workgroupHeight, workgroupDepth, constantNum) \
            AddComputeDispatchDesc(workgroupWidth, workgroupHeight, workgroupDepth, constantNum, #shaderName ".cs", {g_##shaderName##_cs_dxil, GetCountOf(g_ ## shaderName ## _cs_dxil)}, {g_##shaderName##_cs_spirv, GetCountOf(g_ ## shaderName ## _cs_spirv)})
    #else
        #define AddDispatch(shaderName, workgroupWidth, workgroupHeight, workgroupDepth, constantNum) \
            AddComputeDispatchDesc(workgroupWidth, workgroupHeight, workgroupDepth, constantNum, #shaderName ".cs", {}, {g_##shaderName##_cs_spirv, GetCountOf(g_ ## shaderName ## _cs_spirv)})
    #endif
#else
    #define AddDispatch(shaderName, workgroupWidth, workgroupHeight, workgroupDepth, constantNum) \
        AddComputeDispatchDesc(workgroupWidth, workgroupHeight, workgroupDepth, constantNum, #shaderName ".cs", {}, {})
#endif

#define PushPass(passName) _PushPass(SIMULATION_NAME " - " passName)
#define PushPassNumbered(passName, number) _PushPassNumbered(SIMULATION_NAME " - " passName, number)

inline uint16_t DivideUp(uint16_t x, uint16_t y)
{ return (x + y - 1) / y; }

template <class T>
inline uint16_t AsUint(T x)
{ return (uint16_t)x; }

namespace WaveWorks
{
    constexpr uint32_t PERMANENT_POOL_START = 1000;
    constexpr uint32_t TRANSIENT_POOL_START = 2000;
    constexpr size_t CONSTANT_DATA_SIZE = 2 * 1024 * 1024;

    union Settings
    {
        WindWavesSimulationSettings windWavesSettings;
        LocalWavesSimulationSettings localWavesSettings;
    };

    struct SimulationData
    {
        SimulationDesc desc;
        Settings settings;
        size_t settingsSize;
    };

    struct LocalWavesCellDisturbance
    {
        uint32_t index; // index in the local waves simulation data buffer
        float verticalDisplacement;
        float velocityPotential;
    };

    struct WindWavesCPU;

    // Where the dispatches of a simulation are in the dispatch list of the library, recorded when they're registered
    struct WindWavesDispatchIndices
    {
        uint16_t updateOmega[kMaxNumCascades];
        uint16_t updateH0[kMaxNumCascades];
        uint16_t updateHtAndRows[kMaxNumCascades];
        uint16_t columnsAndDisplacements[kMaxNumCascades];
        uint16_t blurFoamAndGradients[kMaxNumCascades];
        uint16_t injectAndBlurFoam[kMaxNumCascades];
        uint16_t copyToTextureArrays;
        uint16_t generateMips[2][3]; // per pass, for the displacements, the gradients and the moments
        uint16_t calculateReadbacks;
    };

    struct LocalWavesDispatchIndices
    {
        uint16_t clear;
        uint16_t addDisturbances;
        uint16_t forwardFFTRows;
        uint16_t forwardFFTColumns;
        uint16_t evolve;
        uint16_t reverseFFTRows;
        uint16_t reverseFFTColumnsAndDisplacements;
        uint16_t blurFoamAndGradients;
        uint16_t injectAndBlurFoam;
        uint16_t calculateReadbacks;
        uint16_t generateMips[2][kMaxLocalWavesMipPassNum]; // for the displacements and the gradients, per pass
    };

    struct InternalDispatchDesc
    {
        const char* name;
        const Resource* resources; // concatenated resources for all "DescriptorRangeDesc" descriptions in ImplementationDesc::pipelines[ pipelineIndex ]
        uint32_t resourceNum;
        const uint8_t* constantBufferData;
        uint32_t constantBufferDataSize;
        uint16_t pipelineIndex;
        uint16_t workgroupWidth;
        uint16_t workgroupHeight;
        uint16_t workgroupDepth;
    };

    class WaveWorksImpl
    {
    public:
        // Wind waves simulation
        size_t AddSimulation_WindWaves(WindWavesSimulationQuality quality, SimulationBackend backend);
        void UpdateSimulation_WindWaves(const SimulationData& simulationData);
        void InitGaussData_WindWaves(const WindWavesDetailedSimulationParameters& detailedParams);
        Result GetGaussData_WindWaves(PrecalculatedGaussData& precalculatedGaussData);
        OutputDetails GetOutputDetails_WindWaves(WindWavesSimulationQuality quality) const;

        // Wind waves simulation, CPU backend
        bool CreateCPU_WindWaves(WindWavesSimulationQuality quality);
        void DestroyCPU_WindWaves();
        void AddCPUStages_WindWaves(const SimulationData& simulationData);
        void RunCPUTask_WindWaves(uint32_t stageKind, uint32_t taskIndex);
        void AddUploads_WindWaves();
        void QueryDisplacements_WindWaves(const float2* positions, float4* results, uint32_t positionNum, uint32_t iterations) const;

        // Local waves simulation
        size_t AddSimulation_LocalWaves(LocalWavesSimulationQuality quality);
        void UpdateSimulation_LocalWaves(const SimulationData& simulationData);
        OutputDetails GetOutputDetails_LocalWaves(LocalWavesSimulationQuality quality) const;

    public:
        inline WaveWorksImpl(const StdAllocator<uint8_t>& stdAllocator) :
            m_StdAllocator(stdAllocator),
            m_SimulationData(GetStdAllocator()),
            m_PermanentPool(GetStdAllocator()),
            m_TransientPool(GetStdAllocator()),
            m_Resources(GetStdAllocator()),
            m_DescriptorRanges(GetStdAllocator()),
            m_Pipelines(GetStdAllocator()),
            m_Dispatches(GetStdAllocator()),
            m_ActiveDispatches(GetStdAllocator()),
            m_CPUStages(GetStdAllocator()),
            m_CPUStageKinds(GetStdAllocator()),
            m_Uploads(GetStdAllocator()),
            m_GaussMaps(GetStdAllocator()),
            m_LocalWavesDisturbances(GetStdAllocator())
        {
            // Allocations happen in Create, where a failure can be reported
        }

        ~WaveWorksImpl()
        {
            DestroyCPU_WindWaves();
            m_StdAllocator.deallocate(m_ConstantData, 0);
        }

        inline const ImplementationDesc& GetDesc() const
        {
            return m_Desc;
        }

        inline StdAllocator<uint8_t>& GetStdAllocator()
        {
            return m_StdAllocator;
        }

        Result Create(const LibraryCreationDesc& libraryCreationDesc);
        Result GetComputeDispatches(const DispatchDesc*& dispatchDescs, uint32_t& dispatchDescNum);
        Result SetSimulationSettings(SimulationType type, const void* simulationSettings);
        Result AddLocalWavesDisturbances(const LocalWavesDisturbance* disturbances, uint32_t disturbanceNum);
        Result ResetSimulation(SimulationType type);
        Result GetCPUSimulationStages(const CPUStageDesc*& stageDescs, uint32_t& stageDescNum);
        Result RunCPUSimulationTask(uint32_t stageIndex, uint32_t taskIndex);
        Result GetSimulationUploads(const UploadDesc*& uploadDescs, uint32_t& uploadDescNum);
        Result QueryDisplacements(SimulationType type, const float2* positions, float4* results, uint32_t positionNum, uint32_t iterations) const;
        

    private:
        const SimulationData* FindSimulation(SimulationType type) const;
        void PrepareDesc();
        uint16_t AddComputeDispatchDesc(uint16_t workgroupWidth, uint16_t workgroupHeight, uint16_t workgroupDepth, uint32_t constantBufferDataSize, const char* shaderFileName, const ComputeShader& dxil, const ComputeShader& spirv);
        void PushResource(DescriptorType descriptorType, uint16_t index, uint16_t baseArraySlice = 0, uint16_t numArraySlices = 1, uint16_t baseMipLevel = 0, uint16_t numMipLevels = 1);

        // Available in methods
    private:
        inline const InternalDispatchDesc& GetDispatch(uint16_t dispatchIndex) const
        {
            return m_Dispatches[dispatchIndex];
        }

        // The constants are one of the constant buffer structs of Internal.h, the one the dispatch was registered with
        template<typename Constants>
        inline void PushDispatch(uint16_t dispatchIndex, uint32_t numGroupsX, uint32_t numGroupsY, uint32_t numGroupsZ, const Constants& constants)
        {
            const InternalDispatchDesc& internalDispatchDesc = GetDispatch(dispatchIndex);
            assert(sizeof(Constants) == internalDispatchDesc.constantBufferDataSize);

            // Copy data
            DispatchDesc dispatchDesc = {};
            dispatchDesc.name = internalDispatchDesc.name;
            dispatchDesc.resources = internalDispatchDesc.resources;
            dispatchDesc.resourceNum = internalDispatchDesc.resourceNum;
            dispatchDesc.pipelineIndex = internalDispatchDesc.pipelineIndex;

            // Update constant data
            if (m_ConstantDataOffset + sizeof(Constants) > CONSTANT_DATA_SIZE)
                m_ConstantDataOffset = 0;
            memcpy(m_ConstantData + m_ConstantDataOffset, &constants, sizeof(Constants));
            dispatchDesc.constantBufferData = m_ConstantData + m_ConstantDataOffset;
            dispatchDesc.constantBufferDataSize = sizeof(Constants);
            m_ConstantDataOffset += sizeof(Constants);

            // Set grid size
            dispatchDesc.numGroupsX = numGroupsX;
            dispatchDesc.numGroupsY = numGroupsY;
            dispatchDesc.numGroupsZ = numGroupsZ;

            // Store
            m_ActiveDispatches.push_back(dispatchDesc);
        }

        inline void _PushPass(const char* name)
        {
            m_PassName = name;
            m_ResourceOffset = m_Resources.size();
        }

        // The dispatches keep pointers to their pass names, so the numbered ones need storage of their own
        inline void _PushPassNumbered(const char* name, uint16_t number)
        {
            assert(m_NumberedPassNameNum < kMaxNumberedPasses);
            char* passName = m_NumberedPassNames[m_NumberedPassNameNum % kMaxNumberedPasses];
            m_NumberedPassNameNum++;
            snprintf(passName, kMaxPassNameLength, "%s for cascade %u", name, (uint32_t)number);
            m_PassName = passName;
            m_ResourceOffset = m_Resources.size();
        }

    private:
        StdAllocator<uint8_t> m_StdAllocator;
        Vector<SimulationData> m_SimulationData;
        Vector<ResourceDesc> m_PermanentPool;
        Vector<ResourceDesc> m_TransientPool;
        Vector<Resource> m_Resources;
        Vector<DescriptorRangeDesc> m_DescriptorRanges;
        Vector<PipelineDesc> m_Pipelines;
        Vector<InternalDispatchDesc> m_Dispatches;
        Vector<DispatchDesc> m_ActiveDispatches;
        ImplementationDesc m_Desc = {};
        const char* m_PassName = nullptr;
        uint8_t* m_ConstantData = nullptr;
        size_t m_ConstantDataOffset = 0;
        size_t m_ResourceOffset = 0;
        uint16_t m_TransientPoolOffset = 0;
        uint16_t m_PermanentPoolOffset = 0;
        bool m_EnableValidation = false;

        static constexpr uint32_t kMaxNumberedPasses = 32;
        static constexpr uint32_t kMaxPassNameLength = 128;
        char m_NumberedPassNames[kMaxNumberedPasses][kMaxPassNameLength] = {};
        uint32_t m_NumberedPassNameNum = 0;

        // CPU backend: the stages of the current simulation step, the kind of each stage for the simulation that runs it,
        // and the tasks completed out of all the tasks of the step
        Vector<CPUStageDesc> m_CPUStages;
        Vector<uint32_t> m_CPUStageKinds;
        Vector<UploadDesc> m_Uploads;
        std::atomic<uint32_t> m_CPUCompletedTaskNum{ 0 };
        uint32_t m_CPUTaskNum = 0;
        bool m_CPUStepStarted = false;

        // Wind waves simulation related internals: the Gauss maps of the cascades one after the other, generated once
        Vector<float2> m_GaussMaps;
        size_t m_GaussMapOffsets[4] = { 0, 0, 0, 0 };
        uint32_t m_GaussMapSize[4] = { 0,0,0,0 };
        bool m_OmegaInitialized = false; // needs (re)initialization when FFT resolution (simulation quality) or simulationPeriod changes
        bool m_H0Initialized = false;    // needs (re)initialization when FFT resolution (simulation quality) or simulationPeriod or any SpectrumSettings change
        uint16_t m_WindWavesDisplacementsIndexInPool[4] = { 0, 0, 0, 0 };
        WindWavesDispatchIndices m_WindWavesDispatches = {};
        WindWavesCPU* m_WindWavesCPU = nullptr; // CPU backend only

        // Local waves simulation related internals
        LocalWavesDispatchIndices m_LocalWavesDispatches = {};
        Vector<LocalWavesCellDisturbance> m_LocalWavesDisturbances; // accumulated until the next GetComputeDispatches call
        bool m_LocalWavesNeedsClear = true; // the simulation state persists between frames and must start from rest
    };
}
