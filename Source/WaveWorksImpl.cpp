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

#include "WaveWorksImpl.h"

#include <array>
#include <cmath>
#include <cstring>
#include <utility>

namespace WaveWorks
{

    static const std::array<StaticSamplerDesc, (size_t)Sampler::MAX_NUM> g_StaticSamplers =
    { {
        {Sampler::LINEAR_WRAP, 0},
        {Sampler::LINEAR_CLAMP, 1},
    } };

    // Checks done with and without validation, for what would spoil the state kept between steps

    // A negative or non-finite time step counts as no time passing
    static float SanitizeTimeStep(double timeStep)
    {
        const float time = (float)timeStep;

        return std::isfinite(time) && time > 0.0f ? time : 0.0f;
    }

    static bool IsValidDomainSize(float size)
    {
        return std::isfinite(size) && size > 0.0f;
    }

    // Validation of the settings and disturbances, when the library is created with enableValidation

    static bool IsValid(const SpectrumSettings& s, bool presetsReplaceSettings)
    {
        // With the Beaufort scale, the fetch, the spectrum peaking and the amplitude come from presets
        const bool presetSettingsValid = presetsReplaceSettings ||
            (std::isfinite(s.windDistance) && s.windDistance > 0.0f && std::isfinite(s.spectrumPeaking) && s.spectrumPeaking > 0.0f &&
             std::isfinite(s.amplitudeMultiplier) && s.amplitudeMultiplier >= 0.0f);

        return presetSettingsValid &&
            std::isfinite(s.windDirection.x) && std::isfinite(s.windDirection.y) && (s.windDirection.x != 0.0f || s.windDirection.y != 0.0f) &&
            std::isfinite(s.windSpeed) && s.windSpeed >= 0.0f &&
            s.windDependency >= 0.0f && s.windDependency <= 1.0f &&
            std::isfinite(s.smallWavesCutoffLength) && s.smallWavesCutoffLength >= 0.0f &&
            s.smallWavesCutoffPower >= 0.0f && s.smallWavesCutoffPower <= 1.0f;
    }

    static bool IsValid(const FoamSimulationSettings& s)
    {
        return s.foamWhitecapsThreshold >= 0.0f && s.foamWhitecapsThreshold <= 1.0f &&
            s.foamGenerationThreshold >= 0.0f && s.foamGenerationThreshold <= 1.0f &&
            std::isfinite(s.foamGenerationRate) && s.foamGenerationRate >= 0.0f &&
            std::isfinite(s.foamSpreadSpeed) && s.foamSpreadSpeed >= 0.0f &&
            s.foamRetentionPerSecond >= 0.0f && s.foamRetentionPerSecond <= 1.0f;
    }

    static bool IsValid(const WindWavesSimulationSettings& s)
    {
        // The Beaufort scale presets also replace the foam settings and the lateral multiplier
        return std::isfinite(s.globalTime) && std::isfinite(s.elapsedTime) &&
            IsValid(s.baseSpectrumSettings, s.useBeaufortScale) && IsValid(s.swellSpectrumSettings, false) &&
            (s.useBeaufortScale || (IsValid(s.foamSettings) && std::isfinite(s.lateralMultiplier) && s.lateralMultiplier >= 0.0f)) &&
            std::isfinite(s.uvWarpingAmplitude) && std::isfinite(s.uvWarpingFrequency) &&
            (uint32_t)s.simulationQuality < (uint32_t)WindWavesSimulationQuality::MAX_NUM &&
            std::isfinite(s.simulationPeriod) && s.simulationPeriod > 0.0f;
    }

    static bool IsValid(const LocalWavesSimulationSettings& s)
    {
        return std::isfinite(s.deltaTime) &&
            (uint32_t)s.simulationQuality < (uint32_t)LocalWavesSimulationQuality::MAX_NUM &&
            std::isfinite(s.simulationDomainCenter.x) && std::isfinite(s.simulationDomainCenter.y) &&
            IsValidDomainSize(s.simulationDomainWorldspaceSize) &&
            IsValid(s.foamSettings) &&
            std::isfinite(s.amplitudeMultiplier) && std::isfinite(s.lateralMultiplier);
    }

    static bool IsValid(const LocalWavesDisturbance& d)
    {
        return std::isfinite(d.position.x) && std::isfinite(d.position.y) && std::isfinite(d.verticalDisplacement) && std::isfinite(d.velocityPotential);
    }

    Result WaveWorksImpl::Create(const LibraryCreationDesc& libraryCreationDesc)
    {
        const LibraryDesc& libraryDesc = GetLibraryDesc();

        m_EnableValidation = libraryCreationDesc.enableValidation;

        if (libraryCreationDesc.requestedSimulationsNum > 0 && !libraryCreationDesc.requestedSimulations)
            return Result::INVALID_ARGUMENT;

        m_ConstantData = m_StdAllocator.allocate(CONSTANT_DATA_SIZE);

        for (uint32_t i = 0; i < libraryCreationDesc.requestedSimulationsNum; i++)
        {
            const SimulationDesc& simulationDesc = libraryCreationDesc.requestedSimulations[i];

            // Simulations are addressed by type, and simulations of the same type would share state
            if (FindSimulation(simulationDesc.type))
                return Result::INVALID_ARGUMENT;

            // Only the wind waves simulation has a CPU backend
            if ((uint32_t)simulationDesc.backend >= (uint32_t)SimulationBackend::MAX_NUM ||
                (simulationDesc.backend == SimulationBackend::CPU && simulationDesc.type != SimulationType::WIND_WAVES))
                return Result::INVALID_ARGUMENT;

            uint32_t j = 0;
            for (; j < libraryDesc.supportedSimulationTypesNum; j++)
            {
                if (simulationDesc.type == libraryDesc.supportedSimulationTypes[j])
                    break;
            }
            if (j == libraryDesc.supportedSimulationTypesNum)
                return Result::INVALID_ARGUMENT;

            m_PermanentPoolOffset = (uint16_t)m_PermanentPool.size();
            m_TransientPoolOffset = (uint16_t)m_TransientPool.size();

            SimulationData simulationData = {};
            simulationData.desc = simulationDesc;

            // The settings start with the quality the resources are created for, so that only a real change reports NEED_REALLOCATION
            if (simulationDesc.type == SimulationType::WIND_WAVES)
            {
                if (simulationDesc.quality >= (uint32_t)WindWavesSimulationQuality::MAX_NUM)
                    return Result::INVALID_ARGUMENT;

                simulationData.settings.windWavesSettings.simulationQuality = (WindWavesSimulationQuality)simulationDesc.quality;
                simulationData.settingsSize = AddSimulation_WindWaves((WindWavesSimulationQuality)simulationDesc.quality, simulationDesc.backend);

                if (simulationDesc.backend == SimulationBackend::CPU && !CreateCPU_WindWaves((WindWavesSimulationQuality)simulationDesc.quality))
                    return Result::FAILURE;
            }
            else if (simulationDesc.type == SimulationType::LOCAL_WAVES)
            {
                if (simulationDesc.quality >= (uint32_t)LocalWavesSimulationQuality::MAX_NUM)
                    return Result::INVALID_ARGUMENT;

                simulationData.settings.localWavesSettings.simulationQuality = (LocalWavesSimulationQuality)simulationDesc.quality;
                simulationData.settingsSize = AddSimulation_LocalWaves((LocalWavesSimulationQuality)simulationDesc.quality);
            }
            else
                return Result::INVALID_ARGUMENT;

            m_SimulationData.push_back(simulationData);
        }

        // The functions called in every simulation step don't allocate: what they fill is reserved here. A step records every
        // dispatch at most once, except for the disturbance dispatches of the local waves
        m_ActiveDispatches.reserve(m_Dispatches.size() + kMaxLocalWavesDisturbanceDispatchesPerFrame);
        m_CPUStages.reserve(kMaxCPUStageNum);
        m_CPUStageKinds.reserve(kMaxCPUStageNum);
        m_Uploads.reserve(kMaxNumCascades);
        if (FindSimulation(SimulationType::LOCAL_WAVES))
            m_LocalWavesDisturbances.reserve(kMaxLocalWavesQueuedDisturbances);

        PrepareDesc();

        return Result::SUCCESS;
    }

    Result WaveWorksImpl::GetComputeDispatches(const DispatchDesc*& dispatchDescs, uint32_t& dispatchDescNum)
    {
        m_ActiveDispatches.clear();

        for (const SimulationData& simulationData : m_SimulationData)
        {
            if (simulationData.desc.type == SimulationType::WIND_WAVES)
                UpdateSimulation_WindWaves(simulationData);
            else if (simulationData.desc.type == SimulationType::LOCAL_WAVES)
                UpdateSimulation_LocalWaves(simulationData);
        }

        dispatchDescs = m_ActiveDispatches.data();
        dispatchDescNum = (uint32_t)m_ActiveDispatches.size();

        return Result::SUCCESS;
    }

    Result WaveWorksImpl::SetSimulationSettings(SimulationType simulationType, const void* simulationSettings)
    {
        if (!simulationSettings)
            return Result::INVALID_ARGUMENT;

        for (SimulationData& simulationData : m_SimulationData)
        {
            if (simulationData.desc.type == simulationType)
            {
                // Handling change in wind waves simulation settings and calculating need to reallocate and / or recalculate spectrum data
                if (simulationType == SimulationType::WIND_WAVES)
                {
                    Result result = Result::SUCCESS;

                    const WindWavesSimulationSettings* settings = (const WindWavesSimulationSettings*)simulationSettings;
                    if (m_EnableValidation && !IsValid(*settings))
                        return Result::INVALID_ARGUMENT;

                    if (simulationData.settings.windWavesSettings.simulationQuality != settings->simulationQuality)
                    {
                        result = Result::NEED_REALLOCATION;
                        m_OmegaInitialized = false;
                        m_H0Initialized = false;
                    }

                    if (simulationData.settings.windWavesSettings.simulationPeriod != settings->simulationPeriod)
                    {
                        m_OmegaInitialized = false;
                        m_H0Initialized = false;
                    }

                    // Comparing the bits catches every field, and a NaN doesn't regenerate H0 on every call
                    static_assert(sizeof(SpectrumSettings) == 9 * sizeof(float), "comparing SpectrumSettings with memcmp needs it without padding");
                    const WindWavesSimulationSettings& current = simulationData.settings.windWavesSettings;
                    if (current.useBeaufortScale != settings->useBeaufortScale ||
                        memcmp(&current.baseSpectrumSettings, &settings->baseSpectrumSettings, sizeof(SpectrumSettings)) != 0 ||
                        memcmp(&current.swellSpectrumSettings, &settings->swellSpectrumSettings, sizeof(SpectrumSettings)) != 0)
                    {
                        m_H0Initialized = false;
                    }
                    memcpy(&simulationData.settings, simulationSettings, simulationData.settingsSize);
                    return result;
                }
                else if (simulationType == SimulationType::LOCAL_WAVES)
                {
                    Result result = Result::SUCCESS;

                    const LocalWavesSimulationSettings* settings = (const LocalWavesSimulationSettings*)simulationSettings;
                    if (m_EnableValidation && !IsValid(*settings))
                        return Result::INVALID_ARGUMENT;

                    if (simulationData.settings.localWavesSettings.simulationQuality != settings->simulationQuality)
                    {
                        result = Result::NEED_REALLOCATION;
                        m_LocalWavesNeedsClear = true;
                        m_LocalWavesDisturbances.clear();
                    }

                    memcpy(&simulationData.settings, simulationSettings, simulationData.settingsSize);
                    return result;
                }
                else
                {
                    memcpy(&simulationData.settings, simulationSettings, simulationData.settingsSize);
                    return Result::SUCCESS;
                }

            }
        }

        return Result::INVALID_ARGUMENT;
    }

    const SimulationData* WaveWorksImpl::FindSimulation(SimulationType type) const
    {
        for (const SimulationData& simulationData : m_SimulationData)
        {
            if (simulationData.desc.type == type)
                return &simulationData;
        }

        return nullptr;
    }

    Result WaveWorksImpl::AddLocalWavesDisturbances(const LocalWavesDisturbance* disturbances, uint32_t disturbanceNum)
    {
        const SimulationData* simulationData = FindSimulation(SimulationType::LOCAL_WAVES);
        if (!simulationData || (disturbanceNum > 0 && !disturbances))
            return Result::INVALID_ARGUMENT;

        if (m_EnableValidation)
        {
            for (uint32_t i = 0; i < disturbanceNum; i++)
            {
                if (!IsValid(disturbances[i]))
                    return Result::INVALID_ARGUMENT;
            }
        }

        const LocalWavesSimulationSettings& settings = simulationData->settings.localWavesSettings;
        const int32_t gridSize = (int32_t)ToInt((LocalWavesSimulationQuality)simulationData->desc.quality);
        const float domainSize = settings.simulationDomainWorldspaceSize;

        // Without a valid domain size the water stays as it is
        if (!IsValidDomainSize(domainSize))
            return Result::SUCCESS;

        for (uint32_t i = 0; i < disturbanceNum; i++)
        {
            const LocalWavesDisturbance& disturbance = disturbances[i];

            // A disturbance that adds nothing must not count as one: steps without disturbances and time leave the water as it is
            if (disturbance.verticalDisplacement == 0.0f && disturbance.velocityPotential == 0.0f)
                continue;

            // A non-finite value would spread over the whole domain through the FFT and stay there
            if (!std::isfinite(disturbance.verticalDisplacement) || !std::isfinite(disturbance.velocityPotential))
                continue;

            // Position in texels of the output textures, texel centers at integer coordinates
            const float x = ((disturbance.position.x - settings.simulationDomainCenter.x) / domainSize + 0.5f) * gridSize - 0.5f;
            const float y = ((disturbance.position.y - settings.simulationDomainCenter.y) / domainSize + 0.5f) * gridSize - 0.5f;

            // Disturbances that touch no grid cell, including non-finite positions, are skipped before the conversion to integers
            if (!(x > -1.0f && y > -1.0f && x < (float)gridSize && y < (float)gridSize))
                continue;

            // A disturbance updates up to 4 grid cells
            if (m_LocalWavesDisturbances.size() + 4 > kMaxLocalWavesQueuedDisturbances)
                return Result::FAILURE;

            const int32_t x0 = (int32_t)floorf(x);
            const int32_t y0 = (int32_t)floorf(y);
            const float fx = x - (float)x0;
            const float fy = y - (float)y0;

            const float weights[4] = { (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy };
            for (uint32_t corner = 0; corner < 4; corner++)
            {
                const int32_t cx = x0 + (int32_t)(corner & 1);
                const int32_t cy = y0 + (int32_t)(corner >> 1);
                if (weights[corner] <= 0.0f || cx < 0 || cy < 0 || cx >= gridSize || cy >= gridSize)
                    continue;

                // The simulation data buffer is transposed relative to the output textures
                LocalWavesCellDisturbance cellDisturbance;
                cellDisturbance.index = (uint32_t)(cx * gridSize + cy);
                cellDisturbance.verticalDisplacement = weights[corner] * disturbance.verticalDisplacement;
                cellDisturbance.velocityPotential = weights[corner] * disturbance.velocityPotential;
                m_LocalWavesDisturbances.push_back(cellDisturbance);
            }
        }

        return Result::SUCCESS;
    }

    Result WaveWorksImpl::ResetSimulation(SimulationType type)
    {
        if (type != SimulationType::LOCAL_WAVES || !FindSimulation(type))
            return Result::INVALID_ARGUMENT;

        m_LocalWavesNeedsClear = true;
        m_LocalWavesDisturbances.clear();
        return Result::SUCCESS;
    }

    Result WaveWorksImpl::GetCPUSimulationStages(const CPUStageDesc*& stageDescs, uint32_t& stageDescNum)
    {
        m_CPUStages.clear();
        m_CPUStageKinds.clear();

        for (const SimulationData& simulationData : m_SimulationData)
        {
            if (simulationData.desc.backend == SimulationBackend::CPU && simulationData.desc.type == SimulationType::WIND_WAVES)
                AddCPUStages_WindWaves(simulationData);
        }

        m_CPUTaskNum = 0;
        for (const CPUStageDesc& stageDesc : m_CPUStages)
            m_CPUTaskNum += stageDesc.taskNum;
        m_CPUCompletedTaskNum.store(0, std::memory_order_relaxed);
        m_CPUStepStarted = true;

        stageDescs = m_CPUStages.data();
        stageDescNum = (uint32_t)m_CPUStages.size();

        return Result::SUCCESS;
    }

    Result WaveWorksImpl::RunCPUSimulationTask(uint32_t stageIndex, uint32_t taskIndex)
    {
        if (stageIndex >= m_CPUStages.size() || taskIndex >= m_CPUStages[stageIndex].taskNum)
            return Result::INVALID_ARGUMENT;

        // Only the wind waves simulation has CPU stages for now
        RunCPUTask_WindWaves(m_CPUStageKinds[stageIndex], taskIndex);

        // Publishes the results of the task to the thread that checks the count in GetSimulationUploads
        m_CPUCompletedTaskNum.fetch_add(1, std::memory_order_release);

        return Result::SUCCESS;
    }

    Result WaveWorksImpl::GetSimulationUploads(const UploadDesc*& uploadDescs, uint32_t& uploadDescNum)
    {
        uploadDescs = nullptr;
        uploadDescNum = 0;

        if (!m_CPUStepStarted || m_CPUCompletedTaskNum.load(std::memory_order_acquire) != m_CPUTaskNum)
            return Result::NOT_READY;

        m_Uploads.clear();
        for (const SimulationData& simulationData : m_SimulationData)
        {
            if (simulationData.desc.backend == SimulationBackend::CPU && simulationData.desc.type == SimulationType::WIND_WAVES)
                AddUploads_WindWaves();
        }

        uploadDescs = m_Uploads.data();
        uploadDescNum = (uint32_t)m_Uploads.size();

        return Result::SUCCESS;
    }

    Result WaveWorksImpl::QueryDisplacements(SimulationType type, const float2* positions, float4* results, uint32_t positionNum, uint32_t iterations) const
    {
        const SimulationData* simulationData = FindSimulation(type);
        if (!simulationData || simulationData->desc.backend != SimulationBackend::CPU || (positionNum > 0 && (!positions || !results)))
            return Result::INVALID_ARGUMENT;

        if (m_EnableValidation)
        {
            for (uint32_t i = 0; i < positionNum; i++)
            {
                if (!std::isfinite(positions[i].x) || !std::isfinite(positions[i].y))
                    return Result::INVALID_ARGUMENT;
            }
        }

        // The displacements are complete once all the tasks of the step have run
        if (!m_CPUStepStarted || m_CPUCompletedTaskNum.load(std::memory_order_acquire) != m_CPUTaskNum)
            return Result::NOT_READY;

        // Only the wind waves simulation has a CPU backend for now
        QueryDisplacements_WindWaves(positions, results, positionNum, iterations);

        return Result::SUCCESS;
    }

    void WaveWorksImpl::PrepareDesc()
    {
        m_Desc.pipelines = m_Pipelines.data();
        m_Desc.pipelineNum = (uint32_t)m_Pipelines.size();

        m_Desc.staticSamplers = g_StaticSamplers.data();
        m_Desc.staticSamplerNum = (uint32_t)g_StaticSamplers.size();

        m_Desc.permanentPool = m_PermanentPool.data();
        m_Desc.permanentPoolSize = (uint32_t)m_PermanentPool.size();

        m_Desc.transientPool = m_TransientPool.data();
        m_Desc.transientPoolSize = (uint32_t)m_TransientPool.size();

        m_Desc.descriptorSetDesc.textureNum = 0;
        m_Desc.descriptorSetDesc.storageTextureNum = 0;
        m_Desc.descriptorSetDesc.structuredBufferNum = 0;
        m_Desc.descriptorSetDesc.storageStructuredBufferNum = 0;
        m_Desc.constantBufferDesc.registerIndex = 0;
        m_Desc.constantBufferDesc.maxDataSize = 0;
        for (InternalDispatchDesc& dispatchDesc : m_Dispatches)
        {
            size_t textureOffset = (size_t)dispatchDesc.resources;
            dispatchDesc.resources = &m_Resources[textureOffset];

            for (uint32_t i = 0; i < dispatchDesc.resourceNum; i++)
            {
                switch (dispatchDesc.resources[i].stateNeeded)
                {
                case DescriptorType::TEXTURE: m_Desc.descriptorSetDesc.textureNum++; break;
                case DescriptorType::STORAGE_TEXTURE: m_Desc.descriptorSetDesc.storageTextureNum++; break;
                case DescriptorType::STRUCTURED_BUFFER: m_Desc.descriptorSetDesc.structuredBufferNum++; break;
                case DescriptorType::STORAGE_STRUCTURED_BUFFER: m_Desc.descriptorSetDesc.storageStructuredBufferNum++; break;
                default: break;
                }
            }

            m_Desc.descriptorSetDesc.setNum ++;
            m_Desc.descriptorSetDesc.constantBufferNum ++;

            m_Desc.constantBufferDesc.maxDataSize = std::max(dispatchDesc.constantBufferDataSize, m_Desc.constantBufferDesc.maxDataSize);
        }

        m_Desc.descriptorSetDesc.maxDescriptorRangeNumPerPipeline = 0;
        for (PipelineDesc& pipelineDesc : m_Pipelines)
        {
            size_t descriptorRangeOffset = (size_t)pipelineDesc.descriptorRanges;
            pipelineDesc.descriptorRanges = &m_DescriptorRanges[descriptorRangeOffset];

            m_Desc.descriptorSetDesc.maxDescriptorRangeNumPerPipeline = std::max(pipelineDesc.descriptorRangeNum, m_Desc.descriptorSetDesc.maxDescriptorRangeNumPerPipeline);
        }

        // Since now all std::vectors become "locked" (no reallocations)
    }

    uint16_t WaveWorksImpl::AddComputeDispatchDesc(uint16_t workgroupWidth, uint16_t workgroupHeight, uint16_t workgroupDepth, uint32_t constantBufferDataSize, const char* shaderFileName, const ComputeShader& dxil, const ComputeShader& spirv)
    {
        // Resource binding
        DescriptorRangeDesc descriptorRanges[4] =
        {
            { DescriptorType::TEXTURE, 0, 0 },
            { DescriptorType::STORAGE_TEXTURE, 0, 0 },
            { DescriptorType::STRUCTURED_BUFFER, 0, 0 },
            { DescriptorType::STORAGE_STRUCTURED_BUFFER, 0, 0 }
        };

        // The resources of a dispatch follow the order of its descriptor ranges. A stable insertion sort: a dispatch has few
        // resources, and std::stable_sort could allocate outside of the application's allocator
        for (size_t i = m_ResourceOffset + 1; i < m_Resources.size(); i++)
        {
            for (size_t j = i; j > m_ResourceOffset && m_Resources[j - 1].stateNeeded > m_Resources[j].stateNeeded; j--)
                std::swap(m_Resources[j - 1], m_Resources[j]);
        }

        for (size_t i = m_ResourceOffset; i < m_Resources.size(); i++)
        {
            const Resource& resource = m_Resources[i];
            descriptorRanges[(uint32_t)resource.stateNeeded].descriptorNum++;
        }

        // Textures and buffers share the t and u register spaces, textures are bound first: t0.., then buffers; u0.., then buffers
        descriptorRanges[(uint32_t)DescriptorType::STRUCTURED_BUFFER].baseRegisterIndex = descriptorRanges[(uint32_t)DescriptorType::TEXTURE].descriptorNum;
        descriptorRanges[(uint32_t)DescriptorType::STORAGE_STRUCTURED_BUFFER].baseRegisterIndex = descriptorRanges[(uint32_t)DescriptorType::STORAGE_TEXTURE].descriptorNum;

        const size_t rangeOffset = m_DescriptorRanges.size();

        for (size_t i = 0; i < 4; i++)
        {
            m_DescriptorRanges.push_back(descriptorRanges[i]);
        }

        // Pipeline
        PipelineDesc pipelineDesc = {};
        pipelineDesc.descriptorRangeNum = GetCountOf(descriptorRanges);
        pipelineDesc.descriptorRanges = (DescriptorRangeDesc*)rangeOffset;
        pipelineDesc.shaderFileName = shaderFileName;
        pipelineDesc.shaderEntryPointName = WAVEWORKS_CS_MAIN;
        pipelineDesc.computeShaderDXIL = dxil;
        pipelineDesc.computeShaderSPIRV = spirv;

        const uint32_t pipelineIndex = (uint32_t)m_Pipelines.size();
        m_Pipelines.push_back(pipelineDesc);

        InternalDispatchDesc computeDispatchDesc = {};
        computeDispatchDesc.pipelineIndex = (uint16_t)pipelineIndex;

        // Constants
        computeDispatchDesc.constantBufferDataSize = constantBufferDataSize;

        // Resources
        computeDispatchDesc.resourceNum = uint32_t(m_Resources.size() - m_ResourceOffset);
        computeDispatchDesc.resources = (Resource*)m_ResourceOffset;

        // Dispatch
        computeDispatchDesc.name = m_PassName;
        computeDispatchDesc.workgroupWidth = workgroupWidth;
        computeDispatchDesc.workgroupHeight = workgroupHeight;
        computeDispatchDesc.workgroupDepth = workgroupDepth;

        const uint16_t dispatchIndex = (uint16_t)m_Dispatches.size();
        m_Dispatches.push_back(computeDispatchDesc);

        return dispatchIndex;
    }


    void WaveWorksImpl::PushResource(DescriptorType descriptorType, uint16_t index, uint16_t baseArraySlice, uint16_t numArraySlices, uint16_t baseMipLevel, uint16_t numMipLevels)
    {
        ResourceType resourceType = (ResourceType)index;
        uint16_t in_index = index;
        if (index >= TRANSIENT_POOL_START)
        {
            resourceType = ResourceType::TRANSIENT_POOL;
            index += m_TransientPoolOffset - TRANSIENT_POOL_START;
        }
        else if (index >= PERMANENT_POOL_START)
        {
            resourceType = ResourceType::PERMANENT_POOL;
            index += m_PermanentPoolOffset - PERMANENT_POOL_START;
        }
        else
            index = 0;

        m_Resources.push_back({ descriptorType, resourceType, index, baseArraySlice, numArraySlices, baseMipLevel, numMipLevels });
    }


}

// SHADERS =================================================================================

#ifndef BYTE
#define BYTE unsigned char
#endif

#ifdef WAVEWORKS_USE_PRECOMPILED_SHADERS
    #if !WAVEWORKS_ONLY_SPIRV_SHADERS_AVAILABLE
        #include "LocalWaves_AddDisturbances.cs.dxil.h"
        #include "LocalWaves_BlurFoamAndCalculateGradients.cs.dxil.h"
        #include "LocalWaves_CalculateDisplacementReadbacks.cs.dxil.h"
        #include "LocalWaves_Clear.cs.dxil.h"
        #include "LocalWaves_EvolveInFrequencySpace.cs.dxil.h"
        #include "LocalWaves_ForwardFFTStep1Rows.cs.dxil.h"
        #include "LocalWaves_ForwardFFTStep2Columns.cs.dxil.h"
        #include "LocalWaves_GenerateMipmaps.cs.dxil.h"
        #include "LocalWaves_InjectAndBlurFoam.cs.dxil.h"
        #include "LocalWaves_ReverseFFTStep1Rows.cs.dxil.h"
        #include "LocalWaves_ReverseFFTStep2ColumnsAndWriteDisplacements.cs.dxil.h"
        #include "WindWaves_BlurFoamAndCalculateGradientsAndMoments.cs.dxil.h"
        #include "WindWaves_CalculateDisplacementReadbacks.cs.dxil.h"
        #include "WindWaves_CopyToTextureArrays.cs.dxil.h"
        #include "WindWaves_GenerateMipmaps.cs.dxil.h"
        #include "WindWaves_InjectAndBlurFoam.cs.dxil.h"
        #include "WindWaves_UpdateColumnsAndWriteDisplacements.cs.dxil.h"
        #include "WindWaves_UpdateH0.cs.dxil.h"
        #include "WindWaves_UpdateHtAndRows.cs.dxil.h"
        #include "WindWaves_UpdateOmega.cs.dxil.h"
    #endif

    #include "LocalWaves_AddDisturbances.cs.spirv.h"
    #include "LocalWaves_BlurFoamAndCalculateGradients.cs.spirv.h"
    #include "LocalWaves_CalculateDisplacementReadbacks.cs.spirv.h"
    #include "LocalWaves_Clear.cs.spirv.h"
    #include "LocalWaves_EvolveInFrequencySpace.cs.spirv.h"
    #include "LocalWaves_ForwardFFTStep1Rows.cs.spirv.h"
    #include "LocalWaves_ForwardFFTStep2Columns.cs.spirv.h"
    #include "LocalWaves_GenerateMipmaps.cs.spirv.h"
    #include "LocalWaves_InjectAndBlurFoam.cs.spirv.h"
    #include "LocalWaves_ReverseFFTStep1Rows.cs.spirv.h"
    #include "LocalWaves_ReverseFFTStep2ColumnsAndWriteDisplacements.cs.spirv.h"
    #include "WindWaves_BlurFoamAndCalculateGradientsAndMoments.cs.spirv.h"
    #include "WindWaves_CalculateDisplacementReadbacks.cs.spirv.h"
    #include "WindWaves_CopyToTextureArrays.cs.spirv.h"
    #include "WindWaves_GenerateMipmaps.cs.spirv.h"
    #include "WindWaves_InjectAndBlurFoam.cs.spirv.h"
    #include "WindWaves_UpdateColumnsAndWriteDisplacements.cs.spirv.h"
    #include "WindWaves_UpdateH0.cs.spirv.h"
    #include "WindWaves_UpdateHtAndRows.cs.spirv.h"
    #include "WindWaves_UpdateOmega.cs.spirv.h"
#endif

// SIMULATIONS =================================================================================
#include "Simulations/WindWavesSimulation.hpp"
#include "Simulations/WindWavesSimulationCPU.hpp"
#include "Simulations/LocalWavesSimulation.hpp"

