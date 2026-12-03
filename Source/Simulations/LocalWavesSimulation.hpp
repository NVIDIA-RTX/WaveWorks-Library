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

// WaveWorksImpl.cpp includes the simulation .hpp files at its end and compiles them with its includes, macros and shader arrays:
// they are not separate translation units

#include "../Internal.h"
#include <algorithm> // std::min, std::sort

namespace WaveWorks
{
    enum class LocalWavesPermanent
    {
        SIMULATION_DATA = 0, // vertical displacement and velocity potential, persists between frames
        FOAM_ENERGY = 1,
    };

    enum class LocalWavesTransient
    {
        SIMULATION_DATA_FS = 0,
        LATERAL_DISPLACEMENTS_FS = 1,
        LATERAL_DISPLACEMENTS = 2,
        FFT_INTERMEDIATE1 = 3,
        FFT_INTERMEDIATE2 = 4,
    };

    inline uint16_t LocalWavesPermanentIndex(LocalWavesPermanent resource)
    { return (uint16_t)(PERMANENT_POOL_START + (uint32_t)resource); }

    inline uint16_t LocalWavesTransientIndex(LocalWavesTransient resource)
    { return (uint16_t)(TRANSIENT_POOL_START + (uint32_t)resource); }

    // The grid size is a power of 2
    constexpr uint32_t GetLocalWavesMipNum(uint32_t gridSize)
    {
        uint32_t mipNum = 1;
        for (; gridSize > 1; gridSize >>= 1)
            mipNum++;

        return mipNum;
    }

    constexpr uint32_t GetLocalWavesMipPassNum(uint32_t mipNum)
    { return (mipNum - 1 + kLocalWavesMipsPerPass - 1) / kLocalWavesMipsPerPass; }

    static_assert(GetLocalWavesMipPassNum(GetLocalWavesMipNum(kMaxLocalWavesFFTResolution)) <= kMaxLocalWavesMipPassNum,
        "LocalWavesDispatchIndices::generateMips needs more passes");

    size_t WaveWorksImpl::AddSimulation_LocalWaves(LocalWavesSimulationQuality quality)
    {
        #define SIMULATION_NAME "WaveWorks::LocalWaves"

        const uint32_t gridSize = ToInt(quality);
        const uint32_t mipNum = GetLocalWavesMipNum(gridSize);
        const uint32_t bufferSize = gridSize * gridSize * (uint32_t)sizeof(float4);

        // Must follow the order of LocalWavesPermanent
        m_PermanentPool.push_back({ "Local waves simulation data", true, (uint32_t)sizeof(float4), bufferSize, Format::MAX_NUM, 0, 0, 0, 0 });
        m_PermanentPool.push_back({ "Local waves foam energy", false, 0, 0, Format::R16_SFLOAT, (uint16_t)gridSize, (uint16_t)gridSize, 1, 1 });

        // Must follow the order of LocalWavesTransient
        m_TransientPool.push_back({ "Local waves simulation data in frequency space", true, (uint32_t)sizeof(float4), bufferSize, Format::MAX_NUM, 0, 0, 0, 0 });
        m_TransientPool.push_back({ "Local waves lateral displacements in frequency space", true, (uint32_t)sizeof(float4), bufferSize, Format::MAX_NUM, 0, 0, 0, 0 });
        m_TransientPool.push_back({ "Local waves lateral displacements", true, (uint32_t)sizeof(float4), bufferSize, Format::MAX_NUM, 0, 0, 0, 0 });
        m_TransientPool.push_back({ "Local waves FFT intermediate data 1", true, (uint32_t)sizeof(float4), bufferSize, Format::MAX_NUM, 0, 0, 0, 0 });
        m_TransientPool.push_back({ "Local waves FFT intermediate data 2", true, (uint32_t)sizeof(float4), bufferSize, Format::MAX_NUM, 0, 0, 0, 0 });

        const uint16_t simulationData = LocalWavesPermanentIndex(LocalWavesPermanent::SIMULATION_DATA);
        const uint16_t foamEnergy = LocalWavesPermanentIndex(LocalWavesPermanent::FOAM_ENERGY);
        const uint16_t simulationDataFS = LocalWavesTransientIndex(LocalWavesTransient::SIMULATION_DATA_FS);
        const uint16_t lateralDisplacementsFS = LocalWavesTransientIndex(LocalWavesTransient::LATERAL_DISPLACEMENTS_FS);
        const uint16_t lateralDisplacements = LocalWavesTransientIndex(LocalWavesTransient::LATERAL_DISPLACEMENTS);
        const uint16_t fftIntermediate1 = LocalWavesTransientIndex(LocalWavesTransient::FFT_INTERMEDIATE1);
        const uint16_t fftIntermediate2 = LocalWavesTransientIndex(LocalWavesTransient::FFT_INTERMEDIATE2);
        const uint16_t displacements = AsUint(ResourceType::OUT_LOCAL_DISPLACEMENTS);
        const uint16_t gradients = AsUint(ResourceType::OUT_LOCAL_GRADIENTS);

        LocalWavesDispatchIndices& dispatches = m_LocalWavesDispatches;

        PushPass("Clear");
        {
            PushResource(DescriptorType::STORAGE_TEXTURE, foamEnergy);
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, simulationData);

            dispatches.clear = AddDispatch(LocalWaves_Clear, 16, 16, 1, sizeof(LocalWavesClearConstants));
        }

        PushPass("Add disturbances");
        {
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, simulationData);

            dispatches.addDisturbances = AddDispatch(LocalWaves_AddDisturbances, kMaxLocalWavesDisturbancesPerDispatch, 1, 1, sizeof(LocalWavesDisturbanceConstants));
        }

        PushPass("Forward FFT for rows");
        {
            PushResource(DescriptorType::STRUCTURED_BUFFER, simulationData);
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, fftIntermediate1);

            dispatches.forwardFFTRows = AddDispatch(LocalWaves_ForwardFFTStep1Rows, kMaxLocalWavesFFTResolution / 2, 1, 1, sizeof(LocalWavesFFTConstants));
        }

        PushPass("Forward FFT for columns");
        {
            PushResource(DescriptorType::STRUCTURED_BUFFER, fftIntermediate1);
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, simulationDataFS);

            dispatches.forwardFFTColumns = AddDispatch(LocalWaves_ForwardFFTStep2Columns, kMaxLocalWavesFFTResolution / 2, 1, 1, sizeof(LocalWavesFFTConstants));
        }

        PushPass("Evolve in frequency space");
        {
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, simulationDataFS);
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, lateralDisplacementsFS);

            dispatches.evolve = AddDispatch(LocalWaves_EvolveInFrequencySpace, 16, 16, 1, sizeof(LocalWavesFFTConstants));
        }

        PushPass("Reverse FFT for rows");
        {
            PushResource(DescriptorType::STRUCTURED_BUFFER, simulationDataFS);
            PushResource(DescriptorType::STRUCTURED_BUFFER, lateralDisplacementsFS);

            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, fftIntermediate1);
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, fftIntermediate2);

            dispatches.reverseFFTRows = AddDispatch(LocalWaves_ReverseFFTStep1Rows, kMaxLocalWavesFFTResolution / 2, 1, 1, sizeof(LocalWavesFFTConstants));
        }

        PushPass("Reverse FFT for columns and displacement output");
        {
            PushResource(DescriptorType::STRUCTURED_BUFFER, fftIntermediate1);
            PushResource(DescriptorType::STRUCTURED_BUFFER, fftIntermediate2);

            PushResource(DescriptorType::STORAGE_TEXTURE, displacements);
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, simulationData);
            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, lateralDisplacements);

            dispatches.reverseFFTColumnsAndDisplacements =
                AddDispatch(LocalWaves_ReverseFFTStep2ColumnsAndWriteDisplacements, kMaxLocalWavesFFTResolution / 2, 1, 1, sizeof(LocalWavesFFTConstants));
        }

        PushPass("Blur foam and calculate gradients");
        {
            PushResource(DescriptorType::TEXTURE, foamEnergy);
            PushResource(DescriptorType::TEXTURE, displacements);

            PushResource(DescriptorType::STORAGE_TEXTURE, gradients);

            dispatches.blurFoamAndGradients = AddDispatch(LocalWaves_BlurFoamAndCalculateGradients, 16, 16, 1, sizeof(LocalWavesFoamConstants));
        }

        PushPass("Inject and blur foam");
        {
            PushResource(DescriptorType::TEXTURE, gradients);

            PushResource(DescriptorType::STORAGE_TEXTURE, foamEnergy);

            dispatches.injectAndBlurFoam = AddDispatch(LocalWaves_InjectAndBlurFoam, 16, 16, 1, sizeof(LocalWavesFoamConstants));
        }

        PushPass("Calculate displacement readbacks");
        {
            PushResource(DescriptorType::TEXTURE, displacements);

            PushResource(DescriptorType::STRUCTURED_BUFFER, AsUint(ResourceType::IN_LOCAL_READBACK_POSITIONS));

            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, AsUint(ResourceType::OUT_LOCAL_READBACK_RESULTS));

            dispatches.calculateReadbacks = AddDispatch(LocalWaves_CalculateDisplacementReadbacks, kReadbackWorkgroupSize, 1, 1, sizeof(LocalWavesReadbackConstants));
        }

        // Every mip pass reads one mip level and writes the next kLocalWavesMipsPerPass ones,
        // targets past the last mip level are bound to the last mip level and are not written by the shader
        const uint32_t mipPassNum = GetLocalWavesMipPassNum(mipNum);
        for (uint32_t outputIndex = 0; outputIndex < 2; outputIndex++)
        {
            const uint16_t output = (outputIndex == 0) ? displacements : gradients;

            for (uint32_t pass = 0; pass < mipPassNum; pass++)
            {
                if (outputIndex == 0)
                    PushPass("Generate mips for displacements");
                else
                    PushPass("Generate mips for gradients");

                const uint32_t sourceMip = pass * kLocalWavesMipsPerPass;
                PushResource(DescriptorType::TEXTURE, output, 0, 1, (uint16_t)sourceMip, 1);
                for (uint32_t targetMip = sourceMip + 1; targetMip <= sourceMip + kLocalWavesMipsPerPass; targetMip++)
                    PushResource(DescriptorType::STORAGE_TEXTURE, output, 0, 1, (uint16_t)std::min(targetMip, mipNum - 1), 1);

                dispatches.generateMips[outputIndex][pass] = AddDispatch(LocalWaves_GenerateMipmaps, 16, 16, 1, sizeof(MipConstants));
            }
        }

        #undef SIMULATION_NAME

        return sizeof(LocalWavesSimulationSettings);
    }

    void WaveWorksImpl::UpdateSimulation_LocalWaves(const SimulationData& simulationData)
    {
        const LocalWavesSimulationSettings& settings = simulationData.settings.localWavesSettings;
        const LocalWavesDispatchIndices& dispatches = m_LocalWavesDispatches;
        const uint32_t gridSize = ToInt((LocalWavesSimulationQuality)simulationData.desc.quality);
        const uint32_t gridGroupNum = std::max(gridSize / 16, 1u);
        const uint32_t mipNum = GetLocalWavesMipNum(gridSize);
        const uint32_t mipPassNum = GetLocalWavesMipPassNum(mipNum);
        const float deltaTime = SanitizeTimeStep(settings.deltaTime);

        uint32_t _32minusLog2Resolution = 0;
        for (uint32_t i = 0; (1u << i) <= gridSize; i++) _32minusLog2Resolution = 32 - i;

        // Without time passing, a clear or disturbances, the water stays as it is: the passes after the readbacks would only add
        // the rounding errors of an FFT round trip, which build up while an application is paused. It also stays as it is without
        // a valid domain size, which the passes that change it divide by
        const bool waterChanges = IsValidDomainSize(settings.simulationDomainWorldspaceSize) &&
            (m_LocalWavesNeedsClear || !m_LocalWavesDisturbances.empty() || deltaTime > 0.0f);

        // Clear
        if (waterChanges && m_LocalWavesNeedsClear)
        {
            LocalWavesClearConstants constants = {};
            constants.g_simulationGridSize = gridSize;
            PushDispatch(dispatches.clear, gridGroupNum, gridGroupNum, 1, constants);

            m_LocalWavesNeedsClear = false;
        }

        // Add disturbances
        if (waterChanges && !m_LocalWavesDisturbances.empty())
        {
            // Every cell must appear only once, so that no two threads update the same cell
            std::sort(m_LocalWavesDisturbances.begin(), m_LocalWavesDisturbances.end(),
                [](const LocalWavesCellDisturbance& a, const LocalWavesCellDisturbance& b) { return a.index < b.index; });

            size_t cellNum = 0;
            for (size_t i = 0; i < m_LocalWavesDisturbances.size(); i++)
            {
                if (cellNum > 0 && m_LocalWavesDisturbances[cellNum - 1].index == m_LocalWavesDisturbances[i].index)
                {
                    m_LocalWavesDisturbances[cellNum - 1].verticalDisplacement += m_LocalWavesDisturbances[i].verticalDisplacement;
                    m_LocalWavesDisturbances[cellNum - 1].velocityPotential += m_LocalWavesDisturbances[i].velocityPotential;
                }
                else
                    m_LocalWavesDisturbances[cellNum++] = m_LocalWavesDisturbances[i];
            }
            m_LocalWavesDisturbances.resize(cellNum);

            const size_t appliedNum = std::min(cellNum, (size_t)(kMaxLocalWavesDisturbanceDispatchesPerFrame * kMaxLocalWavesDisturbancesPerDispatch));
            for (size_t first = 0; first < appliedNum; first += kMaxLocalWavesDisturbancesPerDispatch)
            {
                const uint32_t batchNum = (uint32_t)std::min(appliedNum - first, (size_t)kMaxLocalWavesDisturbancesPerDispatch);

                LocalWavesDisturbanceConstants constants = {};
                constants.g_disturbanceNum = batchNum;
                for (uint32_t i = 0; i < batchNum; i++)
                {
                    const LocalWavesCellDisturbance& disturbance = m_LocalWavesDisturbances[first + i];
                    uint4& packed = constants.g_disturbances[i];
                    packed.x = disturbance.index;
                    memcpy(&packed.z, &disturbance.verticalDisplacement, sizeof(float));
                    memcpy(&packed.w, &disturbance.velocityPotential, sizeof(float));
                }
                PushDispatch(dispatches.addDisturbances, 1, 1, 1, constants);
            }

            m_LocalWavesDisturbances.erase(m_LocalWavesDisturbances.begin(), m_LocalWavesDisturbances.begin() + appliedNum);
        }

        if (waterChanges)
        {
            // FFT and evolution, all these shaders share the same constants
            LocalWavesFFTConstants fftConstants = {};
            fftConstants.g_simulationGridSize = gridSize;
            fftConstants.g_32minusLog2Resolution = _32minusLog2Resolution;
            fftConstants.g_simulationWorldspaceSize = settings.simulationDomainWorldspaceSize;
            fftConstants.g_dT = deltaTime;
            fftConstants.g_damping = kLocalWavesDamping;
            fftConstants.g_verticalScaler = settings.amplitudeMultiplier;
            fftConstants.g_lateralScaler = settings.lateralMultiplier;

            const uint16_t fftDispatches[] =
            {
                dispatches.forwardFFTRows,
                dispatches.forwardFFTColumns,
                dispatches.evolve,
                dispatches.reverseFFTRows,
                dispatches.reverseFFTColumnsAndDisplacements,
            };

            for (uint16_t dispatchIndex : fftDispatches)
            {
                // FFT shaders process one row or column per thread group, evolution works on 16x16 tiles
                if (dispatchIndex == dispatches.evolve)
                    PushDispatch(dispatchIndex, gridGroupNum, gridGroupNum, 1, fftConstants);
                else
                    PushDispatch(dispatchIndex, 1, gridSize, 1, fftConstants);
            }

            // Gradients and foam. The foam settings are per second and in meters, the shaders take the values for one simulation step
            const FoamSimulationSettings& foam = settings.foamSettings;
            const float texelSize = settings.simulationDomainWorldspaceSize / (float)gridSize;

            LocalWavesFoamConstants foamConstants = {};
            foamConstants.g_simulationGridSize = gridSize;
            foamConstants.g_simulationWorldspaceSize = settings.simulationDomainWorldspaceSize;
            foamConstants.g_dT = deltaTime;
            foamConstants.g_foamTemporalDissipation = powf(std::max(foam.foamRetentionPerSecond, 0.0f), deltaTime);
            // At most half a texel per step, so that the 4 taps of the blur kernel don't skip texels
            foamConstants.g_foamSpatialDissipation = std::min(0.5f, foam.foamSpreadSpeed * deltaTime / texelSize) / (float)gridSize;
            foamConstants.g_foamGenerationThreshold = foam.foamGenerationThreshold;
            foamConstants.g_foamGenerationAmount = foam.foamGenerationRate * deltaTime;

            PushDispatch(dispatches.blurFoamAndGradients, gridGroupNum, gridGroupNum, 1, foamConstants);
            PushDispatch(dispatches.injectAndBlurFoam, gridGroupNum, gridGroupNum, 1, foamConstants);
        }

        // Displacement readbacks, once the displacements including the domain border are final
        if (settings.readbackNum > 0)
        {
            const uint32_t groupNum = (settings.readbackNum + kReadbackWorkgroupSize - 1) / kReadbackWorkgroupSize;

            LocalWavesReadbackConstants constants = {};
            constants.g_SimulationDomainCenter = settings.simulationDomainCenter;
            constants.g_SimulationDomainSize = settings.simulationDomainWorldspaceSize;
            constants.g_numberOfReadbackSamples = settings.readbackNum;
            constants.g_numberOfIterations = std::min(settings.readbackIterations, kMaxReadbackIterations);
            PushDispatch(dispatches.calculateReadbacks, groupNum, 1, 1, constants);
        }

        // Mipmaps for displacements and gradients
        if (waterChanges)
        {
            for (uint32_t outputIndex = 0; outputIndex < 2; outputIndex++)
            {
                for (uint32_t pass = 0; pass < mipPassNum; pass++)
                {
                    // One thread per texel of the first mip level the pass writes, half the size of its source
                    const uint32_t sourceMipSize = std::max(gridSize >> (pass * kLocalWavesMipsPerPass), 1u);
                    const uint32_t groupNum = std::max((sourceMipSize / 2) / 16, 1u);
                    MipConstants constants = {};
                    constants.g_sourceMipSize = sourceMipSize;
                    PushDispatch(dispatches.generateMips[outputIndex][pass], groupNum, groupNum, 1, constants);
                }
            }
        }
    }

    OutputDetails WaveWorksImpl::GetOutputDetails_LocalWaves(LocalWavesSimulationQuality quality) const
    {
        OutputDetails details = {};
        details.width = ToInt(quality);
        details.height = details.width;
        details.numArraySlices = 1;
        details.numMipLevels = GetLocalWavesMipNum(details.width);

        const SimulationData* simulationData = FindSimulation(SimulationType::LOCAL_WAVES);
        if (simulationData)
            details.foamWhitecapsThreshold = simulationData->settings.localWavesSettings.foamSettings.foamWhitecapsThreshold;

        return details;
    }
}
