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

// Prints what the API returns for a few libraries: the pipelines, the pools, the dispatches with hashes of their constants, and the Gauss
// maps. Comparing the output of two builds shows what a change affects. The hashes depend on the shader compilers and on the C runtime,
// so outputs are only comparable between builds on the same machine

#include <WaveWorks.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace WaveWorks;

static uint64_t Fnv(const void* data, size_t size, uint64_t hash = 1469598103934665603ull)
{
    const uint8_t* bytes = (const uint8_t*)data;
    for (size_t i = 0; i < size; i++)
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    return hash;
}

static WindWavesSimulationSettings WindSettings()
{
    WindWavesSimulationSettings s = {};
    s.lateralMultiplier = 1.0f;
    s.uvWarpingAmplitude = 0.03f;
    s.uvWarpingFrequency = 2.0f;
    s.baseSpectrumSettings = { { 1.0f, 0.0f }, 4.7f, 0.1f, 1.0f, 3.3f, 0.0f, 0.0f, 1.0f };
    s.swellSpectrumSettings = { { 0.0f, 1.0f }, 1.5f, 520.0f, 1.0f, 10.0f, 60.0f, 1.0f, 1.0f };
    s.foamSettings = { 0.5f, 0.37f, 6.0f, 2.34f, 0.47f };
    s.simulationPeriod = 1000.0f;
    s.simulationQuality = WindWavesSimulationQuality::EXTREME;
    s.globalTime = 10.0;
    s.elapsedTime = 1.0f / 60.0f;
    s.useBeaufortScale = true;
    s.readbackNum = 64;
    s.readbackIterations = 4;
    return s;
}

static LocalWavesSimulationSettings LocalSettings()
{
    LocalWavesSimulationSettings s = {};
    s.deltaTime = 1.0 / 60.0;
    s.simulationQuality = LocalWavesSimulationQuality::LOCAL_WAVES_512;
    s.simulationDomainCenter = { 0.0f, 0.0f };
    s.simulationDomainWorldspaceSize = 200.0f;
    s.foamSettings = { 0.3f, 0.6f, 10.0f, 0.3f, 0.6f };
    s.amplitudeMultiplier = 1.0f;
    s.lateralMultiplier = 1.0f;
    s.readbackNum = 64;
    s.readbackIterations = 4;
    return s;
}

static void DumpLibrary(FILE* out, FILE* names, const char* label, SimulationType type, uint32_t quality, const void* settings)
{
    SimulationDesc simulation = { type, quality };
    LibraryCreationDesc desc = {};
    desc.requestedSimulations = &simulation;
    desc.requestedSimulationsNum = 1;
    SimulationLibrary* library = nullptr;
    if (CreateSimulationLibrary(desc, library) != Result::SUCCESS)
    {
        fprintf(out, "%s: CreateSimulationLibrary failed\n", label);
        return;
    }
    SetSimulationSettings(*library, type, settings);
    if (type == SimulationType::LOCAL_WAVES)
    {
        LocalWavesDisturbance disturbance = { { 1.0f, 2.0f }, 0.1f, 0.2f };
        AddLocalWavesDisturbances(*library, &disturbance, 1);
    }

    const ImplementationDesc& impl = GetImplementationDesc(*library);
    fprintf(out, "== %s: %u pipelines, %u permanent, %u transient, sets %u, cb %u, tex %u, stex %u, buf %u, sbuf %u, max ranges %u, cb size %u\n", label,
        impl.pipelineNum, impl.permanentPoolSize, impl.transientPoolSize, impl.descriptorSetDesc.setNum, impl.descriptorSetDesc.constantBufferNum,
        impl.descriptorSetDesc.textureNum, impl.descriptorSetDesc.storageTextureNum, impl.descriptorSetDesc.structuredBufferNum,
        impl.descriptorSetDesc.storageStructuredBufferNum, impl.descriptorSetDesc.maxDescriptorRangeNumPerPipeline, impl.constantBufferDesc.maxDataSize);
    for (uint32_t i = 0; i < impl.pipelineNum; i++)
    {
        const PipelineDesc& p = impl.pipelines[i];
        fprintf(out, "pipeline %u: %s, ranges", i, p.shaderFileName);
        for (uint32_t r = 0; r < p.descriptorRangeNum; r++)
            fprintf(out, " [%u %u %u]", (uint32_t)p.descriptorRanges[r].descriptorType, p.descriptorRanges[r].baseRegisterIndex, p.descriptorRanges[r].descriptorNum);
        fprintf(out, ", dxil %016llx spirv %016llx\n", (unsigned long long)Fnv(p.computeShaderDXIL.bytecode, p.computeShaderDXIL.size),
            (unsigned long long)Fnv(p.computeShaderSPIRV.bytecode, p.computeShaderSPIRV.size));
    }
    for (uint32_t i = 0; i < impl.permanentPoolSize; i++)
        fprintf(out, "permanent %u: %s %u %u %u %u %u %u %u\n", i, impl.permanentPool[i].name, impl.permanentPool[i].isStructuredBuffer, impl.permanentPool[i].structStride,
            impl.permanentPool[i].byteSize, (uint32_t)impl.permanentPool[i].format, impl.permanentPool[i].width, impl.permanentPool[i].height, impl.permanentPool[i].numMipLevels);
    for (uint32_t i = 0; i < impl.transientPoolSize; i++)
        fprintf(out, "transient %u: %s %u %u %u %u %u %u %u\n", i, impl.transientPool[i].name, impl.transientPool[i].isStructuredBuffer, impl.transientPool[i].structStride,
            impl.transientPool[i].byteSize, (uint32_t)impl.transientPool[i].format, impl.transientPool[i].width, impl.transientPool[i].height, impl.transientPool[i].numMipLevels);

    for (int call = 0; call < 2; call++)
    {
        const DispatchDesc* dispatches = nullptr;
        uint32_t num = 0;
        GetSimulationDispatches(*library, dispatches, num);
        fprintf(out, "-- call %d: %u dispatches\n", call, num);
        for (uint32_t i = 0; i < num; i++)
        {
            const DispatchDesc& d = dispatches[i];
            fprintf(out, "%u: pipeline %u groups %u %u %u cb %u %016llx res", i, d.pipelineIndex, d.numGroupsX, d.numGroupsY, d.numGroupsZ, d.constantBufferDataSize,
                (unsigned long long)Fnv(d.constantBufferData, d.constantBufferDataSize));
            for (uint32_t r = 0; r < d.resourceNum; r++)
                fprintf(out, " [%u %u %u %u %u %u %u]", (uint32_t)d.resources[r].stateNeeded, (uint32_t)d.resources[r].type, d.resources[r].indexInPool,
                    d.resources[r].baseArraySlice, d.resources[r].numArraySlices, d.resources[r].baseMipLevel, d.resources[r].numMipLevels);
            fprintf(out, "\n");
            fprintf(names, "%s %d %u: %s\n", label, call, i, d.name ? d.name : "");
        }
    }

    if (type == SimulationType::WIND_WAVES)
    {
        PrecalculatedGaussData gauss = {};
        GetGaussData(*library, type, gauss);
        for (int i = 0; i < 4; i++)
            fprintf(out, "gauss %d: %u bytes %016llx\n", i, gauss.pGaussDataSize[i], (unsigned long long)Fnv(gauss.pGaussData[i], gauss.pGaussDataSize[i]));
    }
    DestroySimulationLibrary(*library);
}

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        printf("usage: ww_api_dump <dump file> <names file>\n");
        return 1;
    }
    FILE* out = fopen(argv[1], "w");
    FILE* names = fopen(argv[2], "w");
    WindWavesSimulationSettings wind = WindSettings();
    LocalWavesSimulationSettings local = LocalSettings();
    DumpLibrary(out, names, "wind EXTREME", SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::EXTREME, &wind);
    wind.simulationQuality = WindWavesSimulationQuality::NORMAL;
    DumpLibrary(out, names, "wind NORMAL", SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL, &wind);
    DumpLibrary(out, names, "local 512", SimulationType::LOCAL_WAVES, (uint32_t)LocalWavesSimulationQuality::LOCAL_WAVES_512, &local);
    fclose(out);
    fclose(names);
    return 0;
}
