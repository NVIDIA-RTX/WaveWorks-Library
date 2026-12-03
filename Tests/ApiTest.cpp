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

// Checks of the WaveWorks API that need no GPU: library creation, settings validation, the recorded dispatches, allocation failures and non-finite inputs

#include <WaveWorks.h>

#include "TestRuntime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace WaveWorks;

static int g_failures = 0;

static void Check(bool condition, const std::string& what)
{
    printf("%s %s\n", condition ? "ok:  " : "FAIL:", what.c_str());
    if (!condition)
        g_failures++;
}

static WindWavesSimulationSettings WindSettings(WindWavesSimulationQuality quality)
{
    WindWavesSimulationSettings s = {};
    s.lateralMultiplier = 1.0f;
    s.uvWarpingAmplitude = 0.03f;
    s.uvWarpingFrequency = 2.0f;
    s.baseSpectrumSettings.windDirection = { 1.0f, 0.0f };
    s.baseSpectrumSettings.windSpeed = 4.7f;
    s.baseSpectrumSettings.windDistance = 0.1f;
    s.baseSpectrumSettings.windDependency = 1.0f;
    s.baseSpectrumSettings.spectrumPeaking = 3.3f;
    s.baseSpectrumSettings.amplitudeMultiplier = 1.0f;
    s.swellSpectrumSettings.windDirection = { 0.0f, 1.0f };
    s.swellSpectrumSettings.windSpeed = 1.5f;
    s.swellSpectrumSettings.windDistance = 520.0f;
    s.swellSpectrumSettings.windDependency = 1.0f;
    s.swellSpectrumSettings.spectrumPeaking = 10.0f;
    s.swellSpectrumSettings.smallWavesCutoffLength = 60.0f;
    s.swellSpectrumSettings.smallWavesCutoffPower = 1.0f;
    s.swellSpectrumSettings.amplitudeMultiplier = 1.0f;
    s.foamSettings.foamWhitecapsThreshold = 0.5f;
    s.foamSettings.foamSpreadSpeed = 2.34f;
    s.foamSettings.foamRetentionPerSecond = 0.47f;
    s.foamSettings.foamGenerationRate = 6.0f;
    s.foamSettings.foamGenerationThreshold = 0.37f;
    s.simulationPeriod = 1000.0f;
    s.simulationQuality = quality;
    s.globalTime = 10.0;
    s.elapsedTime = 1.0f / 60.0f;
    s.useBeaufortScale = true;
    return s;
}

static LocalWavesSimulationSettings LocalSettings()
{
    LocalWavesSimulationSettings s = {};
    s.deltaTime = 1.0f / 60.0f;
    s.simulationQuality = LocalWavesSimulationQuality::LOCAL_WAVES_256;
    s.simulationDomainCenter = { 0.0f, 0.0f };
    s.simulationDomainWorldspaceSize = 200.0f;
    s.amplitudeMultiplier = 1.0f;
    s.lateralMultiplier = 1.0f;
    s.foamSettings.foamWhitecapsThreshold = 0.3f;
    s.foamSettings.foamGenerationThreshold = 0.6f;
    s.foamSettings.foamGenerationRate = 10.0f;
    s.foamSettings.foamSpreadSpeed = 0.3f;
    s.foamSettings.foamRetentionPerSecond = 0.6f;
    return s;
}

struct Library
{
    SimulationLibrary* library = nullptr;

    explicit Library(std::vector<SimulationDesc> simulations)
    {
        LibraryCreationDesc desc = {};
        desc.requestedSimulations = simulations.data();
        desc.requestedSimulationsNum = (uint32_t)simulations.size();
        Result result = CreateSimulationLibrary(desc, library);
        Check(result == Result::SUCCESS, "CreateSimulationLibrary with " + std::to_string(simulations.size()) + " simulation(s)");
    }

    ~Library()
    {
        if (library)
            DestroySimulationLibrary(*library);
    }
};

// Counts the live allocations, and fails once the allowed number of allocations is used up
struct TestAllocator
{
    uint32_t allocationsLeft = UINT32_MAX;
    uint32_t allocationNum = 0;
    int32_t liveAllocationNum = 0;

    static void* Allocate(void* userArg, size_t size, size_t alignment)
    {
        TestAllocator& allocator = *(TestAllocator*)userArg;
        if (allocator.allocationsLeft == 0)
            return nullptr;

        uint8_t* memory = (uint8_t*)malloc(size + alignment + sizeof(void*));
        if (!memory)
            return nullptr;

        uint8_t* aligned = (uint8_t*)(((uintptr_t)memory + sizeof(void*) + alignment - 1) & ~(uintptr_t)(alignment - 1));
        ((void**)aligned)[-1] = memory;

        allocator.allocationsLeft--;
        allocator.allocationNum++;
        allocator.liveAllocationNum++;

        return aligned;
    }

    static void Free(void* userArg, void* memory)
    {
        if (!memory)
            return;

        ((TestAllocator*)userArg)->liveAllocationNum--;
        free(((void**)memory)[-1]);
    }

    MemoryAllocatorInterface GetInterface()
    {
        MemoryAllocatorInterface allocatorInterface = {};
        allocatorInterface.Allocate = Allocate;
        allocatorInterface.Free = Free;
        allocatorInterface.userArg = this;

        return allocatorInterface;
    }
};

struct DispatchInfo
{
    std::string name;
    uint32_t x, y, z;

    bool operator==(const DispatchInfo& other) const { return name == other.name && x == other.x && y == other.y && z == other.z; }
};

static std::vector<DispatchInfo> GetDispatches(SimulationLibrary& library)
{
    const DispatchDesc* descs = nullptr;
    uint32_t num = 0;
    GetSimulationDispatches(library, descs, num);

    std::vector<DispatchInfo> result;
    for (uint32_t i = 0; i < num; i++)
        result.push_back({ descs[i].name ? descs[i].name : "", descs[i].numGroupsX, descs[i].numGroupsY, descs[i].numGroupsZ });
    return result;
}

static uint32_t LargestGroupCount(const std::vector<DispatchInfo>& dispatches)
{
    uint32_t largest = 0;
    for (const DispatchInfo& d : dispatches)
        largest = std::max(largest, std::max(d.x, d.y));
    return largest;
}

static bool IsTail(const std::vector<DispatchInfo>& tail, const std::vector<DispatchInfo>& all)
{
    return all.size() >= tail.size() && std::equal(tail.begin(), tail.end(), all.end() - tail.size());
}

int main()
{
    ReportFailuresToConsole();

    // The binding offsets the library reports come from the CMake build, which compiles the SPIR-V shaders with them
    {
        const SPIRVBindingOffsets& offsets = GetLibraryDesc().spirvBindingOffsets;
        Check(offsets.textureOffset == 0 && offsets.samplerOffset == 128 && offsets.constantBufferOffset == 256 && offsets.storageTextureAndBufferOffset == 384,
            "the SPIR-V binding offsets are 0, 128, 256 and 384");
    }

    // Gauss data right after creating the library and setting the settings, without any other call first
    {
        Library lib({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::EXTREME } });
        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::EXTREME);
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);

        PrecalculatedGaussData gauss = {};
        Result result = GetGaussData(*lib.library, SimulationType::WIND_WAVES, gauss);
        Check(result == Result::SUCCESS, "GetGaussData succeeds as the first call after the settings");
        Check(gauss.pGaussDataSize[0] == 256 * 256 * 8 && gauss.pGaussDataSize[3] == 512 * 512 * 8 && gauss.pGaussData[0] && gauss.pGaussData[3],
            "Gauss data sizes " + std::to_string(gauss.pGaussDataSize[0]) + ", " + std::to_string(gauss.pGaussDataSize[1]) + ", " +
            std::to_string(gauss.pGaussDataSize[2]) + ", " + std::to_string(gauss.pGaussDataSize[3]) + " bytes (EXTREME: 3 x 256^2 and 512^2 samples of 8 bytes)");
    }

    // A quality change keeps the dispatches sized for the allocated resources until the library is recreated
    {
        Library lib({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL } });
        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::NORMAL);
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);
        GetDispatches(*lib.library); // the first call also initializes omega and H0
        std::vector<DispatchInfo> steady = GetDispatches(*lib.library);

        settings.simulationQuality = WindWavesSimulationQuality::EXTREME;
        Result result = SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);
        Check(result == Result::NEED_REALLOCATION, "asking for EXTREME on a NORMAL library returns NEED_REALLOCATION");

        std::vector<DispatchInfo> after = GetDispatches(*lib.library);
        Check(LargestGroupCount(after) <= 128, "largest dispatch dimension before recreating: " + std::to_string(LargestGroupCount(after)) + " groups (NORMAL needs at most 128, EXTREME 512)");
        Check(IsTail(steady, after), "the simulation dispatches stay identical to the NORMAL ones");
    }

    // Wind waves dispatches don't depend on the position of the simulation in the library
    {
        Library windOnly({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL } });
        Library localThenWind({ { SimulationType::LOCAL_WAVES, (uint32_t)LocalWavesSimulationQuality::LOCAL_WAVES_256 },
                                { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL } });

        WindWavesSimulationSettings wind = WindSettings(WindWavesSimulationQuality::NORMAL);
        LocalWavesSimulationSettings local = LocalSettings();
        SetSimulationSettings(*windOnly.library, SimulationType::WIND_WAVES, &wind);
        SetSimulationSettings(*localThenWind.library, SimulationType::LOCAL_WAVES, &local);
        SetSimulationSettings(*localThenWind.library, SimulationType::WIND_WAVES, &wind);

        std::vector<DispatchInfo> alone = GetDispatches(*windOnly.library);
        std::vector<DispatchInfo> second = GetDispatches(*localThenWind.library);
        Check(IsTail(alone, second), "the " + std::to_string(alone.size()) + " wind dispatches are the same when wind waves is the second simulation (" +
            std::to_string(second.size() - std::min(second.size(), alone.size())) + " local waves dispatches before them)");
        if (!IsTail(alone, second))
        {
            for (size_t i = 0; i < alone.size() && i < second.size(); i++)
            {
                const DispatchInfo& a = alone[i];
                const DispatchInfo& b = second[second.size() - alone.size() + i];
                if (!(a == b))
                    printf("      %-60s %ux%ux%u vs %ux%ux%u\n", a.name.c_str(), a.x, a.y, a.z, b.x, b.y, b.z);
            }
        }
    }

    // GetOutputDetails describes the requested quality consistently, whatever the stored settings ask for
    {
        Library lib({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL } });
        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::NORMAL);
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);

        OutputDetails high = GetOutputDetails(*lib.library, { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::HIGH });
        Check(high.width == 256 && std::fabs(high.cascade3UVOffset - 0.5f / 256.0f) < 1e-9f && std::fabs(high.cascade0UVOffset - 0.5f / 256.0f) < 1e-9f,
            "HIGH details: width " + std::to_string(high.width) + ", UV offsets " + std::to_string(high.cascade0UVOffset) + " / " + std::to_string(high.cascade3UVOffset) + " (expected 0.5 / 256 = 0.001953)");
    }

    // Duplicate simulation types are rejected
    {
        LibraryCreationDesc desc = {};
        SimulationDesc twice[] = { { SimulationType::WIND_WAVES, 0 }, { SimulationType::WIND_WAVES, 0 } };
        desc.requestedSimulations = twice;
        desc.requestedSimulationsNum = 2;
        SimulationLibrary* library = nullptr;
        Result result = CreateSimulationLibrary(desc, library);
        Check(result == Result::INVALID_ARGUMENT, "a library with two wind waves simulations is rejected");
        if (result == Result::SUCCESS)
            DestroySimulationLibrary(*library);
    }

    // Descriptor pool requirements include structured buffers
    {
        Library lib({ { SimulationType::LOCAL_WAVES, (uint32_t)LocalWavesSimulationQuality::LOCAL_WAVES_256 } });
        const DescriptorSetDesc& d = GetImplementationDesc(*lib.library).descriptorSetDesc;
        Check(d.structuredBufferNum > 0 && d.storageStructuredBufferNum > 0, "Local Waves descriptor totals: " + std::to_string(d.textureNum) + " textures, " +
            std::to_string(d.storageTextureNum) + " storage textures, " + std::to_string(d.structuredBufferNum) + " buffers, " + std::to_string(d.storageStructuredBufferNum) + " storage buffers");
    }

    // Validation
    {
        LibraryCreationDesc desc = {};
        SimulationDesc both[] = { { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL }, { SimulationType::LOCAL_WAVES, 0 } };
        desc.requestedSimulations = both;
        desc.requestedSimulationsNum = 2;
        desc.enableValidation = true;
        SimulationLibrary* library = nullptr;
        Check(CreateSimulationLibrary(desc, library) == Result::SUCCESS, "CreateSimulationLibrary with validation");

        WindWavesSimulationSettings wind = WindSettings(WindWavesSimulationQuality::NORMAL);
        LocalWavesSimulationSettings local = LocalSettings();
        Check(SetSimulationSettings(*library, SimulationType::WIND_WAVES, &wind) == Result::SUCCESS, "valid wind settings are accepted");
        Check(SetSimulationSettings(*library, SimulationType::LOCAL_WAVES, &local) == Result::SUCCESS, "valid Local Waves settings are accepted");
        Check(SetSimulationSettings(*library, SimulationType::WIND_WAVES, nullptr) == Result::INVALID_ARGUMENT, "null settings are rejected");

        WindWavesSimulationSettings badWind = wind;
        badWind.simulationPeriod = 0.0f;
        Check(SetSimulationSettings(*library, SimulationType::WIND_WAVES, &badWind) == Result::INVALID_ARGUMENT, "a zero simulation period is rejected");
        badWind = wind;
        badWind.swellSpectrumSettings.windDistance = 0.0f;
        Check(SetSimulationSettings(*library, SimulationType::WIND_WAVES, &badWind) == Result::INVALID_ARGUMENT, "a zero swell fetch is rejected");
        badWind = wind;
        badWind.baseSpectrumSettings.windDistance = 0.0f;
        Check(SetSimulationSettings(*library, SimulationType::WIND_WAVES, &badWind) == Result::SUCCESS, "a zero base fetch is accepted with the Beaufort scale, which replaces it");
        badWind = wind;
        badWind.elapsedTime = std::nanf("");
        Check(SetSimulationSettings(*library, SimulationType::WIND_WAVES, &badWind) == Result::INVALID_ARGUMENT, "a NaN elapsed time is rejected");

        LocalWavesSimulationSettings badLocal = local;
        badLocal.foamSettings.foamRetentionPerSecond = 1.5f;
        Check(SetSimulationSettings(*library, SimulationType::LOCAL_WAVES, &badLocal) == Result::INVALID_ARGUMENT, "a foam retention above 1 is rejected");

        LocalWavesDisturbance disturbance = { { 0.0f, 0.0f }, std::nanf(""), 0.0f };
        Check(AddLocalWavesDisturbances(*library, &disturbance, 1) == Result::INVALID_ARGUMENT, "a NaN disturbance is rejected");
        DestroySimulationLibrary(*library);
    }

    // Without validation: the disturbance queue is bounded, a negative Beaufort speed and a NaN spectrum field don't break anything
    {
        Library lib({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL }, { SimulationType::LOCAL_WAVES, 0 } });
        LocalWavesSimulationSettings local = LocalSettings();
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);

        std::vector<LocalWavesDisturbance> many(30000, LocalWavesDisturbance{ { 0.3f, 0.3f }, 0.01f, 0.0f });
        Result first = AddLocalWavesDisturbances(*lib.library, many.data(), (uint32_t)many.size());
        Result second = AddLocalWavesDisturbances(*lib.library, many.data(), (uint32_t)many.size());
        Check(first == Result::SUCCESS && second == Result::FAILURE, "30000 disturbances fit into the queue, 60000 don't (4 cell updates each, 131072 at most)");

        WindWavesSimulationSettings wind = WindSettings(WindWavesSimulationQuality::NORMAL);
        wind.baseSpectrumSettings.windSpeed = -0.5f;
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &wind);
        OutputDetails details = GetOutputDetails(*lib.library, { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL });
        Check(std::isfinite(details.maxDisplacementEstimate) && std::isfinite(details.foamWhitecapsThreshold), "a negative Beaufort speed gives finite output details (max displacement " + std::to_string(details.maxDisplacementEstimate) + " m)");

    }

    // Identical settings with a NaN field don't regenerate H0 on every call
    {
        Library lib({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL } });
        WindWavesSimulationSettings wind = WindSettings(WindWavesSimulationQuality::NORMAL);
        wind.swellSpectrumSettings.smallWavesCutoffLength = std::nanf("");
        auto countH0 = [&]() { size_t n = 0; for (const DispatchInfo& d : GetDispatches(*lib.library)) n += d.name.find("Update H0") != std::string::npos; return n; };
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &wind);
        size_t first = countH0();
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &wind);
        size_t second = countH0();
        Check(first > 0 && second == 0, "H0 dispatches with a NaN field: " + std::to_string(first) + " on the first call, " + std::to_string(second) + " when the settings repeat");
    }

    // Without validation: a non-finite time step counts as zero, non-finite disturbances are skipped, and the Local Waves water stays
    // as it is without a valid domain size
    {
        Library lib({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::NORMAL }, { SimulationType::LOCAL_WAVES, 0 } });
        WindWavesSimulationSettings wind = WindSettings(WindWavesSimulationQuality::NORMAL);
        LocalWavesSimulationSettings local = LocalSettings();
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &wind);
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);

        // Runs a step: the number of dispatches with a name containing "part", and whether all their constants are finite floats
        bool constantsFinite = true;
        auto step = [&](const char* part) {
            const DispatchDesc* dispatches = nullptr;
            uint32_t dispatchNum = 0;
            GetSimulationDispatches(*lib.library, dispatches, dispatchNum);

            size_t n = 0;
            constantsFinite = true;
            for (uint32_t i = 0; i < dispatchNum; i++)
            {
                if (!strstr(dispatches[i].name, part))
                    continue;

                n++;
                for (uint32_t offset = 0; offset + sizeof(float) <= dispatches[i].constantBufferDataSize; offset += sizeof(float))
                {
                    float value;
                    memcpy(&value, dispatches[i].constantBufferData + offset, sizeof(float));
                    constantsFinite = constantsFinite && std::isfinite(value);
                }
            }
            return n;
        };

        step("LocalWaves"); // clears the water

        local.deltaTime = std::nan("");
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);
        const size_t nanTimeEvolutions = step("Evolve");
        local.deltaTime = INFINITY;
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);
        const size_t infiniteTimeEvolutions = step("Evolve");
        Check(nanTimeEvolutions == 0 && infiniteTimeEvolutions == 0, "Local Waves steps with a NaN or infinite delta time leave the water as it is");

        const LocalWavesDisturbance disturbance = { { 1.0f, 2.0f }, 0.5f, 0.0f };
        AddLocalWavesDisturbances(*lib.library, &disturbance, 1);
        const size_t disturbedDispatches = step("LocalWaves");
        Check(disturbedDispatches > 0 && constantsFinite, "a disturbance in a step with an infinite delta time gives finite constants (" +
            std::to_string(disturbedDispatches) + " Local Waves dispatches)");

        local.deltaTime = 1.0 / 60.0;
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);
        const LocalWavesDisturbance invalidDisturbances[] =
        {
            { { 1.0f, 2.0f }, std::nanf(""), 0.0f },
            { { 1.0f, 2.0f }, 0.5f, INFINITY },
            { { std::nanf(""), 2.0f }, 0.5f, 0.0f },
            { { 1e30f, 2.0f }, 0.5f, 0.0f },
        };
        const Result added = AddLocalWavesDisturbances(*lib.library, invalidDisturbances, 4);
        Check(added == Result::SUCCESS && step("Add disturbances") == 0, "non-finite and far away disturbances are skipped");

        local.simulationDomainWorldspaceSize = 0.0f;
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);
        AddLocalWavesDisturbances(*lib.library, &disturbance, 1);
        const size_t zeroSizeEvolutions = step("Evolve");
        local.simulationDomainWorldspaceSize = std::nanf("");
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);
        AddLocalWavesDisturbances(*lib.library, &disturbance, 1);
        const size_t nanSizeEvolutions = step("Evolve");
        Check(zeroSizeEvolutions == 0 && nanSizeEvolutions == 0, "the Local Waves water stays as it is with a zero or NaN domain size, even with disturbances");

        wind.elapsedTime = std::nanf("");
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &wind);
        const size_t foamDispatches = step("foam");
        Check(foamDispatches == 8 && constantsFinite, "a NaN elapsed time gives finite constants to the " + std::to_string(foamDispatches) + " wind waves foam dispatches");
    }

    // The resources of every dispatch follow the descriptor ranges of its pipeline, one range after the other
    {
        Library lib({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::HIGH }, { SimulationType::LOCAL_WAVES, 0 } });
        WindWavesSimulationSettings wind = WindSettings(WindWavesSimulationQuality::HIGH);
        wind.readbackNum = 1;
        LocalWavesSimulationSettings local = LocalSettings();
        local.readbackNum = 1;
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &wind);
        SetSimulationSettings(*lib.library, SimulationType::LOCAL_WAVES, &local);

        const ImplementationDesc& implementation = GetImplementationDesc(*lib.library);
        const DispatchDesc* dispatches = nullptr;
        uint32_t dispatchNum = 0;
        GetSimulationDispatches(*lib.library, dispatches, dispatchNum);

        uint32_t mismatchNum = 0;
        for (uint32_t i = 0; i < dispatchNum; i++)
        {
            const DispatchDesc& dispatch = dispatches[i];
            const PipelineDesc& pipeline = implementation.pipelines[dispatch.pipelineIndex];

            uint32_t resource = 0;
            for (uint32_t range = 0; range < pipeline.descriptorRangeNum; range++)
            {
                for (uint32_t descriptor = 0; descriptor < pipeline.descriptorRanges[range].descriptorNum; descriptor++, resource++)
                    mismatchNum += resource >= dispatch.resourceNum || dispatch.resources[resource].stateNeeded != pipeline.descriptorRanges[range].descriptorType;
            }
            mismatchNum += resource != dispatch.resourceNum;
        }
        Check(dispatchNum > 0 && mismatchNum == 0, "the resources of the " + std::to_string(dispatchNum) + " dispatches follow the descriptor ranges of their pipelines");
    }

    // A failing allocator makes the functions that allocate return FAILURE without leaking, the other functions don't allocate
    {
        const SimulationDesc simulations[] =
        {
            { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::HIGH, SimulationBackend::CPU },
            { SimulationType::LOCAL_WAVES, (uint32_t)LocalWavesSimulationQuality::LOCAL_WAVES_256, SimulationBackend::GPU },
        };

        TestAllocator testAllocator;
        LibraryCreationDesc desc = {};
        desc.memoryAllocatorInterface = testAllocator.GetInterface();
        desc.requestedSimulations = simulations;
        desc.requestedSimulationsNum = 2;

        SimulationLibrary* library = nullptr;
        Check(CreateSimulationLibrary(desc, library) == Result::SUCCESS, "CreateSimulationLibrary with a counting allocator");
        const uint32_t creationAllocationNum = testAllocator.allocationNum;
        DestroySimulationLibrary(*library);
        Check(testAllocator.liveAllocationNum == 0, "the library frees its " + std::to_string(creationAllocationNum) + " creation allocations");

        // The debug containers of the MSVC STL allocate in their noexcept constructors, a failure there terminates the program
#if !defined(_MSC_VER) || _ITERATOR_DEBUG_LEVEL == 0
        uint32_t failures = 0, leaks = 0;
        for (uint32_t allowed = 0; allowed < creationAllocationNum; allowed++)
        {
            testAllocator.allocationsLeft = allowed;
            library = nullptr;
            failures += CreateSimulationLibrary(desc, library) == Result::FAILURE && library == nullptr;
            leaks += testAllocator.liveAllocationNum != 0;
            testAllocator.liveAllocationNum = 0;
        }
        Check(failures == creationAllocationNum && leaks == 0, "creation fails cleanly when any of its allocations fails: " + std::to_string(failures) + " of " +
            std::to_string(creationAllocationNum) + " return FAILURE, " + std::to_string(leaks) + " leak");
#else
        printf("skip: failing creation allocations, the debug containers of the MSVC STL terminate\n");
#endif

        LibraryCreationDesc halfDesc = desc;
        halfDesc.memoryAllocatorInterface.Free = nullptr;
        Check(CreateSimulationLibrary(halfDesc, library) == Result::INVALID_ARGUMENT, "an allocator with Allocate and without Free is rejected");

        testAllocator.allocationsLeft = UINT32_MAX;
        CreateSimulationLibrary(desc, library);

        WindWavesSimulationSettings wind = WindSettings(WindWavesSimulationQuality::HIGH);
        LocalWavesSimulationSettings local = LocalSettings();
        const LocalWavesDisturbance disturbance = { { 0.0f, 0.0f }, 0.5f, 0.0f };
        const float2 position = { 1.0f, 2.0f };
        float4 displacement = {};

        testAllocator.allocationsLeft = 0;
        const CPUStageDesc* stages = nullptr;
        uint32_t stageNum = 0;
        Check(SetSimulationSettings(*library, SimulationType::WIND_WAVES, &wind) == Result::SUCCESS && GetCPUSimulationStages(*library, stages, stageNum) == Result::FAILURE &&
            stageNum == 0, "the first CPU step fails when the Gauss maps can't be allocated");

        testAllocator.allocationsLeft = UINT32_MAX;
        const uint32_t beforeGauss = testAllocator.allocationNum;
        const Result firstStep = GetCPUSimulationStages(*library, stages, stageNum);
        const uint32_t gaussAllocationNum = testAllocator.allocationNum - beforeGauss;
        Check(firstStep == Result::SUCCESS && stageNum == 3, "the step succeeds once the allocations succeed (" + std::to_string(gaussAllocationNum) +
            " allocations for the Gauss maps)");

        const uint32_t beforeSteps = testAllocator.allocationNum;
        bool stepsSucceed = true;
        for (uint32_t step = 0; step < 3; step++)
        {
            if (step > 0)
            {
                wind.globalTime += wind.elapsedTime;
                stepsSucceed &= SetSimulationSettings(*library, SimulationType::WIND_WAVES, &wind) == Result::SUCCESS;
                stepsSucceed &= GetCPUSimulationStages(*library, stages, stageNum) == Result::SUCCESS;
            }

            for (uint32_t stage = 0; stage < stageNum; stage++)
                for (uint32_t task = 0; task < stages[stage].taskNum; task++)
                    stepsSucceed &= RunCPUSimulationTask(*library, stage, task) == Result::SUCCESS;

            const UploadDesc* uploads = nullptr;
            uint32_t uploadNum = 0;
            stepsSucceed &= GetSimulationUploads(*library, uploads, uploadNum) == Result::SUCCESS && uploadNum == 4;
            stepsSucceed &= QueryDisplacements(*library, SimulationType::WIND_WAVES, &position, &displacement, 1, 4) == Result::SUCCESS;

            stepsSucceed &= SetSimulationSettings(*library, SimulationType::LOCAL_WAVES, &local) == Result::SUCCESS;
            stepsSucceed &= AddLocalWavesDisturbances(*library, &disturbance, 1) == Result::SUCCESS;

            const DispatchDesc* dispatches = nullptr;
            uint32_t dispatchNum = 0;
            stepsSucceed &= GetSimulationDispatches(*library, dispatches, dispatchNum) == Result::SUCCESS && dispatchNum > 0;
        }
        PrecalculatedGaussData gauss = {};
        stepsSucceed &= GetGaussData(*library, SimulationType::WIND_WAVES, gauss) == Result::SUCCESS;
        const uint32_t stepAllocationNum = testAllocator.allocationNum - beforeSteps;
        Check(stepsSucceed && stepAllocationNum == 0, "3 simulation steps and GetGaussData succeed with " + std::to_string(stepAllocationNum) + " allocations");

        DestroySimulationLibrary(*library);
        Check(testAllocator.liveAllocationNum == 0, "no allocation is left after DestroySimulationLibrary");

        // The wind waves on the GPU record the most dispatches, a full disturbance queue the most disturbance dispatches
        SimulationDesc gpuSimulations[] = { simulations[0], simulations[1] };
        gpuSimulations[0].backend = SimulationBackend::GPU;
        desc.requestedSimulations = gpuSimulations;
        CreateSimulationLibrary(desc, library);

        wind = WindSettings(WindWavesSimulationQuality::HIGH);
        SetSimulationSettings(*library, SimulationType::WIND_WAVES, &wind);
        GetGaussData(*library, SimulationType::WIND_WAVES, gauss);
        const std::vector<LocalWavesDisturbance> manyDisturbances(30000, LocalWavesDisturbance{ { 0.3f, 0.3f }, 0.01f, 0.0f });

        const uint32_t beforeGPUSteps = testAllocator.allocationNum;
        bool gpuStepsSucceed = true;
        uint32_t maxDispatchNum = 0;
        for (uint32_t step = 0; step < 3; step++)
        {
            wind.globalTime += wind.elapsedTime;
            gpuStepsSucceed &= SetSimulationSettings(*library, SimulationType::WIND_WAVES, &wind) == Result::SUCCESS;
            gpuStepsSucceed &= SetSimulationSettings(*library, SimulationType::LOCAL_WAVES, &local) == Result::SUCCESS;
            if (step == 0)
                gpuStepsSucceed &= AddLocalWavesDisturbances(*library, manyDisturbances.data(), (uint32_t)manyDisturbances.size()) == Result::SUCCESS;

            const DispatchDesc* dispatches = nullptr;
            uint32_t dispatchNum = 0;
            gpuStepsSucceed &= GetSimulationDispatches(*library, dispatches, dispatchNum) == Result::SUCCESS;
            maxDispatchNum = std::max(maxDispatchNum, dispatchNum);
        }
        const uint32_t gpuStepAllocationNum = testAllocator.allocationNum - beforeGPUSteps;
        Check(gpuStepsSucceed && gpuStepAllocationNum == 0, "3 steps with the wind waves on the GPU and 30000 disturbances (" + std::to_string(maxDispatchNum) +
            " dispatches at most) with " + std::to_string(gpuStepAllocationNum) + " allocations");

        DestroySimulationLibrary(*library);
        Check(testAllocator.liveAllocationNum == 0, "no allocation is left after DestroySimulationLibrary with the wind waves on the GPU");
    }

    printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "PASSED", g_failures);
    return g_failures ? 1 : 0;
}
