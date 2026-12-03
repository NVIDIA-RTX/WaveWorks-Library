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

// Checks of the CPU backend of the wind waves, which need no GPU: the stages and the tasks, the uploads, and the simulation and query results

#include <WaveWorks.h>

#include "TestRuntime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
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

struct Library
{
    SimulationLibrary* library = nullptr;
    Result result = Result::FAILURE;

    explicit Library(std::vector<SimulationDesc> simulations)
    {
        LibraryCreationDesc desc = {};
        desc.requestedSimulations = simulations.data();
        desc.requestedSimulationsNum = (uint32_t)simulations.size();
        desc.enableValidation = true;
        result = CreateSimulationLibrary(desc, library);
        if (result != Result::SUCCESS)
            library = nullptr;
    }

    ~Library()
    {
        if (library)
            DestroySimulationLibrary(*library);
    }
};

static float HalfToFloat(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exponent = (h >> 10) & 0x1fu;
    const uint32_t mantissa = h & 0x3ffu;
    uint32_t bits;
    if (exponent == 0)
    {
        float f = std::ldexp((float)mantissa, -24);
        return sign ? -f : f;
    }
    else if (exponent == 31)
        bits = sign | 0x7f800000u | (mantissa << 13);
    else
        bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

enum class Order { FORWARD, REVERSE, THREADS };

struct StepResult
{
    uint32_t stageNum = 0;
    std::vector<uint32_t> taskNums;
    Result uploadResult = Result::FAILURE;
    std::vector<std::vector<uint16_t>> displacements;
    std::vector<uint32_t> resolutions;
};

static void RunTasks(SimulationLibrary& library, uint32_t stage, uint32_t taskNum, Order order, uint32_t threadNum)
{
    if (order == Order::THREADS && threadNum > 1)
    {
        std::atomic<uint32_t> next{ 0 };
        std::vector<std::thread> threads;
        for (uint32_t t = 0; t < threadNum; t++)
        {
            threads.emplace_back([&]()
            {
                for (uint32_t task = next++; task < taskNum; task = next++)
                    RunCPUSimulationTask(library, stage, task);
            });
        }
        for (std::thread& thread : threads)
            thread.join();
    }
    else
    {
        for (uint32_t i = 0; i < taskNum; i++)
            RunCPUSimulationTask(library, stage, order == Order::REVERSE ? taskNum - 1 - i : i);
    }
}

static StepResult RunStep(SimulationLibrary& library, Order order, uint32_t threadNum = 1)
{
    StepResult step;
    const CPUStageDesc* stages = nullptr;
    GetCPUSimulationStages(library, stages, step.stageNum);
    for (uint32_t s = 0; s < step.stageNum; s++)
    {
        step.taskNums.push_back(stages[s].taskNum);
        RunTasks(library, s, stages[s].taskNum, order, threadNum);
    }

    const UploadDesc* uploads = nullptr;
    uint32_t uploadNum = 0;
    step.uploadResult = GetSimulationUploads(library, uploads, uploadNum);
    const ImplementationDesc& impl = GetImplementationDesc(library);
    for (uint32_t i = 0; i < uploadNum; i++)
    {
        const ResourceDesc& resource = impl.permanentPool[uploads[i].indexInPool];
        const uint16_t* data = (const uint16_t*)uploads[i].data;
        step.displacements.emplace_back(data, data + uploads[i].rowPitch / 2 * resource.height);
        step.resolutions.push_back(resource.width);
    }
    return step;
}

static bool Contains(const char* name, const char* part)
{
    return name && strstr(name, part) != nullptr;
}

int main()
{
    ReportFailuresToConsole();

    const SimulationDesc cpuWind = { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::EXTREME, SimulationBackend::CPU };
    const SimulationDesc gpuWind = { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::EXTREME, SimulationBackend::GPU };

    // Creation
    {
        Library cpu({ cpuWind });
        Check(cpu.result == Result::SUCCESS, "wind waves with the CPU backend can be created");

        Library cpuLocal({ { SimulationType::LOCAL_WAVES, (uint32_t)LocalWavesSimulationQuality::LOCAL_WAVES_512, SimulationBackend::CPU } });
        Check(cpuLocal.result == Result::INVALID_ARGUMENT, "local waves with the CPU backend are rejected with INVALID_ARGUMENT");

        Library badBackend({ { SimulationType::WIND_WAVES, (uint32_t)WindWavesSimulationQuality::EXTREME, (SimulationBackend)7 } });
        Check(badBackend.result == Result::INVALID_ARGUMENT, "an unknown backend is rejected with INVALID_ARGUMENT");

        Library mixed({ cpuWind, { SimulationType::LOCAL_WAVES, (uint32_t)LocalWavesSimulationQuality::LOCAL_WAVES_512 } });
        Check(mixed.result == Result::SUCCESS, "CPU wind waves and GPU local waves can share a library");
        if (mixed.library)
        {
            const CPUStageDesc* stages = nullptr;
            uint32_t stageNum = 0;
            WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::EXTREME);
            SetSimulationSettings(*mixed.library, SimulationType::WIND_WAVES, &settings);
            GetCPUSimulationStages(*mixed.library, stages, stageNum);
            Check(stageNum == 3, "the mixed library has the 3 wind waves stages, got " + std::to_string(stageNum));
        }

        Library gpuOnly({ gpuWind });
        const CPUStageDesc* stages = nullptr;
        uint32_t stageNum = 1;
        Result result = GetCPUSimulationStages(*gpuOnly.library, stages, stageNum);
        const UploadDesc* uploads = nullptr;
        uint32_t uploadNum = 1;
        Result uploadResult = GetSimulationUploads(*gpuOnly.library, uploads, uploadNum);
        Check(result == Result::SUCCESS && stageNum == 0 && uploadResult == Result::SUCCESS && uploadNum == 0,
            "a library without CPU simulations has no stages and no uploads");
    }

    // Pipelines, pools and dispatches of the CPU backend
    {
        Library cpu({ cpuWind });
        Library gpu({ gpuWind });
        const ImplementationDesc& cpuImpl = GetImplementationDesc(*cpu.library);
        const ImplementationDesc& gpuImpl = GetImplementationDesc(*gpu.library);

        bool noFFTPipelines = true;
        for (uint32_t i = 0; i < cpuImpl.pipelineNum; i++)
        {
            const char* name = cpuImpl.pipelines[i].shaderFileName;
            noFFTPipelines &= !Contains(name, "UpdateOmega") && !Contains(name, "UpdateH0") && !Contains(name, "UpdateHtAndRows") && !Contains(name, "UpdateColumns");
        }
        Check(cpuImpl.pipelineNum == 16 && gpuImpl.pipelineNum == 32 && noFFTPipelines,
            "the CPU backend leaves out the 16 FFT pipelines: " + std::to_string(cpuImpl.pipelineNum) + " pipelines, GPU " + std::to_string(gpuImpl.pipelineNum));

        bool noFFTBuffers = true;
        uint32_t displacementTextures = 0;
        for (uint32_t i = 0; i < cpuImpl.permanentPoolSize; i++)
        {
            const char* name = cpuImpl.permanentPool[i].name;
            noFFTBuffers &= !Contains(name, "Omega") && !Contains(name, "H0") && !Contains(name, "HT") && !Contains(name, "DT");
            displacementTextures += Contains(name, "Displacements texture") ? 1 : 0;
        }
        Check(cpuImpl.permanentPoolSize == 16 && gpuImpl.permanentPoolSize == 32 && noFFTBuffers && displacementTextures == 4,
            "the CPU backend leaves out the FFT buffers: " + std::to_string(cpuImpl.permanentPoolSize) + " permanent resources, GPU " + std::to_string(gpuImpl.permanentPoolSize));

        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::EXTREME);
        SetSimulationSettings(*cpu.library, SimulationType::WIND_WAVES, &settings);
        SetSimulationSettings(*gpu.library, SimulationType::WIND_WAVES, &settings);

        const DispatchDesc* dispatches = nullptr;
        uint32_t cpuDispatchNum = 0, gpuDispatchNum = 0;
        GetSimulationDispatches(*cpu.library, dispatches, cpuDispatchNum);
        bool noFFTDispatches = true;
        std::vector<std::string> cpuNames;
        for (uint32_t i = 0; i < cpuDispatchNum; i++)
        {
            noFFTDispatches &= !Contains(dispatches[i].name, "Omega") && !Contains(dispatches[i].name, "H0") && !Contains(dispatches[i].name, "Ht") && !Contains(dispatches[i].name, "FFT");
            noFFTDispatches &= dispatches[i].pipelineIndex < cpuImpl.pipelineNum;
            cpuNames.push_back(dispatches[i].name ? dispatches[i].name : "");
        }
        GetSimulationDispatches(*gpu.library, dispatches, gpuDispatchNum);
        std::vector<std::string> gpuTail;
        for (uint32_t i = 16; i < gpuDispatchNum; i++)
            gpuTail.push_back(dispatches[i].name ? dispatches[i].name : "");
        Check(cpuDispatchNum == 15 && gpuDispatchNum == 31 && noFFTDispatches && cpuNames == gpuTail,
            "the CPU backend records the GPU dispatches after the FFT: " + std::to_string(cpuDispatchNum) + " dispatches, GPU " + std::to_string(gpuDispatchNum));
    }

    // Stages, tasks and uploads
    {
        Library lib({ cpuWind });
        SimulationLibrary& library = *lib.library;
        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::EXTREME);
        SetSimulationSettings(library, SimulationType::WIND_WAVES, &settings);

        const UploadDesc* uploads = nullptr;
        uint32_t uploadNum = 0;
        Check(GetSimulationUploads(library, uploads, uploadNum) == Result::NOT_READY && uploadNum == 0, "no uploads before the first CPU step");

        const CPUStageDesc* stages = nullptr;
        uint32_t stageNum = 0;
        GetCPUSimulationStages(library, stages, stageNum);
        Check(stageNum == 3 && stages[0].taskNum == 44 && stages[1].taskNum == 44 && stages[2].taskNum == 80,
            "the first step has the H0, rows and columns stages with 44, 44 and 80 tasks: " + std::to_string(stageNum) + " stages");
        for (uint32_t s = 0; s < stageNum; s++)
            printf("      stage %u: %s, %u tasks\n", s, stages[s].name, stages[s].taskNum);

        Check(RunCPUSimulationTask(library, stageNum, 0) == Result::INVALID_ARGUMENT && RunCPUSimulationTask(library, 0, stages[0].taskNum) == Result::INVALID_ARGUMENT,
            "out of range stages and tasks are rejected with INVALID_ARGUMENT");

        Check(GetSimulationUploads(library, uploads, uploadNum) == Result::NOT_READY, "no uploads before the tasks run");
        for (uint32_t s = 0; s < stageNum; s++)
        {
            const uint32_t taskNum = stages[s].taskNum;
            for (uint32_t t = 0; t < taskNum; t++)
            {
                if (s == stageNum - 1 && t == taskNum - 1)
                    Check(GetSimulationUploads(library, uploads, uploadNum) == Result::NOT_READY, "no uploads while a task hasn't run");
                RunCPUSimulationTask(library, s, t);
            }
        }

        Result result = GetSimulationUploads(library, uploads, uploadNum);
        const ImplementationDesc& impl = GetImplementationDesc(library);
        bool uploadsMatchTextures = uploadNum == 4;
        for (uint32_t i = 0; i < uploadNum; i++)
        {
            const ResourceDesc& texture = impl.permanentPool[uploads[i].indexInPool];
            uploadsMatchTextures &= uploads[i].type == ResourceType::PERMANENT_POOL && Contains(texture.name, "Displacements texture") &&
                texture.format == Format::RGBA16_SFLOAT && uploads[i].rowPitch == texture.width * 8u && uploads[i].data != nullptr && uploads[i].mipLevel == 0;
            printf("      upload %u: %s -> permanent %u (%ux%u), row pitch %u\n", i, uploads[i].name, uploads[i].indexInPool, texture.width, texture.height, uploads[i].rowPitch);
        }
        Check(result == Result::SUCCESS && uploadsMatchTextures, "4 uploads into the displacement textures of the cascades once all the tasks have run");

        GetCPUSimulationStages(library, stages, stageNum);
        Check(stageNum == 2 && Contains(stages[0].name, "rows") && Contains(stages[1].name, "columns"), "the next step skips the H0 stage: " + std::to_string(stageNum) + " stages");

        settings.baseSpectrumSettings.windSpeed = 6.0f;
        SetSimulationSettings(library, SimulationType::WIND_WAVES, &settings);
        GetCPUSimulationStages(library, stages, stageNum);
        Check(stageNum == 3, "a spectrum change brings the H0 stage back: " + std::to_string(stageNum) + " stages");
    }

    // The results don't depend on the order of the tasks nor on the threads
    {
        Library lib({ cpuWind });
        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::EXTREME);
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);

        StepResult forward = RunStep(*lib.library, Order::FORWARD);
        StepResult reverse = RunStep(*lib.library, Order::REVERSE);
        StepResult threads = RunStep(*lib.library, Order::THREADS, 8);
        Check(forward.uploadResult == Result::SUCCESS && forward.displacements == reverse.displacements && forward.displacements == threads.displacements,
            "the displacements are bit identical with the tasks in order, in reverse order and on 8 threads");

        // Sanity of the output: finite, zero mean, heights in a plausible range, and lateral displacements in x and y
        for (size_t c = 0; c < forward.displacements.size(); c++)
        {
            const std::vector<uint16_t>& texels = forward.displacements[c];
            const size_t texelNum = texels.size() / 4;
            double sum[3] = {}, sumSq[3] = {};
            bool finite = true;
            float maxAbs = 0.0f;
            bool wIsZero = true;
            for (size_t i = 0; i < texelNum; i++)
            {
                for (int ch = 0; ch < 3; ch++)
                {
                    const float v = HalfToFloat(texels[4 * i + ch]);
                    finite &= std::isfinite(v);
                    sum[ch] += v;
                    sumSq[ch] += (double)v * v;
                    maxAbs = std::max(maxAbs, std::fabs(v));
                }
                wIsZero &= texels[4 * i + 3] == 0;
            }
            const double meanZ = sum[2] / texelNum;
            const double rms[3] = { std::sqrt(sumSq[0] / texelNum), std::sqrt(sumSq[1] / texelNum), std::sqrt(sumSq[2] / texelNum) };
            char line[256];
            snprintf(line, sizeof(line), "cascade %zu (%u^2): finite, w = 0, mean height %.2e m, rms x/y/z %.4f / %.4f / %.4f m, max |d| %.3f m",
                c, forward.resolutions[c], meanZ, rms[0], rms[1], rms[2], maxAbs);
            Check(finite && wIsZero && std::fabs(meanZ) < 1e-3 && rms[2] > 0.0 && maxAbs < 50.0f, line);
        }

        // Time moves the waves
        settings.globalTime += 0.5;
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);
        StepResult later = RunStep(*lib.library, Order::FORWARD);
        Check(later.displacements != forward.displacements, "the displacements change with the time");
    }

    // Every quality: the cascade resolutions of the uploads, and finite results
    {
        const WindWavesSimulationQuality qualities[] = { WindWavesSimulationQuality::NORMAL, WindWavesSimulationQuality::HIGH, WindWavesSimulationQuality::EXTREME };
        const std::vector<uint32_t> expected[] = { { 128, 128, 128, 128 }, { 256, 256, 256, 256 }, { 256, 256, 256, 512 } };
        for (uint32_t q = 0; q < 3; q++)
        {
            Library lib({ { SimulationType::WIND_WAVES, (uint32_t)qualities[q], SimulationBackend::CPU } });
            WindWavesSimulationSettings settings = WindSettings(qualities[q]);
            SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);
            StepResult step = RunStep(*lib.library, Order::THREADS, 4);

            bool finite = true;
            for (const std::vector<uint16_t>& texels : step.displacements)
                for (uint16_t t : texels)
                    finite &= std::isfinite(HalfToFloat(t));

            std::string sizes;
            for (uint32_t r : step.resolutions)
                sizes += std::to_string(r) + " ";
            Check(step.uploadResult == Result::SUCCESS && step.resolutions == expected[q] && finite, "quality " + std::to_string(q) + ": uploads of " + sizes + "with finite displacements");
        }
    }

    // QueryDisplacements
    {
        // Positions of the sample's marker grid, and far away ones
        std::vector<float2> positions;
        for (int j = 0; j < 64; j++)
            for (int i = 0; i < 64; i++)
                positions.push_back({ -64.0f + 2.0f * i, -64.0f + 2.0f * j });
        for (int i = 0; i < 256; i++)
            positions.push_back({ 10000.0f + 37.3f * i, -7300.0f + 11.9f * i });
        const uint32_t positionNum = (uint32_t)positions.size();
        std::vector<float4> results(positionNum);

        Library gpu({ gpuWind });
        Check(QueryDisplacements(*gpu.library, SimulationType::WIND_WAVES, positions.data(), results.data(), positionNum, 0) == Result::INVALID_ARGUMENT,
            "queries need the CPU backend: INVALID_ARGUMENT with the GPU backend");

        Library lib({ cpuWind });
        SimulationLibrary& library = *lib.library;
        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::EXTREME);
        SetSimulationSettings(library, SimulationType::WIND_WAVES, &settings);

        Check(QueryDisplacements(library, SimulationType::WIND_WAVES, positions.data(), results.data(), positionNum, 0) == Result::NOT_READY, "no queries before the first CPU step");
        Check(QueryDisplacements(library, SimulationType::LOCAL_WAVES, positions.data(), results.data(), positionNum, 0) == Result::INVALID_ARGUMENT, "no queries of a simulation the library doesn't have");
        Check(QueryDisplacements(library, SimulationType::WIND_WAVES, nullptr, results.data(), positionNum, 0) == Result::INVALID_ARGUMENT, "null positions are rejected");

        StepResult step = RunStep(library, Order::FORWARD);
        const float2 nanPosition = { NAN, 0.0f };
        float4 nanResult = {};
        Check(QueryDisplacements(library, SimulationType::WIND_WAVES, &nanPosition, &nanResult, 1, 0) == Result::INVALID_ARGUMENT, "validation rejects non-finite positions");

        // An independent reference in double precision, from the uploaded displacements and the public cascade UV scales and offsets
        const OutputDetails details = GetOutputDetails(library, cpuWind);
        const double uvScales[4] = { details.cascade0UVScale, details.cascade1UVScale, details.cascade2UVScale, details.cascade3UVScale };
        const double uvOffsets[4] = { details.cascade0UVOffset, details.cascade1UVOffset, details.cascade2UVOffset, details.cascade3UVOffset };
        auto referenceDisplacement = [&](double px, double py, double d[3])
        {
            d[0] = d[1] = d[2] = 0.0;
            for (int c = 0; c < 4; c++)
            {
                const double u0 = px * uvScales[c] + uvOffsets[c];
                const double v0 = py * uvScales[c] + uvOffsets[c];
                const double u = u0 + settings.uvWarpingAmplitude * std::cos(v0 * settings.uvWarpingFrequency);
                const double v = v0 + settings.uvWarpingAmplitude * std::sin(u0 * settings.uvWarpingFrequency);
                const int n = (int)step.resolutions[c];
                const double x = (u - std::floor(u)) * n - 0.5, y = (v - std::floor(v)) * n - 0.5;
                const int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
                const double fx = x - x0, fy = y - y0;
                const std::vector<uint16_t>& texels = step.displacements[c];
                auto texel = [&](int tx, int ty, int ch) { return (double)HalfToFloat(texels[4 * (((ty % n + n) % n) * n + ((tx % n + n) % n)) + ch]); };
                for (int ch = 0; ch < 3; ch++)
                    d[ch] += (1 - fy) * ((1 - fx) * texel(x0, y0, ch) + fx * texel(x0 + 1, y0, ch)) + fy * ((1 - fx) * texel(x0, y0 + 1, ch) + fx * texel(x0 + 1, y0 + 1, ch));
            }
        };
        auto referenceQuery = [&](float2 p, uint32_t iterations)
        {
            double q[2] = { p.x, p.y }, d[3];
            for (uint32_t it = 0; it < iterations; it++)
            {
                referenceDisplacement(q[0], q[1], d);
                q[0] = p.x - d[0];
                q[1] = p.y - d[1];
            }
            referenceDisplacement(q[0], q[1], d);
            return float4{ (float)d[0], (float)d[1], (float)d[2], (float)std::hypot(q[0] + d[0] - p.x, q[1] + d[1] - p.y) };
        };

        double maxWWithoutIterations = 0.0;
        for (uint32_t iterations : { 0u, 4u, 16u })
        {
            Result result = QueryDisplacements(library, SimulationType::WIND_WAVES, positions.data(), results.data(), positionNum, iterations);
            double maxDifference = 0.0, maxDifferenceFar = 0.0, maxW = 0.0, maxWError = 0.0;
            for (uint32_t i = 0; i < positionNum; i++)
            {
                const float4 reference = referenceQuery(positions[i], iterations);
                const double difference = std::max({ std::fabs(results[i].x - reference.x), std::fabs(results[i].y - reference.y), std::fabs(results[i].z - reference.z) });
                (i < 4096 ? maxDifference : maxDifferenceFar) = std::max(i < 4096 ? maxDifference : maxDifferenceFar, difference);
                if (i < 4096)
                {
                    maxW = std::max(maxW, (double)results[i].w);
                    if (iterations == 0)
                        maxWError = std::max(maxWError, (double)std::fabs(results[i].w - std::hypot(results[i].x, results[i].y)));
                }
            }
            char line[256];
            snprintf(line, sizeof(line), "%u iterations: matches the double precision reference within %.2e m near the origin and %.2e m 10 km away; largest w near the origin %.4f m",
                iterations, maxDifference, maxDifferenceFar, maxW);
            Check(result == Result::SUCCESS && maxDifference < 1e-4 && maxDifferenceFar < 1e-2, line);
            if (iterations == 0)
            {
                maxWWithoutIterations = maxW;
                Check(maxWError < 1e-5, "without iterations, w is the length of the lateral displacement");
            }
            else
                Check(maxW < 0.1 * maxWWithoutIterations, "the iterations bring the surface point found closer to the position than a tenth of the lateral displacement");
        }

        // Concurrent queries of slices give the same results as one query
        std::vector<float4> threaded(positionNum);
        std::vector<std::thread> threads;
        const uint32_t slice = (positionNum + 7) / 8;
        for (uint32_t t = 0; t < 8; t++)
        {
            threads.emplace_back([&, t]()
            {
                const uint32_t first = t * slice;
                const uint32_t num = std::min(slice, positionNum - first);
                QueryDisplacements(library, SimulationType::WIND_WAVES, positions.data() + first, threaded.data() + first, num, 4);
            });
        }
        for (std::thread& thread : threads)
            thread.join();
        QueryDisplacements(library, SimulationType::WIND_WAVES, positions.data(), results.data(), positionNum, 4);
        Check(memcmp(threaded.data(), results.data(), positionNum * sizeof(float4)) == 0, "queries from 8 threads at once give bit identical results");

        // Queries during a step are refused: the displacements are being overwritten
        const CPUStageDesc* stages = nullptr;
        uint32_t stageNum = 0;
        GetCPUSimulationStages(library, stages, stageNum);
        Check(QueryDisplacements(library, SimulationType::WIND_WAVES, positions.data(), results.data(), positionNum, 0) == Result::NOT_READY, "no queries while the tasks of a step haven't run");

        // Timing
        for (uint32_t s = 0; s < stageNum; s++)
            for (uint32_t t = 0; t < stages[s].taskNum; t++)
                RunCPUSimulationTask(library, s, t);
        for (uint32_t iterations : { 0u, 4u })
        {
            const int repeats = 20;
            auto start = std::chrono::high_resolution_clock::now();
            for (int r = 0; r < repeats; r++)
                QueryDisplacements(library, SimulationType::WIND_WAVES, positions.data(), results.data(), 4096, iterations);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start).count() / repeats;
            printf("time: 4096 queries with %u iterations on 1 thread: %.3f ms (%.0f ns per query)\n", iterations, ms, ms * 1e6 / 4096);
        }
    }

    // Timing of a step at EXTREME, without the H0 stage
    {
        Library lib({ cpuWind });
        WindWavesSimulationSettings settings = WindSettings(WindWavesSimulationQuality::EXTREME);
        SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);
        RunStep(*lib.library, Order::FORWARD);

        // Single threaded, stage by stage: the sample measures the step on its thread pool
        const int steps = 30;
        double stageMs[3] = {};
        uint32_t stageNum = 0;
        for (int i = 0; i < steps; i++)
        {
            settings.globalTime += 1.0 / 60.0;
            SetSimulationSettings(*lib.library, SimulationType::WIND_WAVES, &settings);
            const CPUStageDesc* stages = nullptr;
            GetCPUSimulationStages(*lib.library, stages, stageNum);
            for (uint32_t s = 0; s < stageNum && s < 3; s++)
            {
                auto start = std::chrono::high_resolution_clock::now();
                for (uint32_t t = 0; t < stages[s].taskNum; t++)
                    RunCPUSimulationTask(*lib.library, s, t);
                stageMs[s] += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start).count();
            }
        }
        printf("time: EXTREME step on 1 thread: rows %.2f ms, columns %.2f ms, total %.2f ms\n", stageMs[0] / steps, stageMs[1] / steps, (stageMs[0] + stageMs[1]) / steps);
    }

    printf("%d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
