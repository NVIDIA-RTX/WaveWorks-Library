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
#include <algorithm> // std::min
#include <string.h> // mem***

namespace WaveWorks
{
     //
     // Convenience functions
     //

    inline uint32_t ToInt(WindWavesSimulationQuality q)
    {
        switch (q)
        {
        case WindWavesSimulationQuality::NORMAL: return kMaxCascadeFFTResolution / 4;
        case WindWavesSimulationQuality::HIGH: return kMaxCascadeFFTResolution / 2;
        case WindWavesSimulationQuality::EXTREME: return kMaxCascadeFFTResolution;
        default: return kMaxCascadeFFTResolution;
        }
    }

    // The FFT resolutions come from "quality", not from globalSettings.simulationQuality: the settings can ask for another quality
    // than the resources were allocated for until the library is recreated
    void InitDetailedWindWavesSimulationParams(const WindWavesSimulationSettings& globalSettings, WindWavesSimulationQuality quality, WindWavesDetailedSimulationParameters& detailedParams)
    {
        // A negative speed would underflow the index into the Beaufort tables
        const float beaufort = std::max(globalSettings.baseSpectrumSettings.windSpeed, 0.0f);
        uint32_t beaufortInteger = (uint32_t)floorf(beaufort);
        float beaufortFractional = beaufort - floorf(beaufort);
        const uint32_t fftResolution = ToInt(quality);

        // doing piece-wise linear interpolation between predefined values
        // and extrapolating last linear segment to higher Beaufort values
        if (beaufortInteger > 11)
        {
            beaufortInteger = 11;
            beaufortFractional = beaufort - 11;
        }

        if (globalSettings.useBeaufortScale)
        {
            detailedParams.foamWhitecapsThreshold = BeaufortFoamWhitecapsThreshold[beaufortInteger] + beaufortFractional * (BeaufortFoamWhitecapsThreshold[beaufortInteger + 1] - BeaufortFoamWhitecapsThreshold[beaufortInteger]);
        }
        else
        {
            detailedParams.foamWhitecapsThreshold = globalSettings.foamSettings.foamWhitecapsThreshold;
        }
        detailedParams.foamWhitecapsThreshold /= 0.5f * (1.0f + log2(1.0f + globalSettings.simulationPeriod / 1000.0f)); // an attempt to make whitecaps invariant wrt simulation period (Beaufort table is optimized for simulationPeriod=1000m)

        for (uint32_t i = 0; i < kMaxNumCascades; i++)
        {
            bool isMostDetailedCascade = (i == (kMaxNumCascades - 1)) ? true : false;
            uint32_t cascadeFFTResolution = isMostDetailedCascade ? fftResolution : std::min(fftResolution, kLODCascadeFFTResolution);

            detailedParams.cascades[i].simulationPeriod = globalSettings.simulationPeriod / pow(kCascadeScale, (float)i);
            detailedParams.cascades[i].fftResolution = cascadeFFTResolution;

            detailedParams.cascades[i].uvWarpingAmplitude = globalSettings.uvWarpingAmplitude;
            detailedParams.cascades[i].uvWarpingFrequency = globalSettings.uvWarpingFrequency;

            detailedParams.cascades[i].baseSpectrumSettings = globalSettings.baseSpectrumSettings;
            detailedParams.cascades[i].swellSpectrumSettings = globalSettings.swellSpectrumSettings;

            detailedParams.cascades[i].baseSpectrumSettings.windDistance *= 1000.0f; // JONSWAP spectrum formulas rely on fetch expressed in meters while we take input in km
            detailedParams.cascades[i].swellSpectrumSettings.windDistance *= 1000.0f;

            detailedParams.cascades[i].foamSpreadSpeed = globalSettings.foamSettings.foamSpreadSpeed;
            detailedParams.cascades[i].foamRetentionPerSecond = globalSettings.foamSettings.foamRetentionPerSecond;
            detailedParams.cascades[i].foamGenerationRate = globalSettings.foamSettings.foamGenerationRate;
            detailedParams.cascades[i].foamGenerationThreshold = globalSettings.foamSettings.foamGenerationThreshold;

            detailedParams.cascades[i].lateralMultiplier = globalSettings.lateralMultiplier;

            if (globalSettings.useBeaufortScale)
            {
                // Doing piece-wise linear interpolation between values predefined by Beaufort scale
                detailedParams.cascades[i].lateralMultiplier = BeaufortChoppiness[beaufortInteger] + beaufortFractional * (BeaufortChoppiness[beaufortInteger + 1] - BeaufortChoppiness[beaufortInteger]);
                detailedParams.cascades[i].baseSpectrumSettings.amplitudeMultiplier = BeaufortAmplitude[beaufortInteger] + beaufortFractional * (BeaufortAmplitude[beaufortInteger + 1] - BeaufortAmplitude[beaufortInteger]);
                detailedParams.cascades[i].baseSpectrumSettings.windSpeed = BeaufortWindSpeed[beaufortInteger] + beaufortFractional * (BeaufortWindSpeed[beaufortInteger + 1] - BeaufortWindSpeed[beaufortInteger]);
                detailedParams.cascades[i].baseSpectrumSettings.windDistance = BeaufortWindDistance[beaufortInteger] + beaufortFractional * (BeaufortWindDistance[beaufortInteger + 1] - BeaufortWindDistance[beaufortInteger]);
                detailedParams.cascades[i].baseSpectrumSettings.spectrumPeaking = BeaufortSpectrumPeaking[beaufortInteger] + beaufortFractional * (BeaufortSpectrumPeaking[beaufortInteger + 1] - BeaufortSpectrumPeaking[beaufortInteger]);
                detailedParams.cascades[i].foamGenerationThreshold = BeaufortFoamGenerationThreshold[beaufortInteger] + beaufortFractional * (BeaufortFoamGenerationThreshold[beaufortInteger + 1] - BeaufortFoamGenerationThreshold[beaufortInteger]);
                detailedParams.cascades[i].foamGenerationRate = BeaufortFoamGenerationRate[beaufortInteger] + beaufortFractional * (BeaufortFoamGenerationRate[beaufortInteger + 1] - BeaufortFoamGenerationRate[beaufortInteger]);
                detailedParams.cascades[i].foamSpreadSpeed = BeaufortFoamSpreadSpeed[beaufortInteger] + beaufortFractional * (BeaufortFoamSpreadSpeed[beaufortInteger + 1] - BeaufortFoamSpreadSpeed[beaufortInteger]);
                detailedParams.cascades[i].foamRetentionPerSecond = BeaufortFoamRetentionPerSecond[beaufortInteger] + beaufortFractional * (BeaufortFoamRetentionPerSecond[beaufortInteger + 1] - BeaufortFoamRetentionPerSecond[beaufortInteger]);

            }

            // Windowing params to ensure we do not overlap wavelengths in different cascades

            if (isMostDetailedCascade)
            {
                // Allow all high frequencies in most detailed level
                detailedParams.cascades[i].windowOut = float(detailedParams.cascades[i].fftResolution);
            }
            else
            {
                detailedParams.cascades[i].windowOut = kLODCascadeMaxWaveNumber;
            }

            if (i > 0)
            {
                // Match the 'in' on this cascade to the 'out' on the previous
                detailedParams.cascades[i].windowIn = detailedParams.cascades[i - 1].windowOut * detailedParams.cascades[i].simulationPeriod / detailedParams.cascades[i - 1].simulationPeriod;
            }
            else
            {
                // This is the biggest cascade in world space, so we cover all the frequencies at the low end
                detailedParams.cascades[i].windowIn = 0.f;
            }

        }
    }

    void powerOf2(uint32_t N, uint32_t* outM, uint32_t* outTwoPowM)
    {
        uint32_t nn = 1;
        uint32_t mm = 0;
        while (nn < N)
        {
            nn <<= 1;
            ++mm;
        }
        *outM = mm;
        *outTwoPowM = nn;
    }

    // XOR shift random number generator, starting from the same state every time so that the Gauss maps never change
    struct GaussGenerator
    {
        uint32_t x = 123456789;
        uint32_t y = 362436069;
        uint32_t z = 521288629;
        uint32_t w = 88675123;

        uint32_t Next()
        {
            uint32_t t = x ^ (x << 11);
            x = y;
            y = z;
            z = w;
            return w = w ^ (w >> 19) ^ (t ^ (t >> 8));
        }

        // In [0, 1], the float rounding of the largest numbers gives 1
        float Uniform01()
        {
            return (float)Next() / 4294967296.0f;
        }

        // Gaussian random number with mean 0 and standard deviation 1
        float Gauss()
        {
            float u1 = Uniform01();
            float u2 = Uniform01();
            if (u1 < 1e-6f)
                u1 = 1e-6f;
            return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * kPi * u2);
        }
    };

    void initGaussData(float2* pOutGauss)
    {
        GaussGenerator generator;
        // Skipping the first number keeps the Gauss maps, and so the wave patterns, identical to the earlier versions
        generator.Next();
        for (uint32_t i = 0; i <= kMaxCascadeFFTResolution; i++)
        {
            for (uint32_t j = 0; j <= kMaxCascadeFFTResolution; j++)
            {
                const uint32_t ix = i * (kMaxCascadeFFTResolution + 4) + j;
                pOutGauss[ix].x = generator.Gauss();
                pOutGauss[ix].y = generator.Gauss();
            }
        }
    }

    OutputDetails WaveWorksImpl::GetOutputDetails_WindWaves(WindWavesSimulationQuality quality) const
    {
        const SimulationData* simulationData = FindSimulation(SimulationType::WIND_WAVES);
        if (!simulationData)
            return {};

        const WindWavesSimulationSettings& settings = simulationData->settings.windWavesSettings;

        WindWavesDetailedSimulationParameters detailedParams = {};
        InitDetailedWindWavesSimulationParams(settings, quality, detailedParams);

        OutputDetails details = {};
        details.width = ToInt(quality);
        details.height = ToInt(quality);
        details.numArraySlices = kMaxNumCascades;

        details.foamWhitecapsThreshold = detailedParams.foamWhitecapsThreshold;

        uint32_t mips;
        uint32_t tp;
        powerOf2(ToInt(quality), &mips, &tp);

        details.numMipLevels = mips + 1;
        details.cascade0UVScale = 1.0f / detailedParams.cascades[0].simulationPeriod;
        details.cascade1UVScale = 1.0f / detailedParams.cascades[1].simulationPeriod;
        details.cascade2UVScale = 1.0f / detailedParams.cascades[2].simulationPeriod;
        details.cascade3UVScale = 1.0f / detailedParams.cascades[3].simulationPeriod;
        details.cascade0UVOffset = 0.5f / detailedParams.cascades[0].fftResolution;
        details.cascade1UVOffset = 0.5f / detailedParams.cascades[1].fftResolution;
        details.cascade2UVOffset = 0.5f / detailedParams.cascades[2].fftResolution;
        details.cascade3UVOffset = 0.5f / detailedParams.cascades[3].fftResolution;
        details.cascadeToCascadeScale = kCascadeScale;

        // Calculating m0 (integral, or area under Pierson-Moskowitz spectrum, as JONSWAP is PM spectrum with peakedness = 1), 
        // using cascade #0 data since it is same in all the cascades
        // The integral is analytical
        float v = std::max(detailedParams.cascades[0].baseSpectrumSettings.windSpeed, 0.0001f);
        float d = std::max(detailedParams.cascades[0].baseSpectrumSettings.windDistance, 0.0001f);
        float baseOmegaP = 22.0f * pow(9.81f * 9.81f / (v * d), 0.33f);
        float baseAlpha = 0.076f * powf(v * v / (d * 9.81f), 0.22f);
        float baseM0 = 0.25f * baseAlpha * 9.81f * 9.81f / powf(baseOmegaP, 4.0f);

        // Dividing by JONSWAP / PM normalization factor (we do not normalize JONSWAP to PM for displacements, 
        // so we must use inverted normalization factor for estimating max displacements)
        // This will overestimate Hs in case peakedness > 1, as not the entire PM spectrum is peaked but just the area around omega_p
        // But overestimation is what we need here
        baseM0 /= (1.0f - 0.287f * log(detailedParams.cascades[0].baseSpectrumSettings.spectrumPeaking));

        // Repeating the same calculations for swell spectrum
        v = std::max(detailedParams.cascades[0].swellSpectrumSettings.windSpeed, 0.0001f);
        d = std::max(detailedParams.cascades[0].swellSpectrumSettings.windDistance, 0.0001f);
        float swellOmegaP = 22.0f * pow(9.81f * 9.81f / (d * v), 0.33f);
        float swellAlpha = 0.076f * powf(v * v / (d * 9.81f), 0.22f);
        float swellM0 = 0.25f * swellAlpha * 9.81f * 9.81f / powf(swellOmegaP, 4.0f);
        swellM0 /= (1.0f - 0.287f * log(detailedParams.cascades[0].swellSpectrumSettings.spectrumPeaking));

        // Significant wave heights are calculated analytically from integrals 
        float baseHs = 4.0f * sqrt(baseM0);
        float swellHs = 4.0f * sqrt(swellM0);

        // Wave heights have Rayleigh distribution, so the probability to encounter wave higher than ~2x of Hs is ~1/2000, we're overestimating it further, using 3x multiplication
        details.maxDisplacementEstimate = 3.0f * (baseHs + swellHs);

        return details;
    }

    // The Gauss maps only depend on the quality the library was created with: they are generated once
    void WaveWorksImpl::InitGaussData_WindWaves(const WindWavesDetailedSimulationParameters& detailedParams)
    {
        if (!m_GaussMaps.empty())
            return;

        const uint32_t gaussWidth = kMaxCascadeFFTResolution + 4;

        // Generated at the largest resolution to keep the pseudo-randomness, each cascade takes a window around the center
        Vector<float2> fullGaussData(kGaussMapSize, float2{}, GetStdAllocator());
        initGaussData(fullGaussData.data());

        size_t gaussMapsSize = 0;
        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            const uint32_t resolution = detailedParams.cascades[cascadeNumber].fftResolution;
            m_GaussMapOffsets[cascadeNumber] = gaussMapsSize;
            m_GaussMapSize[cascadeNumber] = resolution * resolution * sizeof(float2);
            gaussMapsSize += resolution * resolution;
        }

        Vector<float2> gaussMaps(gaussMapsSize, float2{}, GetStdAllocator());
        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            const uint32_t resolution = detailedParams.cascades[cascadeNumber].fftResolution;
            const float2* source = fullGaussData.data() + ((kMaxCascadeFFTResolution - resolution) / 2) * (1 + gaussWidth);
            float2* destination = gaussMaps.data() + m_GaussMapOffsets[cascadeNumber];
            for (uint32_t i = 0; i < resolution; i++)
                memcpy(destination + i * resolution, source + i * gaussWidth, resolution * sizeof(float2));
        }

        m_GaussMaps.swap(gaussMaps);
    }

    // The spectrum of a cascade as the FFT simulation takes it, on the GPU and on the CPU
    struct WindWavesSpectrumConstants
    {
        float2 windDirection; // normalized
        float windSpeed;
        float windDistance;
        float windDependency;
        float smallWavesCutoffLength;
        float smallWavesCutoffPower;
        float spectrumPeaking;
        float linearScale;
    };

    struct WindWavesCascadeConstants
    {
        uint32_t fftResolution;
        float windowIn;
        float windowOut;
        float frequencyScale;
        float choppyScale;
        WindWavesSpectrumConstants base;
        WindWavesSpectrumConstants swell;
    };

    WindWavesSpectrumConstants GetSpectrumConstants_WindWaves(const SpectrumSettings& settings, float simulationPeriod)
    {
        WindWavesSpectrumConstants constants = {};

        float windDirectionLength = sqrtf(settings.windDirection.x * settings.windDirection.x + settings.windDirection.y * settings.windDirection.y);
        if (windDirectionLength > 0)
        {
            constants.windDirection.x = settings.windDirection.x / windDirectionLength;
            constants.windDirection.y = settings.windDirection.y / windDirectionLength;
        }
        else
        {
            constants.windDirection.x = 1.0f;
            constants.windDirection.y = 0.0f;
        }

        constants.windSpeed = settings.windSpeed;
        constants.windDistance = settings.windDistance;
        constants.windDependency = settings.windDependency;
        constants.smallWavesCutoffLength = settings.smallWavesCutoffLength;
        constants.smallWavesCutoffPower = settings.smallWavesCutoffPower;
        constants.spectrumPeaking = settings.spectrumPeaking;
        constants.linearScale = settings.amplitudeMultiplier / simulationPeriod;
        return constants;
    }

    WindWavesCascadeConstants GetCascadeConstants_WindWaves(const WindWavesDetailedSimulationParameters& detailedParams, uint32_t cascadeNumber)
    {
        const WindWavesDetailedSimulationParameters::Cascade& cascade = detailedParams.cascades[cascadeNumber];

        WindWavesCascadeConstants constants = {};
        constants.fftResolution = cascade.fftResolution;
        constants.windowIn = cascade.windowIn;
        constants.windowOut = cascade.windowOut;
        constants.frequencyScale = 2.0f * kPi / cascade.simulationPeriod;
        constants.choppyScale = cascade.lateralMultiplier;
        constants.base = GetSpectrumConstants_WindWaves(cascade.baseSpectrumSettings, cascade.simulationPeriod);
        constants.swell = GetSpectrumConstants_WindWaves(cascade.swellSpectrumSettings, cascade.simulationPeriod);
        return constants;
    }

    WindWavesFFTConstants GetFFTConstants_WindWaves(const WindWavesDetailedSimulationParameters& detailedParams, uint32_t cascadeNumber, double time)
    {
        const WindWavesCascadeConstants cascade = GetCascadeConstants_WindWaves(detailedParams, cascadeNumber);
        const uint32_t fftResolution = cascade.fftResolution;

        uint32_t _32minusLog2Resolution = 0;
        for (uint32_t i = 0; (1u << i) <= fftResolution; i++) _32minusLog2Resolution = 32 - i;

        uint32_t timeBits[2];
        memcpy(timeBits, &time, sizeof(double));

        WindWavesFFTConstants constants = {};
        constants.m_resolution = fftResolution;
        constants.m_resolution_plus_one = fftResolution + 1;
        constants.m_half_resolution = fftResolution / 2;
        constants.m_half_resolution_plus_one = (fftResolution / 2) + 1;
        constants.m_resolution_plus_one_squared_minus_one = (fftResolution + 1) * (fftResolution + 1) - 1;
        constants.m_32_minus_log2_resolution = _32minusLog2Resolution;
        constants.m_window_in = cascade.windowIn;
        constants.m_window_out = cascade.windowOut;
        constants.m_frequency_scale = cascade.frequencyScale;
        constants.m_choppy_scale = cascade.choppyScale;
        constants.m_double_time_low_bits = timeBits[0];
        constants.m_double_time_high_bits = timeBits[1];

        constants.m_base_wind_dir_x = cascade.base.windDirection.x;
        constants.m_base_wind_dir_y = cascade.base.windDirection.y;
        constants.m_base_wind_speed = cascade.base.windSpeed;
        constants.m_base_wind_distance = cascade.base.windDistance;
        constants.m_base_wind_dependency = cascade.base.windDependency;
        constants.m_base_small_waves_cutoff_length = cascade.base.smallWavesCutoffLength;
        constants.m_base_small_waves_cutoff_power = cascade.base.smallWavesCutoffPower;
        constants.m_base_spectrum_peaking = cascade.base.spectrumPeaking;
        constants.m_base_linear_scale = cascade.base.linearScale;

        constants.m_swell_wind_dir_x = cascade.swell.windDirection.x;
        constants.m_swell_wind_dir_y = cascade.swell.windDirection.y;
        constants.m_swell_wind_speed = cascade.swell.windSpeed;
        constants.m_swell_wind_distance = cascade.swell.windDistance;
        constants.m_swell_wind_dependency = cascade.swell.windDependency;
        constants.m_swell_small_waves_cutoff_length = cascade.swell.smallWavesCutoffLength;
        constants.m_swell_small_waves_cutoff_power = cascade.swell.smallWavesCutoffPower;
        constants.m_swell_spectrum_peaking = cascade.swell.spectrumPeaking;
        constants.m_swell_linear_scale = cascade.swell.linearScale;

        return constants;
    }

    // The foam settings are per second and in meters, the shaders take the values for one simulation step
    WindWavesFoamConstants GetFoamConstants_WindWaves(const WindWavesDetailedSimulationParameters::Cascade& cascade, float deltaTime)
    {
        const float texelSize = cascade.simulationPeriod / (float)cascade.fftResolution;

        WindWavesFoamConstants constants = {};
        constants.g_simulationGridSize = cascade.fftResolution;
        constants.g_texelsPerMeter = 1.0f / texelSize;
        constants.g_foamTemporalDissipation = powf(std::max(cascade.foamRetentionPerSecond, 0.0f), deltaTime);
        // At most half a texel per step, so that the 4 taps of the blur kernel don't skip texels
        constants.g_foamSpatialDissipation = std::min(0.5f, cascade.foamSpreadSpeed * deltaTime / texelSize) / (float)cascade.fftResolution;
        constants.g_foamGenerationThreshold = cascade.foamGenerationThreshold;
        constants.g_foamGenerationAmount = cascade.foamGenerationRate * deltaTime;

        return constants;
    }

    Result WaveWorksImpl::GetGaussData_WindWaves(PrecalculatedGaussData& precalculatedGaussData)
    {
        const SimulationData* simulationData = FindSimulation(SimulationType::WIND_WAVES);
        if (!simulationData)
            return Result::INVALID_ARGUMENT;

        WindWavesDetailedSimulationParameters detailedParams = {};
        InitDetailedWindWavesSimulationParams(simulationData->settings.windWavesSettings, (WindWavesSimulationQuality)simulationData->desc.quality, detailedParams);

        InitGaussData_WindWaves(detailedParams);
        for (uint8_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            precalculatedGaussData.pGaussData[cascadeNumber] = m_GaussMaps.data() + m_GaussMapOffsets[cascadeNumber];
            precalculatedGaussData.pGaussDataSize[cascadeNumber] = m_GaussMapSize[cascadeNumber];
        }

        return Result::SUCCESS;
    }

    size_t WaveWorksImpl::AddSimulation_WindWaves(WindWavesSimulationQuality quality, SimulationBackend backend)
    {
        enum class PerCascadePermanent
        {
            OMEGA = 0,
            H0 = 1,
            HT = 2,
            DT = 3,
            DISPLACEMENTS = 4,
            FOAM_ENERGY = 5,
            GRADIENTS = 6,
            MOMENTS = 7,
            NUM_PERCASCADE_PERMANENTS = 8
        };

        // With the CPU backend, the FFT simulation runs on the CPU and the displacement textures are uploaded:
        // the buffers and the dispatches of the GPU FFT simulation are left out
        const bool gpuFFT = backend == SimulationBackend::GPU;
        const uint16_t firstPerCascadePermanent = gpuFFT ? AsUint(PerCascadePermanent::OMEGA) : AsUint(PerCascadePermanent::DISPLACEMENTS);
        const uint16_t perCascadePermanentNum = AsUint(PerCascadePermanent::NUM_PERCASCADE_PERMANENTS) - firstPerCascadePermanent;
        auto Permanent = [&](PerCascadePermanent permanent, uint32_t cascadeNumber)
        {
            return uint16_t(PERMANENT_POOL_START + cascadeNumber * perCascadePermanentNum + AsUint(permanent) - firstPerCascadePermanent);
        };

        #define SIMULATION_NAME "WaveWorks::WindWaves"

        const uint32_t maxFFTResolution = ToInt(quality);

        // Pushing permanent buffers for cascades 
        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            // Figuring out sizes for structured buffers
            bool isMostDetailedCascade = (cascadeNumber == (kMaxNumCascades - 1)) ? true : false;

            uint16_t cascadeFFTResolution = isMostDetailedCascade ? maxFFTResolution : std::min(maxFFTResolution, kLODCascadeFFTResolution);

            uint16_t halfResolutionPlusOne = (cascadeFFTResolution / 2) + 1;

            uint32_t h0Size = (cascadeFFTResolution + 1) * (cascadeFFTResolution + 1);
            uint32_t omegaSize = halfResolutionPlusOne * halfResolutionPlusOne;
            uint32_t htdtSize = halfResolutionPlusOne * cascadeFFTResolution;

            if (gpuFFT)
            {
                // Omega
                m_PermanentPool.push_back({ "Omega buffer",
                                            true, // isStructuredBuffer
                                            (uint32_t)sizeof(float2), // structStride
                                            omegaSize * (uint32_t)sizeof(float2), // byteSize
                                            Format::MAX_NUM, // don't care
                                            0, // width 
                                            0, // height
                                            0, // depth
                                            0, // mipNum 
                    });

                // H0
                m_PermanentPool.push_back({ "H0 buffer",
                                            true, // isStructuredBuffer
                                            (uint32_t)sizeof(float2), // structStride
                                            h0Size * (uint32_t)sizeof(float2), // byteSize
                                            Format::MAX_NUM, // don't care
                                            0, // width 
                                            0, // height
                                            0, // depth
                                            0, // mipNum 
                    });

                // HT
                m_PermanentPool.push_back({ "HT buffer",
                                            true, // isStructuredBuffer
                                            (uint32_t)sizeof(float2), // structStride
                                            htdtSize * (uint32_t)sizeof(float2), // byteSize
                                            Format::MAX_NUM, // don't care
                                            0, // width 
                                            0, // height
                                            0, // depth
                                            0, // mipNum 
                    });

                // DT
                m_PermanentPool.push_back({ "DT buffer",
                                            true, // isStructuredBuffer
                                            (uint32_t)sizeof(float4), // structStride
                                            htdtSize * (uint32_t)sizeof(float4), // byteSize
                                            Format::MAX_NUM, // don't care
                                            0, // width 
                                            0, // height
                                            0, // depth
                                            0, // mipNum 
                    });
            }

            // Displacement texture
            m_WindWavesDisplacementsIndexInPool[cascadeNumber] = (uint16_t)m_PermanentPool.size();
            m_PermanentPool.push_back({ "Displacements texture",
                                        false, // isStructuredBuffer
                                        0, // structStride
                                        0, // byteSize
                                        Format::RGBA16_SFLOAT, 
                                        cascadeFFTResolution, // width 
                                        cascadeFFTResolution, // height
                                        1, // depth
                                        1, // mipNum 
                });

            // Foam energy texture
            m_PermanentPool.push_back({ "Foam energy texture",
                                        false, // isStructuredBuffer
                                        0, // structStride
                                        0, // byteSize
                                        Format::R16_SFLOAT, 
                                        cascadeFFTResolution, // width 
                                        cascadeFFTResolution, // height
                                        1, // depth
                                        1, // mipNum 
                });

            // Gradients texture
            m_PermanentPool.push_back({ "Gradients texture",
                                        false, // isStructuredBuffer
                                        0, // structStride
                                        0, // byteSize
                                        Format::RGBA16_SFLOAT, // don't care
                                        cascadeFFTResolution, // width 
                                        cascadeFFTResolution, // height
                                        1, // depth
                                        1, // mipNum 
                });

            // Moments texture
            m_PermanentPool.push_back({ "Moments texture",
                                        false, // isStructuredBuffer
                                        0, // structStride
                                        0, // byteSize
                                        Format::RGBA16_SFLOAT, // don't care
                                        cascadeFFTResolution, // width 
                                        cascadeFFTResolution, // height
                                        1, // depth
                                        1, // mipNum 
                });
        }

        // Now since we're doing simulations on per-cascade basis, let's add passes repeated by # of cascades
        if (gpuFFT)
        {
            for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
            {
                PushPassNumbered("Update Omega", cascadeNumber);
                {
                    PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, Permanent(PerCascadePermanent::OMEGA, cascadeNumber));

                    m_WindWavesDispatches.updateOmega[cascadeNumber] = AddDispatch(WindWaves_UpdateOmega, 16, 16, 1, sizeof(WindWavesFFTConstants));
                }
            }

            for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
            {
                PushPassNumbered("Update H0", cascadeNumber);
                {
                    PushResource(DescriptorType::STRUCTURED_BUFFER/*DescriptorType::STRUCTURED_BUFFER_WRITTEN_ON_CPU*/, AsUint(ResourceType::IN_GAUSS_BUFFER_CASCADE0) + cascadeNumber);

                    PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, Permanent(PerCascadePermanent::H0, cascadeNumber));

                    m_WindWavesDispatches.updateH0[cascadeNumber] = AddDispatch(WindWaves_UpdateH0, 512, 1, 1, sizeof(WindWavesFFTConstants));
                }
            }

            for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
            {
                PushPassNumbered("Update Ht and FFT for rows", cascadeNumber);
                {
                    PushResource(DescriptorType::STRUCTURED_BUFFER, Permanent(PerCascadePermanent::H0, cascadeNumber));
                    PushResource(DescriptorType::STRUCTURED_BUFFER, Permanent(PerCascadePermanent::OMEGA, cascadeNumber));

                    PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, Permanent(PerCascadePermanent::HT, cascadeNumber));
                    PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, Permanent(PerCascadePermanent::DT, cascadeNumber));

                    m_WindWavesDispatches.updateHtAndRows[cascadeNumber] = AddDispatch(WindWaves_UpdateHtAndRows, 256, 1, 1, sizeof(WindWavesFFTConstants));
                }
            }

            for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
            {
                PushPassNumbered("FFT for columns and displacement output", cascadeNumber);
                {
                    PushResource(DescriptorType::STRUCTURED_BUFFER, Permanent(PerCascadePermanent::HT, cascadeNumber));
                    PushResource(DescriptorType::STRUCTURED_BUFFER, Permanent(PerCascadePermanent::DT, cascadeNumber));

                    PushResource(DescriptorType::STORAGE_TEXTURE, Permanent(PerCascadePermanent::DISPLACEMENTS, cascadeNumber));

                    m_WindWavesDispatches.columnsAndDisplacements[cascadeNumber] =
                        AddDispatch(WindWaves_UpdateColumnsAndWriteDisplacements, 256, 1, 1, sizeof(WindWavesFFTConstants));
                }
            }
        }

        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            PushPassNumbered("Blur foam and calculate gradients and moments", cascadeNumber);
            {
                PushResource(DescriptorType::TEXTURE, Permanent(PerCascadePermanent::FOAM_ENERGY, cascadeNumber));
                PushResource(DescriptorType::TEXTURE, Permanent(PerCascadePermanent::DISPLACEMENTS, cascadeNumber));

                PushResource(DescriptorType::STORAGE_TEXTURE, Permanent(PerCascadePermanent::GRADIENTS, cascadeNumber));
                PushResource(DescriptorType::STORAGE_TEXTURE, Permanent(PerCascadePermanent::MOMENTS, cascadeNumber));

                m_WindWavesDispatches.blurFoamAndGradients[cascadeNumber] =
                    AddDispatch(WindWaves_BlurFoamAndCalculateGradientsAndMoments, 16, 16, 1, sizeof(WindWavesFoamConstants));
            }
        }

        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            PushPassNumbered("Inject and blur foam", cascadeNumber);
            {
                PushResource(DescriptorType::TEXTURE, Permanent(PerCascadePermanent::GRADIENTS, cascadeNumber));

                PushResource(DescriptorType::STORAGE_TEXTURE, Permanent(PerCascadePermanent::FOAM_ENERGY, cascadeNumber));

                m_WindWavesDispatches.injectAndBlurFoam[cascadeNumber] = AddDispatch(WindWaves_InjectAndBlurFoam, 16, 16, 1, sizeof(WindWavesFoamConstants));
            }
        }

        PushPass("Copy to texture arrays");
        {
            const PerCascadePermanent copiedPermanents[] = { PerCascadePermanent::DISPLACEMENTS, PerCascadePermanent::GRADIENTS, PerCascadePermanent::MOMENTS, PerCascadePermanent::FOAM_ENERGY };
            for (PerCascadePermanent permanent : copiedPermanents)
            {
                for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
                    PushResource(DescriptorType::TEXTURE, Permanent(permanent, cascadeNumber));
            }

            PushResource(DescriptorType::STORAGE_TEXTURE, AsUint(ResourceType::OUT_WIND_DISPLACEMENTS), 0, 4, 0, 1);
            PushResource(DescriptorType::STORAGE_TEXTURE, AsUint(ResourceType::OUT_WIND_GRADIENTS), 0, 4, 0, 1);
            PushResource(DescriptorType::STORAGE_TEXTURE, AsUint(ResourceType::OUT_WIND_MOMENTS), 0, 4, 0, 1);

            m_WindWavesDispatches.copyToTextureArrays = AddDispatch(WindWaves_CopyToTextureArrays, 16, 16, 1, sizeof(WindWavesCopyConstants));
        }

        // Finally, generating mips for output texture arrays: the 1st pass writes mip levels 1 to 5 from level 0, the 2nd pass
        // levels 6 to 10 from level 5. Targets past the last mip level are bound to levels the shader doesn't write
        uint32_t mips;
        uint32_t tp;
        powerOf2(maxFFTResolution, &mips, &tp);

        const ResourceType mipOutputs[] = { ResourceType::OUT_WIND_DISPLACEMENTS, ResourceType::OUT_WIND_GRADIENTS, ResourceType::OUT_WIND_MOMENTS };
        const char* const mipPassNames[2][GetCountOf(mipOutputs)] =
        {
            { SIMULATION_NAME " - Generate mips for displacements, 1st pass", SIMULATION_NAME " - Generate mips for gradients, 1st pass", SIMULATION_NAME " - Generate mips for moments, 1st pass" },
            { SIMULATION_NAME " - Generate mips for displacements, 2nd pass", SIMULATION_NAME " - Generate mips for gradients, 2nd pass", SIMULATION_NAME " - Generate mips for moments, 2nd pass" },
        };

        for (uint16_t pass = 0; pass < 2; pass++)
        {
            const uint16_t sourceMip = (uint16_t)(pass * 5);
            for (uint32_t output = 0; output < GetCountOf(mipOutputs); output++)
            {
                _PushPass(mipPassNames[pass][output]);
                PushResource(DescriptorType::TEXTURE, AsUint(mipOutputs[output]), 0, 4, sourceMip, 1);
                for (uint16_t i = 1; i <= 5; i++)
                {
                    const uint16_t targetMip = (uint16_t)(sourceMip + i);
                    PushResource(DescriptorType::STORAGE_TEXTURE, AsUint(mipOutputs[output]), 0, 4, mips >= targetMip ? targetMip : (uint16_t)(i - 1), 1);
                }
                m_WindWavesDispatches.generateMips[pass][output] = AddDispatch(WindWaves_GenerateMipmaps, 16, 16, 1, sizeof(MipConstants));
            }
        }

        PushPass("Calculate displacement readbacks");
        {
            for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
                PushResource(DescriptorType::TEXTURE, Permanent(PerCascadePermanent::DISPLACEMENTS, cascadeNumber));

            PushResource(DescriptorType::STRUCTURED_BUFFER, AsUint(ResourceType::IN_WIND_READBACK_POSITIONS));

            PushResource(DescriptorType::STORAGE_STRUCTURED_BUFFER, AsUint(ResourceType::OUT_WIND_READBACK_RESULTS));

            m_WindWavesDispatches.calculateReadbacks = AddDispatch(WindWaves_CalculateDisplacementReadbacks, kReadbackWorkgroupSize, 1, 1, sizeof(WindWavesReadbackConstants));
        }

#undef SIMULATION_NAME

        return sizeof(WindWavesSimulationSettings);
    }

    void WaveWorksImpl::UpdateSimulation_WindWaves(const SimulationData& simulationData)
    {
        const WindWavesSimulationSettings& settings = simulationData.settings.windWavesSettings;
        const WindWavesDispatchIndices& dispatches = m_WindWavesDispatches;

        WindWavesDetailedSimulationParameters detailedParams = {};
        InitDetailedWindWavesSimulationParams(settings, (WindWavesSimulationQuality)simulationData.desc.quality, detailedParams);

        // The CPU backend has no dispatches for the FFT simulation, see AddSimulation_WindWaves
        const bool gpuFFT = simulationData.desc.backend == SimulationBackend::GPU;

        if (gpuFFT)
        {
            // Update Omega
            if (!m_OmegaInitialized)
            {
                for (uint16_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
                {
                    const uint16_t dispatchIndex = dispatches.updateOmega[cascadeNumber];
                    uint32_t numGroupsX = 1 + detailedParams.cascades[cascadeNumber].fftResolution / GetDispatch(dispatchIndex).workgroupWidth;
                    uint32_t numGroupsY = 1 + detailedParams.cascades[cascadeNumber].fftResolution / GetDispatch(dispatchIndex).workgroupHeight;
                    PushDispatch(dispatchIndex, numGroupsX, numGroupsY, 1, GetFFTConstants_WindWaves(detailedParams, cascadeNumber, settings.globalTime));
                }
                m_OmegaInitialized = true;
            }

            // Update H0
            if (!m_H0Initialized)
            {
                for (uint16_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
                {
                    const uint16_t dispatchIndex = dispatches.updateH0[cascadeNumber];
                    uint32_t numGroupsX = 1;
                    uint32_t numGroupsY = detailedParams.cascades[cascadeNumber].fftResolution;
                    PushDispatch(dispatchIndex, numGroupsX, numGroupsY, 1, GetFFTConstants_WindWaves(detailedParams, cascadeNumber, settings.globalTime));
                }
                m_H0Initialized = true;
            }

            // Update HT and FFT for rows
            for (uint16_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
            {
                const uint16_t dispatchIndex = dispatches.updateHtAndRows[cascadeNumber];
                uint32_t numGroupsX = 1;
                uint32_t numGroupsY = (detailedParams.cascades[cascadeNumber].fftResolution / 2) + 1;
                PushDispatch(dispatchIndex, numGroupsX, numGroupsY, 1, GetFFTConstants_WindWaves(detailedParams, cascadeNumber, settings.globalTime));
            }

            // FFT for columns and write displacements
            for (uint16_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
            {
                const uint16_t dispatchIndex = dispatches.columnsAndDisplacements[cascadeNumber];
                uint32_t numGroupsX = 1;
                uint32_t numGroupsY = detailedParams.cascades[cascadeNumber].fftResolution;
                PushDispatch(dispatchIndex, numGroupsX, numGroupsY, 1, GetFFTConstants_WindWaves(detailedParams, cascadeNumber, settings.globalTime));
            }
        }

        // The foam persists between steps
        const float deltaTime = SanitizeTimeStep(simulationData.settings.windWavesSettings.elapsedTime);

        // Blur foam and calculate gradients and moments
        for (uint16_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            const uint16_t dispatchIndex = dispatches.blurFoamAndGradients[cascadeNumber];
            uint32_t numGroupsX = detailedParams.cascades[cascadeNumber].fftResolution / GetDispatch(dispatchIndex).workgroupWidth;
            uint32_t numGroupsY = detailedParams.cascades[cascadeNumber].fftResolution / GetDispatch(dispatchIndex).workgroupHeight;
            PushDispatch(dispatchIndex, numGroupsX, numGroupsY, 1, GetFoamConstants_WindWaves(detailedParams.cascades[cascadeNumber], deltaTime));
        }

        // Inject and blur foam 
        for (uint16_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            const uint16_t dispatchIndex = dispatches.injectAndBlurFoam[cascadeNumber];
            uint32_t numGroupsX = detailedParams.cascades[cascadeNumber].fftResolution / GetDispatch(dispatchIndex).workgroupWidth;
            uint32_t numGroupsY = detailedParams.cascades[cascadeNumber].fftResolution / GetDispatch(dispatchIndex).workgroupHeight;
            PushDispatch(dispatchIndex, numGroupsX, numGroupsY, 1, GetFoamConstants_WindWaves(detailedParams.cascades[cascadeNumber], deltaTime));
        }

        uint32_t textureArraysSize = detailedParams.cascades[kMaxNumCascades - 1].fftResolution; // last cascade is the closest cascade and it has the highest fft resolution

        // Copy to texture arrays 
        {
            const uint16_t dispatchIndex = dispatches.copyToTextureArrays;

            uint32_t numGroupsX = textureArraysSize / GetDispatch(dispatchIndex).workgroupWidth;
            uint32_t numGroupsY = textureArraysSize / GetDispatch(dispatchIndex).workgroupHeight;

            WindWavesCopyConstants constants = {};
            constants.g_sourceMipSize = textureArraysSize;
            constants.g_targetTextureSize = textureArraysSize;
            PushDispatch(dispatchIndex, numGroupsX, numGroupsY, kMaxNumCascades, constants);
        }

        // A mip pass runs one thread per texel of the first mip level it writes, half the size of its source
        for (uint32_t pass = 0; pass < 2; pass++)
        {
            // The 2nd pass starts from mip level 5
            const uint32_t sourceMipSize = (pass == 0) ? textureArraysSize : std::max(textureArraysSize / 32, 1u);
            for (uint32_t output = 0; output < 3; output++)
            {
                const uint16_t dispatchIndex = dispatches.generateMips[pass][output];
                uint32_t numGroupsX = std::max(1u, (sourceMipSize / 2) / GetDispatch(dispatchIndex).workgroupWidth);
                uint32_t numGroupsY = std::max(1u, (sourceMipSize / 2) / GetDispatch(dispatchIndex).workgroupHeight);

                MipConstants constants = {};
                constants.g_sourceMipSize = sourceMipSize;
                PushDispatch(dispatchIndex, numGroupsX, numGroupsY, kMaxNumCascades, constants);
            }
        }

        // Displacement readbacks, sampling the cascades the same way the ocean surface is rendered
        if (settings.readbackNum > 0)
        {
            uint32_t numGroupsX = (settings.readbackNum + kReadbackWorkgroupSize - 1) / kReadbackWorkgroupSize;

            // The scales and the shifts have a component per cascade
            static_assert(kMaxNumCascades == 4, "WIND_WAVES_READBACK_CONSTANTS needs a component per cascade");
            const WindWavesDetailedSimulationParameters::Cascade* cascades = detailedParams.cascades;

            WindWavesReadbackConstants constants = {};
            constants.g_numberOfReadbackSamples = settings.readbackNum;
            constants.g_numberOfIterations = std::min(settings.readbackIterations, kMaxReadbackIterations);
            constants.g_UVWarpingAmplitude = settings.uvWarpingAmplitude;
            constants.g_UVWarpingFrequency = settings.uvWarpingFrequency;
            constants.g_UVScales = { 1.0f / cascades[0].simulationPeriod, 1.0f / cascades[1].simulationPeriod, 1.0f / cascades[2].simulationPeriod, 1.0f / cascades[3].simulationPeriod };
            constants.g_UVShifts = { 0.5f / cascades[0].fftResolution, 0.5f / cascades[1].fftResolution, 0.5f / cascades[2].fftResolution, 0.5f / cascades[3].fftResolution };

            PushDispatch(dispatches.calculateReadbacks, numGroupsX, 1, 1, constants);
        }
    }



}
