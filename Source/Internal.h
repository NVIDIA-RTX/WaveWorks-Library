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
#include "Shaders/WaveWorks_ConstantBuffers.hlsl"

namespace WaveWorks
{
    static const uint32_t kMaxNumCascades = 4u;
    static const uint32_t kMaxCascadeFFTResolution = WAVEWORKS_MAX_CASCADE_FFT_RESOLUTION; // maximum resolution for FFT simulation in a cascade for wind waves simulation
    static const uint32_t kLODCascadeFFTResolution = 256u; // maximum resolution for FFT simulation in a not most detailed cascade for wind waves simulation
    static const uint32_t kMaxLocalWavesFFTResolution = WAVEWORKS_MAX_LOCAL_WAVES_FFT_RESOLUTION; // maximum resolution for FFT for local waves simulation
    static const uint32_t kLocalWavesMipsPerPass = 5u; // mip levels written by a dispatch of the Local Waves mip generation shader
    static const uint32_t kMaxLocalWavesMipPassNum = 3u; // mip generation dispatches per output texture of the largest Local Waves grid
    static const uint32_t kMaxLocalWavesDisturbancesPerDispatch = WAVEWORKS_MAX_LOCAL_WAVES_DISTURBANCES_PER_DISPATCH;
    // Disturbance dispatches per frame are limited so that their constants fit into the constant data ring buffer,
    // the remaining disturbances are applied in the following frames
    static const uint32_t kMaxLocalWavesDisturbanceDispatchesPerFrame = 256u;
    static const uint32_t kMaxLocalWavesQueuedDisturbances = 4u * kMaxLocalWavesDisturbanceDispatchesPerFrame * kMaxLocalWavesDisturbancesPerDispatch; // grid cell updates, 4 simulation steps' worth
    static const float kLocalWavesDamping = 0.95f; // local waves lose 5% of their amplitude per second
    static const uint32_t kMaxReadbackIterations = 32u; // more surface search iterations than this are clamped
    static const uint32_t kReadbackWorkgroupSize = WAVEWORKS_READBACK_WORKGROUP_SIZE;
    static const uint32_t kMaxCPUStageNum = 3u; // CPU stages of a simulation step with the CPU backend, reserved when the library is created
    static const uint32_t kGaussMapSize = ((kMaxCascadeFFTResolution + 4u) * (kMaxCascadeFFTResolution + 1u));
    static const float kCascadeScale = 5.23f; // chosen to be a non-integer number (to hide repeats) high enough to have high dynamic range of wavelengths
    static const float kLODCascadeMaxWaveNumber = 1.4141f * 128.0f / 4.0f; // Chosen to satisfy: minimal FFT size * sqrt(2) >= (4 * kLODCascadeMaxWaveNumber), for reasons of symmetry and Nyquist

    // The HLSL types of the constant buffer layouts
    typedef uint32_t uint;
    struct uint2 { uint32_t x, y; };
    struct uint3 { uint32_t x, y, z; };
    struct uint4 { uint32_t x, y, z, w; };

    // The constant buffers of the shaders, see Shaders/WaveWorks_ConstantBuffers.hlsl
    struct MipConstants { WAVEWORKS_MIP_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct WindWavesFFTConstants { WIND_WAVES_FFT_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct WindWavesFoamConstants { WIND_WAVES_FOAM_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct WindWavesCopyConstants { WIND_WAVES_COPY_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct WindWavesReadbackConstants { WIND_WAVES_READBACK_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct LocalWavesClearConstants { LOCAL_WAVES_CLEAR_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct LocalWavesDisturbanceConstants { LOCAL_WAVES_DISTURBANCE_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct LocalWavesFFTConstants { LOCAL_WAVES_FFT_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct LocalWavesFoamConstants { LOCAL_WAVES_FOAM_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };
    struct LocalWavesReadbackConstants { LOCAL_WAVES_READBACK_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT) };

    static const float kPi = 3.14159265358979323846f;

    // Beaufort presets for water

    // Wave amplitude scaler
    const static float BeaufortAmplitude[13] = {
                                            0.1f, // for Beaufort scale value 0
                                            1.4f, // for Beaufort scale value 1
                                            1.4f, // for Beaufort scale value 2
                                            1.4f, // for Beaufort scale value 3
                                            1.4f, // for Beaufort scale value 4
                                            1.4f, // for Beaufort scale value 5
                                            1.4f, // for Beaufort scale value 6
                                            1.4f, // for Beaufort scale value 7
                                            1.4f, // for Beaufort scale value 8
                                            1.4f, // for Beaufort scale value 9
                                            1.4f, // for Beaufort scale value 10
                                            1.4f, // for Beaufort scale value 11
                                            1.4f  // for Beaufort scale value 12 and above
    };
    // Wind speed in meters per second
    const static float BeaufortWindSpeed[13] = {
                                            0.1f, // for Beaufort scale value 0
                                            0.8f, // for Beaufort scale value 1
                                            2.4f, // for Beaufort scale value 2
                                            4.3f, // for Beaufort scale value 3
                                            6.7f, // for Beaufort scale value 4
                                            9.3f, // for Beaufort scale value 5
                                            12.3f,// for Beaufort scale value 6
                                            15.5f,// for Beaufort scale value 7
                                            18.9f,// for Beaufort scale value 8
                                            22.6f,// for Beaufort scale value 9
                                            26.4f,// for Beaufort scale value 10
                                            30.5f,// for Beaufort scale value 11
                                            40.0f // for Beaufort scale value 12 and above
    };

    // Wind fetch in meters
    const static float BeaufortWindDistance[13] = {
                                            10000.0f, // for Beaufort scale value 0
                                            15000.0f, // for Beaufort scale value 1
                                            20000.0f, // for Beaufort scale value 2
                                            25000.0f, // for Beaufort scale value 3
                                            30000.0f, // for Beaufort scale value 4
                                            55000.0f, // for Beaufort scale value 5
                                            75000.0f,// for Beaufort scale value 6
                                            85000.0f,// for Beaufort scale value 7
                                            100000.0f,// for Beaufort scale value 8
                                            120000.0f,// for Beaufort scale value 9
                                            150000.0f,// for Beaufort scale value 10
                                            180000.0f,// for Beaufort scale value 11
                                            250000.0f // for Beaufort scale value 12 and above
    };

    // JONSWAP spectrum peaking
    const static float BeaufortSpectrumPeaking[13] = {
                                            1.0f, // for Beaufort scale value 0
                                            3.3f, // for Beaufort scale value 1
                                            3.3f, // for Beaufort scale value 2
                                            3.3f, // for Beaufort scale value 3
                                            3.3f, // for Beaufort scale value 4
                                            5.0f, // for Beaufort scale value 5
                                            5.0f,// for Beaufort scale value 6
                                            5.0f,// for Beaufort scale value 7
                                            5.0f,// for Beaufort scale value 8
                                            5.0f,// for Beaufort scale value 9
                                            5.0f,// for Beaufort scale value 10
                                            5.0f,// for Beaufort scale value 11
                                            5.0f // for Beaufort scale value 12 and above
    };
    // Choppy scale factor (unitless)
    const static float BeaufortChoppiness[13] = {
                                            1.0f, // for Beaufort scale value 0
                                            1.0f, // for Beaufort scale value 1
                                            1.0f, // for Beaufort scale value 2
                                            1.0f, // for Beaufort scale value 3
                                            1.0f, // for Beaufort scale value 4
                                            1.0f, // for Beaufort scale value 5
                                            1.0f, // for Beaufort scale value 6
                                            1.0f, // for Beaufort scale value 7
                                            1.0f, // for Beaufort scale value 8
                                            1.0f, // for Beaufort scale value 9
                                            1.0f, // for Beaufort scale value 10
                                            1.0f, // for Beaufort scale value 11
                                            1.0f  // for Beaufort scale value 12 and above
    };

    // Foam whitecaps threshold (unitless)
    const static float BeaufortFoamWhitecapsThreshold[13] = {
                                            0.50f, // for Beaufort scale value 0
                                            0.50f, // for Beaufort scale value 1
                                            0.40f, // for Beaufort scale value 2
                                            0.35f, // for Beaufort scale value 3
                                            0.38f,// for Beaufort scale value 4
                                            0.50f,// for Beaufort scale value 5
                                            0.50f, // for Beaufort scale value 6
                                            0.50f, // for Beaufort scale value 7
                                            0.50f, // for Beaufort scale value 8
                                            0.50f, // for Beaufort scale value 9
                                            0.50f, // for Beaufort scale value 10
                                            0.50f, // for Beaufort scale value 11
                                            0.50f  // for Beaufort scale value 12 and above
    };
    // Foam generation threshold (unitless)
    const static float BeaufortFoamGenerationThreshold[13] = {
                                            0.1f, // for Beaufort scale value 0
                                            0.1f, // for Beaufort scale value 1
                                            0.1f, // for Beaufort scale value 2
                                            0.05f, // for Beaufort scale value 3
                                            0.15f,// for Beaufort scale value 4
                                            0.23f,// for Beaufort scale value 5
                                            0.25f, // for Beaufort scale value 6
                                            0.25f, // for Beaufort scale value 7
                                            0.25f, // for Beaufort scale value 8
                                            0.25f, // for Beaufort scale value 9
                                            0.25f, // for Beaufort scale value 10
                                            0.25f, // for Beaufort scale value 11
                                            0.25f  // for Beaufort scale value 12 and above
    };

    // Foam generation rate, per second
    const static float BeaufortFoamGenerationRate[13] = {
                                            0.0f, // for Beaufort scale value 0
                                            0.0f, // for Beaufort scale value 1
                                            0.0f, // for Beaufort scale value 2
                                            6.0f, // for Beaufort scale value 3
                                            6.0f, // for Beaufort scale value 4
                                            6.0f, // for Beaufort scale value 5
                                            7.5f, // for Beaufort scale value 6
                                            7.5f, // for Beaufort scale value 7
                                            7.5f, // for Beaufort scale value 8
                                            7.5f, // for Beaufort scale value 9
                                            7.5f, // for Beaufort scale value 10
                                            7.5f, // for Beaufort scale value 11
                                            7.5f  // for Beaufort scale value 12 and above
    };

    // Foam spread speed, in meters per second
    const static float BeaufortFoamSpreadSpeed[13] = {
                                            0.0f,    // for Beaufort scale value 0
                                            0.0f,    // for Beaufort scale value 1
                                            0.0f,    // for Beaufort scale value 2
                                            0.3125f, // for Beaufort scale value 3
                                            0.3906f, // for Beaufort scale value 4
                                            1.5625f, // for Beaufort scale value 5
                                            1.5625f, // for Beaufort scale value 6
                                            1.5625f, // for Beaufort scale value 7
                                            1.5625f, // for Beaufort scale value 8
                                            1.5625f, // for Beaufort scale value 9
                                            1.9531f, // for Beaufort scale value 10
                                            2.3438f, // for Beaufort scale value 11
                                            2.3438f  // for Beaufort scale value 12 and above
    };

    // Fraction of the foam energy left after one second
    const static float BeaufortFoamRetentionPerSecond[13] = {
                                            0.470f, // for Beaufort scale value 0
                                            0.470f, // for Beaufort scale value 1
                                            0.470f, // for Beaufort scale value 2
                                            0.364f, // for Beaufort scale value 3
                                            0.470f, // for Beaufort scale value 4
                                            0.470f, // for Beaufort scale value 5
                                            0.470f, // for Beaufort scale value 6
                                            0.547f, // for Beaufort scale value 7
                                            0.470f, // for Beaufort scale value 8
                                            0.605f, // for Beaufort scale value 9
                                            0.636f, // for Beaufort scale value 10
                                            0.669f, // for Beaufort scale value 11
                                            0.704f  // for Beaufort scale value 12 and above
    };

 
    struct WindWavesDetailedSimulationParameters
    {
        // The simulation params for one of the frequency cascades
        struct Cascade
        {
            // Dimension of displacement texture (and, therefore, of the corresponding FFT step)
            uint32_t fftResolution;

            // The repeat interval for the fft simulation, in meters
            float simulationPeriod;

            // Spectral parameters
            WaveWorks::SpectrumSettings baseSpectrumSettings;
            WaveWorks::SpectrumSettings swellSpectrumSettings;

            // Window params for setting up this cascade's spectrum, measured in pixels from DC
            float windowIn;
            float windowOut;

            float uvWarpingAmplitude;
            float uvWarpingFrequency;

            // the foam related parameters are per-cascade as these might require per-cascade tweaking inside the lib
            float foamGenerationThreshold;
            float foamGenerationRate;
            float foamSpreadSpeed;
            float foamRetentionPerSecond;

            float lateralMultiplier;
        };

        // the common foam related parameter 
        float foamWhitecapsThreshold;

        // kMaxNumCascades cascades is supported - the first cascade (cascades[0]) is taken
        // to be the highest spatial size cascade 
        Cascade cascades[kMaxNumCascades];
    };

	inline uint32_t ToInt(WaveWorks::LocalWavesSimulationQuality q)
	{
		switch (q)
		{
		    case WaveWorks::LocalWavesSimulationQuality::LOCAL_WAVES_256: return 256;
		    case WaveWorks::LocalWavesSimulationQuality::LOCAL_WAVES_512: return 512;
		    case WaveWorks::LocalWavesSimulationQuality::LOCAL_WAVES_1024: return 1024;
		    case WaveWorks::LocalWavesSimulationQuality::LOCAL_WAVES_2048: return 2048;
		    default: return 256;
		}
	}

}
