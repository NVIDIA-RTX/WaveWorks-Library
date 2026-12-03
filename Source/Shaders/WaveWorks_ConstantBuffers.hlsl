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

// Included by the shaders and by the C++ code. Each constant buffer layout lists its fields as X(type, name): a shader declares
// them in its cbuffer, the C++ code in a struct it fills by name. The fields are 4-byte scalars, vectors that don't cross a 16-byte
// boundary and arrays of 16-byte elements, which a C++ struct and a cbuffer lay out the same way

#ifndef WAVEWORKS_CONSTANT_BUFFERS_HLSL
#define WAVEWORKS_CONSTANT_BUFFERS_HLSL

#define WAVEWORKS_MAX_CASCADE_FFT_RESOLUTION 512
#define WAVEWORKS_MAX_LOCAL_WAVES_FFT_RESOLUTION 2048
#define WAVEWORKS_MAX_LOCAL_WAVES_DISTURBANCES_PER_DISPATCH 128
#define WAVEWORKS_READBACK_WORKGROUP_SIZE 128

#define WAVEWORKS_DECLARE_CONSTANT(type, name) type name;

// Mip generation of both simulations
#define WAVEWORKS_MIP_CONSTANTS(X) \
    X(uint, g_sourceMipSize) \
    X(uint, pad0) \
    X(uint, pad1) \
    X(uint, pad2)

// Wind waves: update Omega, update H0, update Ht and FFT for rows, FFT for columns and displacement output
#define WIND_WAVES_FFT_CONSTANTS(X) \
    X(uint, m_resolution) \
    X(uint, m_resolution_plus_one) \
    X(uint, m_half_resolution) \
    X(uint, m_half_resolution_plus_one) \
    X(uint, m_resolution_plus_one_squared_minus_one) \
    X(uint, m_32_minus_log2_resolution) \
    X(float, m_window_in) \
    X(float, m_window_out) \
    X(float, m_frequency_scale) \
    X(float, m_choppy_scale) \
    X(uint, m_double_time_low_bits) \
    X(uint, m_double_time_high_bits) \
    X(float, m_base_wind_dir_x) \
    X(float, m_base_wind_dir_y) \
    X(float, m_base_wind_speed) \
    X(float, m_base_wind_distance) \
    X(float, m_base_wind_dependency) \
    X(float, m_base_small_waves_cutoff_length) \
    X(float, m_base_small_waves_cutoff_power) \
    X(float, m_base_spectrum_peaking) \
    X(float, m_base_linear_scale) \
    X(float, m_swell_wind_dir_x) \
    X(float, m_swell_wind_dir_y) \
    X(float, m_swell_wind_speed) \
    X(float, m_swell_wind_distance) \
    X(float, m_swell_wind_dependency) \
    X(float, m_swell_small_waves_cutoff_length) \
    X(float, m_swell_small_waves_cutoff_power) \
    X(float, m_swell_spectrum_peaking) \
    X(float, m_swell_linear_scale)

// Wind waves: blur foam and calculate gradients and moments, inject and blur foam
#define WIND_WAVES_FOAM_CONSTANTS(X) \
    X(uint, g_simulationGridSize) \
    X(float, g_texelsPerMeter) \
    X(float, g_foamTemporalDissipation) /* energy factor for one simulation step */ \
    X(float, g_foamSpatialDissipation) /* blur offset in UV for one simulation step */ \
    X(float, g_foamGenerationThreshold) \
    X(float, g_foamGenerationAmount) /* energy for one simulation step */

#define WIND_WAVES_COPY_CONSTANTS(X) \
    X(uint, g_sourceMipSize) \
    X(uint, g_targetTextureSize) \
    X(uint2, pad0)

#define WIND_WAVES_READBACK_CONSTANTS(X) \
    X(uint, g_numberOfReadbackSamples) \
    X(uint, g_numberOfIterations) \
    X(float, g_UVWarpingAmplitude) \
    X(float, g_UVWarpingFrequency) \
    X(float4, g_UVScales) /* one per cascade */ \
    X(float4, g_UVShifts)

#define LOCAL_WAVES_CLEAR_CONSTANTS(X) \
    X(uint, g_simulationGridSize) \
    X(uint3, pad0)

// Every simulation grid cell appears at most once in the disturbances: x = index in the simulation data,
// z = vertical displacement, w = velocity potential (z and w store float bits)
#define LOCAL_WAVES_DISTURBANCE_CONSTANTS(X) \
    X(uint, g_disturbanceNum) \
    X(uint3, pad0) \
    X(uint4, g_disturbances[WAVEWORKS_MAX_LOCAL_WAVES_DISTURBANCES_PER_DISPATCH])

// Local waves: the forward FFT passes, evolve in frequency space, the reverse FFT passes
#define LOCAL_WAVES_FFT_CONSTANTS(X) \
    X(uint, g_simulationGridSize) \
    X(uint, g_32minusLog2Resolution) \
    X(float, g_simulationWorldspaceSize) \
    X(float, g_dT) \
    X(float, g_damping) \
    X(uint, pad0) \
    X(float, g_verticalScaler) \
    X(float, g_lateralScaler)

// Local waves: blur foam and calculate gradients, inject and blur foam
#define LOCAL_WAVES_FOAM_CONSTANTS(X) \
    X(uint, g_simulationGridSize) \
    X(float, g_simulationWorldspaceSize) \
    X(float, g_dT) \
    X(float, g_foamTemporalDissipation) /* energy factor for one simulation step */ \
    X(float, g_foamSpatialDissipation) /* blur offset in UV for one simulation step */ \
    X(float, g_foamGenerationThreshold) \
    X(float, g_foamGenerationAmount) /* energy for one simulation step */ \
    X(float, pad0)

#define LOCAL_WAVES_READBACK_CONSTANTS(X) \
    X(float2, g_SimulationDomainCenter) \
    X(float, g_SimulationDomainSize) \
    X(uint, g_numberOfReadbackSamples) \
    X(uint, g_numberOfIterations) \
    X(uint3, pad0)

#endif
