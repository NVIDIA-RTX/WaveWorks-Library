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

#include "WindWaves_Common.hlsl"

cbuffer globalConstants : register(b0)
{
    WIND_WAVES_FFT_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
};

RWStructuredBuffer<float2> g_omega_output : register(u0);

[numthreads(16, 16, 1)]
void main( uint3 dispatchThreadId : SV_DispatchThreadID )
{
	if ((dispatchThreadId.x < m_half_resolution_plus_one) && (dispatchThreadId.y < m_half_resolution_plus_one))
	{
		int2 waveIndex = dispatchThreadId.xy - m_half_resolution.xx;
		float2 waveNumber = waveIndex * m_frequency_scale; // waveIndex * 2Pi / simulationPeriod, it is wave-vector, range [-|DX/W, |DX/W], [-|DY/H, |DY/H]
		float k = sqrt(waveNumber.x * waveNumber.x + waveNumber.y * waveNumber.y);
		float omega = sqrt(GRAV_ACCEL * k + k * k * k * SURFACE_TENSION / DENSITY);
		float waveDir = atan2(waveNumber.y, waveNumber.x);

		g_omega_output[dispatchThreadId.y * m_half_resolution_plus_one + dispatchThreadId.x] = float2(omega, waveDir);
	}
}

