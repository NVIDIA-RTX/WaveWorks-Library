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

// ---------------------------------------------------------------------------
// Global variables
// ---------------------------------------------------------------------------

#include "WaveWorks_ConstantBuffers.hlsl"

#define MAX_FFT_RESOLUTION WAVEWORKS_MAX_LOCAL_WAVES_FFT_RESOLUTION

cbuffer CS_CBUFFER								: register (b0)
{
	LOCAL_WAVES_FFT_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
}

// Shader performs 4 reverse complex FFTs at once, data layout is as follows:
// g_input1.xy = data1 re,im
// g_input1.zw = data2 re,im
// g_input2.xy = data3 re,im
// g_input2.zw = data4 re,im

StructuredBuffer<float4> g_input1				: register(t0);
StructuredBuffer<float4> g_input2				: register(t1);

// WaveWorks binds storage textures before storage buffers
RWTexture2D<float4>	g_displacementsOutput		: register(u0);
RWStructuredBuffer<float4> g_output1			: register(u1);
RWStructuredBuffer<float4> g_output2			: register(u2);

#include "LocalWaves_ReverseFFT.hlsl"

bool IsDomainBorder(uint2 texel)
{
	return any(texel == 0) || any(texel == g_simulationGridSize - 1);
}

// The factor that damps the displacements exponentially within 10% of the domain from its edges
float BorderDamping(uint i, uint j)
{
	float dist1 = min(i, j);
	float dist2 = min(g_simulationGridSize - 1 - i, g_simulationGridSize - 1 - j);
	float dist = min(dist1, dist2);
	float f = 1.0;
	float maxdist = g_simulationGridSize * 0.1f;
	if (dist <= maxdist)
	{
		f = (maxdist - dist) / maxdist;
		f = exp(-f * f * g_dT * 5.0);
	}
	return f;
}


// ---------------------------------------------------------------------------
// Compute shader
// ---------------------------------------------------------------------------

// Inverse FFT for columns (one CTA per column)
[numthreads(MAX_FFT_RESOLUTION / 2, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	uint rowIdx = dispatchThreadId.x * 2;
	uint columnIdx = dispatchThreadId.y;
	uint halfResolution = g_simulationGridSize / 2;
	uint reverseRowIdx = reversebits(rowIdx) >> g_32minusLog2Resolution;
	float2 data1[2], data2[2], data3[2], data4[2];

	if (rowIdx < g_simulationGridSize)
	{
		uint index = reverseRowIdx * g_simulationGridSize + columnIdx;
		uint jndex = (halfResolution + reverseRowIdx) * g_simulationGridSize + columnIdx;

		data1[0] = g_input1[index].xy;
		data1[1] = g_input1[jndex].xy;

		data2[0] = g_input1[index].zw;
		data2[1] = g_input1[jndex].zw;

		data3[0] = g_input2[index].xy;
		data3[1] = g_input2[jndex].xy;

		data4[0] = g_input2[index].zw;
		data4[1] = g_input2[jndex].zw;
	}

	fft(data1, data2, data3, data4, dispatchThreadId.x);

	if (rowIdx < g_simulationGridSize)
	{
		uint i = dispatchThreadId.y;
		uint j1 = dispatchThreadId.x;
		uint j2 = dispatchThreadId.x + halfResolution;

		// Damping the displacements near the edges of the simulation domain, for both halves of the data
		float f1 = BorderDamping(i, j1);
		data1[0].x *= f1;
		data3[0].x *= f1;
		data4[0].x *= f1;

		float f2 = BorderDamping(i, j2);
		data1[1].x *= f2;
		data3[1].x *= f2;
		data4[1].x *= f2;

		// Writing the results
		uint index1 = i + g_simulationGridSize * j1;
		uint index2 = i + g_simulationGridSize * j2;

		g_output1[index1] = float4(data1[0], data2[0]);
		g_output1[index2] = float4(data1[1], data2[1]);

		g_output2[index1] = float4(data3[0], data4[0]);
		g_output2[index2] = float4(data3[1], data4[1]);

		// Writing the combined displacement output to displacements texture
		// The 1 texel wide border of the domain stays at rest. It's written here rather than in the gradients pass,
		// where neighbouring threads read it
		float3 displacement1 = float3(data4[0].x * g_lateralScaler, data3[0].x * g_lateralScaler, data1[0].x * g_verticalScaler);
		float3 displacement2 = float3(data4[1].x * g_lateralScaler, data3[1].x * g_lateralScaler, data1[1].x * g_verticalScaler);
		g_displacementsOutput[uint2(j1, i)] = IsDomainBorder(uint2(j1, i)) ? float4(0, 0, 0, 0) : float4(displacement1, 0);
		g_displacementsOutput[uint2(j2, i)] = IsDomainBorder(uint2(j2, i)) ? float4(0, 0, 0, 0) : float4(displacement2, 0);
	}
}
