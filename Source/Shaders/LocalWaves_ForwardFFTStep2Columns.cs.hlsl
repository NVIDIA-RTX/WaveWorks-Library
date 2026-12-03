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

// Shader performs 2 forward complex FFTs at once, data layout is as follows:
// g_input1.xy = data1 re,im
// g_input1.zw = data2 re,im
// g_output1.xy = data1 re,im
// g_output1.zw = data2 re,im

StructuredBuffer<float4> g_input1 : register(t0);

RWStructuredBuffer<float4> g_output1 : register(u0);

#include "LocalWaves_ForwardFFT.hlsl"


// ---------------------------------------------------------------------------
// Compute shader
// ---------------------------------------------------------------------------

// Forward FFT for columns (one CTA per column)
[numthreads(MAX_FFT_RESOLUTION / 2, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	uint rowIdx = dispatchThreadId.x * 2;
	uint columnIdx = dispatchThreadId.y;
	uint halfResolution = g_simulationGridSize / 2;
	uint reverseRowIdx = reversebits(rowIdx) >> g_32minusLog2Resolution;
	float2 data1[2], data2[2];

	if (rowIdx < g_simulationGridSize)
	{
		uint index = reverseRowIdx * g_simulationGridSize + columnIdx;
		uint jndex = (halfResolution + reverseRowIdx) * g_simulationGridSize + columnIdx;

		data1[0] = g_input1[index].xy;
		data1[1] = g_input1[jndex].xy;

		data2[0] = g_input1[index].zw;
		data2[1] = g_input1[jndex].zw;
	}

	fft(data1, data2, dispatchThreadId.x);

	if (rowIdx < g_simulationGridSize)
	{
		uint index1 = dispatchThreadId.x * g_simulationGridSize + dispatchThreadId.y;
		uint index2 = (dispatchThreadId.x + halfResolution) * g_simulationGridSize + dispatchThreadId.y;

		g_output1[index1] = float4(data1[0], data2[0]);
		g_output1[index2] = float4(data1[1], data2[1]);
	}
}
