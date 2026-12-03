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

StructuredBuffer<float4> g_input1 : register(t0);
StructuredBuffer<float4> g_input2 : register(t1);

RWStructuredBuffer<float4> g_output1 : register(u0);
RWStructuredBuffer<float4> g_output2 : register(u1);

#include "LocalWaves_ReverseFFT.hlsl"


// ---------------------------------------------------------------------------
// Compute shader
// ---------------------------------------------------------------------------

// Inverse FFT for rows (one CTA per row)
[numthreads(MAX_FFT_RESOLUTION/2, 1, 1)]
void main( uint3 dispatchThreadId : SV_DispatchThreadID )
{
	uint columnIdx = dispatchThreadId.x * 2;
	uint rowIdx = dispatchThreadId.y;
	uint halfResolution = g_simulationGridSize / 2;
	uint reverseColumnIdx = reversebits(columnIdx) >> g_32minusLog2Resolution;
	float2 data1[2], data2[2], data3[2], data4[2];

	if (columnIdx < g_simulationGridSize)
	{
		uint index = rowIdx * g_simulationGridSize + reverseColumnIdx;
		uint jndex = rowIdx * g_simulationGridSize + (halfResolution + reverseColumnIdx);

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

	if (columnIdx < g_simulationGridSize)
	{
		uint index1 = rowIdx * g_simulationGridSize + dispatchThreadId.x;
		uint index2 = rowIdx * g_simulationGridSize + dispatchThreadId.x + halfResolution;

		g_output1[index1] = float4(data1[0], data2[0]);
		g_output1[index2] = float4(data1[1], data2[1]);

		g_output2[index1] = float4(data3[0], data4[0]);
		g_output2[index2] = float4(data3[1], data4[1]);
	}
}
