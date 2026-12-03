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

cbuffer CS_CBUFFER								: register (b0)
{
	LOCAL_WAVES_CLEAR_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
}

RWTexture2D<float>	g_foamEnergyOutput			: register(u0);

// Simulation domain data, xy = re/im of the vertical displacement, zw = re/im of velocity potential
RWStructuredBuffer<float4> g_simulationData		: register(u1);

// ---------------------------------------------------------------------------
// Compute shader
// ---------------------------------------------------------------------------

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	if ((dispatchThreadId.x < g_simulationGridSize) && (dispatchThreadId.y < g_simulationGridSize))
	{
		g_foamEnergyOutput[dispatchThreadId.xy] = 0;
		g_simulationData[dispatchThreadId.x + dispatchThreadId.y * g_simulationGridSize] = float4(0, 0, 0, 0);
	}
}
