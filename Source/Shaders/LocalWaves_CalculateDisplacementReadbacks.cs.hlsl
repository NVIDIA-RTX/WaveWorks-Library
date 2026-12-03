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

#include "WaveWorks_ConstantBuffers.hlsl"

cbuffer CDCB : register(b0)
{
	LOCAL_WAVES_READBACK_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
};

// WaveWorks binds textures before structured buffers
Texture2D g_displacementTexture					: register(t0);

StructuredBuffer<float2> g_readbackPositions	: register(t1);

RWStructuredBuffer<float4> g_readbackResults	: register(u0);

// The border of the simulation domain is at rest, so clamping reads back zero displacements outside of the domain
SamplerState g_bilinearSamplerClamp				: register(s1);

float3 Displacement(float2 position)
{
	float2 uv = (position - g_SimulationDomainCenter) / g_SimulationDomainSize + float2(0.5, 0.5);
	return g_displacementTexture.SampleLevel(g_bilinearSamplerClamp, uv, 0).xyz;
}

[numthreads(WAVEWORKS_READBACK_WORKGROUP_SIZE, 1, 1)]
void main( uint3 dispatchThreadId : SV_DispatchThreadID )
{
	uint readbackIndex = dispatchThreadId.x;

	if (readbackIndex < g_numberOfReadbackSamples)
	{
		float2 position = g_readbackPositions[readbackIndex];

		// Fixed point iteration for the undisplaced point that lateral displacement moves to the readback position
		float2 undisplacedPosition = position;
		for (uint i = 0; i < g_numberOfIterations; i++)
			undisplacedPosition = position - Displacement(undisplacedPosition).xy;

		float3 displacement = Displacement(undisplacedPosition);
		g_readbackResults[readbackIndex] = float4(displacement, length(undisplacedPosition + displacement.xy - position));
	}
}
