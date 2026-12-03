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
	WIND_WAVES_READBACK_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
};

// WaveWorks binds textures before structured buffers
Texture2D g_displacementTextureCascade0			: register(t0);
Texture2D g_displacementTextureCascade1			: register(t1);
Texture2D g_displacementTextureCascade2			: register(t2);
Texture2D g_displacementTextureCascade3			: register(t3);

StructuredBuffer<float2> g_readbackPositions	: register(t4);

RWStructuredBuffer<float4> g_readbackResults	: register(u0);

SamplerState g_bilinearSampler					: register(s0);

float2 CascadeUV(float2 position, float scale, float shift)
{
	float2 uv = position * scale + float2(shift, shift);
	return uv + g_UVWarpingAmplitude * float2(cos(uv.y * g_UVWarpingFrequency), sin(uv.x * g_UVWarpingFrequency));
}

// Displacement of the water surface point with the given undisplaced position, summed over all cascades
float3 Displacement(float2 position)
{
	return g_displacementTextureCascade0.SampleLevel(g_bilinearSampler, CascadeUV(position, g_UVScales.x, g_UVShifts.x), 0).xyz +
	       g_displacementTextureCascade1.SampleLevel(g_bilinearSampler, CascadeUV(position, g_UVScales.y, g_UVShifts.y), 0).xyz +
	       g_displacementTextureCascade2.SampleLevel(g_bilinearSampler, CascadeUV(position, g_UVScales.z, g_UVShifts.z), 0).xyz +
	       g_displacementTextureCascade3.SampleLevel(g_bilinearSampler, CascadeUV(position, g_UVScales.w, g_UVShifts.w), 0).xyz;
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
