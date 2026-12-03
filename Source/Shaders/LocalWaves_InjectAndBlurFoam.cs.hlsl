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

cbuffer CS_CBUFFER							: register (b0)
{
	LOCAL_WAVES_FOAM_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
}

Texture2D<float4>	g_gradientsInput									: register(t0);
RWTexture2D<float>	g_foamEnergyOutput									: register(u0);
SamplerState g_bilinearSampler											: register(s0);

// ---------------------------------------------------------------------------
// Compute shader
// ---------------------------------------------------------------------------

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	if ((dispatchThreadId.x < g_simulationGridSize) && (dispatchThreadId.y < g_simulationGridSize))
	{
		// Calculating texcoords for blurring the foam
		float2 texCoords = float2(dispatchThreadId.xy + float2(0.5, 0.5)) / (g_simulationGridSize - 0.0);

		// Blurring along X dimension here
		float2 uvOffset = float2(g_foamSpatialDissipation, 0);

		// Blur with variable size kernel is done by doing 4 bilinear samples, 
		// each sample is slightly offset from the center point
		float foamEnergy1 = g_gradientsInput.SampleLevel(g_bilinearSampler, texCoords - uvOffset * 2.0, 0).w;
		float foamEnergy2 = g_gradientsInput.SampleLevel(g_bilinearSampler, texCoords - uvOffset * 1.0, 0).w;
		float foamEnergy3 = g_gradientsInput.SampleLevel(g_bilinearSampler, texCoords + uvOffset * 1.0, 0).w;
		float foamEnergy4 = g_gradientsInput.SampleLevel(g_bilinearSampler, texCoords + uvOffset * 2.0, 0).w;

		// Calculating amount of foam to inject to foam texture, which keeps the energy in [0, 1] as for the wind waves
		float J = max(0.0, g_gradientsInput.Load(uint3(dispatchThreadId.xy, 0)).z);
		float foamOutput = (foamEnergy1 + foamEnergy2 + foamEnergy3 + foamEnergy4) * 0.25;

		foamOutput += max(0, 1.0 - J - g_foamGenerationThreshold) * g_foamGenerationAmount;
		foamOutput = min(1.0, foamOutput);

		// Writing the result
		g_foamEnergyOutput[dispatchThreadId.xy] = foamOutput;
	}
}
