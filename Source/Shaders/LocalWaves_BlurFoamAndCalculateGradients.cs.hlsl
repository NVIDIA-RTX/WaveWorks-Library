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

Texture2D<float>	g_foamEnergyInput									: register(t0);
Texture2D<float4>	g_displacementsInput								: register(t1);
RWTexture2D<float4>	g_gradientsOutput									: register(u0);
SamplerState g_bilinearSampler											: register(s0);


// ---------------------------------------------------------------------------
// Compute shader
// ---------------------------------------------------------------------------

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	uint i = dispatchThreadId.x;
	uint j = dispatchThreadId.y;

	// Calculating data everywhere except 1 texel wide border of the simulation domain
	if ((dispatchThreadId.x < g_simulationGridSize - 1) && (dispatchThreadId.y < g_simulationGridSize - 1) &&
		(dispatchThreadId.x > 0) && (dispatchThreadId.y > 0))
	{
		// Calculating gradients
		float texelsPerMeter = g_simulationGridSize / g_simulationWorldspaceSize;

		float3 displacementLeft = texelsPerMeter * g_displacementsInput.Load(uint3(i - 1, j, 0)).xyz;
		float3 displacementRight = texelsPerMeter * g_displacementsInput.Load(uint3(i + 1, j, 0)).xyz;
		float3 displacementBack = texelsPerMeter * g_displacementsInput.Load(uint3(i, j - 1, 0)).xyz;
		float3 displacementFront = texelsPerMeter * g_displacementsInput.Load(uint3(i, j + 1, 0)).xyz;

		// Only the vertical displacements: with the lateral ones too, the gradients are more correct, but the normals alias on
		// very short and sharp waves
		float2 gradients = 0.5 * float2(displacementLeft.z - displacementRight.z, displacementBack.z - displacementFront.z);

		// Calculating Jacobian correlation from the partial differential of displacement field
		float2 Dx = (displacementRight.xy - displacementLeft.xy);
		float2 Dy = (displacementFront.xy - displacementBack.xy);
		float J = (1.0f + Dx.x) * (1.0f + Dy.y) - Dx.y * Dy.x;

		// Calculating texcoords for blurring the foam
		float2 texCoords = float2(dispatchThreadId.xy + float2(0.5, 0.5)) / (g_simulationGridSize - 0.0);

		// Blurring along Y dimension here
		float2 uvOffset = float2(0, g_foamSpatialDissipation);

		// Blur with variable size kernel is done by doing 4 bilinear samples, 
		// each sample is slightly offset from the center point
		float foamEnergy1 = g_foamEnergyInput.SampleLevel(g_bilinearSampler, texCoords - uvOffset * 2.0, 0).x;
		float foamEnergy2 = g_foamEnergyInput.SampleLevel(g_bilinearSampler, texCoords - uvOffset * 1.0, 0).x;
		float foamEnergy3 = g_foamEnergyInput.SampleLevel(g_bilinearSampler, texCoords + uvOffset * 1.0, 0).x;
		float foamEnergy4 = g_foamEnergyInput.SampleLevel(g_bilinearSampler, texCoords + uvOffset * 2.0, 0).x;
		float blurredFoam = (foamEnergy1 + foamEnergy2 + foamEnergy3 + foamEnergy4) * 0.25;

		// Applying temporal dissipation for foam 
		blurredFoam *= g_foamTemporalDissipation;

		// Writing the gradient, Jacobian and foam
		g_gradientsOutput[uint2(i, j)] = float4(gradients, J, blurredFoam);
	}

	// Writing data for the border of the simulation domain, the displacements there are already at rest
	if ((dispatchThreadId.x == 0) || (dispatchThreadId.y == 0) ||
		(dispatchThreadId.x == g_simulationGridSize - 1) || (dispatchThreadId.y == g_simulationGridSize - 1))
	{
		g_gradientsOutput[uint2(i, j)] = float4(0, 0, 1.0, 0);
	}

}
