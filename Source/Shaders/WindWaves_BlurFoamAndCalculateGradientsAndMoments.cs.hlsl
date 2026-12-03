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
    WIND_WAVES_FOAM_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
};

Texture2D<float> g_foamEnergyInput : register(t0);
Texture2D<float4> g_displacementsInput : register(t1);

RWTexture2D<float4> g_gradientsOutput : register(u0);
RWTexture2D<float4> g_momentsOutput : register(u1);

SamplerState g_SamplerLinearWrap : register(s0);
SamplerState g_SamplerLinearClamp : register(s1);

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	// Calculating the center position where to load displacements from
	uint2 ijC = dispatchThreadId.xy;

	// Calculating the surround positions where to load displacements from
	uint2 ijL = uint2(ijC.x + (g_simulationGridSize - 1), ijC.y);
	uint2 ijR = uint2(ijC.x + 1, ijC.y);
	uint2 ijB = uint2(ijC.x, ijC.y + (g_simulationGridSize - 1));
	uint2 ijF = uint2(ijC.x, ijC.y + 1);
	if (ijL.x >= g_simulationGridSize) ijL.x -= g_simulationGridSize;
	if (ijR.x >= g_simulationGridSize) ijR.x -= g_simulationGridSize;
	if (ijF.y >= g_simulationGridSize) ijF.y -= g_simulationGridSize;
	if (ijB.y >= g_simulationGridSize) ijB.y -= g_simulationGridSize;

	// Calculating gradients
	float3 displacementCenter = g_texelsPerMeter * g_displacementsInput.Load(float3(ijC, 0)).xyz;
	float3 displacementLeft = g_texelsPerMeter * g_displacementsInput.Load(float3(ijL, 0)).xyz;
	float3 displacementRight = g_texelsPerMeter * g_displacementsInput.Load(float3(ijR, 0)).xyz;
	float3 displacementBack = g_texelsPerMeter * g_displacementsInput.Load(float3(ijB, 0)).xyz;
	float3 displacementFront = g_texelsPerMeter * g_displacementsInput.Load(float3(ijF, 0)).xyz;

	// The gradient calculation takes lateral displacements in account
	float gradientLeft = -(displacementCenter.z - displacementLeft.z) / max(0.1, (displacementCenter.x - displacementLeft.x + 1.0));
	float gradientRight = -(displacementRight.z - displacementCenter.z) / max(0.1, (displacementRight.x - displacementCenter.x + 1.0));
	float gradientFront = -(displacementFront.z - displacementCenter.z) / max(0.1, (displacementFront.y - displacementCenter.y + 1.0));
	float gradientBack = -(displacementCenter.z - displacementBack.z) / max(0.1, (displacementCenter.y - displacementBack.y + 1.0));

	float2 gradients = float2((gradientLeft + gradientRight) / 2.0, (gradientFront + gradientBack) / 2.0);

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
	float foamEnergy1 = g_foamEnergyInput.SampleLevel(g_SamplerLinearWrap, texCoords - uvOffset * 2.0, 0).x;
	float foamEnergy2 = g_foamEnergyInput.SampleLevel(g_SamplerLinearWrap, texCoords - uvOffset * 1.0, 0).x;
	float foamEnergy3 = g_foamEnergyInput.SampleLevel(g_SamplerLinearWrap, texCoords + uvOffset * 1.0, 0).x;
	float foamEnergy4 = g_foamEnergyInput.SampleLevel(g_SamplerLinearWrap, texCoords + uvOffset * 2.0, 0).x;
	float blurredFoam = (foamEnergy1 + foamEnergy2 + foamEnergy3 + foamEnergy4) * 0.25;

	// Applying temporal dissipation for foam 
	blurredFoam *= g_foamTemporalDissipation;

	// Writing the gradient, Jacobian and foam
	g_gradientsOutput[ijC] = float4(gradients, J, blurredFoam);

	// Calculate second moments
	float3 moments = float3(gradients.x*gradients.x, gradients.y*gradients.y, gradients.x*gradients.y);

	// Writing the moments
	g_momentsOutput[ijC] = float4(moments, 1.0);
}
