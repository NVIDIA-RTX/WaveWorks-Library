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
    WIND_WAVES_COPY_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
};

Texture2D<float4> g_sourceDisplacements1 : register(t0);
Texture2D<float4> g_sourceDisplacements2 : register(t1);
Texture2D<float4> g_sourceDisplacements3 : register(t2);
Texture2D<float4> g_sourceDisplacements4 : register(t3);
Texture2D<float4> g_sourceGradients1 : register(t4);
Texture2D<float4> g_sourceGradients2 : register(t5);
Texture2D<float4> g_sourceGradients3 : register(t6);
Texture2D<float4> g_sourceGradients4 : register(t7);
Texture2D<float4> g_sourceMoments1 : register(t8);
Texture2D<float4> g_sourceMoments2 : register(t9);
Texture2D<float4> g_sourceMoments3 : register(t10);
Texture2D<float4> g_sourceMoments4 : register(t11);
Texture2D<float> g_sourceFoamEnergy1 : register(t12);
Texture2D<float> g_sourceFoamEnergy2 : register(t13);
Texture2D<float> g_sourceFoamEnergy3 : register(t14);
Texture2D<float> g_sourceFoamEnergy4 : register(t15);

RWTexture2DArray<float4> g_targetDisplacementsArray : register(u0);
RWTexture2DArray<float4> g_targetGradientsArray : register(u1);
RWTexture2DArray<float4> g_targetMomentsArray : register(u2);

SamplerState g_SamplerLinearWrap : register(s0);
SamplerState g_SamplerLinearClamp : register(s1);

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupId : SV_GroupID)
{
	// Calculating texcoords
	float2 texCoords = float2(dispatchThreadId.xy + float2(0.5, 0.5)) / float(g_targetTextureSize);

	// Reading the data from source textures, with bilinear filtering	
	float4 displacements;
	float4 gradients;
	float4 moments;

	// The foam comes from the foam energy: the w channel of the gradients only holds an intermediate result of the foam blur
	if (groupId.z == 0)
	{
		displacements = g_sourceDisplacements1.SampleLevel(g_SamplerLinearWrap, texCoords, 0); 
		gradients = g_sourceGradients1.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		moments = g_sourceMoments1.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		gradients.w = g_sourceFoamEnergy1.SampleLevel(g_SamplerLinearWrap, texCoords, 0);

	}
	else if (groupId.z == 1)
	{
		displacements = g_sourceDisplacements2.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		gradients = g_sourceGradients2.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		moments = g_sourceMoments2.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		gradients.w = g_sourceFoamEnergy2.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
	}
	else if (groupId.z == 2)
	{
		displacements = g_sourceDisplacements3.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		gradients = g_sourceGradients3.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		moments = g_sourceMoments3.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		gradients.w = g_sourceFoamEnergy3.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
	}
	else
	{
		displacements = g_sourceDisplacements4.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		gradients = g_sourceGradients4.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		moments = g_sourceMoments4.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
		gradients.w = g_sourceFoamEnergy4.SampleLevel(g_SamplerLinearWrap, texCoords, 0);
	}

	// Writing the data to target texture arrays
	g_targetDisplacementsArray[uint3(dispatchThreadId.xy, groupId.z)] = displacements;
	g_targetGradientsArray[uint3(dispatchThreadId.xy, groupId.z)] = gradients;
	g_targetMomentsArray[uint3(dispatchThreadId.xy, groupId.z)] = moments;
}