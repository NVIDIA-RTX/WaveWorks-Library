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

// The mip levels of all the slices of a texture array at once, the Z index of the thread group is the slice

cbuffer globalConstants : register(b0)
{
    WAVEWORKS_MIP_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
};

Texture2DArray<float4> g_sourceMip : register(t0);

RWTexture2DArray<float4> g_targetMip1 : register(u0);
RWTexture2DArray<float4> g_targetMip2 : register(u1);
RWTexture2DArray<float4> g_targetMip3 : register(u2);
RWTexture2DArray<float4> g_targetMip4 : register(u3);
RWTexture2DArray<float4> g_targetMip5 : register(u4);

SamplerState g_SamplerLinearWrap : register(s0);

#define MIP_TARGET RWTexture2DArray<float4>
#define MIP_SAMPLER g_SamplerLinearWrap
#define MIP_SOURCE_UV(uv, slice) float3(uv, slice)
#define MIP_TARGET_TEXEL(texel, slice) uint3(texel, slice)

#include "WaveWorks_GenerateMipmaps.hlsl"
