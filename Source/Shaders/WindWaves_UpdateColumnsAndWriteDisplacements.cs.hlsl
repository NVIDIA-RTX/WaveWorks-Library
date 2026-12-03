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
    WIND_WAVES_FFT_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
};

StructuredBuffer<float2> g_ht_input : register(t0);
StructuredBuffer<float4> g_dt_input : register(t1);

RWTexture2D<float4> g_displacement_output : register(u0);

#include "WindWaves_FFT.hlsl"

// do fourier transform per row of Ht, Dt_x, Dt_y, write displacement texture (one CTA per column)
[numthreads(MAX_FFT_RESOLUTION/2, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	uint rowIdx = dispatchThreadId.x * 2;
	uint columnIdx = dispatchThreadId.y;
	uint reverseRowIdx = reversebits(rowIdx) >> m_32_minus_log2_resolution;

	int index = reverseRowIdx * m_resolution + columnIdx;
	int jndex = (m_half_resolution - reverseRowIdx) * m_resolution + columnIdx;

	float2 ht[2], dx[2], dy[2];
	if (rowIdx < m_resolution)
	{
		ht[0] = g_ht_input[index];
		ht[1] = g_ht_input[jndex];
		ht[1].y = -ht[1].y;

		float4 dti = g_dt_input[index];
		float4 dtj = g_dt_input[jndex];

		dx[0] = dti.xy;
		dx[1] = float2(dtj.x, -dtj.y);
		dy[0] = dti.zw;
		dy[1] = float2(dtj.z, -dtj.w);
	}

	fft(ht, dx, dy, dispatchThreadId.x);

	if (rowIdx < m_resolution)
	{
		float sgn = (dispatchThreadId.x + columnIdx) & 0x1 ? -1.0f : +1.0f;
		float scale = m_choppy_scale * sgn;

		g_displacement_output[uint2(columnIdx, dispatchThreadId.x)] =
			float4(dx[0].x * scale, dy[0].x * scale, ht[0].x * sgn, 0);
		g_displacement_output[uint2(columnIdx, dispatchThreadId.x + m_half_resolution)] =
			float4(dx[1].x * scale, dy[1].x * scale, ht[1].x * sgn, 0);
	}
}
