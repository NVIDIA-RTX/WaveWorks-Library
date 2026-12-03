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

// Inverse FFT of 3 complex signals at once, shared by the row and column passes of the wind waves simulation.
// Needs MAX_FFT_RESOLUTION and the m_resolution and m_half_resolution constants

groupshared float2 uData[MAX_FFT_RESOLUTION/2];
groupshared float2 vData[MAX_FFT_RESOLUTION/2];
groupshared float2 wData[MAX_FFT_RESOLUTION/2];

// input is bit-reversed threadIdx and threadIdx+1
// output is threadIdx and threadIdx + resolution/2
void fft(inout float2 u[2], inout float2 v[2], inout float2 w[2], uint threadIdx)
{
	bool flag = false;
	float scale = 3.14159265359f * 0.5f; // PI/2

	if(threadIdx < m_half_resolution)
	{
		uint i = threadIdx;

		float2 du = u[1];
		float2 dv = v[1];
		float2 dw = w[1];

		u[1] = u[0] - du;
		u[0] = u[0] + du;
		v[1] = v[0] - dv;
		v[0] = v[0] + dv;
		w[1] = w[0] - dw;
		w[0] = w[0] + dw;

		flag = threadIdx & 1;

		if(flag)
		{
			uData[i] = u[0];
			vData[i] = v[0];
			wData[i] = w[0];
		} else {
			uData[i] = u[1];
			vData[i] = v[1];
			wData[i] = w[1];
		}
	}

	// Each stage reads what other threads wrote in the previous one. Threads are not guaranteed to run in lockstep,
	// not even in groups of 8, so every stage ends with a barrier that synchronizes the whole group
	GroupMemoryBarrierWithGroupSync();

	[unroll(8)] // log2(MAX_FFT_RESOLUTION) - 1
	for(uint stride = 2; stride < m_resolution; stride <<= 1, scale *= 0.5f)
	{
		if(threadIdx < m_half_resolution)
		{
			uint i = threadIdx ^ (stride-1);
			uint j = threadIdx & (stride-1);

			if(flag)
			{
				u[0] = uData[i];
				v[0] = vData[i];
				w[0] = wData[i];
			} else {
				u[1] = uData[i];
				v[1] = vData[i];
				w[1] = wData[i];
			}

			float sin, cos;
			sincos(j * scale, sin, cos);

			float2 du = float2(
				cos * u[1].x - sin * u[1].y,
				sin * u[1].x + cos * u[1].y);
			float2 dv = float2(
				cos * v[1].x - sin * v[1].y,
				sin * v[1].x + cos * v[1].y);
			float2 dw = float2(
				cos * w[1].x - sin * w[1].y,
				sin * w[1].x + cos * w[1].y);

			u[1] = u[0] - du;
			u[0] = u[0] + du;
			v[1] = v[0] - dv;
			v[0] = v[0] + dv;
			w[1] = w[0] - dw;
			w[0] = w[0] + dw;

			flag = threadIdx & stride;

			if(flag)
			{
				uData[i] = u[0];
				vData[i] = v[0];
				wData[i] = w[0];
			} else {
				uData[i] = u[1];
				vData[i] = v[1];
				wData[i] = w[1];
			}
		}

		GroupMemoryBarrierWithGroupSync();
	}
}
