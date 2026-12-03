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

// Inverse FFT of 4 complex signals at once, shared by the row and column passes of the Local Waves simulation.
// Needs MAX_FFT_RESOLUTION and the g_simulationGridSize constant

groupshared float2 tempData1[MAX_FFT_RESOLUTION / 2];
groupshared float2 tempData2[MAX_FFT_RESOLUTION / 2];
groupshared float2 tempData3[MAX_FFT_RESOLUTION / 2];
groupshared float2 tempData4[MAX_FFT_RESOLUTION / 2];

// input is bit-reversed threadIdx and threadIdx+1
// output is threadIdx and threadIdx + resolution/2
void fft(inout float2 data1[2], inout float2 data2[2], inout float2 data3[2], inout float2 data4[2], uint threadIdx)
{
	bool flag = false;
	float scale = 3.14159265359f * 0.5f; // PI/2
	uint halfResolution = g_simulationGridSize / 2;

	if (threadIdx < halfResolution)
	{
		uint i = threadIdx;

		float2 d1 = data1[1];
		float2 d2 = data2[1];
		float2 d3 = data3[1];
		float2 d4 = data4[1];

		data1[1] = data1[0] - d1;
		data1[0] = data1[0] + d1;
		data2[1] = data2[0] - d2;
		data2[0] = data2[0] + d2;
		data3[1] = data3[0] - d3;
		data3[0] = data3[0] + d3;
		data4[1] = data4[0] - d4;
		data4[0] = data4[0] + d4;

		flag = threadIdx & 1;

		// much slower: tempData2[i] = data2[!flag];
		if (flag)
		{
			tempData1[i] = data1[0];
			tempData2[i] = data2[0];
			tempData3[i] = data3[0];
			tempData4[i] = data4[0];
		}
		else
		{
			tempData1[i] = data1[1];
			tempData2[i] = data2[1];
			tempData3[i] = data3[1];
			tempData4[i] = data4[1];
		}
	}

	// Each stage reads what other threads wrote in the previous one. Threads are not guaranteed to run in lockstep,
	// not even in groups of 8, so every stage ends with a barrier that synchronizes the whole group
	GroupMemoryBarrierWithGroupSync();

	for (uint stride = 2; stride < g_simulationGridSize; stride <<= 1, scale *= 0.5f)
	{
		if (threadIdx < halfResolution)
		{
			uint i = threadIdx ^ (stride - 1);
			uint j = threadIdx & (stride - 1);

			// much slower: data2[!flag] = tempData2[i];
			if (flag)
			{
				data1[0] = tempData1[i];
				data2[0] = tempData2[i];
				data3[0] = tempData3[i];
				data4[0] = tempData4[i];
			}
			else
			{
				data1[1] = tempData1[i];
				data2[1] = tempData2[i];
				data3[1] = tempData3[i];
				data4[1] = tempData4[i];
			}

			float sin, cos;
			sincos(j * scale, sin, cos);

			float2 d1 = float2(
				cos * data1[1].x - sin * data1[1].y,
				sin * data1[1].x + cos * data1[1].y);
			float2 d2 = float2(
				cos * data2[1].x - sin * data2[1].y,
				sin * data2[1].x + cos * data2[1].y);
			float2 d3 = float2(
				cos * data3[1].x - sin * data3[1].y,
				sin * data3[1].x + cos * data3[1].y);
			float2 d4 = float2(
				cos * data4[1].x - sin * data4[1].y,
				sin * data4[1].x + cos * data4[1].y);

			data1[1] = data1[0] - d1;
			data1[0] = data1[0] + d1;
			data2[1] = data2[0] - d2;
			data2[0] = data2[0] + d2;
			data3[1] = data3[0] - d3;
			data3[0] = data3[0] + d3;
			data4[1] = data4[0] - d4;
			data4[0] = data4[0] + d4;

			flag = threadIdx & stride;

			// much slower: tempData2[i] = data2[!flag];
			if (flag)
			{
				tempData1[i] = data1[0];
				tempData2[i] = data2[0];
				tempData3[i] = data3[0];
				tempData4[i] = data4[0];
			}
			else
			{
				tempData1[i] = data1[1];
				tempData2[i] = data2[1];
				tempData3[i] = data3[1];
				tempData4[i] = data4[1];
			}
		}

		GroupMemoryBarrierWithGroupSync();
	}
}
