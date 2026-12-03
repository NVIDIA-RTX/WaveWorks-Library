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

// Mip generation of both simulations for square power of two textures: a dispatch reads one mip level and writes the next 5,
// each thread group of 16x16 threads downsampling a 32x32 block of the source through shared memory. The including shader
// declares the constants, g_sourceMip and g_targetMip1 to g_targetMip5, and defines:
// - MIP_TARGET, the type of the targets
// - MIP_SAMPLER, a bilinear sampler
// - MIP_SOURCE_UV(uv, slice) and MIP_TARGET_TEXEL(texel, slice), the coordinates of a source sample and of a target texel,
//   slice being the Z index of the thread group

// The colors of the group while it downsamples, as half floats; x and y are flipped on access for a better access pattern
groupshared uint2 tempData1[17][17];

uint2 pack(float4 data)
{
	uint2 result;
	result.r = f32tof16(data.r) | f32tof16(data.g) << 16;
	result.g = f32tof16(data.b) | f32tof16(data.a) << 16;
	return result;
}

float4 unpack(uint2 data)
{
	float4 result;
	result.r = f16tof32(data.r);
	result.g = f16tof32(data.r >> 16);
	result.b = f16tof32(data.g);
	result.a = f16tof32(data.g >> 16);
	return result;
}

void downsampleStep(uint2 threadCoordsInGroup, uint3 groupCoordsInGrid, uint groupSize, uint stride, MIP_TARGET targetMip, bool needToWriteToSharedMemory)
{
	// Half of the stride
	uint h = stride / 2;

	// 1/stride x 1/stride of the threads work on this mip level
	if (all(threadCoordsInGroup.xy < groupSize / stride))
	{
		// Averaging pixels from shared memory
		float4 color1 = unpack(tempData1[(threadCoordsInGroup.y * stride) + 0][(threadCoordsInGroup.x * stride) + 0]);
		float4 color2 = unpack(tempData1[(threadCoordsInGroup.y * stride) + h][(threadCoordsInGroup.x * stride) + 0]);
		float4 color3 = unpack(tempData1[(threadCoordsInGroup.y * stride) + 0][(threadCoordsInGroup.x * stride) + h]);
		float4 color4 = unpack(tempData1[(threadCoordsInGroup.y * stride) + h][(threadCoordsInGroup.x * stride) + h]);
		float4 filteredColor = (color1 + color2 + color3 + color4) * 0.25;

		// No barrier is needed between reading and writing shared memory here: the threads write with a stride, and no
		// adjacent thread reads the data of the current thread before moving to the next mip level

		// Writing color to shared memory
		if (needToWriteToSharedMemory)
		{
			tempData1[threadCoordsInGroup.y * stride][threadCoordsInGroup.x * stride] = pack(filteredColor);
		}

		// Writing color to target MIP, which doesn't cover the whole group for the smallest mips
		uint2 outTexCoords = ((groupCoordsInGrid.xy * 16) / stride) + threadCoordsInGroup.xy;
		if (all(outTexCoords < (g_sourceMipSize / 2) / stride))
			targetMip[MIP_TARGET_TEXEL(outTexCoords, groupCoordsInGrid.z)] = filteredColor;
	}
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
	uint groupSize = 16;

	// Exiting if there is no work (source mip is smaller than 2x2)
	if (g_sourceMipSize < 2) return;

	uint2 threadCoordsInGroup = groupThreadId.xy;

	// Calculating texcoords for 1st smaller MIP
	float2 texCoords = float2(dispatchThreadId.xy + float2(0.5, 0.5)) / (g_sourceMipSize / 2.0);

	uint2 outTexCoords = dispatchThreadId.xy;

	// The texel of the 1st smaller mip level is one bilinear fetch, which averages the 4 source texels around its center
	float4 filteredColor = g_sourceMip.SampleLevel(MIP_SAMPLER, MIP_SOURCE_UV(texCoords, groupId.z), 0);

	// Writing color to shared memory
	if (g_sourceMipSize >= 4)
	{
		tempData1[threadCoordsInGroup.y][threadCoordsInGroup.x] = pack(filteredColor);
	}

	// Writing color to 1st smaller MIP, which doesn't cover the whole group for the smallest mips
	if (all(outTexCoords < g_sourceMipSize / 2))
		g_targetMip1[MIP_TARGET_TEXEL(outTexCoords.xy, groupId.z)] = filteredColor;

	// Exiting if there is no more work (source mip is smaller than 4x4)
	if (g_sourceMipSize < 4) return;
	// Ensuring that all the threads have written color to shared memory
	GroupMemoryBarrierWithGroupSync();
	// 1/2 x 1/2 of the threads work on the 2nd smaller mip level
	downsampleStep(threadCoordsInGroup.xy, groupId, groupSize, 2, g_targetMip2, (g_sourceMipSize < 8) ? false : true);

	// Exiting if there is no more work (source mip is smaller than 8x8)
	if (g_sourceMipSize < 8) return;
	// Ensuring that all the threads have written color to shared memory
	GroupMemoryBarrierWithGroupSync();
	// 1/4 x 1/4 of the threads work on the 3rd smaller mip level
	downsampleStep(threadCoordsInGroup.xy, groupId, groupSize, 4, g_targetMip3, (g_sourceMipSize < 16) ? false : true);

	// Exiting if there is no more work (source mip is smaller than 16x16)
	if (g_sourceMipSize < 16) return;
	// Ensuring that all the threads have written color to shared memory
	GroupMemoryBarrierWithGroupSync();
	// 1/8 x 1/8 of the threads work on the 4th smaller mip level
	downsampleStep(threadCoordsInGroup.xy, groupId, groupSize, 8, g_targetMip4, (g_sourceMipSize < 32) ? false : true);

	// Exiting if there is no more work (source mip is smaller than 32x32)
	if (g_sourceMipSize < 32) return;
	// Ensuring that all the threads have written color to shared memory
	GroupMemoryBarrierWithGroupSync();
	// 1/16 x 1/16 of the threads work on the 5th smaller mip level
	downsampleStep(threadCoordsInGroup.xy, groupId, groupSize, 16, g_targetMip5, false);
}
