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

#pragma once

namespace WaveWorks
{
    struct SimulationLibrary;

    enum class Result : uint32_t
    {
        SUCCESS = 0,
        FAILURE = 1,
        INVALID_ARGUMENT = 2,
        NEED_REALLOCATION = 3,
        NOT_READY = 4, // the CPU tasks of the simulation step haven't all run yet
        MAX_NUM
    };

    enum class SimulationType : uint32_t
    {
	    WIND_WAVES,
        LOCAL_WAVES,
	
        MAX_NUM
    };

    enum class WindWavesSimulationQuality : uint32_t
    {
        NORMAL, 
        HIGH,
        EXTREME,

        MAX_NUM
    };

    enum class LocalWavesSimulationQuality : uint32_t
    {
        LOCAL_WAVES_256,
        LOCAL_WAVES_512,
        LOCAL_WAVES_1024,
        LOCAL_WAVES_2048,

        MAX_NUM
    };

    enum class SimulationBackend : uint32_t
    {
        // The whole simulation runs in the compute dispatches
        GPU,

        // Wind waves only: the FFT simulation runs in CPU tasks that the application schedules (see GetCPUSimulationStages),
        // and the application uploads its results (see GetSimulationUploads). The dispatches compute the gradients, the foam,
        // the mips and the readbacks, without double precision
        CPU,

        MAX_NUM
    };

    enum class ResourceType : uint32_t
    {
        // INPUTS ===========================================================================================================================

        // Wind waves simulation
        IN_GAUSS_BUFFER_CASCADE0 = 0,
        IN_GAUSS_BUFFER_CASCADE1,
        IN_GAUSS_BUFFER_CASCADE2,
        IN_GAUSS_BUFFER_CASCADE3,

        // Structured buffers of float2 world space positions in meters, with at least readbackNum entries
        // Only used when readbackNum in the simulation settings is not 0
        IN_WIND_READBACK_POSITIONS,
        IN_LOCAL_READBACK_POSITIONS,


        // OUTPUTS ==========================================================================================================================
	
        // Wind waves simulation
        // Displacements, gradients and moments are texture arrays
        OUT_WIND_DISPLACEMENTS,
        OUT_WIND_GRADIENTS,
        OUT_WIND_MOMENTS,

        // Local waves simulation
        // Displacements and gradients are RGBA16_SFLOAT textures with full mip chains, sized as reported by GetOutputDetails
        OUT_LOCAL_DISPLACEMENTS,
        OUT_LOCAL_GRADIENTS,

        // Structured buffers of float4 with at least readbackNum entries, one per readback position:
        // xyz is the displacement of the water surface point found above the position, w is its remaining horizontal
        // distance to the position in meters (see readbackIterations in the simulation settings)
        OUT_WIND_READBACK_RESULTS,
        OUT_LOCAL_READBACK_RESULTS,

        // POOLS ============================================================================================================================

        // Only used by the dispatches of a simulation step, can be reused by the application in between
        TRANSIENT_POOL,

        // Dedicated to WaveWorks, keeps the simulation state between steps
        PERMANENT_POOL,

        MAX_NUM,
    };

    enum class Format : uint32_t
    {
        R8_UNORM,
        R8_SNORM,
        R8_UINT,
        R8_SINT,

        RG8_UNORM,
        RG8_SNORM,
        RG8_UINT,
        RG8_SINT,

        RGBA8_UNORM,
        RGBA8_SNORM,
        RGBA8_UINT,
        RGBA8_SINT,
        RGBA8_SRGB,

        R16_UNORM,
        R16_SNORM,
        R16_UINT,
        R16_SINT,
        R16_SFLOAT,

        RG16_UNORM,
        RG16_SNORM,
        RG16_UINT,
        RG16_SINT,
        RG16_SFLOAT,

        RGBA16_UNORM,
        RGBA16_SNORM,
        RGBA16_UINT,
        RGBA16_SINT,
        RGBA16_SFLOAT,

        R32_UINT,
        R32_SINT,
        R32_SFLOAT,

        RG32_UINT,
        RG32_SINT,
        RG32_SFLOAT,

        RGB32_UINT,
        RGB32_SINT,
        RGB32_SFLOAT,

        RGBA32_UINT,
        RGBA32_SINT,
        RGBA32_SFLOAT,

        R10_G10_B10_A2_UNORM,
        R10_G10_B10_A2_UINT,
        R11_G11_B10_UFLOAT,
        R9_G9_B9_E5_UFLOAT,

        MAX_NUM
    };

    enum class DescriptorType : uint32_t
    {
        TEXTURE,
        STORAGE_TEXTURE,
        STRUCTURED_BUFFER, // Structured buffer SRV
        STORAGE_STRUCTURED_BUFFER, // Structured buffer UAV

        MAX_NUM
    };

    enum class Sampler : uint32_t
    {
	    // WaveWorks simulation uses only bilinear samples internally
        LINEAR_WRAP,
        LINEAR_CLAMP, 

        MAX_NUM
    };

    // Allocate and Free are both set, or both null for the default allocator; WaveWorks doesn't call Reallocate. WaveWorks allocates
    // memory in CreateSimulationLibrary, GetGaussData and GetCPUSimulationStages, which return FAILURE when Allocate returns null;
    // the other functions don't allocate
    struct MemoryAllocatorInterface
    {
        void* (*Allocate)(void* userArg, size_t size, size_t alignment);
        void* (*Reallocate)(void* userArg, void* memory, size_t size, size_t alignment);
        void (*Free)(void* userArg, void* memory);
        void* userArg;
    };

    struct SPIRVBindingOffsets
    {
        uint32_t textureOffset;
        uint32_t samplerOffset;
        uint32_t constantBufferOffset;
        uint32_t storageTextureAndBufferOffset;
    };

    struct LibraryDesc
    {
        SPIRVBindingOffsets spirvBindingOffsets;
        const SimulationType* supportedSimulationTypes;
        uint32_t supportedSimulationTypesNum;
        uint8_t versionMajor;
        uint8_t versionMinor;
        uint8_t versionBuild;
    };

    struct SimulationDesc
    {
        SimulationType type;
        uint32_t quality; // WindWavesSimulationQuality / LocalWavesSimulationQuality cast to uint32_t
        SimulationBackend backend;
    };

    struct LibraryCreationDesc
    {
        MemoryAllocatorInterface memoryAllocatorInterface;

        // At most one simulation of each type
        const SimulationDesc* requestedSimulations;
        uint32_t requestedSimulationsNum;

        // Checks the settings and the Local Waves disturbances: invalid ones are rejected with INVALID_ARGUMENT instead of being used.
        // Without validation they are used as they are, except that a negative or non-finite time step counts as zero, non-finite
        // disturbances are skipped, and the Local Waves water stays as it is without a valid domain size
        bool enableValidation : 1;
    };

    struct ResourceDesc
    {
        const char* name;
        bool isStructuredBuffer;

        // Structured buffer related fields
        uint32_t structStride;
        uint32_t byteSize;

        // Texture related fields
        Format format;
        uint16_t width;
        uint16_t height;
        uint16_t depth; 
        uint16_t numMipLevels;
    };

    struct Resource
    {
        DescriptorType stateNeeded;
        ResourceType type;
        uint16_t indexInPool;
        uint16_t baseArraySlice;
        uint16_t numArraySlices;
        uint16_t baseMipLevel;
        uint16_t numMipLevels;
    };

    struct DescriptorRangeDesc
    {
        DescriptorType descriptorType;
        uint32_t baseRegisterIndex;
        uint32_t descriptorNum;
    };

    struct ComputeShader
    {
        const void* bytecode;
        uint64_t size;
    };

    struct StaticSamplerDesc
    {
        Sampler sampler;
        uint32_t registerIndex;
    };

    struct PipelineDesc
    {
        ComputeShader computeShaderDXIL;
        ComputeShader computeShaderSPIRV;
        const char* shaderFileName;
        const char* shaderEntryPointName;
        const DescriptorRangeDesc* descriptorRanges;
        uint32_t descriptorRangeNum;
    };

    // Totals over all the dispatches, to size descriptor pools
    struct DescriptorSetDesc
    {
        uint32_t setNum;
        uint32_t constantBufferNum;
        uint32_t textureNum;
        uint32_t storageTextureNum;
        uint32_t structuredBufferNum;
        uint32_t storageStructuredBufferNum;
        uint32_t maxDescriptorRangeNumPerPipeline;
    };

    struct ConstantBufferDesc
    {
        uint32_t registerIndex;
        uint32_t maxDataSize;
    };

    struct PrecalculatedGaussData
    {
        float2* pGaussData[4];
        uint32_t pGaussDataSize[4]; // in bytes
    };

    struct ImplementationDesc
    {
        const PipelineDesc* pipelines;
        uint32_t pipelineNum;
        const StaticSamplerDesc* staticSamplers;
        uint32_t staticSamplerNum;
        const ResourceDesc* permanentPool;
        uint32_t permanentPoolSize;
        const ResourceDesc* transientPool;
        uint32_t transientPoolSize;
        ConstantBufferDesc constantBufferDesc;
        DescriptorSetDesc descriptorSetDesc;
    };

    struct DispatchDesc
    {
        const char* name;
        const Resource* resources; // the resources of the descriptor ranges of ImplementationDesc::pipelines[pipelineIndex], one range after the other
        uint32_t resourceNum;
        const uint8_t* constantBufferData;
        uint32_t constantBufferDataSize;
        uint16_t pipelineIndex;
        uint16_t numGroupsX;
        uint16_t numGroupsY;
        uint16_t numGroupsZ;
    };

    // CPU tasks of a simulation step: the tasks of a stage are independent of each other
    struct CPUStageDesc
    {
        const char* name;
        uint32_t taskNum;
    };

    // Data to copy into a mip level of a pool texture, with the format and the size of the texture's ResourceDesc
    struct UploadDesc
    {
        const char* name;
        ResourceType type; // TRANSIENT_POOL or PERMANENT_POOL
        uint16_t indexInPool;
        uint16_t arraySlice;
        uint16_t mipLevel;
        const void* data;
        uint32_t rowPitch; // in bytes
    };

    struct OutputDetails
    {
        // The following parameters are valid for wind waves simulation and local waves simulation
        uint32_t width;
        uint32_t height;
        uint32_t numArraySlices;
        uint32_t numMipLevels;
        float foamWhitecapsThreshold;

        // The following parameters are only valid for wind waves simulation
        float cascade0UVScale;
        float cascade1UVScale;
        float cascade2UVScale;
        float cascade3UVScale;
        float cascade0UVOffset;
        float cascade1UVOffset;
        float cascade2UVOffset;
        float cascade3UVOffset;
        float cascadeToCascadeScale;
        float maxDisplacementEstimate;
    };
}
