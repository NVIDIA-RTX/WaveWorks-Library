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

#include <new>
#include <vector>

#if _WIN32
#include <malloc.h>

inline void* AlignedMalloc(void* userArg, size_t size, size_t alignment)
{
    return _aligned_malloc(size, alignment);
}

inline void AlignedFree(void* userArg, void* memory)
{
    _aligned_free(memory);
}

#elif __linux__
#include <cstdlib>

inline uint8_t* AlignMemory(uint8_t* memory, size_t alignment)
{
    return (uint8_t*)((size_t(memory) + alignment - 1) & ~(alignment - 1));
}

inline void* AlignedMalloc(void* userArg, size_t size, size_t alignment)
{
    uint8_t* memory = (uint8_t*)malloc(size + sizeof(uint8_t*) + alignment - 1);

    if (memory == nullptr)
        return nullptr;

    uint8_t* alignedMemory = AlignMemory(memory + sizeof(uint8_t*), alignment);
    uint8_t** memoryHeader = (uint8_t**)alignedMemory - 1;
    *memoryHeader = memory;

    return alignedMemory;
}

inline void AlignedFree(void* userArg, void* memory)
{
    if (memory == nullptr)
        return;

    uint8_t** memoryHeader = (uint8_t**)memory - 1;
    uint8_t* oldMemory = *memoryHeader;
    free(oldMemory);
}

#endif

inline void CheckAndSetDefaultAllocator(MemoryAllocatorInterface& memoryAllocatorInterface)
{
    if (memoryAllocatorInterface.Allocate != nullptr)
        return;

    // WaveWorks doesn't call Reallocate
    memoryAllocatorInterface.Allocate = AlignedMalloc;
    memoryAllocatorInterface.Reallocate = nullptr;
    memoryAllocatorInterface.Free = AlignedFree;
}

template<typename T>
struct StdAllocator
{
    typedef T value_type;
    typedef size_t size_type;
    typedef ptrdiff_t difference_type;
    typedef std::true_type propagate_on_container_move_assignment;
    typedef std::false_type is_always_equal;

    StdAllocator(const MemoryAllocatorInterface& memoryAllocatorInterface) : m_Interface(memoryAllocatorInterface)
    { CheckAndSetDefaultAllocator(m_Interface); }

    template<class U>
    StdAllocator(const StdAllocator<U>& allocator) : m_Interface(allocator.GetInterface())
    {}

    StdAllocator<T>& operator= (const StdAllocator<T>& allocator)
    {
        m_Interface = allocator.GetInterface();
        return *this;
    }

    // Containers expect an exception when an allocation fails, the API functions that allocate return FAILURE instead
    T* allocate(size_t n)
    {
        T* memory = (T*)m_Interface.Allocate(m_Interface.userArg, n * sizeof(T), alignof(T));
        if (!memory && n)
            throw std::bad_alloc();

        return memory;
    }

    void deallocate(T* memory, size_t) noexcept
    {
        if (memory)
            m_Interface.Free(m_Interface.userArg, memory);
    }

    const MemoryAllocatorInterface& GetInterface() const
    { return m_Interface; }

    template<typename U>
    using other = StdAllocator<U>;

private:
    MemoryAllocatorInterface m_Interface = {};
};

template<typename T>
bool operator== (const StdAllocator<T>& left, const StdAllocator<T>& right)
{
    const MemoryAllocatorInterface& l = left.GetInterface();
    const MemoryAllocatorInterface& r = right.GetInterface();

    return l.Allocate == r.Allocate && l.Free == r.Free && l.userArg == r.userArg;
}

template<typename T>
bool operator!= (const StdAllocator<T>& left, const StdAllocator<T>& right)
{
    return !operator==(left, right);
}

template <typename T, uint32_t N>
constexpr uint32_t GetCountOf(T const (&)[N])
{
    return N;
}

template<typename T, typename... Args>
inline T* Allocate(StdAllocator<uint8_t>& allocator, Args&&... args)
{
    const auto& lowLevelAllocator = allocator.GetInterface();
    T* object = (T*)lowLevelAllocator.Allocate(lowLevelAllocator.userArg, sizeof(T), alignof(T));
    if (!object)
        throw std::bad_alloc();

    new (object) T(std::forward<Args>(args)...);
    return object;
}

template<typename T>
inline void Deallocate(StdAllocator<uint8_t>& allocator, T* object)
{
    if (object == nullptr)
        return;

    object->~T();

    const auto& lowLevelAllocator = allocator.GetInterface();
    lowLevelAllocator.Free(lowLevelAllocator.userArg, object);
}

template<typename T>
using Vector = std::vector<T, StdAllocator<T>>;
