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

// The wind waves FFT simulation of the CPU backend: the math of the WindWaves_UpdateOmega, WindWaves_UpdateH0, WindWaves_UpdateHtAndRows
// and WindWaves_UpdateColumnsAndWriteDisplacements shaders, in tasks that the application runs on its threads.
// WaveWorksImpl.cpp includes the simulation .hpp files at its end and compiles them with its includes, macros and shader arrays:
// they are not separate translation units

#if defined(_M_ARM64) || defined(__aarch64__)
    #include <arm_neon.h>
    #define WAVEWORKS_CPU_NEON 1
#elif defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
    #include <emmintrin.h>
    #define WAVEWORKS_CPU_SSE2 1
#endif

namespace WaveWorks
{
    // The FFT transforms 4 rows or 4 columns side by side, one in each lane
#if defined(WAVEWORKS_CPU_NEON)
    typedef float32x4_t Float4;
    inline Float4 Load4(const float* p) { return vld1q_f32(p); }
    inline void Store4(float* p, Float4 v) { vst1q_f32(p, v); }
    inline Float4 Splat4(float x) { return vdupq_n_f32(x); }
    inline Float4 Add4(Float4 a, Float4 b) { return vaddq_f32(a, b); }
    inline Float4 Sub4(Float4 a, Float4 b) { return vsubq_f32(a, b); }
    inline Float4 Mul4(Float4 a, Float4 b) { return vmulq_f32(a, b); }
#elif defined(WAVEWORKS_CPU_SSE2)
    typedef __m128 Float4;
    inline Float4 Load4(const float* p) { return _mm_loadu_ps(p); }
    inline void Store4(float* p, Float4 v) { _mm_storeu_ps(p, v); }
    inline Float4 Splat4(float x) { return _mm_set1_ps(x); }
    inline Float4 Add4(Float4 a, Float4 b) { return _mm_add_ps(a, b); }
    inline Float4 Sub4(Float4 a, Float4 b) { return _mm_sub_ps(a, b); }
    inline Float4 Mul4(Float4 a, Float4 b) { return _mm_mul_ps(a, b); }
#else
    struct Float4 { float v[4]; };
    inline Float4 Load4(const float* p) { return { { p[0], p[1], p[2], p[3] } }; }
    inline void Store4(float* p, Float4 v) { memcpy(p, v.v, sizeof(v.v)); }
    inline Float4 Splat4(float x) { return { { x, x, x, x } }; }
    inline Float4 Add4(Float4 a, Float4 b) { return { { a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3] } }; }
    inline Float4 Sub4(Float4 a, Float4 b) { return { { a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3] } }; }
    inline Float4 Mul4(Float4 a, Float4 b) { return { { a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3] } }; }
#endif

    // The constants of the shaders
    constexpr float kWindWavesCPUGravity = 9.810f;
    constexpr float kWindWavesCPUSurfaceTension = 0.074f;
    constexpr float kWindWavesCPUDensity = 1000.0f;

    // Rows and columns of a task. A task transforms the rows and the columns 4 at a time
    constexpr uint32_t kWindWavesCPUH0RowsPerTask = 32;
    constexpr uint32_t kWindWavesCPURowsPerTask = 16;
    constexpr uint32_t kWindWavesCPUColumnsPerTask = 16;

    enum class WindWavesCPUStage : uint32_t
    {
        UPDATE_H0,
        UPDATE_HT_AND_FFT_FOR_ROWS,
        FFT_FOR_COLUMNS_AND_WRITE_DISPLACEMENTS,
        NUM
    };

    static_assert((uint32_t)WindWavesCPUStage::NUM <= kMaxCPUStageNum, "GetCPUSimulationStages must not allocate");

    static const char* const g_WindWavesCPUStageNames[] =
    {
        "WaveWorks::WindWaves - Update H0",
        "WaveWorks::WindWaves - Update Ht and FFT for rows",
        "WaveWorks::WindWaves - FFT for columns and displacement output",
    };

    static const char* const g_WindWavesCPUUploadNames[kMaxNumCascades] =
    {
        "WaveWorks::WindWaves - Displacements for cascade 0",
        "WaveWorks::WindWaves - Displacements for cascade 1",
        "WaveWorks::WindWaves - Displacements for cascade 2",
        "WaveWorks::WindWaves - Displacements for cascade 3",
    };

    struct WindWavesCPUCascade
    {
        WindWavesCascadeConstants constants;
        uint32_t fftResolution;
        float2* h0;              // (N + 1) x (N + 1) amplitudes, laid out as the H0 buffer of the GPU simulation
        float* omega;            // (N / 2 + 1) x (N / 2 + 1) angular frequencies, laid out as the omega buffer of the GPU simulation
        float2* rows[3];         // (N / 2 + 1) x N: the height and the x and y displacements after the FFT along the rows
        uint16_t* displacements; // N x N RGBA16_SFLOAT texels
        float2* twiddles;        // exp(2 pi i j / N) for j in [0, N / 2)
        uint16_t* bitReversal;   // i with its log2(N) bits reversed
    };

    struct WindWavesCPU
    {
        WindWavesCPUCascade cascades[kMaxNumCascades];
        double time;

        // How the readbacks sample the cascades, with the settings of the step being simulated
        float uvScales[kMaxNumCascades];
        float uvShifts[kMaxNumCascades];
        float uvWarpingAmplitude;
        float uvWarpingFrequency;

        // For each stage, the first task of each cascade, then the number of tasks of the stage
        uint32_t firstTasks[(uint32_t)WindWavesCPUStage::NUM][kMaxNumCascades + 1];
    };

    template<typename T>
    T* AllocateCPUData(StdAllocator<uint8_t>& allocator, size_t num)
    {
        const MemoryAllocatorInterface& memoryAllocator = allocator.GetInterface();
        T* data = (T*)memoryAllocator.Allocate(memoryAllocator.userArg, num * sizeof(T), 64);
        if (data)
            memset(data, 0, num * sizeof(T));

        return data;
    }

    inline void FreeCPUData(StdAllocator<uint8_t>& allocator, void* data)
    {
        const MemoryAllocatorInterface& memoryAllocator = allocator.GetInterface();
        if (data)
            memoryAllocator.Free(memoryAllocator.userArg, data);
    }

    // sin and cos of the wave phases, which are in [0, 2 pi) or close to it, within a few ulps
    inline void SinCos_CPU(float x, float& sinX, float& cosX)
    {
        // x - quadrant * pi / 2, with pi / 2 split into 3 floats to keep the precision of the remainder
        const float quadrant = floorf(x * 0.636619772f + 0.5f);
        float r = x - quadrant * 1.5703125f;
        r -= quadrant * 4.83751297e-4f;
        r -= quadrant * 7.54978995e-8f;

        // Minimax polynomials on [-pi / 4, pi / 4] from Cephes
        const float r2 = r * r;
        const float s = r + r * r2 * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * -1.9515295891e-4f));
        const float c = 1.0f - 0.5f * r2 + r2 * r2 * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f));

        switch ((int32_t)quadrant & 3)
        {
        case 0: sinX = s; cosX = c; break;
        case 1: sinX = c; cosX = -s; break;
        case 2: sinX = -s; cosX = -c; break;
        default: sinX = -c; cosX = s; break;
        }
    }

    // Rounds to the nearest even half, as the GPU does when it writes a RGBA16_SFLOAT texture
    inline uint16_t FloatToHalf_CPU(float value)
    {
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        const uint32_t sign = bits & 0x80000000u;
        bits ^= sign;

        uint32_t half;
        if (bits >= 0x47800000u) // 65536 and above: infinity, and NaN stays a NaN
        {
            half = (bits > 0x7f800000u) ? 0x7e00u : 0x7c00u;
        }
        else if (bits < 0x38800000u) // below 2^-14, the smallest normal half: adding 0.5 rounds the mantissa into place
        {
            const uint32_t magicBits = 0x3f000000u;
            float magic;
            memcpy(&magic, &magicBits, sizeof(magic));

            float absolute;
            memcpy(&absolute, &bits, sizeof(absolute));
            absolute += magic;
            memcpy(&bits, &absolute, sizeof(bits));
            half = bits - magicBits;
        }
        else
        {
            // Rebiases the exponent from 127 to 15 and rounds the mantissa to the nearest even
            const uint32_t mantissaOdd = (bits >> 13) & 1u;
            bits += 0xc8000fffu + mantissaOdd;
            half = bits >> 13;
        }

        return (uint16_t)(half | (sign >> 16));
    }

    inline float HalfToFloat_CPU(uint16_t half)
    {
        // Multiplying by 2^112 rebiases the exponent from 15 to 127, and turns denormal halfs into normal floats
        const uint32_t magicBits = (254u - 15u) << 23;
        float magic;
        memcpy(&magic, &magicBits, sizeof(magic));

        uint32_t bits = (uint32_t)(half & 0x7fffu) << 13;
        float value;
        memcpy(&value, &bits, sizeof(value));
        value *= magic;
        memcpy(&bits, &value, sizeof(bits));

        // Infinity and NaN keep their exponent
        if (bits >= ((127u + 16u) << 23))
            bits |= 255u << 23;
        bits |= (uint32_t)(half & 0x8000u) << 16;

        memcpy(&value, &bits, sizeof(value));
        return value;
    }

    // Inverse FFT of 4 signals at once, as in the shaders: positive exponent and no normalization. Element i of the signal in lane j is
    // at re[4 * i + j] and im[4 * i + j], in bit-reversed order on input and in natural order on output
    void FFT4_CPU(float* re, float* im, uint32_t n, const float2* twiddles)
    {
        for (uint32_t half = 1; half < n; half <<= 1)
        {
            const uint32_t twiddleStride = n / (2 * half);
            for (uint32_t start = 0; start < n; start += 2 * half)
            {
                for (uint32_t j = 0; j < half; j++)
                {
                    const float2 twiddle = twiddles[j * twiddleStride];
                    const Float4 twiddleRe = Splat4(twiddle.x);
                    const Float4 twiddleIm = Splat4(twiddle.y);

                    float* aRe = re + 4 * (start + j);
                    float* aIm = im + 4 * (start + j);
                    float* bRe = aRe + 4 * half;
                    float* bIm = aIm + 4 * half;

                    const Float4 bR = Load4(bRe);
                    const Float4 bI = Load4(bIm);
                    const Float4 tR = Sub4(Mul4(twiddleRe, bR), Mul4(twiddleIm, bI));
                    const Float4 tI = Add4(Mul4(twiddleIm, bR), Mul4(twiddleRe, bI));
                    const Float4 aR = Load4(aRe);
                    const Float4 aI = Load4(aIm);
                    Store4(bRe, Sub4(aR, tR));
                    Store4(bIm, Sub4(aI, tI));
                    Store4(aRe, Add4(aR, tR));
                    Store4(aIm, Add4(aI, tI));
                }
            }
        }
    }

    inline float Sech_CPU(float a)
    {
        return 2.0f / (expf(a) + expf(-a));
    }

    inline float Tanh_CPU(float a)
    {
        return (expf(2.0f * a) - 1.0f) / (expf(2.0f * a) + 1.0f);
    }

    // The directional JONSWAP spectrum of WindWaves_UpdateH0, for the wind sea or the swell
    float SpectrumEnergy_CPU(const WindWavesSpectrumConstants& s, float omega, float domegaDk, float kl, float waveDir, float wavelength)
    {
        const float distance = s.windDistance;
        const float v = std::max(s.windSpeed, 0.000001f);

        const float omegaP = 22.0f * powf(fabsf(kWindWavesCPUGravity * kWindWavesCPUGravity / (v * distance)), 0.33f);
        const float alpha = 0.076f * powf(fabsf(v * v / (distance * kWindWavesCPUGravity)), 0.22f);
        const float gamma = s.spectrumPeaking;
        const float sigma = omega < omegaP ? 0.07f : 0.09f;
        const float r = expf(-(omega - omegaP) * (omega - omegaP) / (2.0f * sigma * sigma * omegaP * omegaP));

        float jonswap = alpha * kWindWavesCPUGravity * kWindWavesCPUGravity * expf(-1.25f * powf(omegaP / omega, 4.0f));
        jonswap *= powf(fabsf(gamma), r) / powf(fabsf(omega), 5.0f);
        jonswap *= 0.5f * 4.0f * kPi * kPi * domegaDk / (kl * 2.0f);

        // Donelan-Banner directional distribution
        const float omegaToOmegaP = omega / omegaP;
        float beta = 1.24f;
        if (omegaToOmegaP < 1.6f) beta = 2.28f * powf(omegaToOmegaP, -1.3f);
        if (omegaToOmegaP < 0.95f) beta = 2.61f * powf(omegaToOmegaP, 1.3f);

        const float windDir = atan2f(s.windDirection.y, s.windDirection.x);
        float theta = waveDir - windDir;
        if (theta > kPi) theta -= 2.0f * kPi;
        if (theta < -kPi) theta += 2.0f * kPi;

        jonswap *= (1.0f / (2.0f * kPi)) * (1.0f - s.windDependency) +
            s.windDependency * beta * powf(Sech_CPU(beta * theta), 2.0f) / (2.0f * Tanh_CPU(beta * kPi));

        if (wavelength < s.smallWavesCutoffLength)
            jonswap *= (1.0f - s.smallWavesCutoffPower);

        return jonswap;
    }

    // The amplitude of the wave with the wave index (nx, ny), with the wind sea and the swell adding up by energy
    float SpectrumAmplitude_CPU(int32_t nx, int32_t ny, const WindWavesCascadeConstants& c)
    {
        const float n = sqrtf(float(nx * nx + ny * ny));
        if ((nx == 0 && ny == 0) || n < c.windowIn || n >= c.windowOut)
            return 0.0f;

        const float kx = nx * c.frequencyScale;
        const float ky = ny * c.frequencyScale;
        const float kl = sqrtf(kx * kx + ky * ky);
        const float omega = sqrtf(kl * kWindWavesCPUGravity + kl * kl * kl * kWindWavesCPUSurfaceTension / kWindWavesCPUDensity);
        const float domegaDk = 0.5f * (kWindWavesCPUGravity + 3.0f * kl * kl * kWindWavesCPUSurfaceTension / kWindWavesCPUDensity) /
            sqrtf(kl * kWindWavesCPUGravity + kl * kl * kl * kWindWavesCPUSurfaceTension / kWindWavesCPUDensity);
        const float waveDir = atan2f(ky / kl, kx / kl);
        const float wavelength = 2.0f * kPi / kl;

        const float base = SpectrumEnergy_CPU(c.base, omega, domegaDk, kl, waveDir, wavelength);
        const float swell = SpectrumEnergy_CPU(c.swell, omega, domegaDk, kl, waveDir, wavelength);

        return sqrtf(c.base.linearScale * c.base.linearScale * base + c.swell.linearScale * c.swell.linearScale * swell);
    }

    // WindWaves_UpdateOmega and WindWaves_UpdateH0 for the rows [rowBegin, rowEnd) of the (N + 1) x (N + 1) grid
    void UpdateH0_CPU(WindWavesCPUCascade& cascade, const float2* gauss, uint32_t rowBegin, uint32_t rowEnd)
    {
        const WindWavesCascadeConstants& constants = cascade.constants;
        const uint32_t n = cascade.fftResolution;
        const uint32_t halfN = n / 2;

        for (uint32_t row = rowBegin; row < rowEnd; row++)
        {
            // The last row and the last column are zero
            float2* h0Row = cascade.h0 + row * (n + 1);
            if (row == n)
            {
                memset(h0Row, 0, (n + 1) * sizeof(float2));
                continue;
            }

            const int32_t ny = (int32_t)row - (int32_t)halfN;
            for (uint32_t column = 0; column < n; column++)
            {
                const float amplitude = SpectrumAmplitude_CPU((int32_t)column - (int32_t)halfN, ny, constants);
                const float2 g = gauss[row * n + column];
                h0Row[column] = { amplitude * g.x, amplitude * g.y };
            }
            h0Row[n] = { 0.0f, 0.0f };

            if (row <= halfN)
            {
                float* omegaRow = cascade.omega + row * (halfN + 1);
                for (uint32_t column = 0; column <= halfN; column++)
                {
                    const float kx = float((int32_t)column - (int32_t)halfN) * constants.frequencyScale;
                    const float ky = float(ny) * constants.frequencyScale;
                    const float k = sqrtf(kx * kx + ky * ky);
                    omegaRow[column] = sqrtf(kWindWavesCPUGravity * k + k * k * k * kWindWavesCPUSurfaceTension / kWindWavesCPUDensity);
                }
            }
        }
    }

    // Copies the FFT results of the rows in the first laneNum lanes
    inline void StoreRows_CPU(float2* rows, const float* re, const float* im, uint32_t n, uint32_t firstRow, uint32_t laneNum)
    {
        for (uint32_t lane = 0; lane < laneNum; lane++)
        {
            float2* row = rows + (firstRow + lane) * n;
            for (uint32_t x = 0; x < n; x++)
                row[x] = { re[4 * x + lane], im[4 * x + lane] };
        }
    }

    // WindWaves_UpdateHtAndRows for the rows [rowBegin, rowEnd) of the half spectrum, the rows with ny = row - N / 2 <= 0
    void UpdateHtAndRows_CPU(WindWavesCPUCascade& cascade, double time, uint32_t rowBegin, uint32_t rowEnd)
    {
        const uint32_t n = cascade.fftResolution;
        const uint32_t halfN = n / 2;
        const uint32_t h0Width = n + 1;
        const uint32_t lastH0Index = (n + 1) * (n + 1) - 1;
        const double oneOverTwoPi = 0.15915494309189533576888376337251;
        const double twoPi = 6.283185307179586476925286766559;

        // The spectrum of the height, then the spectra of the lateral displacements, as FFT inputs
        alignas(16) float height[2 * 4 * kMaxCascadeFFTResolution];
        alignas(16) float lateral[2 * 4 * kMaxCascadeFFTResolution];
        float* heightRe = height;
        float* heightIm = height + 4 * n;
        float* lateralRe = lateral;
        float* lateralIm = lateral + 4 * n;

        for (uint32_t firstRow = rowBegin; firstRow < rowEnd; firstRow += 4)
        {
            const uint32_t laneNum = std::min(4u, rowEnd - firstRow);

            // H(k, t) = H0(k) exp(i omega t) + conj(H0(-k)) exp(-i omega t), with nx = m - N / 2 at the position of m in bit-reversed order
            for (uint32_t i = 0; i < n; i++)
            {
                const uint32_t m = cascade.bitReversal[i];
                const uint32_t omegaColumn = (m < halfN) ? m : n - m;

                for (uint32_t lane = 0; lane < 4; lane++)
                {
                    float re = 0.0f;
                    float im = 0.0f;
                    if (lane < laneNum)
                    {
                        const uint32_t row = firstRow + lane;
                        const uint32_t h0Index = row * h0Width + m;
                        const float2 h0i = cascade.h0[h0Index];
                        const float2 h0j = cascade.h0[lastH0Index - h0Index];
                        const float omega = cascade.omega[row * (halfN + 1) + omegaColumn];

                        // The phase modulo 2 pi in double precision, as in the shader
                        double phase = (double)omega * time;
                        phase -= (double)floorf((float)(phase * oneOverTwoPi)) * twoPi;

                        float sinPhase, cosPhase;
                        SinCos_CPU((float)phase, sinPhase, cosPhase);

                        re = (h0i.x + h0j.x) * cosPhase - (h0i.y + h0j.y) * sinPhase;
                        im = (h0i.x - h0j.x) * sinPhase + (h0i.y - h0j.y) * cosPhase;
                    }
                    heightRe[4 * i + lane] = re;
                    heightIm[4 * i + lane] = im;
                }
            }

            // The lateral displacements i n / |n| H(k, t), along x then along y
            for (uint32_t axis = 0; axis < 2; axis++)
            {
                for (uint32_t i = 0; i < n; i++)
                {
                    const int32_t nx = (int32_t)cascade.bitReversal[i] - (int32_t)halfN;
                    for (uint32_t lane = 0; lane < 4; lane++)
                    {
                        const int32_t ny = (int32_t)(firstRow + lane) - (int32_t)halfN;
                        const float inverseLength = (nx != 0 || ny != 0) ? 1.0f / sqrtf(float(nx * nx + ny * ny)) : 0.0f;
                        const float scale = float(axis == 0 ? nx : ny) * inverseLength;
                        lateralRe[4 * i + lane] = -heightIm[4 * i + lane] * scale;
                        lateralIm[4 * i + lane] = heightRe[4 * i + lane] * scale;
                    }
                }

                FFT4_CPU(lateralRe, lateralIm, n, cascade.twiddles);
                StoreRows_CPU(cascade.rows[1 + axis], lateralRe, lateralIm, n, firstRow, laneNum);
            }

            FFT4_CPU(heightRe, heightIm, n, cascade.twiddles);
            StoreRows_CPU(cascade.rows[0], heightRe, heightIm, n, firstRow, laneNum);
        }
    }

    // WindWaves_UpdateColumnsAndWriteDisplacements for the columns [columnBegin, columnEnd). The rows with ny > 0 are the complex
    // conjugates of the rows with -ny, as the displacements are real
    void UpdateColumns_CPU(WindWavesCPUCascade& cascade, uint32_t columnBegin, uint32_t columnEnd)
    {
        const uint32_t n = cascade.fftResolution;
        const uint32_t halfN = n / 2;

        alignas(16) float column[2 * 4 * kMaxCascadeFFTResolution];
        float* re = column;
        float* im = column + 4 * n;

        // The height goes to the z channel, the x and y displacements to the x and y channels
        const uint32_t channels[3] = { 2, 0, 1 };
        const float scales[3] = { 1.0f, cascade.constants.choppyScale, cascade.constants.choppyScale };

        for (uint32_t firstColumn = columnBegin; firstColumn < columnEnd; firstColumn += 4)
        {
            for (uint32_t signal = 0; signal < 3; signal++)
            {
                const float2* rows = cascade.rows[signal];
                for (uint32_t i = 0; i < n; i++)
                {
                    // ny = m - N / 2 at the position of m in bit-reversed order
                    const uint32_t m = cascade.bitReversal[i];
                    const bool conjugate = m >= halfN;
                    const float2* source = rows + (conjugate ? n - m : m) * n + firstColumn;
                    const float imSign = conjugate ? -1.0f : 1.0f;
                    for (uint32_t lane = 0; lane < 4; lane++)
                    {
                        re[4 * i + lane] = source[lane].x;
                        im[4 * i + lane] = source[lane].y * imSign;
                    }
                }

                FFT4_CPU(re, im, n, cascade.twiddles);

                const uint32_t channel = channels[signal];
                for (uint32_t y = 0; y < n; y++)
                {
                    uint16_t* texels = cascade.displacements + 4 * (y * n + firstColumn);
                    for (uint32_t lane = 0; lane < 4; lane++)
                    {
                        // The spectrum is centered at N / 2 in both directions, which alternates the signs of the results
                        const float sign = ((firstColumn + lane + y) & 1) ? -1.0f : 1.0f;
                        texels[4 * lane + channel] = FloatToHalf_CPU(re[4 * y + lane] * sign * scales[signal]);
                        if (signal == 0)
                            texels[4 * lane + 3] = 0;
                    }
                }
            }
        }
    }

    // Adds the displacements of a cascade at uv, sampled bilinearly with wrapping as the GPU samples the displacement texture
    inline void AddCascadeDisplacement_CPU(const WindWavesCPUCascade& cascade, float u, float v, float displacement[3])
    {
        const uint32_t n = cascade.fftResolution;

        // The texel centers are at (i + 0.5) / N
        const float x = (u - floorf(u)) * n - 0.5f;
        const float y = (v - floorf(v)) * n - 0.5f;
        const float xFloor = floorf(x);
        const float yFloor = floorf(y);
        const float fx = x - xFloor;
        const float fy = y - yFloor;

        const uint32_t x0 = (uint32_t)((int32_t)xFloor + (int32_t)n) % n;
        const uint32_t y0 = (uint32_t)((int32_t)yFloor + (int32_t)n) % n;
        const uint32_t x1 = (x0 + 1) % n;
        const uint32_t y1 = (y0 + 1) % n;

        const uint16_t* t00 = cascade.displacements + 4 * (y0 * n + x0);
        const uint16_t* t10 = cascade.displacements + 4 * (y0 * n + x1);
        const uint16_t* t01 = cascade.displacements + 4 * (y1 * n + x0);
        const uint16_t* t11 = cascade.displacements + 4 * (y1 * n + x1);

        for (uint32_t channel = 0; channel < 3; channel++)
        {
            const float top = HalfToFloat_CPU(t00[channel]) + fx * (HalfToFloat_CPU(t10[channel]) - HalfToFloat_CPU(t00[channel]));
            const float bottom = HalfToFloat_CPU(t01[channel]) + fx * (HalfToFloat_CPU(t11[channel]) - HalfToFloat_CPU(t01[channel]));
            displacement[channel] += top + fy * (bottom - top);
        }
    }

    // Displacement of the water surface point with the given undisplaced position, summed over the cascades as in
    // WindWaves_CalculateDisplacementReadbacks
    inline void Displacement_CPU(const WindWavesCPU& cpu, float px, float py, float displacement[3])
    {
        displacement[0] = displacement[1] = displacement[2] = 0.0f;

        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            float u = px * cpu.uvScales[cascadeNumber] + cpu.uvShifts[cascadeNumber];
            float v = py * cpu.uvScales[cascadeNumber] + cpu.uvShifts[cascadeNumber];

            if (cpu.uvWarpingAmplitude != 0.0f)
            {
                float sinV, cosV, sinU, cosU;
                SinCos_CPU(v * cpu.uvWarpingFrequency, sinV, cosV);
                SinCos_CPU(u * cpu.uvWarpingFrequency, sinU, cosU);
                u += cpu.uvWarpingAmplitude * cosV;
                v += cpu.uvWarpingAmplitude * sinU;
            }

            AddCascadeDisplacement_CPU(cpu.cascades[cascadeNumber], u, v, displacement);
        }
    }

    bool WaveWorksImpl::CreateCPU_WindWaves(WindWavesSimulationQuality quality)
    {
        m_WindWavesCPU = Allocate<WindWavesCPU>(m_StdAllocator);
        memset(m_WindWavesCPU, 0, sizeof(WindWavesCPU));

        const uint32_t maxFFTResolution = ToInt(quality);
        uint32_t taskNums[(uint32_t)WindWavesCPUStage::NUM] = {};

        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            // The resolutions of InitDetailedWindWavesSimulationParams
            const bool isMostDetailedCascade = cascadeNumber == kMaxNumCascades - 1;
            const uint32_t n = isMostDetailedCascade ? maxFFTResolution : std::min(maxFFTResolution, kLODCascadeFFTResolution);
            const uint32_t halfN = n / 2;

            WindWavesCPUCascade& cascade = m_WindWavesCPU->cascades[cascadeNumber];
            cascade.fftResolution = n;
            cascade.h0 = AllocateCPUData<float2>(m_StdAllocator, (n + 1) * (n + 1));
            cascade.omega = AllocateCPUData<float>(m_StdAllocator, (halfN + 1) * (halfN + 1));
            for (float2*& rows : cascade.rows)
                rows = AllocateCPUData<float2>(m_StdAllocator, (halfN + 1) * n);
            cascade.displacements = AllocateCPUData<uint16_t>(m_StdAllocator, 4 * n * n);
            cascade.twiddles = AllocateCPUData<float2>(m_StdAllocator, halfN);
            cascade.bitReversal = AllocateCPUData<uint16_t>(m_StdAllocator, n);

            if (!cascade.h0 || !cascade.omega || !cascade.rows[0] || !cascade.rows[1] || !cascade.rows[2] || !cascade.displacements || !cascade.twiddles || !cascade.bitReversal)
                return false;

            for (uint32_t j = 0; j < halfN; j++)
            {
                const double angle = 2.0 * 3.14159265358979323846 * j / n;
                cascade.twiddles[j] = { (float)cos(angle), (float)sin(angle) };
            }

            uint32_t log2N = 0;
            while ((1u << log2N) < n)
                log2N++;
            for (uint32_t i = 0; i < n; i++)
            {
                uint32_t reversed = 0;
                for (uint32_t bit = 0; bit < log2N; bit++)
                    reversed |= ((i >> bit) & 1u) << (log2N - 1 - bit);
                cascade.bitReversal[i] = (uint16_t)reversed;
            }

            const uint32_t cascadeTaskNums[(uint32_t)WindWavesCPUStage::NUM] =
            {
                (n + 1 + kWindWavesCPUH0RowsPerTask - 1) / kWindWavesCPUH0RowsPerTask,
                (halfN + 1 + kWindWavesCPURowsPerTask - 1) / kWindWavesCPURowsPerTask,
                (n + kWindWavesCPUColumnsPerTask - 1) / kWindWavesCPUColumnsPerTask,
            };

            for (uint32_t stage = 0; stage < (uint32_t)WindWavesCPUStage::NUM; stage++)
            {
                m_WindWavesCPU->firstTasks[stage][cascadeNumber] = taskNums[stage];
                taskNums[stage] += cascadeTaskNums[stage];
            }
        }

        for (uint32_t stage = 0; stage < (uint32_t)WindWavesCPUStage::NUM; stage++)
            m_WindWavesCPU->firstTasks[stage][kMaxNumCascades] = taskNums[stage];

        return true;
    }

    void WaveWorksImpl::DestroyCPU_WindWaves()
    {
        if (!m_WindWavesCPU)
            return;

        for (WindWavesCPUCascade& cascade : m_WindWavesCPU->cascades)
        {
            FreeCPUData(m_StdAllocator, cascade.h0);
            FreeCPUData(m_StdAllocator, cascade.omega);
            for (float2* rows : cascade.rows)
                FreeCPUData(m_StdAllocator, rows);
            FreeCPUData(m_StdAllocator, cascade.displacements);
            FreeCPUData(m_StdAllocator, cascade.twiddles);
            FreeCPUData(m_StdAllocator, cascade.bitReversal);
        }

        Deallocate(m_StdAllocator, m_WindWavesCPU);
        m_WindWavesCPU = nullptr;
    }

    void WaveWorksImpl::AddCPUStages_WindWaves(const SimulationData& simulationData)
    {
        const WindWavesSimulationSettings& settings = simulationData.settings.windWavesSettings;

        WindWavesDetailedSimulationParameters detailedParams = {};
        InitDetailedWindWavesSimulationParams(settings, (WindWavesSimulationQuality)simulationData.desc.quality, detailedParams);

        // As on the GPU, the spectrum only changes with the settings. The Gauss maps are generated before anything changes,
        // as they allocate memory
        const bool updateH0 = !m_H0Initialized || !m_OmegaInitialized;
        if (updateH0)
        {
            InitGaussData_WindWaves(detailedParams);

            m_H0Initialized = true;
            m_OmegaInitialized = true;
        }

        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            m_WindWavesCPU->cascades[cascadeNumber].constants = GetCascadeConstants_WindWaves(detailedParams, cascadeNumber);

            // The readback constants of UpdateSimulation_WindWaves
            m_WindWavesCPU->uvScales[cascadeNumber] = 1.0f / detailedParams.cascades[cascadeNumber].simulationPeriod;
            m_WindWavesCPU->uvShifts[cascadeNumber] = 0.5f / detailedParams.cascades[cascadeNumber].fftResolution;
        }
        m_WindWavesCPU->uvWarpingAmplitude = settings.uvWarpingAmplitude;
        m_WindWavesCPU->uvWarpingFrequency = settings.uvWarpingFrequency;
        m_WindWavesCPU->time = settings.globalTime;

        for (uint32_t stage = 0; stage < (uint32_t)WindWavesCPUStage::NUM; stage++)
        {
            if (stage == (uint32_t)WindWavesCPUStage::UPDATE_H0 && !updateH0)
                continue;

            m_CPUStages.push_back({ g_WindWavesCPUStageNames[stage], m_WindWavesCPU->firstTasks[stage][kMaxNumCascades] });
            m_CPUStageKinds.push_back(stage);
        }
    }

    void WaveWorksImpl::RunCPUTask_WindWaves(uint32_t stageKind, uint32_t taskIndex)
    {
        const uint32_t* firstTasks = m_WindWavesCPU->firstTasks[stageKind];

        uint32_t cascadeNumber = 0;
        while (taskIndex >= firstTasks[cascadeNumber + 1])
            cascadeNumber++;

        WindWavesCPUCascade& cascade = m_WindWavesCPU->cascades[cascadeNumber];
        const uint32_t n = cascade.fftResolution;
        const uint32_t cascadeTask = taskIndex - firstTasks[cascadeNumber];

        switch ((WindWavesCPUStage)stageKind)
        {
        case WindWavesCPUStage::UPDATE_H0:
        {
            const uint32_t rowBegin = cascadeTask * kWindWavesCPUH0RowsPerTask;
            UpdateH0_CPU(cascade, m_GaussMaps.data() + m_GaussMapOffsets[cascadeNumber], rowBegin, std::min(rowBegin + kWindWavesCPUH0RowsPerTask, n + 1));
            break;
        }
        case WindWavesCPUStage::UPDATE_HT_AND_FFT_FOR_ROWS:
        {
            const uint32_t rowBegin = cascadeTask * kWindWavesCPURowsPerTask;
            UpdateHtAndRows_CPU(cascade, m_WindWavesCPU->time, rowBegin, std::min(rowBegin + kWindWavesCPURowsPerTask, n / 2 + 1));
            break;
        }
        case WindWavesCPUStage::FFT_FOR_COLUMNS_AND_WRITE_DISPLACEMENTS:
        {
            const uint32_t columnBegin = cascadeTask * kWindWavesCPUColumnsPerTask;
            UpdateColumns_CPU(cascade, columnBegin, std::min(columnBegin + kWindWavesCPUColumnsPerTask, n));
            break;
        }
        default:
            break;
        }
    }

    void WaveWorksImpl::AddUploads_WindWaves()
    {
        for (uint32_t cascadeNumber = 0; cascadeNumber < kMaxNumCascades; cascadeNumber++)
        {
            const WindWavesCPUCascade& cascade = m_WindWavesCPU->cascades[cascadeNumber];

            UploadDesc uploadDesc = {};
            uploadDesc.name = g_WindWavesCPUUploadNames[cascadeNumber];
            uploadDesc.type = ResourceType::PERMANENT_POOL;
            uploadDesc.indexInPool = m_WindWavesDisplacementsIndexInPool[cascadeNumber];
            uploadDesc.data = cascade.displacements;
            uploadDesc.rowPitch = cascade.fftResolution * 4 * sizeof(uint16_t);
            m_Uploads.push_back(uploadDesc);
        }
    }

    // WindWaves_CalculateDisplacementReadbacks on the CPU
    void WaveWorksImpl::QueryDisplacements_WindWaves(const float2* positions, float4* results, uint32_t positionNum, uint32_t iterations) const
    {
        const WindWavesCPU& cpu = *m_WindWavesCPU;
        iterations = std::min(iterations, kMaxReadbackIterations);

        for (uint32_t i = 0; i < positionNum; i++)
        {
            const float2 position = positions[i];
            float displacement[3];

            // Fixed point iteration for the undisplaced point that lateral displacement moves to the position
            float2 undisplacedPosition = position;
            for (uint32_t iteration = 0; iteration < iterations; iteration++)
            {
                Displacement_CPU(cpu, undisplacedPosition.x, undisplacedPosition.y, displacement);
                undisplacedPosition = { position.x - displacement[0], position.y - displacement[1] };
            }

            Displacement_CPU(cpu, undisplacedPosition.x, undisplacedPosition.y, displacement);

            const float dx = undisplacedPosition.x + displacement[0] - position.x;
            const float dy = undisplacedPosition.y + displacement[1] - position.y;
            results[i] = { displacement[0], displacement[1], displacement[2], sqrtf(dx * dx + dy * dy) };
        }
    }
}
