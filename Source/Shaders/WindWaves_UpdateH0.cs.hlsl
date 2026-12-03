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

StructuredBuffer<float2> g_gauss_input : register(t0);

RWStructuredBuffer<float2> g_h0_output : register(u0);

inline float _sechf(float a)
{
	return 2.0f / (exp(a) + exp(-a));
}

inline float _tanhf(float a)
{
	return (exp(2.0f * a) - 1.0f) / (exp(2.0f * a) + 1.0f);
}

// update H0 from Gauss (one CTA per row)
[numthreads(MAX_FFT_RESOLUTION, 1, 1)]
void main( uint3 dispatchThreadId : SV_DispatchThreadID )
{
	uint columnIdx = dispatchThreadId.x;
	uint rowIdx = dispatchThreadId.y;

	if(columnIdx < m_resolution) 
	{
		int nx = columnIdx - m_half_resolution;
		int ny = rowIdx - m_half_resolution;
		float n = sqrt(float(nx*nx + ny*ny));

		float jonswap = 0;
		float jonswap_base = 0;
		float jonswap_swell = 0;

		if ((nx || ny) && n >= m_window_in && n < m_window_out)
		{
			float2 k = float2(nx * m_frequency_scale, ny * m_frequency_scale);
			float kl = sqrt(k.x*k.x + k.y*k.y);
			float distance = m_base_wind_distance;
			float v = max(m_base_wind_speed, 0.000001f);

			float surface_tension = 0.074f;
			float ro = 1000.0f;
			float omega = sqrt(kl * GRAV_ACCEL + kl*kl*kl*surface_tension/ro);
			float domega_dk = 0.5f * (GRAV_ACCEL + 3.0f*kl*kl*surface_tension / ro) / sqrt(kl*GRAV_ACCEL + kl*kl*kl*surface_tension / ro);

			float omega_p = 22.0f * pow(abs(GRAV_ACCEL * GRAV_ACCEL / (v * distance)), 0.33f);
			float alpha = 0.076f * pow(abs(v * v / (distance * GRAV_ACCEL)), 0.22f);
			float gamma = m_base_spectrum_peaking;
			float sigma = omega < omega_p ? 0.07f : 0.09f;
			float r = exp(-(omega - omega_p)*(omega - omega_p) / (2.0f * sigma * sigma * omega_p*omega_p));

			jonswap_base = alpha * GRAV_ACCEL * GRAV_ACCEL * exp(-1.25f * pow(omega_p / omega, 4.0f));
			jonswap_base *= pow(abs(gamma), r) / pow(abs(omega), 5.0f);
			jonswap_base *= 0.5f * 4.0f * PI * PI * domega_dk / (kl * 2.0f); // this is result of spectrum energy integration to get amplitude

			// Donelan-Banner directional distribution
			float omega_to_omega_p = omega / omega_p;
			float beta = 1.24f;  // pow(10.0f, -0.4f + 0.8393f * exp(-0.567f*log(omega_to_omega_p*omega_to_omega_p))); // 1.24f is initial form, complex equation is later form. I like initial form better (TIM)
			if (omega_to_omega_p < 1.6f) beta = 2.28f * pow(omega_to_omega_p, -1.3f);
			if (omega_to_omega_p < 0.95f) beta = 2.61f * pow(omega_to_omega_p, 1.3f);

			float wave_dir = atan2(k.y / kl, k.x / kl);
			float wind_dir = atan2(m_base_wind_dir_y, m_base_wind_dir_x);
			float theta = wave_dir - wind_dir;
			if (theta > PI) theta -= 2.0f * PI;
			if (theta < -PI) theta += 2.0f * PI;

			// Lerping between uni-directional distribution and Donelan-Banner directional distribution
			jonswap_base *= (1.0f / (2.0f * PI)) * (1.0f - m_base_wind_dependency) + (m_base_wind_dependency)* beta * pow(_sechf(beta*theta), 2.0f) / (2.0f * _tanhf(beta * PI));

			// Damping small wavelengths 
			float wavelength = 2.0f * PI / kl;
			if (wavelength < m_base_small_waves_cutoff_length) jonswap_base *= (1.0f - m_base_small_waves_cutoff_power);

			// Adding swell
			// Repeating the spectrum calculations for swell
			distance = m_swell_wind_distance;
			v = max(m_swell_wind_speed, 0.000001f);
			omega_p = 22.0f * pow(abs(GRAV_ACCEL * GRAV_ACCEL / (v * distance)), 0.33f);
			alpha = 0.076f * pow(abs(v * v / (distance * GRAV_ACCEL)), 0.22f);
			gamma = m_swell_spectrum_peaking;
			sigma = omega < omega_p ? 0.07f : 0.09f;
			r = exp(-(omega - omega_p)*(omega - omega_p) / (2.0f * sigma * sigma * omega_p*omega_p));
			omega_to_omega_p = omega / omega_p;
			beta = 1.24f;  // pow(10.0f, -0.4f + 0.8393f * exp(-0.567f*log(omega_to_omega_p*omega_to_omega_p))); // 1.24f is initial form, complex equation is later form. I like initial form better (TIM)
			if (omega_to_omega_p < 1.6f) beta = 2.28f * pow(omega_to_omega_p, -1.3f);
			if (omega_to_omega_p < 0.95f) beta = 2.61f * pow(omega_to_omega_p, 1.3f);
			jonswap_swell = alpha * GRAV_ACCEL * GRAV_ACCEL * exp(-1.25f * pow(omega_p / omega, 4.0f));
			jonswap_swell *= pow(abs(gamma), r) / pow(abs(omega), 5.0f);
			jonswap_swell *= 0.5f * 4.0f * PI * PI * domega_dk / (kl * 2.0f); // this is result of spectrum energy integration to get amplitude
			wave_dir = atan2(k.y / kl, k.x / kl);
			wind_dir = atan2(m_swell_wind_dir_y, m_swell_wind_dir_x);
			theta = wave_dir - wind_dir;
			if (theta > PI) theta -= 2.0f * PI;
			if (theta < -PI) theta += 2.0f * PI;
			jonswap_swell *= (1.0f / (2.0f * PI)) * (1.0f - m_swell_wind_dependency) + (m_swell_wind_dependency)* beta * pow(_sechf(beta*theta), 2.0f) / (2.0f * _tanhf(beta*PI));
			if (wavelength < m_swell_small_waves_cutoff_length) jonswap_swell *= (1.0f - m_swell_small_waves_cutoff_power);

			// Wind sea and swell are independent wave systems: their energies add up, not their amplitudes
			jonswap = sqrt(m_base_linear_scale * m_base_linear_scale * jonswap_base + m_swell_linear_scale * m_swell_linear_scale * jonswap_swell);
		}


		int index = rowIdx * m_resolution_plus_one + columnIdx;
		float2 h0 = jonswap * g_gauss_input[index - rowIdx];
		g_h0_output[index] = h0;

		// mirror first row/column, CPU path doesn't do that
		// however, we need to initialize the N+1'th row/column to zero 
		if(!rowIdx || !columnIdx)
			g_h0_output[m_resolution_plus_one_squared_minus_one - index] = 0; //h0;
	}
}

