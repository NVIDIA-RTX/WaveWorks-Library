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


// ---------------------------------------------------------------------------
// Global variables
// ---------------------------------------------------------------------------

#include "WaveWorks_ConstantBuffers.hlsl"

cbuffer CS_CBUFFER								: register (b0)
{
	LOCAL_WAVES_FFT_CONSTANTS(WAVEWORKS_DECLARE_CONSTANT)
}


RWStructuredBuffer<float4> g_verticalDisplacementAndVelocityPotentialFS : register(u0); // Surface displacement and velocity potential in frequency space
																						// x: vertical displacement Re
																						// y: vertical displacement Im
																						// z: velocity potential Re
																						// w: velocity potential Im

RWStructuredBuffer<float4> g_lateralDisplacementsFS						: register(u1);	// Lateral displacements in frequency space
																						// x: X lateral displacements Re
																						// y: X lateral displacements Im
																						// z: Y lateral displacements Re
																						// w: Y lateral displacements Im

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------																

static const float kSurfaceTension = 0.074;	// water surface tension, N/m
static const float kDensity = 1000.0;		// water density, kg/m3
static const float kGravAccel = 9.81;		// gravity acceleration, m/s2

// Restoring acceleration per unit of surface displacement: gravity, plus surface tension for short waves
float RestoringAcceleration(float waveNumber)
{
	return kGravAccel + waveNumber * waveNumber * kSurfaceTension / kDensity;
}

float DispersionRelation(float waveNumber)
{
	return sqrt(waveNumber * RestoringAcceleration(waveNumber));
}

// ---------------------------------------------------------------------------
// Compute shader
// ---------------------------------------------------------------------------

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
	float inverseFFTNormAndDamping = pow(abs(g_damping), g_dT) / float(g_simulationGridSize * g_simulationGridSize); 
	// temporal damping and inverse FFT normalization is done here, on evolving surface in frequency space
	float wavenumberScaler = 2.0 * 3.14159265359 / g_simulationWorldspaceSize;

	int intKx = (dispatchThreadId.x < g_simulationGridSize / 2) ? dispatchThreadId.x : dispatchThreadId.x - g_simulationGridSize;
	int intKy = (dispatchThreadId.y < g_simulationGridSize / 2) ? dispatchThreadId.y : dispatchThreadId.y - g_simulationGridSize;

	// generating evolving operators c,s,t
	float k = sqrt(intKx*intKx + intKy*intKy);
	float kPhysical = k * wavenumberScaler;
	float omega = DispersionRelation(kPhysical);
	float omegaInv = (omega == 0) ? 0 : 1.0 / omega;
	float sine, cosine;
	sincos(omega*g_dT, sine, cosine);
	float c = cosine * inverseFFTNormAndDamping;
	float s = sine * (kPhysical * omegaInv) * inverseFFTNormAndDamping;
	// With the restoring acceleration of the dispersion relation, the step only loses energy through the damping
	float t = sine * (RestoringAcceleration(kPhysical) * omegaInv) * inverseFFTNormAndDamping;

	// evolving the surface
	int index = dispatchThreadId.x + dispatchThreadId.y * g_simulationGridSize;
	float4 verticalDisplacementAndVelocityPotential = g_verticalDisplacementAndVelocityPotentialFS[index];
	float2 newVerticalDisplacementFS = c * verticalDisplacementAndVelocityPotential.xy + s * verticalDisplacementAndVelocityPotential.zw;
	float2 newVelocityPotentialFS    = c * verticalDisplacementAndVelocityPotential.zw - t * verticalDisplacementAndVelocityPotential.xy;

	// generating lateral displacements
	float2 newLateralDisplacementsXFS = float2(0, 0);
	float2 newLateralDisplacementsYFS = float2(0, 0);
	if (k > 0)
	{
		newLateralDisplacementsXFS = float2(-newVerticalDisplacementFS.y * intKx / k, newVerticalDisplacementFS.x * intKx / k);
		newLateralDisplacementsYFS = float2(-newVerticalDisplacementFS.y * intKy / k, newVerticalDisplacementFS.x * intKy / k);
	}

	// writing the results
	g_verticalDisplacementAndVelocityPotentialFS[index] = float4(newVerticalDisplacementFS, newVelocityPotentialFS);
	g_lateralDisplacementsFS[index] = float4(newLateralDisplacementsXFS, newLateralDisplacementsYFS);
}
