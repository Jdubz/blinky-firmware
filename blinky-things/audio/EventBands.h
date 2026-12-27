#pragma once
// The 11 bands of the event features: the kick evidence's levels (KickEvidence.h), the pumping score's pad band
// (Pumping.h), the snare score (SnareScore.h) and its flux (SharedSpectralAnalysis::computeSnareBandFlux), and the host
// harness's frame dump the snare score was fitted on. FFT bins of 62.5 Hz: band b is EDGES[b] .. EDGES[b + 1] - 1.
// Namespace scope, not a class member: the nRF52840 core builds C++11, where a static constexpr member array read by
// index needs an out-of-line definition.

namespace EventBands {
constexpr int NB = 11;
constexpr int EDGES[NB + 1] = {1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128};
}  // namespace EventBands
