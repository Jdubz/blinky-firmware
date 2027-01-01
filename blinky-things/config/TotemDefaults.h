#pragma once

// The microphone settings `defaults` restores (SerialConsole).
namespace Defaults {
  constexpr float PeakTau     = 2.0f;   // Peak adaptation time constant (s)
  constexpr float ReleaseTau  = 5.0f;   // Peak release time constant (s)
}
