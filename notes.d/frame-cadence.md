## en
- Smoother Balanced pacing at 60 fps on 120 Hz. At matching rates, Android can prevent repeated skips by holding a frame for one refresh.
- Brief packet reordering causes fewer freezes.
- Android CPU warm-up now has distinct levels and an optional Sustained mode that uses more battery. It stays off by default.

## desktop
- Processing controller input no longer extends a scheduled frame’s wait.
- On Windows, fractional V-Sync no longer adds an extra refresh to successive frames when the display keeps reporting the same late frame.
- On Linux, delayed Wayland feedback no longer lets fractional V-Sync drift away from the screen's refresh cycle.
- When Linux cannot read the display's VRR status, Nightjar uses Wayland timing to spot recurring judder on fixed-refresh screens with fractional V-Sync enabled.
