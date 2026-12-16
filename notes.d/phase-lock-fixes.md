## en
- Added a **Display phase lock** setting next to V-Sync, and restricted **VRR** to displays that actually support adaptive or variable refresh.
- Fixed Phase Lock accuracy and Vulkan pacing across fractional refresh rates and display switches, and added PC frame-time summary stats to problem reports.

## desktop
- Desktop Phase Lock now avoids drift-sign aliasing on 240 Hz+ panels, re-evaluates Linux DRM/Wayland VRR capability across monitor moves, and skips non-paced frames cleanly.
