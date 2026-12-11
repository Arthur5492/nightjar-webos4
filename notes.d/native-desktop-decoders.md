## desktop
- **Opt-in native desktop decoders.** Set NIGHTJAR_NATIVE_DECODER=1 before starting Nightjar Desktop to try native decoding instead of FFmpeg: Vulkan Video (H.264/HEVC/AV1) and V4L2 on Linux, and D3D12VA for H.264 on Windows. FFmpeg remains the default decoder; when an otherwise-eligible stream is refused by a native decoder, Nightjar logs the refusal and stays on FFmpeg for that stream.
- **VideoToolbox gains 4:4:4 and HDR metadata on macOS.** The direct VideoToolbox path now enables 4:4:4 decoding and extracts HDR10+ and Dolby Vision metadata on HEVC streams.
