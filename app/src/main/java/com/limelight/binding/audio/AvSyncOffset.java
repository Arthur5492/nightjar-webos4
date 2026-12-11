package com.limelight.binding.audio;

/**
 * Bluetooth A/V-sync compensation: how far video presentation is delayed so it stays in step with
 * audio whose output route adds codec/link delay (Bluetooth A2DP/LE, typically far above wired).
 *
 * <p>The audio renderer recomputes the offset on stream start and route change
 * ({@link AndroidAudioRenderer#refreshRoute}) from the routed device kind and the measured output
 * latency, and stores it here; the MediaCodec presentation seam
 * ({@code MediaCodecFramePresenter.releaseOutputFrame}) adds it to a shown frame's
 * SurfaceFlinger timestamp. It is 0 for wired routes and whenever no latency is measured, which is
 * every route today: {@code AAudioStream_getLatencyMillis} is absent from the NDK 27/29
 * {@code <aaudio/AAudio.h>} and from current {@code libaaudio.so}, so aaudio_output.c's optional
 * load answers 0 (unknown) and the offset stays 0 until a platform exposes the symbol. The seam is
 * therefore inert on current Android and activates unchanged if that query appears.
 *
 * <p>Not covered: the Vulkan and PyroWave presenters, which present on their own clocks outside the
 * MediaCodec seam, and the GlesUpscaler draw path when it is actively upscaling (its timestamp is
 * not the release timestamp). Those need their own clock-aware offsets, not a constant shift here.
 */
public final class AvSyncOffset {
    /** Tunable: wired output latency the existing pipeline already absorbs; only the excess delays video. */
    static final int WIRED_BASELINE_MS = 20;
    /** Tunable bound: never delay video by more than this, however large a latency a route reports. */
    static final int MAX_OFFSET_MS = 350;

    private static volatile int currentOffsetMs;

    private AvSyncOffset() {
    }

    /** clamp(measured - baseline, 0, max) for Bluetooth routes; 0 when not Bluetooth or unmeasured. */
    public static int avOffsetMsForRoute(boolean isBluetooth, int measuredLatencyMs) {
        if (!isBluetooth || measuredLatencyMs <= 0) return 0;
        int offset = measuredLatencyMs - WIRED_BASELINE_MS;
        if (offset <= 0) return 0;
        return Math.min(offset, MAX_OFFSET_MS);
    }

    /** Replaces the current offset with the one for this route/latency and returns it. */
    public static int updateAvOffset(boolean isBluetooth, int measuredLatencyMs) {
        int offset = avOffsetMsForRoute(isBluetooth, measuredLatencyMs);
        currentOffsetMs = offset;
        return offset;
    }

    public static int currentOffsetMs() {
        return currentOffsetMs;
    }

    /** Drops any offset, e.g. at stream teardown, so a stale Bluetooth delay cannot leak sessions. */
    public static void clearAvOffset() {
        currentOffsetMs = 0;
    }

    /** The current offset applied to a shown frame's presentation timestamp. */
    public static long shiftedPresentationNs(long presentationTimeNs) {
        return shiftedPresentationNs(presentationTimeNs, currentOffsetMs);
    }

    /**
     * presentationTimeNs plus offsetMs, unchanged when the offset is 0. An epoch-0 timestamp (0)
     * is never shifted: passing a small positive value instead would stamp near-epoch-0 and break
     * the Qualcomm C2 fallback that releases such frames without a timestamp.
     */
    static long shiftedPresentationNs(long presentationTimeNs, int offsetMs) {
        if (presentationTimeNs == 0L || offsetMs <= 0) return presentationTimeNs;
        return presentationTimeNs + offsetMs * 1_000_000L;
    }
}
