package com.limelight.binding.video;

import android.app.Activity;
import android.app.Application;
import android.graphics.SurfaceTexture;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaCrypto;
import android.media.MediaFormat;
import android.view.Surface;

import com.limelight.LimeLog;
import com.limelight.nvstream.jni.MoonBridge;
import com.limelight.preferences.PreferenceConfiguration;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.android.controller.ActivityController;
import org.robolectric.annotation.Config;
import org.robolectric.annotation.Implementation;
import org.robolectric.annotation.Implements;
import org.robolectric.shadows.MediaCodecInfoBuilder;
import org.robolectric.shadows.ShadowMediaCodec;
import org.robolectric.shadows.ShadowSystemClock;
import org.robolectric.util.ReflectionHelpers;
import org.robolectric.util.ReflectionHelpers.ClassParameter;

import java.io.StringWriter;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Decoder queue accounting when a codec refuses input or silently discards accepted pictures.
 */
@RunWith(RobolectricTestRunner.class)
@Config(sdk = 34, application = Application.class,
        shadows = {MediaCodecFailedSubmitTest.RefusingCodec.class, com.limelight.PcViewLifecycleTest.NoNativeMoonBridge.class},
        instrumentedPackages = "com.limelight.nvstream.jni")
public class MediaCodecFailedSubmitTest {
    /** Takes buffers, but refuses the next one with a transient error when told to. */
    @Implements(MediaCodec.class)
    public static class RefusingCodec extends ShadowMediaCodec {
        // Frames taken, without parameter-set buffers.
        static int queued;
        static boolean refuseNext;
        static boolean outputInline;
        static MediaCodecDecoderRenderer renderer;
        // numFramesIn as each frame reached queueInputBuffer.
        static final List<Integer> countedAtQueue = new ArrayList<>();

        @Implementation public void configure(MediaFormat format, Surface surface, MediaCrypto crypto, int flags) {}
        @Implementation public void start() {}
        @Implementation public int dequeueInputBuffer(long timeoutUs) {
            return 0;
        }
        @Implementation public ByteBuffer getInputBuffer(int index) {
            return ByteBuffer.allocate(4096);
        }
        @Implementation public int dequeueOutputBuffer(MediaCodec.BufferInfo info, long timeoutUs) {
            return MediaCodec.INFO_TRY_AGAIN_LATER;
        }
        @Implementation public void releaseOutputBuffer(int index, boolean render) {}
        @Implementation public void releaseOutputBuffer(int index, long timeNs) {}
        @Implementation public MediaCodecInfo getCodecInfo() {
            return null;
        }
        @Implementation public void queueInputBuffer(int index, int offset, int size, long timeUs, int flags) {
            // An IDR's parameter sets go first in their own buffer; only frames count here.
            if ((flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) return;
            if (renderer != null) countedAtQueue.add(ReflectionHelpers.getField(renderer, "numFramesIn"));
            if (refuseNext) {
                refuseNext = false;
                // ACTION_TRANSIENT: the renderer keeps the buffer and asks for an IDR, no recovery
                // (a recovery would wait for a renderer thread this test has not started).
                int transientAction = ReflectionHelpers.getStaticField(MediaCodec.CodecException.class, "ACTION_TRANSIENT");
                throw ReflectionHelpers.callConstructor(MediaCodec.CodecException.class,
                        ClassParameter.from(int.class, 0), ClassParameter.from(int.class, transientAction),
                        ClassParameter.from(String.class, "busy"));
            }
            queued++;
            if (outputInline) output(timeUs);
        }
    }

    private ActivityController<Activity> activity;
    private SurfaceTexture texture;
    private Surface surface;
    private MediaCodecDecoderRenderer renderer;
    private int frame;

    @Before
    public void setUp() {
        ReflectionHelpers.setStaticField(MediaCodecHelper.class, "initialized", true);
        RefusingCodec.queued = 0;
        RefusingCodec.refuseNext = false;
        RefusingCodec.outputInline = false;
        RefusingCodec.renderer = null;
        RefusingCodec.countedAtQueue.clear();
        activity = Robolectric.buildActivity(Activity.class).create();
        texture = new SurfaceTexture(0);
        surface = new Surface(texture);
        frame = 0;

        PreferenceConfiguration prefs = new PreferenceConfiguration();
        prefs.videoFormat = PreferenceConfiguration.FormatOption.FORCE_HEVC;
        renderer = new MediaCodecDecoderRenderer(activity.get(), prefs, null, 0, false, false, "", null);
        ReflectionHelpers.setField(renderer, "streamFrameRateMilliHz", 60_000);
        ReflectionHelpers.setField(renderer, "renderTarget", surface);
        ReflectionHelpers.setField(renderer, "videoFormat", MoonBridge.VIDEO_FORMAT_H265);
        MediaCodecInfo info = MediaCodecInfoBuilder.newBuilder().setName("c2.qti.hevc.decoder").build();
        ReflectionHelpers.callInstanceMethod(renderer, "tryConfigureDecoder",
                ClassParameter.from(MediaCodecInfo.class, info),
                ClassParameter.from(MediaFormat.class, MediaFormat.createVideoFormat("video/hevc", 1920, 1080)),
                ClassParameter.from(boolean.class, true));
        RefusingCodec.renderer = renderer;
    }

    @After
    public void tearDown() {
        RefusingCodec.renderer = null;
        surface.release();
        texture.release();
        activity.close();
    }

    private int submit(int frameType) {
        frame++;
        return renderer.submitDecodeUnit(new byte[64], 64, MoonBridge.BUFFER_TYPE_PICDATA, frame, frameType, (char) 0,
                frame * 16_000L, frame * 16_000L, frame * 16_000_000L, frame * 16_000L);
    }

    private int depth() {
        int in = ReflectionHelpers.getField(renderer, "numFramesIn");
        int out = ReflectionHelpers.getField(renderer, "numFramesOut");
        int base = ReflectionHelpers.getField(renderer, "decoderDepthBase");
        return DecoderQueuePolicy.depth(in, out, base);
    }

    private static void output(long ptsUs) {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        info.presentationTimeUs = ptsUs;
        long nowNs = System.nanoTime();
        RefusingCodec.renderer.framePresenter.handleDecodedOutput(0, nowNs, info, nowNs);
    }

    private int nextPicture() {
        ShadowSystemClock.advanceBy(Duration.ofMillis(17));
        return submit(MoonBridge.FRAME_TYPE_PFRAME);
    }

    private void playUntilStalled() {
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        output(renderer.decodeLoop.lastTimestampUs);
        for (int i = 0; i < 15; i++) {
            assertEquals("a short delay is not a stall", MoonBridge.DR_OK, nextPicture());
        }
        assertEquals("60 fps with no decoder output (#291)", MoonBridge.DR_NEED_IDR, nextPicture());
    }

    @Test
    public void aPlayingDecoderThatKeepsTakingPicturesRequestsOneKeyframeBeforeTheNextStatsTick() throws Exception {
        playUntilStalled();
        frame += 3; // The depacketizer discards P-frames until the requested IDR arrives.
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        assertEquals(0, renderer.activeWindowVideoStats.framesLost);
        long repair = renderer.decodeLoop.lastTimestampUs;
        // A keyframe accepted without output must not start a storm of requests.
        renderer.recovery.onOutputProgressTick();
        for (int i = 0; i < 25; i++) {
            assertEquals(MoonBridge.DR_OK, nextPicture());
            if (i == 9 || i == 19) renderer.recovery.onOutputProgressTick();
        }
        int accepted = renderer.numFramesIn;
        output(repair);
        assertEquals("keep the real pictures queued behind the keyframe", 25, depth());
        assertEquals("the report retains all accepted inputs", accepted, renderer.numFramesIn);
        assertEquals(2, renderer.numFramesOut);
        String report = LimeLog.getRedactedLog();
        assertTrue(report.contains("requesting IDR at frame 17"));
        assertTrue(report.contains("returned the recovery IDR at frame 21 after 425 ms, 15 older inputs without output"));
        StringWriter csv = new StringWriter();
        renderer.frameLatencyStats.writeCsv(csv);
        assertEquals(15, csv.toString().split(",decoder_stall,", -1).length - 1);
        frame += 2;
        for (int i = 0; i < 15; i++) assertEquals(MoonBridge.DR_OK, nextPicture());
        assertEquals("unrelated gaps still count as loss", 2, renderer.activeWindowVideoStats.framesLost);
        assertEquals("a second freeze can recover independently", MoonBridge.DR_NEED_IDR, nextPicture());
    }

    @Test
    public void lateOutputAndARefusedRepairCountOnlyMissingPicturesWhenTheRetryDecodesInline() {
        playUntilStalled();
        output(renderer.decodeLoop.lastTimestampUs);
        assertEquals(14, depth());
        RefusingCodec.refuseNext = true;
        assertEquals(MoonBridge.DR_NEED_IDR, submit(MoonBridge.FRAME_TYPE_IDR));
        assertEquals("a refused IDR proves nothing about old inputs", 14, depth());
        RefusingCodec.outputInline = true;
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        assertEquals(0, depth());
        assertEquals(14, renderer.decoderDepthBase);
        assertEquals(MoonBridge.DR_OK, nextPicture());
        assertEquals(0, depth());
    }

    @Test
    public void neitherABurstNorAFewSlowFramesAloneAreEnough() {
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        output(renderer.decodeLoop.lastTimestampUs);
        for (int i = 0; i < 60; i++) assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_PFRAME));
        output(renderer.decodeLoop.lastTimestampUs);
        for (int i = 0; i < 12; i++) {
            ShadowSystemClock.advanceBy(Duration.ofMillis(50));
            assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_PFRAME));
        }
        assertEquals("an arriving IDR is itself a repair", MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        assertEquals(MoonBridge.DR_OK, nextPicture());
        assertEquals(0, renderer.decoderDepthBase);
    }

    @Test
    public void outputThatBeatsAnArmedWatchdogCancelsTheRequest() {
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        renderer.recovery.onOutputProgressTick();
        assertEquals(MoonBridge.DR_OK, nextPicture());
        renderer.recovery.onOutputProgressTick();
        assertTrue(renderer.recovery.pendingStallIdr.get());
        output(renderer.decodeLoop.lastTimestampUs);
        assertEquals(MoonBridge.DR_OK, nextPicture());
    }

    @Test
    public void aReconnectStartsWithAnEmptyQueueAndWaitsForItsOwnFirstOutput() {
        playUntilStalled();
        renderer.decodeLoop.resetForSetup();
        assertEquals(0, depth());
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        for (int i = 0; i < 20; i++) assertEquals(MoonBridge.DR_OK, nextPicture());
        assertEquals(21, depth());
    }

    @Test
    public void aPausedStreamAndBriefOutputDelaysDoNotRequestKeyframes() {
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        // The codec may need to fill its pipeline before its first output.
        for (int i = 0; i < 30; i++) assertEquals(MoonBridge.DR_OK, nextPicture());
        output(renderer.decodeLoop.lastTimestampUs);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 10; j++) assertEquals(MoonBridge.DR_OK, nextPicture());
            ShadowSystemClock.advanceBy(Duration.ofSeconds(2));
            for (int j = 0; j < 10; j++) assertEquals(MoonBridge.DR_OK, nextPicture());
            output(renderer.decodeLoop.lastTimestampUs);
        }
        assertTrue("the test must have queued real inputs", RefusingCodec.queued > 60);
        assertEquals("ordinary outputs must not manufacture drops", 0, renderer.decoderDepthBase);
    }

    @Test
    public void aRefusedFrameIsNotCountedAsInTheDecoder() {
        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        assertEquals(1, RefusingCodec.queued);
        assertEquals(1, depth());

        RefusingCodec.refuseNext = true;
        assertEquals(MoonBridge.DR_NEED_IDR, submit(MoonBridge.FRAME_TYPE_PFRAME));
        assertEquals(1, RefusingCodec.queued);
        // Before the fix the refused frame stayed counted until the next recovery.
        assertEquals("a refused frame is not in the decoder", 1, depth());
        assertEquals(1, (int) ReflectionHelpers.getField(renderer, "numFramesIn"));

        assertEquals(MoonBridge.DR_OK, submit(MoonBridge.FRAME_TYPE_IDR));
        assertEquals(2, RefusingCodec.queued);
        assertEquals(2, depth());
        // Each frame is counted before it is queued: the decoder may hand it back before
        // queueInputBuffer returns, and an output must never be counted before its input.
        assertEquals(Arrays.asList(1, 2, 2), RefusingCodec.countedAtQueue);
    }
}
