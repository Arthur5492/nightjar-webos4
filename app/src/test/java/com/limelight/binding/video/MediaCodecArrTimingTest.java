package com.limelight.binding.video;

import android.app.Activity;
import android.app.Application;
import android.hardware.display.DisplayManager;
import android.os.Handler;
import android.os.Looper;
import android.view.Display;

import com.limelight.nvstream.jni.MoonBridge;
import com.limelight.preferences.PreferenceConfiguration;

import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.android.controller.ActivityController;
import org.robolectric.annotation.Config;
import org.robolectric.annotation.Implementation;
import org.robolectric.annotation.Implements;
import org.robolectric.annotation.LooperMode;
import org.robolectric.shadow.api.Shadow;
import org.robolectric.shadows.ShadowDisplay;
import org.robolectric.util.ReflectionHelpers;

import static org.junit.Assert.*;
import static org.robolectric.Shadows.shadowOf;

@RunWith(org.robolectric.RobolectricTestRunner.class)
@Config(sdk = 36, application = Application.class,
        shadows = {MediaCodecArrTimingTest.ArrDisplay.class, MediaCodecArrTimingTest.SlackBridge.class},
        instrumentedPackages = "com.limelight.nvstream.jni")
@LooperMode(LooperMode.Mode.PAUSED)
public class MediaCodecArrTimingTest {
    @Before public void resetBridge() {
        SlackBridge.reports = SlackBridge.flushes = 0;
        SlackBridge.reportReady = false;
        SlackBridge.onFlush = null;
    }

    @Test public void completedReportsUseOneDeferredFlushForTheLatestMailboxValue() {
        try (ActivityController<Activity> controller = Robolectric.buildActivity(Activity.class).create()) {
            Display display = controller.get().getWindowManager().getDefaultDisplay();
            MediaCodecDecoderRenderer renderer = renderer(controller.get(), display, false);
            ReflectionHelpers.setField(renderer, "latencyHandler", new Handler(Looper.getMainLooper()));
            samplePhase(renderer);
            report(renderer);
            shadowOf(Looper.getMainLooper()).idle();
            assertEquals(0, SlackBridge.flushes); // Ordinary frame samples do not post work.

            SlackBridge.reportReady = true;
            for (int i = 0; i < 20; i++) report(renderer);
            assertEquals(0, SlackBridge.flushes); // Never send synchronously from rendering.
            shadowOf(Looper.getMainLooper()).idle();
            assertEquals(1, SlackBridge.flushes);
        }
    }

    @Test public void aBlockedFlushAllowsOnlyOneSuccessor() {
        try (ActivityController<Activity> controller = Robolectric.buildActivity(Activity.class).create()) {
            Display display = controller.get().getWindowManager().getDefaultDisplay();
            MediaCodecDecoderRenderer renderer = renderer(controller.get(), display, false);
            ReflectionHelpers.setField(renderer, "latencyHandler", new Handler(Looper.getMainLooper()));
            samplePhase(renderer);
            SlackBridge.reportReady = true;
            SlackBridge.onFlush = () -> {
                // Simulate new windows completing while the current native send is in flight.
                for (int i = 0; i < 20; i++) report(renderer);
                assertEquals(1, SlackBridge.flushes);
            };
            report(renderer);
            shadowOf(Looper.getMainLooper()).idle();
            assertEquals(2, SlackBridge.flushes);
        }
    }

    @Test public void stoppedRendererDiscardsQueuedFlushAndDoesNotCollectAgain() {
        try (ActivityController<Activity> controller = Robolectric.buildActivity(Activity.class).create()) {
            Display display = controller.get().getWindowManager().getDefaultDisplay();
            MediaCodecDecoderRenderer renderer = renderer(controller.get(), display, false);
            ReflectionHelpers.setField(renderer, "latencyHandler", new Handler(Looper.getMainLooper()));
            samplePhase(renderer);
            SlackBridge.reportReady = true;
            report(renderer);
            renderer.prepareForStop();
            shadowOf(Looper.getMainLooper()).idle();
            assertEquals(0, SlackBridge.flushes);
            report(renderer);
            assertEquals(1, SlackBridge.reports);
        }
    }

    @Test public void activeModeChangesSuppressFixedLatchReportsOnlyWhenVrrUsesArrAndRequireANewPhaseOnReturn() {
        for (boolean vrr : new boolean[] {false, true}) {
            try (ActivityController<Activity> controller = Robolectric.buildActivity(Activity.class).create()) {
                Activity activity = controller.get();
                Display display = activity.getWindowManager().getDefaultDisplay();
                ArrDisplay capability = Shadow.extract(display);
                capability.supported = false;
                MediaCodecDecoderRenderer renderer = renderer(activity, display, vrr);
                ReflectionHelpers.setField(renderer, "streamDisplay", display);
                DisplayManager.DisplayListener listener = ReflectionHelpers.getField(renderer, "displayListener");
                SlackBridge.reports = 0;
                samplePhase(renderer);
                report(renderer);
                assertEquals(1, SlackBridge.reports);

                capability.supported = true;
                listener.onDisplayChanged(display.getDisplayId() + 1);
                report(renderer);
                assertEquals(2, SlackBridge.reports); // Unrelated output does not reset our timing.

                listener.onDisplayChanged(display.getDisplayId());
                report(renderer);
                assertEquals(2, SlackBridge.reports); // Any mode change clears the old phase first.
                samplePhase(renderer);
                report(renderer);
                if (vrr) {
                    assertEquals(2, SlackBridge.reports); // Active ARR (VRR on) has no fixed latch deadline.
                } else {
                    assertEquals(3, SlackBridge.reports); // VRR off pins a fixed mode even on an ARR panel (nightjar#382).
                }

                capability.supported = false;
                listener.onDisplayChanged(display.getDisplayId());
                int beforeReturn = SlackBridge.reports;
                report(renderer);
                assertEquals(beforeReturn, SlackBridge.reports); // Discard the old mode's phase.
                samplePhase(renderer);
                report(renderer);
                assertEquals(beforeReturn + 1, SlackBridge.reports);
            }
        }
    }

    @Test public void arrAtConstructionReportsPhaseSlackWithVrrOffAndSuppressesWithVrrOn() {
        try (ActivityController<Activity> controller = Robolectric.buildActivity(Activity.class).create()) {
            Display display = controller.get().getWindowManager().getDefaultDisplay();
            ((ArrDisplay) Shadow.extract(display)).supported = true;

            MediaCodecDecoderRenderer vrrOff = renderer(controller.get(), display, false);
            SlackBridge.reports = 0;
            samplePhase(vrrOff);
            report(vrrOff);
            assertEquals("VRR off pins a fixed refresh on ARR screens (nightjar#382)", 1, SlackBridge.reports);
            assertNull(vrrOff.telemetry.phaseLockOff);

            MediaCodecDecoderRenderer vrrOn = renderer(controller.get(), display, true);
            SlackBridge.reports = 0;
            samplePhase(vrrOn);
            report(vrrOn);
            assertEquals("VRR on runs ARR adaptive timing without fixed-latch phase reports", 0, SlackBridge.reports);
            assertEquals("adaptive screen", vrrOn.telemetry.phaseLockOff);
        }
    }

    @Test @Config(sdk = 35)
    public void olderAndroidDoesNotCallTheNewCapabilityApi() {
        try (ActivityController<Activity> controller = Robolectric.buildActivity(Activity.class).create()) {
            Display display = controller.get().getWindowManager().getDefaultDisplay();
            ArrDisplay capability = Shadow.extract(display);
            capability.supported = true;
            MediaCodecDecoderRenderer renderer = renderer(controller.get(), display, true);
            ReflectionHelpers.setField(renderer, "streamDisplay", display);
            ReflectionHelpers.callInstanceMethod(renderer, "updateDisplayTiming");
            SlackBridge.reports = 0;
            samplePhase(renderer);
            report(renderer);
            assertEquals(1, SlackBridge.reports);
            assertEquals(0, capability.queries);
        }
    }

    @Test public void theFrameTimelineSetsTheVsyncAndTheLatchDeadline() {
        try (ActivityController<Activity> controller = Robolectric.buildActivity(Activity.class).create()) {
            Display display = controller.get().getWindowManager().getDefaultDisplay();
            MediaCodecDecoderRenderer renderer = renderer(controller.get(), display, false);
            long interval = 16_666_667L;
            ReflectionHelpers.setField(renderer, "vsyncIntervalNs", interval);
            ReflectionHelpers.setField(renderer, "vsyncPresentationDeadlineNs", 20_000_000L);
            ReflectionHelpers.setField(renderer, "appVsyncOffsetNs", 1_000_000L);
            long frame = 1_000_000_000L;
            long present = frame + 2 * interval + 3_000_000L;
            renderer.onFrameTimeline(frame, present, present - 10_600_000L);
            long vsync = ReflectionHelpers.getField(renderer, "vsyncTimeNs");
            assertEquals(VsyncTimeline.anchorNs(present, frame, interval), vsync);
            assertEquals(10_600_000L, (long) ReflectionHelpers.getField(renderer, "vsyncPresentationDeadlineNs"));

            // A deadline after its presentation time keeps the last good deadline.
            renderer.onFrameTimeline(frame, present, present + 1);
            assertEquals(vsync, (long) ReflectionHelpers.getField(renderer, "vsyncTimeNs"));
            assertEquals(10_600_000L, (long) ReflectionHelpers.getField(renderer, "vsyncPresentationDeadlineNs"));
            // A presentation before the frame time: the fixed app vsync offset, and no deadline.
            renderer.onFrameTimeline(frame, frame - 5_000_000L, frame - 15_000_000L);
            assertEquals(frame - 1_000_000L, (long) ReflectionHelpers.getField(renderer, "vsyncTimeNs"));
            assertEquals(10_600_000L, (long) ReflectionHelpers.getField(renderer, "vsyncPresentationDeadlineNs"));
        }
    }

    private static MediaCodecDecoderRenderer renderer(Activity activity, Display display, boolean vrr) {
        ReflectionHelpers.setStaticField(MediaCodecHelper.class, "initialized", true);
        PreferenceConfiguration prefs = new PreferenceConfiguration();
        prefs.vrr = vrr;
        prefs.videoFormat = PreferenceConfiguration.FormatOption.AUTO;
        prefs.upscalingMode = UpscalingPolicy.Mode.OFF;
        MediaCodecDecoderRenderer renderer = new MediaCodecDecoderRenderer(activity, prefs, null, 0, false, false, "", null, display);
        // The stream setup reads whether the host takes the phase lock; reports are skipped without it.
        ReflectionHelpers.setField(renderer, "hostPhaseLock", true);
        return renderer;
    }

    private static void samplePhase(MediaCodecDecoderRenderer renderer) {
        ReflectionHelpers.setField(renderer, "vsyncTimeNs", 1_000_000_000L);
        ReflectionHelpers.setField(renderer, "vsyncIntervalNs", 10_000_000L);
        ReflectionHelpers.setField(renderer, "vsyncPresentationDeadlineNs", 2_000_000L);
    }

    private static void report(MediaCodecDecoderRenderer renderer) {
        ReflectionHelpers.callInstanceMethod(renderer, "reportPhaseSlack",
                ReflectionHelpers.ClassParameter.from(long.class, 1_005_000_000L));
    }

    @Implements(Display.class)
    public static class ArrDisplay extends ShadowDisplay {
        boolean supported;
        int queries;

        @Implementation protected boolean hasArrSupport() {
            queries++;
            return supported;
        }
    }

    @Implements(value = MoonBridge.class, isInAndroidSdk = false)
    public static class SlackBridge {
        static int reports, flushes;
        static boolean reportReady;
        static Runnable onFlush;
        @Implementation protected static void __staticInitializer__() { }
        @Implementation protected static boolean reportFrameSlack(long slackNs, long intervalNs) {
            reports++;
            assertEquals(3_000_000L, slackNs);
            assertEquals(10_000_000L, intervalNs);
            return reportReady;
        }
        @Implementation protected static void flushPhaseLockReport() {
            flushes++;
            Runnable action = onFlush;
            onFlush = null;
            if (action != null) action.run();
        }
    }
}
