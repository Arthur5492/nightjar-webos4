/**
 * Regression tests for AAU-32 verifying deterministic closing of {@link PinStore}
 * (including releasing {@link HandleReaper} registration) across {@link PinStore#close()},
 * {@link PinLockActivity#onDestroy()}, and {@link PinLockSettingsActivity#onDestroy()}.
 */
package com.limelight.pin;

import android.app.Application;
import android.content.Intent;
import android.provider.Settings;

import com.limelight.PcViewLifecycleTest;
import com.limelight.nvstream.jni.HandleReaper;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.RuntimeEnvironment;
import org.robolectric.android.controller.ActivityController;
import org.robolectric.annotation.Config;
import org.robolectric.util.ReflectionHelpers;

import java.nio.charset.StandardCharsets;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.Assert.*;

@RunWith(RobolectricTestRunner.class)
@Config(sdk = 28, application = Application.class,
        shadows = PcViewLifecycleTest.NoNativeMoonBridge.class,
        instrumentedPackages = "com.limelight.nvstream.jni")
public class PinLifecycleLeakTest {
    private Application app;

    @Before
    public void setUp() {
        app = RuntimeEnvironment.getApplication();
        Settings.Global.putInt(app.getContentResolver(), "boot_count", 3);
        PinGate.resetForTests();
        PinStore.clearForTests(app);
    }

    @After
    public void tearDown() {
        PinGate.resetForTests();
        PinStore.clearForTests(app);
    }

    private static int activeHandleCount() {
        Set<?> active = ReflectionHelpers.getStaticField(HandleReaper.class, "ACTIVE");
        return active.size();
    }

    @Test
    public void pinStoreCloseUnregistersHandleReaperTokenIdempotently() {
        int before = activeHandleCount();
        PinStore store = new PinStore(app);
        assertEquals(before + 1, activeHandleCount());
        store.close();
        assertEquals(before, activeHandleCount());
        AtomicBoolean closed = ReflectionHelpers.getField(store, "closed");
        assertTrue(closed.get());
        store.close();
        assertEquals(before, activeHandleCount());
    }

    @Test
    public void pinLockActivityOnDestroyClosesStoreAndUnregistersReaper() {
        try (PinStore setupStore = new PinStore(app)) {
            setupStore.setPinForTests("1234".getBytes(StandardCharsets.US_ASCII), 1);
        }
        int before = activeHandleCount();
        Intent intent = new Intent(app, PinLockActivity.class)
                .putExtra(PinLockActivity.EXTRA_PURPOSE, PinLockActivity.Purpose.VERIFY.name());
        try (ActivityController<PinLockActivity> controller =
                     Robolectric.buildActivity(PinLockActivity.class, intent).setup()) {
            assertEquals("Active activity holds one PinStore handle", before + 1, activeHandleCount());
            PinLockActivity activity = controller.get();
            controller.pause().stop().destroy();
            assertTrue(ReflectionHelpers.getField(activity, "destroyed"));
            assertNull(ReflectionHelpers.getField(activity, "store"));
            assertEquals("Destroyed activity must not leak PinStore reaper entry", before, activeHandleCount());
        }
    }

    @Test
    public void pinLockSettingsActivityOnDestroyClosesStoreAndClearsField() {
        int before = activeHandleCount();
        try (ActivityController<PinLockSettingsActivity> controller =
                     Robolectric.buildActivity(PinLockSettingsActivity.class).setup()) {
            PinLockSettingsActivity activity = controller.get();
            assertEquals(before + 1, activeHandleCount());
            controller.pause().stop().destroy();
            assertNull(ReflectionHelpers.getField(activity, "store"));
            assertEquals(before, activeHandleCount());
        }
    }
}
