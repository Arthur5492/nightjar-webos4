/** Android CPU warmup stays opt-in, bounded and scoped to the foreground stream. */
package com.limelight.binding.video;

import android.app.Application;
import android.content.Intent;
import android.os.Looper;
import android.os.PowerManager;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.RuntimeEnvironment;
import org.robolectric.annotation.Config;

import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;
import static org.robolectric.Shadows.shadowOf;
import static org.robolectric.util.ReflectionHelpers.getField;

@RunWith(RobolectricTestRunner.class)
@Config(sdk = 34, application = Application.class)
public class DecoderCpuWarmupTest {
    private static void inert(String mode) {
        // Even getting the application context would throw here.
        try (DecoderCpuWarmup warmup = new DecoderCpuWarmup(null, mode)) {
            warmup.setActive(true);
            assertNull(getField(warmup, "session"));
            warmup.setActive(false);
        }
    }

    @Test
    public void missingOffAndUnknownValuesNeverTouchAndroidServices() {
        inert(null);
        inert("off");
        inert("future");
    }

    @Test
    @Config(sdk = 28)
    public void olderAndroidDoesNotLoadTheThermalListener() {
        inert("strong");
    }

    @Test
    public void neverMoreThanThreeWorkersOrHalfTheProcessors() {
        assertEquals(1, DecoderCpuWarmup.requestedLevel("light"));
        assertEquals(2, DecoderCpuWarmup.requestedLevel("balanced"));
        assertEquals(3, DecoderCpuWarmup.requestedLevel("strong"));
        assertEquals(0, DecoderCpuWarmup.workerCount(3, 1));
        assertEquals(1, DecoderCpuWarmup.workerCount(3, 2));
        assertEquals(2, DecoderCpuWarmup.workerCount(3, 5));
        assertEquals(3, DecoderCpuWarmup.workerCount(3, 16));
        assertEquals(1, DecoderCpuWarmup.workerCount(1, 16));
    }

    @Test
    public void heatAndBatterySaverLimitOnlyTheCurrentActivation() throws InterruptedException {
        Application app = RuntimeEnvironment.getApplication();
        PowerManager power = app.getSystemService(PowerManager.class);
        int receivers = shadowOf(app).getRegisteredReceivers().size();
        shadowOf(power).setIsPowerSaveMode(true);
        ScheduledThreadPoolExecutor pool;
        try (DecoderCpuWarmup warmup = new DecoderCpuWarmup(app, "strong")) {
            Object session = getField(warmup, "session");
            pool = getField(session, "pool");
            ScheduledFuture<?>[] tasks = getField(session, "tasks");
            assertEquals(0, pool.getPoolSize());
            assertEquals(receivers, shadowOf(app).getRegisteredReceivers().size());
            warmup.setActive(true);
            if (Runtime.getRuntime().availableProcessors() < 2) {
                assertEquals(0, pool.getPoolSize());
                assertEquals(receivers, shadowOf(app).getRegisteredReceivers().size());
                return;
            }
            assertEquals(receivers + 1, shadowOf(app).getRegisteredReceivers().size());
            assertEquals("saver was already on", 0, pool.getPoolSize());

            shadowOf(power).setIsPowerSaveMode(false);
            // Robolectric changes the flag without sending Android's system broadcast.
            app.sendBroadcast(new Intent(PowerManager.ACTION_POWER_SAVE_MODE_CHANGED));
            shadowOf(Looper.getMainLooper()).idle();
            assertEquals(3, (int) getField(session, "applied"));
            ScheduledFuture<?> first = tasks[0];
            warmup.setActive(true);
            assertSame("repeated activation leaves the worker alone", first, tasks[0]);

            shadowOf(power).setCurrentThermalStatus(PowerManager.THERMAL_STATUS_LIGHT);
            shadowOf(Looper.getMainLooper()).idle();
            assertTrue(first.isCancelled());
            assertEquals(1, (int) getField(session, "applied"));
            for (int i = 1; i < tasks.length; i++) assertNull(tasks[i]);
            ScheduledFuture<?> reduced = tasks[0];
            shadowOf(power).setCurrentThermalStatus(PowerManager.THERMAL_STATUS_MODERATE);
            shadowOf(Looper.getMainLooper()).idle();
            assertTrue(reduced.isCancelled());
            assertEquals(0, (int) getField(session, "applied"));

            shadowOf(power).setCurrentThermalStatus(PowerManager.THERMAL_STATUS_NONE);
            shadowOf(Looper.getMainLooper()).idle();
            assertEquals(3, (int) getField(session, "applied"));
            ScheduledFuture<?>[] resumed = tasks.clone();
            warmup.setActive(false);
            for (ScheduledFuture<?> task : resumed) assertTrue(task.isCancelled());
            assertEquals(receivers, shadowOf(app).getRegisteredReceivers().size());

            warmup.setActive(true);
            ScheduledFuture<?> last = tasks[0];
            warmup.close();
            warmup.setActive(true);
            assertTrue(last.isCancelled());
            assertEquals(receivers, shadowOf(app).getRegisteredReceivers().size());
        }
        assertTrue("closing ends every worker", pool.awaitTermination(2, TimeUnit.SECONDS));
    }
}
