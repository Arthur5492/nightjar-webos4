/** Optional low-priority CPU bursts while streaming on Android devices with slow clock ramp-up. */
package com.limelight.binding.video;

import android.annotation.TargetApi;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.Build;
import android.os.PowerManager;

import androidx.core.content.ContextCompat;

import com.limelight.LimeLog;

import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

public final class DecoderCpuWarmup implements AutoCloseable {
    private static final int REST_MS = 10;
    private static final int STEP_US = 250;
    private final Session session;

    public DecoderCpuWarmup(Context context, String mode) {
        int level = requestedLevel(mode);
        session = level > 0 && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q
                ? new AndroidSession(context.getApplicationContext(), level) : null;
    }

    public void setActive(boolean active) {
        if (session != null) session.setActive(active);
    }

    @Override
    public void close() {
        if (session != null) session.close();
    }

    static int requestedLevel(String mode) {
        if ("light".equals(mode)) return 1;
        if ("balanced".equals(mode)) return 2;
        if ("strong".equals(mode)) return 3;
        return 0;
    }

    static int workerCount(int level, int processors) {
        // Leave at least half the available processors free even during a burst.
        return Math.min(level, processors / 2);
    }

    // Older Android versions can load and verify the outer class without resolving the thermal listener.
    private interface Session {
        void setActive(boolean active);
        void close();
    }

    @TargetApi(Build.VERSION_CODES.Q)
    private static final class AndroidSession extends BroadcastReceiver
            implements Session, PowerManager.OnThermalStatusChangedListener {
        private final Context app;
        private final PowerManager power;
        private final int requested;
        private final ScheduledThreadPoolExecutor pool;
        private final ScheduledFuture<?>[] tasks;
        private boolean active;
        private int applied = -1;

        AndroidSession(Context app, int requested) {
            this.app = app;
            this.power = (PowerManager) app.getSystemService(Context.POWER_SERVICE);
            this.requested = requested;
            tasks = new ScheduledFuture<?>[workerCount(requested, Runtime.getRuntime().availableProcessors())];
            pool = new ScheduledThreadPoolExecutor(tasks.length, work -> {
                Thread thread = new Thread(work, "DecoderWarmup");
                thread.setPriority(Thread.MIN_PRIORITY);
                return thread;
            });
            pool.setRemoveOnCancelPolicy(true);
            pool.setKeepAliveTime(1, TimeUnit.SECONDS);
            pool.allowCoreThreadTimeOut(true);
        }

        @Override public synchronized void setActive(boolean active) {
            if (pool.isShutdown() || this.active == active) return;
            if (power == null || tasks.length == 0) {
                LimeLog.warning("Decoder CPU warmup needs the power service and at least two processors");
                pool.shutdownNow();
                return;
            }
            this.active = active;
            if (active) {
                try {
                    ContextCompat.registerReceiver(app, this,
                            new IntentFilter(PowerManager.ACTION_POWER_SAVE_MODE_CHANGED),
                            ContextCompat.RECEIVER_NOT_EXPORTED);
                    power.addThermalStatusListener(this);
                    refresh();
                } catch (RuntimeException e) {
                    LimeLog.warning("Decoder CPU warmup unavailable: " + e);
                    close();
                }
            } else {
                cancelTasks();
                try {
                    app.unregisterReceiver(this);
                } catch (RuntimeException e) {
                    LimeLog.warning("Decoder CPU warmup receiver cleanup failed: " + e);
                }
                try {
                    power.removeThermalStatusListener(this);
                } catch (RuntimeException e) {
                    LimeLog.warning("Decoder CPU warmup listener cleanup failed: " + e);
                }
                LimeLog.info("Decoder CPU warmup stopped");
            }
        }

        @Override public void onReceive(Context context, Intent intent) {
            refresh();
        }

        @Override public void onThermalStatusChanged(int status) {
            refresh();
        }

        private synchronized void refresh() {
            if (!active) return;
            try {
                // A notification from an earlier activation can still be queued. Read current state.
                boolean saver = power.isPowerSaveMode();
                int status = power.getCurrentThermalStatus();
                int level = saver || status >= PowerManager.THERMAL_STATUS_MODERATE ? 0
                        : status == PowerManager.THERMAL_STATUS_LIGHT ? 1 : requested;
                if (level == applied) return;
                cancelTasks();
                applied = level;
                int count = Math.min(level, tasks.length);
                for (int i = 0; i < count; i++) {
                    // Fixed delay leaves the full rest after every burst, even after a scheduling stall.
                    tasks[i] = pool.scheduleWithFixedDelay(new Burst(level), 0, REST_MS, TimeUnit.MILLISECONDS);
                }
                LimeLog.info("Decoder CPU warmup " + (level == 0 ? "paused" : "active") +
                        " requestedLevel=" + requested + " workers=" + count +
                        " workUs=" + level * STEP_US + " restMs=" + REST_MS +
                        " thermal=" + status + " batterySaver=" + saver);
            } catch (RuntimeException e) {
                LimeLog.warning("Decoder CPU warmup disabled: " + e);
                close();
            }
        }

        private void cancelTasks() {
            for (int i = 0; i < tasks.length; i++) {
                if (tasks[i] != null) tasks[i].cancel(true);
                tasks[i] = null;
            }
            applied = -1;
        }

        @Override public synchronized void close() {
            setActive(false);
            pool.shutdownNow();
        }
    }

    private static final class Burst implements Runnable {
        private final long budgetNs;
        // Carry the result across bursts through a volatile store so the JIT keeps the arithmetic.
        private volatile int state = 1;

        Burst(int level) {
            budgetNs = TimeUnit.MICROSECONDS.toNanos(level * STEP_US);
        }

        @Override public void run() {
            long start = System.nanoTime();
            int x = state;
            // Check elapsed wall time between small batches. Preemption consumes the budget too.
            for (int batch = 0; batch < 4096 && !Thread.currentThread().isInterrupted(); batch++) {
                for (int i = 0; i < 64; i++) {
                    x ^= x << 13;
                    x ^= x >>> 17;
                    x ^= x << 5;
                }
                if (System.nanoTime() - start >= budgetNs) break;
            }
            state = x;
        }
    }
}
