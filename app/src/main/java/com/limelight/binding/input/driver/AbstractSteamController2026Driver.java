/**
 * Shared input/battery report decoding, trackpad touch state machine, IMU cadence tracking, and
 * cached firmware attribute packet handling for the physical Steam Controller (2026) over both
 * USB/wireless puck ({@link SteamController2026Driver}) and Bluetooth LE
 * ({@link SteamControllerBleDriver}).
 */
package com.limelight.binding.input.driver;

import com.limelight.nvstream.jni.MoonBridge;

abstract class AbstractSteamController2026Driver extends AbstractController {
    protected volatile byte[] cachedAttributes;
    protected volatile long accelIntervalNs;
    protected volatile long gyroIntervalNs;
    protected volatile long lastAccelNs;
    protected volatile long lastGyroNs;
    protected volatile boolean imuActive;
    protected volatile boolean steamHapticActive;

    private final Object touchLock = new Object();
    private boolean touchesSuppressed;
    private final boolean[] padActive = new boolean[2];
    private final float[] lastPadX = new float[2];
    private final float[] lastPadY = new float[2];
    private final float[] lastPadP = new float[2];
    private final float[] pendingPadX = new float[2];
    private final float[] pendingPadY = new float[2];
    private final float[] pendingPadP = new float[2];
    private byte lastBatteryState = MoonBridge.LI_BATTERY_STATE_UNKNOWN;
    private byte lastBatteryPercent = MoonBridge.LI_BATTERY_PERCENTAGE_UNKNOWN;

    protected AbstractSteamController2026Driver(int deviceId, UsbDriverListener listener,
                                                int vendorId, int productId, String deviceName,
                                                short capabilities) {
        super(deviceId, listener, vendorId, productId, deviceName);
        this.type = MoonBridge.LI_CTYPE_STEAM;
        this.capabilities = capabilities;
        this.supportedButtonFlags = SteamController2026Driver.SUPPORTED_BUTTONS;
    }

    /**
     * Returns the cached 84-byte {@code 0x5500_0008} attributes packet without blocking I/O,
     * or {@code null} if hardware probing yielded no valid fields ({@code valid_mask == 0}).
     */
    @Override
    public byte[] readSteamAttributesPacket(byte controllerNumber) {
        byte[] attrs = cachedAttributes;
        if (!SteamController2026Driver.hasValidAttributes(attrs)) {
            return null;
        }
        byte[] copy = attrs.clone();
        copy[8] = controllerNumber;
        return copy;
    }

    @Override
    public boolean supportsNativeSteamHaptic() {
        return true;
    }

    @Override
    public void rumbleTriggers(short leftTrigger, short rightTrigger) {
        // SC26 has no separate trigger motors.
    }

    /**
     * Updates the accel or gyro sampling interval and returns the new {@code imuActive} state when
     * hardware IMU enablement must flip, or {@code null} if unchanged / unsupported motion type.
     */
    protected final Boolean updateMotionState(byte motionType, int rateHz) {
        long intervalNs = rateHz > 0 ? 1_000_000_000L / rateHz : 0L;
        if (motionType == MoonBridge.LI_MOTION_TYPE_ACCEL) {
            accelIntervalNs = intervalNs;
            lastAccelNs = 0L;
        } else if (motionType == MoonBridge.LI_MOTION_TYPE_GYRO) {
            gyroIntervalNs = intervalNs;
            lastGyroNs = 0L;
        } else {
            return null;
        }
        boolean wantImu = accelIntervalNs != 0L || gyroIntervalNs != 0L;
        if (wantImu == imuActive) {
            return null;
        }
        imuActive = wantImu;
        return wantImu;
    }

    static long advanceMotionTimestamp(long lastNs, long nowNs, long intervalNs) {
        if (lastNs == 0L || nowNs - lastNs >= intervalNs * 2L) {
            return nowNs;
        }
        return lastNs + intervalNs;
    }

    /**
     * Decodes a wired ({@code 0x42}, {@code offset = 1}), wireless ({@code 0x45}), or timestamped
     * ({@code 0x47}) SC26 state report starting at {@code offset} (1 when prefixed by HID report
     * ID over USB, 0 for ID-less BLE GATT payloads).
     */
    protected final void handleInputPayload(byte[] data, int offset, boolean timestamped, long nowNs) {
        int padShift = timestamped ? 2 : 0;
        int rawButtons = SteamController2026Driver.readLeInt(data, offset + 1);
        buttonFlags = SteamController2026Driver.decodeButtons(rawButtons);
        leftTrigger = SteamController2026Driver.triggerToFloat(SteamController2026Driver.readLeShort(data, offset + 5));
        rightTrigger = SteamController2026Driver.triggerToFloat(SteamController2026Driver.readLeShort(data, offset + 7));
        leftStickX = SteamController2026Driver.stickToFloat(SteamController2026Driver.readLeShort(data, offset + 9));
        // Android UsbDriverListener uses downward-positive Y (negated back to upward-positive by normalizeUsbAxes).
        leftStickY = -SteamController2026Driver.stickToFloat(SteamController2026Driver.readLeShort(data, offset + 11));
        rightStickX = SteamController2026Driver.stickToFloat(SteamController2026Driver.readLeShort(data, offset + 13));
        rightStickY = -SteamController2026Driver.stickToFloat(SteamController2026Driver.readLeShort(data, offset + 15));

        // Emit trackpad MOVE/UP before reportInput() so simultaneous stick/button updates
        // never emit a stale-coordinate HID report ~50 us before the new touch sample or
        // release (nightjar#395). Keep DOWN after reportInput() so slot assignment and
        // initial controller state always precede the first contact.
        byte ev0 = prepareTrackpad((byte) 0, (rawButtons & SteamController2026Driver.SC26_BTN_LEFT_PAD_TOUCH) != 0,
                SteamController2026Driver.readLeShort(data, offset + 17 + padShift),
                SteamController2026Driver.readLeShort(data, offset + 19 + padShift),
                SteamController2026Driver.readLeU16(data, offset + 21 + padShift));
        float x0 = pendingPadX[0];
        float y0 = pendingPadY[0];
        float p0 = pendingPadP[0];
        byte ev1 = prepareTrackpad((byte) 1, (rawButtons & SteamController2026Driver.SC26_BTN_RIGHT_PAD_TOUCH) != 0,
                SteamController2026Driver.readLeShort(data, offset + 23 + padShift),
                SteamController2026Driver.readLeShort(data, offset + 25 + padShift),
                SteamController2026Driver.readLeU16(data, offset + 27 + padShift));
        float x1 = pendingPadX[1];
        float y1 = pendingPadY[1];
        float p1 = pendingPadP[1];

        if (ev0 != 0 && ev0 != MoonBridge.LI_TOUCH_EVENT_DOWN) {
            listener.reportControllerTouch(getControllerId(), ev0, (byte) 0, 0, x0, y0, p0);
        }
        if (ev1 != 0 && ev1 != MoonBridge.LI_TOUCH_EVENT_DOWN) {
            listener.reportControllerTouch(getControllerId(), ev1, (byte) 1, 1, x1, y1, p1);
        }
        reportInput();
        if (ev0 == MoonBridge.LI_TOUCH_EVENT_DOWN) {
            listener.reportControllerTouch(getControllerId(), ev0, (byte) 0, 0, x0, y0, p0);
        }
        if (ev1 == MoonBridge.LI_TOUCH_EVENT_DOWN) {
            listener.reportControllerTouch(getControllerId(), ev1, (byte) 1, 1, x1, y1, p1);
        }

        long aInt = accelIntervalNs;
        if (aInt != 0L && (lastAccelNs == 0L || nowNs - lastAccelNs >= aInt)) {
            float ax = SteamController2026Driver.readLeShort(data, offset + 33) * SteamController2026Driver.ACCEL_SCALE;
            float ay = SteamController2026Driver.readLeShort(data, offset + 35) * SteamController2026Driver.ACCEL_SCALE;
            float az = SteamController2026Driver.readLeShort(data, offset + 37) * SteamController2026Driver.ACCEL_SCALE;
            listener.reportControllerMotion(getControllerId(), MoonBridge.LI_MOTION_TYPE_ACCEL, ax, az, -ay);
            lastAccelNs = advanceMotionTimestamp(lastAccelNs, nowNs, aInt);
        }
        long gInt = gyroIntervalNs;
        if (gInt != 0L && (lastGyroNs == 0L || nowNs - lastGyroNs >= gInt)) {
            float gx = SteamController2026Driver.readLeShort(data, offset + 39) * SteamController2026Driver.GYRO_SCALE;
            float gy = SteamController2026Driver.readLeShort(data, offset + 41) * SteamController2026Driver.GYRO_SCALE;
            float gz = SteamController2026Driver.readLeShort(data, offset + 43) * SteamController2026Driver.GYRO_SCALE;
            listener.reportControllerMotion(getControllerId(), MoonBridge.LI_MOTION_TYPE_GYRO, gx, gz, -gy);
            lastGyroNs = advanceMotionTimestamp(lastGyroNs, nowNs, gInt);
        }
    }

    /** Decodes a battery payload ({@code [chargeState, percent, ...]}) starting at {@code offset}. */
    protected final void handleBatteryPayload(byte[] data, int offset) {
        byte state = SteamController2026Driver.decodeBatteryState(data[offset] & 0xFF);
        byte pct = (byte) Math.min(100, data[offset + 1] & 0xFF);
        if (state != lastBatteryState || pct != lastBatteryPercent) {
            lastBatteryState = state;
            lastBatteryPercent = pct;
            listener.reportControllerBattery(getControllerId(), state, pct);
        }
    }

    protected final byte prepareTrackpad(byte pad, boolean touched, short rawX, short rawY, int rawPressure) {
        int idx = pad & 1;
        final byte event;
        final float x;
        final float y;
        final float p;
        synchronized (touchLock) {
            if (touchesSuppressed) {
                return 0;
            }
            if (touched) {
                x = SteamController2026Driver.clampUnit((rawX + 32768) / 65535.0f);
                y = SteamController2026Driver.clampUnit((32768 - rawY) / 65535.0f);
                p = SteamController2026Driver.clampUnit(Math.min(65535, rawPressure << 1) / 65535.0f);
                if (!padActive[idx]) {
                    padActive[idx] = true;
                    event = MoonBridge.LI_TOUCH_EVENT_DOWN;
                } else if (lastPadX[idx] != x || lastPadY[idx] != y || lastPadP[idx] != p) {
                    event = MoonBridge.LI_TOUCH_EVENT_MOVE;
                } else {
                    return 0;
                }
                lastPadX[idx] = x;
                lastPadY[idx] = y;
                lastPadP[idx] = p;
            } else if (padActive[idx]) {
                padActive[idx] = false;
                lastPadP[idx] = 0.0f;
                event = MoonBridge.LI_TOUCH_EVENT_UP;
                x = lastPadX[idx];
                y = lastPadY[idx];
                p = 0.0f;
            } else {
                return 0;
            }
        }
        pendingPadX[idx] = x;
        pendingPadY[idx] = y;
        pendingPadP[idx] = p;
        return event;
    }

    protected final void stepTrackpad(byte pad, boolean touched, short rawX, short rawY, int rawPressure) {
        byte event = prepareTrackpad(pad, touched, rawX, rawY, rawPressure);
        if (event == 0) {
            return;
        }
        int idx = pad & 1;
        listener.reportControllerTouch(
                getControllerId(), event, pad, idx, pendingPadX[idx], pendingPadY[idx], pendingPadP[idx]);
    }

    protected final void releaseTouches() {
        for (int idx = 0; idx < 2; idx++) {
            final boolean wasActive;
            final float x;
            final float y;
            synchronized (touchLock) {
                if (idx == 0) {
                    touchesSuppressed = true;
                }
                wasActive = padActive[idx];
                if (wasActive) {
                    padActive[idx] = false;
                    lastPadP[idx] = 0.0f;
                    x = lastPadX[idx];
                    y = lastPadY[idx];
                } else {
                    x = 0.0f;
                    y = 0.0f;
                }
            }
            if (wasActive) {
                listener.reportControllerTouch(
                        getControllerId(), MoonBridge.LI_TOUCH_EVENT_UP, (byte) idx, idx, x, y, 0.0f);
            }
        }
    }

    protected final void forgetTouches() {
        synchronized (touchLock) {
            touchesSuppressed = false;
            padActive[0] = false;
            padActive[1] = false;
        }
    }

    protected final void resetBatteryState() {
        lastBatteryState = MoonBridge.LI_BATTERY_STATE_UNKNOWN;
        lastBatteryPercent = MoonBridge.LI_BATTERY_PERCENTAGE_UNKNOWN;
    }
}
