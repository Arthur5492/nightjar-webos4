/**
 * The controller studio's local input state. Physical, USB and finger input share the
 * per-controller button and axis maps. No events are injected or sent to a game.
 */
package com.limelight.ui;

import android.content.Context;
import android.util.SparseIntArray;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;

import com.limelight.binding.input.ControllerAxisMap;
import com.limelight.binding.input.ControllerButtonMap;
import com.limelight.binding.input.ControllerTestModel;
import com.limelight.binding.input.GamepadStickCalibration;
import com.limelight.nvstream.jni.NightjarInputJni;

import java.util.HashSet;
import java.util.Set;

final class ControllerStudioInput {
    private final Context context;
    private final SparseIntArray held = new SparseIntArray();
    private ControllerButtonMap buttons = new ControllerButtonMap();
    private ControllerAxisMap axes = new ControllerAxisMap();
    private ControllerTestModel.Layout layout = new ControllerTestModel.Layout();
    private final int[] normalized = new int[6];
    private GamepadStickCalibration calibration = GamepadStickCalibration.IDENTITY;
    private int hat, usb;
    private float x, y, rx, ry, lt, rt;
    private int deviceId = Integer.MIN_VALUE;
    private String key;
    final ControllerAxisMap.Report output = new ControllerAxisMap.Report();
    float stickTravel;

    ControllerStudioInput(Context context) {
        this.context = context;
    }

    void reset() {
        held.clear();
        usb = hat = 0;
        x = y = rx = ry = lt = rt = 0;
    }

    void reload(String deviceKey) {
        held.clear();
        key = deviceKey;
        buttons = key == null ? new ControllerButtonMap() : ControllerButtonMap.load(context, key);
        axes = key == null ? new ControllerAxisMap() : ControllerAxisMap.load(context, key);
    }

    void reload() { reload(key); }

    void select(InputDevice device) {
        if (deviceId == device.getId()) return;
        reset();
        deviceId = device.getId();
        reload(ControllerButtonMap.deviceKey(device.getVendorId(), device.getProductId(), device.getName()));
        calibration = GamepadStickCalibration.load(context, device.getVendorId(), device.getProductId(),
                device.getName(), device.getDescriptor());
        Set<Integer> ranges = new HashSet<>();
        for (InputDevice.MotionRange range : device.getMotionRanges()) {
            if ((range.getSource() & InputDevice.SOURCE_CLASS_JOYSTICK) != 0) ranges.add(range.getAxis());
        }
        layout = ControllerTestModel.layout(ranges, device.getVendorId() == 0x054c &&
                device.hasKeys(KeyEvent.KEYCODE_BUTTON_C)[0]);
    }

    void forget() {
        reset();
        deviceId = Integer.MIN_VALUE;
        reload(null);
        calibration = GamepadStickCalibration.IDENTITY;
    }

    void removed(int id) {
        if (deviceId == id) forget();
    }

    boolean key(KeyEvent event) {
        if ((event.getFlags() & KeyEvent.FLAG_FALLBACK) != 0 || event.getAction() == KeyEvent.ACTION_MULTIPLE) {
            return false;
        }
        InputDevice device = event.getDevice();
        if (device == null || device.isVirtual() ||
                !(device.supportsSource(InputDevice.SOURCE_GAMEPAD) ||
                        device.supportsSource(InputDevice.SOURCE_JOYSTICK))) return false;
        int code = event.getKeyCode();
        int source = ControllerButtonMap.sourceForKey(code, event.getScanCode());
        if (!ControllerButtonMap.isRemappableSource(source) && ControllerTestModel.buttonFlag(code) == 0) return false;
        if (event.getAction() == KeyEvent.ACTION_DOWN) {
            select(device);
            held.put(source, ControllerTestModel.buttonFlag(code, event.getScanCode(), buttons));
        } else if (deviceId == device.getId()) {
            held.delete(source);
        }
        return true;
    }

    boolean move(MotionEvent event) {
        if (!event.isFromSource(InputDevice.SOURCE_JOYSTICK) || event.getActionMasked() != MotionEvent.ACTION_MOVE) {
            return false;
        }
        InputDevice device = event.getDevice();
        if (device == null || device.isVirtual()) return false;
        select(device);
        hat = ControllerTestModel.hatFlags(event.getAxisValue(MotionEvent.AXIS_HAT_X),
                event.getAxisValue(MotionEvent.AXIS_HAT_Y));
        x = event.getAxisValue(MotionEvent.AXIS_X);
        y = event.getAxisValue(MotionEvent.AXIS_Y);
        rx = layout.rightStickX < 0 ? 0 : event.getAxisValue(layout.rightStickX);
        ry = layout.rightStickY < 0 ? 0 : event.getAxisValue(layout.rightStickY);
        lt = layout.leftTrigger < 0 ? 0 : layout.trigger(event.getAxisValue(layout.leftTrigger));
        rt = layout.rightTrigger < 0 ? 0 : layout.trigger(event.getAxisValue(layout.rightTrigger));
        return true;
    }

    void usb(int flags, float lx, float ly, float rightX, float rightY, float left, float right) {
        usb = flags;
        x = lx;
        y = ly;
        rx = rightX;
        ry = rightY;
        lt = left;
        rt = right;
    }

    /** Test touch input is transient. A finger never changes or releases a hardware key. */
    void update(int inner, int outer, int triggerZone, boolean swap, int touched, float tx, float ty) {
        // Touching a stick models its travel. L3/R3 come only from an actual click report.
        boolean stick = touched == KeyEvent.KEYCODE_BUTTON_THUMBL || touched == KeyEvent.KEYCODE_BUTTON_THUMBR;
        int touchButtons = stick ? 0 : ControllerTestModel.buttonFlag(touched);
        int flags = hat | buttons.mapButtonFlags(usb | touchButtons, swap);
        for (int i = 0; i < held.size(); i++) {
            int flag = held.valueAt(i);
            if (swap && buttons.map(held.keyAt(i)) == ControllerButtonMap.UNMAPPED) {
                flag = buttons.mapButtonFlags(flag, true);
            }
            flags |= flag;
        }
        float lx = calibration.normalizeLeftX(x), ly = calibration.normalizeLeftY(y);
        float rightX = calibration.normalizeRightX(rx), rightY = calibration.normalizeRightY(ry);
        if (touched == KeyEvent.KEYCODE_BUTTON_THUMBL) { lx = tx; ly = ty; }
        if (touched == KeyEvent.KEYCODE_BUTTON_THUMBR) { rightX = tx; rightY = ty; }
        float left = touched == KeyEvent.KEYCODE_BUTTON_L2 ? tx : lt;
        float right = touched == KeyEvent.KEYCODE_BUTTON_R2 ? tx : rt;
        if (layout.leftTrigger < 0 && touched != KeyEvent.KEYCODE_BUTTON_L2 &&
                (flags & ControllerTestModel.LT_FLAG) != 0) left = 1;
        if (layout.rightTrigger < 0 && touched != KeyEvent.KEYCODE_BUTTON_R2 &&
                (flags & ControllerTestModel.RT_FLAG) != 0) right = 1;
        flags &= ~(ControllerTestModel.LT_FLAG | ControllerTestModel.RT_FLAG);
        float lm = (float) Math.hypot(lx, ly), rm = (float) Math.hypot(rightX, rightY);
        stickTravel = Math.min(1f, Math.max(lm, rm));
        // Use the same signed Y and radial deadzone calculations as a streamed controller report.
        NightjarInputJni.normalizeUsbAxes(lx, ly, rightX, rightY, left, right, inner / 100f,
                inner / 100f, outer / 100f, triggerZone / 100f, normalized);
        axes.apply(flags, (byte) normalized[4], (byte) normalized[5], (short) normalized[0],
                (short) normalized[1], (short) normalized[2], (short) normalized[3], output);
        output.buttons |= ControllerTestModel.triggerFlags((output.lt & 255) / 255f, (output.rt & 255) / 255f);
    }
}
