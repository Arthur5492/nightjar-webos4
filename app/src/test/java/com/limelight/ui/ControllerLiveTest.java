/**
 * Live settings preview, per-device mappings and navigation isolation in the physical controller tester.
 */
package com.limelight.ui;

import android.app.Application;
import android.content.Context;
import android.content.SharedPreferences;
import android.preference.PreferenceManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.hardware.input.InputManager;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;

import com.limelight.R;
import com.limelight.binding.input.ControllerAxisMap;
import com.limelight.binding.input.ControllerButtonMap;
import com.limelight.nvstream.input.ControllerPacket;
import com.limelight.preferences.ControllerMappingActivity;
import com.limelight.preferences.ControllerTestActivity;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.RuntimeEnvironment;
import org.robolectric.android.controller.ActivityController;
import org.robolectric.annotation.Config;
import org.robolectric.annotation.GraphicsMode;
import org.robolectric.shadows.ShadowInputDevice;
import org.robolectric.util.ReflectionHelpers;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.ArrayList;

import static org.junit.Assert.*;
import static org.robolectric.Shadows.shadowOf;

@RunWith(RobolectricTestRunner.class)
@Config(sdk = 34, application = Application.class, qualifiers = "w360dp-h800dp-port-night-xhdpi",
        shadows = com.limelight.PcViewLifecycleTest.NoNativeMoonBridge.class,
        instrumentedPackages = "com.limelight.nvstream.jni")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
public class ControllerLiveTest {
    private int pad;

    private void connect(Context context) {
        InputDevice device = ShadowInputDevice.makeInputDeviceNamed("Studio gamepad");
        ReflectionHelpers.setField(device, "mId", 7);
        ReflectionHelpers.setField(device, "mIsExternal", true);
        ReflectionHelpers.setField(device, "mVendorId", 0x045e);
        ReflectionHelpers.setField(device, "mProductId", 0xb13);
        ReflectionHelpers.setField(device, "mDescriptor", "studio-controller");
        ReflectionHelpers.setField(device, "mSources", InputDevice.SOURCE_GAMEPAD | InputDevice.SOURCE_JOYSTICK);
        ReflectionHelpers.setField(device, "mMotionRanges", new ArrayList<InputDevice.MotionRange>());
        InputManager manager = (InputManager) context.getSystemService(Context.INPUT_SERVICE);
        shadowOf(manager).addInputDevice(device);
        pad = device.getId();
        assertNotNull(InputDevice.getDevice(pad));
        assertFalse(device.isVirtual());
        assertTrue(device.supportsSource(InputDevice.SOURCE_GAMEPAD));
    }

    private KeyEvent key(int code, boolean down) {
        KeyEvent event = new KeyEvent(1, 2, down ? KeyEvent.ACTION_DOWN : KeyEvent.ACTION_UP, code,
                0, 0, pad, 0, 0, InputDevice.SOURCE_GAMEPAD);
        shadowOf(event).setDevice(InputDevice.getDevice(pad));
        return event;
    }

    @Test public void keysSharingOneMappingStayLitUntilBothAreUp() {
        Context context = RuntimeEnvironment.getApplication();
        connect(context);
        String model = ControllerButtonMap.deviceKey(0x045e, 0xb13, null);
        ControllerButtonMap map = new ControllerButtonMap();
        map.put(KeyEvent.KEYCODE_BUTTON_X, KeyEvent.KEYCODE_BUTTON_A);
        map.put(KeyEvent.KEYCODE_BUTTON_B, KeyEvent.KEYCODE_BUTTON_A);
        map.save(context, model);
        ControllerStudioInput input = new ControllerStudioInput(context);
        assertTrue(input.key(key(KeyEvent.KEYCODE_BUTTON_X, true)));
        assertTrue(input.key(key(KeyEvent.KEYCODE_BUTTON_B, true)));
        assertTrue(input.key(key(KeyEvent.KEYCODE_BUTTON_X, false)));
        input.update(7, 0, 2, true, 0, 0, 0);
        assertEquals("a mapped target is never swapped again", ControllerPacket.A_FLAG, input.output.buttons);
        input.key(key(KeyEvent.KEYCODE_BUTTON_B, false));
        input.update(7, 0, 2, true, 0, 0, 0);
        assertEquals(0, input.output.buttons);
        assertFalse(input.key(new KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_A)));
    }

    @Test public void usbAxesAndButtonsReflectRemapsAndDeadZonesImmediately() {
        Context context = RuntimeEnvironment.getApplication();
        String key = ControllerButtonMap.deviceKey(0x1234, 77, null);
        ControllerStudioInput input = new ControllerStudioInput(context);
        input.reload(key);
        input.usb(ControllerPacket.UP_FLAG, .8f, 0f, 0, 0, .6f, .02f);
        input.update(7, 20, 3, false, 0, 0, 0);
        assertEquals(32766, input.output.lx);
        assertEquals(153, input.output.lt & 255);
        assertEquals(0, input.output.rt);
        ControllerAxisMap axes = new ControllerAxisMap();
        axes.setAxis(ControllerAxisMap.LX, ControllerAxisMap.LX, true);
        axes.setAxis(ControllerAxisMap.RT, ControllerAxisMap.LT, false);
        axes.setDpad(0, ControllerPacket.B_FLAG);
        axes.save(context, key);
        input.reload();
        input.update(7, 20, 3, false, 0, 0, 0);
        assertEquals(-32766, input.output.lx);
        assertEquals(153, input.output.rt & 255);
        assertEquals(ControllerPacket.B_FLAG, input.output.buttons & (ControllerPacket.UP_FLAG | ControllerPacket.B_FLAG));
        input.reset();
        input.update(7, 20, 3, false, KeyEvent.KEYCODE_BUTTON_THUMBR, .03f, .04f);
        assertEquals(0, input.output.rx);
        assertEquals(0, input.output.ry);
    }

    @Config(sdk = 29)
    @Test public void testModeKeepsAAndDirectionsLocalAndBackRestoresNavigation() throws Exception {
        connect(RuntimeEnvironment.getApplication());
        try (ActivityController<ControllerTestActivity> screen =
                     Robolectric.buildActivity(ControllerTestActivity.class).setup()) {
            ControllerTestActivity activity = screen.get();
            ControllerStudioCardView card = activity.findViewById(R.id.controller_live_card);
            android.widget.Button toggle = activity.findViewById(R.id.controller_live_toggle);
            toggle.requestFocusFromTouch();
            toggle.performClick();
            assertTrue(activity.dispatchKeyEvent(key(KeyEvent.KEYCODE_BUTTON_A, true)));
            assertTrue(card.getContentDescription().toString().contains(activity.getString(R.string.controller_test_pressed, "A")));
            previewPage(activity, "controller-test-page.png");
            assertTrue(activity.dispatchKeyEvent(key(KeyEvent.KEYCODE_BUTTON_A, false)));
            assertTrue(activity.dispatchKeyEvent(key(KeyEvent.KEYCODE_DPAD_DOWN, true)));
            assertTrue(activity.dispatchKeyEvent(key(KeyEvent.KEYCODE_DPAD_DOWN, false)));
            assertEquals(activity.getString(R.string.controller_live_end), toggle.getText().toString());
            assertTrue(toggle.hasFocus());
            activity.dispatchKeyEvent(new KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_BACK));
            assertFalse(activity.isFinishing());
            assertEquals(activity.getString(R.string.controller_live_start), toggle.getText().toString());
        }
    }

    @Test public void deadZoneDraftUpdatesHeldInputAndCancelRestoresAllThreeValues() throws Exception {
        try (ActivityController<ControllerTestActivity> screen =
                     Robolectric.buildActivity(ControllerTestActivity.class).setup()) {
            ControllerTestActivity activity = screen.get();
            SharedPreferences prefs = PreferenceManager.getDefaultSharedPreferences(activity);
            ControllerStudioCardView card = activity.findViewById(R.id.controller_live_card);
            ControllerStudioInput input = ReflectionHelpers.getField(card, "input");
            card.showUsb(ControllerPacket.X_FLAG, .075f, 0f, 0, 0, .025f, 0);
            assertTrue(input.output.lx > 0);
            assertTrue((input.output.lt & 255) > 0);
            activity.findViewById(R.id.controller_live_tune).performClick();
            assertFalse(activity.findViewById(R.id.controller_live_save).isEnabled());
            nudge(activity, R.id.controller_live_inner, KeyEvent.KEYCODE_DPAD_RIGHT);
            nudge(activity, R.id.controller_live_outer, KeyEvent.KEYCODE_DPAD_RIGHT);
            nudge(activity, R.id.controller_live_trigger, KeyEvent.KEYCODE_DPAD_RIGHT);
            assertEquals(0, input.output.lx);
            assertEquals(0, input.output.lt);
            assertEquals(ControllerPacket.X_FLAG, input.output.buttons);
            assertTrue(activity.findViewById(R.id.controller_live_save).isEnabled());
            previewPage(activity, "controller-tuning.png");
            activity.findViewById(R.id.controller_live_cancel).performClick();
            assertTrue(input.output.lx > 0);
            assertTrue((input.output.lt & 255) > 0);
            assertEquals(7, card.stickDeadzonePercent());
            assertEquals(0, card.stickOuterDeadzonePercent());
            assertEquals(2, card.triggerDeadzonePercent());
            assertFalse(prefs.contains(ControllerStudioCardView.PREF_STICK_DZ));
            assertFalse(prefs.contains(ControllerStudioCardView.PREF_STICK_OUTER_DZ));
            assertFalse(prefs.contains(ControllerStudioCardView.PREF_TRIGGER_DZ));
        }
    }

    @Test public void tuningWritesChangedPreferencesOnlyWhenSavedAndSurvivesReopening() throws Exception {
        try (ActivityController<ControllerTestActivity> screen =
                     Robolectric.buildActivity(ControllerTestActivity.class).setup()) {
            ControllerTestActivity activity = screen.get();
            SharedPreferences prefs = PreferenceManager.getDefaultSharedPreferences(activity);
            activity.findViewById(R.id.controller_live_tune).performClick();
            nudge(activity, R.id.controller_live_inner, KeyEvent.KEYCODE_DPAD_LEFT);
            nudge(activity, R.id.controller_live_outer, KeyEvent.KEYCODE_DPAD_RIGHT);
            assertFalse(prefs.contains(ControllerStudioCardView.PREF_STICK_DZ));
            activity.findViewById(R.id.controller_live_save).performClick();
            assertEquals(6, prefs.getInt(ControllerStudioCardView.PREF_STICK_DZ, 0));
            assertEquals(1, prefs.getInt(ControllerStudioCardView.PREF_STICK_OUTER_DZ, 0));
            assertFalse(prefs.contains(ControllerStudioCardView.PREF_TRIGGER_DZ));
            ControllerStudioCardView reopened = new ControllerStudioCardView(activity);
            assertEquals(6, reopened.stickDeadzonePercent());
            assertEquals(1, reopened.stickOuterDeadzonePercent());
            assertEquals(2, reopened.triggerDeadzonePercent());
            activity.findViewById(R.id.controller_live_tune).performClick();
            nudge(activity, R.id.controller_live_trigger, KeyEvent.KEYCODE_DPAD_LEFT);
            activity.getOnBackPressedDispatcher().onBackPressed();
            assertEquals(View.GONE, activity.findViewById(R.id.controller_live_tuning).getVisibility());
            assertFalse(activity.isFinishing());
            assertFalse(prefs.contains(ControllerStudioCardView.PREF_TRIGGER_DZ));
        }
    }

    private static void nudge(ControllerTestActivity activity, int id, int direction) {
        StepSlider slider = activity.findViewById(id);
        assertTrue(slider.onKeyDown(direction, new KeyEvent(KeyEvent.ACTION_DOWN, direction)));
    }

    @Test public void dragPreviewsTravelAndTapRemapsAStickClickForTheSelectedController() throws Exception {
        connect(RuntimeEnvironment.getApplication());
        try (ActivityController<ControllerMappingActivity> screen =
                     Robolectric.buildActivity(ControllerMappingActivity.class).setup()) {
            ControllerMappingActivity activity = screen.get();
            ControllerStudioCardView card = ReflectionHelpers.getField(activity, "studio");
            ControllerStudioInput input = ReflectionHelpers.getField(card, "input");
            previewPage(activity, "controller-mapping.png");
            float scale = ReflectionHelpers.getField(card, "diagramScale");
            float x = ((float) ReflectionHelpers.getField(card, "diagramLeft")) + 61 * scale;
            float y = ((float) ReflectionHelpers.getField(card, "diagramTop")) + 79 * scale;
            assertTrue(scale > 0);
            touch(card, MotionEvent.ACTION_DOWN, x, y);
            touch(card, MotionEvent.ACTION_MOVE, x + 21 * scale, y);
            assertTrue(input.output.lx > 29000);
            assertEquals(0, input.output.buttons);
            card.observe(key(KeyEvent.KEYCODE_BUTTON_THUMBL, true));
            assertEquals(ControllerPacket.LS_CLK_FLAG, input.output.buttons);
            touch(card, MotionEvent.ACTION_UP, x + 21 * scale, y);
            assertEquals(0, input.output.lx);
            assertEquals(ControllerPacket.LS_CLK_FLAG, input.output.buttons);
            card.observe(key(KeyEvent.KEYCODE_BUTTON_THUMBL, false));
            assertEquals(0, input.output.buttons);
            assertNull(org.robolectric.shadows.ShadowDialog.getLatestDialog());
            touch(card, MotionEvent.ACTION_DOWN, x, y);
            touch(card, MotionEvent.ACTION_UP, x, y);
            androidx.appcompat.app.AlertDialog dialog =
                    (androidx.appcompat.app.AlertDialog) org.robolectric.shadows.ShadowDialog.getLatestDialog();
            assertTrue(dialog.isShowing());
            android.widget.ListView choices = dialog.getListView();
            assertEquals("A", choices.getItemAtPosition(1));
            choices.performItemClick(choices.getChildAt(1), 1, 1);
            shadowOf(android.os.Looper.getMainLooper()).idle();
            String model = ControllerButtonMap.deviceKey(0x045e, 0xb13, null);
            assertEquals(KeyEvent.KEYCODE_BUTTON_A,
                    ControllerButtonMap.load(activity, model).map(KeyEvent.KEYCODE_BUTTON_THUMBL));
            card.observe(key(KeyEvent.KEYCODE_BUTTON_THUMBL, true));
            assertEquals(ControllerPacket.A_FLAG, input.output.buttons);
        }
    }

    @Test public void touchPreviewWithoutHardwareHasLiveButtonsAndAlwaysReleasesOnCancel() throws Exception {
        Context context = RuntimeEnvironment.getApplication();
        context.setTheme(R.style.AppTheme);
        ControllerStudioCardView card = new ControllerStudioCardView(context);
        for (int dp : new int[] {320, 720}) {
            int width = Math.round(dp * context.getResources().getDisplayMetrics().density);
            card.measure(View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED));
            card.layout(0, 0, width, card.getMeasuredHeight());
            Bitmap bitmap = Bitmap.createBitmap(width, card.getHeight(), Bitmap.Config.ARGB_8888);
            try {
                Canvas canvas = new Canvas(bitmap);
                card.draw(canvas);
                preview(bitmap, "controller-" + dp + ".png");
                float scale = ReflectionHelpers.getField(card, "diagramScale");
                float left = ReflectionHelpers.getField(card, "diagramLeft");
                float top = ReflectionHelpers.getField(card, "diagramTop");
                touch(card, MotionEvent.ACTION_DOWN, left + 241 * scale, top + 100 * scale);
                assertTrue(card.getContentDescription().toString().contains(context.getString(R.string.controller_test_pressed, "A")));
                touch(card, MotionEvent.ACTION_CANCEL, 0, 0);
                assertTrue(card.getContentDescription().toString().contains(context.getString(R.string.controller_live_try)));
                ControllerStudioInput input = ReflectionHelpers.getField(card, "input");
                touch(card, MotionEvent.ACTION_DOWN, left + 193 * scale, top + 113 * scale);
                touch(card, MotionEvent.ACTION_MOVE, left + 193 * scale, top + 133 * scale);
                assertTrue(input.output.ry < -27000);
                assertEquals(0, input.output.buttons);
                touch(card, MotionEvent.ACTION_UP, left + 193 * scale, top + 133 * scale);
                assertEquals(0, input.output.ry);
                touch(card, MotionEvent.ACTION_DOWN, left + 49 * scale, top + 14 * scale);
                touch(card, MotionEvent.ACTION_MOVE, left + 126 * scale, top + 14 * scale);
                assertEquals(255, input.output.lt & 255);
                touch(card, MotionEvent.ACTION_CANCEL, 0, 0);
                assertEquals(0, input.output.lt);
                card.showUsb(ControllerPacket.A_FLAG | ControllerPacket.UP_FLAG | ControllerPacket.LB_FLAG,
                        .68f, .43f, -.55f, -.78f, .4f, .85f);
                bitmap.eraseColor(android.graphics.Color.TRANSPARENT);
                card.draw(canvas);
                preview(bitmap, "controller-live-" + dp + ".png");
                card.clearInput();
            } finally {
                bitmap.recycle();
            }
        }
    }

    private static void touch(View view, int action, float x, float y) {
        MotionEvent event = MotionEvent.obtain(1, 2, action, x, y, 0);
        try {
            assertTrue(view.dispatchTouchEvent(event));
        } finally {
            event.recycle();
        }
    }

    private static void previewPage(android.app.Activity activity, String name) throws IOException {
        View root = activity.getWindow().getDecorView();
        root.measure(View.MeasureSpec.makeMeasureSpec(720, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(1600, View.MeasureSpec.EXACTLY));
        root.layout(0, 0, 720, 1600);
        Bitmap bitmap = Bitmap.createBitmap(720, 1600, Bitmap.Config.ARGB_8888);
        try {
            root.draw(new Canvas(bitmap));
            preview(bitmap, name);
        } finally {
            bitmap.recycle();
        }
    }

    private static void preview(Bitmap bitmap, String name) throws IOException {
        String directory = System.getenv("NIGHTJAR_PREVIEW_OUTPUT");
        if (directory == null || directory.isEmpty()) return;
        File output = new File(directory);
        assertTrue(output.isDirectory() || output.mkdirs());
        try (FileOutputStream stream = new FileOutputStream(new File(output, name))) {
            assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream));
        }
    }
}
