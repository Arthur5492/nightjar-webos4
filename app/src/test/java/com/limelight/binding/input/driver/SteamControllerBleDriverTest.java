/**
 * Unit tests for {@link SteamControllerBleDriver} and {@link SteamControllerBleManager}:
 * Valve GATT UUID mapping, ID-less {@code 0x45}/{@code 0x47} state and {@code 0x43} battery
 * decoding, {@code 0x5500_0008} BLE attributes assembly, {@code 0x5504} ID-less output framing,
 * {@code 0x5505} reserved-setting filtering, and lizard-mode name matching.
 */
package com.limelight.binding.input.driver;

import android.app.Application;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothGatt;
import android.bluetooth.BluetoothGattCharacteristic;
import android.bluetooth.BluetoothGattDescriptor;
import android.bluetooth.BluetoothGattService;
import android.bluetooth.BluetoothProfile;
import android.os.Handler;

import com.limelight.nvstream.input.ControllerPacket;
import com.limelight.nvstream.jni.MoonBridge;

import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.Shadows;
import org.robolectric.annotation.Config;
import org.robolectric.annotation.Implementation;
import org.robolectric.annotation.Implements;
import org.robolectric.shadow.api.Shadow;
import org.robolectric.shadows.ShadowSystemClock;
import org.robolectric.util.ReflectionHelpers;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

@RunWith(RobolectricTestRunner.class)
@Config(sdk = 33, application = Application.class,
        shadows = {SteamControllerBleDriverTest.FakeBluetoothGatt.class})
public class SteamControllerBleDriverTest {

    @Implements(BluetoothGatt.class)
    public static class FakeBluetoothGatt {
        static final List<byte[]> writtenValues = new CopyOnWriteArrayList<>();
        static final List<UUID> writtenUuids = new CopyOnWriteArrayList<>();
        static final List<Integer> writtenTypes = new CopyOnWriteArrayList<>();
        static final List<UUID> readUuids = new CopyOnWriteArrayList<>();
        static final List<UUID> descriptorWriteCharUuids = new CopyOnWriteArrayList<>();
        static final List<byte[]> descriptorWriteValues = new CopyOnWriteArrayList<>();
        static final List<Thread> descriptorWriteThreads = new CopyOnWriteArrayList<>();
        static final List<Thread> writeThreads = new CopyOnWriteArrayList<>();
        static final List<String> notificationChanges = new CopyOnWriteArrayList<>();
        static volatile BluetoothGattService serviceToReturn;
        static volatile UUID rejectDescriptorWriteCharUuid;
        static final AtomicInteger disconnects = new AtomicInteger();
        static final AtomicInteger closes = new AtomicInteger();
        static volatile long disconnectDelayMs;

        static void reset() {
            writtenValues.clear();
            writtenUuids.clear();
            writtenTypes.clear();
            readUuids.clear();
            descriptorWriteCharUuids.clear();
            descriptorWriteValues.clear();
            descriptorWriteThreads.clear();
            writeThreads.clear();
            notificationChanges.clear();
            serviceToReturn = null;
            rejectDescriptorWriteCharUuid = null;
            disconnects.set(0);
            closes.set(0);
            disconnectDelayMs = 0L;
        }

        @Implementation
        protected BluetoothGattService getService(UUID uuid) {
            BluetoothGattService s = serviceToReturn;
            return (s != null && s.getUuid().equals(uuid)) ? s : null;
        }

        @Implementation
        protected boolean setCharacteristicNotification(BluetoothGattCharacteristic characteristic, boolean enable) {
            notificationChanges.add(characteristic.getUuid() + ":" + enable);
            return true;
        }

        @Implementation
        @SuppressWarnings("deprecation")
        protected boolean writeDescriptor(BluetoothGattDescriptor descriptor) {
            byte[] val = descriptor.getValue();
            UUID charUuid = descriptor.getCharacteristic().getUuid();
            descriptorWriteCharUuids.add(charUuid);
            descriptorWriteValues.add(val == null ? new byte[0] : val.clone());
            descriptorWriteThreads.add(Thread.currentThread());
            UUID reject = rejectDescriptorWriteCharUuid;
            return reject == null || !reject.equals(charUuid);
        }

        @Implementation
        @SuppressWarnings("deprecation")
        protected boolean writeCharacteristic(BluetoothGattCharacteristic characteristic) {
            byte[] val = characteristic.getValue();
            writtenUuids.add(characteristic.getUuid());
            writtenTypes.add(characteristic.getWriteType());
            writtenValues.add(val == null ? new byte[0] : val.clone());
            writeThreads.add(Thread.currentThread());
            return true;
        }

        @Implementation
        protected boolean readCharacteristic(BluetoothGattCharacteristic characteristic) {
            readUuids.add(characteristic.getUuid());
            return true;
        }

        @Implementation
        protected void disconnect() {
            disconnects.incrementAndGet();
            long delay = disconnectDelayMs;
            if (delay > 0) {
                try {
                    Thread.sleep(delay);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        }

        @Implementation
        protected void close() {
            closes.incrementAndGet();
        }
    }

    @Before
    public void resetFakeGatt() {
        FakeBluetoothGatt.reset();
    }

    private static final class RecordingListener implements UsbDriverListener {
        int addedCount;
        int reportCount;
        int lastButtons;
        float lastLsX, lastLsY, lastRsX, lastRsY, lastLt, lastRt;
        final List<String> touches = new ArrayList<>();
        final List<String> motions = new ArrayList<>();
        final List<String> batteries = new ArrayList<>();

        @Override
        public void reportControllerState(int controllerId, int buttonFlags,
                                          float leftStickX, float leftStickY,
                                          float rightStickX, float rightStickY,
                                          float leftTrigger, float rightTrigger) {
            reportCount++;
            this.lastButtons = buttonFlags;
            this.lastLsX = leftStickX;
            this.lastLsY = leftStickY;
            this.lastRsX = rightStickX;
            this.lastRsY = rightStickY;
            this.lastLt = leftTrigger;
            this.lastRt = rightTrigger;
        }

        @Override
        public void reportControllerTouch(int controllerId, byte eventType, int pointerId,
                                          float x, float y, float pressure) {
            reportControllerTouch(controllerId, eventType, (byte) 0, pointerId, x, y, pressure);
        }

        @Override
        public void reportControllerTouch(int controllerId, byte eventType, byte touchpad,
                                          int pointerId, float x, float y, float pressure) {
            touches.add(touchpad + ":" + eventType + ":" + Math.round(x * 100) + ":" + Math.round(y * 100));
        }

        @Override
        public void reportControllerMotion(int controllerId, byte motionType, float x, float y, float z) {
            motions.add(motionType + ":" + Math.round(x) + ":" + Math.round(y) + ":" + Math.round(z));
        }

        @Override
        public void reportControllerBattery(int controllerId, byte state, byte percentage) {
            batteries.add(state + ":" + percentage);
        }

        @Override public void deviceRemoved(AbstractController controller) {}
        @Override public void deviceAdded(AbstractController controller) { addedCount++; }
    }

    private static void putLeInt(byte[] buf, int off, int value) {
        buf[off] = (byte) (value & 0xFF);
        buf[off + 1] = (byte) ((value >> 8) & 0xFF);
        buf[off + 2] = (byte) ((value >> 16) & 0xFF);
        buf[off + 3] = (byte) ((value >> 24) & 0xFF);
    }

    private static void putLeShort(byte[] buf, int off, int value) {
        buf[off] = (byte) (value & 0xFF);
        buf[off + 1] = (byte) ((value >> 8) & 0xFF);
    }

    @Test
    public void mapsValveGattUuidsAndOutputReportIndices() {
        assertEquals(SteamControllerBleDriver.FEATURE_SHORT,
                SteamControllerBleDriver.shortUuid(UUID.fromString("100f6c34-1735-4313-b402-38567131e5f3")));
        assertEquals(SteamControllerBleDriver.STATE_45_SHORT,
                SteamControllerBleDriver.shortUuid(UUID.fromString("100f6c7a-1735-4313-b402-38567131e5f3")));
        assertEquals(SteamControllerBleDriver.STATE_47_SHORT,
                SteamControllerBleDriver.shortUuid(UUID.fromString("100f6c7c-1735-4313-b402-38567131e5f3")));
        assertEquals(SteamControllerBleDriver.BATTERY_SHORT,
                SteamControllerBleDriver.shortUuid(UUID.fromString("100f6c78-1735-4313-b402-38567131e5f3")));
        assertEquals(SteamControllerBleDriver.WRITE_SHORT_LOW,
                SteamControllerBleDriver.shortUuid(UUID.fromString("100f6cb5-1735-4313-b402-38567131e5f3")));
        assertEquals(-1L, SteamControllerBleDriver.shortUuid(UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")));
        assertEquals(-1L, SteamControllerBleDriver.shortUuid(null));

        assertEquals(0, SteamControllerBleDriver.outputCharIndex(0x80));
        assertEquals(2, SteamControllerBleDriver.outputCharIndex(0x82));
        assertEquals(5, SteamControllerBleDriver.outputCharIndex(0x85));
        assertEquals(9, SteamControllerBleDriver.outputCharIndex(0x89));
        assertEquals(-1, SteamControllerBleDriver.outputCharIndex(0x7F));
        assertEquals(-1, SteamControllerBleDriver.outputCharIndex(0x8A));

        byte[] hapticCmd = new byte[] {(byte) 0x82, 0x01, 0x02, (byte) 0xFA};
        assertArrayEquals(new byte[] {0x01, 0x02, (byte) 0xFA},
                SteamControllerBleDriver.stripOutputReportId(hapticCmd));
    }

    @Test
    public void recognizesBleProductIdTransportAndControllerInstance() {
        assertTrue(SteamController2026Driver.isSc26Device(
                SteamController2026Driver.VALVE_VENDOR_ID, SteamController2026Driver.PRODUCT_ID_BLE));
        assertEquals(SteamController2026Driver.LI_SCATTR_TRANSPORT_BLE,
                SteamController2026Driver.transportForProductId(SteamController2026Driver.PRODUCT_ID_BLE));

        RecordingListener listener = new RecordingListener();
        SteamControllerBleDriver driver = new SteamControllerBleDriver(0x5C00, listener, null, null, true);
        assertTrue(SteamController2026Driver.isSc26Controller(driver));
        assertEquals(MoonBridge.LI_CTYPE_STEAM, driver.getType());
        assertEquals(SteamController2026Driver.PRODUCT_ID_BLE, driver.getProductId());
    }

    @Test
    public void decodesIdLess0x45AndTimestamped0x47StateAndBatteryPayloads() {
        RecordingListener listener = new RecordingListener();
        SteamControllerBleDriver driver = new SteamControllerBleDriver(0x5C00, listener, null, null, true);
        driver.setMotionEventState(MoonBridge.LI_MOTION_TYPE_ACCEL, (short) 250);
        driver.setMotionEventState(MoonBridge.LI_MOTION_TYPE_GYRO, (short) 250);

        // 45-byte ID-less 0x45 payload.
        byte[] p45 = new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE];
        int bits45 = SteamController2026Driver.SC26_BTN_A
                | SteamController2026Driver.SC26_BTN_LEFT_GRIP_TOUCH
                | SteamController2026Driver.SC26_BTN_LEFT_PAD_TOUCH;
        putLeInt(p45, 1, bits45);
        putLeShort(p45, 5, 32767);   // LT full
        putLeShort(p45, 9, 16384);   // LS X +0.5
        putLeShort(p45, 11, 32767);  // LS Y up -> Android down-positive -1.0
        putLeShort(p45, 17, -16384); // left pad X ~0.25
        putLeShort(p45, 19, 32767);  // left pad Y ~0.0
        putLeShort(p45, 21, 16384);  // left pad pressure ~0.5
        putLeShort(p45, 37, 16384);  // accel Z -> Moonlight +Y ~9.81 m/s^2
        putLeShort(p45, 39, 16384);  // gyro X -> Moonlight +X 1000 dps

        driver.handleStatePayloadAt(p45, false, 10_000_000L);
        assertEquals(ControllerPacket.A_FLAG | SteamController2026Driver.LEFT_GRIP_TOUCH_FLAG, listener.lastButtons);
        assertEquals(1.0f, listener.lastLt, 0.01f);
        assertEquals(0.5f, listener.lastLsX, 0.01f);
        assertEquals(-1.0f, listener.lastLsY, 0.01f);
        assertEquals(1, listener.touches.size());
        assertEquals("0:" + MoonBridge.LI_TOUCH_EVENT_DOWN + ":25:0", listener.touches.get(0));
        assertEquals(2, listener.motions.size());
        assertEquals(MoonBridge.LI_MOTION_TYPE_ACCEL + ":0:10:0", listener.motions.get(0));
        assertEquals(MoonBridge.LI_MOTION_TYPE_GYRO + ":1000:0:0", listener.motions.get(1));

        // 45-byte ID-less 0x47 payload (pads shifted +2 bytes), lifting left pad and touching right pad.
        byte[] p47 = new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE];
        int bits47 = SteamController2026Driver.SC26_BTN_Y | SteamController2026Driver.SC26_BTN_RIGHT_PAD_TOUCH;
        putLeInt(p47, 1, bits47);
        putLeShort(p47, 25, 32767);  // right pad X = 1.0 (offset 23 + 2)
        putLeShort(p47, 27, -32768); // right pad Y = 1.0 (offset 25 + 2)
        putLeShort(p47, 29, 32767);  // right pad pressure = 1.0 (offset 27 + 2)
        driver.handleStatePayloadAt(p47, true, 20_000_000L);
        assertEquals(ControllerPacket.Y_FLAG, listener.lastButtons);
        assertEquals(3, listener.touches.size());
        assertEquals("0:" + MoonBridge.LI_TOUCH_EVENT_UP + ":25:0", listener.touches.get(1));
        assertEquals("1:" + MoonBridge.LI_TOUCH_EVENT_DOWN + ":100:100", listener.touches.get(2));

        // ID-less battery payload deduplicates identical reports.
        driver.handleBatteryPayload(new byte[] {1, 72});
        driver.handleBatteryPayload(new byte[] {1, 72});
        driver.handleBatteryPayload(new byte[] {2, 75});
        assertEquals(2, listener.batteries.size());
        assertEquals(MoonBridge.LI_BATTERY_STATE_DISCHARGING + ":72", listener.batteries.get(0));
        assertEquals(MoonBridge.LI_BATTERY_STATE_CHARGING + ":75", listener.batteries.get(1));
    }

    @Test
    public void buildsBleSteamAttributesPacketFromIdLessFeatureReplies() {
        byte[] attrReply = new byte[12];
        attrReply[0] = SteamController2026Driver.CMD_GET_ATTRIBUTES_VALUES;
        attrReply[1] = 10;
        attrReply[2] = SteamController2026Driver.ATTR_FIRMWARE_BUILD_TIME;
        putLeInt(attrReply, 3, 0x6A4D_85E3);
        attrReply[7] = SteamController2026Driver.ATTR_BOARD_REVISION;
        putLeInt(attrReply, 8, 74);

        byte[] devInfoReply = new byte[44];
        devInfoReply[0] = SteamController2026Driver.CMD_GET_DEVICE_INFO;
        devInfoReply[1] = 41;
        devInfoReply[2] = 0;
        byte[] buildId = "26e1f7ef1955".getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(buildId, 0, devInfoReply, 11, buildId.length);

        byte[] unitReply = new byte[10];
        unitReply[0] = SteamController2026Driver.CMD_GET_STRING_ATTRIBUTE;
        unitReply[1] = 7;
        unitReply[2] = SteamController2026Driver.STRING_ATTR_UNIT_SERIAL;
        byte[] unit = "BLE123".getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(unit, 0, unitReply, 3, unit.length);

        byte[] packet = SteamController2026Driver.buildAttributesPacketFromBleReplies(
                (byte) 1, attrReply, devInfoReply, unitReply, null);
        assertNotNull(packet);
        assertEquals(SteamController2026Driver.STEAM_ATTRIBUTES_BYTES, packet.length);
        assertTrue(SteamController2026Driver.hasValidAttributes(packet));

        ByteBuffer bb = ByteBuffer.wrap(packet).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(SteamController2026Driver.STEAM_ATTRIBUTES_MAGIC, bb.getInt(4));
        assertEquals((byte) 1, packet[8]);
        assertEquals(SteamController2026Driver.LI_SCATTR_TRANSPORT_BLE, packet[9]);
        assertEquals(0x6A4D_85E3, bb.getInt(12));
        assertEquals(74, bb.getInt(20));
        assertEquals("26e1f7ef1955", new String(packet, 36, 12, StandardCharsets.US_ASCII));
        assertEquals("BLE123", new String(packet, 52, 6, StandardCharsets.US_ASCII));
    }

    @Test
    public void filtersReservedBleSettingsAndClassifiesStopCommands() {
        assertTrue(SteamController2026Driver.isHostSettingReserved(SteamController2026Driver.SETTING_LIZARD_MODE));
        assertTrue(SteamController2026Driver.isHostSettingReserved(SteamController2026Driver.SETTING_IMU_MODE));
        assertTrue(SteamController2026Driver.isHostSettingReserved(SteamController2026Driver.SETTING_STEAM_WATCHDOG_ENABLE));
        assertTrue(SteamController2026Driver.isHostSettingReserved(SteamController2026Driver.SETTING_WIRELESS_PACKET_VERSION));
        assertTrue(SteamController2026Driver.isHostSettingReserved(SteamController2026Driver.SETTING_LEFT_TRACKPAD_CLICK_PRESSURE));
        assertTrue(SteamController2026Driver.isHostSettingReserved(SteamController2026Driver.SETTING_RIGHT_TRACKPAD_CLICK_PRESSURE));
        assertFalse(SteamController2026Driver.isHostSettingReserved(45));

        byte[] mixed = new byte[] {
                SteamController2026Driver.SETTING_LIZARD_MODE, 1, 0,
                45, 0x34, 0x12,
                SteamController2026Driver.SETTING_STEAM_WATCHDOG_ENABLE, 1, 0,
        };
        assertArrayEquals(new byte[] {45, 0x34, 0x12},
                SteamController2026Driver.filterBleSettingsTriples(mixed));

        byte[] linkSetup = SteamControllerBleDriver.buildLinkSettingsCommand(true, true);
        assertArrayEquals(new byte[] {
                SteamController2026Driver.CMD_SET_SETTINGS_VALUES, 6,
                SteamController2026Driver.SETTING_LIZARD_MODE, 0, 0,
                SteamController2026Driver.SETTING_IMU_MODE, 0x18, 0,
        }, linkSetup);
        // Active link settings must never clear SETTING_STEAM_WATCHDOG_ENABLE (71).
        for (int off = 2; off + 3 <= linkSetup.length; off += 3) {
            assertFalse("Active link settings must not write SETTING_STEAM_WATCHDOG_ENABLE",
                    linkSetup[off] == SteamController2026Driver.SETTING_STEAM_WATCHDOG_ENABLE);
        }

        byte[] linkRestore = SteamControllerBleDriver.buildLinkSettingsCommand(false, false);
        assertArrayEquals(new byte[] {
                SteamController2026Driver.CMD_SET_SETTINGS_VALUES, 9,
                SteamController2026Driver.SETTING_LIZARD_MODE, 1, 0,
                SteamController2026Driver.SETTING_IMU_MODE, 0, 0,
                SteamController2026Driver.SETTING_STEAM_WATCHDOG_ENABLE, 1, 0,
        }, linkRestore);

        byte[] strQuery = SteamControllerBleDriver.buildStringAttributeQuery(
                SteamController2026Driver.STRING_ATTR_UNIT_SERIAL);
        assertEquals(2 + SteamController2026Driver.STRING_ATTRIBUTE_REQUEST_LENGTH, strQuery.length);
        assertEquals(SteamController2026Driver.CMD_GET_STRING_ATTRIBUTE, strQuery[0]);
        assertEquals((byte) SteamController2026Driver.STRING_ATTRIBUTE_REQUEST_LENGTH, strQuery[1]);
        assertEquals(SteamController2026Driver.STRING_ATTR_UNIT_SERIAL, strQuery[2]);

        assertEquals(0x8000, SteamControllerBleDriver.stopKey(
                SteamController2026Driver.buildRumbleReport((short) 0, (short) 0), true));
        assertEquals(-1, SteamControllerBleDriver.stopKey(
                SteamController2026Driver.buildRumbleReport((short) 0x4000, (short) 0), true));
        assertEquals(0x8201, SteamControllerBleDriver.stopKey(new byte[] {(byte) 0x82, 1, 0, 0}, true));
    }

    @Test
    public void matchesSteamControllerBluetoothNames() {
        assertTrue(SteamControllerBleManager.looksLikeSteamControllerName("Steam Controller"));
        assertTrue(SteamControllerBleManager.looksLikeSteamControllerName("VALVE STEAM CTRL"));
        assertTrue(SteamControllerBleManager.looksLikeSteamControllerName("SteamController BLE"));
        assertFalse(SteamControllerBleManager.looksLikeSteamControllerName("Xbox Wireless Controller"));
        assertFalse(SteamControllerBleManager.looksLikeSteamControllerName("DualSense Wireless Controller"));
        assertFalse(SteamControllerBleManager.looksLikeSteamControllerName(null));
    }

    @Test
    public void enqueueReplacesOlderSetSettingsValuesLatestWins() {
        RecordingListener listener = new RecordingListener();
        SteamControllerBleDriver driver = new SteamControllerBleDriver(0x5C01, listener, null, null, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                UUID.fromString("100f6c34-1735-4313-b402-38567131e5f3"),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        ReflectionHelpers.setField(driver, "gatt", gatt);
        ReflectionHelpers.setField(driver, "writeChar", featureChar);

        // First write enters in-flight state (writeBusy == true).
        byte[] clearCmd = new byte[] {SteamController2026Driver.CMD_CLEAR_DIGITAL_MAPPINGS, 0};
        driver.enqueueWrite(clearCmd);
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());

        // Queue an older keep-alive (IMU off) followed by a newer IMU-on command.
        byte[] olderImuOff = SteamControllerBleDriver.buildLinkSettingsCommand(true, false);
        byte[] newerImuOn = SteamControllerBleDriver.buildLinkSettingsCommand(true, true);
        driver.enqueueWrite(olderImuOff);
        driver.enqueueWrite(newerImuOn);
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());

        // Complete the in-flight write; the single queued 0x87 write must carry the newer IMU-on payload.
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.writtenValues.size());
        assertArrayEquals("Newer CMD_SET_SETTINGS_VALUES must replace older queued entry",
                newerImuOn, FakeBluetoothGatt.writtenValues.get(1));

        // Completing the second write leaves the queue empty (older entry was replaced, not retained).
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.writtenValues.size());
    }

    @Test
    public void batteryReadSerializesThroughWriteQueueWhileWriteBusy() {
        RecordingListener listener = new RecordingListener();
        SteamControllerBleDriver driver = new SteamControllerBleDriver(0x5C02, listener, null, null, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                UUID.fromString("100f6c34-1735-4313-b402-38567131e5f3"),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic batteryChar = new BluetoothGattCharacteristic(
                UUID.fromString("100f6c78-1735-4313-b402-38567131e5f3"),
                BluetoothGattCharacteristic.PROPERTY_READ | BluetoothGattCharacteristic.PROPERTY_NOTIFY,
                BluetoothGattCharacteristic.PERMISSION_READ);
        ReflectionHelpers.setField(driver, "gatt", gatt);
        ReflectionHelpers.setField(driver, "writeChar", featureChar);
        ReflectionHelpers.setField(driver, "batteryChar", batteryChar);
        ReflectionHelpers.setField(driver, "attributeReadsLeft", 4);

        // Start an in-flight write so writeBusy == true.
        driver.enqueueWrite(new byte[] {SteamController2026Driver.CMD_CLEAR_DIGITAL_MAPPINGS, 0});
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());

        // Trigger batteryRead while writeBusy == true: must queue instead of calling readCharacteristic immediately.
        driver.batteryRead.run();
        assertTrue("batteryRead must wait while writeBusy is true", FakeBluetoothGatt.readUuids.isEmpty());

        // Complete the in-flight write: batteryRead must now dispatch.
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(1, FakeBluetoothGatt.readUuids.size());
        assertEquals(batteryChar.getUuid(), FakeBluetoothGatt.readUuids.get(0));

        // Another write queued while batteryRead is in flight must wait until onCharacteristicRead completes.
        byte[] followUp = SteamControllerBleDriver.buildLinkSettingsCommand(true, true);
        driver.enqueueWrite(followUp);
        assertEquals("Writes must wait while serialized batteryRead is in flight",
                1, FakeBluetoothGatt.writtenValues.size());

        // Complete the battery read: battery state is reported, attributeReadsLeft is untouched, and followUp flushes.
        driver.gattCallback.onCharacteristicRead(gatt, batteryChar, new byte[] {2, 85}, BluetoothGatt.GATT_SUCCESS);
        assertEquals(1, listener.batteries.size());
        assertEquals(MoonBridge.LI_BATTERY_STATE_CHARGING + ":85", listener.batteries.get(0));
        assertEquals(4, (int) ReflectionHelpers.getField(driver, "attributeReadsLeft"));
        assertEquals(2, FakeBluetoothGatt.writtenValues.size());
        assertArrayEquals(followUp, FakeBluetoothGatt.writtenValues.get(1));
    }

    @Test
    public void concurrentCloseLinkCallsCloseGattAtMostOnce() throws Exception {
        RecordingListener listener = new RecordingListener();
        SteamControllerBleDriver driver = new SteamControllerBleDriver(0x5C03, listener, null, null, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);
        FakeBluetoothGatt.disconnectDelayMs = 30L;

        int threadCount = 8;
        CyclicBarrier barrier = new CyclicBarrier(threadCount);
        Thread[] threads = new Thread[threadCount];
        for (int i = 0; i < threadCount; i++) {
            threads[i] = new Thread(() -> {
                try {
                    barrier.await();
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
                driver.closeLink.run();
            }, "test-ble-close-" + i);
            threads[i].start();
        }
        for (Thread t : threads) {
            t.join(5000);
        }

        // Additional sequential call after close is also a no-op.
        driver.closeLink.run();

        assertFalse(driver.isLinkUp());
        assertEquals("gatt.disconnect() must be called at most once", 1, FakeBluetoothGatt.disconnects.get());
        assertEquals("gatt.close() must be called at most once", 1, FakeBluetoothGatt.closes.get());
    }

    @Test
    public void stopRestoresDefaultSettingsMappingsLizardModeAndWatchdogBeforeClosingGatt() {
        RecordingListener listener = new RecordingListener();
        SteamControllerBleDriver driver = new SteamControllerBleDriver(0x5C04, listener, null, null, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                UUID.fromString("100f6c34-1735-4313-b402-38567131e5f3"),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        ReflectionHelpers.setField(driver, "gatt", gatt);
        ReflectionHelpers.setField(driver, "writeChar", featureChar);

        // Simulate a keep-alive write already in flight when stop() is called.
        byte[] keepAlive = SteamControllerBleDriver.buildLinkSettingsCommand(true, true);
        assertEquals(6, keepAlive[1]);
        assertEquals(0, keepAlive[3]); // lizard off while active
        for (int off = 2; off + 3 <= keepAlive.length; off += 3) {
            assertFalse("Keep-alive must not disable firmware watchdog",
                    keepAlive[off] == SteamController2026Driver.SETTING_STEAM_WATCHDOG_ENABLE);
        }
        driver.enqueueWrite(keepAlive);
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());

        driver.stop();
        // GATT must remain open until all three restore writes finish.
        assertEquals(0, FakeBluetoothGatt.closes.get());

        // Complete the in-flight keep-alive; restore sequence must flush in exact order.
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.writtenValues.size());
        assertArrayEquals(new byte[] {SteamController2026Driver.CMD_LOAD_DEFAULT_SETTINGS, 0},
                FakeBluetoothGatt.writtenValues.get(1));

        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(3, FakeBluetoothGatt.writtenValues.size());
        assertArrayEquals(new byte[] {SteamController2026Driver.CMD_SET_DEFAULT_DIGITAL_MAPPINGS, 0},
                FakeBluetoothGatt.writtenValues.get(2));

        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(4, FakeBluetoothGatt.writtenValues.size());
        byte[] restoreCmd = SteamControllerBleDriver.buildLinkSettingsCommand(false, false);
        assertEquals(1, restoreCmd[3]); // lizard on on stop
        assertEquals(1, restoreCmd[9]); // watchdog re-enabled on stop
        assertArrayEquals(restoreCmd, FakeBluetoothGatt.writtenValues.get(3));
        assertEquals(0, FakeBluetoothGatt.closes.get());

        // Completing the final restore write disconnects and closes GATT cleanly.
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(1, FakeBluetoothGatt.disconnects.get());
        assertEquals(1, FakeBluetoothGatt.closes.get());
    }

    @Test
    public void stopPreservesWriteWatchdogAndAwaitCloseDrainsSlowGattOnHandlerThread() throws Exception {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:01");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C05, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                UUID.fromString("100f6c34-1735-4313-b402-38567131e5f3"),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        ReflectionHelpers.setField(driver, "gatt", gatt);
        ReflectionHelpers.setField(driver, "writeChar", featureChar);

        // Start an in-flight keep-alive write so writeBusy == true when stop() is called.
        driver.enqueueWrite(SteamControllerBleDriver.buildLinkSettingsCommand(true, true));
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());

        driver.stop();
        assertTrue("writeWatchdog must remain armed while in-flight write drains",
                (boolean) ReflectionHelpers.getField(driver, "writeBusy"));
        Runnable watchdog = ReflectionHelpers.getField(driver, "writeWatchdog");
        Handler handler = ReflectionHelpers.getField(driver, "handler");
        assertNotNull(watchdog);
        assertTrue(handler.hasCallbacks(watchdog));
        assertEquals("GATT must remain open until slow restore writes complete", 0, FakeBluetoothGatt.closes.get());

        // Drive slow GATT write completions from a background thread (simulating BLE Binder callbacks).
        CountDownLatch responderStarted = new CountDownLatch(1);
        Thread responder = new Thread(() -> {
            responderStarted.countDown();
            try {
                for (int i = 0; i < 4; i++) {
                    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
                    while (FakeBluetoothGatt.writtenValues.size() <= i && System.nanoTime() < deadline) {
                        Thread.sleep(5);
                    }
                    Thread.sleep(25);
                    driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }, "test-slow-gatt");
        responder.start();
        assertTrue(responderStarted.await(1, TimeUnit.SECONDS));

        assertTrue("awaitClose must wait for slow restore writes and return true once closed",
                driver.awaitClose(2500));
        responder.join(2000);
        assertEquals(4, FakeBluetoothGatt.writtenValues.size());
        assertArrayEquals(new byte[] {SteamController2026Driver.CMD_LOAD_DEFAULT_SETTINGS, 0},
                FakeBluetoothGatt.writtenValues.get(1));
        assertArrayEquals(new byte[] {SteamController2026Driver.CMD_SET_DEFAULT_DIGITAL_MAPPINGS, 0},
                FakeBluetoothGatt.writtenValues.get(2));
        assertArrayEquals(SteamControllerBleDriver.buildLinkSettingsCommand(false, false),
                FakeBluetoothGatt.writtenValues.get(3));
        assertEquals(1, FakeBluetoothGatt.disconnects.get());
        assertEquals(1, FakeBluetoothGatt.closes.get());
    }

    @Test
    public void disconnectedDuringClosingCompletesCloseImmediately() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:02");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C06, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                UUID.fromString("100f6c34-1735-4313-b402-38567131e5f3"),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        ReflectionHelpers.setField(driver, "gatt", gatt);
        ReflectionHelpers.setField(driver, "writeChar", featureChar);

        driver.enqueueWrite(SteamControllerBleDriver.buildLinkSettingsCommand(true, true));
        driver.stop();
        assertEquals(0, FakeBluetoothGatt.closes.get());
        Shadows.shadowOf(((Handler) ReflectionHelpers.getField(driver, "handler")).getLooper()).idle();
        assertEquals(0, FakeBluetoothGatt.closes.get());

        driver.gattCallback.onConnectionStateChange(gatt, BluetoothGatt.GATT_SUCCESS, BluetoothProfile.STATE_DISCONNECTED);
        assertTrue("STATE_DISCONNECTED while closing must complete close without waiting for fallback",
                driver.awaitClose(1000));
        assertEquals(1, FakeBluetoothGatt.closes.get());
    }

    private static UUID valveUuid(long shortId) {
        return UUID.fromString(String.format("%08x-1735-4313-b402-38567131e5f3", shortId));
    }

    private static BluetoothGattCharacteristic notifyCharWithCccd(long shortId, int extraProps) {
        BluetoothGattCharacteristic ch = new BluetoothGattCharacteristic(
                valveUuid(shortId),
                BluetoothGattCharacteristic.PROPERTY_NOTIFY | extraProps,
                BluetoothGattCharacteristic.PERMISSION_READ);
        ch.addDescriptor(new BluetoothGattDescriptor(
                SteamControllerBleDriver.CCCD, BluetoothGattDescriptor.PERMISSION_WRITE));
        return ch;
    }

    @Test
    public void discoverySubscribesOnlyStateAndBatteryAndSkipsLizardAndPingChars() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:03");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C07, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic lizardMouse = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_MOUSE_SHORT, 0);
        BluetoothGattCharacteristic lizardKbd = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_KEYBOARD_SHORT, 0);
        BluetoothGattCharacteristic battery = notifyCharWithCccd(
                SteamControllerBleDriver.BATTERY_SHORT, BluetoothGattCharacteristic.PROPERTY_READ);
        BluetoothGattCharacteristic ping = notifyCharWithCccd(SteamControllerBleDriver.PING_SHORT, 0);
        BluetoothGattCharacteristic state45 = notifyCharWithCccd(SteamControllerBleDriver.STATE_45_SHORT, 0);
        BluetoothGattCharacteristic state47 = notifyCharWithCccd(SteamControllerBleDriver.STATE_47_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(lizardMouse);
        service.addCharacteristic(lizardKbd);
        service.addCharacteristic(battery);
        service.addCharacteristic(ping);
        service.addCharacteristic(state45);
        service.addCharacteristic(state47);
        FakeBluetoothGatt.serviceToReturn = service;

        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        // First subscription: preferred 0x47 state characteristic.
        assertEquals(1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertEquals(state47.getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(0));
        assertArrayEquals(BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE,
                FakeBluetoothGatt.descriptorWriteValues.get(0));

        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        // Second subscription: battery characteristic.
        assertEquals(2, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertEquals(battery.getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(1));
        assertArrayEquals(BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE,
                FakeBluetoothGatt.descriptorWriteValues.get(1));

        // Completing battery subscription sends activation writes but waits for the first valid
        // 45-byte state report before reporting linkReady or announcing the controller (nightjar#372).
        driver.gattCallback.onDescriptorWrite(
                gatt, battery.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertFalse(FakeBluetoothGatt.descriptorWriteCharUuids.contains(lizardMouse.getUuid()));
        assertFalse(FakeBluetoothGatt.descriptorWriteCharUuids.contains(lizardKbd.getUuid()));
        assertFalse(FakeBluetoothGatt.descriptorWriteCharUuids.contains(ping.getUuid()));
        assertFalse(FakeBluetoothGatt.descriptorWriteCharUuids.contains(state45.getUuid()));
        assertFalse(driver.isLinkReady());
        assertEquals(0, listener.addedCount);
        driver.gattCallback.onCharacteristicChanged(
                gatt, state47, new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE]);
        assertTrue(driver.isLinkReady());
        assertEquals(1, listener.addedCount);

        // Fallback when neither 0x45 nor 0x47 exists: unknown notify char is used, lizard/ping still excluded.
        ReflectionHelpers.setField(driver, "stopped", true);
        driver.closeLink.run();
        FakeBluetoothGatt.reset();
        SteamControllerBleDriver fallbackDriver = new SteamControllerBleDriver(
                0x5C08, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        ReflectionHelpers.setField(fallbackDriver, "gatt", gatt);
        BluetoothGattService fallbackService = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic unknownNotify = notifyCharWithCccd(0x100f6c7bL, 0);
        fallbackService.addCharacteristic(featureChar);
        fallbackService.addCharacteristic(lizardMouse);
        fallbackService.addCharacteristic(lizardKbd);
        fallbackService.addCharacteristic(ping);
        fallbackService.addCharacteristic(unknownNotify);
        FakeBluetoothGatt.serviceToReturn = fallbackService;

        fallbackDriver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        assertEquals(1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertEquals(unknownNotify.getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(0));
        fallbackDriver.gattCallback.onDescriptorWrite(
                gatt, unknownNotify.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertEquals(1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertFalse(fallbackDriver.isLinkReady());
        fallbackDriver.gattCallback.onCharacteristicChanged(
                gatt, unknownNotify, new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE]);
        assertTrue(fallbackDriver.isLinkReady());
        ReflectionHelpers.setField(fallbackDriver, "stopped", true);
        fallbackDriver.closeLink.run();
    }

    @Test
    public void stopDisablesSubscribedAndLizardCccdsAndForcesWriteWithResponse() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:04");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C09, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE
                        | BluetoothGattCharacteristic.PROPERTY_WRITE_NO_RESPONSE
                        | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic rumbleChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.WRITE_SHORT_LOW),
                BluetoothGattCharacteristic.PROPERTY_WRITE
                        | BluetoothGattCharacteristic.PROPERTY_WRITE_NO_RESPONSE,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic lizardMouse = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_MOUSE_SHORT, 0);
        BluetoothGattCharacteristic lizardKbd = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_KEYBOARD_SHORT, 0);
        BluetoothGattCharacteristic battery = notifyCharWithCccd(
                SteamControllerBleDriver.BATTERY_SHORT, BluetoothGattCharacteristic.PROPERTY_READ);
        BluetoothGattCharacteristic state47 = notifyCharWithCccd(SteamControllerBleDriver.STATE_47_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(rumbleChar);
        service.addCharacteristic(lizardMouse);
        service.addCharacteristic(lizardKbd);
        service.addCharacteristic(battery);
        service.addCharacteristic(state47);
        FakeBluetoothGatt.serviceToReturn = service;

        // Discover and subscribe to state47 + battery, then drain initial onReady writes.
        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, battery.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        // Drain the two initial onReady writes (CMD_CLEAR_DIGITAL_MAPPINGS + active buildLinkSettingsCommand).
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.writtenValues.size());
        assertEquals(6, FakeBluetoothGatt.writtenValues.get(1)[1]); // active link settings omit watchdog 71

        // Simulate mid-stream fallback to WRITE_TYPE_NO_RESPONSE and probed rumble output char.
        ReflectionHelpers.setField(driver, "forceNoResponse", true);
        boolean[] probed = ReflectionHelpers.getField(driver, "outputProbed");
        probed[0] = true;
        FakeBluetoothGatt.writtenValues.clear();
        FakeBluetoothGatt.writtenUuids.clear();
        FakeBluetoothGatt.writtenTypes.clear();
        FakeBluetoothGatt.descriptorWriteCharUuids.clear();
        FakeBluetoothGatt.descriptorWriteValues.clear();
        FakeBluetoothGatt.notificationChanges.clear();

        driver.stop();
        Shadows.shadowOf(((Handler) ReflectionHelpers.getField(driver, "handler")).getLooper()).idle();
        assertEquals(0, FakeBluetoothGatt.closes.get());

        // 4 teardown characteristic writes: rumble stop, 0x8E, 0x85, 0x87 restore — all WRITE_TYPE_DEFAULT.
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());
        assertEquals(rumbleChar.getUuid(), FakeBluetoothGatt.writtenUuids.get(0));
        assertEquals(Integer.valueOf(BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT),
                FakeBluetoothGatt.writtenTypes.get(0));
        driver.gattCallback.onCharacteristicWrite(gatt, rumbleChar, BluetoothGatt.GATT_SUCCESS);

        for (int i = 1; i < 4; i++) {
            assertEquals(i + 1, FakeBluetoothGatt.writtenValues.size());
            assertEquals(featureChar.getUuid(), FakeBluetoothGatt.writtenUuids.get(i));
            assertEquals("Teardown write #" + i + " must force WRITE_TYPE_DEFAULT even when forceNoResponse is true",
                    Integer.valueOf(BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT),
                    FakeBluetoothGatt.writtenTypes.get(i));
            driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        }
        assertArrayEquals(SteamControllerBleDriver.buildLinkSettingsCommand(false, false),
                FakeBluetoothGatt.writtenValues.get(3));

        // Link must stay open until all 4 CCCD disables (state47, battery, lizardMouse, lizardKbd) finish.
        assertEquals(0, FakeBluetoothGatt.closes.get());
        BluetoothGattCharacteristic[] expectedCccdChars = {state47, battery, lizardMouse, lizardKbd};
        for (int i = 0; i < expectedCccdChars.length; i++) {
            assertEquals(i + 1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
            assertEquals(expectedCccdChars[i].getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(i));
            assertArrayEquals(BluetoothGattDescriptor.DISABLE_NOTIFICATION_VALUE,
                    FakeBluetoothGatt.descriptorWriteValues.get(i));
            assertTrue(FakeBluetoothGatt.notificationChanges.contains(expectedCccdChars[i].getUuid() + ":false"));
            assertEquals(0, FakeBluetoothGatt.closes.get());
            driver.gattCallback.onDescriptorWrite(
                    gatt, expectedCccdChars[i].getDescriptor(SteamControllerBleDriver.CCCD),
                    BluetoothGatt.GATT_SUCCESS);
        }

        // After the final CCCD disable completes, closeLink runs on the handler thread.
        assertTrue("awaitClose must succeed after final teardown onDescriptorWrite",
                driver.awaitClose(1500));
        assertEquals(1, FakeBluetoothGatt.disconnects.get());
        assertEquals(1, FakeBluetoothGatt.closes.get());
    }

    @Test
    public void stopDisablesAllVendorServiceNotifyAndIndicateCccds() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:05");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C0A, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic lizardMouse = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_MOUSE_SHORT, 0);
        BluetoothGattCharacteristic lizardKbd = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_KEYBOARD_SHORT, 0);
        BluetoothGattCharacteristic vendor77 = notifyCharWithCccd(0x100f6c77L, 0);
        BluetoothGattCharacteristic battery = notifyCharWithCccd(
                SteamControllerBleDriver.BATTERY_SHORT, BluetoothGattCharacteristic.PROPERTY_READ);
        BluetoothGattCharacteristic ping = notifyCharWithCccd(SteamControllerBleDriver.PING_SHORT, 0);
        BluetoothGattCharacteristic state45 = notifyCharWithCccd(SteamControllerBleDriver.STATE_45_SHORT, 0);
        BluetoothGattCharacteristic vendor7b = new BluetoothGattCharacteristic(
                valveUuid(0x100f6c7bL),
                BluetoothGattCharacteristic.PROPERTY_INDICATE,
                BluetoothGattCharacteristic.PERMISSION_READ);
        vendor7b.addDescriptor(new BluetoothGattDescriptor(
                SteamControllerBleDriver.CCCD, BluetoothGattDescriptor.PERMISSION_WRITE));
        BluetoothGattCharacteristic state47 = notifyCharWithCccd(SteamControllerBleDriver.STATE_47_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(lizardMouse);
        service.addCharacteristic(lizardKbd);
        service.addCharacteristic(vendor77);
        service.addCharacteristic(battery);
        service.addCharacteristic(ping);
        service.addCharacteristic(state45);
        service.addCharacteristic(vendor7b);
        service.addCharacteristic(state47);
        FakeBluetoothGatt.serviceToReturn = service;

        // Subscribe to selected state47 + battery and drain initial onReady writes.
        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, battery.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicChanged(
                gatt, state47, new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE]);
        assertTrue(driver.isLinkReady());

        FakeBluetoothGatt.writtenValues.clear();
        FakeBluetoothGatt.writtenUuids.clear();
        FakeBluetoothGatt.writtenTypes.clear();
        FakeBluetoothGatt.descriptorWriteCharUuids.clear();
        FakeBluetoothGatt.descriptorWriteValues.clear();
        FakeBluetoothGatt.notificationChanges.clear();

        driver.stop();
        Shadows.shadowOf(((Handler) ReflectionHelpers.getField(driver, "handler")).getLooper()).idle();
        assertEquals(0, FakeBluetoothGatt.closes.get());

        // Drain RAM lizard restore writes (0x8E, 0x85, 0x87).
        for (int i = 0; i < 3; i++) {
            assertEquals(i + 1, FakeBluetoothGatt.writtenValues.size());
            driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        }
        assertArrayEquals(SteamControllerBleDriver.buildLinkSettingsCommand(false, false),
                FakeBluetoothGatt.writtenValues.get(2));

        // All 8 notify/indicate CCCDs in VALVE_SERVICE must be disabled before GATT closes:
        // subscribed (state47, battery), lizard (lizardMouse, lizardKbd), and remaining vendor notify/indicate chars.
        BluetoothGattCharacteristic[] expectedCccdChars = {
                state47, battery, lizardMouse, lizardKbd, vendor77, ping, state45, vendor7b
        };
        for (int i = 0; i < expectedCccdChars.length; i++) {
            assertEquals(i + 1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
            assertEquals(expectedCccdChars[i].getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(i));
            assertArrayEquals(BluetoothGattDescriptor.DISABLE_NOTIFICATION_VALUE,
                    FakeBluetoothGatt.descriptorWriteValues.get(i));
            assertTrue(FakeBluetoothGatt.notificationChanges.contains(expectedCccdChars[i].getUuid() + ":false"));
            assertEquals(0, FakeBluetoothGatt.closes.get());
            driver.gattCallback.onDescriptorWrite(
                    gatt, expectedCccdChars[i].getDescriptor(SteamControllerBleDriver.CCCD),
                    BluetoothGatt.GATT_SUCCESS);
        }

        assertTrue("awaitClose must succeed after all vendor CCCDs finish disabling",
                driver.awaitClose(1500));
        assertEquals(1, FakeBluetoothGatt.disconnects.get());
        assertEquals(1, FakeBluetoothGatt.closes.get());
    }

    @Test
    public void staleCccdScrubDisablesNonSelectedVendorCccdsWithoutDisruptingLink() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:06");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C0B, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic lizardMouse = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_MOUSE_SHORT, 0);
        BluetoothGattCharacteristic lizardKbd = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_KEYBOARD_SHORT, 0);
        BluetoothGattCharacteristic vendor77 = notifyCharWithCccd(0x100f6c77L, 0);
        BluetoothGattCharacteristic battery = notifyCharWithCccd(
                SteamControllerBleDriver.BATTERY_SHORT, BluetoothGattCharacteristic.PROPERTY_READ);
        BluetoothGattCharacteristic ping = notifyCharWithCccd(SteamControllerBleDriver.PING_SHORT, 0);
        BluetoothGattCharacteristic state45 = notifyCharWithCccd(SteamControllerBleDriver.STATE_45_SHORT, 0);
        BluetoothGattCharacteristic state47 = notifyCharWithCccd(SteamControllerBleDriver.STATE_47_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(lizardMouse);
        service.addCharacteristic(lizardKbd);
        service.addCharacteristic(vendor77);
        service.addCharacteristic(battery);
        service.addCharacteristic(ping);
        service.addCharacteristic(state45);
        service.addCharacteristic(state47);
        FakeBluetoothGatt.serviceToReturn = service;

        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, battery.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicChanged(
                gatt, state47, new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE]);
        assertTrue(driver.isLinkReady());

        FakeBluetoothGatt.writtenValues.clear();
        FakeBluetoothGatt.descriptorWriteCharUuids.clear();
        FakeBluetoothGatt.descriptorWriteValues.clear();
        FakeBluetoothGatt.notificationChanges.clear();

        Handler handler = ReflectionHelpers.getField(driver, "handler");
        assertTrue("onReady must schedule staleCccdScrub", handler.hasCallbacks(driver.staleCccdScrub));
        handler.removeCallbacks(driver.staleCccdScrub);
        driver.staleCccdScrub.run();
        BluetoothGattCharacteristic[] expectedStale = {lizardMouse, lizardKbd, vendor77, ping, state45};
        for (int i = 0; i < expectedStale.length; i++) {
            assertEquals(i + 1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
            assertEquals(expectedStale[i].getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(i));
            assertArrayEquals(BluetoothGattDescriptor.DISABLE_NOTIFICATION_VALUE,
                    FakeBluetoothGatt.descriptorWriteValues.get(i));
            driver.gattCallback.onDescriptorWrite(
                    gatt, expectedStale[i].getDescriptor(SteamControllerBleDriver.CCCD),
                    BluetoothGatt.GATT_SUCCESS);
        }

        // Selected state47 + battery must remain untouched, and normal writes must continue flowing.
        assertFalse(FakeBluetoothGatt.descriptorWriteCharUuids.contains(state47.getUuid()));
        assertFalse(FakeBluetoothGatt.descriptorWriteCharUuids.contains(battery.getUuid()));
        assertTrue(driver.isLinkReady());
        assertEquals(0, FakeBluetoothGatt.closes.get());

        byte[] keepAlive = SteamControllerBleDriver.buildLinkSettingsCommand(true, true);
        driver.enqueueWrite(keepAlive);
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());
        assertArrayEquals(keepAlive, FakeBluetoothGatt.writtenValues.get(0));

        ReflectionHelpers.setField(driver, "stopped", true);
        driver.closeLink.run();
    }

    @Test
    public void teardownSkipsPersistentlyRejectedCccdAfterBoundedRetriesAndDisablesRemaining() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:07");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C0C, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic lizardMouse = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_MOUSE_SHORT, 0);
        BluetoothGattCharacteristic lizardKbd = notifyCharWithCccd(SteamControllerBleDriver.LIZARD_KEYBOARD_SHORT, 0);
        BluetoothGattCharacteristic battery = notifyCharWithCccd(
                SteamControllerBleDriver.BATTERY_SHORT, BluetoothGattCharacteristic.PROPERTY_READ);
        BluetoothGattCharacteristic ping = notifyCharWithCccd(SteamControllerBleDriver.PING_SHORT, 0);
        BluetoothGattCharacteristic state45 = notifyCharWithCccd(SteamControllerBleDriver.STATE_45_SHORT, 0);
        BluetoothGattCharacteristic state47 = notifyCharWithCccd(SteamControllerBleDriver.STATE_47_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(lizardMouse);
        service.addCharacteristic(lizardKbd);
        service.addCharacteristic(battery);
        service.addCharacteristic(ping);
        service.addCharacteristic(state45);
        service.addCharacteristic(state47);
        FakeBluetoothGatt.serviceToReturn = service;

        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, battery.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);

        FakeBluetoothGatt.writtenValues.clear();
        FakeBluetoothGatt.descriptorWriteCharUuids.clear();
        FakeBluetoothGatt.descriptorWriteValues.clear();
        FakeBluetoothGatt.notificationChanges.clear();

        // Simulate one CCCD persistently returning false from BluetoothGatt.writeDescriptor().
        FakeBluetoothGatt.rejectDescriptorWriteCharUuid = battery.getUuid();

        driver.stop();
        // Complete the 3 RAM lizard restore writes (0x8E, 0x85, 0x87); this dispatches state47 CCCD disable.
        Shadows.shadowOf(((Handler) ReflectionHelpers.getField(driver, "handler")).getLooper()).idle();
        for (int i = 0; i < 3; i++) {
            assertEquals(i + 1, FakeBluetoothGatt.writtenValues.size());
            driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        }
        assertEquals(1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertEquals(state47.getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(0));

        // Complete state47 -> dispatches battery, which fails synchronously and retries up to MAX_CLOSING_RETRIES.
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertEquals(battery.getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(1));

        // Advance Robolectric's clock through the bounded retries (3 * 50ms = 150ms << CLOSE_FALLBACK_MS).
        Handler handler = ReflectionHelpers.getField(driver, "handler");
        for (int i = 0; i < SteamControllerBleDriver.MAX_CLOSING_RETRIES; i++) {
            ShadowSystemClock.advanceBy(Duration.ofMillis(SteamControllerBleDriver.WRITE_RETRY_MS));
            Shadows.shadowOf(handler.getLooper()).idle();
        }
        assertTrue("flushWrites must skip rejected battery CCCD after bounded retries and advance to lizardMouse",
                FakeBluetoothGatt.descriptorWriteCharUuids.contains(lizardMouse.getUuid()));
        assertEquals("GATT must stay open while remaining CCCDs drain", 0, FakeBluetoothGatt.closes.get());

        // Complete the remaining CCCDs after the skipped battery descriptor.
        BluetoothGattCharacteristic[] remaining = {lizardMouse, lizardKbd, ping, state45};
        for (BluetoothGattCharacteristic ch : remaining) {
            assertTrue("Expected CCCD disable for " + ch.getUuid(),
                    FakeBluetoothGatt.descriptorWriteCharUuids.contains(ch.getUuid()));
            assertEquals(0, FakeBluetoothGatt.closes.get());
            driver.gattCallback.onDescriptorWrite(
                    gatt, ch.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        }

        assertTrue("awaitClose must finish cleanly after remaining CCCDs complete",
                driver.awaitClose(1500));
        assertEquals(1, FakeBluetoothGatt.disconnects.get());
        assertEquals(1, FakeBluetoothGatt.closes.get());

        int batteryAttempts = 0;
        for (UUID uuid : FakeBluetoothGatt.descriptorWriteCharUuids) {
            if (battery.getUuid().equals(uuid)) {
                batteryAttempts++;
            }
        }
        assertEquals("Rejected teardown CCCD must be attempted once plus MAX_CLOSING_RETRIES retries",
                SteamControllerBleDriver.MAX_CLOSING_RETRIES + 1, batteryAttempts);
        assertEquals(1 + (SteamControllerBleDriver.MAX_CLOSING_RETRIES + 1) + remaining.length,
                FakeBluetoothGatt.descriptorWriteCharUuids.size());
        for (byte[] val : FakeBluetoothGatt.descriptorWriteValues) {
            assertArrayEquals(BluetoothGattDescriptor.DISABLE_NOTIFICATION_VALUE, val);
        }
    }

    @Test
    public void silentSubscriptionRetriesAlternateStateCharThenRecyclesLink() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:09");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C0E, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic state45 = notifyCharWithCccd(SteamControllerBleDriver.STATE_45_SHORT, 0);
        BluetoothGattCharacteristic state47 = notifyCharWithCccd(SteamControllerBleDriver.STATE_47_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(state45);
        service.addCharacteristic(state47);
        FakeBluetoothGatt.serviceToReturn = service;

        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertFalse("Must not report ready before a state report arrives", driver.isLinkReady());
        assertEquals(0, listener.addedCount);

        FakeBluetoothGatt.writtenValues.clear();
        FakeBluetoothGatt.descriptorWriteCharUuids.clear();
        FakeBluetoothGatt.descriptorWriteValues.clear();

        // First timeout retries by disabling silent 0x47, enabling alternate 0x45, and re-sending activation.
        driver.onFirstReportTimeout(gatt);
        assertEquals(1, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertEquals(state47.getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(0));
        assertArrayEquals(BluetoothGattDescriptor.DISABLE_NOTIFICATION_VALUE,
                FakeBluetoothGatt.descriptorWriteValues.get(0));
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.descriptorWriteCharUuids.size());
        assertEquals(state45.getUuid(), FakeBluetoothGatt.descriptorWriteCharUuids.get(1));
        assertArrayEquals(BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE,
                FakeBluetoothGatt.descriptorWriteValues.get(1));
        driver.gattCallback.onDescriptorWrite(
                gatt, state45.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.writtenValues.size());
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(0, FakeBluetoothGatt.closes.get());

        // Second timeout with still no state report restores lizard mode before recycling GATT.
        FakeBluetoothGatt.writtenValues.clear();
        driver.onFirstReportTimeout(gatt);
        assertEquals("Should drain 3 lizard-restore writes before closing GATT", 0, FakeBluetoothGatt.closes.get());
        for (int i = 0; i < 3; i++) {
            assertEquals(i + 1, FakeBluetoothGatt.writtenValues.size());
            driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        }
        assertArrayEquals(SteamControllerBleDriver.buildLinkSettingsCommand(false, false),
                FakeBluetoothGatt.writtenValues.get(2));
        assertEquals(1, FakeBluetoothGatt.closes.get());
        assertFalse(driver.isLinkReady());
        assertEquals(0, listener.addedCount);

        // Stopping cancels any pending reconnect task cleanly.
        driver.stop();
        assertNull(ReflectionHelpers.getField(driver, "reconnectTask"));
    }

    @Test
    public void earlyStateReportBeforeBatterySubscriptionStillRunsActivation() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:0B");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C10, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic state47 = notifyCharWithCccd(SteamControllerBleDriver.STATE_47_SHORT, 0);
        BluetoothGattCharacteristic battery = notifyCharWithCccd(
                SteamControllerBleDriver.BATTERY_SHORT, BluetoothGattCharacteristic.PROPERTY_READ);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(state47);
        service.addCharacteristic(battery);
        FakeBluetoothGatt.serviceToReturn = service;

        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        // State CCCD completes; battery CCCD is now pending.
        driver.gattCallback.onDescriptorWrite(
                gatt, state47.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        // Valid 45-byte state notification arrives early before battery CCCD completes.
        driver.gattCallback.onCharacteristicChanged(
                gatt, state47, new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE]);
        assertTrue(driver.isLinkReady());
        assertEquals(1, listener.addedCount);
        assertEquals("Activation must wait until subscriptions complete", 0, FakeBluetoothGatt.writtenValues.size());

        // Now battery CCCD completes: onReady must STILL enqueue activation writes!
        driver.gattCallback.onDescriptorWrite(
                gatt, battery.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertEquals(1, FakeBluetoothGatt.writtenValues.size());
        assertEquals(SteamController2026Driver.CMD_CLEAR_DIGITAL_MAPPINGS, FakeBluetoothGatt.writtenValues.get(0)[0]);
        driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        assertEquals(2, FakeBluetoothGatt.writtenValues.size());
        assertArrayEquals(SteamControllerBleDriver.buildLinkSettingsCommand(true, false),
                FakeBluetoothGatt.writtenValues.get(1));

        ReflectionHelpers.setField(driver, "stopped", true);
        driver.closeLink.run();
    }

    @Test
    public void firstStateReportDeliversInitialStateAfterAnnouncement() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:0A");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C0F, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic state45 = notifyCharWithCccd(SteamControllerBleDriver.STATE_45_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(state45);
        FakeBluetoothGatt.serviceToReturn = service;

        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, state45.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertFalse(driver.isLinkReady());
        assertEquals(0, listener.addedCount);
        assertEquals(0, listener.reportCount);

        byte[] payload = new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE];
        // Set A button bit (South) in the wireless state payload so a real input change is reported.
        payload[5] = (byte) 0x80;
        driver.gattCallback.onCharacteristicChanged(gatt, state45, payload);
        assertTrue(driver.isLinkReady());
        assertEquals(1, listener.addedCount);
        assertTrue("First state report must be delivered after announcement", listener.reportCount >= 1);

        ReflectionHelpers.setField(driver, "stopped", true);
        driver.closeLink.run();
    }

    @Test
    public void stopOffloadsGattWritesAndSynchronizesTrackpadRelease() {
        RecordingListener listener = new RecordingListener();
        BluetoothDevice device = Shadow.newInstanceOf(BluetoothDevice.class);
        ReflectionHelpers.setField(device, "mAddress", "AA:BB:CC:DD:EE:0B");
        SteamControllerBleDriver driver = new SteamControllerBleDriver(
                0x5C10, listener, org.robolectric.RuntimeEnvironment.getApplication(), device, true);
        BluetoothGatt gatt = Shadow.newInstanceOf(BluetoothGatt.class);
        ReflectionHelpers.setField(driver, "gatt", gatt);

        BluetoothGattService service = new BluetoothGattService(
                SteamControllerBleDriver.VALVE_SERVICE, BluetoothGattService.SERVICE_TYPE_PRIMARY);
        BluetoothGattCharacteristic featureChar = new BluetoothGattCharacteristic(
                valveUuid(SteamControllerBleDriver.FEATURE_SHORT),
                BluetoothGattCharacteristic.PROPERTY_WRITE | BluetoothGattCharacteristic.PROPERTY_READ,
                BluetoothGattCharacteristic.PERMISSION_WRITE);
        BluetoothGattCharacteristic state45 = notifyCharWithCccd(SteamControllerBleDriver.STATE_45_SHORT, 0);
        service.addCharacteristic(featureChar);
        service.addCharacteristic(state45);
        FakeBluetoothGatt.serviceToReturn = service;

        driver.gattCallback.onServicesDiscovered(gatt, BluetoothGatt.GATT_SUCCESS);
        driver.gattCallback.onDescriptorWrite(
                gatt, state45.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        // Drain the two initial onReady() feature writes (CMD_CLEAR_DIGITAL_MAPPINGS + link settings) so
        // writeBusy is false before stop() runs teardown.
        for (int i = 0; i < 2; i++) {
            driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        }
        byte[] touchDown = new byte[SteamController2026Driver.INPUT_PAYLOAD_WIRELESS_SIZE];
        touchDown[11] = 0x10;
        touchDown[12] = 0x05;
        touchDown[14] = 0x05;
        driver.gattCallback.onCharacteristicChanged(gatt, state45, touchDown);
        assertTrue(driver.isLinkReady());

        // Suppress trackpads via releaseTouches(), then simulate an in-flight notification before stop finishes.
        driver.releaseTouches();
        int touchCountAtRelease = listener.touches.size();
        driver.gattCallback.onCharacteristicChanged(gatt, state45, touchDown);
        assertEquals("Suppressed trackpads must not re-press on late Binder notification",
                touchCountAtRelease, listener.touches.size());

        FakeBluetoothGatt.writtenValues.clear();
        FakeBluetoothGatt.writeThreads.clear();
        FakeBluetoothGatt.descriptorWriteCharUuids.clear();
        FakeBluetoothGatt.descriptorWriteValues.clear();
        FakeBluetoothGatt.descriptorWriteThreads.clear();
        FakeBluetoothGatt.notificationChanges.clear();
        Handler driverHandler = ReflectionHelpers.getField(driver, "handler");
        Thread driverThread = driverHandler.getLooper().getThread();
        Thread callerThread = Thread.currentThread();

        // ANB-16: stop() returns immediately without blocking the caller on synchronous GATT calls.
        long startNs = System.nanoTime();
        driver.stop();
        long elapsedMs = java.util.concurrent.TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs);
        assertTrue("stop() must return without blocking caller on teardown/disconnect (" + elapsedMs + "ms)",
                elapsedMs < 100L);

        Shadows.shadowOf(driverHandler.getLooper()).idle();
        assertEquals("First offloaded teardown write should be queued for featureChar",
                1, FakeBluetoothGatt.writtenValues.size());
        assertTrue("GATT teardown write must execute on driver handler thread, not caller thread",
                FakeBluetoothGatt.writeThreads.contains(driverThread)
                        && !FakeBluetoothGatt.writeThreads.contains(callerThread));
        for (int i = 0; i < 3; i++) {
            driver.gattCallback.onCharacteristicWrite(gatt, featureChar, BluetoothGatt.GATT_SUCCESS);
        }
        assertTrue("Offloaded teardown should disable state45 CCCD after feature writes",
                FakeBluetoothGatt.descriptorWriteCharUuids.contains(state45.getUuid()));
        driver.gattCallback.onDescriptorWrite(
                gatt, state45.getDescriptor(SteamControllerBleDriver.CCCD), BluetoothGatt.GATT_SUCCESS);
        assertTrue("Close must complete after offloaded teardown finishes", driver.awaitClose(1500));
    }
}
