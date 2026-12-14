package com.limelight.binding.audio;

import com.limelight.nvstream.jni.NightjarJni;

import org.junit.Test;
import org.robolectric.util.ReflectionHelpers;

import static org.junit.Assert.*;

public class EchoDirectAudioTest {
    private static final class DirectHarness extends AndroidAudioRenderer {
        int queuedFrames = 480; // 10 ms at 48 kHz
        int directWrites;
        int arrayWrites;

        DirectHarness() {
            this(null);
        }

        DirectHarness(HeadphoneSink sink) {
            super(null, false, sink);
            ReflectionHelpers.setField(this, "nativeAudio", 1L);
            ReflectionHelpers.setField(this, "channels", 2);
            ReflectionHelpers.setField(this, "sampleRate", EchoCanceller.RATE);
            ReflectionHelpers.setField(this, "reserveFrames", 960);
            ReflectionHelpers.setField(this, "bufferPolicy", new AudioBufferPolicy(192, 768, 384, 0, 0));
            ReflectionHelpers.setField(this, "lastBufferCheckMs", Long.MAX_VALUE);
            ReflectionHelpers.setField(this, "nextDropReportAt", Long.MAX_VALUE);
        }

        @Override
        int checkLateAndQueuedNativeAudio(int frames, int pendingFrames) {
            return queuedFrames;
        }

        @Override
        int writeNativeAudioDirect(long pcmPtr, int frames) {
            directWrites++;
            return NATIVE_WRITE_DONE;
        }

        @Override
        int writeNativeAudio(short[] audioData, int length) {
            arrayWrites++;
            return NATIVE_WRITE_DONE;
        }

        @Override
        long uptimeMillis() {
            return 1000L;
        }
    }

    @Test
    public void directAAudioEncodesQueuedMsForRustEchoOnlyWhenCancellerActive() {
        NightjarJni.ensureLibraryLoaded();
        assertFalse(EchoCanceller.isActive());

        DirectHarness renderer = new DirectHarness();
        assertEquals(1, renderer.playDecodedAudioDirect(0x1234L, 480, 5));
        assertEquals(1, renderer.directWrites);
        assertEquals(0, renderer.arrayWrites);

        EchoCanceller canceller = EchoCanceller.open();
        assertNotNull(canceller);
        try {
            assertTrue(EchoCanceller.isActive());
            renderer.queuedFrames = 960; // 20 ms at 48 kHz
            int code = renderer.playDecodedAudioDirect(0x1234L, 480, 5);
            assertEquals("Active AEC3 must keep direct AAudio and pack queued ms", 3, code & 3);
            assertEquals(20, code >> 2);
            assertEquals(2, renderer.directWrites);
            assertEquals(0, renderer.arrayWrites);
        } finally {
            canceller.close();
        }

        assertFalse(EchoCanceller.isActive());
        assertEquals(1, renderer.playDecodedAudioDirect(0x1234L, 480, 5));
        assertEquals(3, renderer.directWrites);
    }

    @Test
    public void lateDropDirectPacketDoesNotReportEchoReferenceTag() {
        NightjarJni.ensureLibraryLoaded();
        DirectHarness renderer = new DirectHarness();
        EchoCanceller canceller = EchoCanceller.open();
        assertNotNull(canceller);
        try {
            // pendingMs=100 exceeds dropLate ceiling so packet is dropped without writing AAudio.
            renderer.queuedFrames = 1920;
            int code = renderer.playDecodedAudioDirect(0x1234L, 480, 100);
            assertEquals(1, code);
            assertEquals(0, renderer.directWrites);
        } finally {
            canceller.close();
        }
    }
}
