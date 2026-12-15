package com.limelight.ui;

import android.animation.AnimatorInflater;
import android.animation.StateListAnimator;
import android.animation.ValueAnimator;
import android.content.ContentResolver;
import android.content.Context;
import android.database.ContentObserver;
import android.net.Uri;
import android.os.Build;
import android.preference.PreferenceManager;
import android.provider.Settings;
import android.util.TypedValue;

import com.limelight.R;

import java.lang.ref.WeakReference;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * The one answer to "should this screen animate": the Reduce motion setting, and under Follow system the
 * system's animation scale. Reduced means no zoom or slide, only a state change; a focus ring still shows.
 * Screens ask {@link #reduced}; resources follow it through the theme (see AppTheme.apply).
 */
public final class Motion {
    public static final String REDUCE_MOTION = "list_reduce_motion";
    public static final String FOLLOW_SYSTEM = "system";
    public static final String REDUCE = "reduce";
    public static final String FULL = "full";

    private static final Uri ANIMATOR_SCALE_URI = Settings.Global.getUriFor(Settings.Global.ANIMATOR_DURATION_SCALE);
    private static final Object SCALE_LOCK = new Object();
    private static final AtomicInteger SCALE_EPOCH = new AtomicInteger();
    private static volatile float cachedAnimatorScale = Float.NaN;
    private static WeakReference<ContentResolver> observedResolver = new WeakReference<>(null);
    private static ContentObserver scaleObserver;

    private Motion() { }

    /** The stored setting; anything unknown counts as Follow system. */
    public static String setting(Context context) {
        String value = PreferenceManager.getDefaultSharedPreferences(context).getString(REDUCE_MOTION, FOLLOW_SYSTEM);
        return REDUCE.equals(value) || FULL.equals(value) ? value : FOLLOW_SYSTEM;
    }

    public static boolean reduced(Context context) {
        String pref = setting(context);
        if (REDUCE.equals(pref)) return true;
        if (FULL.equals(pref)) return false;
        return !animatorsEnabled() || systemAnimatorScale(context) <= 0f;
    }

    /**
     * Follow system reduces motion when the animation scale is 0 or animators are off for the app (battery
     * saver, a test harness); Reduce and Full ignore the system.
     */
    static boolean decide(String setting, float animatorScale, boolean animatorsEnabled) {
        if (REDUCE.equals(setting)) return true;
        if (FULL.equals(setting)) return false;
        return animatorScale <= 0f || !animatorsEnabled;
    }

    private static float systemAnimatorScale(Context context) {
        Context app = context.getApplicationContext();
        ContentResolver resolver = (app != null ? app : context).getContentResolver();
        if (resolver == null) return 1f;
        ensureObserver(resolver);
        float cached = cachedAnimatorScale;
        if (!Float.isNaN(cached)) {
            return cached;
        }
        int epoch = SCALE_EPOCH.get();
        float fetched = Settings.Global.getFloat(resolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f);
        synchronized (SCALE_LOCK) {
            if (observedResolver.get() == resolver && SCALE_EPOCH.get() == epoch) {
                cachedAnimatorScale = fetched;
            }
        }
        return fetched;
    }

    private static void ensureObserver(ContentResolver resolver) {
        if (observedResolver.get() == resolver) return;
        synchronized (SCALE_LOCK) {
            if (observedResolver.get() == resolver) return;
            ContentResolver previous = observedResolver.get();
            if (previous != null && scaleObserver != null) {
                try {
                    previous.unregisterContentObserver(scaleObserver);
                } catch (RuntimeException ignored) { }
            }
            cachedAnimatorScale = Float.NaN;
            SCALE_EPOCH.incrementAndGet();
            ContentObserver observer = new ContentObserver(null) {
                @Override
                public void onChange(boolean selfChange) {
                    invalidateAnimatorScaleCache();
                }

                @Override
                public void onChange(boolean selfChange, Uri uri) {
                    invalidateAnimatorScaleCache();
                }
            };
            try {
                resolver.registerContentObserver(ANIMATOR_SCALE_URI, false, observer);
                observedResolver = new WeakReference<>(resolver);
                scaleObserver = observer;
            } catch (RuntimeException ignored) {
                observedResolver = new WeakReference<>(null);
                scaleObserver = null;
            }
        }
    }

    private static void invalidateAnimatorScaleCache() {
        synchronized (SCALE_LOCK) {
            cachedAnimatorScale = Float.NaN;
            SCALE_EPOCH.incrementAndGet();
        }
    }

    static boolean hasCachedAnimatorScaleForTest() {
        return !Float.isNaN(cachedAnimatorScale);
    }

    private static boolean animatorsEnabled() {
        return Build.VERSION.SDK_INT < Build.VERSION_CODES.O || ValueAnimator.areAnimatorsEnabled();
    }

    /**
     * The focus animator of a control: the theme's (high contrast makes the ring thicker, reduced motion drops
     * the zoom), and the still one when the stream's theme, which has no overlays, is asked under Reduce motion.
     */
    public static StateListAnimator controlFocus(Context context) {
        return AnimatorInflater.loadStateListAnimator(context, controlFocusId(context));
    }

    /**
     * The focus animator of a full-width row, such as a menu's actions: the control's ring without its zoom, which
     * pushed a row's edges past the rows above and below it. Reduced motion's still rings already have no zoom.
     */
    public static StateListAnimator rowFocus(Context context) {
        int id = controlFocusId(context);
        if (id == R.animator.tv_control_focus) id = R.animator.tv_row_focus;
        else if (id == R.animator.tv_control_focus_hc) id = R.animator.tv_row_focus_hc;
        return AnimatorInflater.loadStateListAnimator(context, id);
    }

    private static int controlFocusId(Context context) {
        TypedValue value = new TypedValue();
        int id = context.getTheme().resolveAttribute(R.attr.nightjarControlFocusAnimator, value, true) &&
                value.resourceId != 0 ? value.resourceId : R.animator.tv_control_focus;
        if (id == R.animator.tv_control_focus && reduced(context)) id = R.animator.tv_control_focus_static;
        return id;
    }
}
