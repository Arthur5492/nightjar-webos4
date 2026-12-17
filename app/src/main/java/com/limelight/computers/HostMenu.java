package com.limelight.computers;

import android.app.Activity;

import com.limelight.LimeLog;
import com.limelight.R;
import com.limelight.grid.PcGridAdapter;
import com.limelight.nativeapi.KnownCapabilities;
import com.limelight.nativeapi.KnownUpdates;
import com.limelight.nvstream.http.ComputerDetails;
import com.limelight.nvstream.http.HostCapabilities;
import com.limelight.nvstream.http.NvApp;
import com.limelight.nvstream.http.PairingManager.PairState;
import com.limelight.nvstream.wol.WakeOnLanSender;
import com.limelight.nvstream.wol.WakeTargets;
import com.limelight.ui.ActionSheet;

import com.google.android.material.button.MaterialButton;

import org.json.JSONException;

import java.util.function.IntConsumer;

/**
 * A PC's options, one list for the PCs screen and for Home. In this order: Open library, Resume and Quit, Join co-op,
 * Shared folders, Pair, one-time PIN, Wake or Sleep, Restart PC, Shut down PC, Update the PC's host, Files, Host
 * administration, PC settings, Rename, Unpair or Pairing help, then Remove PC last. The screen that shows it decides
 * what each action does; this class only knows what is offered for which state. Home adds its games filter after Open library.
 */
public final class HostMenu {
    /** How the Sleep, Restart PC or Shut down PC entry appears. */
    enum SleepEntry { HIDDEN, ENABLED, DISABLED }

    /** Material's opacity for disabled content, on a row that stays focusable. */
    static final float DISABLED_ALPHA = 0.38f;

    public static final int PAIR = 2;
    public static final int UNPAIR = 3;
    public static final int WAKE = 4;
    public static final int REMOVE = 5;
    public static final int RESUME = 6;
    public static final int QUIT = 7;
    public static final int LIBRARY = 8;
    public static final int PC_SETTINGS = 12;
    public static final int OTP_PAIR = 13;
    public static final int PAIRING_HELP = 14;
    public static final int RENAME = 15;
    public static final int SLEEP = 16;
    public static final int SHARED_FOLDERS = 17;
    public static final int FILES = 18;
    public static final int COOP = 19;
    public static final int CONNECTION_ADDRESS = 20;
    public static final int MIC_ONLY = 21;
    public static final int RESTART = 22;
    public static final int SHUT_DOWN = 23;
    public static final int UPDATE_HOST = 24;
    public static final int PAIR_ANOTHER = 25;
    public static final int WEB_UI = 26;
    public static final int HIBERNATE = 27;

    private HostMenu() {
    }

    /**
     * The sheet for {@code details}, not shown yet. {@code onAction} gets one of the ids above after the sheet
     * has closed. {@code runningGame} is the name of the game on the PC when the library knows it.
     */
    public static ActionSheet build(Activity activity, ComputerDetails details, PcGridAdapter.RowState state,
                                    String runningGame, IntConsumer onAction) {
        return build(activity, details, state, runningGame, onAction, null);
    }

    /**
     * The same with {@code leading} adding its rows after Open library, which Home uses for its games filter;
     * the PCs page passes null.
     */
    public static ActionSheet build(Activity activity, ComputerDetails details, PcGridAdapter.RowState state,
                                    String runningGame, IntConsumer onAction,
                                    java.util.function.Consumer<ActionSheet> leading) {
        ActionSheet sheet = new ActionSheet(activity, details.displayName());
        HostCapabilities knownCaps = known(details, state);
        boolean ready = state == PcGridAdapter.RowState.RUNNING || state == PcGridAdapter.RowState.READY;
        if (ready) {
            add(sheet, onAction, LIBRARY, R.drawable.ic_library, activity.getString(R.string.library_open));
        }
        if (leading != null) {
            leading.accept(sheet);
        }
        if (state == PcGridAdapter.RowState.RUNNING) {
            add(sheet, onAction, RESUME, R.drawable.ic_play, runningGame != null
                    ? activity.getString(R.string.pc_menu_resume_game, runningGame)
                    : activity.getString(R.string.applist_menu_resume));
            if (details.hasPermission(ComputerDetails.PERMISSION_LAUNCH)) {
                add(sheet, onAction, QUIT, R.drawable.ic_stop, runningGame != null
                        ? activity.getString(R.string.pc_menu_quit_game, runningGame)
                        : activity.getString(R.string.applist_menu_quit));
            }
        }
        if (knownCaps.has(HostCapabilities.Feature.COOP)) {
            sheet.addAction(R.drawable.ic_gamepad, activity.getString(R.string.host_menu_coop),
                    activity.getString(R.string.host_menu_coop_note)).setOnClickListener(v -> {
                        sheet.dismiss();
                        onAction.accept(COOP);
                    });
        }
        if (knownCaps.has(HostCapabilities.Feature.MIC_ONLY)) {
            add(sheet, onAction, MIC_ONLY, R.drawable.ic_mic, activity.getString(R.string.mic_only_action));
        }
        if (hasSharedFolders(details, state)) {
            add(sheet, onAction, SHARED_FOLDERS, R.drawable.ic_folder, activity.getString(R.string.folders_title));
        }
        if (state == PcGridAdapter.RowState.NOT_PAIRED) {
            add(sheet, onAction, PAIR, R.drawable.ic_lock, activity.getString(R.string.pcview_menu_pair_pc));
            if (details.caps.has(HostCapabilities.Feature.OTP_PAIRING)) {
                add(sheet, onAction, OTP_PAIR, R.drawable.ic_keyboard, activity.getString(R.string.pair_otp_title));
            }
        }
        boolean wolEnabled = WakeOnLanSender.isEnabled(activity);
        if (wolEnabled && details.state != ComputerDetails.State.ONLINE && WakeTargets.hasMac(activity, details)) {
            add(sheet, onAction, WAKE, R.drawable.ic_power, activity.getString(R.string.pcview_menu_send_wol));
        } else if (wolEnabled && state == PcGridAdapter.RowState.OFFLINE) {
            // Wake needs the PC's address from a pairing made while it was on.
            sheet.addNote(sheet.addGroup(), activity.getString(R.string.host_wake_needs_pairing), false);
        }
        SleepEntry sleep = sleepEntry(details);
        if (sleep != SleepEntry.HIDDEN) {
            String label = activity.getString(R.string.host_menu_sleep);
            MaterialButton action = sleep == SleepEntry.ENABLED ? sheet.addAction(R.drawable.ic_power, label)
                    : sheet.addAction(R.drawable.ic_power, label,
                            activity.getString(details.caps.availability(HostCapabilities.Feature.SLEEP).reasonText()));
            if (sleep == SleepEntry.DISABLED) {
                // Dimmed but still reachable by D-pad and TalkBack: choosing it asks the host again, which
                // says where to allow it, or offers Sleep if it was allowed since.
                action.setAlpha(DISABLED_ALPHA);
            }
            action.setOnClickListener(v -> {
                sheet.dismiss();
                onAction.accept(SLEEP);
            });
        }
        SleepEntry hibernate = pcPowerEntry(knownCaps, HostCapabilities.Feature.PC_HIBERNATE);
        if (hibernate == SleepEntry.ENABLED || (hibernate == SleepEntry.DISABLED && sleep == SleepEntry.HIDDEN)) {
            String label = activity.getString(R.string.host_menu_hibernate);
            MaterialButton action = hibernate == SleepEntry.ENABLED ? sheet.addAction(R.drawable.ic_power, label)
                    : sheet.addAction(R.drawable.ic_power, label,
                            activity.getString(R.string.host_feature_reason_sleep_permission));
            if (hibernate == SleepEntry.DISABLED) {
                action.setAlpha(DISABLED_ALPHA);
            }
            action.setOnClickListener(v -> {
                sheet.dismiss();
                onAction.accept(HIBERNATE);
            });
        }
        SleepEntry restart = pcPowerEntry(knownCaps, HostCapabilities.Feature.PC_RESTART);
        SleepEntry shutdown = pcPowerEntry(knownCaps, HostCapabilities.Feature.PC_SHUTDOWN);
        // As on desktop: without the grant, Restart PC alone is listed, dimmed, its reason naming both.
        if (restart == SleepEntry.DISABLED || (restart == SleepEntry.HIDDEN && shutdown == SleepEntry.DISABLED)) {
            int id = restart == SleepEntry.DISABLED ? RESTART : SHUT_DOWN;
            MaterialButton action = sheet.addAction(id == RESTART ? R.drawable.ic_refresh : R.drawable.ic_power,
                    activity.getString(id == RESTART ? R.string.host_menu_restart : R.string.host_menu_shutdown),
                    activity.getString(R.string.host_feature_reason_restart_shutdown_permission));
            // Reachable as Sleep's is: choosing it asks the host again, which says why or offers it if allowed since.
            action.setAlpha(DISABLED_ALPHA);
            action.setOnClickListener(v -> {
                sheet.dismiss();
                onAction.accept(id);
            });
        } else {
            if (restart == SleepEntry.ENABLED) {
                add(sheet, onAction, RESTART, R.drawable.ic_refresh, activity.getString(R.string.host_menu_restart));
            }
            if (shutdown == SleepEntry.ENABLED) {
                add(sheet, onAction, SHUT_DOWN, R.drawable.ic_power, activity.getString(R.string.host_menu_shutdown));
            }
        }
        if (updateOffer(details, knownCaps) != null) {
            add(sheet, onAction, UPDATE_HOST, R.drawable.ic_download, activity.getString(R.string.host_menu_update));
        }
        SleepEntry pairAnother = pairAnotherEntry(knownCaps);
        if (pairAnother == SleepEntry.ENABLED) {
            add(sheet, onAction, PAIR_ANOTHER, R.drawable.ic_add, activity.getString(R.string.host_menu_pair_another));
        } else if (pairAnother == SleepEntry.DISABLED) {
            MaterialButton action = sheet.addAction(R.drawable.ic_add, activity.getString(R.string.host_menu_pair_another),
                    activity.getString(R.string.host_feature_reason_pairing_approve_permission));
            // Reachable as Sleep's is: choosing it asks the host again, which says why or lists who waits.
            action.setAlpha(DISABLED_ALPHA);
            action.setOnClickListener(v -> {
                sheet.dismiss();
                onAction.accept(PAIR_ANOTHER);
            });
        }
        if (offersFiles(details, state)) {
            add(sheet, onAction, FILES, R.drawable.ic_files, activity.getString(R.string.files_menu));
        }
        if (offersWebUi(details, state)) {
            add(sheet, onAction, WEB_UI, R.drawable.ic_web, activity.getString(R.string.host_administration_menu));
        }
        add(sheet, onAction, PC_SETTINGS, R.drawable.ic_settings, activity.getString(R.string.pc_menu_settings));
        add(sheet, onAction, RENAME, R.drawable.ic_edit, activity.getString(R.string.host_menu_rename));
        if (details.knownAddresses().size() > 1 || details.pinnedAddress != null) {
            add(sheet, onAction, CONNECTION_ADDRESS, R.drawable.ic_settings,
                    activity.getString(R.string.host_menu_connection_address));
        }
        if (ready) {
            add(sheet, onAction, UNPAIR, R.drawable.ic_unpair, activity.getString(R.string.pcview_menu_unpair_pc));
        }
        if (details.pairState != PairState.PAIRED) {
            add(sheet, onAction, PAIRING_HELP, R.drawable.ic_help, activity.getString(R.string.discovery_help));
        }
        sheet.addDivider();
        sheet.addDestructiveAction(R.drawable.ic_delete, activity.getString(R.string.pcview_menu_delete_pc))
                .setOnClickListener(v -> {
                    sheet.dismiss();
                    onAction.accept(REMOVE);
                });
        return sheet;
    }

    /**
     * Sleep while the PC is online and its host offers Sleep PC; dimmed with the reason when the host withholds
     * it from this device. Hidden otherwise, also while the host is unknown: a stock host has no such action.
     */
    static SleepEntry sleepEntry(ComputerDetails details) {
        if (details.state != ComputerDetails.State.ONLINE) {
            return SleepEntry.HIDDEN;
        }
        HostCapabilities.Availability sleep = details.caps.availability(HostCapabilities.Feature.SLEEP);
        if (sleep.isSupported()) {
            return SleepEntry.ENABLED;
        }
        return sleep.reason == HostCapabilities.Reason.SLEEP_PERMISSION ? SleepEntry.DISABLED : SleepEntry.HIDDEN;
    }

    /**
     * Restart PC or Shut down PC on a ready PC whose host listed {@code feature}'s native feature the last time its
     * capabilities were read in this process; dimmed when this device lacks the grant. Hidden until then, and on
     * every host that has no such action.
     */
    static SleepEntry pcPowerEntry(ComputerDetails details, PcGridAdapter.RowState state,
                                   HostCapabilities.Feature feature) {
        return pcPowerEntry(known(details, state), feature);
    }

    private static SleepEntry pcPowerEntry(HostCapabilities caps, HostCapabilities.Feature feature) {
        HostCapabilities.Availability availability = caps.availability(feature);
        if (availability.isSupported()) {
            return SleepEntry.ENABLED;
        }
        HostCapabilities.Reason needed = feature == HostCapabilities.Feature.PC_HIBERNATE
                ? HostCapabilities.Reason.SLEEP_PERMISSION
                : HostCapabilities.Reason.RESTART_SHUTDOWN_PERMISSION;
        return availability.reason == needed ? SleepEntry.DISABLED : SleepEntry.HIDDEN;
    }

    /**
     * Pair another device: on every ready PC whose capabilities list it, dimmed where this device lacks the permission,
     * so that it can be found. The banner never shows without it ({@link #mayApprovePairing}).
     */
    static SleepEntry pairAnotherEntry(ComputerDetails details, PcGridAdapter.RowState state) {
        return pairAnotherEntry(known(details, state));
    }

    private static SleepEntry pairAnotherEntry(HostCapabilities caps) {
        HostCapabilities.Availability availability = caps.availability(HostCapabilities.Feature.PAIRING_APPROVE);
        if (availability.isSupported()) {
            return SleepEntry.ENABLED;
        }
        return availability.reason == HostCapabilities.Reason.PAIRING_APPROVE_PERMISSION ? SleepEntry.DISABLED
                : SleepEntry.HIDDEN;
    }

    /**
     * The version "Update the PC's host" installs: only on a ready PC whose host listed {@code update} and lets this
     * device control it, and whose last answer in this process had a newer release to install. Null otherwise.
     */
    public static String updateOffer(ComputerDetails details, PcGridAdapter.RowState state) {
        return details != null ? updateOffer(details, known(details, state)) : null;
    }

    private static String updateOffer(ComputerDetails details, HostCapabilities caps) {
        return details != null && caps.has(HostCapabilities.Feature.HOST_UPDATE)
                ? KnownUpdates.offered(details.uuid)
                : null;
    }

    /**
     * The version an active stream's host can install in place: requires {@link HostCapabilities.Feature#HOST_UPDATE}
     * and an offered release from {@link KnownUpdates}. Null otherwise.
     */
    public static String streamUpdateOffer(ComputerDetails details) {
        return updateOffer(details, PcGridAdapter.RowState.RUNNING);
    }

    /** Whether Home asks this online PC which devices wait to pair, as last read: its capability, with Host control. */
    public static boolean mayApprovePairing(ComputerDetails details) {
        return details.state == ComputerDetails.State.ONLINE && details.activeAddress != null
                && known(details, PcGridAdapter.RowState.READY).has(HostCapabilities.Feature.PAIRING_APPROVE);
    }

    /** {@code details}' capabilities with the native ones last read in this process, on a ready PC; else as they are. */
    private static HostCapabilities known(ComputerDetails details, PcGridAdapter.RowState state) {
        if (details == null) {
            return HostCapabilities.UNKNOWN;
        }
        boolean ready = state == PcGridAdapter.RowState.RUNNING || state == PcGridAdapter.RowState.READY;
        String known = ready ? KnownCapabilities.of(details.uuid) : null;
        if (known == null) {
            return HostCapabilities.UNKNOWN;
        }
        try {
            return details.caps.withNativeCapabilities(known);
        } catch (JSONException e) {
            LimeLog.warning("Unreadable native capabilities of " + details.uuid + ": " + e.getMessage());
            return HostCapabilities.UNKNOWN;
        }
    }

    private static boolean hasKnownCapability(ComputerDetails details, PcGridAdapter.RowState state,
                                              HostCapabilities.Feature feature) {
        return known(details, state).has(feature);
    }

    /**
     * Join co-op on a paired PC whose host listed {@code coop} the last time its native capabilities were read in this
     * process (the computer manager reads them when a poll first finds the PC online). Hidden until then, and on every
     * other host: whether this device may take a free slot is per session, so the co-op sheet says that.
     */
    static boolean offersCoop(ComputerDetails details, PcGridAdapter.RowState state) {
        return hasKnownCapability(details, state, HostCapabilities.Feature.COOP);
    }

    /**
     * Microphone only on a paired PC whose host listed {@code session.mic_only} the last time its native capabilities
     * were read in this process, and lets this device start sessions. Hidden on every other host, stock ones too.
     */
    static boolean offersMicOnly(ComputerDetails details, PcGridAdapter.RowState state) {
        return hasKnownCapability(details, state, HostCapabilities.Feature.MIC_ONLY);
    }

    /**
     * Shared folders on a paired, online PC with the native API. Whether it shares any with this device takes a
     * request, so the folders screen answers that; serverinfo does not say.
     */
    static boolean hasSharedFolders(ComputerDetails details, PcGridAdapter.RowState state) {
        return (state == PcGridAdapter.RowState.RUNNING || state == PcGridAdapter.RowState.READY)
                && details.caps.has(HostCapabilities.Feature.NATIVE_API);
    }

    /**
     * Files on a paired PC whose host speaks the native API. Whether this device may send or download is known
     * only once the screen asked the PC, so the screen says what is missing; stock hosts never show the entry.
     */
    static boolean offersFiles(ComputerDetails details, PcGridAdapter.RowState state) {
        boolean ready = state == PcGridAdapter.RowState.RUNNING || state == PcGridAdapter.RowState.READY;
        return ready && details.caps.has(HostCapabilities.Feature.NATIVE_API);
    }

    /** Embedded TLS-pinned host Web Console on a paired, online PC with a known server certificate and Web UI URL. */
    public static boolean offersWebUi(ComputerDetails details, PcGridAdapter.RowState state) {
        boolean ready = state == PcGridAdapter.RowState.RUNNING || state == PcGridAdapter.RowState.READY;
        return ready && details != null && details.serverCert != null
                && com.limelight.utils.ServerHelper.getHostSettingsUrl(details) != null;
    }

    private static void add(ActionSheet sheet, IntConsumer onAction, int action, int icon, String label) {
        sheet.addAction(icon, label).setOnClickListener(v -> {
            sheet.dismiss();
            onAction.accept(action);
        });
    }

    /** The running game as its library lists it, or else one with the host's own ID and UUID. */
    public static NvApp runningApp(NvApp known, ComputerDetails details) {
        if (known != null) {
            return known;
        }
        NvApp app = new NvApp("app", details.runningGameId, false);
        app.setAppUuid(details.runningGameUuid);
        return app;
    }
}
