/** Steam-managed shortcut launch helper for Decky in SteamOS Game Mode. */

import type { SteamLaunchSpecResponse } from "./types";

const SHORTCUT_APP_TYPE = 1073741824;
const SHORTCUT_WAIT_POLL_MS = 50;
const SHORTCUT_WAIT_TIMEOUT_MS = 2000;
const LAUNCH_OPTIONS_SETTLE_MS = 150;

interface SteamAppOverview {
  appid?: number;
  app_type?: number;
  display_name?: string;
  gameid?: string;
  BIsShortcut?: () => boolean;
}

interface SteamAppStore {
  GetAppOverviewByAppID?: (appId: number) => SteamAppOverview | null | undefined;
}

interface SteamAppsApi {
  AddShortcut?: (
    appName: string,
    executablePath: string,
    startDir: string,
    launchOptions: string,
  ) => number | string | Promise<number | string>;
  SetShortcutName?: (appId: number, name: string) => void | Promise<void>;
  SetShortcutExe?: (appId: number, exePath: string) => void | Promise<void>;
  SetShortcutStartDir?: (appId: number, startDir: string) => void | Promise<void>;
  SetShortcutLaunchOptions?: (
    appId: number,
    options: string,
  ) => void | Promise<void>;
  RunGame?: (
    gameId: string,
    launchOption?: string,
    unRungameFlags?: number,
    eLaunchSource?: number,
  ) => void | Promise<void>;
}

interface SteamGlobals {
  SteamClient?: {
    Apps?: SteamAppsApi;
  };
  appStore?: SteamAppStore;
}

export interface SteamLaunchResult {
  launched: boolean;
  error: string | null;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Computes Steam's 64-bit gameid string from a 32-bit non-Steam shortcut AppID. */
export function shortcutGameId(appId: number): string {
  const unsigned = BigInt(appId >>> 0);
  return ((unsigned << 32n) | 0x02000000n).toString();
}

function steamGlobals(): SteamGlobals {
  return globalThis as unknown as SteamGlobals;
}

function getShortcutOverview(appId: number): SteamAppOverview | null {
  const overview = steamGlobals().appStore?.GetAppOverviewByAppID?.(appId);
  if (!overview) {
    return null;
  }
  const isShortcut =
    typeof overview.BIsShortcut === "function"
      ? overview.BIsShortcut()
      : overview.app_type === SHORTCUT_APP_TYPE;
  return isShortcut ? overview : null;
}

async function waitForShortcutOverview(appId: number): Promise<SteamAppOverview | null> {
  if (typeof steamGlobals().appStore?.GetAppOverviewByAppID !== "function") {
    return null;
  }
  const deadline = Date.now() + SHORTCUT_WAIT_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const overview = getShortcutOverview(appId);
    if (overview) {
      return overview;
    }
    await delay(SHORTCUT_WAIT_POLL_MS);
  }
  return getShortcutOverview(appId);
}

/**
 * Launches Nightjar through Steam's own shortcut runner so gamescope tracks and focuses it in
 * Game Mode, using only Decky's dedicated `managed_app_id` without modifying user shortcuts.
 */
export async function launchViaSteamShortcut(
  spec: SteamLaunchSpecResponse,
  saveManagedId: (appId: number) => Promise<void>,
): Promise<SteamLaunchResult> {
  const apps = steamGlobals().SteamClient?.Apps;
  if (
    !apps ||
    typeof steamGlobals().appStore?.GetAppOverviewByAppID !== "function" ||
    typeof apps.AddShortcut !== "function" ||
    typeof apps.SetShortcutExe !== "function" ||
    typeof apps.SetShortcutLaunchOptions !== "function" ||
    typeof apps.RunGame !== "function"
  ) {
    return { launched: false, error: null };
  }

  try {
    let appId: number | null = null;
    if (
      typeof spec.managed_app_id === "number" &&
      spec.managed_app_id > 0 &&
      getShortcutOverview(spec.managed_app_id)?.display_name === spec.shortcut_name
    ) {
      appId = spec.managed_app_id >>> 0;
    }

    if (appId === null) {
      const created = await Promise.resolve(
        apps.AddShortcut(
          spec.shortcut_name,
          spec.exe,
          spec.start_dir,
          spec.launch_options,
        ),
      );
      const numeric = Number(created);
      if (!Number.isInteger(numeric) || numeric <= 0 || numeric > 0xffffffff) {
        return {
          launched: false,
          error: "Steam did not return a valid shortcut AppID for Nightjar.",
        };
      }
      appId = numeric >>> 0;
      const shortcut = await waitForShortcutOverview(appId);
      if (shortcut?.display_name !== spec.shortcut_name) {
        return { launched: false, error: "Steam did not confirm the Nightjar shortcut." };
      }
      await saveManagedId(appId);
    }

    // Update only the plugin-owned shortcut so any user-created Nightjar shortcuts stay intact.
    if (typeof apps.SetShortcutName === "function") {
      await Promise.resolve(apps.SetShortcutName(appId, spec.shortcut_name));
    }
    await Promise.resolve(apps.SetShortcutExe(appId, spec.exe));
    if (typeof apps.SetShortcutStartDir === "function") {
      await Promise.resolve(apps.SetShortcutStartDir(appId, spec.start_dir));
    }
    await Promise.resolve(apps.SetShortcutLaunchOptions(appId, spec.launch_options));
    await delay(LAUNCH_OPTIONS_SETTLE_MS);

    const overview = getShortcutOverview(appId);
    const gameId =
      typeof overview?.gameid === "string" && overview.gameid.length > 0
        ? overview.gameid
        : shortcutGameId(appId);
    await Promise.resolve(apps.RunGame(gameId, "", -1, 100));
    return { launched: true, error: null };
  } catch (err) {
    return {
      launched: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
