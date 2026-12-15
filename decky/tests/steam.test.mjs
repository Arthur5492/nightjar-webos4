import assert from "node:assert/strict";
import test from "node:test";
import { launchViaSteamShortcut, shortcutGameId } from "../src/steam.ts";

test("shortcutGameId encodes non-Steam shortcut AppIDs cleanly", () => {
  assert.equal(shortcutGameId(2774512345), "11916439784156823552");
  assert.equal(shortcutGameId(2774512345), ((2774512345n << 32n) | 0x02000000n).toString());
});

test("launchViaSteamShortcut falls back cleanly when SteamClient.Apps is unavailable", async () => {
  delete globalThis.SteamClient;
  delete globalThis.appStore;
  let saved = null;
  const result = await launchViaSteamShortcut(
    {
      ok: true,
      shortcut_name: "Nightjar (Decky)",
      exe: "/usr/bin/flatpak",
      start_dir: "/usr/bin",
      launch_options: "run io.github.ramazankara.nightjar",
      argv: [],
      command: "",
      managed_app_id: null,
      host: null,
      app: null,
      error: null,
    },
    async (id) => {
      saved = id;
    },
  );
  assert.deepEqual(result, { launched: false, error: null });
  assert.equal(saved, null);
});

test("launchViaSteamShortcut creates and runs a dedicated shortcut without touching other shortcuts", async () => {
  const calls = [];
  const overviews = new Map([
    [999, { appid: 999, display_name: "Another game", app_type: 1073741824, BIsShortcut: () => true, gameid: "user-shortcut" }],
  ]);
  globalThis.SteamClient = {
    Apps: {
      AddShortcut(name, exe, startDir, launchOptions) {
        calls.push(["AddShortcut", name, exe, startDir, launchOptions]);
        overviews.set(2774512345, {
          appid: 2774512345,
          display_name: name,
          BIsShortcut: () => true,
          gameid: "11916443997761667072",
        });
        return 2774512345;
      },
      SetShortcutName(id, name) {
        calls.push(["SetShortcutName", id, name]);
      },
      SetShortcutExe(id, exe) {
        calls.push(["SetShortcutExe", id, exe]);
      },
      SetShortcutStartDir(id, dir) {
        calls.push(["SetShortcutStartDir", id, dir]);
      },
      SetShortcutLaunchOptions(id, opts) {
        calls.push(["SetShortcutLaunchOptions", id, opts]);
      },
      RunGame(gameId, opts, flags, source) {
        calls.push(["RunGame", gameId, opts, flags, source]);
      },
    },
  };
  globalThis.appStore = {
    GetAppOverviewByAppID(id) {
      return overviews.get(id);
    },
  };

  const savedIds = [];
  const res1 = await launchViaSteamShortcut(
    {
      ok: true,
      shortcut_name: "Nightjar (Decky)",
      exe: "/usr/bin/flatpak",
      start_dir: "/usr/bin",
      launch_options: "run io.github.ramazankara.nightjar stream 'My PC' 'Game A'",
      argv: [],
      command: "",
      managed_app_id: 999, // Stale ID now points at an unrelated shortcut.
      host: "My PC",
      app: "Game A",
      error: null,
    },
    async (id) => {
      savedIds.push(id);
    },
  );
  assert.deepEqual(res1, { launched: true, error: null });
  assert.deepEqual(savedIds, [2774512345]);
  assert.equal(calls.filter((c) => c[0] === "AddShortcut").length, 1);
  assert.ok(calls.every((c) => c[0] === "AddShortcut" || c[1] === 2774512345 || c[0] === "RunGame"));

  calls.length = 0;
  const res2 = await launchViaSteamShortcut(
    {
      ok: true,
      shortcut_name: "Nightjar (Decky)",
      exe: "/usr/bin/flatpak",
      start_dir: "/usr/bin",
      launch_options: "run io.github.ramazankara.nightjar --host 'Other PC'",
      argv: [],
      command: "",
      managed_app_id: 2774512345,
      host: "Other PC",
      app: null,
      error: null,
    },
    async (id) => {
      savedIds.push(id);
    },
  );
  assert.deepEqual(res2, { launched: true, error: null });
  assert.equal(calls.filter((c) => c[0] === "AddShortcut").length, 0);
  assert.deepEqual(calls.find((c) => c[0] === "SetShortcutLaunchOptions"), [
    "SetShortcutLaunchOptions",
    2774512345,
    "run io.github.ramazankara.nightjar --host 'Other PC'",
  ]);
  assert.deepEqual(calls.find((c) => c[0] === "RunGame"), [
    "RunGame",
    "11916443997761667072",
    "",
    -1,
    100,
  ]);
  delete globalThis.SteamClient;
  delete globalThis.appStore;
});
