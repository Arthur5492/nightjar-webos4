#!/usr/bin/env bash
# Installs a Nightjar .ipk on a rooted TV over SSH, through webOS's own installer.
#
#   install.sh <user@tv> [<file.ipk>]     without a file, the one build-webos.sh made last
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
tv="${1:?usage: install.sh <user@tv> [<file.ipk>]}"
ipk="${2:-$(ls -t "$here"/../../protocol/target/webos/*.ipk 2>/dev/null | head -1)}"
[ -s "$ipk" ] || { echo "no .ipk to install: run protocol/build-webos.sh first" >&2; exit 1; }

remote=/media/developer/temp/nightjar-install.ipk
echo "installing $(basename "$ipk") on $tv"
ssh "$tv" "cat > $remote" < "$ipk"
# luna-send says nothing when its stdin is closed, as under a plain `ssh host cmd`: `sleep` holds
# it open. The installer answers in steps, and ends with "installed" or an error.
out="$(ssh "$tv" "sleep 45 | luna-send -i luna://com.webos.appInstallService/dev/install '{\"id\":\"com.ares.defaultName\",\"ipkUrl\":\"$remote\",\"subscribe\":true}' | while read -r line; do echo \"\$line\"; case \"\$line\" in *'\"installed\"'*|*FAILED*|*errorCode*) break;; esac; done; rm -f $remote" < /dev/null)"
if grep -q '"installed"' <<< "$out"; then
    echo "installed"
else
    echo "$out" >&2
    echo "the TV did not report the app as installed" >&2
    exit 1
fi
