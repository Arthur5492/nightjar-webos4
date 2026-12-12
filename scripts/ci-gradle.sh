#!/usr/bin/env bash
# Run from Nightjar's root. Only a Maven Central HTTP 429 warrants switching
# repositories. APK builds, lint and tests keep the same flags on the retry.
set -euo pipefail

log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
if bash gradlew "$@" 2>&1 | tee "$log"; then
    exit 0
else
    status=$?
fi

if ! grep -Eq 'Could not (GET|HEAD) .https://repo\.maven\.apache\.org/maven2/.*Received status code 429([^0-9]|$)' "$log"; then
    exit "$status"
fi

echo '::warning::Maven Central rate limited this runner. Retrying once with the Google Cloud Maven Central mirror.'
NIGHTJAR_CENTRAL_MIRROR=1 bash gradlew "$@"
