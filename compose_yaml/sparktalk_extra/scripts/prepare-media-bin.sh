#!/bin/sh
# Run as the owner of the Talk data directory, on the Docker execution host.
set -eu
umask 077
dest=$1
image=$2
volume=sparktalk_media_api_ytdlp-data
mkdir -p "$dest"
if [ -L "$dest" ] || [ ! -w "$dest" ] || [ ! -x "$dest" ]; then
    echo "Expected a writable media binary directory: $dest" >&2
    exit 1
fi
marker=$dest/.legacy-volume-migrated
if [ -f "$marker" ]; then exit 0; fi
# Treat an inaccessible daemon as an error, not as a first installation.
existing=$(docker volume ls -q --filter "name=^$volume$")
if [ "$existing" = "$volume" ]; then
    docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
        --user "$(id -u):$(id -g)" --entrypoint /bin/sh \
        -v "$volume:/legacy:ro" -v "$dest:/dest" "$image" -ec '
        umask 077
        test ! -L /legacy/bin
        for name in yt-dlp yt-dlp.previous; do
            src=/legacy/bin/$name
            dst=/dest/$name
            if [ -e "$dst" ] || [ -L "$dst" ] || [ ! -f "$src" ]; then continue; fi
            test ! -L "$src"
            test -x "$src"
            tmp=$(mktemp /dest/.migrate.XXXXXXXX)
            trap '\''rm -f "$tmp"'\'' EXIT
            cp "$src" "$tmp"
            chmod 0555 "$tmp"
            ln "$tmp" "$dst"
            rm "$tmp"
            trap - EXIT
        done'
fi
# Resetting an override later must not resurrect the old binary.
( set -C; : > "$marker" )
