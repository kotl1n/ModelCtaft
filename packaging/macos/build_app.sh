#!/usr/bin/env bash
# Builds ModelCraft.app from a compiled binary (macOS 11+, Apple Silicon or Intel).
#
#   cargo build --release
#   packaging/macos/build_app.sh
#
# Options:
#   --binary PATH     binary to bundle      (default: target/release/modelcraft)
#   --out DIR         output directory      (default: dist/)
#   --version X.Y.Z   bundle version        (default: version from Cargo.toml)
#   --no-sign         skip codesign
#
# Signing: ad-hoc by default (`codesign --force --deep -s -`), which is enough
# for Apple Silicon to run the app. Set CODESIGN_IDENTITY="Developer ID
# Application: …" to sign with a real certificate (then also notarize).
#
# The icon (.icns) is generated from assets/icon.png with sips + iconutil
# (macOS) or, as a fallback on other systems, with Python + Pillow.
# Note: written for the bash 3.2 that ships with macOS.

set -euo pipefail

APP_NAME="ModelCraft"
BUNDLE_ID="org.modelcraft.ModelCraft"
EXE_NAME="modelcraft"
MIN_MACOS="11.0"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

BINARY="$REPO_ROOT/target/release/$EXE_NAME"
OUT_DIR="$REPO_ROOT/dist"
VERSION=""
SIGN=1
IDENTITY="${CODESIGN_IDENTITY:--}"
ICON_SRC="$REPO_ROOT/assets/icon.png"

say() { printf '==> %s\n' "$*"; }
warn() { printf '[!] %s\n' "$*" >&2; }
die() { printf '[x] %s\n' "$*" >&2; exit 1; }
usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --binary) [ $# -ge 2 ] || die "--binary needs a value"; BINARY="$2"; shift ;;
        --out) [ $# -ge 2 ] || die "--out needs a value"; OUT_DIR="$2"; shift ;;
        --version) [ $# -ge 2 ] || die "--version needs a value"; VERSION="$2"; shift ;;
        --no-sign) SIGN=0 ;;
        -h | --help) usage; exit 0 ;;
        *) usage; die "unknown option: $1" ;;
    esac
    shift
done

[ -f "$BINARY" ] || die "binary not found: $BINARY (run: cargo build --release)"

if [ -z "$VERSION" ]; then
    VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$REPO_ROOT/Cargo.toml" | head -n 1)"
fi
[ -n "$VERSION" ] || die "could not read the version from Cargo.toml (use --version)"

# ------------------------------------------------------------------ icon

make_icns() {
    local src="$1" dst="$2" tmp iconset width size double
    [ -f "$src" ] || { warn "icon source not found: $src"; return 1; }
    if command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
        tmp="$(mktemp -d)"
        iconset="$tmp/$APP_NAME.iconset"
        mkdir -p "$iconset"
        width="$(sips -g pixelWidth "$src" 2>/dev/null | awk '/pixelWidth/ { print $2 }')"
        width="${width:-512}"
        for size in 16 32 128 256 512; do
            sips -z "$size" "$size" "$src" --out "$iconset/icon_${size}x${size}.png" >/dev/null
            double=$((size * 2))
            # Never upscale: skip @2x variants larger than the source picture.
            if [ "$double" -le "$width" ]; then
                sips -z "$double" "$double" "$src" --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
            fi
        done
        iconutil -c icns "$iconset" -o "$dst"
        rm -rf "$tmp"
    elif command -v python3 >/dev/null 2>&1 && python3 -c 'import PIL' >/dev/null 2>&1; then
        python3 - "$src" "$dst" <<'PY'
import sys
from PIL import Image

Image.open(sys.argv[1]).convert("RGBA").save(sys.argv[2], format="ICNS")
PY
    else
        warn "neither sips+iconutil nor Python Pillow found — the app will have no icon"
        return 1
    fi
}

# ------------------------------------------------------------------ bundle

APP="$OUT_DIR/$APP_NAME.app"
say "Building $APP (version $VERSION)"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cp "$BINARY" "$APP/Contents/MacOS/$EXE_NAME"
chmod 755 "$APP/Contents/MacOS/$EXE_NAME"

if make_icns "$ICON_SRC" "$APP/Contents/Resources/$APP_NAME.icns"; then
    say "Icon: Contents/Resources/$APP_NAME.icns"
fi

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleLocalizations</key>
    <array>
        <string>en</string>
        <string>ru</string>
    </array>
    <key>CFBundleDisplayName</key>
    <string>$APP_NAME</string>
    <key>CFBundleName</key>
    <string>$APP_NAME</string>
    <key>CFBundleExecutable</key>
    <string>$EXE_NAME</string>
    <key>CFBundleIconFile</key>
    <string>$APP_NAME</string>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>LSMinimumSystemVersion</key>
    <string>$MIN_MACOS</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.education</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>NSRequiresAquaSystemAppearance</key>
    <false/>
    <key>NSHumanReadableCopyright</key>
    <string>Copyright © 2026 ModelCraft contributors. MIT License.</string>
</dict>
</plist>
PLIST
printf 'APPL????' > "$APP/Contents/PkgInfo"

if command -v plutil >/dev/null 2>&1; then
    plutil -lint "$APP/Contents/Info.plist" >/dev/null
fi

# ------------------------------------------------------------------ signing

if [ "$SIGN" = 1 ]; then
    if command -v codesign >/dev/null 2>&1; then
        if [ "$IDENTITY" = "-" ]; then
            say "Ad-hoc signing"
            codesign --force --deep -s - "$APP"
        else
            say "Signing with: $IDENTITY"
            codesign --force --deep --options runtime --timestamp -s "$IDENTITY" "$APP"
        fi
        codesign --verify --deep --strict "$APP"
    else
        warn "codesign not found (not on macOS?) — the bundle is unsigned"
    fi
fi

say "Done: $APP"
echo "    Zip for distribution:  ditto -c -k --keepParent \"$APP\" ModelCraft-macos.zip"
