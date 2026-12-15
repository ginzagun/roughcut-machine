#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-$HOME/Desktop}"
FINAL_APP="$OUT_DIR/Roughcut Machine v2.app"

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT
APP="$STAGE_DIR/Roughcut Machine v2.app"
ICONSET="$STAGE_DIR/AppIcon.iconset"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$ICONSET"

# 1. Build squircle-masked AppIcon.icns from macos/icon.png
swift - "$DIR/icon.png" "$ICONSET" <<'SWIFT'
import AppKit

let srcPath = CommandLine.arguments[1]
let outDir = CommandLine.arguments[2]
guard let srcImg = NSImage(contentsOfFile: srcPath) else {
    fputs("Failed to load \(srcPath)\n", stderr)
    exit(1)
}

let sizes = [16, 32, 64, 128, 256, 512, 1024]
for px in sizes {
    let s = CGFloat(px)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
        isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    NSGraphicsContext.current?.imageInterpolation = .high

    let inset = s * 0.08
    let rect = NSRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let clip = NSBezierPath(roundedRect: rect, xRadius: s * 0.225, yRadius: s * 0.225)
    clip.addClip()
    srcImg.draw(in: rect, from: .zero, operation: .sourceOver, fraction: 1.0)

    // Subtle crisp inner border
    NSColor(calibratedWhite: 1.0, alpha: 0.14).setStroke()
    clip.lineWidth = max(1.0, s * 0.01)
    clip.stroke()

    NSGraphicsContext.restoreGraphicsState()

    // Draw "v2" pill badge at bottom-right corner outside clip (still cleanly within squircle margin)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let badgeW = s * 0.38
    let badgeH = s * 0.22
    let badgeRect = NSRect(
        x: rect.maxX - badgeW + s * 0.03,
        y: rect.minY - s * 0.02,
        width: badgeW,
        height: badgeH
    )
    let badgePath = NSBezierPath(roundedRect: badgeRect, xRadius: badgeH * 0.45, yRadius: badgeH * 0.45)
    let grad = NSGradient(
        starting: NSColor(calibratedRed: 0.06, green: 0.52, blue: 1.0, alpha: 1.0),
        ending: NSColor(calibratedRed: 0.32, green: 0.28, blue: 0.96, alpha: 1.0)
    )!
    grad.draw(in: badgePath, angle: -45)
    NSColor.white.withAlphaComponent(0.9).setStroke()
    badgePath.lineWidth = max(1.0, s * 0.016)
    badgePath.stroke()

    let fontSize = s * 0.135
    let attrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: fontSize, weight: .heavy),
        .foregroundColor: NSColor.white,
    ]
    let label = NSAttributedString(string: "v2", attributes: attrs)
    let textSize = label.size()
    let textPoint = NSPoint(
        x: badgeRect.midX - textSize.width / 2.0,
        y: badgeRect.midY - textSize.height / 2.0
    )
    label.draw(at: textPoint)

    NSGraphicsContext.restoreGraphicsState()
    let png = rep.representation(using: .png, properties: [:])!
    if px <= 512 {
        try! png.write(to: URL(fileURLWithPath: "\(outDir)/icon_\(px)x\(px).png"))
    }
    if px >= 32 {
        let half = px / 2
        try! png.write(to: URL(fileURLWithPath: "\(outDir)/icon_\(half)x\(half)@2x.png"))
    }
}
SWIFT

iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

# 2. Info.plist
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDisplayName</key>
  <string>Roughcut Machine v2</string>
  <key>CFBundleExecutable</key>
  <string>RoughcutMachine</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIconName</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>local.roughcut.machine.v2</string>
  <key>CFBundleName</key>
  <string>Roughcut Machine v2</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>2.0.0</string>
  <key>CFBundleVersion</key>
  <string>3</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>CFBundleDocumentTypes</key>
  <array>
    <dict>
      <key>CFBundleTypeName</key>
      <string>Folder or Video</string>
      <key>CFBundleTypeRole</key>
      <string>Viewer</string>
      <key>LSHandlerRank</key>
      <string>Alternate</string>
      <key>LSItemContentTypes</key>
      <array>
        <string>public.folder</string>
        <string>public.movie</string>
      </array>
    </dict>
  </array>
</dict>
</plist>
PLIST

# 3. Compile & sign in staging dir BEFORE placing on Desktop (avoids blank Finder icon cache)
swiftc -O -parse-as-library \
  -framework AppKit -framework SwiftUI -framework UniformTypeIdentifiers \
  "$DIR/RoughcutApp.swift" \
  -o "$APP/Contents/MacOS/RoughcutMachine"

codesign --force --deep -s - "$APP"

rm -rf "$FINAL_APP"
mv "$APP" "$FINAL_APP"

# 4. Force Finder / LaunchServices immediate icon refresh without altering code signature
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$FINAL_APP"
osascript -e "tell application \"Finder\" to update POSIX file \"$FINAL_APP\"" >/dev/null 2>&1 || true

echo "Built with icon: $FINAL_APP"
