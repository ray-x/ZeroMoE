#!/usr/bin/env bash
# Publish the archives in DIST as a GitHub release. Run by .github/workflows/release.yml.
#
#   scripts/ci/publish.sh release|nightly|draft VERSION DIST
set -euo pipefail

channel="${1:?channel}"
version="${2:?version}"
dist="${3:?directory}"

for want in macos-arm64 ubuntu-x86_64-cuda12 arch-x86_64-cuda13 windows-x86_64-cuda12 linux-x86_64-cpu windows-x86_64-cpu \
            cuda12-runtime-linux-x86_64 cuda12-runtime-windows-x86_64; do
    compgen -G "$dist/zeromoe-${version}-${want}.*" >/dev/null || { echo "missing archive: $want" >&2; exit 1; }
done
(cd "$dist" && sha256sum -c ./*.sha256 && cat ./*.sha256 > SHA256SUMS && rm ./*.sha256)

docs="https://github.com/${GITHUB_REPOSITORY}/blob/${GITHUB_SHA}/docs/binary-releases.md"
notes="$(mktemp)"
cat > "$notes" <<EOF
| System | Archive |
|---|---|
| Ubuntu 24.04+ and similar, NVIDIA GPU | \`ubuntu-x86_64-cuda12\` + \`cuda12-runtime-linux-x86_64\` |
| Arch Linux, NVIDIA GPU | \`arch-x86_64-cuda13\` + the \`cuda\` package |
| Windows 10/11, NVIDIA GPU | \`windows-x86_64-cuda12\` + \`cuda12-runtime-windows-x86_64\` |
| macOS 14+, Apple Silicon | \`macos-arm64\` (CPU engine) |
| No NVIDIA GPU | \`linux-x86_64-cpu\`, \`windows-x86_64-cpu\` |

The x86-64 builds need a CPU with AVX-512 and VNNI (Intel Ice Lake or Cascade Lake server and newer AVX-512 parts, AMD Zen 4 or newer).
See [installation, supported GPUs and driver versions](${docs}).

Commit: ${GITHUB_SHA}
EOF

files=("$dist"/*)
case "$channel" in
    release)
        if gh release view "$GITHUB_REF_NAME" >/dev/null 2>&1; then
            gh release upload "$GITHUB_REF_NAME" "${files[@]}" --clobber
        else
            # Upload to a draft first, so a release is never visible with half of its files.
            prerelease=()
            if [[ "$version" == *-* ]]; then prerelease=(--prerelease); fi
            gh release create "$GITHUB_REF_NAME" --draft --verify-tag --title "ZeroMoE ${version}" \
                --notes-file "$notes" "${prerelease[@]}" "${files[@]}"
            gh release edit "$GITHUB_REF_NAME" --draft=false
        fi
        ;;
    nightly)
        # One rolling prerelease: file names carry the date, so replace the release instead of adding to it.
        gh release delete nightly --yes --cleanup-tag 2>/dev/null || true
        gh release create nightly --prerelease --latest=false --target "$GITHUB_SHA" --title "Nightly ${version#nightly-}" \
            --notes-file "$notes" "${files[@]}"
        ;;
    draft)
        gh release create "draft-${version}" --draft --target "$GITHUB_SHA" --title "Test: ${version}" \
            --notes-file "$notes" "${files[@]}"
        ;;
    *) echo "unknown channel: $channel" >&2; exit 2 ;;
esac
