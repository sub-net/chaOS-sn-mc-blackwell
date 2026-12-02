#!/usr/bin/env bash
set -euo pipefail

# Build a bootable raw FAT32 UEFI ESP image containing /EFI/BOOT/BOOTX64.EFI
# (and optionally local NVIDIA firmware under /EFI/NVIDIA/ for Milestone 2).
# Requires `mtools` (`mformat`, `mmd`, `mcopy`); needs no root privileges.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_PATH=""
FW_DIR=""
SIZE_MIB=""
PROFILE="release"

usage() {
    echo "Usage: $0 --out PATH [--fw-dir DIR] [--size-mib N] [--debug]"
    echo "  --out PATH      Destination raw FAT32 image (e.g. /tmp/chaos-blackwell-esp.img)"
    echo "  --fw-dir DIR    Optional directory containing fmc.bin, fmc.auth, gsp.bin"
    echo "  --size-mib N    Image size in MiB (default: 32 without fw, 128 with fw)"
    echo "  --debug         Package debug BOOTX64.efi instead of release"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_PATH="$2"; shift 2 ;;
        --fw-dir) FW_DIR="$2"; shift 2 ;;
        --size-mib) SIZE_MIB="$2"; shift 2 ;;
        --debug) PROFILE="debug"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown arg: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ -z "$OUT_PATH" ]]; then
    echo "error: --out PATH is required" >&2
    usage
    exit 2
fi

if [[ -z "$SIZE_MIB" ]]; then
    if [[ -n "$FW_DIR" ]]; then SIZE_MIB=128; else SIZE_MIB=32; fi
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"

BUILD_FLAGS=(--manifest-path "$ROOT_DIR/Cargo.toml" -p chaos-sn-mc-blackwell --target x86_64-unknown-uefi)
if [[ "$PROFILE" == "release" ]]; then
    BUILD_FLAGS+=(--release)
fi

echo "[1/3] Building chaos-sn-mc-blackwell ($PROFILE, x86_64-unknown-uefi)..."
RUSTC_WRAPPER="" cargo build "${BUILD_FLAGS[@]}"
EFI_BIN="$TARGET_DIR/x86_64-unknown-uefi/$PROFILE/BOOTX64.efi"

echo "[2/3] Formatting ${SIZE_MIB} MiB raw FAT32 ESP at $OUT_PATH..."
rm -f "$OUT_PATH"
truncate -s "${SIZE_MIB}M" "$OUT_PATH"
mformat -i "$OUT_PATH" -F -v CHAOSBW ::
mmd -i "$OUT_PATH" ::/EFI ::/EFI/BOOT
mcopy -i "$OUT_PATH" "$EFI_BIN" ::/EFI/BOOT/BOOTX64.EFI

if [[ -n "$FW_DIR" ]]; then
    echo "[3/3] Staging local NVIDIA firmware from $FW_DIR into /EFI/NVIDIA/..."
    mmd -i "$OUT_PATH" ::/EFI/NVIDIA
    for f in fmc.bin fmc.auth gsp.bin; do
        if [[ ! -f "$FW_DIR/$f" ]]; then
            echo "error: missing $FW_DIR/$f" >&2
            exit 1
        fi
        mcopy -i "$OUT_PATH" "$FW_DIR/$f" "::/EFI/NVIDIA/$f"
    done
else
    echo "[3/3] No --fw-dir passed; built Milestone 1/2 bootloader ESP without firmware blobs."
fi

ls -lh "$OUT_PATH"
