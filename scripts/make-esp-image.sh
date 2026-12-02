#!/usr/bin/env bash
set -euo pipefail

# Build a bootable GPT-partitioned raw FAT32 UEFI ESP image (default 64 MiB FAT32
# partition inside a 68 MiB GPT disk, meeting EDK2 FatDxe's >=65,525-cluster FAT32
# requirement) containing /EFI/BOOT/BOOTX64.EFI and optional /EFI/NVIDIA/ firmware.
# Requires `mtools` (`mformat`, `mmd`, `mcopy`) and `sfdisk`; needs no root privileges.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$PATH:/usr/sbin:/sbin"
OUT_PATH=""
FW_DIR=""
PART_MIB=""
PROFILE="release"

usage() {
    echo "Usage: $0 --out PATH [--fw-dir DIR] [--size-mib N] [--debug]"
    echo "  --out PATH      Destination GPT raw disk image (e.g. /tmp/chaos-blackwell-esp.img)"
    echo "  --fw-dir DIR    Optional directory containing fmc.bin, fmc.auth, gsp.bin"
    echo "  --size-mib N    FAT32 ESP partition size in MiB (default: 64 without fw, 128 with fw; min 64)"
    echo "  --debug         Package debug BOOTX64.efi instead of release"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_PATH="$2"; shift 2 ;;
        --fw-dir) FW_DIR="$2"; shift 2 ;;
        --size-mib) PART_MIB="$2"; shift 2 ;;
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

if [[ -z "$PART_MIB" ]]; then
    if [[ -n "$FW_DIR" ]]; then PART_MIB=128; else PART_MIB=64; fi
fi

if (( PART_MIB < 64 )); then
    echo "error: --size-mib must be >= 64 so EDK2 FatDxe accepts FAT32 (>=65525 clusters)" >&2
    exit 2
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"

BUILD_FLAGS=(--manifest-path "$ROOT_DIR/Cargo.toml" -p chaos-sn-mc-blackwell --target x86_64-unknown-uefi)
if [[ "$PROFILE" == "release" ]]; then
    BUILD_FLAGS+=(--release)
fi

echo "[1/3] Building chaos-sn-mc-blackwell ($PROFILE, x86_64-unknown-uefi)..."
RUSTC_WRAPPER="" cargo build "${BUILD_FLAGS[@]}"
EFI_BIN="$TARGET_DIR/x86_64-unknown-uefi/$PROFILE/BOOTX64.efi"

PART_SECTORS=$(( PART_MIB * 2048 ))
TOTAL_MIB=$(( PART_MIB + 4 ))
TMP_FAT="$(mktemp /tmp/chaos-bw-fat.XXXXXX.img)"
trap 'rm -f "$TMP_FAT"' EXIT

echo "[2/3] Formatting ${PART_MIB} MiB FAT32 ESP inside ${TOTAL_MIB} MiB GPT image at $OUT_PATH..."
truncate -s "${PART_MIB}M" "$TMP_FAT"
mformat -i "$TMP_FAT" -F -v CHAOSBW ::
mmd -i "$TMP_FAT" ::/EFI ::/EFI/BOOT
mcopy -i "$TMP_FAT" "$EFI_BIN" ::/EFI/BOOT/BOOTX64.EFI

if [[ -n "$FW_DIR" ]]; then
    echo "[3/3] Staging local NVIDIA firmware from $FW_DIR into /EFI/NVIDIA/..."
    mmd -i "$TMP_FAT" ::/EFI/NVIDIA
    for f in fmc.bin fmc.auth gsp.bin; do
        if [[ ! -f "$FW_DIR/$f" ]]; then
            echo "error: missing $FW_DIR/$f" >&2
            exit 1
        fi
        mcopy -i "$TMP_FAT" "$FW_DIR/$f" "::/EFI/NVIDIA/$f"
    done
else
    echo "[3/3] No --fw-dir passed; built Milestone 1/2 bootloader ESP without firmware blobs."
fi

rm -f "$OUT_PATH"
truncate -s "${TOTAL_MIB}M" "$OUT_PATH"
sfdisk "$OUT_PATH" >/dev/null <<EOF
label: gpt
start=2048, size=${PART_SECTORS}, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, name="EFI"
EOF
dd if="$TMP_FAT" of="$OUT_PATH" bs=512 seek=2048 conv=notrunc status=none
ls -lh "$OUT_PATH"
