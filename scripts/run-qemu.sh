#!/usr/bin/env bash
set -euo pipefail

# Local Milestone 1 smoke test:
# 1. Build chaos-sn-mc-blackwell (x86_64-unknown-uefi) and host-proxy
# 2. Boot BOOTX64.EFI in QEMU q35 + OVMF with ivshmem-plain (16 MiB)
# 3. Run host-proxy ping-pong over /dev/shm and verify clean shutdown

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"

OVMF_CODE="${OVMF_CODE:-/usr/share/OVMF/OVMF_CODE_4M.fd}"
OVMF_VARS_SRC="${OVMF_VARS_SRC:-/usr/share/OVMF/OVMF_VARS_4M.fd}"
WORK_DIR="$(mktemp -d /tmp/chaos-blackwell-qemu.XXXXXX)"
SHM_PATH="/dev/shm/chaos-blackwell-ipc-$$"
SERIAL_LOG="$WORK_DIR/serial.log"
QEMU_PID=""

cleanup() {
    if [[ -n "$QEMU_PID" ]] && kill -0 "$QEMU_PID" 2>/dev/null; then
        kill "$QEMU_PID" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 "$QEMU_PID" 2>/dev/null || break
            sleep 0.2
        done
        if kill -0 "$QEMU_PID" 2>/dev/null; then
            kill -9 "$QEMU_PID" 2>/dev/null || true
        fi
        wait "$QEMU_PID" 2>/dev/null || true
    fi
    rm -rf "$WORK_DIR" "$SHM_PATH"
}
trap cleanup EXIT

echo "[1/4] Building chaos-sn-mc-blackwell (x86_64-unknown-uefi) and host-proxy..."
RUSTC_WRAPPER="" cargo build --manifest-path "$ROOT_DIR/Cargo.toml" -p chaos-sn-mc-blackwell --target x86_64-unknown-uefi
cargo build --manifest-path "$ROOT_DIR/Cargo.toml" -p host-proxy

EFI_BIN="$TARGET_DIR/x86_64-unknown-uefi/debug/BOOTX64.efi"
HOST_PROXY="$TARGET_DIR/debug/host-proxy"

echo "[2/4] Staging UEFI ESP directory and 16 MiB ivshmem backing file..."
mkdir -p "$WORK_DIR/esp/EFI/BOOT"
cp "$EFI_BIN" "$WORK_DIR/esp/EFI/BOOT/BOOTX64.EFI"
cp "$OVMF_VARS_SRC" "$WORK_DIR/OVMF_VARS.fd"
truncate -s 16M "$SHM_PATH"

ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    ACCEL_ARGS=(-enable-kvm -cpu host)
else
    ACCEL_ARGS=(-cpu qemu64)
fi

echo "[3/4] Launching QEMU q35 + OVMF..."
qemu-system-x86_64 \
    -machine q35 \
    "${ACCEL_ARGS[@]}" \
    -m 512M \
    -nographic \
    -display none \
    -monitor none \
    -serial "file:$SERIAL_LOG" \
    -drive "if=pflash,format=raw,readonly=on,file=$OVMF_CODE" \
    -drive "if=pflash,format=raw,file=$WORK_DIR/OVMF_VARS.fd" \
    -drive "format=raw,file=fat:rw:$WORK_DIR/esp" \
    -object "memory-backend-file,id=ivshm0,share=on,mem-path=$SHM_PATH,size=16M" \
    -device "ivshmem-plain,memdev=ivshm0" \
    -no-reboot &
QEMU_PID=$!

sleep 0.2
if ! kill -0 "$QEMU_PID" 2>/dev/null; then
    echo "error: QEMU exited immediately" >&2
    exit 1
fi

echo "[4/4] Running host-proxy ping-pong over $SHM_PATH..."
timeout --kill-after=5s 30s "$HOST_PROXY" ping --shm "$SHM_PATH" --count 5 --timeout-ms 15000
timeout --kill-after=5s 15s "$HOST_PROXY" shutdown --shm "$SHM_PATH" --timeout-ms 5000

sleep 0.2
echo "--- COM1 serial log ---"
cat "$SERIAL_LOG"
echo "--- end COM1 serial log ---"
