#!/usr/bin/env bash
set -euo pipefail

# Local PVH direct-boot smoke test + cold-boot latency check (NO OVMF):
# 1. Build chaos-sn-mc-ampere (x86_64-unknown-none, PVH ELF) and host-proxy
# 2. Boot directly via QEMU q35 + SeaBIOS PVH (`-kernel`) with ivshmem-plain
# 3. Run host-proxy status + 5x ping-pong + clean shutdown over /dev/shm

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"

WORK_DIR="$(mktemp -d /tmp/chaos-ampere-pvh.XXXXXX)"
SHM_PATH="/dev/shm/chaos-ampere-pvh-ipc-$$"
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

PVH_LD="$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 | python3 -c 'import sys,json,os; pkgs=json.load(sys.stdin)["packages"]; p=[x["manifest_path"] for x in pkgs if x["name"]=="chaos"][0]; print(os.path.join(os.path.dirname(p),"pvh.ld"))')"
echo "[1/4] Building chaos-sn-mc-ampere (dev, x86_64-unknown-none, PVH ELF) and host-proxy..."
RUSTC_WRAPPER="" RUSTFLAGS="-C link-arg=-T${PVH_LD} -C relocation-model=static -C llvm-args=-align-all-functions=5" \
    cargo build \
        --manifest-path "$ROOT_DIR/Cargo.toml" \
        -p chaos-sn-mc-ampere \
        --target x86_64-unknown-none \
        --no-default-features \
        --features pvh
cargo build --manifest-path "$ROOT_DIR/Cargo.toml" -p host-proxy

ELF_BIN="$TARGET_DIR/x86_64-unknown-none/debug/BOOTX64"
HOST_PROXY="$TARGET_DIR/debug/host-proxy"
ls -lh "$ELF_BIN"

echo "[2/4] Preparing 16 MiB ivshmem backing file..."
truncate -s 16M "$SHM_PATH"

ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    ACCEL_ARGS=(-enable-kvm -cpu "host,host-phys-bits=true,+invtsc")
else
    ACCEL_ARGS=(-cpu qemu64)
fi

echo "[3/4] Launching QEMU q35 + SeaBIOS PVH (direct -kernel, no OVMF)..."
T0_NS="$(date +%s%N)"
qemu-system-x86_64 \
    -nodefaults \
    -machine q35,sata=off,hpet=off,graphics=off \
    "${ACCEL_ARGS[@]}" \
    -m 512M \
    -display none \
    -monitor none \
    -serial "file:$SERIAL_LOG" \
    -kernel "$ELF_BIN" \
    -object "memory-backend-file,id=ivshm0,share=on,mem-path=$SHM_PATH,size=16M" \
    -device "ivshmem-plain,memdev=ivshm0" \
    -no-reboot &
QEMU_PID=$!

echo "[4/4] Running host-proxy status + ping-pong over $SHM_PATH..."
timeout --kill-after=5s 30s "$HOST_PROXY" ping --shm "$SHM_PATH" --count 5 --timeout-ms 15000
timeout --kill-after=5s 15s "$HOST_PROXY" status --shm "$SHM_PATH" --timeout-ms 5000
T_PING_NS="$(date +%s%N)"
timeout --kill-after=5s 15s "$HOST_PROXY" shutdown --shm "$SHM_PATH" --timeout-ms 5000

BOOT_PLUS_5PINGS_MS="$(python3 -c "print(f'{($T_PING_NS - $T0_NS)/1e6:.1f}')")"
echo "[bench] cold QEMU exec -> PVH Ring-0 READY -> 5x ivshmem ping-pong = ${BOOT_PLUS_5PINGS_MS} ms"

sleep 0.1
echo "--- COM1 serial log ---"
cat "$SERIAL_LOG"
echo "--- end COM1 serial log ---"
