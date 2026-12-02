# chaOS-sn-mc-blackwell

Bare-metal Qwen 4 / Qwen 3.8 inference module built on [chaOS](https://github.com/sub-net/chaOS) for NVIDIA Blackwell GPUs (RTX 5090 and RTX PRO 6000 Blackwell) on Proxmox VE.

## How It Composes with chaOS

`chaOS` provides the modular Ring-0 Rust OS, and `chaOS-sn-mc-blackwell` picks only the Cargo features this appliance needs:

- Enabled: `serial`, `acpi`, `pci`, `dma`, `esp-fs`, `ivshmem`, `gpu-gb202`.
- Disabled: `ipv6`, `virtio-pmem` (until Milestone 4). No network stack compiles into `BOOTX64.EFI`.

Compiling `chaos-sn-mc-blackwell` binds `BlackwellModule` into `chaOS` through `chaos::entry!(BlackwellModule)` and produces one bootable `BOOTX64.EFI` image.

## Layout

- `crates/unikernel/` — `chaos-sn-mc-blackwell` `chaOS` module (`BOOTX64.EFI`): GB202 probe, FSP to GSP-RM bring-up, and `ivshmem` poll loop.
- `crates/inference/` — `no_std` Qwen 4 / Qwen 3.8 inference scaffold (Milestone 4).
- `crates/host-proxy/` — Linux host tool (`status`, `ping`, `shutdown`) sharing `chaos-ipc` over `/dev/shm`.
- `kernels/` — precompiled `sm_120a` CUDA/PTX kernel sources (Milestones 3 and 4).
- `infra/tofu/` — sanitized example OpenTofu Proxmox VE VM definition (`q35`, `ovmf`, `hostpci`, `serial0`, `ivshmem-plain`).
- `infra/ansible/` — sanitized example Proxmox host playbook for early `vfio-pci` binding and `/dev/shm` setup.
- `scripts/run-qemu.sh` — local QEMU + OVMF + `ivshmem-plain` smoke test.
- `scripts/make-esp-image.sh` — rootless raw FAT32 UEFI ESP image builder (`esp.img`) for Proxmox VE.

## Run Locally (QEMU + OVMF)

Prerequisites: `rustup target add x86_64-unknown-uefi`, `qemu-system-x86_64`, OVMF (`/usr/share/OVMF/OVMF_CODE_4M.fd`), and `mtools`.

```bash
./scripts/run-qemu.sh
```

## Build a Proxmox ESP Image

```bash
# Without firmware blobs (PCIe + GB202 probe + ivshmem ping-pong)
./scripts/make-esp-image.sh --out /tmp/chaos-blackwell-esp.img

# With local NVIDIA firmware staged into /EFI/NVIDIA/
./scripts/make-esp-image.sh --out /tmp/chaos-blackwell-esp.img --fw-dir /path/to/local/nvidia-fw
```

## Licensing and Legal Boundaries

- Clean-room MIT source code only.
- Do not commit NVIDIA firmware (`gsp_*.bin`, `fmc.bin`), compiled `.cubin` artifacts, or model weights.
- Keep private Proxmox inventories, PCIe bus addresses, hostnames, and state files in a private repository.
