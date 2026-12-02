terraform {
  required_version = ">= 1.8.0"

  required_providers {
    proxmox = {
      source  = "bpg/proxmox"
      version = "~> 0.78"
    }
  }
}

provider "proxmox" {
  endpoint  = var.proxmox_endpoint
  api_token = var.proxmox_api_token
  insecure  = var.proxmox_insecure
}

resource "proxmox_virtual_environment_vm" "chaos_blackwell" {
  name        = var.vm_name
  node_name   = var.proxmox_node
  vm_id       = var.vm_id
  description = "chaOS-sn-mc-blackwell bare-metal Blackwell inference unikernel"

  machine = "q35"
  bios    = "ovmf"
  on_boot = false
  started = var.vm_started

  cpu {
    cores = var.vm_cores
    type  = "host"
    numa  = true
  }

  memory {
    dedicated = var.vm_memory_mib
    floating  = 0
  }

  # OVMF variable store for UEFI boot.
  efi_disk {
    datastore_id = var.storage_pool
    type         = "4m"
  }

  # Tiny raw FAT32 ESP image holding /EFI/BOOT/BOOTX64.EFI.
  disk {
    datastore_id = var.storage_pool
    file_id      = var.esp_image_file_id
    interface    = "virtio0"
    size         = 1
    file_format  = "raw"
  }

  # COM1 serial console -> `qm terminal <vmid>`
  serial_device {}

  # Direct VFIO PCIe passthrough for RTX 5090 (dev) or RTX PRO 6000 (prod).
  hostpci {
    device = "hostpci0"
    id     = var.gpu_pci_address
    pcie   = true
    rombar = true
    xvga   = false
  }

  # Pass host-phys-bits=true so 32 GiB / 96 GiB ReBAR BAR1 maps cleanly,
  # and attach ivshmem-plain for lock-free host<->unikernel IPC.
  # Append a memory-backend-file + virtio-pmem device here for Milestone 4 weights.
  args = join(" ", [
    "-cpu host,host-phys-bits=true",
    "-object memory-backend-file,id=ivshm0,share=on,mem-path=${var.ivshmem_path},size=${var.ivshmem_size_mib}M",
    "-device ivshmem-plain,memdev=ivshm0",
  ])
}
