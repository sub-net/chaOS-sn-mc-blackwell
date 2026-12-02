variable "proxmox_endpoint" {
  description = "Proxmox VE API URL (for example, https://pve.example.internal:8006/)"
  type        = string
}

variable "proxmox_api_token" {
  description = "Proxmox API token in user@realm!tokenid=secret format"
  type        = string
  sensitive   = true
}

variable "proxmox_insecure" {
  description = "Skip TLS verification (set false when using a trusted CA)"
  type        = bool
  default     = false
}

variable "proxmox_node" {
  description = "Proxmox VE node name"
  type        = string
}

variable "vm_id" {
  description = "Proxmox VM ID"
  type        = number
  default     = 6000
}

variable "vm_name" {
  description = "Proxmox VM name"
  type        = string
  default     = "chaos-blackwell"
}

variable "vm_started" {
  description = "Whether the VM starts immediately after apply"
  type        = bool
  default     = false
}

variable "vm_cores" {
  description = "vCPU count dedicated to the unikernel"
  type        = number
  default     = 4
}

variable "vm_memory_mib" {
  description = "Guest RAM in MiB (1 GiB hugepages recommended for PLE tables)"
  type        = number
  default     = 4096
}

variable "storage_pool" {
  description = "Proxmox datastore ID for EFI disk and ESP image"
  type        = string
  default     = "local-lvm"
}

variable "esp_image_file_id" {
  description = "Proxmox storage file ID of the raw FAT32 ESP image containing BOOTX64.EFI"
  type        = string
}

variable "gpu_pci_address" {
  description = "Host PCIe BDF of the RTX 5090 (dev) or RTX PRO 6000 (prod), e.g. 0000:01:00.0"
  type        = string
}

variable "ivshmem_path" {
  description = "Host shared-memory file backing ivshmem-plain"
  type        = string
  default     = "/dev/shm/chaos-blackwell-ipc"
}

variable "ivshmem_size_mib" {
  description = "Size of the ivshmem-plain backing file in MiB"
  type        = number
  default     = 16
}
