//! Phase 1 placeholder for the Ring-0 Mistral 5 NemoChonk (`CHNC4MX4`) engine.
//!
//! Full GDP linear-attention, DSA sparse-MQA, latent-shortcut MXFP4 MoE, wide-residual,
//! MoE MTP, and Pixtral ViT execution lands in Phase 2/3.

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::BlackwellRuntime;
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::nemochonk::{KERNEL_MAGIC, KERNEL_VERSION};

pub struct NemoChonkEngine {
    pub rt: BlackwellRuntime,
}

impl NemoChonkEngine {
    pub fn new(
        rt: BlackwellRuntime,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        kernel_bundle_bytes: &[u8],
    ) -> Result<Self, ExecError> {
        if kernel_bundle_bytes.len() < 16 || &kernel_bundle_bytes[0..8] != &KERNEL_MAGIC {
            return Err(ExecError::MissingStaticInfo);
        }
        let ver = u32::from_le_bytes(
            kernel_bundle_bytes[8..12]
                .try_into()
                .map_err(|_| ExecError::MissingStaticInfo)?,
        );
        if ver != KERNEL_VERSION {
            return Err(ExecError::MissingStaticInfo);
        }
        kprintln!("[nc]   NemoChonkEngine Phase 1 placeholder initialized (Phase 2 kernels pending)");
        Ok(Self { rt })
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
