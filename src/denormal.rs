//! Denormal prevention and scoped floating-point environment restoration.

/// MXCSR value that enables flush-to-zero and denormals-are-zero.
///
/// All exception masks remain set and the rounding mode is nearest-even.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const DENORMAL_MXCSR: u32 = 0x9fc0;

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse"),
    all(target_arch = "x86", target_feature = "sse")
))]
#[inline]
#[allow(deprecated)]
unsafe fn set_mxcsr(value: u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
    {
        // SAFETY: The caller supplies a value saved from or supported by MXCSR.
        unsafe { core::arch::x86_64::_mm_setcsr(value) };
    }
    #[cfg(all(target_arch = "x86", target_feature = "sse"))]
    {
        // SAFETY: The caller supplies a value saved from or supported by MXCSR.
        unsafe { core::arch::x86::_mm_setcsr(value) };
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse"),
    all(target_arch = "x86", target_feature = "sse")
))]
#[inline]
#[allow(deprecated)]
unsafe fn get_mxcsr() -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
    {
        // SAFETY: Reading MXCSR is a supported x86 SSE control-register read.
        unsafe { core::arch::x86_64::_mm_getcsr() }
    }
    #[cfg(all(target_arch = "x86", target_feature = "sse"))]
    {
        // SAFETY: Reading MXCSR is a supported x86 SSE control-register read.
        unsafe { core::arch::x86::_mm_getcsr() }
    }
}

/// Attempt to set processor flags to prevent denormals.
///
/// This changes the floating-point environment for the current thread until
/// the caller changes it again. For processing scopes that must not leak the
/// environment to unrelated code, use [`DenormalGuard`] instead.
#[inline]
pub fn prevent_denormals() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // Treat denormals as zero while enabling all interrupt masks.
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "sse"),
            all(target_arch = "x86", target_feature = "sse")
        ))]
        // SAFETY: The MXCSR write only changes floating-point flush and
        // exception-mask controls supported by the current x86 target.
        unsafe {
            set_mxcsr(DENORMAL_MXCSR);
        }
    }
}

/// Scoped denormal prevention that restores the previous thread environment.
///
/// Create a guard immediately before running audio processing. The guard saves
/// the current MXCSR on x86/x86_64, enables FTZ/DAZ for the processing scope,
/// and restores the saved value when it is dropped. Restoration also happens
/// when processing unwinds due to a panic.
///
/// On architectures without the relevant x86 floating-point controls, the
/// guard is a zero-sized no-op.
#[must_use = "the floating-point environment is restored when this guard is dropped"]
#[derive(Debug)]
pub struct DenormalGuard {
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse"),
        all(target_arch = "x86", target_feature = "sse")
    ))]
    previous_mxcsr: u32,
}

impl Default for DenormalGuard {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DenormalGuard {
    /// Save the current floating-point environment and enable denormal
    /// flushing for the guard's lifetime.
    #[inline]
    pub fn new() -> Self {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "sse"),
            all(target_arch = "x86", target_feature = "sse")
        ))]
        {
            // SAFETY: Reading MXCSR is safe on an x86 target with SSE. The
            // following write uses the same supported control register and
            // the saved value is restored by `Drop`.
            let previous_mxcsr = unsafe { get_mxcsr() };
            prevent_denormals();
            Self { previous_mxcsr }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse"),
            all(target_arch = "x86", target_feature = "sse")
        )))]
        {
            Self {}
        }
    }
}

impl Drop for DenormalGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "sse"),
            all(target_arch = "x86", target_feature = "sse")
        ))]
        {
            // SAFETY: `previous_mxcsr` was obtained from the same MXCSR and
            // restoring it returns the thread to its environment at guard entry.
            unsafe { set_mxcsr(self.previous_mxcsr) };
        }
    }
}
