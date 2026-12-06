//! Regression tests for restoration of the thread floating-point environment.

#![allow(deprecated)]

use fundsp::audiounit::AudioUnit;
use fundsp::buffer::BufferVec;
use fundsp::prelude32::*;

#[cfg(target_arch = "x86_64")]
fn read_mxcsr() -> u32 {
    unsafe { core::arch::x86_64::_mm_getcsr() }
}

#[cfg(target_arch = "x86")]
fn read_mxcsr() -> u32 {
    unsafe { core::arch::x86::_mm_getcsr() }
}

#[cfg(target_arch = "x86_64")]
fn write_mxcsr(value: u32) {
    unsafe { core::arch::x86_64::_mm_setcsr(value) };
}

#[cfg(target_arch = "x86")]
fn write_mxcsr(value: u32) {
    unsafe { core::arch::x86::_mm_setcsr(value) };
}

/// A runtime subnormal multiplication whose bit pattern changes when FTZ/DAZ
/// is enabled. `black_box` prevents the optimizer from evaluating it at compile
/// time.
#[inline(never)]
fn fixed_subnormal_bits() -> u32 {
    let sample = core::hint::black_box(f32::from_bits(0x0000_0001));
    let scale = core::hint::black_box(1.0_f32);
    core::hint::black_box(sample * scale).to_bits()
}

fn snapshot_other_filters() -> Vec<u32> {
    let inputs = [
        0.0_f32,
        1.0e-7,
        f32::from_bits(0x0000_0001),
        -f32::from_bits(0x0000_0001),
        0.001,
        -0.001,
        0.01,
        -0.01,
        0.1,
        -0.1,
        0.5,
        -0.5,
    ];

    let factories: Vec<Box<dyn FnMut() -> Box<dyn AudioUnit>>> = vec![
        Box::new(|| Box::new(lowpass_hz(1200.0, 1.0))),
        Box::new(|| Box::new(highpass_hz(1200.0, 1.0))),
        Box::new(|| Box::new(bandpass_hz(1200.0, 1.0))),
        Box::new(|| Box::new(bell_hz(1000.0, 1.0, 2.0))),
        Box::new(|| Box::new(flowpass_hz(Softsign(1.0), 1000.0, 1.0))),
    ];

    let mut bits = Vec::new();
    for mut make_node in factories {
        let mut node = make_node();
        node.set_sample_rate(44_100.0);
        node.allocate();
        for input in inputs {
            bits.push(node.filter_mono(input).to_bits());
        }
    }
    bits
}

#[test]
fn feedback_restores_original_float_environment_and_bit_patterns() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    write_mxcsr(0x1f80);

    let subnormal_before = fixed_subnormal_bits();
    let filters_before = snapshot_other_filters();

    let mut input = BufferVec::new(1);
    let mut output = BufferVec::new(1);
    input.set_f32(0, 0, 0.25);

    // Construct all nodes before capturing the processing baseline so ordinary
    // coefficient setup does not contribute sticky exception flags.
    let mut feedback = feedback(pass());
    let mut feedback2 = feedback2(pass(), lowpass_hz(1000.0, 1.0));
    let mut feedback_unit = FeedbackUnit::new(0.0, Box::new(pass()));

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let mxcsr_before_processing = read_mxcsr();

    let _ = feedback.tick(&Frame::from([0.25_f32]));
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    assert_eq!(read_mxcsr(), mxcsr_before_processing);

    feedback.process(8, &input.buffer_ref(), &mut output.buffer_mut());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    assert_eq!(read_mxcsr(), mxcsr_before_processing);

    let _ = feedback2.tick(&Frame::from([0.25_f32]));
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    assert_eq!(read_mxcsr(), mxcsr_before_processing);

    feedback2.process(8, &input.buffer_ref(), &mut output.buffer_mut());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    assert_eq!(read_mxcsr(), mxcsr_before_processing);

    let mut sample = [0.0_f32; 1];
    feedback_unit.tick(&[0.25_f32], &mut sample);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    assert_eq!(read_mxcsr(), mxcsr_before_processing);

    feedback_unit.process(8, &input.buffer_ref(), &mut output.buffer_mut());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let mxcsr_after = read_mxcsr();
        assert_eq!(mxcsr_after, mxcsr_before_processing);
        // Bits 6..15 are DAZ, exception masks, rounding and FTZ. The default
        // test environment has none of FTZ/DAZ enabled.
        assert_eq!(mxcsr_after & 0xffc0, 0x1f80);
    }

    let subnormal_after = fixed_subnormal_bits();
    assert_eq!(
        subnormal_after, subnormal_before,
        "fixed subnormal calculation changed after feedback processing"
    );

    let filters_after = snapshot_other_filters();
    assert_eq!(
        filters_after, filters_before,
        "unrelated filter output bits changed after feedback processing"
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn constructing_feedback_does_not_change_mxcsr() {
    let loopback = lowpass_hz(1000.0, 1.0);
    write_mxcsr(0x1f80);
    let original = read_mxcsr();

    let _feedback = feedback(pass());
    let _feedback2 = feedback2(pass(), loopback);
    let _unit = FeedbackUnit::new(0.0, Box::new(pass()));

    // Ignore sticky exception flags in bits 0..5; construction must not change
    // the persistent flush, rounding or exception-mask controls.
    assert_eq!(read_mxcsr() & 0xffc0, original & 0xffc0);
}

#[test]
fn denormal_guard_restores_custom_environment() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // A distinctive value that still has all exception masks enabled and
        // uses nearest-even rounding.
        write_mxcsr(0x1f80);
        let original = read_mxcsr();

        {
            let _guard = fundsp::denormal::DenormalGuard::new();
            assert_ne!(read_mxcsr() & 0x8040, 0);
        }

        assert_eq!(read_mxcsr(), original);
    }
}
