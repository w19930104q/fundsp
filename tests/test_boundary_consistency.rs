use fundsp::buffer::BufferVec;
use fundsp::prelude::*;

fn fixed_pulse(length: usize) -> Vec<f32> {
    let mut samples = vec![0.0; length];
    samples[0] = 1.0;
    samples
}

fn run_mono_tick<U: AudioUnit>(mut unit: U, input: &[f32]) -> Vec<f32> {
    assert_eq!(unit.inputs(), 1);
    assert_eq!(unit.outputs(), 1);

    let mut output = [0.0_f32; 1];
    input
        .iter()
        .map(|&sample| {
            unit.tick(&[sample], &mut output);
            output[0]
        })
        .collect()
}

fn run_mono_blocks<U: AudioUnit>(mut unit: U, input: &[f32], block_size: usize) -> Vec<f32> {
    assert_eq!(unit.inputs(), 1);
    assert_eq!(unit.outputs(), 1);

    let mut input_buffer = BufferVec::new(1);
    let mut output_buffer = BufferVec::new(1);
    let mut output = Vec::with_capacity(input.len());
    let mut start = 0;

    while start < input.len() {
        let size = core::cmp::min(block_size, input.len() - start);
        for i in 0..size {
            input_buffer.set_f32(0, i, input[start + i]);
        }

        unit.process(
            size,
            &input_buffer.buffer_ref(),
            &mut output_buffer.buffer_mut(),
        );
        output.extend_from_slice(&output_buffer.channel_f32(0)[..size]);
        start += size;
    }

    output
}

fn make_loop_pulse_sequencer() -> Sequencer {
    let loop_period = 64.0 / DEFAULT_SR;
    let mut sequencer = Sequencer::new(0, 1, ReplayMode::Loop(loop_period));
    sequencer.push(
        0.0,
        loop_period,
        Fade::Smooth,
        0.0,
        0.0,
        Box::new(impulse::<U1>()),
    );
    sequencer.set_sample_rate(DEFAULT_SR);
    sequencer
}

fn run_generator_tick(mut sequencer: Sequencer, length: usize) -> Vec<f32> {
    let mut output = [0.0_f32; 1];
    (0..length)
        .map(|_| {
            sequencer.tick(&[], &mut output);
            output[0]
        })
        .collect()
}

fn run_generator_blocks(mut sequencer: Sequencer, length: usize, block_size: usize) -> Vec<f32> {
    let input_buffer = BufferVec::new(0);
    let mut output_buffer = BufferVec::new(1);
    let mut output = Vec::with_capacity(length);
    let mut start = 0;

    while start < length {
        let size = core::cmp::min(block_size, length - start);
        sequencer.process(
            size,
            &input_buffer.buffer_ref(),
            &mut output_buffer.buffer_mut(),
        );
        output.extend_from_slice(&output_buffer.channel_f32(0)[..size]);
        start += size;
    }

    output
}

#[test]
fn sequencer_loop_fixed_pulse_matches_sample_reference_for_every_block_length() {
    const LENGTH: usize = 256;
    let reference = run_generator_tick(make_loop_pulse_sequencer(), LENGTH);

    for block_size in 1..=MAX_BUFFER_SIZE {
        let actual = run_generator_blocks(make_loop_pulse_sequencer(), LENGTH, block_size);

        assert_eq!(actual.len(), LENGTH);
        assert_eq!(actual, reference, "block size {block_size}");
        assert_eq!(actual.first(), reference.first(), "first sample");
        assert_eq!(actual.last(), reference.last(), "last sample");
    }
}

#[test]
fn oversampler_fixed_pulse_matches_sample_reference_for_every_block_length() {
    let input = fixed_pulse(256);
    let reference = run_mono_tick(oversample(pass()), &input);

    for block_size in 1..=MAX_BUFFER_SIZE {
        let actual = run_mono_blocks(oversample(pass()), &input, block_size);

        assert_eq!(actual.len(), input.len());
        assert_eq!(actual, reference, "block size {block_size}");
        assert_eq!(actual.first(), reference.first(), "first sample");
        assert_eq!(actual.last(), reference.last(), "last sample");
    }
}
