// =============================================================================
// File: graph_byte_table.rs
// Description: The two kernels that read a byte's value, on a real card (ADR-0045 amendment of 2026-11-30, the byte input): the lookup of a
//              port of bytes answers the planner's table for every byte of every channel, image after image, the table's bits untouched (a
//              NaN payload, a negative zero, a subnormal) and nothing stored past the last element; a Cast from a byte to `f32` answers
//              the byte's value. Ignored by default (a GPU process on card 0).
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test graph_byte_table -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    byte_table_f32, cast_f32, launch_config,
};
use tenta_backend_nvidia::kernel::Target;

/// The mark and the length of the band a result buffer carries past its last element.
const GUARD: f32 = -123_456.79;
const GUARD_BAND: usize = 1024;

/// The card's target by its compute capability, as a load takes it (`Target::of_capability`).
fn target_of(capability: (u32, u32)) -> Target {
    Target::of_capability(capability).expect("a card of a profile the backend has kernels for")
}

/// **The lookup answers `table[channel * 256 + byte]` for every element**, the channel an element's plane within its image: batches of one and
/// three images, three channels and one, planes that are no multiple of a block (and one of a single byte), every byte value in every channel.
/// The table's bits come back as they are: a NaN with a payload, a negative zero, a subnormal and an infinity are planted in it.
///
/// **Mutation.** Read channel 0's table for every channel, count the channel over the whole batch instead of within an image, read the byte as
/// a word, or store past the last element: an assertion fails.
#[test]
#[ignore = "opens the card"]
fn the_lookup_answers_the_table_for_every_byte_of_every_channel() {
    let card = Driver::load().expect("the driver").open(0).expect("a card");
    let kernel =
        byte_table_f32(target_of(card.info().compute_capability), &[]).expect("the kernel");
    let module = card.load_ptx(kernel.image.text()).expect("loaded");
    let function = module
        .function(&kernel.descriptor.name)
        .expect("the function");
    let mut state = 0x5eed_0b17_e5f0_0d01_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (images, channels, plane) in [
        (1_usize, 3_usize, 37 * 53_usize),
        (3, 3, 257),
        (2, 1, 300),
        (2, 3, 1),
        (1, 3, 960 * 960),
    ] {
        // a table of distinct bit patterns, with the values arithmetic would disturb planted in every channel
        let mut table: Vec<u32> = (0..channels * 256).map(|_| next() as u32).collect();
        for channel in 0..channels {
            table[channel * 256 + 7] = 0x7fc0_1234 + channel as u32;
            table[channel * 256 + 8] = 0x8000_0000;
            table[channel * 256 + 9] = 0x0000_0001 + channel as u32;
            table[channel * 256 + 10] = 0xff80_0000;
        }
        let total = images * channels * plane;
        // every byte value in every channel where the plane holds them, pseudo-random past that
        let bytes: Vec<u8> = (0..total)
            .map(|at| {
                let within = at % plane;
                if within < 256 {
                    within as u8
                } else {
                    (next() >> 56) as u8
                }
            })
            .collect();
        let x = card.alloc(total.max(16)).expect("the bytes");
        x.write(&bytes).expect("written");
        let table_bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let on_card = card.alloc(table_bytes.len()).expect("the table");
        on_card.write(&table_bytes).expect("written");
        let guarded: Vec<u8> = std::iter::repeat_n(GUARD.to_le_bytes(), total + GUARD_BAND)
            .flatten()
            .collect();
        let out = card.alloc(guarded.len()).expect("the result");
        out.write(&guarded).expect("written");
        let args = [
            Arg::Ptr(&x),
            Arg::Ptr(&out),
            Arg::Ptr(&on_card),
            Arg::U32(plane as u32),
            Arg::U32(channels as u32),
            Arg::U32(total as u32),
        ];
        let cfg = launch_config(total as u64).expect("a launch");
        function
            .launch(cfg.grid, cfg.block, 0, &args, None)
            .expect("launched");
        card.synchronize().expect("done");
        let mut back = vec![0_u8; guarded.len()];
        out.read(&mut back).expect("read");
        let got: Vec<u32> = back
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for (at, byte) in bytes.iter().enumerate() {
            let channel = (at / plane) % channels;
            assert_eq!(
                got[at],
                table[channel * 256 + usize::from(*byte)],
                "{images} images, {channels} channels, plane {plane}: element {at} (channel {channel}, byte {byte})"
            );
        }
        assert!(
            got[total..].iter().all(|bits| *bits == GUARD.to_bits()),
            "{images} images, {channels} channels, plane {plane}: a store past the last element"
        );
    }
}

/// **A Cast from a byte to `f32` answers the byte's value** (decision 5): 0.0 and 1.0 for a bool, as before, and 2.0 to 255.0 for any other
/// byte; the three other casts between the byte and `f32` still answer a bool.
///
/// **Mutation.** Answer 1.0 for any byte that is not zero: the bytes from 2 fail.
#[test]
#[ignore = "opens the card"]
fn a_cast_from_a_byte_answers_the_bytes_value() {
    let card = Driver::load().expect("the driver").open(0).expect("a card");
    let target = target_of(card.info().compute_capability);
    let bytes: Vec<u8> = (0..=u8::MAX).chain([0, 1, 2, 128, 255]).collect();
    let total = bytes.len();
    let run = |from: u32, to: u32, input: &[u8], width: usize| -> Vec<u8> {
        let kernel = cast_f32(target, from, to, &[]).expect("the kernel");
        let module = card.load_ptx(kernel.image.text()).expect("loaded");
        let function = module
            .function(&kernel.descriptor.name)
            .expect("the function");
        let x = card.alloc(input.len().max(16)).expect("the input");
        x.write(input).expect("written");
        let out = card.alloc((total * width).max(16)).expect("the result");
        let args = [Arg::Ptr(&x), Arg::Ptr(&out), Arg::U32(total as u32)];
        let cfg = launch_config(total as u64).expect("a launch");
        function
            .launch(cfg.grid, cfg.block, 0, &args, None)
            .expect("launched");
        card.synchronize().expect("done");
        let mut back = vec![0_u8; total * width];
        out.read(&mut back).expect("read");
        back
    };
    let values = run(100, 66, &bytes, 4);
    for (byte, chunk) in bytes.iter().zip(values.as_chunks::<4>().0) {
        assert_eq!(
            u32::from_le_bytes(*chunk),
            f32::from(*byte).to_bits(),
            "byte {byte}"
        );
    }
    // a byte cast to the bool byte is 0 or 1, and a float cast to it is whether it is not zero (a NaN is)
    let bools = run(100, 100, &bytes, 1);
    for (byte, got) in bytes.iter().zip(&bools) {
        assert_eq!(*got, u8::from(*byte != 0), "byte {byte} as a bool");
    }
    let floats: Vec<f32> = bytes
        .iter()
        .enumerate()
        .map(|(at, byte)| match at % 5 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::NAN,
            3 => f32::from(*byte) - 100.5,
            _ => f32::MIN_POSITIVE,
        })
        .collect();
    let float_bytes: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
    let as_bool = run(66, 100, &float_bytes, 1);
    for (value, got) in floats.iter().zip(&as_bool) {
        assert_eq!(*got, u8::from(*value != 0.0), "{value} as a bool");
    }
}
