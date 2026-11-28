// =============================================================================
// File: held_once.rs
// Description: An assembled Piper voice holds each tensor once, and `PiperWeights::held_bytes` is what its values really
//              take of the heap: measured with a global allocator that counts the live bytes of this process.
// =============================================================================

//! The memory contract's C1.1 (`evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "The voice holds its
//! convolutions once"): `PiperWeights::assemble` kept each convolution's weight and bias in its `ConvWeights` *and* in
//! the plain tensors, so a backend that charged the rebuilt tensors once (the CPU voice's `copied_bytes`) held them twice.
//!
//! One test function only: the counter is process-wide, so nothing else may allocate while it measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};

use tenta_tts::weights::{ConvSpec, PiperWeights};

/// The bytes this process holds of the system allocator (allocated less freed).
static LIVE: AtomicI64 = AtomicI64::new(0);

struct LiveBytesAllocator;

fn signed(bytes: usize) -> i64 {
    i64::try_from(bytes).unwrap_or(i64::MAX)
}

// SAFETY-free by construction: this forwards to the system allocator and only adds a counter.
unsafe impl GlobalAlloc for LiveBytesAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(signed(layout.size()), Ordering::Relaxed);
        // SAFETY: the layout came from the caller and is forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(signed(layout.size()), Ordering::Relaxed);
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(signed(new_size) - signed(layout.size()), Ordering::Relaxed);
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static LIVE_BYTES_ALLOCATOR: LiveBytesAllocator = LiveBytesAllocator;

fn live() -> i64 {
    LIVE.load(Ordering::Relaxed)
}

/// What a voice may hold besides its values: its maps' nodes, names and dimensions (a few kilobytes here, against
/// megabytes of values, so a second copy of any convolution's tensor is past it many times over).
const BOOKKEEPING_BYTES: i64 = 64 << 10;

fn values(count: usize, seed: f32) -> Vec<f32> {
    (0..count).map(|i| seed + i as f32 * 0.25).collect()
}

fn spec(scope: &str, weight: &str, bias: Option<&str>, transposed: bool) -> ConvSpec {
    ConvSpec {
        scope: scope.to_owned(),
        weight: weight.to_owned(),
        bias: bias.map(str::to_owned),
        dilation: 1,
        pad: 1,
        stride: if transposed { 8 } else { 1 },
        groups: 1,
        transposed,
    }
}

/// The named tensors of a small voice: three convolutions of 1 MiB weights and their biases, the embedding and a norm.
fn named(shared_bias: bool) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut named = vec![
        ("sid".to_owned(), vec![4, 64], values(256, 1.0)),
        ("enc.norm.gamma".to_owned(), vec![64], values(64, 2.0)),
        ("w_pre".to_owned(), vec![256, 256, 4], values(262_144, 3.0)),
        ("w_post".to_owned(), vec![256, 256, 4], values(262_144, 4.0)),
        ("w_up".to_owned(), vec![256, 128, 8], values(262_144, 5.0)),
        ("b_pre".to_owned(), vec![256], values(256, 6.0)),
        ("b_up".to_owned(), vec![128], values(128, 7.0)),
    ];
    if !shared_bias {
        named.push(("b_post".to_owned(), vec![256], values(256, 8.0)));
    }
    named
}

fn specs(shared_bias: bool) -> Vec<ConvSpec> {
    vec![
        spec("/dec/conv_pre", "w_pre", Some("b_pre"), false),
        spec(
            "/dec/conv_post",
            "w_post",
            Some(if shared_bias { "b_pre" } else { "b_post" }),
            false,
        ),
        spec("/dec/ups.0", "w_up", Some("b_up"), true),
    ]
}

/// **An assembled voice holds each tensor once, and `held_bytes` is its values' real heap**: the live bytes the
/// assembly adds over its input are bookkeeping alone (the values move, none is copied), the voice's whole heap is
/// `held_bytes` and that bookkeeping, every convolution and named tensor reads its own values, and a convolution's
/// tensors are no longer among the plain ones. A bias two convolutions name is held by each, and counted twice.
///
/// **Mutation caught:** a convolution's weight or bias cloned out of the plain tensors and kept there too (the growth is
/// past the bound by megabytes), `held_bytes` counting a convolution's tensors once short or missing the plain tensors
/// (the heap is not it), a shared bias handed to only one convolution.
#[test]
fn an_assembled_voice_holds_each_tensor_once_and_held_bytes_is_its_heap() {
    for shared_bias in [false, true] {
        let input = named(shared_bias);
        let value_bytes: u64 = input
            .iter()
            .map(|(_, _, values)| (values.len() * size_of::<f32>()) as u64)
            .sum();
        let expected = input.clone();
        let table = specs(shared_bias);
        let before = live();
        let weights = PiperWeights::assemble(input, &table).expect("assembled");
        let after = live();
        // the input's vectors (the named list and its values) moved into the voice: what the assembly added is its maps
        let held = weights.held_bytes();
        let extra = if shared_bias {
            (256 * size_of::<f32>()) as u64
        } else {
            0
        };
        assert_eq!(
            held,
            value_bytes + extra,
            "held_bytes is the named values' bytes, a shared bias counted by each convolution that holds it"
        );
        assert!(
            after - before < BOOKKEEPING_BYTES + signed(extra as usize),
            "the assembly copied values: {} bytes past its input (shared bias {shared_bias})",
            after - before
        );
        for scope in ["/dec/conv_pre", "/dec/conv_post", "/dec/ups.0"] {
            let conv = weights.conv(scope).expect("the convolution");
            assert!(
                !weights.tensors.contains_key(&conv.weight_name),
                "{scope}: its weight is also a plain tensor"
            );
            if let Some(bias) = &conv.bias_name {
                assert!(
                    !weights.tensors.contains_key(bias),
                    "{scope}: its bias is also a plain tensor"
                );
            }
        }
        let find = |name: &str| {
            expected
                .iter()
                .find(|(n, _, _)| n == name)
                .map(|(_, _, v)| v.as_slice())
                .expect("an input tensor")
        };
        for (scope, weight, bias) in [
            ("/dec/conv_pre", "w_pre", "b_pre"),
            (
                "/dec/conv_post",
                "w_post",
                if shared_bias { "b_pre" } else { "b_post" },
            ),
            ("/dec/ups.0", "w_up", "b_up"),
        ] {
            let conv = weights.conv(scope).expect("the convolution");
            assert_eq!(conv.weight, find(weight), "{scope}: its weight's values");
            assert_eq!(
                conv.bias.as_deref(),
                Some(find(bias)),
                "{scope}: its bias's values"
            );
        }
        assert_eq!(weights.tensor("sid").expect("sid"), find("sid"));
        assert_eq!(
            weights.tensor("enc.norm.gamma").expect("the norm"),
            find("enc.norm.gamma")
        );
        assert_eq!(
            weights.dims.len(),
            expected.len(),
            "every tensor keeps its dimensions"
        );
        drop(expected);
        // the voice's whole heap: its values (held_bytes) and its bookkeeping
        let with_voice = live();
        drop(weights);
        let heap = with_voice - live();
        let held = signed(usize::try_from(held).expect("fits"));
        assert!(
            heap >= held && heap - held < BOOKKEEPING_BYTES,
            "the voice's heap {heap} is not its held bytes {held} and its bookkeeping"
        );
    }
    // a convolution of one scope twice, or a missing tensor, is refused
    let mut twice = specs(false);
    twice.push(spec("/dec/conv_pre", "w_post", None, false));
    assert!(PiperWeights::assemble(named(false), &twice).is_err());
    let missing = vec![spec("/dec/conv_pre", "w_absent", None, false)];
    assert!(PiperWeights::assemble(named(false), &missing).is_err());
}
