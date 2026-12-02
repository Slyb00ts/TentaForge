// =============================================================================
// File: graph_globalavgpool_tree.rs
// Description: The fixed-order global average pool of the NVIDIA graph engine. The order is one tree of f32 additions that depends on the plane
//              alone (256 strided partial sums, a butterfly inside each warp, the eight warp sums in ascending order, one division), and it
//              is plain IEEE arithmetic, so it is the same on every architecture. The CPU tests pin the restatement of that tree to a
//              frozen digest; the card tests (ignored by default, a GPU process on card 0) hold the kernel bit-equal to the restatement,
//              and every plane bit-equal alone, inside any batch and at any position of it.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test graph_globalavgpool_tree -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use sha2::{Digest, Sha256};
use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    GLOBALAVGPOOL_THREADS, globalavgpool_f32,
};
use tenta_backend_nvidia::kernel::Target;

#[path = "support/globalavgpool_tree_reference.rs"]
mod reference;
use reference::{golden_cases, tree_mean};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Values of every magnitude from 2^-3 to 2^6 with both signs, so the order of the additions shows in the low bits; `specials` adds NaN, the
/// infinities, signed zeros and subnormals.
fn plane_values(rng: &mut Rng, count: usize, specials: bool) -> Vec<f32> {
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
    ];
    (0..count)
        .map(|i| {
            let r = rng.next();
            if specials && i % 97 == 5 {
                special[(r >> 8) as usize % special.len()]
            } else {
                let unit = (r >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
                unit * 2f32.powi((r >> 20) as i32 % 10 - 3)
            }
        })
        .collect()
}

const PLANE_SIZES: [usize; 11] = [1, 2, 31, 32, 255, 256, 257, 3600, 14_400, 57_600, 100_003];

fn digest(bits: impl IntoIterator<Item = u32>) -> String {
    let mut h = Sha256::new();
    for b in bits {
        h.update(b.to_le_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// **The restatement of the tree is frozen**: the digest of the means of one plane of every size in [`PLANE_SIZES`]. The tree is IEEE arithmetic
/// without a matrix unit, so one digest holds for every architecture (no per-capability table is needed, unlike the tensor-core Conv).
///
/// **Mutation.** Change the stride, the butterfly distances, the warp-sum order or the division and this digest changes.
#[test]
fn the_tree_restatement_is_frozen() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let means: Vec<u32> = PLANE_SIZES
        .iter()
        .map(|&n| tree_mean(&plane_values(&mut rng, n, false)).to_bits())
        .collect();
    assert_eq!(
        digest(means),
        "86df6cad55af9d601978d05af341bfb444fd18873c57ead7ef5556a3b131a893",
        "the fixed-order global average pool changed"
    );
}

/// **The worked example of the reduction definition** (evidence note, "reduction definition"): 512 elements, the first `2^24` and the other 511 equal to 1.0.
/// The serial row-major sum loses every `+1` (`2^24 + 1` rounds to `2^24`) and answers `32768.0` (`0x47000000`); the tree loses only the 1.0 of element 256
/// (partial 0 stays `2^24`), keeps the other 510 ones in partials of 2.0, and answers `32768.99609375` (`0x470000ff`); the binary64 mean is `32768.998046875`.
///
/// **Mutation.** Any other stride, pairing or combine order changes the tree's answer.
#[test]
fn the_worked_example_of_the_definition_holds() {
    let mut x = vec![1.0_f32; 512];
    x[0] = 16_777_216.0;
    assert_eq!(tree_mean(&x).to_bits(), 0x4700_00ff);
    let serial: f32 = x.iter().fold(0.0, |a, v| a + v) / 512.0;
    assert_eq!(serial.to_bits(), 0x4700_0000);
}

/// **The restatement answers the shared golden file** (`evidence/TF-P02-104/globalavgpool-reduction-golden.txt`, the file every backend's test reads): the
/// worked example, planes below, at and past the block width, subnormals, signed zeros, a NaN, one infinity, both infinities and an overflow.
///
/// **Mutation.** Any change of the order or of the division changes one of the long-plane rows; a changed special-value rule changes a short one.
#[test]
fn the_restatement_answers_the_shared_golden() {
    let cases = golden_cases();
    assert!(cases.len() >= 15);
    assert_eq!(
        cases.iter().filter(|case| case.subnormal).count(),
        2,
        "the cases that put subnormals through the sum carry the tag"
    );
    for case in cases.iter().filter(|case| !case.subnormal) {
        assert!(
            case.plane.iter().all(|v| !v.is_subnormal()),
            "{} has subnormal inputs but no `subnormal` tag",
            case.name
        );
    }
    for case in &cases {
        let got = tree_mean(&case.plane).to_bits();
        assert!(
            case.expected.holds(got),
            "{}: got {got:08x}, want {:?}",
            case.name,
            case.expected
        );
    }
}

fn upload(card: &std::sync::Arc<Card>, values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = card.alloc(bytes.len().max(16)).unwrap();
    buffer.write(&bytes).unwrap();
    buffer
}

fn pool(
    card: &std::sync::Arc<Card>,
    kernel: &tenta_backend_nvidia::driver::Function,
    x: &[f32],
    plane: usize,
) -> Vec<u32> {
    let planes = x.len() / plane;
    let input = upload(card, x);
    let out = card.alloc(planes * 4).unwrap();
    kernel
        .launch(
            [u32::try_from(planes).unwrap(), 1, 1],
            [GLOBALAVGPOOL_THREADS, 1, 1],
            0,
            &[
                Arg::Ptr(&input),
                Arg::Ptr(&out),
                Arg::U32(u32::try_from(plane).unwrap()),
                Arg::U32(u32::try_from(planes).unwrap()),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    let mut bytes = vec![0u8; planes * 4];
    out.read(&mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn open() -> (
    std::sync::Arc<Card>,
    tenta_backend_nvidia::driver::Function,
    Vec<std::sync::Arc<tenta_backend_nvidia::driver::LoadedModule>>,
) {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability)
        .expect("a card of a profile the backend has kernels for");
    let kernel = globalavgpool_f32(target, &[]).unwrap();
    let module = card.load_ptx(kernel.image.text()).unwrap();
    let function = module.function(&kernel.descriptor.name).unwrap();
    (card, function, vec![module])
}

/// **The kernel answers the restatement bit for bit** over every plane size, with and without NaN, infinities, signed zeros and subnormals.
///
/// **Mutation.** Any change of the kernel's stride, butterfly, warp-sum order or division (or of the restatement) fails the comparison.
#[test]
#[ignore = "opens card 0"]
fn the_kernel_answers_the_tree_restatement() {
    let (card, kernel, _keep) = open();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for specials in [false, true] {
        for &plane in &PLANE_SIZES {
            let planes = 5;
            let x: Vec<f32> = (0..planes)
                .flat_map(|_| plane_values(&mut rng, plane, specials))
                .collect();
            let got = pool(&card, &kernel, &x, plane);
            for (p, bits) in got.iter().enumerate() {
                let want = tree_mean(&x[p * plane..(p + 1) * plane]).to_bits();
                let same = *bits == want
                    || (f32::from_bits(*bits).is_nan() && f32::from_bits(want).is_nan());
                assert!(
                    same,
                    "plane {p} of size {plane} (specials {specials}): got {bits:08x}, want {want:08x}"
                );
            }
        }
    }
}

/// **The kernel answers the shared golden file** bit for bit (a NaN as a NaN), each case alone and all of them in one launch of equal-size groups.
///
/// **Mutation.** The same as for the restatement: a changed order, division or special-value rule fails a row.
#[test]
#[ignore = "opens card 0"]
fn the_kernel_answers_the_shared_golden() {
    let (card, kernel, _keep) = open();
    for case in golden_cases() {
        let got = pool(&card, &kernel, &case.plane, case.plane.len())[0];
        assert!(
            case.expected.holds(got),
            "{}: got {got:08x}, want {:?}",
            case.name,
            case.expected
        );
    }
}

/// **A plane's bits are the same alone, inside any batch and at any position.** The same planes run one a launch, as one launch of N planes, and in
/// a reversed order; every answer equals the plane's alone.
///
/// **Mutation.** Make the block count, the thread count or the stride depend on the plane count (or fold across planes) and a batch differs from the solo run.
#[test]
#[ignore = "opens card 0"]
fn a_plane_has_the_same_bits_alone_and_in_any_batch() {
    let (card, kernel, _keep) = open();
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    for &plane in &[31usize, 257, 3600, 57_600] {
        let count = 37;
        let planes: Vec<Vec<f32>> = (0..count)
            .map(|_| plane_values(&mut rng, plane, false))
            .collect();
        let solo: Vec<u32> = planes
            .iter()
            .map(|p| pool(&card, &kernel, p, plane)[0])
            .collect();
        let flat: Vec<f32> = planes.iter().flatten().copied().collect();
        assert_eq!(
            pool(&card, &kernel, &flat, plane),
            solo,
            "plane {plane}: batch of {count}"
        );
        let reversed: Vec<f32> = planes.iter().rev().flatten().copied().collect();
        let mut back = pool(&card, &kernel, &reversed, plane);
        back.reverse();
        assert_eq!(back, solo, "plane {plane}: reversed batch");
        for take in [2usize, 8, 24] {
            let head: Vec<f32> = planes[..take].iter().flatten().copied().collect();
            assert_eq!(
                pool(&card, &kernel, &head, plane),
                solo[..take],
                "plane {plane}: batch of {take}"
            );
        }
    }
}
