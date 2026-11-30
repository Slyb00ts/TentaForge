// =============================================================================
// File: whisper_attention.rs
// Description: The decode step's two attention roads against the fused definition `kv_attention_f16`, on the card the
//              test opens (any target): `kv_scores_f16` followed by `kv_attend_f16` (the keys spread over blocks, the
//              values through a `cp.async` ring) and `kv_attention_ring_f16` (the same in one launch, each thread
//              scoring its own positions). Every output bit for bit, for position counts around the 128-key and
//              64-position tile boundaries, several rows over several seats and heads, rows of different lengths.
//              Ignored by default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID cargo test -p tenta-backend-nvidia --test whisper_attention -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::whisper_kernels::{
    kv_attend_f16, kv_attend_launch_config, kv_attention_f16, kv_attention_launch_config,
    kv_attention_ring_f16, kv_scores_f16, kv_scores_launch_config,
};
use tenta_backend_nvidia::kernel::Target;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    if exponent <= 0 {
        return sign;
    }
    let rounded = (mantissa + 0x0fff + ((mantissa >> 13) & 1)) >> 13;
    sign | (((exponent as u32) << 10) + rounded) as u16
}

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
#[ignore = "opens card 0"]
fn the_split_and_the_one_launch_attention_are_the_fused_kernels_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let target = if card.info().compute_capability.0 >= 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
            .expect("loads")
    };
    let fused = load(kv_attention_f16(target, 64).unwrap());
    let scores_kernel = load(kv_scores_f16(target).unwrap());
    let attend = load(kv_attend_f16(target).unwrap());
    let ring = load(kv_attention_ring_f16(target).unwrap());
    let mut rng = Rng(0x1f83_d9ab_fb41_bd6b);
    let (heads, seats, positions) = (3usize, 3usize, 2048usize);
    let width = heads * 64;
    let slot_stride = positions * width;
    let keys: Vec<u8> = (0..seats * slot_stride)
        .flat_map(|_| half_bits(rng.unit(1.5)).to_le_bytes())
        .collect();
    let values: Vec<u8> = (0..seats * slot_stride)
        .flat_map(|_| half_bits(rng.unit(1.0)).to_le_bytes())
        .collect();
    let (kd, vd) = (
        card.alloc(keys.len()).unwrap(),
        card.alloc(values.len()).unwrap(),
    );
    kd.write(&keys).unwrap();
    vd.write(&values).unwrap();
    let lengths = [
        1usize, 2, 63, 64, 65, 127, 128, 129, 191, 448, 1023, 1500, 1537, 2047, 2048,
    ];
    let rows = lengths.len();
    let q: Vec<u8> = (0..rows * width)
        .flat_map(|_| rng.unit(2.0).to_le_bytes())
        .collect();
    let qd = card.alloc(q.len()).unwrap();
    qd.write(&q).unwrap();
    let slots: Vec<u32> = (0..rows).map(|r| (r % seats) as u32).collect();
    let lens: Vec<u32> = lengths.iter().map(|l| *l as u32).collect();
    let (sd, ld) = (card.alloc(rows * 4).unwrap(), card.alloc(rows * 4).unwrap());
    sd.write(&u32s(&slots)).unwrap();
    ld.write(&u32s(&lens)).unwrap();
    let scores = card.alloc(rows * heads * positions * 4).unwrap();
    let (want, got, got_ring) = (
        card.alloc(rows * width * 2).unwrap(),
        card.alloc(rows * width * 2).unwrap(),
        card.alloc(rows * width * 2).unwrap(),
    );
    want.fill(0xff).unwrap();
    got.fill(0x7f).unwrap();
    got_ring.fill(0x3f).unwrap();
    let scale = 0.125_f32;
    let (h, ss, st) = (heads as u32, slot_stride as u32, positions as u32);
    let c = kv_attention_launch_config(rows as u32, h).unwrap();
    fused
        .launch(
            &c,
            &[
                Arg::Ptr(&qd),
                Arg::Ptr(&kd),
                Arg::Ptr(&vd),
                Arg::Ptr(&sd),
                Arg::Ptr(&ld),
                Arg::Ptr(&want),
                Arg::U32(h),
                Arg::U32(ss),
                Arg::U32(scale.to_bits()),
            ],
            None,
        )
        .expect("fused");
    let c = kv_scores_launch_config(rows as u32, h, st).unwrap();
    scores_kernel
        .launch(
            &c,
            &[
                Arg::Ptr(&qd),
                Arg::Ptr(&kd),
                Arg::Ptr(&sd),
                Arg::Ptr(&ld),
                Arg::Ptr(&scores),
                Arg::U32(h),
                Arg::U32(ss),
                Arg::U32(st),
                Arg::U32(scale.to_bits()),
            ],
            None,
        )
        .expect("scores");
    let c = kv_attend_launch_config(rows as u32, h).unwrap();
    attend
        .launch(
            &c,
            &[
                Arg::Ptr(&vd),
                Arg::Ptr(&sd),
                Arg::Ptr(&ld),
                Arg::Ptr(&scores),
                Arg::Ptr(&got),
                Arg::U32(h),
                Arg::U32(ss),
                Arg::U32(st),
            ],
            None,
        )
        .expect("attend");
    let c = kv_attention_launch_config(rows as u32, h).unwrap();
    ring.launch(
        &c,
        &[
            Arg::Ptr(&qd),
            Arg::Ptr(&kd),
            Arg::Ptr(&vd),
            Arg::Ptr(&sd),
            Arg::Ptr(&ld),
            Arg::Ptr(&got_ring),
            Arg::U32(h),
            Arg::U32(ss),
            Arg::U32(scale.to_bits()),
        ],
        None,
    )
    .expect("ring");
    card.synchronize().unwrap();
    let read = |buffer: &tenta_backend_nvidia::driver::DeviceBuffer| {
        let mut bytes = vec![0u8; rows * width * 2];
        buffer.read(&mut bytes).unwrap();
        bytes
    };
    let (want, got, got_ring) = (read(&want), read(&got), read(&got_ring));
    for (r, length) in lengths.iter().enumerate() {
        let span = r * width * 2..(r + 1) * width * 2;
        assert_eq!(
            want[span.clone()],
            got[span.clone()],
            "the split pair, row {r}, {length} positions"
        );
        assert_eq!(
            want[span.clone()],
            got_ring[span],
            "the one launch, row {r}, {length} positions"
        );
    }
    eprintln!("{rows} rows of {heads} heads over {lengths:?} positions: bit-identical");
}
