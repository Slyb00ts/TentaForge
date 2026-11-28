// =============================================================================
// File: vector_add.rs
// Description: The driver milestone on real cards: a hand-written PTX vector add launched through
//              the driver layer on every card, bit-exact against a host add, then a peer copy.
//              Ignored by default (a GPU process); run with `--ignored`, one test at a time.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver};

const VECTOR_ADD: &str = r#"
.version 7.8
.target sm_86
.address_size 64

.visible .entry vector_add(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u32 n
)
{
    .reg .pred %p;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p, %r5, %r1;
    @%p bra done;
    mul.wide.u32 %rd4, %r5, 4;
    add.s64 %rd5, %rd1, %rd4;
    add.s64 %rd6, %rd2, %rd4;
    add.s64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    add.rn.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;
done:
    ret;
}
"#;

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn inputs(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 65536.0 - 128.0
        })
        .collect()
}

#[test]
#[ignore = "opens every NVIDIA card"]
fn vector_add_is_bit_exact_on_every_card() {
    let driver = Driver::load().expect("libcuda loads");
    let count = driver.device_count().expect("device count");
    assert!(count >= 1);
    let n = 1_000_003usize;
    let (a, b) = (inputs(n, 1), inputs(n, 2));
    let expected: Vec<u8> = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| (x + y).to_le_bytes())
        .collect();
    for ordinal in 0..count {
        eprintln!("opening card {ordinal}");
        let card = driver.open(ordinal).expect("open");
        let module = card.load_ptx(VECTOR_ADD).expect("module loads");
        let function = module.function("vector_add").expect("entry");
        let attributes = function.attributes().expect("attributes");
        assert_eq!(attributes.local_bytes, 0);
        let (da, db, dc) = (
            card.alloc(n * 4).unwrap(),
            card.alloc(n * 4).unwrap(),
            card.alloc(n * 4).unwrap(),
        );
        da.write(&bytes_of(&a)).unwrap();
        db.write(&bytes_of(&b)).unwrap();
        dc.fill(0).unwrap();
        function
            .launch(
                [n.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&da),
                    Arg::Ptr(&db),
                    Arg::Ptr(&dc),
                    Arg::U32(n as u32),
                ],
                None,
            )
            .expect("launch");
        card.synchronize().expect("synchronize");
        let mut got = vec![0u8; n * 4];
        dc.read(&mut got).unwrap();
        assert!(
            got == expected,
            "card {ordinal} ({}) differs",
            card.info().name
        );
        eprintln!(
            "card {ordinal} {} sm_{}{} regs={} ok",
            card.info().name,
            card.info().compute_capability.0,
            card.info().compute_capability.1,
            attributes.registers
        );
    }
}

#[test]
#[ignore = "opens cards 0 and 1"]
fn peer_copy_is_bit_exact_and_measured() {
    let driver = Driver::load().expect("libcuda loads");
    assert!(driver.can_access_peer(0, 1).unwrap() && driver.can_access_peer(1, 0).unwrap());
    let (c0, c1) = (driver.open(0).unwrap(), driver.open(1).unwrap());
    c0.enable_peer_access(&c1).unwrap();
    c1.enable_peer_access(&c0).unwrap();
    let bytes = 256usize << 20;
    let source = c0.alloc(bytes).unwrap();
    let target = c1.alloc(bytes).unwrap();
    let pattern: Vec<u8> = (0..bytes)
        .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
        .collect();
    source.write(&pattern).unwrap();
    target.fill(0).unwrap();
    target.copy_from(&source, bytes).unwrap();
    let mut got = vec![0u8; bytes];
    target.read(&mut got).unwrap();
    assert!(got == pattern, "peer copy differs");
    let started = std::time::Instant::now();
    let rounds = 20;
    for _ in 0..rounds {
        target.copy_from(&source, bytes).unwrap();
    }
    c0.synchronize().unwrap();
    c1.synchronize().unwrap();
    let seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "0 -> 1: {:.2} GB/s",
        (bytes * rounds) as f64 / seconds / 1e9
    );
}

#[test]
fn a_missing_library_is_a_typed_refusal() {
    let error = Driver::load_from("libtenta-no-such-cuda.so.9")
        .err()
        .expect("must refuse");
    assert_eq!(error.call, "dlopen");
}
