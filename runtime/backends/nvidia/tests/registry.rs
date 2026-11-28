// =============================================================================
// File: registry.rs
// Description: The module map, bound refusals, launch checks, card lock, arena and events on a real
//              card. Ignored by default (a GPU process); run with `--ignored --test-threads=1`.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arena, Arg, Driver, ModuleMap, ModuleRefusal};
use tenta_backend_nvidia::kernel::{
    ArgKind, KernArg, KernelBounds, LaunchConfig, LaunchRefusal, ModuleImage, PtxKernelDescriptor,
    Target,
};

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

fn descriptor(max_registers: Option<u32>, max_local: u32) -> (PtxKernelDescriptor, ModuleImage) {
    let image = ModuleImage::new(VECTOR_ADD.to_string());
    let args = [
        ("a", ArgKind::Ptr),
        ("b", ArgKind::Ptr),
        ("c", ArgKind::Ptr),
        ("n", ArgKind::U32),
    ]
    .into_iter()
    .map(|(name, kind)| KernArg {
        name: name.to_string(),
        kind,
    })
    .collect();
    let bounds = KernelBounds {
        max_threads: 256,
        static_shared_bytes: 0,
        max_dynamic_shared_bytes: 0,
        max_local_bytes: max_local,
        max_registers,
        exact_block: None,
    };
    (
        PtxKernelDescriptor::new("vector_add".to_string(), Target::Sm86, args, bounds, &image),
        image,
    )
}

#[test]
#[ignore = "opens card 0"]
fn registry_loads_once_launches_checked_and_refuses_bounds() {
    let driver = Driver::load().unwrap();
    let card = driver.open(0).unwrap();
    let registry = ModuleMap::new();

    let (good, image) = descriptor(Some(32), 0);
    let kernel = registry.load(&card, &good, &image).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &kernel,
        &registry.load(&card, &good, &image).unwrap()
    ));
    assert_eq!(registry.len(), 1);

    let (tight, image) = descriptor(Some(4), 0);
    assert!(matches!(
        registry.load(&card, &tight, &image),
        Err(ModuleRefusal::Registers { max: 4, .. })
    ));
    assert_eq!(registry.len(), 1);

    let (_, other_image) = descriptor(Some(32), 0);
    let wrong = ModuleImage::new(format!("{}\n// changed\n", other_image.text()));
    assert!(matches!(
        registry.load(&card, &good, &wrong),
        Err(ModuleRefusal::ImageMismatch)
    ));

    let n = 4096usize;
    let (a, b, c) = (
        card.alloc(n * 4).unwrap(),
        card.alloc(n * 4).unwrap(),
        card.alloc(n * 4).unwrap(),
    );
    let ones: Vec<u8> = (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    a.write(&ones).unwrap();
    b.write(&ones).unwrap();
    let config = LaunchConfig {
        grid: [(n / 256) as u32, 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    };
    let args = [Arg::Ptr(&a), Arg::Ptr(&b), Arg::Ptr(&c), Arg::U32(n as u32)];

    let start = card.create_event().unwrap();
    let stop = card.create_event().unwrap();
    let stream = card
        .create_stream(tenta_backend_nvidia::driver::StreamKind::blocking())
        .unwrap();
    start.record(Some(&stream)).unwrap();
    kernel.launch(&config, &args, Some(&stream)).unwrap();
    stop.record(Some(&stream)).unwrap();
    stream.synchronize().unwrap();
    assert!(stop.elapsed_ms_since(&start).unwrap() >= 0.0);
    let mut got = vec![0u8; n * 4];
    c.read(&mut got).unwrap();
    assert!(got.chunks(4).all(|word| word == 2.0f32.to_le_bytes()));

    let wide = LaunchConfig {
        block: [512, 1, 1],
        ..config
    };
    assert!(matches!(
        kernel.launch(&wide, &args, None),
        Err(ModuleRefusal::Launch(
            LaunchRefusal::BlockExceedsMaxThreads { .. }
        ))
    ));
    assert!(matches!(
        kernel.launch(&config, &args[..3], None),
        Err(ModuleRefusal::ArgumentCount {
            given: 3,
            expected: 4
        })
    ));
    let bad = [Arg::Ptr(&a), Arg::Ptr(&b), Arg::Ptr(&c), Arg::U64(1)];
    assert!(matches!(
        kernel.launch(&config, &bad, None),
        Err(ModuleRefusal::ArgumentKind { index: 3, .. })
    ));
}

#[test]
#[ignore = "opens card 1"]
fn a_second_opener_of_a_held_card_is_refused_and_the_arena_hands_out_aligned_ranges() {
    let driver = Driver::load().unwrap();
    let card = driver.open(1).unwrap();
    let refused = driver.open(1).err().expect("second open is refused");
    assert_eq!(refused.call, "card-lock");

    let mut arena = Arena::new(&card, 1 << 20).unwrap();
    let first = arena.alloc(10, 256).unwrap().address();
    let second = arena.alloc(10, 256).unwrap().address();
    assert_eq!(first % 256, 0);
    assert_eq!(second - first, 256);
    assert!(arena.alloc(2 << 20, 16).is_err());
    arena.reset();
    assert_eq!(arena.used(), 0);
    drop(arena);
    drop(card);
    driver.open(1).expect("the lock is released with the card");
}
