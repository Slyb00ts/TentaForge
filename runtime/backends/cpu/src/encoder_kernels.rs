// =============================================================================
// File: encoder_kernels.rs
// Description: Independent production CPU matrix, normalization and attention kernels for verified resident encoders, using bounded caller-owned arrays and deterministic row reductions.
// Example: product(&weights, columns, &inputs, rows, &mut outputs)?;
// =============================================================================

use std::io;

use std::sync::{Mutex, OnceLock, PoisonError};

use tenta_cpu_simd::{FusedKernel, Isa, WorkerPool};

/// The threads the reference attention spawns (the production kernels run on the process's shared pool and spawn none).
#[cfg(test)]
const MAX_WORKERS: usize = 32;
/// A product with fewer multiply-adds than this runs on the calling thread (a pool hand-off costs about as much as it saves).
const THREAD_MIN_MACS: usize = 262144;
/// The stack of each thread the reference attention spawns.
#[cfg(test)]
const WORKER_STACK_BYTES: usize = 256 * 1024;

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

#[cfg(test)]
thread_local! {
    /// The kernel set a test forced on this thread ([`at_kernel_set`]).
    static FORCED_KERNEL_SET: std::cell::Cell<Option<Isa>> = const { std::cell::Cell::new(None) };
}

/// **The kernel set the CPU encoders dispatch to**: [`Isa::configured`], or, inside a test's [`at_kernel_set`] on the calling
/// thread, the set it names. Every encoder kernel reads it on the thread that hands its work to the pool, never inside a pool
/// task, so a forced set reaches every task of the call.
pub(crate) fn kernel_isa() -> Isa {
    #[cfg(test)]
    if let Some(isa) = FORCED_KERNEL_SET.with(std::cell::Cell::get) {
        return isa;
    }
    Isa::configured()
}

/// Runs `body` with this thread's encoder kernels dispatching to `isa` (a set of [`Isa::kernel_sets`]): the test road that
/// holds every kernel set of the machine to one answer.
#[cfg(test)]
pub(crate) fn at_kernel_set<R>(isa: Isa, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<Isa>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED_KERNEL_SET.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(FORCED_KERNEL_SET.with(|cell| cell.replace(Some(isa))));
    body()
}

fn extent(rows: usize, columns: usize) -> io::Result<usize> {
    rows.checked_mul(columns)
        .ok_or_else(|| invalid("CPU encoder extent overflow"))
}

/// **One output of a product**: eight lane sums `acc + w * x`, each a fused multiply-add (one rounding), added as `((0+1)+(2+3))+((4+5)+(6+7))`, then
/// the tail columns fused one at a time. The scalar body's `mul_add` is the fused operation too (a libm `fmaf` where the build has no FMA), so the AVX2/FMA
/// and AVX-512 bodies, whose lanes are the same eight sums, answer the scalar body's bits; the tests compare them.
struct Dot<'a> {
    w: &'a [f32],
    x: &'a [f32],
}

impl Dot<'_> {
    fn finish(sums: [f32; 8], w: &[f32], x: &[f32]) -> f32 {
        let whole = w.len() / 8 * 8;
        let mut value = ((sums[0] + sums[1]) + (sums[2] + sums[3]))
            + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
        for (&w, &x) in w[whole..].iter().zip(&x[whole..]) {
            value = w.mul_add(x, value);
        }
        value
    }
}

impl FusedKernel for Dot<'_> {
    type Output = f32;

    fn scalar(self) -> f32 {
        let mut sums = [0.0_f32; 8];
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            for j in 0..8 {
                sums[j] = wx[j].mul_add(xx[j], sums[j]);
            }
        }
        Self::finish(sums, self.w, self.x)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) -> f32 {
        let (mut low, mut high) = (token.f32x4_splat(0.0), token.f32x4_splat(0.0));
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            let (w0, w1) = wx.split_at(4);
            let (x0, x1) = xx.split_at(4);
            let (Some(w0), Some(w1), Some(x0), Some(x1)) = (
                w0.first_chunk::<4>(),
                w1.first_chunk::<4>(),
                x0.first_chunk::<4>(),
                x1.first_chunk::<4>(),
            ) else {
                continue;
            };
            low = token.f32x4_fused_mul_add(token.f32x4_load(w0), token.f32x4_load(x0), low);
            high = token.f32x4_fused_mul_add(token.f32x4_load(w1), token.f32x4_load(x1), high);
        }
        let (l, h) = (low.to_array(), high.to_array());
        Self::finish(
            [l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]],
            self.w,
            self.x,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) -> f32 {
        let lanes = token.avx2();
        let mut acc = lanes.f32x8_splat(0.0);
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            acc = token.f32x8_fused_mul_add(lanes.f32x8_load(wx), lanes.f32x8_load(xx), acc);
        }
        Self::finish(acc.to_array(), self.w, self.x)
    }

    // eight lanes of a sixteen-lane register (the rest zero): the same eight sums
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) -> f32 {
        let mut acc = token.f32x16_splat(0.0);
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            acc = token
                .f32x16_load_partial(wx)
                .fused_mul_add(token.f32x16_load_partial(xx), acc);
        }
        let lanes = acc.to_array();
        Self::finish(
            [
                lanes[0], lanes[1], lanes[2], lanes[3], lanes[4], lanes[5], lanes[6], lanes[7],
            ],
            self.w,
            self.x,
        )
    }
}

/// Row-major W times row-major input rows. Each output keeps the same column reduction order.
pub(crate) fn product(
    weights: &[f32],
    columns: usize,
    inputs: &[f32],
    rows: usize,
    outputs: &mut [f32],
) -> io::Result<()> {
    if columns == 0
        || !weights.len().is_multiple_of(columns)
        || inputs.len() != extent(rows, columns)?
    {
        return Err(invalid("CPU encoder matrix/input geometry"));
    }
    let width = weights.len() / columns;
    if width == 0 || outputs.len() != extent(rows, width)? {
        return Err(invalid("CPU encoder product output geometry"));
    }
    let outputs_total = outputs.len();
    let isa = kernel_isa();
    if outputs_total.saturating_mul(columns) < THREAD_MIN_MACS {
        for (index, destination) in outputs.iter_mut().enumerate() {
            let (row, output) = (index / width, index % width);
            let x = &inputs[row * columns..(row + 1) * columns];
            let w = &weights[output * columns..(output + 1) * columns];
            *destination = isa.dispatch_fused(Dot { w, x });
        }
    } else if rows == 1 {
        // one token: `width` outputs to share, each weight row read once; runs of consecutive outputs, several a participant of the shared pool so a slow one
        // does not hold the rest
        let run = width
            .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
            .max(8);
        let pieces: Vec<Mutex<&mut [f32]>> = outputs.chunks_mut(run).map(Mutex::new).collect();
        WorkerPool::global()
            .lease_for_rows(width.saturating_mul(columns), 1)
            .run(pieces.len(), &|task| {
                let mut into = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
                let first = task * run;
                for (offset, destination) in into.iter_mut().enumerate() {
                    let w = &weights[(first + offset) * columns..(first + offset + 1) * columns];
                    *destination = isa.dispatch_fused(Dot { w, x: inputs });
                }
            });
    } else {
        tiled(weights, columns, inputs, rows, width, outputs, isa);
    }
    if any_nonfinite(outputs) {
        return Err(invalid("CPU encoder product is nonfinite"));
    }
    Ok(())
}

/// A block of weight rows decoded to `f32`: `decode(first, count, into)` fills `into` (`count` rows of the product's columns) with outputs `first..first + count`.
pub(crate) type RowDecoder<'a> = dyn Fn(usize, usize, &mut [f32]) -> io::Result<()> + Sync + 'a;

/// **Decode and multiply in one pass** over the same product as [`product`]: a task decodes its block of weight rows once into its own slice of `scratch`
/// (a few rows, so the block stays in the first-level cache) and multiplies it with every input row, so no whole `f32` plane exists and the decode is spread
/// over the shared pool with the multiply. The decoded values are the ones a whole-plane decode writes and every output is the same ordered `Dot`, so the bits
/// are `product` over the decoded plane. `scratch` holds at least one weight row; the participants used are as many slices of the tile as it holds (at most 8).
pub(crate) fn product_decoding(
    decode: &RowDecoder<'_>,
    width: usize,
    columns: usize,
    inputs: &[f32],
    rows: usize,
    outputs: &mut [f32],
    scratch: &mut [f32],
) -> io::Result<()> {
    if columns == 0 || width == 0 || inputs.len() != extent(rows, columns)? {
        return Err(invalid("CPU encoder matrix/input geometry"));
    }
    if outputs.len() != extent(rows, width)? {
        return Err(invalid("CPU encoder product output geometry"));
    }
    let participants = tenta_cpu_simd::pool::MAX_PARTICIPANTS;
    let (l1, _) = cache_bytes();
    // the block of weight rows: 8 (16 where the first level holds that many beside an input row), fewer where the scratch holds fewer or the product has
    // too few blocks for the participants to balance on
    let mut block = (if l1 / 2 / columns.saturating_mul(4).max(1) >= 16 {
        16
    } else {
        8
    })
    .min(width)
    .min(scratch.len() / columns);
    if block == 0 {
        return Err(invalid("CPU encoder decode scratch"));
    }
    while block > 2 && width.div_ceil(block) < participants * 4 {
        block /= 2;
    }
    let answers_rows = (TILE_ANSWERS / block).clamp(1, rows);
    let isa = kernel_isa();
    let failure: Mutex<Option<io::Error>> = Mutex::new(None);
    let sink = Mutex::new(&mut *outputs);
    let task = |index: usize, weights: &mut &mut [f32]| {
        if failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
        {
            return;
        }
        let first = index * block;
        let count = block.min(width - first);
        let decoded = &mut weights[..count * columns];
        if let Err(error) = decode(first, count, decoded) {
            failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(error);
            return;
        }
        let decoded: &[f32] = decoded;
        let mut answers = [0.0_f32; TILE_ANSWERS];
        let mut row0 = 0;
        while row0 < rows {
            let row1 = (row0 + answers_rows).min(rows);
            for row in row0..row1 {
                let x = &inputs[row * columns..(row + 1) * columns];
                for (output, w) in decoded.chunks_exact(columns).enumerate() {
                    answers[(row - row0) * count + output] = isa.dispatch_fused(Dot { w, x });
                }
            }
            let mut into = sink.lock().unwrap_or_else(PoisonError::into_inner);
            for row in row0..row1 {
                let from = (row - row0) * count;
                into[row * width + first..row * width + first + count]
                    .copy_from_slice(&answers[from..from + count]);
            }
            drop(into);
            row0 = row1;
        }
    };
    let tasks = width.div_ceil(block);
    let mut slots: Vec<&mut [f32]> = scratch
        .chunks_mut(block * columns)
        .filter(|slice| slice.len() == block * columns)
        .take(participants)
        .collect();
    if outputs_macs(rows, width, columns) < THREAD_MIN_MACS {
        for index in 0..tasks {
            task(index, &mut slots[0]);
        }
    } else {
        WorkerPool::global()
            .lease_for_rows(outputs_macs(rows, width, columns), rows)
            .run_with_scratch(tasks, &mut slots, &task)
            .map_err(|_| invalid("CPU encoder decode scratch"))?;
    }
    if let Some(error) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        return Err(error);
    }
    if any_nonfinite(outputs) {
        return Err(invalid("CPU encoder product is nonfinite"));
    }
    Ok(())
}

fn outputs_macs(rows: usize, width: usize, columns: usize) -> usize {
    rows.saturating_mul(width).saturating_mul(columns)
}

/// The largest tile (rows times outputs) a task keeps its answers in.
const TILE_ANSWERS: usize = 1024;

/// What the cores of this machine hold: the first-level data cache and the second level, in bytes, from the Linux cache description of CPU 0 (the
/// smallest level a core can count on), else from CPUID on x86-64, else the smallest sizes a current core has.
fn cache_bytes() -> (usize, usize) {
    static SIZES: OnceLock<(usize, usize)> = OnceLock::new();
    *SIZES.get_or_init(|| {
        let (mut l1, mut l2) = (32 * 1024, 256 * 1024);
        // x86-64 hosts without a sysfs cache description (Windows) ask the processor itself
        #[cfg(target_arch = "x86_64")]
        if let Some((from_cpuid_l1, from_cpuid_l2)) =
            tenta_cpu_simd::cpuid_cache::core_cache_sizes()
        {
            (l1, l2) = (from_cpuid_l1, from_cpuid_l2);
        }
        for index in 0..8 {
            let dir = format!("/sys/devices/system/cpu/cpu0/cache/index{index}");
            let read = |name: &str| std::fs::read_to_string(format!("{dir}/{name}")).ok();
            let (Some(level), Some(kind), Some(size)) = (read("level"), read("type"), read("size"))
            else {
                continue;
            };
            let size = size.trim();
            let bytes = size
                .strip_suffix('K')
                .and_then(|n| n.parse::<usize>().ok().map(|n| n << 10))
                .or_else(|| {
                    size.strip_suffix('M')
                        .and_then(|n| n.parse::<usize>().ok().map(|n| n << 20))
                })
                .or_else(|| size.parse().ok());
            match (level.trim(), kind.trim(), bytes) {
                ("1", "Data", Some(b)) if b > 0 => l1 = b,
                ("2", _, Some(b)) if b > 0 => l2 = b,
                _ => {}
            }
        }
        (l1, l2)
    })
}

/// How many outputs and rows one task of a many-row product takes, from the data: the weight rows of a tile are read from memory once and reused by every row of
/// the tile, so the tile holds 8 weight rows (16 where half the first level holds that many beside an input row) and as many input rows as the second level keeps
/// beside them; the tile then shrinks (rows first) until the product has enough tiles for the participants to balance on.
fn tile_shape(
    rows: usize,
    width: usize,
    columns: usize,
    participants: usize,
    l1: usize,
    l2: usize,
) -> (usize, usize) {
    let row_bytes = columns.saturating_mul(4).max(1);
    // weight rows that fit half of the first level (a power of two), but never fewer than 8: below that a row is reread more than it is reused, and a tile too big for
    // the first level still reuses its rows from the second (measured flat from 8 to 32 outputs a tile)
    let by_l1 = if l1 / 2 / row_bytes >= 16 { 16 } else { 8 };
    let outputs = by_l1.min(width);
    // the weight tile stays in the second level while the tile's input rows stream through it
    let weight_tile = outputs * row_bytes;
    let by_l2 = (l2.saturating_sub(weight_tile) / row_bytes).max(1);
    let mut tile_rows = by_l2.min(TILE_ANSWERS / outputs).min(rows).max(1);
    // enough tiles to balance: at least four a participant, as the old cut had
    let tiles = |r: usize| rows.div_ceil(r) * width.div_ceil(outputs);
    while tile_rows > 4 && tiles(tile_rows) < participants * 4 {
        tile_rows = tile_rows.div_ceil(2);
    }
    (outputs, tile_rows.max(1))
}

/// Many rows: tiles of `outputs` weight rows times `rows` input rows, each output the same ordered `Dot` as ever.
fn tiled(
    weights: &[f32],
    columns: usize,
    inputs: &[f32],
    rows: usize,
    width: usize,
    outputs: &mut [f32],
    isa: Isa,
) {
    let (l1, l2) = cache_bytes();
    let (ob, rb) = tile_shape(
        rows,
        width,
        columns,
        tenta_cpu_simd::pool::MAX_PARTICIPANTS,
        l1,
        l2,
    );
    tiled_with(weights, columns, inputs, rows, width, outputs, isa, ob, rb);
}

#[allow(clippy::too_many_arguments)]
fn tiled_with(
    weights: &[f32],
    columns: usize,
    inputs: &[f32],
    rows: usize,
    width: usize,
    outputs: &mut [f32],
    isa: Isa,
    ob: usize,
    rb: usize,
) {
    let (ocount, rcount) = (width.div_ceil(ob), rows.div_ceil(rb));
    // a block of rows is one contiguous piece of the answers; the tiles of one block fill their columns of it
    let blocks: Vec<Mutex<&mut [f32]>> = outputs.chunks_mut(rb * width).map(Mutex::new).collect();
    WorkerPool::global()
        .lease_for_rows(outputs_macs(rows, width, columns), rows)
        .run(ocount * rcount, &|task| {
            let (block, o0) = (task % rcount, task / rcount * ob);
            let (r0, o1) = (block * rb, (o0 + ob).min(width));
            let r1 = (r0 + rb).min(rows);
            let mut answers = [0.0_f32; TILE_ANSWERS];
            let span = o1 - o0;
            for row in r0..r1 {
                let x = &inputs[row * columns..(row + 1) * columns];
                for output in o0..o1 {
                    let w = &weights[output * columns..(output + 1) * columns];
                    answers[(row - r0) * span + (output - o0)] = isa.dispatch_fused(Dot { w, x });
                }
            }
            let mut into = blocks[block].lock().unwrap_or_else(PoisonError::into_inner);
            for row in r0..r1 {
                let from = (row - r0) * span;
                into[(row - r0) * width + o0..(row - r0) * width + o1]
                    .copy_from_slice(&answers[from..from + span]);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **[`attention_bytes`] is what [`attention`] allocates at its peak**, measured by the lib tests' allocator (run alone):
    /// rows on both sides of the threaded threshold, heads of widths that are and are not a multiple of eight, local and
    /// whole windows.
    #[test]
    #[ignore = "counts every thread's allocations: run alone"]
    fn the_attentions_figure_is_its_allocations() {
        use crate::ffi::allocation_meter::{PAGE, mark, peak_since};
        for (rows, heads, kv_heads, head_dim) in [
            (1_usize, 4_usize, 4_usize, 64_usize),
            (17, 4, 4, 64),
            (64, 4, 4, 64),
            (513, 4, 4, 64),
            (1_100, 8, 2, 128),
            (4_096, 4, 1, 256),
            (300, 3, 3, 20),
        ] {
            let query = vec![0.01_f32; rows * heads * head_dim];
            let key = vec![0x2000_u16; rows * kv_heads * head_dim];
            let value = key.clone();
            let mut into = vec![0.0_f32; query.len()];
            let shape = Attention {
                rows,
                query_heads: heads,
                kv_heads,
                head_dim,
                radius: None,
                bidirectional: true,
                scale: 0.125,
            };
            for _ in 0..5 {
                attention(&query, &key, &value, shape, &mut into).expect("warm-up");
            }
            let mut measured = Vec::new();
            for _ in 0..3 {
                let before = mark();
                attention(&query, &key, &value, shape, &mut into).expect("attention");
                measured.push(peak_since(before));
            }
            println!("tenta-cpu attention rows={rows} runs={measured:?}");
            let measured = measured.into_iter().max().unwrap_or(0);
            let priced =
                attention_bytes(rows, heads * head_dim, kv_heads * head_dim, head_dim, PAGE)
                    .expect("figure");
            println!("tenta-cpu attention rows={rows} measured={measured} priced={priced}");
            assert!(measured <= priced, "{rows} rows: {measured} > {priced}");
        }
    }

    /// **Every body of the dot has the scalar body's bits**, for each length around the eight-column step and values that round differently fused and
    /// separate (the body the machine picks, the AVX2/FMA one and the AVX-512 one where present).
    #[test]
    fn the_vector_dots_have_the_scalar_bits() {
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(0x3f00_0000 | (seed >> 9)) * if seed & 0x100 == 0 { 1.0 } else { -3.0e3 }
        };
        let isa = Isa::configured();
        for columns in (1..70).chain([255, 256, 257, 1024, 1025]) {
            let w: Vec<f32> = (0..columns).map(|_| next()).collect();
            let x: Vec<f32> = (0..columns).map(|_| next()).collect();
            let want = Dot { w: &w, x: &x }.scalar().to_bits();
            assert_eq!(
                isa.dispatch_fused(Dot { w: &w, x: &x }).to_bits(),
                want,
                "{columns}"
            );
            #[cfg(target_arch = "x86_64")]
            if let Some(token) = isa.avx2_fma() {
                assert_eq!(
                    Dot { w: &w, x: &x }.avx2_fma(token).to_bits(),
                    want,
                    "avx2 {columns}"
                );
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(token) = isa.avx512() {
                assert_eq!(
                    Dot { w: &w, x: &x }.avx512(token).to_bits(),
                    want,
                    "avx512 {columns}"
                );
            }
        }
    }

    /// Times `product` on an encoder-sized matrix (1024 outputs of 1024 columns, 32 tokens): the dispatched dot against the scalar body's `fmaf`.
    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture product_timing"]
    fn product_timing() {
        let (columns, width, rows) = (1024_usize, 1024_usize, 32_usize);
        let w: Vec<f32> = (0..columns * width)
            .map(|i| (i % 97) as f32 * 0.01 - 0.4)
            .collect();
        let x: Vec<f32> = (0..columns * rows)
            .map(|i| (i % 89) as f32 * 0.02 - 0.9)
            .collect();
        let mut out = vec![0.0_f32; width * rows];
        for _ in 0..3 {
            product(&w, columns, &x, rows, &mut out).unwrap();
        }
        let started = std::time::Instant::now();
        for _ in 0..20 {
            product(&w, columns, &x, rows, &mut out).unwrap();
        }
        println!(
            "dispatched product: {:.2} ms",
            started.elapsed().as_secs_f64() * 1e3 / 20.0
        );
        let mut one = vec![0.0_f32; width];
        let started = std::time::Instant::now();
        for _ in 0..50 {
            product(&w, columns, &x[..columns], 1, &mut one).unwrap();
        }
        println!(
            "dispatched product, one token: {:.3} ms",
            started.elapsed().as_secs_f64() * 1e3 / 50.0
        );
        let started = std::time::Instant::now();
        let mut sink = 0.0_f32;
        for r in 0..rows {
            for o in 0..width {
                sink += Dot {
                    w: &w[o * columns..(o + 1) * columns],
                    x: &x[r * columns..(r + 1) * columns],
                }
                .scalar();
            }
        }
        println!(
            "scalar bodies, one thread: {:.2} ms ({sink})",
            started.elapsed().as_secs_f64() * 1e3
        );
        let shape = Attention {
            rows: 128,
            query_heads: 16,
            kv_heads: 8,
            head_dim: 64,
            radius: None,
            bidirectional: true,
            scale: 0.125,
        };
        let query: Vec<f32> = (0..128 * 16 * 64)
            .map(|i| (i % 91) as f32 * 0.02 - 0.9)
            .collect();
        let half: Vec<u16> = (0..128 * 8 * 64)
            .map(|i| tenta_quant::f32_to_fp16((i % 83) as f32 * 0.03 - 1.2))
            .collect();
        let mut got = vec![0.0_f32; query.len()];
        for (name, reference) in [("attention", false), ("attention reference", true)] {
            let started = std::time::Instant::now();
            for _ in 0..10 {
                if reference {
                    attention_reference(&query, &half, &half, shape, &mut got).unwrap();
                } else {
                    attention(&query, &half, &half, shape, &mut got).unwrap();
                }
            }
            println!(
                "{name} (128 rows, 16 heads of 64): {:.2} ms",
                started.elapsed().as_secs_f64() * 1e3 / 10.0
            );
        }
    }

    /// **The participants a pass leases change no bit** (the one-order rule: no kernel, tile, split or sum order depends on the participant count). Every pass family the encoders make — the f32 product,
    /// the integer product, RMS norm, the f32 to half conversion, the residual add and attention — runs on inputs big enough to be cut across the pool, with 1, 2, 3, 5, 8, 12 and 16 participants
    /// forced (above eight, half from each L3 domain), and each family's output digest is the same at every count. The pool grants what the machine has, so a small box runs the same counts with
    /// fewer helpers; the digests must still agree.
    #[test]
    fn the_participants_change_no_bit() {
        const COUNTS: [usize; 7] = [1, 2, 3, 5, 8, 12, 16];
        fn digest(values: &[f32]) -> u64 {
            values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, v| {
                (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
            })
        }
        let mut seed = 0x6d2b_79f5_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 3.0
        };
        // the f32 product: 3 input rows over 1,500 outputs of 1,031 columns
        let (columns, width, rows) = (1031_usize, 1500_usize, 3_usize);
        let w: Vec<f32> = (0..columns * width).map(|_| next()).collect();
        let x: Vec<f32> = (0..columns * rows).map(|_| next()).collect();
        // norm and add over rows wide enough to cut
        let wide: Vec<f32> = (0..1024 * 300).map(|_| next()).collect();
        let weight: Vec<f32> = (0..1024).map(|_| next().abs() + 0.5).collect();
        let other: Vec<f32> = (0..wide.len()).map(|_| next()).collect();
        // half conversion above the pool's cut
        let halves_from: Vec<f32> = (0..(1 << 16) + 123).map(|_| next() * 1000.0).collect();
        // attention: a bidirectional windowed shape with grouped heads
        let shape = Attention {
            rows: 131,
            query_heads: 8,
            kv_heads: 2,
            head_dim: 128,
            radius: Some(31),
            bidirectional: true,
            scale: 0.17,
        };
        let query: Vec<f32> = (0..131 * 8 * 128).map(|_| next()).collect();
        let mut half = || -> Vec<u16> {
            (0..131 * 2 * 128)
                .map(|_| tenta_quant::f32_to_fp16(next()))
                .collect()
        };
        let (key, value) = (half(), half());
        let mut reference: Option<[u64; 5]> = None;
        for count in COUNTS {
            let digests = with_participants(count, || {
                let mut product_out = vec![0.0_f32; width * rows];
                product(&w, columns, &x, rows, &mut product_out).unwrap();
                let mut normed = wide.clone();
                normalize(&mut normed, 1024, Some(&weight), 1e-6).unwrap();
                let mut sum = wide.clone();
                add_rows(&mut sum, &other);
                let mut halves = vec![0_u16; halves_from.len()];
                to_half(&mut halves, &halves_from);
                let halves_as_f32: Vec<f32> = halves.iter().map(|h| f32::from(*h)).collect();
                let mut attended = vec![0.0_f32; query.len()];
                attention(&query, &key, &value, shape, &mut attended).unwrap();
                [
                    digest(&product_out),
                    digest(&normed),
                    digest(&sum),
                    digest(&halves_as_f32),
                    digest(&attended),
                ]
            });
            match &reference {
                None => reference = Some(digests),
                Some(first) => assert_eq!(&digests, first, "{count} participants"),
            }
        }
    }

    /// A product of any row count is the same bits however it is cut across workers: one token, a few, and many, against a plain loop of dots.
    #[test]
    fn the_cut_across_workers_changes_no_bit() {
        let (columns, width) = (1031_usize, 1500_usize);
        let w: Vec<f32> = (0..columns * width)
            .map(|i| ((i * 31 % 101) as f32 - 50.0) * 0.013)
            .collect();
        for rows in [1_usize, 2, 3, 17] {
            let x: Vec<f32> = (0..columns * rows)
                .map(|i| ((i * 17 % 83) as f32 - 40.0) * 0.021)
                .collect();
            let mut got = vec![0.0_f32; width * rows];
            product(&w, columns, &x, rows, &mut got).unwrap();
            for r in 0..rows {
                for o in 0..width {
                    let want = Dot {
                        w: &w[o * columns..(o + 1) * columns],
                        x: &x[r * columns..(r + 1) * columns],
                    }
                    .scalar();
                    assert_eq!(
                        got[r * width + o].to_bits(),
                        want.to_bits(),
                        "{rows} {r} {o}"
                    );
                }
            }
        }
    }

    /// **A tiled product has the plain loop's bits**: every output is the same ordered `Dot`, whatever the tile (forced shapes, ragged edges, one row, odd
    /// sizes, columns around the eight-column step) and whatever `product` itself picks.
    #[test]
    fn tiling_changes_no_bit_against_the_plain_loop() {
        let mut seed = 0x1234_5678_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(0x3f00_0000 | (seed >> 9)) * if seed & 0x100 == 0 { 1.0 } else { -7.0 }
        };
        let isa = Isa::configured();
        let shapes = [
            (1, 1, 1),
            (1, 40, 9),
            (2, 7, 8),
            (3, 33, 17),
            (5, 64, 1031),
            (16, 20, 64),
            (17, 129, 255),
            (31, 50, 1000),
            (64, 257, 513),
            (120, 100, 700),
            (257, 9, 130),
        ];
        for (rows, width, columns) in shapes {
            let w: Vec<f32> = (0..width * columns).map(|_| next()).collect();
            let x: Vec<f32> = (0..rows * columns).map(|_| next()).collect();
            let mut want = vec![0.0_f32; rows * width];
            for row in 0..rows {
                for output in 0..width {
                    want[row * width + output] = isa.dispatch_fused(Dot {
                        w: &w[output * columns..(output + 1) * columns],
                        x: &x[row * columns..(row + 1) * columns],
                    });
                }
            }
            let mut got = vec![0.0_f32; rows * width];
            product(&w, columns, &x, rows, &mut got).unwrap();
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "product {rows}x{width}x{columns}"
            );
            for (ob, rb) in [(1, 1), (4, 16), (8, 3), (16, 64), (width, rows), (3, 5)] {
                let (ob, rb) = (ob.min(width), rb.min(rows));
                if ob * rb > TILE_ANSWERS {
                    continue;
                }
                got.fill(f32::NAN);
                tiled_with(&w, columns, &x, rows, width, &mut got, isa, ob, rb);
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "tile {ob}x{rb} of {rows}x{width}x{columns}"
                );
            }
        }
    }

    /// **Decoding inside the product has the decoded plane's bits**: for every shape, scratch from one weight row to a whole plane, and a decode that fails.
    #[test]
    fn decoding_inside_the_product_changes_no_bit() {
        let mut seed = 0x0bad_cafe_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(0x3f00_0000 | (seed >> 9)) * if seed & 0x100 == 0 { 1.0 } else { -5.0 }
        };
        for (rows, width, columns) in [
            (1, 1, 1),
            (1, 40, 9),
            (1, 3000, 130),
            (2, 7, 8),
            (3, 33, 17),
            (17, 129, 255),
            (64, 257, 513),
            (120, 600, 700),
            (300, 40, 1100),
        ] {
            let w: Vec<f32> = (0..width * columns).map(|_| next()).collect();
            let x: Vec<f32> = (0..rows * columns).map(|_| next()).collect();
            let mut want = vec![0.0_f32; rows * width];
            product(&w, columns, &x, rows, &mut want).unwrap();
            let decode = |first: usize, count: usize, into: &mut [f32]| {
                assert_eq!(into.len(), count * columns);
                into.copy_from_slice(&w[first * columns..(first + count) * columns]);
                Ok(())
            };
            for scratch_rows in [1, 3, 20, width] {
                let mut scratch = vec![f32::NAN; scratch_rows.min(width) * columns];
                let mut got = vec![f32::NAN; rows * width];
                product_decoding(&decode, width, columns, &x, rows, &mut got, &mut scratch)
                    .unwrap();
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{rows}x{width}x{columns} scratch {scratch_rows}"
                );
            }
            let failing = |first: usize, _: usize, _: &mut [f32]| {
                if first > 0 {
                    Err(invalid("decode failed"))
                } else {
                    Ok(())
                }
            };
            let mut scratch = vec![0.0_f32; 2 * columns];
            let mut got = vec![0.0_f32; rows * width];
            let answer =
                product_decoding(&failing, width, columns, &x, rows, &mut got, &mut scratch);
            assert_eq!(answer.is_err(), width > 2, "{rows}x{width}x{columns}");
            assert!(
                product_decoding(&decode, width, columns, &x, rows, &mut got, &mut []).is_err()
            );
        }
    }

    /// **The row-wise passes keep their bits when cut across the pool**: RMS norm, rotary (the per-position sine and cosine shared by the heads) and the gates
    /// against the plain one-thread loops, for sizes below and above the threshold.
    #[test]
    fn row_wise_passes_have_the_plain_loops_bits() {
        let mut seed = 0x5eed_1234_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(0x3f00_0000 | (seed >> 9)) * if seed & 0x100 == 0 { 1.0 } else { -2.0 }
        };
        for (rows, width) in [(1, 64), (3, 100), (40, 128), (257, 96), (700, 128)] {
            let data: Vec<f32> = (0..rows * width).map(|_| next()).collect();
            let weight: Vec<f32> = (0..width).map(|_| next()).collect();
            let mut got = data.clone();
            normalize(&mut got, width, Some(&weight), 1e-6).unwrap();
            let mut want = data.clone();
            for row in want.chunks_exact_mut(width) {
                let sum: f64 = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let inverse = (sum / width as f64 + f64::from(1e-6_f32)).sqrt().recip() as f32;
                for (j, x) in row.iter_mut().enumerate() {
                    *x *= inverse * weight[j];
                }
            }
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "norm {rows}x{width}"
            );
            for split in [false, true] {
                let heads = 4;
                let head_dim = width / heads;
                let rates: Vec<f64> = (0..head_dim / 2)
                    .map(|p| 1.0e4_f64.powf(-2.0 * p as f64 / head_dim as f64))
                    .collect();
                let wide = rows * 4 * head_dim;
                let base: Vec<f32> = (0..wide).map(|_| next()).collect();
                let mut got = base.clone();
                rotate(&mut got, heads, head_dim, &rates, split).unwrap();
                let mut want = base.clone();
                for (position, row) in want.chunks_exact_mut(heads * head_dim).enumerate() {
                    for head in row.chunks_exact_mut(head_dim) {
                        for (pair, &rate) in rates.iter().enumerate() {
                            let first = if split { pair } else { pair * 2 };
                            let second = if split { pair + rates.len() } else { first + 1 };
                            let (sin, cos) = (position as f64 * rate).sin_cos();
                            let (left, right) = (f64::from(head[first]), f64::from(head[second]));
                            head[first] = (left * cos - right * sin) as f32;
                            head[second] = (left * sin + right * cos) as f32;
                        }
                    }
                }
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "rotary {rows}x{width} {split}"
                );
            }
            for kind in [GatedActivation::Gelu, GatedActivation::Silu] {
                let other: Vec<f32> = (0..rows * width).map(|_| next()).collect();
                let mut got = data.clone();
                gated(&mut got, &other, kind).unwrap();
                for ((g, &d), &o) in got.iter().zip(&data).zip(&other) {
                    let a = if kind == GatedActivation::Gelu {
                        gelu(d)
                    } else {
                        d / (1.0 + (-d).exp())
                    };
                    assert_eq!(g.to_bits(), (a * o).to_bits(), "gate {rows}x{width}");
                }
            }
        }
    }

    /// The tile the data asks for holds its weights beside an input row in the first level, never exceeds the answers it keeps, and leaves the participants tiles
    /// to balance on when the product is big enough.
    #[test]
    fn the_tile_follows_the_data() {
        for (rows, width, columns) in [
            (120, 3072, 1024),
            (120, 1024, 3072),
            (2, 8, 16),
            (500, 768, 1152),
            (1000, 50, 20000),
        ] {
            let (ob, rb) = tile_shape(rows, width, columns, 8, 64 << 10, 512 << 10);
            assert!(
                ob >= 1 && ob <= width && rb >= 1 && rb <= rows,
                "{rows} {width} {columns}"
            );
            assert!(ob * rb <= TILE_ANSWERS);
        }
        let (ob, rb) = tile_shape(120, 3072, 1024, 8, 64 << 10, 512 << 10);
        assert!(120usize.div_ceil(rb) * 3072usize.div_ceil(ob) >= 32);
    }

    #[test]
    fn products_preserve_row_order_and_the_eight_column_tail() {
        let weights: Vec<f32> = (1..=18).map(|n| n as f32).collect();
        let mut inputs = vec![1.0; 18];
        inputs[9..].fill(-2.0);
        let mut answer = [0.0; 4];
        product(&weights, 9, &inputs, 2, &mut answer).expect("product");
        assert_eq!(answer, [45.0, 126.0, -90.0, -252.0]);
        let mut reversed = vec![-2.0; 18];
        reversed[9..].fill(1.0);
        product(&weights, 9, &reversed, 2, &mut answer).expect("reversed");
        assert_eq!(answer, [-90.0, -252.0, 45.0, 126.0]);
        assert!(product(&weights, 9, &inputs[..17], 2, &mut answer).is_err());
    }

    #[test]
    fn inclusive_sliding_radius_and_causal_edges_use_actual_fp16_values() {
        let key = [0_u16; 5];
        let value = [0x3c00_u16, 0x4000, 0x4200, 0x4400, 0x4500];
        let mut answer = [0.0; 5];
        let shape = Attention {
            rows: 5,
            query_heads: 1,
            kv_heads: 1,
            head_dim: 1,
            radius: Some(1),
            bidirectional: true,
            scale: 1.0,
        };
        attention(&[0.0; 5], &key, &value, shape, &mut answer).expect("sliding");
        for (actual, expected) in answer.iter().zip([1.5, 2.0, 3.0, 4.0, 4.5]) {
            assert!((*actual - expected).abs() < 1e-6);
        }
        attention(
            &[0.0; 5],
            &key,
            &value,
            Attention {
                radius: None,
                bidirectional: false,
                ..shape
            },
            &mut answer,
        )
        .expect("causal");
        for (actual, expected) in answer.iter().zip([1.0, 1.5, 2.0, 2.5, 3.0]) {
            assert!((*actual - expected).abs() < 1e-6);
        }
        assert!(attention(&[0.0; 5], &key[..4], &value, shape, &mut answer).is_err());
    }

    /// **The vector half encoder is `f32_to_fp16` for every input**: every sign and exponent with the mantissas around each rounding edge (zero, one, the halfway and neighbours at the half and subnormal
    /// scales, all ones) and 2 million random patterns, at the native level and at the scalar level of the same call; the exhaustive 2^32 sweep is the ignored test next to it.
    #[test]
    fn the_vector_half_encoder_is_the_scalar_function() {
        let mut patterns: Vec<u32> = Vec::new();
        let edges = [
            0_u32, 1, 2, 0x0fff, 0x1000, 0x1001, 0x1fff, 0x2000, 0x2001, 0x3fff, 0x4000, 0x7f_ffff,
            0x7f_e000, 0x7f_f000, 0x7f_f001, 0x40_0000, 0x40_0001, 0x20_0000,
        ];
        for sign in [0_u32, 1] {
            for exponent in 0..256_u32 {
                for &mantissa in &edges {
                    patterns.push(sign << 31 | exponent << 23 | mantissa);
                }
            }
        }
        let mut seed = 0x9e37_79b9_u32;
        for _ in 0..2_000_000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let high = seed;
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            patterns.push(high ^ seed.rotate_left(13));
        }
        // a length that is not a multiple of 16 and one that crosses the pool's cut
        patterns.truncate(patterns.len() - patterns.len() % 16 + 5);
        let values: Vec<f32> = patterns.iter().map(|&bits| f32::from_bits(bits)).collect();
        let mut got = vec![0_u16; values.len()];
        to_half(&mut got, &values);
        for (n, (&bits, &half)) in patterns.iter().zip(&got).enumerate() {
            assert_eq!(
                half,
                tenta_quant::f32_to_fp16(f32::from_bits(bits)),
                "pattern {bits:#010x} at {n}"
            );
        }
        // every level the machine has (the AVX2 level runs the F16C body where the CPU has the bit)
        for level in Isa::detect().available_levels() {
            let isa = Isa::detect().restricted_to(level).expect("a level it has");
            let mut at_level = vec![0_u16; values.len()];
            isa.dispatch(HalfEncode {
                into: &mut at_level,
                from: &values,
            });
            assert!(
                at_level == got,
                "the {level:?} level differs from the native one"
            );
        }
    }

    /// Diagnostic: the half encoder over 64 Mi values at every level the machine has (best of 5), in GB/s of `f32` read.
    #[test]
    #[ignore = "a diagnostic: cargo test -p tenta-backend-cpu --release --lib -- --ignored --nocapture the_half_encoder_levels_timed"]
    fn the_half_encoder_levels_timed() {
        let values: Vec<f32> = (0..(64_usize << 20))
            .map(|n| f32::from_bits((n as u32).wrapping_mul(2_654_435_761)))
            .collect();
        let mut got = vec![0_u16; values.len()];
        for level in Isa::detect().available_levels() {
            let isa = Isa::detect().restricted_to(level).expect("a level it has");
            let best = (0..5)
                .map(|_| {
                    let began = std::time::Instant::now();
                    isa.dispatch(HalfEncode {
                        into: &mut got,
                        from: &values,
                    });
                    began.elapsed()
                })
                .min()
                .expect("a run");
            println!(
                "half encoder {level:?}: {best:?} for 64 Mi values = {:.1} GB/s of f32",
                (values.len() * 4) as f64 / best.as_secs_f64() / 1e9
            );
        }
    }

    /// The exhaustive sweep of the vector half encoder over all 2^32 `f32` bit patterns.
    #[test]
    #[ignore = "exhaustive: cargo test -p tenta-backend-cpu --release --lib -- --ignored the_vector_half_encoder_is_the_scalar_function_everywhere"]
    fn the_vector_half_encoder_is_the_scalar_function_everywhere() {
        let slice: usize = 1 << 24;
        let mut values = vec![0.0_f32; slice];
        let mut got = vec![0_u16; slice];
        for start in (0..=u32::MAX).step_by(slice) {
            for (n, v) in values.iter_mut().enumerate() {
                *v = f32::from_bits(start + n as u32);
            }
            for level in Isa::detect().available_levels() {
                let isa = Isa::detect().restricted_to(level).expect("a level it has");
                isa.dispatch(HalfEncode {
                    into: &mut got,
                    from: &values,
                });
                for (n, (&v, &half)) in values.iter().zip(&got).enumerate() {
                    assert_eq!(
                        half,
                        tenta_quant::f32_to_fp16(v),
                        "{level:?}: pattern {:#010x}",
                        start + n as u32
                    );
                }
            }
        }
    }

    /// **The attention's rate on one thread** (run by hand, release): Jina's shape (570 positions, 16 query heads over 8 key heads of 128, bidirectional) and Gemma's (534, 3 over 1 of 256, windowed 512): the time of the
    /// whole pass on one participant and the multiply-adds a second. `cargo test -p tenta-backend-cpu --release --lib -- --ignored --nocapture attention_rate`
    #[test]
    #[ignore = "timing, run by hand in release"]
    fn attention_rate() {
        let mut seed = 0x2545_f491_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 3.0
        };
        for (name, rows, query_heads, kv_heads, head_dim, radius) in [
            ("jina", 570_usize, 16_usize, 8_usize, 128_usize, None),
            ("gemma", 534, 3, 1, 256, Some(512_usize)),
        ] {
            let shape = Attention {
                rows,
                query_heads,
                kv_heads,
                head_dim,
                radius,
                bidirectional: true,
                scale: 0.17,
            };
            let query: Vec<f32> = (0..rows * query_heads * head_dim).map(|_| next()).collect();
            let mut half = || -> Vec<u16> {
                (0..rows * kv_heads * head_dim)
                    .map(|_| tenta_quant::f32_to_fp16(next()))
                    .collect()
            };
            let (key, value) = (half(), half());
            let mut out = vec![0.0_f32; query.len()];
            let mut best = f64::MAX;
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for round in 0..5 {
                let started = std::time::Instant::now();
                with_participants(1, || {
                    attention(&query, &key, &value, shape, &mut out).unwrap()
                });
                best = best.min(started.elapsed().as_secs_f64());
                if round == 0 {
                    for v in &out {
                        hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
                    }
                }
            }
            let window = radius.map_or(rows, |r| (2 * r + 1).min(rows));
            let macs = (rows * window * query_heads * head_dim * 2) as f64;
            eprintln!(
                "ATTRATE {name}: {:7.1} ms on one participant, {:5.1} G multiply-adds/s, bits {hash:016x}",
                best * 1e3,
                macs / best / 1e9
            );
        }
    }

    /// **The production attention is the old attention, bit for bit**: random queries and half-precision caches, causal, bidirectional and windowed, with
    /// grouped heads and head dimensions that are not multiples of eight or sixteen, on the calling thread and on the pool.
    #[test]
    fn the_attention_has_the_reference_bits() {
        let mut seed = 0x2545_f491_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 3.0
        };
        for (rows, query_heads, kv_heads, head_dim, radius, bidirectional) in [
            (5_usize, 2_usize, 1_usize, 7_usize, None, false),
            (33, 4, 2, 24, Some(5), true),
            (70, 6, 3, 40, None, true),
            (300, 8, 2, 64, Some(31), true),
            (301, 4, 4, 100, None, false),
            // head dimensions of the real encoders (64, 128, 256) and one that is a multiple of 8 and not of 16: the transposed-key scores and the register-resident context
            (131, 8, 2, 128, None, false),
            (70, 4, 4, 256, Some(9), true),
            (257, 16, 8, 128, None, true),
            (23, 2, 1, 72, None, false),
            (580, 16, 8, 128, None, false),
        ] {
            let shape = Attention {
                rows,
                query_heads,
                kv_heads,
                head_dim,
                radius,
                bidirectional,
                scale: 0.17,
            };
            let query: Vec<f32> = (0..rows * query_heads * head_dim).map(|_| next()).collect();
            let mut half = || -> Vec<u16> {
                (0..rows * kv_heads * head_dim)
                    .map(|_| tenta_quant::f32_to_fp16(next()))
                    .collect()
            };
            let (key, value) = (half(), half());
            let mut got = vec![0.0_f32; query.len()];
            let mut want = vec![0.0_f32; query.len()];
            attention(&query, &key, &value, shape, &mut got).unwrap();
            attention_reference(&query, &key, &value, shape, &mut want).unwrap();
            for (n, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{rows} {head_dim} element {n}");
            }
        }
    }

    /// **The pair rotation and the four-row norm have the single-call bits**: `rotate_pair` against two `rotate` calls, `normalize` of a row count that is not a multiple of four against each row alone.
    #[test]
    fn the_rotary_pair_and_the_grouped_norm_have_the_single_bits() {
        let mut seed = 0x1357_9bdf_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 3.0
        };
        let (rows, qh, kh, hd) = (131_usize, 4_usize, 2_usize, 64_usize);
        let rates: Vec<f64> = (0..hd / 2)
            .map(|i| 10_000_f64.powf(-2.0 * i as f64 / hd as f64))
            .collect();
        for split in [true, false] {
            let q: Vec<f32> = (0..rows * qh * hd).map(|_| next()).collect();
            let k: Vec<f32> = (0..rows * kh * hd).map(|_| next()).collect();
            let (mut q1, mut k1) = (q.clone(), k.clone());
            rotate(&mut q1, qh, hd, &rates, split).unwrap();
            rotate(&mut k1, kh, hd, &rates, split).unwrap();
            let (mut q2, mut k2) = (q.clone(), k.clone());
            rotate_pair(&mut q2, qh, &mut k2, kh, hd, &rates, split).unwrap();
            assert!(
                q1.iter()
                    .zip(&q2)
                    .chain(k1.iter().zip(&k2))
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        for width in [7_usize, 64, 1000] {
            let rows_n = 13;
            let data: Vec<f32> = (0..rows_n * width).map(|_| next()).collect();
            let weight: Vec<f32> = (0..width).map(|_| next()).collect();
            let mut together = data.clone();
            normalize(&mut together, width, Some(&weight), 1e-6).unwrap();
            for r in 0..rows_n {
                let mut alone = data[r * width..(r + 1) * width].to_vec();
                normalize(&mut alone, width, Some(&weight), 1e-6).unwrap();
                assert!(
                    alone
                        .iter()
                        .zip(&together[r * width..(r + 1) * width])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "width {width} row {r}"
                );
            }
        }
    }

    #[test]
    fn norm_and_rotary_literals_and_nonfinite_operands_are_checked() {
        let mut values = [3.0, 4.0];
        normalize(&mut values, 2, Some(&[2.0, 0.5]), 1e-5).expect("norm");
        assert!((values[0] - 1.6970556).abs() < 1e-6);
        assert!((values[1] - 0.5656852).abs() < 1e-6);
        let mut pair = [1.0, 0.0, 1.0, 0.0];
        rotate(&mut pair, 1, 2, &[std::f64::consts::FRAC_PI_2], false).expect("rope");
        assert_eq!(pair[..2], [1.0, 0.0]);
        assert!(pair[2].abs() < 1e-6 && (pair[3] - 1.0).abs() < 1e-6);
        assert!(normalize(&mut [f32::NAN, 1.0], 2, None, 1e-5).is_err());
        assert!(rotate(&mut pair, 1, 2, &[f64::INFINITY], true).is_err());
        let original = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        let mut half = original;
        rotate(
            &mut half,
            1,
            4,
            &[std::f64::consts::FRAC_PI_2, std::f64::consts::PI],
            true,
        )
        .expect("rotate-half");
        for (actual, expected) in half
            .into_iter()
            .zip([1.0, 2.0, 3.0, 4.0, -3.0, -2.0, 1.0, -4.0])
        {
            assert!((actual - expected).abs() < 1e-6);
        }
        let mut adjacent = original;
        rotate(
            &mut adjacent,
            1,
            4,
            &[std::f64::consts::FRAC_PI_2, std::f64::consts::PI],
            false,
        )
        .expect("adjacent control");
        assert!((adjacent[4] + 2.0).abs() < 1e-6 && (adjacent[5] - 1.0).abs() < 1e-6);
        assert_ne!(half, adjacent);
    }
}

/// Elements under which a row-wise pass stays on the calling thread (a pool hand-off costs about as much as it saves).
pub(crate) const ROWWISE_MIN_ELEMENTS: usize = 16384;

/// Runs `body(first_element, piece)` over `data` cut into pieces of whole rows (`width` elements each), several a participant of the shared pool; little data
/// stays on the calling thread. Every row is handled alone, so the cut changes no bit.
fn by_rows(data: &mut [f32], width: usize, body: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    if data.len() < ROWWISE_MIN_ELEMENTS {
        body(0, data);
        return;
    }
    let rows = data.len() / width;
    let piece = rows
        .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
        .max(1)
        * width;
    let elements = data.len();
    let pieces: Vec<Mutex<&mut [f32]>> = data.chunks_mut(piece).map(Mutex::new).collect();
    WorkerPool::global()
        .lease_for(elements.saturating_mul(ELEMENT_MACS))
        .run(pieces.len(), &|task| {
            let mut into = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
            body(task * piece, &mut into);
        });
}

/// **Whether any element is not finite**, the slice cut across the shared pool when it is long: the check of an operation's output, run by the workers that are idle after the operation
/// rather than by the caller alone (the answer is the same, whatever the cut).
pub(crate) fn any_nonfinite(data: &[f32]) -> bool {
    const SERIAL: usize = 1 << 16;
    if data.len() < SERIAL {
        return data.iter().any(|x| !x.is_finite());
    }
    let piece = data
        .len()
        .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
        .max(1);
    let elements = data.len();
    let pieces: Vec<&[f32]> = data.chunks(piece).collect();
    let found = std::sync::atomic::AtomicBool::new(false);
    WorkerPool::global()
        .lease_for(elements.saturating_mul(ELEMENT_MACS))
        .run(pieces.len(), &|task| {
            if !found.load(std::sync::atomic::Ordering::Relaxed)
                && pieces[task].iter().any(|x| !x.is_finite())
            {
                found.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
    found.load(std::sync::atomic::Ordering::Relaxed)
}

/// `into[i] += from[i]` for every element, cut across the shared pool for a long slice (every element alone, so no bit changes).
pub(crate) fn add_rows(into: &mut [f32], from: &[f32]) {
    const SERIAL: usize = 1 << 16;
    if into.len() < SERIAL {
        for (a, &b) in into.iter_mut().zip(from) {
            *a += b;
        }
        return;
    }
    let piece = into
        .len()
        .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
        .max(1);
    let elements = into.len();
    let pieces: Vec<Mutex<&mut [f32]>> = into.chunks_mut(piece).map(Mutex::new).collect();
    WorkerPool::global()
        .lease_for(elements.saturating_mul(ELEMENT_MACS))
        .run(pieces.len(), &|task| {
            let mut into = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
            for (a, &b) in into.iter_mut().zip(&from[task * piece..]) {
                *a += b;
            }
        });
}

/// `into[i] = convert(from[i])` for every element, cut across the shared pool for a long slice (every element alone, so no bit changes).
pub(crate) fn convert<S: Copy + Sync, D: Send>(into: &mut [D], from: &[S], convert: fn(S) -> D) {
    const SERIAL: usize = 1 << 15;
    if into.len() < SERIAL {
        for (d, &s) in into.iter_mut().zip(from) {
            *d = convert(s);
        }
        return;
    }
    let piece = into
        .len()
        .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
        .max(1);
    let elements = into.len();
    let pieces: Vec<Mutex<&mut [D]>> = into.chunks_mut(piece).map(Mutex::new).collect();
    WorkerPool::global()
        .lease_for(elements.saturating_mul(ELEMENT_MACS))
        .run(pieces.len(), &|task| {
            let mut out = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
            for (d, &s) in out.iter_mut().zip(&from[task * piece..]) {
                *d = convert(s);
            }
        });
}

/// **`into[i]` is `from[i]` as an IEEE half** (round to nearest even), bit for bit `tenta_quant::f32_to_fp16`: the scalar body is that function, the AVX-512 body converts 16 at a time with the hardware instruction
/// (a NaN answered as the function answers it), and the AVX2 body converts 8 at a time with F16C where the CPU has it (the AVX2 level only; the feature has its own bit).
struct HalfEncode<'a> {
    into: &'a mut [u16],
    from: &'a [f32],
}

impl tenta_cpu_simd::SimdKernel for HalfEncode<'_> {
    type Output = ();

    fn scalar(self) {
        for (d, &s) in self.into.iter_mut().zip(self.from) {
            *d = tenta_quant::f32_to_fp16(s);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_f16c(self, token: tenta_cpu_simd::Avx2F16c) {
        let done = self.into.len().min(self.from.len()) / 8 * 8;
        let avx2 = token.avx2();
        for (out, source) in self
            .into
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(self.from.as_chunks::<8>().0)
        {
            out.copy_from_slice(&token.f16_bits(avx2.f32x8_load(source)));
        }
        for (d, &s) in self.into[done..].iter_mut().zip(&self.from[done..]) {
            *d = tenta_quant::f32_to_fp16(s);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        let done = self.into.len().min(self.from.len()) / 8 * 8;
        for (out, source) in self
            .into
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(self.from.as_chunks::<8>().0)
        {
            let (low, high) = source.split_at(4);
            out.copy_from_slice(&token.f16_bits(
                token.f32x4_load(low.first_chunk().unwrap_or(&[0.0; 4])),
                token.f32x4_load(high.first_chunk().unwrap_or(&[0.0; 4])),
            ));
        }
        for (d, &s) in self.into[done..].iter_mut().zip(&self.from[done..]) {
            *d = tenta_quant::f32_to_fp16(s);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        let done = self.into.len().min(self.from.len()) / 16 * 16;
        for (out, source) in self
            .into
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(self.from.as_chunks::<16>().0)
        {
            out.copy_from_slice(&token.f16_bits(token.f32x16_load(source)));
        }
        for (d, &s) in self.into[done..].iter_mut().zip(&self.from[done..]) {
            *d = tenta_quant::f32_to_fp16(s);
        }
    }
}

/// `into[i] = f32_to_fp16(from[i])`, the vector body where the CPU has one, cut across the shared pool for a long slice (every element alone, so no bit changes).
pub(crate) fn to_half(into: &mut [u16], from: &[f32]) {
    const SERIAL: usize = 1 << 15;
    let isa = kernel_isa();
    if into.len() < SERIAL {
        isa.dispatch(HalfEncode { into, from });
        return;
    }
    let piece = into
        .len()
        .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
        .max(1);
    let elements = into.len();
    let pieces: Vec<Mutex<&mut [u16]>> = into.chunks_mut(piece).map(Mutex::new).collect();
    WorkerPool::global()
        .lease_for(elements.saturating_mul(ELEMENT_MACS))
        .run(pieces.len(), &|task| {
            let mut out = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
            let start = task * piece;
            let len = out.len();
            isa.dispatch(HalfEncode {
                into: &mut out,
                from: &from[start..start + len],
            });
        });
}

/// RMS over each contiguous head or hidden row, with optional multiplicative weights.
pub(crate) fn normalize(
    rows: &mut [f32],
    width: usize,
    weight: Option<&[f32]>,
    epsilon: f32,
) -> io::Result<()> {
    if width == 0
        || !rows.len().is_multiple_of(width)
        || weight.is_some_and(|w| w.len() != width)
        || !(epsilon.is_finite() && epsilon > 0.0)
    {
        return Err(invalid("CPU encoder RMS geometry"));
    }
    by_rows(rows, width, &|_, piece| {
        let scale = |row: &mut [f32], sum: f64| {
            let inverse = (sum / width as f64 + f64::from(epsilon)).sqrt().recip() as f32;
            for (j, x) in row.iter_mut().enumerate() {
                *x *= inverse * weight.map_or(1.0, |w| w[j]);
            }
        };
        // four rows' sums at a time: each is still the one ascending f64 chain of its own row (the same bits), the four chains simply overlap
        let mut groups = piece.chunks_exact_mut(width * 4);
        for group in &mut groups {
            let (a, rest) = group.split_at_mut(width);
            let (b, rest) = rest.split_at_mut(width);
            let (c, d) = rest.split_at_mut(width);
            let mut sums = [0.0_f64; 4];
            for (((&x0, &x1), &x2), &x3) in a.iter().zip(b.iter()).zip(c.iter()).zip(d.iter()) {
                sums[0] += f64::from(x0) * f64::from(x0);
                sums[1] += f64::from(x1) * f64::from(x1);
                sums[2] += f64::from(x2) * f64::from(x2);
                sums[3] += f64::from(x3) * f64::from(x3);
            }
            for (row, sum) in [a, b, c, d].into_iter().zip(sums) {
                scale(row, sum);
            }
        }
        for row in groups.into_remainder().chunks_exact_mut(width) {
            let sum: f64 = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            scale(row, sum);
        }
    });
    if any_nonfinite(rows) {
        return Err(invalid("CPU encoder RMS is nonfinite"));
    }
    Ok(())
}

/// The rotation of every head of one row by one position's angles (`angles[pair] = (sin, cos)`).
fn rotate_row(row: &mut [f32], head_dim: usize, angles: &[(f64, f64)], split: bool) {
    for head in row.chunks_exact_mut(head_dim) {
        for (pair, &(sin, cos)) in angles.iter().enumerate() {
            let first = if split { pair } else { pair * 2 };
            let second = if split {
                pair + angles.len()
            } else {
                first + 1
            };
            let left = f64::from(head[first]);
            let right = f64::from(head[second]);
            head[first] = (left * cos - right * sin) as f32;
            head[second] = (left * sin + right * cos) as f32;
        }
    }
}

/// RoPE applies one declared angular rate per pair, with either adjacent or split-half pairs (the single-tensor form: the oracle of [`rotate_pair`], which production calls).
#[cfg(test)]
pub(crate) fn rotate(
    rows: &mut [f32],
    heads: usize,
    head_dim: usize,
    rates: &[f64],
    split: bool,
) -> io::Result<()> {
    let width = extent(heads, head_dim)?;
    if width == 0
        || !rows.len().is_multiple_of(width)
        || rates.len() * 2 > head_dim
        || rates.iter().any(|x| !x.is_finite())
    {
        return Err(invalid("CPU encoder rotary geometry"));
    }
    by_rows(rows, width, &|first, piece| {
        let mut angles = Vec::with_capacity(rates.len());
        for (index, row) in piece.chunks_exact_mut(width).enumerate() {
            let position = first / width + index;
            // a position's sine and cosine of each pair are the same for every head
            angles.clear();
            angles.extend(rates.iter().map(|&rate| (position as f64 * rate).sin_cos()));
            rotate_row(row, head_dim, &angles, split);
        }
    });
    if any_nonfinite(rows) {
        return Err(invalid("CPU encoder rotary is nonfinite"));
    }
    Ok(())
}

/// [`rotate`] of the queries and of the keys of the same rows in one pass: each position's angles are computed once for both (the same bits as two calls).
pub(crate) fn rotate_pair(
    query: &mut [f32],
    query_heads: usize,
    key: &mut [f32],
    key_heads: usize,
    head_dim: usize,
    rates: &[f64],
    split: bool,
) -> io::Result<()> {
    let (q_width, k_width) = (extent(query_heads, head_dim)?, extent(key_heads, head_dim)?);
    if q_width == 0
        || k_width == 0
        || !query.len().is_multiple_of(q_width)
        || key.len() != query.len() / q_width * k_width
        || rates.len() * 2 > head_dim
        || rates.iter().any(|x| !x.is_finite())
    {
        return Err(invalid("CPU encoder rotary geometry"));
    }
    let rows = query.len() / q_width;
    let work = |first_row: usize, q: &mut [f32], k: &mut [f32]| {
        let mut angles = Vec::with_capacity(rates.len());
        for (index, (q_row, k_row)) in q
            .chunks_exact_mut(q_width)
            .zip(k.chunks_exact_mut(k_width))
            .enumerate()
        {
            let position = first_row + index;
            angles.clear();
            angles.extend(rates.iter().map(|&rate| (position as f64 * rate).sin_cos()));
            rotate_row(q_row, head_dim, &angles, split);
            rotate_row(k_row, head_dim, &angles, split);
        }
    };
    if query.len() < ROWWISE_MIN_ELEMENTS {
        work(0, query, key);
    } else {
        let per_task = rows
            .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
            .max(1);
        let elements = query.len() + key.len();
        let pieces: Vec<Mutex<(&mut [f32], &mut [f32])>> = query
            .chunks_mut(per_task * q_width)
            .zip(key.chunks_mut(per_task * k_width))
            .map(Mutex::new)
            .collect();
        WorkerPool::global()
            .lease_for(elements.saturating_mul(ELEMENT_MACS))
            .run(pieces.len(), &|task| {
                let mut piece = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
                let (q, k) = &mut *piece;
                work(task * per_task, q, k);
            });
    }
    if any_nonfinite(query) || any_nonfinite(key) {
        return Err(invalid("CPU encoder rotary is nonfinite"));
    }
    Ok(())
}

/// The gate of a gated feed-forward: `gate = activation(gate) * other`, element by element (the tanh GELU of Gemma, or the SiLU of the rest).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GatedActivation {
    Gelu,
    Silu,
}

/// The tanh-approximation GELU.
pub(crate) fn gelu(value: f32) -> f32 {
    0.5 * value * (1.0 + (0.797_884_6 * (value + 0.044_715 * value * value * value)).tanh())
}

/// `gate[i] = activation(gate[i]) * other[i]`, cut across the shared pool for a long row range (every element alone, so no bit changes).
pub(crate) fn gated(gate: &mut [f32], other: &[f32], kind: GatedActivation) -> io::Result<()> {
    if gate.len() != other.len() {
        return Err(invalid("CPU encoder gate geometry"));
    }
    by_rows(gate, 1, &|first, piece| {
        for (gate, &other) in piece.iter_mut().zip(&other[first..]) {
            let activation = match kind {
                GatedActivation::Gelu => gelu(*gate),
                GatedActivation::Silu => *gate / (1.0 + (-*gate).exp()),
            };
            *gate = activation * other;
        }
    });
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct Attention {
    pub rows: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub radius: Option<usize>,
    pub bidirectional: bool,
    pub scale: f32,
}

/// **What one call of [`attention`] over `rows` positions allocates at its peak**: the key and value rows widened to `f32`,
/// the transposed key columns where the head width is a multiple of eight, and, while it scores, each running task's two
/// rows of scores (the lease's participants at once, with the table of their pieces) or the calling thread's alone, each a
/// page-charged allocation.
pub(crate) fn attention_bytes(
    rows: usize,
    q_width: usize,
    kv_width: usize,
    head_dim: usize,
    page: u64,
) -> io::Result<u64> {
    let charge = |values: usize, size: usize| crate::encoder_int::page_charge(values, size, page);
    let columns = head_dim.is_multiple_of(8);
    let widened = 2 * charge(extent(rows, kv_width)?, 4)?;
    let transposed = if columns {
        charge(extent(kv_width, rows.next_multiple_of(16) + 16)?, 4)?
    } else {
        0
    };
    let task = charge(rows, 4)? + if columns { charge(rows, 4)? } else { 0 };
    let work = rows
        .saturating_mul(rows)
        .saturating_mul(q_width)
        .saturating_mul(2);
    let scoring = if work < THREAD_MIN_MACS {
        task
    } else {
        let per_task = rows
            .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
            .max(1);
        let pieces = rows.div_ceil(per_task);
        charge(pieces, std::mem::size_of::<Mutex<&mut [f32]>>())?
            + participants(work, usize::MAX).min(pieces) as u64 * task
    };
    Ok(widened + transposed + scoring)
}

/// K/V are physically FP16; softmax scratch is one query's key scores per worker.
pub(crate) fn attention(
    query: &[f32],
    key: &[u16],
    value: &[u16],
    shape: Attention,
    into: &mut [f32],
) -> io::Result<()> {
    let q_width = extent(shape.query_heads, shape.head_dim)?;
    let kv_width = extent(shape.kv_heads, shape.head_dim)?;
    if shape.rows == 0
        || q_width == 0
        || kv_width == 0
        || !shape.query_heads.is_multiple_of(shape.kv_heads)
        || query.len() != extent(shape.rows, q_width)?
        || key.len() != extent(shape.rows, kv_width)?
        || value.len() != key.len()
        || into.len() != query.len()
        || !shape.scale.is_finite()
    {
        return Err(invalid("CPU encoder attention geometry"));
    }
    // the half-precision cache widened once (exactly), not once per query row and head
    let widen = |half: &[u16]| -> io::Result<Vec<f32>> {
        let mut wide = Vec::new();
        wide.try_reserve_exact(half.len())
            .map_err(io::Error::other)?;
        wide.resize(half.len(), 0.0_f32);
        convert(&mut wide, half, tenta_quant::fp16_to_f32);
        Ok(wide)
    };
    let (key, value) = (widen(key)?, widen(value)?);
    // a head dimension that is a multiple of eight scores a block of keys at once over transposed columns (no tail columns); any other keeps the key-by-key dot
    let columns = if shape.head_dim.is_multiple_of(8) {
        Some(KeyColumns::new(
            &key,
            shape.rows,
            shape.kv_heads,
            shape.head_dim,
        )?)
    } else {
        None
    };
    let isa = kernel_isa();
    // **One head of one position's row**: heads are the outer loop of a task (below), so the transposed key columns of one key head (rows x head_dim x 4 bytes, 289 KB for 565
    // positions of 128) stay in the L2 cache for the task's whole range of positions instead of being streamed from the L3 once per position and head. Every (position, head) is the
    // same computation alone, so the order the pairs run in changes no bit.
    let range = |position: usize| -> (usize, usize) {
        let first = shape.radius.map_or(0, |r| position.saturating_sub(r));
        let last = if shape.bidirectional {
            shape.radius.map_or(shape.rows, |r| {
                position.saturating_add(r).saturating_add(1).min(shape.rows)
            })
        } else {
            position + 1
        };
        (first, last)
    };
    let query_of = |position: usize, head: usize| -> &[f32] {
        &query[position * q_width + head * shape.head_dim..][..shape.head_dim]
    };
    // the softmax of one position's scores in `scores[first..last]`
    let softmax = |position: usize, scores: &mut [f32]| {
        let (first, last) = range(position);
        let maximum = scores[first..last]
            .iter()
            .fold(f32::NEG_INFINITY, |m, &s| m.max(s));
        let mut denominator = 0.0_f32;
        for score in &mut scores[first..last] {
            *score = (*score - maximum).exp();
            denominator += *score;
        }
        for score in &mut scores[first..last] {
            *score /= denominator;
        }
    };
    // the rest of one (position, head) once its scores are in `scores[first..last]`: the softmax and the weighted values
    let finish = |position: usize, head: usize, row: &mut [f32], scores: &mut [f32]| {
        let (first, last) = range(position);
        let kv_head = head / (shape.query_heads / shape.kv_heads);
        let base = kv_head * shape.head_dim;
        softmax(position, scores);
        let output = &mut row[head * shape.head_dim..][..shape.head_dim];
        output.fill(0.0);
        isa.dispatch_fused(AxpyBlock {
            factors: &scores[first..last],
            values: &value[first * kv_width + base..],
            stride: kv_width,
            destination: output,
        });
    };
    // **One head of one position's row**: heads are the outer loop of a task (below), so the transposed key columns of one key head (rows x head_dim x 4 bytes, 289 KB for 565
    // positions of 128) stay in the L2 cache for the task's whole range of positions instead of being streamed from the L3 once per position and head. Every (position, head) is the
    // same computation alone, so the order the pairs run in changes no bit.
    let head_work = |position: usize, head: usize, row: &mut [f32], scores: &mut [f32]| {
        let (first, last) = range(position);
        let kv_head = head / (shape.query_heads / shape.kv_heads);
        let q = query_of(position, head);
        let base = kv_head * shape.head_dim;
        if let Some(columns) = columns.as_ref() {
            isa.dispatch_fused(ScoreColumns {
                q,
                columns: columns.head(kv_head),
                padded: columns.padded,
                first,
                last,
                scale: shape.scale,
                scores: &mut scores[..],
            });
        } else {
            isa.dispatch_fused(ScoreBlock {
                q,
                keys: &key[first * kv_width + base..],
                stride: kv_width,
                scale: shape.scale,
                scores: &mut scores[first..last],
            });
        }
        finish(position, head, row, scores);
    };
    // a task's rows, heads outermost; with transposed columns two neighbouring positions are scored together (their key columns are loaded once for both)
    let rows_work = |first_position: usize, piece: &mut [f32], scores: &mut [f32]| {
        let mut second = vec![0.0_f32; if columns.is_some() { shape.rows } else { 0 }];
        for head in 0..shape.query_heads {
            let kv_head = head / (shape.query_heads / shape.kv_heads);
            let mut rows = piece.chunks_mut(q_width).enumerate();
            while let Some((i, row)) = rows.next() {
                let position = first_position + i;
                match (columns.as_ref(), rows.next()) {
                    (Some(columns), Some((_, next_row))) => {
                        let ((first0, last0), (first1, last1)) =
                            (range(position), range(position + 1));
                        isa.dispatch_fused(ScoreColumnsPair {
                            q0: query_of(position, head),
                            q1: query_of(position + 1, head),
                            columns: columns.head(kv_head),
                            padded: columns.padded,
                            first: first0.min(first1),
                            last0,
                            last1,
                            scale: shape.scale,
                            scores0: &mut scores[..],
                            scores1: &mut second[..],
                        });
                        softmax(position, scores);
                        softmax(position + 1, &mut second);
                        let base = kv_head * shape.head_dim;
                        let out0 = &mut row[head * shape.head_dim..][..shape.head_dim];
                        let out1 = &mut next_row[head * shape.head_dim..][..shape.head_dim];
                        out0.fill(0.0);
                        out1.fill(0.0);
                        isa.dispatch_fused(AxpyBlockPair {
                            factors0: &scores[first0..last0],
                            factors1: &second[first1..last1],
                            a0: first0,
                            a1: first1,
                            values: &value[base..],
                            stride: kv_width,
                            destination0: out0,
                            destination1: out1,
                        });
                    }
                    (_, next) => {
                        head_work(position, head, row, scores);
                        if let Some((_, next_row)) = next {
                            head_work(position + 1, head, next_row, scores);
                        }
                    }
                }
            }
        }
    };
    // the work is rows x positions x query width x 2 multiply-adds; little of it stays on the calling thread
    let work = shape
        .rows
        .saturating_mul(shape.rows)
        .saturating_mul(q_width)
        .saturating_mul(2);
    if work < THREAD_MIN_MACS {
        let mut scores = vec![0.0_f32; shape.rows];
        rows_work(0, into, &mut scores);
    } else {
        let per_task = shape
            .rows
            .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 4)
            .max(1);
        let pieces: Vec<Mutex<&mut [f32]>> = into
            .chunks_mut(per_task * q_width)
            .map(Mutex::new)
            .collect();
        WorkerPool::global()
            .lease_for(work)
            .run(pieces.len(), &|task| {
                let mut piece = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
                let mut scores = vec![0.0_f32; shape.rows];
                rows_work(task * per_task, &mut piece, &mut scores);
            });
    }
    if any_nonfinite(into) {
        return Err(invalid("CPU encoder attention is nonfinite"));
    }
    Ok(())
}

/// A dot whose eight fused lane sums are added in order `((((((0+1)+2)+3)+4)+5)+6)+7` (the attention score's reduction), then the tail columns fused one at a
/// time. The AVX2/FMA and AVX-512 bodies have the scalar body's bits.
struct SequentialDot<'a> {
    w: &'a [f32],
    x: &'a [f32],
}

impl SequentialDot<'_> {
    fn finish(sums: [f32; 8], w: &[f32], x: &[f32]) -> f32 {
        let whole = w.len() / 8 * 8;
        let mut value = sums.iter().sum::<f32>();
        for (&w, &x) in w[whole..].iter().zip(&x[whole..]) {
            value = w.mul_add(x, value);
        }
        value
    }
}

impl FusedKernel for SequentialDot<'_> {
    type Output = f32;

    fn scalar(self) -> f32 {
        let mut sums = [0.0_f32; 8];
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            for j in 0..8 {
                sums[j] = wx[j].mul_add(xx[j], sums[j]);
            }
        }
        Self::finish(sums, self.w, self.x)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) -> f32 {
        let (mut low, mut high) = (token.f32x4_splat(0.0), token.f32x4_splat(0.0));
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            let (w0, w1) = wx.split_at(4);
            let (x0, x1) = xx.split_at(4);
            let (Some(w0), Some(w1), Some(x0), Some(x1)) = (
                w0.first_chunk::<4>(),
                w1.first_chunk::<4>(),
                x0.first_chunk::<4>(),
                x1.first_chunk::<4>(),
            ) else {
                continue;
            };
            low = token.f32x4_fused_mul_add(token.f32x4_load(w0), token.f32x4_load(x0), low);
            high = token.f32x4_fused_mul_add(token.f32x4_load(w1), token.f32x4_load(x1), high);
        }
        let (l, h) = (low.to_array(), high.to_array());
        Self::finish(
            [l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]],
            self.w,
            self.x,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) -> f32 {
        let lanes = token.avx2();
        let mut acc = lanes.f32x8_splat(0.0);
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            acc = token.f32x8_fused_mul_add(lanes.f32x8_load(wx), lanes.f32x8_load(xx), acc);
        }
        Self::finish(acc.to_array(), self.w, self.x)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) -> f32 {
        let mut acc = token.f32x16_splat(0.0);
        for (wx, xx) in self
            .w
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.x.as_chunks::<8>().0)
        {
            acc = token
                .f32x16_load_partial(wx)
                .fused_mul_add(token.f32x16_load_partial(xx), acc);
        }
        let l = acc.to_array();
        Self::finish(
            [l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]],
            self.w,
            self.x,
        )
    }
}

/// **The keys of one attention call transposed to channel-major columns**, `[kv head][channel][position]`, each column padded to a multiple of 16 positions plus 16 of slack so a
/// block of 8 or 16 keys can be loaded whole at any start: a vector then holds one channel of consecutive keys, and the score of each key is accumulated in its own lane, with no horizontal sum.
struct KeyColumns {
    data: Vec<f32>,
    padded: usize,
    head_dim: usize,
}

impl KeyColumns {
    /// `key` is `[position][kv head][channel]` widened to `f32`.
    fn new(key: &[f32], rows: usize, kv_heads: usize, head_dim: usize) -> io::Result<Self> {
        let padded = rows.next_multiple_of(16) + 16;
        let kv_width = kv_heads * head_dim;
        let mut data = Vec::new();
        data.try_reserve_exact(extent(extent(kv_heads, head_dim)?, padded)?)
            .map_err(io::Error::other)?;
        data.resize(extent(extent(kv_heads, head_dim)?, padded)?, 0.0_f32);
        // a task transposes eight consecutive channels of one kv head (head_dim is a multiple of eight): the columns it writes are contiguous and nobody else's
        let pieces: Vec<Mutex<&mut [f32]>> = data.chunks_mut(8 * padded).map(Mutex::new).collect();
        let transpose = |task: usize| {
            let mut piece = pieces[task].lock().unwrap_or_else(PoisonError::into_inner);
            let first = task * 8;
            for position in 0..rows {
                let from = &key[position * kv_width + first..][..8];
                for (n, &value) in from.iter().enumerate() {
                    piece[n * padded + position] = value;
                }
            }
        };
        if rows.saturating_mul(kv_width) < THREAD_MIN_MACS / 4 {
            for task in 0..pieces.len() {
                transpose(task);
            }
        } else {
            WorkerPool::global()
                .lease_for(rows.saturating_mul(kv_width).saturating_mul(ELEMENT_MACS))
                .run(pieces.len(), &transpose);
        }
        drop(pieces);
        Ok(Self {
            data,
            padded,
            head_dim,
        })
    }

    /// The `head_dim` columns of one kv head, `padded` positions each.
    fn head(&self, head: usize) -> &[f32] {
        &self.data[head * self.head_dim * self.padded..][..self.head_dim * self.padded]
    }
}

/// **The scores of one query against keys `first..last` over transposed key columns**, each key's score exactly [`SequentialDot`]'s times `scale` (the same eight lane sums,
/// each a fused multiply-add chain over the channel chunks in ascending order, added `((((((0+1)+2)+3)+4)+5)+6)+7`): a vector holds consecutive keys, so a lane is a key and the eight lane
/// sums are eight accumulators. `head_dim` is a multiple of 8 (no tail columns).
struct ScoreColumns<'a> {
    q: &'a [f32],
    columns: &'a [f32],
    padded: usize,
    first: usize,
    last: usize,
    scale: f32,
    scores: &'a mut [f32],
}

impl FusedKernel for ScoreColumns<'_> {
    type Output = ();

    fn scalar(self) {
        for i in self.first..self.last {
            let mut sums = [0.0_f32; 8];
            for c in 0..self.q.len() / 8 {
                for (j, sum) in sums.iter_mut().enumerate() {
                    *sum = self.q[8 * c + j]
                        .mul_add(self.columns[(8 * c + j) * self.padded + i], *sum);
                }
            }
            self.scores[i] = sums.iter().sum::<f32>() * self.scale;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) {
        let lanes = token.avx2();
        let scale = lanes.f32x8_splat(self.scale);
        let mut at = self.first;
        while at < self.last {
            let mut acc = [lanes.f32x8_splat(0.0); 8];
            for c in 0..self.q.len() / 8 {
                for (j, lane) in acc.iter_mut().enumerate() {
                    let channel = 8 * c + j;
                    let keys = lanes.f32x8_load(
                        self.columns[channel * self.padded + at..][..8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0.0; 8]),
                    );
                    *lane =
                        token.f32x8_fused_mul_add(lanes.f32x8_splat(self.q[channel]), keys, *lane);
                }
            }
            let mut sum = acc[0];
            for lane in &acc[1..] {
                sum = sum + *lane;
            }
            let take = (self.last - at).min(8);
            (sum * scale).store_partial(&mut self.scores[at..at + take]);
            at += 8;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        let scale = token.f32x16_splat(self.scale);
        let mut at = self.first;
        while at < self.last {
            let mut acc = [token.f32x16_splat(0.0); 8];
            for c in 0..self.q.len() / 8 {
                for (j, lane) in acc.iter_mut().enumerate() {
                    let channel = 8 * c + j;
                    let keys = token.f32x16_load(
                        self.columns[channel * self.padded + at..][..16]
                            .first_chunk::<16>()
                            .unwrap_or(&[0.0; 16]),
                    );
                    *lane = token
                        .f32x16_splat(self.q[channel])
                        .fused_mul_add(keys, *lane);
                }
            }
            let mut sum = acc[0];
            for lane in &acc[1..] {
                sum = sum + *lane;
            }
            let take = (self.last - at).min(16);
            (sum * scale).store_partial(&mut self.scores[at..at + take]);
            at += 16;
        }
    }

    /// NEON: four keys per vector (a lane is a key), the eight chains of a key block in eight registers, each chain the fused multiply-adds over the channel chunks in ascending
    /// order and the eight added `((((((0+1)+2)+3)+4)+5)+6)+7`: the bits of the scalar body.
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::needless_range_loop)] // `j` names the chain and the channel it reads
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        let scale = token.f32x4_splat(self.scale);
        let mut at = self.first;
        while at < self.last {
            let mut acc = [token.f32x4_splat(0.0); 8];
            for c in 0..self.q.len() / 8 {
                for j in 0..8 {
                    let channel = 8 * c + j;
                    let keys = token.f32x4_load(
                        self.columns[channel * self.padded + at..][..4]
                            .first_chunk::<4>()
                            .unwrap_or(&[0.0; 4]),
                    );
                    acc[j] =
                        token.f32x4_fused_mul_add(token.f32x4_splat(self.q[channel]), keys, acc[j]);
                }
            }
            let mut sum = acc[0];
            for lane in &acc[1..] {
                sum = sum + *lane;
            }
            let take = (self.last - at).min(4);
            self.scores[at..at + take].copy_from_slice(&(sum * scale).to_array()[..take]);
            at += 4;
        }
    }
}

/// **Two queries' scores against the same transposed key columns in one pass**: every key vector loaded once feeds two fused multiply-adds, so the columns (which do not fit the L1 cache) are
/// read half as often per multiply-add. Each query keeps its own eight chains in the same order, so each score is [`ScoreColumns`]'s bit for bit; the keys computed past a query's own range
/// (`last0`) are written into its score buffer and never read.
struct ScoreColumnsPair<'a> {
    q0: &'a [f32],
    q1: &'a [f32],
    columns: &'a [f32],
    padded: usize,
    first: usize,
    last0: usize,
    last1: usize,
    scale: f32,
    scores0: &'a mut [f32],
    scores1: &'a mut [f32],
}

impl FusedKernel for ScoreColumnsPair<'_> {
    type Output = ();

    fn scalar(self) {
        let Self {
            q0,
            q1,
            columns,
            padded,
            first,
            last0,
            last1,
            scale,
            scores0,
            scores1,
        } = self;
        ScoreColumns {
            q: q0,
            columns,
            padded,
            first,
            last: last0,
            scale,
            scores: scores0,
        }
        .scalar();
        ScoreColumns {
            q: q1,
            columns,
            padded,
            first,
            last: last1,
            scale,
            scores: scores1,
        }
        .scalar();
    }

    /// x86 AVX2: eight keys per `ymm`, both queries' eight chains each (sixteen accumulators): the chains run in two passes of four per query (eight accumulators, the two splatted
    /// query values and the key load beside them stay in registers), every key vector loaded once for both queries. Each chain is the same fused multiply-adds over the channel chunks
    /// in ascending order and the eight are added `((((((0+1)+2)+3)+4)+5)+6)+7` as in [`ScoreColumns`], so every score has its bits.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::needless_range_loop)] // `j` names the chain and the channel it reads
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) {
        let lanes = token.avx2();
        let last = self.last0.max(self.last1);
        let scale = lanes.f32x8_splat(self.scale);
        let mut at = self.first;
        while at < last {
            let mut chains0 = [lanes.f32x8_splat(0.0); 8];
            let mut chains1 = [lanes.f32x8_splat(0.0); 8];
            for half in 0..2 {
                let mut acc0 = [lanes.f32x8_splat(0.0); 4];
                let mut acc1 = [lanes.f32x8_splat(0.0); 4];
                for c in 0..self.q0.len() / 8 {
                    for j in 0..4 {
                        let channel = 8 * c + 4 * half + j;
                        let keys = lanes.f32x8_load(
                            self.columns[channel * self.padded + at..][..8]
                                .first_chunk::<8>()
                                .unwrap_or(&[0.0; 8]),
                        );
                        acc0[j] = token.f32x8_fused_mul_add(
                            lanes.f32x8_splat(self.q0[channel]),
                            keys,
                            acc0[j],
                        );
                        acc1[j] = token.f32x8_fused_mul_add(
                            lanes.f32x8_splat(self.q1[channel]),
                            keys,
                            acc1[j],
                        );
                    }
                }
                for j in 0..4 {
                    chains0[4 * half + j] = acc0[j];
                    chains1[4 * half + j] = acc1[j];
                }
            }
            for (chains, scores, query_last) in [
                (&chains0, &mut *self.scores0, self.last0),
                (&chains1, &mut *self.scores1, self.last1),
            ] {
                let take = query_last.saturating_sub(at).min(8);
                if take > 0 {
                    let mut sum = chains[0];
                    for lane in &chains[1..] {
                        sum = sum + *lane;
                    }
                    (sum * scale).store_partial(&mut scores[at..at + take]);
                }
            }
            at += 8;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        let last = self.last0.max(self.last1);
        let scale = token.f32x16_splat(self.scale);
        let mut at = self.first;
        while at < last {
            let mut acc0 = [token.f32x16_splat(0.0); 8];
            let mut acc1 = [token.f32x16_splat(0.0); 8];
            for c in 0..self.q0.len() / 8 {
                for j in 0..8 {
                    let channel = 8 * c + j;
                    let keys = token.f32x16_load(
                        self.columns[channel * self.padded + at..][..16]
                            .first_chunk::<16>()
                            .unwrap_or(&[0.0; 16]),
                    );
                    acc0[j] = token
                        .f32x16_splat(self.q0[channel])
                        .fused_mul_add(keys, acc0[j]);
                    acc1[j] = token
                        .f32x16_splat(self.q1[channel])
                        .fused_mul_add(keys, acc1[j]);
                }
            }
            for (acc, scores, query_last) in [
                (&acc0, &mut *self.scores0, self.last0),
                (&acc1, &mut *self.scores1, self.last1),
            ] {
                let take = query_last.saturating_sub(at).min(16);
                if take > 0 {
                    let mut sum = acc[0];
                    for lane in &acc[1..] {
                        sum = sum + *lane;
                    }
                    (sum * scale).store_partial(&mut scores[at..at + take]);
                }
            }
            at += 16;
        }
    }

    /// NEON: four keys per vector, both queries' eight chains each (sixteen accumulators, the two splatted query values and the key load beside them: 19 of the 32 registers), every key
    /// vector loaded once for both queries. Each chain is [`ScoreColumns`]'s, so every score has its bits.
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::needless_range_loop)] // `j` names the chain and the channel it reads
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        let last = self.last0.max(self.last1);
        let scale = token.f32x4_splat(self.scale);
        let mut at = self.first;
        while at < last {
            let mut acc0 = [token.f32x4_splat(0.0); 8];
            let mut acc1 = [token.f32x4_splat(0.0); 8];
            for c in 0..self.q0.len() / 8 {
                for j in 0..8 {
                    let channel = 8 * c + j;
                    let keys = token.f32x4_load(
                        self.columns[channel * self.padded + at..][..4]
                            .first_chunk::<4>()
                            .unwrap_or(&[0.0; 4]),
                    );
                    acc0[j] = token.f32x4_fused_mul_add(
                        token.f32x4_splat(self.q0[channel]),
                        keys,
                        acc0[j],
                    );
                    acc1[j] = token.f32x4_fused_mul_add(
                        token.f32x4_splat(self.q1[channel]),
                        keys,
                        acc1[j],
                    );
                }
            }
            for (acc, scores, query_last) in [
                (&acc0, &mut *self.scores0, self.last0),
                (&acc1, &mut *self.scores1, self.last1),
            ] {
                let take = query_last.saturating_sub(at).min(4);
                if take > 0 {
                    let mut sum = acc[0];
                    for lane in &acc[1..] {
                        sum = sum + *lane;
                    }
                    scores[at..at + take].copy_from_slice(&(sum * scale).to_array()[..take]);
                }
            }
            at += 4;
        }
    }
}

/// The scores of one query against consecutive keys (`keys` holds key `i` at `i * stride`): each is [`SequentialDot`] times `scale`, bit for bit; the NEON body
/// runs four keys at once so their independent chains fill the pipes (every key keeps its own lane order).
struct ScoreBlock<'a> {
    q: &'a [f32],
    keys: &'a [f32],
    stride: usize,
    scale: f32,
    scores: &'a mut [f32],
}

impl FusedKernel for ScoreBlock<'_> {
    type Output = ();

    fn scalar(self) {
        for (i, score) in self.scores.iter_mut().enumerate() {
            let x = &self.keys[i * self.stride..][..self.q.len()];
            *score = SequentialDot { w: self.q, x }.scalar() * self.scale;
        }
    }

    // x86: each key is the per-key dot body of the level (the same bits as the scalar body); only the NEON body batches keys
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) {
        for (i, score) in self.scores.iter_mut().enumerate() {
            let x = &self.keys[i * self.stride..][..self.q.len()];
            *score = SequentialDot { w: self.q, x }.avx2_fma(token) * self.scale;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        for (i, score) in self.scores.iter_mut().enumerate() {
            let x = &self.keys[i * self.stride..][..self.q.len()];
            *score = SequentialDot { w: self.q, x }.avx512(token) * self.scale;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        let hd = self.q.len();
        let whole = hd / 8;
        let mut at = 0;
        while at + 4 <= self.scores.len() {
            let x: [&[f32]; 4] =
                std::array::from_fn(|n| &self.keys[(at + n) * self.stride..][..hd]);
            let zero = token.f32x4_splat(0.0);
            let mut low = [zero; 4];
            let mut high = [zero; 4];
            for (j, wx) in self.q.as_chunks::<8>().0.iter().enumerate().take(whole) {
                let (Some(w0), Some(w1)) = (wx.first_chunk::<4>(), wx.last_chunk::<4>()) else {
                    continue;
                };
                let (w0, w1) = (token.f32x4_load(w0), token.f32x4_load(w1));
                for n in 0..4 {
                    let Some(xx) = x[n].as_chunks::<8>().0.get(j) else {
                        continue;
                    };
                    let (Some(x0), Some(x1)) = (xx.first_chunk::<4>(), xx.last_chunk::<4>()) else {
                        continue;
                    };
                    low[n] = token.f32x4_fused_mul_add(w0, token.f32x4_load(x0), low[n]);
                    high[n] = token.f32x4_fused_mul_add(w1, token.f32x4_load(x1), high[n]);
                }
            }
            for n in 0..4 {
                let (l, h) = (low[n].to_array(), high[n].to_array());
                let dot = SequentialDot::finish(
                    [l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]],
                    self.q,
                    x[n],
                );
                self.scores[at + n] = dot * self.scale;
            }
            at += 4;
        }
        for i in at..self.scores.len() {
            let x = &self.keys[i * self.stride..][..hd];
            self.scores[i] = SequentialDot { w: self.q, x }.neon(token) * self.scale;
        }
    }
}

/// `destination += factors[k] * values[k]` for the keys in order, each element a chain of fused multiply-adds in key order (as [`Axpy`] key by key); the NEON
/// body keeps 32 destination elements in registers across all the keys.
struct AxpyBlock<'a> {
    factors: &'a [f32],
    values: &'a [f32],
    stride: usize,
    destination: &'a mut [f32],
}

impl FusedKernel for AxpyBlock<'_> {
    type Output = ();

    fn scalar(self) {
        let width = self.destination.len();
        for (k, &factor) in self.factors.iter().enumerate() {
            Axpy {
                factor,
                v: &self.values[k * self.stride..][..width],
                destination: self.destination,
            }
            .scalar();
        }
    }

    /// x86: the destination stays in registers across all the keys, 64 elements (eight `ymm`) at a time, each element still a chain of fused multiply-adds in key order;
    /// the elements past the last whole group of 8 are chained one at a time.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) {
        let lanes = token.avx2();
        let width = self.destination.len();
        let mut at = 0;
        while at + 8 <= width {
            let groups = ((width - at) / 8).min(8);
            let mut acc = [lanes.f32x8_splat(0.0); 8];
            for (r, lane) in acc.iter_mut().enumerate().take(groups) {
                *lane = lanes.f32x8_load(
                    self.destination[at + 8 * r..][..8]
                        .first_chunk::<8>()
                        .unwrap_or(&[0.0; 8]),
                );
            }
            for (k, &factor) in self.factors.iter().enumerate() {
                let f = lanes.f32x8_splat(factor);
                let row = &self.values[k * self.stride + at..];
                for (r, lane) in acc.iter_mut().enumerate().take(groups) {
                    let v =
                        lanes.f32x8_load(row[8 * r..][..8].first_chunk::<8>().unwrap_or(&[0.0; 8]));
                    *lane = token.f32x8_fused_mul_add(f, v, *lane);
                }
            }
            for (r, lane) in acc.iter().enumerate().take(groups) {
                lane.store_partial(&mut self.destination[at + 8 * r..at + 8 * r + 8]);
            }
            at += 8 * groups;
        }
        for d in at..width {
            for (k, &factor) in self.factors.iter().enumerate() {
                self.destination[d] =
                    factor.mul_add(self.values[k * self.stride + d], self.destination[d]);
            }
        }
    }

    /// x86 AVX-512: as the AVX2 body with 16-lane registers, 128 elements (eight `zmm`) at a time.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        let width = self.destination.len();
        let mut at = 0;
        while at + 16 <= width {
            let groups = ((width - at) / 16).min(8);
            let mut acc = [token.f32x16_splat(0.0); 8];
            for (r, lane) in acc.iter_mut().enumerate().take(groups) {
                *lane = token.f32x16_load(
                    self.destination[at + 16 * r..][..16]
                        .first_chunk::<16>()
                        .unwrap_or(&[0.0; 16]),
                );
            }
            for (k, &factor) in self.factors.iter().enumerate() {
                let f = token.f32x16_splat(factor);
                let row = &self.values[k * self.stride + at..];
                for (r, lane) in acc.iter_mut().enumerate().take(groups) {
                    let v = token.f32x16_load(
                        row[16 * r..][..16]
                            .first_chunk::<16>()
                            .unwrap_or(&[0.0; 16]),
                    );
                    *lane = f.fused_mul_add(v, *lane);
                }
            }
            for (r, lane) in acc.iter().enumerate().take(groups) {
                lane.store_partial(&mut self.destination[at + 16 * r..at + 16 * r + 16]);
            }
            at += 16 * groups;
        }
        // fewer than 16 elements remain: the 8-lane groups would need the AVX2 token, so they are chained one at a time
        for d in at..width {
            for (k, &factor) in self.factors.iter().enumerate() {
                self.destination[d] =
                    factor.mul_add(self.values[k * self.stride + d], self.destination[d]);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        let width = self.destination.len();
        let whole = width / 32 * 32;
        let (head, tail) = self.destination.split_at_mut(whole);
        for (b, block) in head.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let mut acc = [token.f32x4_splat(0.0); 8];
            for (r, lane) in acc.iter_mut().enumerate() {
                if let Some(c) = block.as_chunks::<4>().0.get(r) {
                    *lane = token.f32x4_load(c);
                }
            }
            for (k, &factor) in self.factors.iter().enumerate() {
                let f = token.f32x4_splat(factor);
                let v = &self.values[k * self.stride + b * 32..][..32];
                for (lane, c) in acc.iter_mut().zip(v.as_chunks::<4>().0) {
                    *lane = token.f32x4_fused_mul_add(f, token.f32x4_load(c), *lane);
                }
            }
            for (lane, c) in acc.iter().zip(block.as_chunks_mut::<4>().0) {
                lane.store(c);
            }
        }
        for (d, slot) in tail.iter_mut().enumerate() {
            for (k, &factor) in self.factors.iter().enumerate() {
                *slot = factor.mul_add(self.values[k * self.stride + whole + d], *slot);
            }
        }
    }
}

/// **Two neighbouring queries' weighted sums of the value rows in one pass**: query 0 weights keys `a0..b0` by `factors0`, query 1 keys `a1..b1` by `factors1` (`a0 <= a1`,
/// `b0 <= b1`: positions increase). Each destination element is still a chain of fused multiply-adds in ascending key order, so every element has [`AxpyBlock`]'s bits; the
/// value rows both queries use are loaded once for two multiply-adds (the keys only query 0 has come first, the keys only query 1 has last).
struct AxpyBlockPair<'a> {
    factors0: &'a [f32],
    factors1: &'a [f32],
    a0: usize,
    a1: usize,
    values: &'a [f32],
    stride: usize,
    destination0: &'a mut [f32],
    destination1: &'a mut [f32],
}

impl FusedKernel for AxpyBlockPair<'_> {
    type Output = ();

    fn scalar(self) {
        let Self {
            factors0,
            factors1,
            a0,
            a1,
            values,
            stride,
            destination0,
            destination1,
            ..
        } = self;
        AxpyBlock {
            factors: factors0,
            values: &values[a0 * stride..],
            stride,
            destination: destination0,
        }
        .scalar();
        AxpyBlock {
            factors: factors1,
            values: &values[a1 * stride..],
            stride,
            destination: destination1,
        }
        .scalar();
    }

    /// x86 AVX2: the pair in `ymm` registers, 32 destination elements (four `ymm`) of each query at a time so the eight accumulators and the two splatted factors stay in registers: a
    /// value row's 32 elements are loaded once for both queries. Each element is still a chain of fused multiply-adds in ascending key order (the keys only query 0 has come first, the
    /// keys only query 1 has last), so every element has [`AxpyBlock`]'s bits.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::needless_range_loop)] // `r` indexes two accumulator arrays and names the value vector a load takes
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) {
        let lanes = token.avx2();
        let width = self.destination0.len();
        let b0 = self.a0 + self.factors0.len();
        let b1 = self.a1 + self.factors1.len();
        let mut at = 0;
        while at + 8 <= width {
            let groups = ((width - at) / 8).min(4);
            let mut acc0 = [lanes.f32x8_splat(0.0); 4];
            let mut acc1 = [lanes.f32x8_splat(0.0); 4];
            for r in 0..groups {
                acc0[r] = lanes.f32x8_load(
                    self.destination0[at + 8 * r..][..8]
                        .first_chunk::<8>()
                        .unwrap_or(&[0.0; 8]),
                );
                acc1[r] = lanes.f32x8_load(
                    self.destination1[at + 8 * r..][..8]
                        .first_chunk::<8>()
                        .unwrap_or(&[0.0; 8]),
                );
            }
            let load = |key: usize, r: usize| {
                lanes.f32x8_load(
                    self.values[key * self.stride + at + 8 * r..][..8]
                        .first_chunk::<8>()
                        .unwrap_or(&[0.0; 8]),
                )
            };
            // keys only query 0 has (the window's start), in ascending order
            for key in self.a0..self.a1.min(b0) {
                let f = lanes.f32x8_splat(self.factors0[key - self.a0]);
                for r in 0..groups {
                    acc0[r] = token.f32x8_fused_mul_add(f, load(key, r), acc0[r]);
                }
            }
            // keys both have
            for key in self.a1..b0 {
                let f0 = lanes.f32x8_splat(self.factors0[key - self.a0]);
                let f1 = lanes.f32x8_splat(self.factors1[key - self.a1]);
                for r in 0..groups {
                    let v = load(key, r);
                    acc0[r] = token.f32x8_fused_mul_add(f0, v, acc0[r]);
                    acc1[r] = token.f32x8_fused_mul_add(f1, v, acc1[r]);
                }
            }
            // keys only query 1 has (the window's end)
            for key in b0.max(self.a1)..b1 {
                let f = lanes.f32x8_splat(self.factors1[key - self.a1]);
                for r in 0..groups {
                    acc1[r] = token.f32x8_fused_mul_add(f, load(key, r), acc1[r]);
                }
            }
            for r in 0..groups {
                acc0[r].store_partial(&mut self.destination0[at + 8 * r..at + 8 * r + 8]);
                acc1[r].store_partial(&mut self.destination1[at + 8 * r..at + 8 * r + 8]);
            }
            at += 8 * groups;
        }
        // fewer than 8 elements remain: chained one at a time, as AxpyBlock does
        for d in at..width {
            for (k, &factor) in self.factors0.iter().enumerate() {
                self.destination0[d] = factor.mul_add(
                    self.values[(self.a0 + k) * self.stride + d],
                    self.destination0[d],
                );
            }
            for (k, &factor) in self.factors1.iter().enumerate() {
                self.destination1[d] = factor.mul_add(
                    self.values[(self.a1 + k) * self.stride + d],
                    self.destination1[d],
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::needless_range_loop)] // `r` indexes two accumulator arrays and names the value vector a load takes
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        let width = self.destination0.len();
        let b0 = self.a0 + self.factors0.len();
        let b1 = self.a1 + self.factors1.len();
        let mut at = 0;
        while at + 16 <= width {
            let groups = ((width - at) / 16).min(8);
            let mut acc0 = [token.f32x16_splat(0.0); 8];
            let mut acc1 = [token.f32x16_splat(0.0); 8];
            for r in 0..groups {
                acc0[r] = token.f32x16_load(
                    self.destination0[at + 16 * r..][..16]
                        .first_chunk::<16>()
                        .unwrap_or(&[0.0; 16]),
                );
                acc1[r] = token.f32x16_load(
                    self.destination1[at + 16 * r..][..16]
                        .first_chunk::<16>()
                        .unwrap_or(&[0.0; 16]),
                );
            }
            let load = |key: usize, r: usize| {
                token.f32x16_load(
                    self.values[key * self.stride + at + 16 * r..][..16]
                        .first_chunk::<16>()
                        .unwrap_or(&[0.0; 16]),
                )
            };
            // keys only query 0 has (the window's start), in ascending order
            for key in self.a0..self.a1.min(b0) {
                let f = token.f32x16_splat(self.factors0[key - self.a0]);
                for r in 0..groups {
                    acc0[r] = f.fused_mul_add(load(key, r), acc0[r]);
                }
            }
            // keys both have
            for key in self.a1..b0 {
                let f0 = token.f32x16_splat(self.factors0[key - self.a0]);
                let f1 = token.f32x16_splat(self.factors1[key - self.a1]);
                for r in 0..groups {
                    let v = load(key, r);
                    acc0[r] = f0.fused_mul_add(v, acc0[r]);
                    acc1[r] = f1.fused_mul_add(v, acc1[r]);
                }
            }
            // keys only query 1 has (the window's end)
            for key in b0.max(self.a1)..b1 {
                let f = token.f32x16_splat(self.factors1[key - self.a1]);
                for r in 0..groups {
                    acc1[r] = f.fused_mul_add(load(key, r), acc1[r]);
                }
            }
            for r in 0..groups {
                acc0[r].store_partial(&mut self.destination0[at + 16 * r..at + 16 * r + 16]);
                acc1[r].store_partial(&mut self.destination1[at + 16 * r..at + 16 * r + 16]);
            }
            at += 16 * groups;
        }
        // fewer than 16 elements remain: chained one at a time, as AxpyBlock does
        for d in at..width {
            for (k, &factor) in self.factors0.iter().enumerate() {
                self.destination0[d] = factor.mul_add(
                    self.values[(self.a0 + k) * self.stride + d],
                    self.destination0[d],
                );
            }
            for (k, &factor) in self.factors1.iter().enumerate() {
                self.destination1[d] = factor.mul_add(
                    self.values[(self.a1 + k) * self.stride + d],
                    self.destination1[d],
                );
            }
        }
    }

    /// NEON: the pair in four-lane registers, 32 destination elements (eight vectors) of each query at a time (sixteen accumulators and the two splatted factors), a value row's 32
    /// elements loaded once for both queries. Each element is still a chain of fused multiply-adds in ascending key order (the keys only query 0 has first, the keys only query 1
    /// last), so every element has [`AxpyBlock`]'s bits.
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::needless_range_loop)] // `r` indexes two accumulator arrays and names the value vector a load takes
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        let width = self.destination0.len();
        let b0 = self.a0 + self.factors0.len();
        let b1 = self.a1 + self.factors1.len();
        let mut at = 0;
        while at + 4 <= width {
            let groups = ((width - at) / 4).min(8);
            let mut acc0 = [token.f32x4_splat(0.0); 8];
            let mut acc1 = [token.f32x4_splat(0.0); 8];
            for r in 0..groups {
                acc0[r] = token.f32x4_load(
                    self.destination0[at + 4 * r..][..4]
                        .first_chunk::<4>()
                        .unwrap_or(&[0.0; 4]),
                );
                acc1[r] = token.f32x4_load(
                    self.destination1[at + 4 * r..][..4]
                        .first_chunk::<4>()
                        .unwrap_or(&[0.0; 4]),
                );
            }
            let load = |key: usize, r: usize| {
                token.f32x4_load(
                    self.values[key * self.stride + at + 4 * r..][..4]
                        .first_chunk::<4>()
                        .unwrap_or(&[0.0; 4]),
                )
            };
            // keys only query 0 has (the window's start), in ascending order
            for key in self.a0..self.a1.min(b0) {
                let f = token.f32x4_splat(self.factors0[key - self.a0]);
                for r in 0..groups {
                    acc0[r] = token.f32x4_fused_mul_add(f, load(key, r), acc0[r]);
                }
            }
            // keys both have
            for key in self.a1..b0 {
                let f0 = token.f32x4_splat(self.factors0[key - self.a0]);
                let f1 = token.f32x4_splat(self.factors1[key - self.a1]);
                for r in 0..groups {
                    let v = load(key, r);
                    acc0[r] = token.f32x4_fused_mul_add(f0, v, acc0[r]);
                    acc1[r] = token.f32x4_fused_mul_add(f1, v, acc1[r]);
                }
            }
            // keys only query 1 has (the window's end)
            for key in b0.max(self.a1)..b1 {
                let f = token.f32x4_splat(self.factors1[key - self.a1]);
                for r in 0..groups {
                    acc1[r] = token.f32x4_fused_mul_add(f, load(key, r), acc1[r]);
                }
            }
            for r in 0..groups {
                if let Some(out) =
                    self.destination0[at + 4 * r..at + 4 * r + 4].first_chunk_mut::<4>()
                {
                    acc0[r].store(out);
                }
                if let Some(out) =
                    self.destination1[at + 4 * r..at + 4 * r + 4].first_chunk_mut::<4>()
                {
                    acc1[r].store(out);
                }
            }
            at += 4 * groups;
        }
        // fewer than 4 elements remain: chained one at a time, as AxpyBlock does
        for d in at..width {
            for (k, &factor) in self.factors0.iter().enumerate() {
                self.destination0[d] = factor.mul_add(
                    self.values[(self.a0 + k) * self.stride + d],
                    self.destination0[d],
                );
            }
            for (k, &factor) in self.factors1.iter().enumerate() {
                self.destination1[d] = factor.mul_add(
                    self.values[(self.a1 + k) * self.stride + d],
                    self.destination1[d],
                );
            }
        }
    }
}

/// `destination[j] = factor * v[j] + destination[j]`, each a fused multiply-add: independent lanes, so every body has the scalar body's bits.
struct Axpy<'a> {
    factor: f32,
    v: &'a [f32],
    destination: &'a mut [f32],
}

impl FusedKernel for Axpy<'_> {
    type Output = ();

    fn scalar(self) {
        for (d, &v) in self.destination.iter_mut().zip(self.v) {
            *d = self.factor.mul_add(v, *d);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) {
        let factor = token.f32x4_splat(self.factor);
        let whole = self.destination.len().min(self.v.len()) / 4 * 4;
        let (head, tail) = self.destination.split_at_mut(whole);
        for (d, v) in head
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.v.as_chunks::<4>().0)
        {
            let sum = token.f32x4_fused_mul_add(factor, token.f32x4_load(v), token.f32x4_load(d));
            sum.store(d);
        }
        for (d, &v) in tail.iter_mut().zip(&self.v[whole..]) {
            *d = self.factor.mul_add(v, *d);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, token: tenta_cpu_simd::Avx2Fma) {
        let lanes = token.avx2();
        let factor = lanes.f32x8_splat(self.factor);
        let whole = self.destination.len().min(self.v.len()) / 8 * 8;
        let (head, tail) = self.destination.split_at_mut(whole);
        for (d, v) in head
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(self.v.as_chunks::<8>().0)
        {
            let sum = token.f32x8_fused_mul_add(factor, lanes.f32x8_load(v), lanes.f32x8_load(d));
            sum.store(d);
        }
        for (d, &v) in tail.iter_mut().zip(&self.v[whole..]) {
            *d = self.factor.mul_add(v, *d);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        let factor = token.f32x16_splat(self.factor);
        let whole = self.destination.len().min(self.v.len()) / 16 * 16;
        let (head, tail) = self.destination.split_at_mut(whole);
        for (d, v) in head
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(self.v.as_chunks::<16>().0)
        {
            let sum = factor.fused_mul_add(token.f32x16_load(v), token.f32x16_load(d));
            sum.store(d);
        }
        for (d, &v) in tail.iter_mut().zip(&self.v[whole..]) {
            *d = self.factor.mul_add(v, *d);
        }
    }
}

/// The attention as it was before the vector bodies and the pool: the oracle the bit test compares the production one with.
#[cfg(test)]
fn attention_reference(
    query: &[f32],
    key: &[u16],
    value: &[u16],
    shape: Attention,
    into: &mut [f32],
) -> io::Result<()> {
    let q_width = extent(shape.query_heads, shape.head_dim)?;
    let kv_width = extent(shape.kv_heads, shape.head_dim)?;
    if shape.rows == 0
        || q_width == 0
        || kv_width == 0
        || !shape.query_heads.is_multiple_of(shape.kv_heads)
        || query.len() != extent(shape.rows, q_width)?
        || key.len() != extent(shape.rows, kv_width)?
        || value.len() != key.len()
        || into.len() != query.len()
        || !shape.scale.is_finite()
    {
        return Err(invalid("CPU encoder attention geometry"));
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(shape.rows)
        .min(MAX_WORKERS);
    let tile = shape.rows.div_ceil(workers);
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(extent(workers, shape.rows)?)
        .map_err(io::Error::other)?;
    scores.resize(extent(workers, shape.rows)?, 0.0_f32);
    std::thread::scope(|scope| -> io::Result<()> {
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(workers)
            .map_err(io::Error::other)?;
        for (tile_index, (output, scores)) in into
            .chunks_mut(tile * q_width)
            .zip(scores.chunks_exact_mut(shape.rows))
            .enumerate()
        {
            handles.push(
                std::thread::Builder::new()
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn_scoped(scope, move || {
                        for (i, row) in output.chunks_mut(q_width).enumerate() {
                            let position = tile_index * tile + i;
                            let first = shape.radius.map_or(0, |r| position.saturating_sub(r));
                            let last = if shape.bidirectional {
                                shape.radius.map_or(shape.rows, |r| {
                                    position.saturating_add(r).saturating_add(1).min(shape.rows)
                                })
                            } else {
                                position + 1
                            };
                            for head in 0..shape.query_heads {
                                let kv_head = head / (shape.query_heads / shape.kv_heads);
                                let q = &query[position * q_width + head * shape.head_dim..]
                                    [..shape.head_dim];
                                let mut maximum = f32::NEG_INFINITY;
                                for (at, score) in
                                    scores.iter_mut().enumerate().take(last).skip(first)
                                {
                                    let k = &key[at * kv_width + kv_head * shape.head_dim..]
                                        [..shape.head_dim];
                                    let mut sums = [0.0_f32; 8];
                                    for (q, k) in
                                        q.as_chunks::<8>().0.iter().zip(k.as_chunks::<8>().0.iter())
                                    {
                                        for j in 0..8 {
                                            sums[j] = q[j]
                                                .mul_add(tenta_quant::fp16_to_f32(k[j]), sums[j]);
                                        }
                                    }
                                    let mut sum = sums.iter().sum::<f32>();
                                    for (&q, &k) in q[shape.head_dim / 8 * 8..]
                                        .iter()
                                        .zip(&k[shape.head_dim / 8 * 8..])
                                    {
                                        sum = q.mul_add(tenta_quant::fp16_to_f32(k), sum);
                                    }
                                    *score = sum * shape.scale;
                                    maximum = maximum.max(*score);
                                }
                                let mut denominator = 0.0_f32;
                                for score in &mut scores[first..last] {
                                    *score = (*score - maximum).exp();
                                    denominator += *score;
                                }
                                let output = &mut row[head * shape.head_dim..][..shape.head_dim];
                                output.fill(0.0);
                                for (at, &score) in scores.iter().enumerate().take(last).skip(first)
                                {
                                    let v = &value[at * kv_width + kv_head * shape.head_dim..]
                                        [..shape.head_dim];
                                    let factor = score / denominator;
                                    for (destination, &v) in output.iter_mut().zip(v) {
                                        *destination = factor
                                            .mul_add(tenta_quant::fp16_to_f32(v), *destination);
                                    }
                                }
                            }
                        }
                    })?,
            );
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| io::Error::other("CPU attention worker panicked"))?;
        }
        Ok(())
    })?;
    if into.iter().any(|x| !x.is_finite()) {
        return Err(invalid("CPU encoder attention is nonfinite"));
    }
    Ok(())
}

#[cfg(test)]
mod dispatch_timing {
    /// Diagnostic timer (not a result): what one empty fork-join of the shared pool costs.
    /// Diagnostic timer (not a result): one RMS normalisation of 110 rows of 1,024 and of 880 rows of 128.
    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture normalize_timing"]
    fn normalize_timing() {
        for (rows, width) in [(110_usize, 1024_usize), (880, 128), (110, 2560)] {
            let mut data: Vec<f32> = (0..rows * width)
                .map(|i| (i % 97) as f32 / 50.0 - 1.0)
                .collect();
            let weight: Vec<f32> = (0..width).map(|i| 1.0 + (i % 7) as f32 / 100.0).collect();
            let started = std::time::Instant::now();
            let rounds = 300;
            for _ in 0..rounds {
                super::normalize(&mut data, width, Some(&weight), 1e-6).unwrap();
            }
            let each = started.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
            println!(
                "normalize {rows}x{width}: {each:.1} us a call, {:.2} ns an element",
                each * 1e3 / (rows * width) as f64
            );
        }
    }

    /// **A short request's passes stay in one domain; a long prompt's take the machine.** The threshold is a pure function of the pass's multiply-adds ([`wide_pass`]); the lease follows it
    /// (at most eight participants below it, whatever the machine; a test that forces a participant count keeps that count).
    ///
    /// **Mutation caught:** a threshold below a 12-token input through a 768-wide model (the GB10 regression of 2e1e97007), one above the products of a long prompt, a forced count ignored.
    #[test]
    fn a_small_pass_leases_inside_one_domain_and_a_large_one_may_span() {
        use super::{LeaseCapped as _, WIDE_PASS_MACS, wide_pass, with_participants};
        use tenta_cpu_simd::WorkerPool;
        // 12 tokens x 768 x 1,152: the widest pass of a short EmbeddingGemma request
        assert!(!wide_pass(12 * 768 * 1152));
        // 8 rows x 4,096 x 14,336 (a Bielik feed-forward decode) and 640 tokens x 768 x 3,072
        assert!(wide_pass(8 * 4096 * 14336));
        assert!(wide_pass(640 * 768 * 3072));
        assert!(!wide_pass(WIDE_PASS_MACS - 1) && wide_pass(WIDE_PASS_MACS));
        // a decode step (few rows) streams its weights: a Bielik K/V projection (one row, 4,096 x 1,024) takes the machine, a 12-token encoder pass of up to 10.6 M and a tiny decode product do not
        use super::{WIDE_DECODE_MACS, wide_product};
        assert!(wide_product(4096 * 1024, 1));
        assert!(!wide_product(12 * 768 * 768, 12));
        assert!(!wide_product(768 * 768, 1) && !wide_product(WIDE_DECODE_MACS - 1, 1));
        assert!(wide_product(WIDE_DECODE_MACS, 8) && !wide_product(WIDE_DECODE_MACS, 9));
        let pool = WorkerPool::global();
        assert!(
            pool.lease_for(12 * 768 * 1152).participants()
                <= tenta_cpu_simd::pool::MAX_PARTICIPANTS
        );
        assert!(pool.lease_capped().participants() <= tenta_cpu_simd::pool::MAX_PARTICIPANTS);
        // a forced count is the count (at most what the machine grants)
        with_participants(3, || {
            assert!(pool.lease_for(usize::MAX).participants() <= 3);
        });
    }

    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture fork_join"]
    fn fork_join() {
        use tenta_cpu_simd::WorkerPool;
        for tasks in [8_usize, 32] {
            let started = std::time::Instant::now();
            let rounds = 5_000;
            for _ in 0..rounds {
                WorkerPool::global()
                    .lease(tenta_cpu_simd::pool::MAX_PARTICIPANTS)
                    .run(tasks, &|_| {});
            }
            println!(
                "fork_join {tasks} empty tasks: {:.1} us a round",
                started.elapsed().as_secs_f64() * 1e6 / f64::from(rounds)
            );
        }
    }
}

thread_local! {
    /// The participants the passes made on this thread lease: [`WHOLE_MACHINE`] (every L3 domain's workers), unless a test forces a count.
    static CAP: std::cell::Cell<usize> = const { std::cell::Cell::new(WHOLE_MACHINE) };
}

/// Runs `body` with every encoder pass of this thread leasing `count` participants (up to eight from one L3 domain; more from both domains, half from each). No bit of any pass depends on
/// the count: the permanent test `the_participants_change_no_bit` runs the passes at 1, 2, 3, 5, 8, 12 and 16.
#[cfg(test)]
pub(crate) fn with_participants<R>(count: usize, body: impl FnOnce() -> R) -> R {
    let before = CAP.with(|cell| cell.replace(count.max(1)));
    let result = body();
    CAP.with(|cell| cell.set(before));
    result
}

/// The default of [`CAP`]: the pass decides by its work. A pass that knows its multiply-adds ([`LeaseCapped::lease_for`]) leases workers from every L3 domain only when
/// the work is [`WIDE_PASS_MACS`] or more; every other pass, and every small one, leases at most eight inside one domain, fast cores first (`WorkerPool::lease`). No bit of
/// any pass depends on the participant count (`the_participants_change_no_bit`).
const WHOLE_MACHINE: usize = 0;

/// **The work (multiply-adds) from which a pass takes helpers of every L3 domain.** Waking the second domain and waiting for its slowest participant (on a mixed machine an
/// efficiency core) costs about as much as a pass of a few million multiply-adds takes in all, so a short request's passes (a 12-token input through a 768-wide model is 7 to 10.6
/// million a product, under the 16.8 million of this threshold) stay in one domain, where a whole-machine lease made them 2.7x slower on a GB10 and 5 % on a 5900X; the products of a
/// long prompt or a wide decode (tens to hundreds of millions) take the whole machine. A decode step, which streams its weights, is judged by [`wide_product`] instead.
/// Measured against the whole-machine lease on a 5900X, same-round pairs: 64 million cost a Bielik 7B 2 % (its decode products stayed local) before the decode rule existed; with the
/// decode rule it gained EmbeddingGemma short requests 2 to 10 % and cost Jina short requests 1 to 3 %; 16.8 million with the decode rule is neutral within the run-to-run variation on
/// every cell, which is the one taken.
pub(crate) const WIDE_PASS_MACS: usize = 1 << 24;

/// Multiply-adds an element of an elementwise pass (a norm, an activation, a rotation, a copy) counts for when its lease is sized: a norm reads the row twice and takes a root, an
/// activation an exponential, so about sixteen.
pub(crate) const ELEMENT_MACS: usize = 16;

/// Whether a pass of `macs` multiply-adds takes the whole machine.
pub(crate) const fn wide_pass(macs: usize) -> bool {
    macs >= WIDE_PASS_MACS
}

/// The most rows of a product that count as a decode step, whose time is the weights' stream from memory, not arithmetic.
pub(crate) const DECODE_ROWS: usize = 8;
/// The weights (multiply-adds of one row) from which a decode step's product takes the whole machine: it streams its weights, so both domains' memory channels help, where a
/// 12-token encoder pass (a barrier-bound one) of the same size does not.
pub(crate) const WIDE_DECODE_MACS: usize = 1 << 21;

/// Whether a product of `macs` multiply-adds over `rows` rows takes the whole machine: a large one, or a decode step (few rows) whose weights are worth streaming through both domains.
pub(crate) const fn wide_product(macs: usize, rows: usize) -> bool {
    wide_pass(macs) || (rows <= DECODE_ROWS && macs >= WIDE_DECODE_MACS)
}

/// **The most participants a pass of `macs` multiply-adds over `rows` rows runs on at once** ([`LeaseCapped::lease_for_rows`]):
/// the whole machine's pool for a wide one (at most [`tenta_cpu_simd::MAX_SPANNING_PARTICIPANTS`]), else at most
/// [`tenta_cpu_simd::pool::MAX_PARTICIPANTS`], the caller included: what bounds the tasks whose buffers are alive at once.
/// The pool is sized to the physical cores this process may use (at most `pool::MAX_WORKERS`), read from the topology
/// without starting it, so a planning call starts no thread.
pub(crate) fn participants(macs: usize, rows: usize) -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    let machine = *WORKERS.get_or_init(|| {
        tenta_cpu_simd::topology::CpuTopology::detect()
            .physical_cores()
            .min(tenta_cpu_simd::pool::MAX_WORKERS)
    }) + 1;
    if wide_product(macs, rows) {
        machine.min(tenta_cpu_simd::MAX_SPANNING_PARTICIPANTS)
    } else {
        machine.min(tenta_cpu_simd::pool::MAX_PARTICIPANTS)
    }
}

/// The lease of an encoder pass: `CAP` participants.
pub(crate) trait LeaseCapped {
    fn lease_capped(&self) -> tenta_cpu_simd::pool::Lease<'_>;
    /// The lease of a pass of `macs` multiply-adds: the whole machine from [`WIDE_PASS_MACS`], else [`Self::lease_capped`].
    fn lease_for(&self, macs: usize) -> tenta_cpu_simd::pool::Lease<'_>;
    /// The lease of a product of `macs` multiply-adds over `rows` rows ([`wide_product`]).
    fn lease_for_rows(&self, macs: usize, rows: usize) -> tenta_cpu_simd::pool::Lease<'_>;
}

impl LeaseCapped for WorkerPool {
    fn lease_capped(&self) -> tenta_cpu_simd::pool::Lease<'_> {
        let count = CAP.with(std::cell::Cell::get);
        if count == WHOLE_MACHINE {
            self.lease(tenta_cpu_simd::pool::MAX_PARTICIPANTS)
        } else if count <= tenta_cpu_simd::pool::MAX_PARTICIPANTS {
            self.lease(count)
        } else {
            self.lease_spanning(count / 2)
        }
    }

    fn lease_for(&self, macs: usize) -> tenta_cpu_simd::pool::Lease<'_> {
        self.lease_for_rows(macs, usize::MAX)
    }

    fn lease_for_rows(&self, macs: usize, rows: usize) -> tenta_cpu_simd::pool::Lease<'_> {
        if CAP.with(std::cell::Cell::get) == WHOLE_MACHINE && wide_product(macs, rows) {
            self.lease_spanning(tenta_cpu_simd::MAX_SPANNING_PARTICIPANTS)
        } else {
            self.lease_capped()
        }
    }
}
