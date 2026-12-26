// =============================================================================
// File: nano_short.metal
// Description: NemoChonk Nano's greedy pick out of the high five bits of its output matrix's codes: the copy, the bounds of every
//              score, the rows that may hold the greatest, their whole products and the record of the pick.
// Example: compiled behind nano_math.metal and picks.metal by NanoShort::compile in nano/on_device/short.rs.
// =============================================================================

// The rule is tenta_quant::short_codes. The whole product of a row that stays has the bits of nano_coded.metal's: of every 32
// columns the exact integer, rounded once, times the row's scale, and one fma onto the sum, blocks ascending.

// Field for field the words of nano/on_device/short.rs. The places are bytes of the pass's room.
struct NanoShort {
    uint width;
    uint rows;
    uint inputs;
    uint most;     // the rows that stay before the whole matrix is multiplied instead
    uint halves;   // the inputs in half precision, their greatest number 512
    uint offsets;  // of every block of an input 0.4375 times its sum
    uint codes;    // the inputs' 16-bit codes
    uint sizes;    // and their scales
    uint heads;    // of every input its length, and what its halves are multiplied by to be it
    uint uppers;   // every score's upper bound, input after input
    uint marks;    // of every 64 rows the greatest upper bound and the greatest lower one
    uint values;   // the whole products
    uint list;     // how many rows stay, then their tokens
    uint heard;    // tokens a pick may answer
    uint launches; // of the whole matrix's road
    float weights; // the rounding of a row's bound
    float scales;
};

constant constexpr uint NANO_SHORT_INPUTS = 6;
constant constexpr uint NANO_SHORT_BLOCKS = 96;
constant constexpr uint NANO_SHORT_WIDTH = 32 * NANO_SHORT_BLOCKS;
constant constexpr uint NANO_SHORT_ROWS = 64;

// ---- the copy -----------------------------------------------------------------

// Four rows lie beside one another, a lane of a word each. A block of 32 columns is five words: six codes of five bits in the
// low thirty of a word, and the last two codes in the words' high two. A round's 32 blocks lie by lanes. Behind the words
// come the scales, as the file has them.
kernel void nano_short_lay(device const uchar *matrix [[buffer(0)]],
                           device uint4 *words [[buffer(1)]],
                           device float4 *bounds [[buffer(2)]],
                           constant NanoShort &shape [[buffer(3)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint blocks = shape.width / 32;
    device half4 *scales = (device half4 *)(words + shape.rows / 4 * blocks * 5) + group * blocks;
    words += group * blocks * 5;
    float4 rests = 0.0f, weights = 0.0f, sizes = 0.0f;
    for (uint first = 0; first < blocks; first += 32) {
        const uint b = first + lane;
        uint4 word[5] = {0, 0, 0, 0, 0};
        half4 scale;
        int4 rest = 0, weight = 0;
        for (uint r = 0; r < 4; ++r) {
            device const uchar *own = matrix + ((4 * group + r) * blocks + b) * 34;
            scale[r] = *(device const half *)own;
            uint last = 0;
            for (uint i = 0; i < 32; ++i) {
                const int code = as_type<char>(own[2 + i]);
                const int low = 2 * (code & 7) - 7;
                const uint high = uint(code >> 3) & 31;
                rest[r] += low * low;
                weight[r] += code * code;
                if (i < 30) {
                    word[i / 6][r] |= high << (5 * (i % 6));
                } else {
                    last |= high << (5 * (i - 30));
                }
            }
            for (uint w = 0; w < 5; ++w) word[w][r] |= (last >> (2 * w)) << 30;
        }
        for (uint w = 0; w < 5; ++w) words[(5 * first) + 32 * w + lane] = word[w];
        scales[b] = scale;
        const float4 square = float4(scale) * float4(scale);
        rests = fma(square, 0.25f * float4(rest), rests);
        weights = fma(square, float4(weight), weights);
        sizes += square;
    }
    const float4 own = sqrt(simd_sum(rests)) + shape.weights * sqrt(simd_sum(weights)) +
                       shape.scales * sqrt(simd_sum(32.0f * sizes) / 32.0f);
    // the sums above round some forty times
    if (lane == 0) bounds[group] = own * 1.00001f;
}

// ---- the readouts ---------------------------------------------------------------

// A readout below 1e-20 or above 1e20 has no length to rest on, and neither has one without a number: every row stays.
kernel void nano_short_read(device const float *x [[buffer(0)]],
                            device uchar *room [[buffer(1)]],
                            constant NanoShort &shape [[buffer(2)]],
                            uint input [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint blocks = shape.width / 32;
    device const float4 *own = (device const float4 *)(x + input * shape.width);
    device half4 *halves = (device half4 *)(room + shape.halves) + input * blocks * 8;
    device short4 *codes = (device short4 *)(room + shape.codes) + input * blocks * 8;
    device float *offsets = (device float *)(room + shape.offsets) + input * blocks;
    device float *sizes = (device float *)(room + shape.sizes) + input * blocks;
    uint greatest[NANO_SHORT_BLOCKS / 32];
    uint all = 0;
    for (uint first = 0; first < blocks; first += 32) {
        uint near = 0;
        for (uint q = 0; q < 8; ++q) near = max(near, nano_greatest(nano_magnitudes(own[(first + lane) * 8 + q])));
        greatest[first / 32] = near;
        all = max(all, near);
    }
    all = simd_max(all);
    const float most = as_type<float>(all);
    const bool some = all < 0x7f800000u && most >= 1e-20f && most <= 1e20f;
    const float back = some ? 512.0f / most : 0.0f;
    float squares = 0.0f;
    for (uint first = 0; first < blocks; first += 32) {
        const uint b = first + lane;
        const NanoCodedBlock coded = nano_coded_block(greatest[first / 32]);
        sizes[b] = coded.scale;
        float sum = 0.0f;
        for (uint q = 0; q < 8; ++q) {
            const float4 v = own[b * 8 + q];
            codes[b * 8 + q] = short4(nano_coded_four(v, coded.back));
            const float4 scaled = some ? v * back : float4(0.0f);
            const half4 near = half4(scaled);
            halves[b * 8 + q] = near;
            sum += dot(float4(near), float4(1.0f));
            squares += dot(scaled, scaled);
        }
        offsets[b] = 0.4375f * sum;
    }
    squares = simd_sum(squares);
    const float by = most / 512.0f;
    device float2 *heads = (device float2 *)(room + shape.heads);
    if (lane == 0) heads[input] = some ? float2(sqrt(squares) * 1.00001f * by, by) : float2(INFINITY, 0.0f);
}

// ---- the bounds of every score ---------------------------------------------------

// A SIMD group answers four rows for every input: a word is read once. Six products add in half precision, a block's words in
// single.
template <uint INPUTS>
kernel void nano_short_scan(device const uint4 *words [[buffer(0)]],
                            device const float4 *bounds [[buffer(1)]],
                            device uchar *room [[buffer(2)]],
                            constant NanoShort &shape [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint side [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint G = NANO_SHORT_ROWS / 4;
    threadgroup float2 staged[INPUTS][G];
    constexpr uint blocks = NANO_SHORT_BLOCKS;
    const uint four = G * group + side;
    device const half4 *scales = (device const half4 *)(words + shape.rows / 4 * blocks * 5) + four * blocks;
    words += four * blocks * 5;
    device const half *x = (device const half *)(room + shape.halves);
    device const float *offsets = (device const float *)(room + shape.offsets);
    float4 sum[INPUTS];
    NANO_EVERY for (uint j = 0; j < INPUTS; ++j) sum[j] = 0.0f;
    for (uint first = 0; first < blocks; first += 32) {
        const uint b = first + lane;
        float4 part[INPUTS];
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) part[j] = offsets[j * blocks + b];
        uint4 last = 0;
        // The loop stays rolled and an input is read three halves at a time: every other form tried took up to four times as
        // long at some number of inputs (measured, M5 Max).
        _Pragma("clang loop unroll(disable)") for (uint w = 0; w < 5; ++w) {
            const uint4 word = words[5 * first + 32 * w + lane];
            last |= (word >> 30) << (2 * w);
            half4 code[6];
            NANO_EVERY for (uint i = 0; i < 6; ++i) code[i] = half4(extract_bits(as_type<int4>(word), 5 * i, 5));
            half4 near[INPUTS];
            NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
                device const packed_half3 *own = (device const packed_half3 *)(x + j * NANO_SHORT_WIDTH + b * 32 + 6 * w);
                const half3 low = own[0];
                const half3 high = own[1];
                half4 sum = code[0] * low.x;
                sum = fma(code[1], half4(low.y), sum);
                sum = fma(code[2], half4(low.z), sum);
                sum = fma(code[3], half4(high.x), sum);
                sum = fma(code[4], half4(high.y), sum);
                near[j] = fma(code[5], half4(high.z), sum);
            }
            NANO_EVERY for (uint j = 0; j < INPUTS; ++j) part[j] += float4(near[j]);
        }
        const half4 code[2] = {half4(extract_bits(as_type<int4>(last), 0, 5)), half4(extract_bits(as_type<int4>(last), 5, 5))};
        const float4 scale = float4(scales[b]);
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
            device const half *own = x + j * NANO_SHORT_WIDTH + b * 32 + 30;
            part[j] += float4(fma(code[1], half4(own[1]), code[0] * half4(own[0])));
            sum[j] = fma(part[j], scale, sum[j]);
        }
    }
    const float4 bound = bounds[four];
    const bool4 hushed = bound < 0.0f;
    device float4 *uppers = (device float4 *)(room + shape.uppers);
    device const float2 *heads = (device const float2 *)(room + shape.heads);
    NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
        const float2 head = heads[j];
        const float4 score = 8.0f * head.y * simd_sum(sum[j]);
        const float4 around = bound * head.x;
        float4 upper = score + around;
        float4 lower = score - around;
        upper = select(select(upper, INFINITY, isnan(upper)), -INFINITY, hushed);
        lower = select(float4(-INFINITY), lower, isfinite(lower) && !hushed);
        if (lane != 0) continue;
        uppers[j * shape.rows / 4 + four] = upper;
        staged[j][side] = float2(max(max(upper.x, upper.y), max(upper.z, upper.w)),
                                 max(max(lower.x, lower.y), max(lower.z, lower.w)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (side != 0) return;
    device float2 *marks = (device float2 *)(room + shape.marks);
    NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
        const float2 own = simd_max(lane < G ? staged[j][lane] : float2(-INFINITY));
        if (lane == 0) marks[j * shape.rows / NANO_SHORT_ROWS + group] = own;
    }
}

#define NANO_SHORT_SCAN(inputs)                                                                                  \
    template [[host_name("nano_short_scan_" #inputs)]] kernel void nano_short_scan<inputs>(                       \
        device const uint4 *, device const float4 *, device uchar *, constant NanoShort &, uint, uint, uint);
NANO_SHORT_SCAN(1)
NANO_SHORT_SCAN(2)
NANO_SHORT_SCAN(3)
NANO_SHORT_SCAN(4)
NANO_SHORT_SCAN(5)
NANO_SHORT_SCAN(6)

// ---- the rows that stay ----------------------------------------------------------

inline bool nano_short_stays(float upper, float least) { return upper != -INFINITY && !(upper < least); }

// One threadgroup. A row that stays for any input is multiplied for all of them. The grids are first those of the two kernels
// below, then those of the whole matrix's launches: one of the two roads is taken back.
kernel void nano_short_list(device uchar *room [[buffer(0)]],
                            device uint *grids [[buffer(1)]],
                            constant NanoShort &shape [[buffer(2)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint side [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SIDES = 16;
    threadgroup float staged[NANO_SHORT_INPUTS][SIDES];
    threadgroup atomic_uint stay;
    device const float *uppers = (device const float *)(room + shape.uppers);
    device const float2 *marks = (device const float2 *)(room + shape.marks);
    device uint *list = (device uint *)(room + shape.list);
    const uint groups = shape.rows / NANO_SHORT_ROWS;
    if (tid == 0) atomic_store_explicit(&stay, 0, memory_order_relaxed);
    float least[NANO_SHORT_INPUTS];
    for (uint j = 0; j < shape.inputs; ++j) {
        float own = -INFINITY;
        for (uint g = tid; g < groups; g += threads) own = max(own, marks[j * groups + g].y);
        own = simd_max(own);
        if (lane == 0) staged[j][side] = own;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < shape.inputs; ++j) {
        least[j] = simd_max(lane < threads / 32 ? staged[j][lane] : -INFINITY);
    }
    for (uint g = tid; g < groups; g += threads) {
        bool some = false;
        for (uint j = 0; j < shape.inputs; ++j) some = some || nano_short_stays(marks[j * groups + g].x, least[j]);
        if (!some) continue;
        if (atomic_load_explicit(&stay, memory_order_relaxed) > shape.most) break;
        for (uint r = NANO_SHORT_ROWS * g; r < NANO_SHORT_ROWS * (g + 1); ++r) {
            bool stays = false;
            for (uint j = 0; j < shape.inputs; ++j) {
                stays = stays || nano_short_stays(uppers[j * shape.rows + r], least[j]);
            }
            if (!stays) continue;
            const uint at = atomic_fetch_add_explicit(&stay, 1, memory_order_relaxed);
            if (at < shape.most) list[1 + at] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    const uint count = atomic_load_explicit(&stay, memory_order_relaxed);
    const bool whole = count > shape.most;
    list[0] = count;
    grids[0] = whole ? 0 : count;
    grids[3] = whole ? 0 : shape.inputs;
    grids[1] = grids[2] = grids[4] = grids[5] = 1;
    if (whole) return;
    for (uint i = 0; i < 3 * shape.launches; ++i) grids[6 + i] = 0;
}

// ---- their whole products, and the pick ------------------------------------------

// A SIMD group a row that stays.
kernel void nano_short_whole(device const uchar *matrix [[buffer(0)]],
                             device uchar *room [[buffer(1)]],
                             constant NanoShort &shape [[buffer(2)]],
                             uint at [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float parts[NANO_SHORT_INPUTS][NANO_SHORT_BLOCKS];
    threadgroup float scales[NANO_SHORT_BLOCKS];
    const uint blocks = shape.width / 32;
    const uint token = ((device const uint *)(room + shape.list))[1 + at];
    matrix += token * blocks * 34;
    device const short4 *codes = (device const short4 *)(room + shape.codes);
    device const float *sizes = (device const float *)(room + shape.sizes);
    for (uint b = lane; b < blocks; b += 32) {
        device const uchar *unit = matrix + b * 34;
        int sum[NANO_SHORT_INPUTS] = {0, 0, 0, 0, 0, 0};
        for (uint q = 0; q < 8; ++q) {
            const int4 own = int4(char4(*(device const packed_char4 *)(unit + 2 + 4 * q)));
            for (uint j = 0; j < shape.inputs; ++j) {
                const int4 of = own * int4(codes[(j * blocks + b) * 8 + q]);
                sum[j] += of.x + of.y + of.z + of.w;
            }
        }
        scales[b] = float(*(device const half *)unit);
        for (uint j = 0; j < shape.inputs; ++j) parts[j][b] = float(sum[j]) * sizes[j * blocks + b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= shape.inputs) return;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) acc = fma(parts[lane][b], scales[b], acc);
    ((device float *)(room + shape.values))[lane * shape.most + at] = acc;
}

// The record of pick_rows_f32 over the rows that stay: a row left out is one above negative infinity.
kernel void nano_short_pick(device const uchar *room [[buffer(0)]],
                            device uint *records [[buffer(1)]],
                            constant NanoShort &shape [[buffer(2)]],
                            uint input [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    device const uint *list = (device const uint *)(room + shape.list);
    device const uint *values = (device const uint *)(room + shape.values) + input * shape.most;
    const uint count = list[0];
    int key = 0;
    uint bits = PICK_NEGATIVE_INFINITY;
    uint at = PICK_NONE;
    uint above = 0;
    for (uint i = lane; i < count; i += 32) {
        const uint element = values[i];
        if ((element & 0x7fffffffu) > 0x7f800000u) continue;
        above += element != PICK_NEGATIVE_INFINITY ? 1u : 0u;
        const int own = pick_rows_key(element);
        if (pick_rows_beats(own, list[1 + i], key, at)) {
            key = own;
            bits = element;
            at = list[1 + i];
        }
    }
    for (uint offset = 16; offset > 0; offset >>= 1) {
        const int other_key = simd_shuffle_xor(key, offset);
        const uint other_bits = simd_shuffle_xor(bits, offset);
        const uint other_at = simd_shuffle_xor(at, offset);
        if (pick_rows_beats(other_key, other_at, key, at)) {
            key = other_key;
            bits = other_bits;
            at = other_at;
        }
    }
    above = simd_sum(above);
    if (lane != 0) return;
    device uint *record = records + 4 * input;
    record[0] = at;
    record[1] = shape.heard - count + above;
    record[2] = bits;
    record[3] = 0;
}
