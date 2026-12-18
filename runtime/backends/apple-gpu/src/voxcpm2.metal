// VoxCPM2 kernels (ADR-0071): what the model does around its products, which are the shared resident products
// (the decode tile and the prompt product over the Q8 step and half planes). Activations are f32 rows, a product's
// input a half copy written by the kernel before it; the two LMs' keys and values are half. Every kernel takes its
// parameters as sixteen 32-bit words. A row's values are a function of its own inputs alone: no kernel sums across
// rows, so a row is the same alone and in any batch.
#include <metal_stdlib>
using namespace metal;

struct P16 {
    uint w[16];
};

inline float word_f(constant P16 &p, uint i) { return as_type<float>(p.w[i]); }

// A threadgroup's sum in a fixed order: each SIMD group's total, then those in index order.
inline float group_sum(float value, threadgroup float *shared, uint tid, uint threads) {
    value = simd_sum(value);
    const uint lane = tid % 32, simd = tid / 32;
    if (lane == 0) {
        shared[simd] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < (threads + 31) / 32; ++s) {
        total += shared[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float silu(float x) { return x / (1.0f + exp(-x)); }

// Snake: x + 1/(alpha + 1e-9) sin^2(alpha x).
inline float snake(float x, float alpha) {
    const float s = precise::sin(alpha * x);
    return x + (1.0f / (alpha + 1e-9f)) * (s * s);
}

// ---------------------------------------------------------------------------------------------------------------
// vox_add_norm: per row (a threadgroup of 256): `hidden += delta` where w[3] says so, then
// `out = hidden / sqrt(mean(hidden^2) + eps) * weight`, written half (w[4] = 1) or f32.
// w: 0 width, 1 eps bits, 2 (unused), 3 add, 4 half output, 5 output row stride (elements).
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_add_norm(device float *hidden [[buffer(0)]],
                         device const float *delta [[buffer(1)]],
                         device const float *weight [[buffer(2)]],
                         device void *out [[buffer(3)]],
                         constant P16 &p [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint threads [[threads_per_threadgroup]]) {
    threadgroup float shared[32];
    const uint width = p.w[0];
    device float *h = hidden + ulong(row) * width;
    device const float *d = delta + ulong(row) * width;
    float squares = 0.0f;
    for (uint i = tid; i < width; i += threads) {
        float v = h[i];
        if (p.w[3] != 0) {
            v = v + d[i];
            h[i] = v;
        }
        squares += v * v;
    }
    const float total = group_sum(squares, shared, tid, threads);
    const float scale = 1.0f / sqrt(total / float(width) + word_f(p, 1));
    const ulong base = ulong(row) * p.w[5];
    for (uint i = tid; i < width; i += threads) {
        const float v = (h[i] * scale) * weight[i];
        if (p.w[4] != 0) {
            ((device half *)out)[base + i] = half(v);
        } else {
            ((device float *)out)[base + i] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Where a key or value row lives. A segment's keys (LocEnc, LocDiT) lie flat in one buffer from the row record's base; a
// seat's (both LMs) lie in the pool's blocks of one layer's key and value buffers, position `j` in block
// `blocks[j / block]` at row `j % block` (`crate::seats`' paging: a block `block` positions of one layer's row). The arithmetic on
// the rows is one body over both, so a row's bits are the same on either.
// ---------------------------------------------------------------------------------------------------------------
struct FlatRows {
    device half *keys;
    device half *values;
    ulong base;
    uint kv_width;
    ulong at(uint j) const { return base + ulong(j) * kv_width; }
};

struct PagedRows {
    device half *keys;
    device half *values;
    device const uint *blocks;
    uint kv_width;
    uint block;
    ulong at(uint j) const { return (ulong(blocks[j / block]) * block + (j % block)) * kv_width; }
};

// A row's fused q|k|v (f32, `q_width + 2 kv_width`) after its product: q rotated in place, k rotated and v written half
// at row `record.w` of the rows. A thread a rotation pair (or a value element).
template <typename Rows>
inline void rope_kv(device float *qkv, uint4 record, device const float *table, Rows rows, constant P16 &p, uint row,
                    uint i) {
    const uint heads = p.w[0], kv_heads = p.w[1], width = p.w[2];
    const uint half_width = width / 2;
    const uint q_width = heads * width, kv_width = kv_heads * width;
    device float *x = qkv + ulong(row) * (q_width + 2 * kv_width);
    const uint pairs = (heads + kv_heads) * half_width;
    const ulong slot = rows.at(record.w);
    if (i < pairs) {
        const uint head = i / half_width, j = i % half_width;
        device float *base = x + head * width;
        float a = base[j], b = base[j + half_width];
        if (p.w[3] != 0) {
            device const float *angles = table + ulong(record.x) * 2 * half_width;
            const float c = angles[j], s = angles[half_width + j];
            const float ra = a * c - b * s;
            const float rb = b * c + a * s;
            a = ra;
            b = rb;
        }
        if (head < heads) {
            base[j] = a;
            base[j + half_width] = b;
        } else {
            const uint kv = (head - heads) * width;
            rows.keys[slot + kv + j] = half(a);
            rows.keys[slot + kv + j + half_width] = half(b);
        }
    } else if (i < pairs + kv_width) {
        const uint e = i - pairs;
        rows.values[slot + e] = half(x[q_width + kv_width + e]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vox_rope_kv: rope_kv over a segment's flat rows. Row record (uint4): x the position the row rotates at, y the rows'
// base (elements), z its key count, w the row it writes its key and value at.
// w: 0 heads, 1 kv heads, 2 head width, 3 rotate (0 none), 4 layer offset (elements), 5 values offset within a layer
// (elements), 6 row count.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_rope_kv(device float *qkv [[buffer(0)]],
                        device const uint4 *records [[buffer(1)]],
                        device const float *table [[buffer(2)]],
                        device half *cache [[buffer(3)]],
                        constant P16 &p [[buffer(4)]],
                        uint2 at [[thread_position_in_grid]]) {
    if (at.y >= p.w[6]) {
        return;
    }
    const uint4 record = records[at.y];
    const FlatRows rows = {cache + p.w[4], cache + p.w[4] + p.w[5], ulong(record.y), p.w[1] * p.w[2]};
    rope_kv(qkv, record, table, rows, p, at.y, at.x);
}

// ---------------------------------------------------------------------------------------------------------------
// vox_rope_kv_paged: rope_kv over a seat's blocks: one layer's key and value buffers of the pool, the record's y the word
// of `all` where the seat's block list starts. Words as vox_rope_kv's (4 and 5 unused).
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_rope_kv_paged(device float *qkv [[buffer(0)]],
                              device const uint4 *records [[buffer(1)]],
                              device const float *table [[buffer(2)]],
                              device half *keys [[buffer(3)]],
                              device half *values [[buffer(4)]],
                              device const uint *all [[buffer(5)]],
                              constant P16 &p [[buffer(6)]],
                              uint2 at [[thread_position_in_grid]]) {
    if (at.y >= p.w[6]) {
        return;
    }
    const uint4 record = records[at.y];
    const PagedRows rows = {keys, values, all + record.y, p.w[1] * p.w[2], p.w[7]};
    rope_kv(qkv, record, table, rows, p, at.y, at.x);
}

// One query row's head (a threadgroup of four SIMD groups) over its first `record.z` keys: the keys cut in four runs,
// each SIMD group an online softmax over its run, the four combined in order. Output half (the input of the output
// product).
template <typename Rows>
inline void attend(device const float *qkv, uint4 record, Rows rows, device half *out, constant P16 &p, uint head,
                   uint row, uint tid, threadgroup float *partial_m, threadgroup float *partial_l,
                   threadgroup float (*partial_acc)[128]) {
    const uint heads = p.w[0], kv_heads = p.w[1], width = p.w[2];
    const uint lane = tid % 32, simd = tid / 32;
    const uint q_width = heads * width, kv_width = kv_heads * width;
    const uint count = record.z;
    const uint kv = head / (heads / kv_heads);
    device const float *q = qkv + ulong(row) * (q_width + 2 * kv_width) + head * width;
    const float scale = word_f(p, 5);
    float4 query = float4(q[lane * 4], q[lane * 4 + 1], q[lane * 4 + 2], q[lane * 4 + 3]);
    const uint within = kv * width + lane * 4;
    const uint run = (count + 3) / 4;
    const uint first = simd * run;
    const uint last = min(count, first + run);
    float m = -INFINITY, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint j = first; j < last; ++j) {
        const ulong at = rows.at(j) + within;
        const float4 k = float4(*(device const half4 *)(rows.keys + at));
        const float score = simd_sum(dot(query, k)) * scale;
        const float next = max(m, score);
        const float correction = exp(m - next);
        const float weight = exp(score - next);
        const float4 v = float4(*(device const half4 *)(rows.values + at));
        acc = acc * correction + weight * v;
        l = l * correction + weight;
        m = next;
    }
    if (lane == 0) {
        partial_m[simd] = m;
        partial_l[simd] = l;
    }
    for (uint e = 0; e < 4; ++e) {
        partial_acc[simd][lane * 4 + e] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float top = -INFINITY;
        for (uint s = 0; s < 4; ++s) {
            top = max(top, partial_m[s]);
        }
        float total = 0.0f;
        float4 sum = float4(0.0f);
        for (uint s = 0; s < 4; ++s) {
            if (partial_l[s] == 0.0f) {
                continue;
            }
            const float c = exp(partial_m[s] - top);
            total += partial_l[s] * c;
            sum += c * float4(partial_acc[s][lane * 4], partial_acc[s][lane * 4 + 1], partial_acc[s][lane * 4 + 2],
                              partial_acc[s][lane * 4 + 3]);
        }
        const float4 result = sum / total;
        device half *o = out + ulong(row) * q_width + head * width + lane * 4;
        *(device half4 *)o = half4(result);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vox_attend: attend over a segment's flat rows. Row records as vox_rope_kv's (x unused).
// w: 0 heads, 1 kv heads, 2 head width (128), 3 layer offset, 4 values offset, 5 scale bits, 6 row count.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_attend(device const float *qkv [[buffer(0)]],
                       device const uint4 *records [[buffer(1)]],
                       device half *cache [[buffer(2)]],
                       device half *out [[buffer(3)]],
                       constant P16 &p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial_m[4];
    threadgroup float partial_l[4];
    threadgroup float partial_acc[4][128];
    const uint4 record = records[group.y];
    const FlatRows rows = {cache + p.w[3], cache + p.w[3] + p.w[4], ulong(record.y), p.w[1] * p.w[2]};
    attend(qkv, record, rows, out, p, group.x, group.y, tid, partial_m, partial_l, partial_acc);
}

// ---------------------------------------------------------------------------------------------------------------
// vox_attend_paged: attend over a seat's blocks (one layer's key and value buffers), the record's y the word of `all`
// where its block list starts. Words as vox_attend's (3 and 4 unused), 7 the positions of a block.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_attend_paged(device const float *qkv [[buffer(0)]],
                             device const uint4 *records [[buffer(1)]],
                             device half *keys [[buffer(2)]],
                             device half *values [[buffer(3)]],
                             device const uint *all [[buffer(4)]],
                             device half *out [[buffer(5)]],
                             constant P16 &p [[buffer(6)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial_m[4];
    threadgroup float partial_l[4];
    threadgroup float partial_acc[4][128];
    const uint4 record = records[group.y];
    const PagedRows rows = {keys, values, all + record.y, p.w[1] * p.w[2], p.w[7]};
    attend(qkv, record, rows, out, p, group.x, group.y, tid, partial_m, partial_l, partial_acc);
}

// ---------------------------------------------------------------------------------------------------------------
// vox_silu_mul: a row's fused gate|up (f32, 2 ffn) to `silu(gate) up` half. A thread an element.
// w: 0 ffn, 1 rows.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_silu_mul(device const float *gate_up [[buffer(0)]],
                         device half *out [[buffer(1)]],
                         constant P16 &p [[buffer(2)]],
                         uint2 at [[thread_position_in_grid]]) {
    const uint ffn = p.w[0];
    if (at.x >= ffn || at.y >= p.w[1]) {
        return;
    }
    device const float *row = gate_up + ulong(at.y) * 2 * ffn;
    out[ulong(at.y) * ffn + at.x] = half(silu(row[at.x]) * row[ffn + at.x]);
}

// ---------------------------------------------------------------------------------------------------------------
// vox_bias_act: `out[row][out_offset + i] = act(in[row][i] + bias[i])`, act 0 none, 1 SiLU, 2 FSQ (`round_even(tanh(x)
// scale) / scale`); written f32, half, or both (the half at `half_out`, its own stride). A thread an element.
// w: 0 width, 1 rows, 2 in stride, 3 out stride, 4 out offset, 5 act, 6 FSQ scale bits, 7 f32 out (0/1),
// 8 half out (0/1), 9 half stride, 10 half offset.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_bias_act(device const float *in [[buffer(0)]],
                         device const float *bias [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         device half *half_out [[buffer(3)]],
                         constant P16 &p [[buffer(4)]],
                         uint2 at [[thread_position_in_grid]]) {
#pragma METAL fp contract(off)
    if (at.x >= p.w[0] || at.y >= p.w[1]) {
        return;
    }
    float v = in[ulong(at.y) * p.w[2] + at.x] + bias[at.x];
    if (p.w[5] == 1) {
        v = silu(v);
    } else if (p.w[5] == 2) {
        const float scale = word_f(p, 6);
        v = rint(precise::tanh(v) * scale) / scale;
    }
    if (p.w[7] != 0) {
        out[ulong(at.y) * p.w[3] + p.w[4] + at.x] = v;
    }
    if (p.w[8] != 0) {
        half_out[ulong(at.y) * p.w[9] + p.w[10] + at.x] = half(v);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vox_small_linear: `out[row][r] = sum_k in[row][k] W[r][k] + bias[r]` over f32 weights of few columns (the 64-wide
// in-projections). A thread an output, the sum in column order.
// w: 0 rows of W, 1 columns, 2 input rows, 3 out stride, 4 out offset.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_small_linear(device const float *in [[buffer(0)]],
                             device const float *weight [[buffer(1)]],
                             device const float *bias [[buffer(2)]],
                             device float *out [[buffer(3)]],
                             constant P16 &p [[buffer(4)]],
                             uint2 at [[thread_position_in_grid]]) {
    const uint rows = p.w[0], columns = p.w[1];
    if (at.x >= rows || at.y >= p.w[2]) {
        return;
    }
    device const float *x = in + ulong(at.y) * columns;
    device const float *w = weight + ulong(at.x) * columns;
    float sum = 0.0f;
    for (uint k = 0; k < columns; ++k) {
        sum = fma(x[k], w[k], sum);
    }
    out[ulong(at.y) * p.w[3] + p.w[4] + at.x] = sum + bias[at.x];
}

// ---------------------------------------------------------------------------------------------------------------
// vox_q8_rows: rows of a resident Q8 step plane (ADR-0016, rows interleaved by `shift`) as f32: the text embedding.
// A threadgroup a token, a thread an element. w: 0 columns, 1 group shift, 2 vocabulary.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_q8_rows(device const uchar *weights [[buffer(0)]],
                        device const uint *tokens [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant P16 &p [[buffer(3)]],
                        uint token [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]]) {
    const uint columns = p.w[0], shift = p.w[1];
    const uint row = tokens[token];
    if (row >= p.w[2]) {
        return;
    }
    const uint steps = columns / 256;
    const uint per_group = 1u << shift;
    for (uint c = tid; c < columns; c += threads) {
        const uint step = c / 256, inside = c % 256;
        const ulong block = ((ulong(row >> shift) * steps + step) * per_group + (row & (per_group - 1u))) * 272;
        device const uchar *b = weights + block;
        const float scale = float(as_type<half>(ushort(uint(b[2 * (inside / 32)]) | (uint(b[2 * (inside / 32) + 1]) << 8))));
        out[ulong(token) * columns + c] = scale * float(int(b[16 + inside]) - 128);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vox_half_rows: rows of a half plane (row-major, as the release keeps it) as f32: the text embedding of a release that
// keeps it in half. A threadgroup a token, a thread an element. w: 0 columns, 2 vocabulary.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_half_rows(device const half *weights [[buffer(0)]],
                          device const uint *tokens [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant P16 &p [[buffer(3)]],
                          uint token [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]]) {
    const uint columns = p.w[0];
    const uint row = tokens[token];
    if (row >= p.w[2]) {
        return;
    }
    for (uint c = tid; c < columns; c += threads) {
        out[ulong(token) * columns + c] = float(weights[ulong(row) * columns + c]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vox_tokens: rows assembled from up to four sources of `width`-wide rows by a record a row (uint2: x the source, 4 or
// more zeros; y the row within it), written f32 (w[4] 0) or half (1) at `out[row stride + offset]`. A thread an
// element. w: 0 width, 1 rows, 2 out stride, 3 out offset, 4 half out.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_tokens(device const float *s0 [[buffer(0)]],
                       device const float *s1 [[buffer(1)]],
                       device const float *s2 [[buffer(2)]],
                       device const float *s3 [[buffer(3)]],
                       device const uint2 *records [[buffer(4)]],
                       device void *out [[buffer(5)]],
                       constant P16 &p [[buffer(6)]],
                       uint2 at [[thread_position_in_grid]]) {
    const uint width = p.w[0];
    if (at.x >= width || at.y >= p.w[1]) {
        return;
    }
    const uint2 r = records[at.y];
    const ulong from = ulong(r.y) * width + at.x;
    float v = 0.0f;
    switch (r.x) {
        case 0: v = s0[from]; break;
        case 1: v = s1[from]; break;
        case 2: v = s2[from]; break;
        case 3: v = s3[from]; break;
        default: v = 0.0f; break;
    }
    const ulong to = ulong(at.y) * p.w[2] + p.w[3] + at.x;
    if (p.w[4] != 0) {
        ((device half *)out)[to] = half(v);
    } else {
        ((device float *)out)[to] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vox_scatter: `out[index[row] stride + offset + i] = in[row width + i]`: a batch's rows back to their seats'
// records. A thread an element. w: 0 width, 1 rows, 2 out stride, 3 out offset.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_scatter(device const float *in [[buffer(0)]],
                        device const uint *index [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant P16 &p [[buffer(3)]],
                        uint2 at [[thread_position_in_grid]]) {
    if (at.x >= p.w[0] || at.y >= p.w[1]) {
        return;
    }
    out[ulong(index[at.y]) * p.w[2] + p.w[3] + at.x] = in[ulong(at.y) * p.w[0] + at.x];
}

// ---------------------------------------------------------------------------------------------------------------
// vox_cfg_euler: one seat's flow step (a threadgroup of 256, a thread an element of its patch, frame-major): the pass
// pair's velocities `v = out + bias` (the conditional row block at `2 s`, the unconditional at `2 s + 1`, `frames`
// rows of `latent` each), CFG-Zero*'s mix `u st + cfg (c - u st)`, `st = <c,u> / (|u|^2 + 1e-8)`, and `x -= dt v`.
// Seat record (uint4): x the seat's slot of `x`, y the step's dt bits, z cfg bits.
// w: 0 latent, 1 frames.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_cfg_euler(device const float *velocity [[buffer(0)]],
                          device const float *bias [[buffer(1)]],
                          device const uint4 *seats [[buffer(2)]],
                          device float *x [[buffer(3)]],
                          constant P16 &p [[buffer(4)]],
                          uint seat [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]]) {
#pragma METAL fp contract(off)
    threadgroup float shared[32];
    const uint latent = p.w[0], frames = p.w[1];
    const uint values = latent * frames;
    const uint4 record = seats[seat];
    device const float *c = velocity + ulong(2 * seat) * values;
    device const float *u = velocity + ulong(2 * seat + 1) * values;
    float cv = 0.0f, uv = 0.0f;
    if (tid < values) {
        cv = c[tid] + bias[tid % latent];
        uv = u[tid] + bias[tid % latent];
    }
    const float dot_cu = group_sum(cv * uv, shared, tid, threads);
    const float norm_u = group_sum(uv * uv, shared, tid, threads);
    const float st = dot_cu / (norm_u + 1e-8f);
    if (tid < values) {
        const float base = uv * st;
        const float v = base + as_type<float>(record.z) * (cv - base);
        device float *slot = x + ulong(record.x) * values + tid;
        *slot = *slot - as_type<float>(record.y) * v;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The VAE decoder, frame-major (`frame x channels`), a seat's chunk of frames after another's. Each seat keeps every
// causal convolution's left context in its stream state (tenta_tts::voxcpm2::stream_state's order); `bases[s]` is the
// state base (elements) of the batch's seat `s`, whose rows are `s frames` to `(s + 1) frames`.
// ---------------------------------------------------------------------------------------------------------------

// vox_depthwise: `out[t][c] = post(b[c] + sum_j w[c][j] ext[t + j d][c])`, `ext` the context then `pre(x)`, kernel 7.
// pre: Snake by `alpha_in` where w[4], post: Snake by `alpha_out` where w[5]. A threadgroup 64 channels of
// `DEPTHWISE_FRAMES` frames of one seat: the `ext` rows they read are staged once, `pre` applied once a value (a value
// read by seven taps was its Snake seven times), and each of its 64 x 4 threads sums its frames from there; every tap
// reads the value it read before and sums in the same order, so an output is the same bits.
// w: 0 channels, 1 frames a seat, 2 dilation, 3 context offset in the state, 4 snake before, 5 snake after, 6 seats.
constant constexpr uint DEPTHWISE_FRAMES = 32;
constant constexpr uint DEPTHWISE_MOST_DILATION = 9;
kernel void vox_depthwise(device const float *x [[buffer(0)]],
                          device const uint *bases [[buffer(1)]],
                          device const float *state [[buffer(2)]],
                          device const float *weight [[buffer(3)]],
                          device const float *bias [[buffer(4)]],
                          device const float *alpha_in [[buffer(5)]],
                          device const float *alpha_out [[buffer(6)]],
                          device float *out [[buffer(7)]],
                          constant P16 &p [[buffer(8)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint2 local [[thread_position_in_threadgroup]]) {
    threadgroup float ext[(DEPTHWISE_FRAMES + 6 * DEPTHWISE_MOST_DILATION) * 64];
    const uint channels = p.w[0], frames = p.w[1], dilation = p.w[2];
    const uint tiles = (frames + DEPTHWISE_FRAMES - 1) / DEPTHWISE_FRAMES;
    const uint seat = group.y / tiles, t0 = (group.y % tiles) * DEPTHWISE_FRAMES;
    const uint c0 = group.x * 64, c = c0 + local.x;
    if (seat >= p.w[6] || dilation > DEPTHWISE_MOST_DILATION) {
        return;
    }
    const uint state_base = bases[seat];
    const uint first_row = seat * frames;
    const uint context = 6 * dilation;
    device const float *kept = state + ulong(state_base) + p.w[3];
    device const float *rows = x + ulong(first_row) * channels;
    // the ext rows t0 .. t0 + DEPTHWISE_FRAMES + context, none past the seat's last frame's reach
    const uint staged = min(DEPTHWISE_FRAMES, frames - t0) + context;
    for (uint at = local.y * 64 + local.x; at < staged * 64; at += 256) {
        const uint row = at / 64, cc = c0 + at % 64;
        if (cc >= channels) {
            continue;
        }
        const uint e = t0 + row;
        float v;
        if (e < context) {
            v = kept[ulong(e) * channels + cc];
        } else {
            v = rows[ulong(e - context) * channels + cc];
            if (p.w[4] != 0) {
                v = snake(v, alpha_in[cc]);
            }
        }
        ext[at] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= channels) {
        return;
    }
    for (uint f = local.y; f < DEPTHWISE_FRAMES && t0 + f < frames; f += 4) {
        float sum = 0.0f;
        for (uint j = 0; j < 7; ++j) {
            sum = fma(weight[c * 7 + j], ext[(f + j * dilation) * 64 + local.x], sum);
        }
        float v = sum + bias[c];
        if (p.w[5] != 0) {
            v = snake(v, alpha_out[c]);
        }
        out[ulong(first_row + t0 + f) * channels + c] = v;
    }
}

// vox_keep_context: a seat's context of `context` frames advanced past its chunk: the last `context` frames of
// `kept ++ f(x)`, f the block entry's `x scale + shift` where w[4], then Snake by `alpha` where w[5]. A thread a
// channel of a seat, walking the frames in order (in place: frame i reads frame i + frames, after it).
// w: 0 channels, 1 frames a seat, 2 context frames, 3 context offset in the state, 4 affine, 5 snake, 6 seats.
kernel void vox_keep_context(device const float *x [[buffer(0)]],
                             device const uint *bases [[buffer(1)]],
                             device float *state [[buffer(2)]],
                             device const float *scale [[buffer(3)]],
                             device const float *shift [[buffer(4)]],
                             device const float *alpha [[buffer(5)]],
                             constant P16 &p [[buffer(6)]],
                             uint2 at [[thread_position_in_grid]]) {
    const uint channels = p.w[0], frames = p.w[1], context = p.w[2];
    const uint c = at.x, seat = at.y;
    if (c >= channels || seat >= p.w[6]) {
        return;
    }
    const uint state_base = bases[seat];
    const uint first_row = seat * frames;
    device float *kept = state + ulong(state_base) + p.w[3];
    device const float *rows = x + ulong(first_row) * channels;
    for (uint i = 0; i < context; ++i) {
        const uint e = i + frames;
        float v;
        if (e < context) {
            v = kept[ulong(e) * channels + c];
        } else {
            v = rows[ulong(e - context) * channels + c];
            if (p.w[4] != 0) {
                v = v * scale[c] + shift[c];
            }
            if (p.w[5] != 0) {
                v = snake(v, alpha[c]);
            }
        }
        kept[ulong(i) * channels + c] = v;
    }
}

// vox_up_gather: a block's entry and its transposed convolution's input: `y = Snake(x scale + shift)` and the row
// `[y[t], y[t - 1]]` (`2 channels`), `y[-1]` the seat's kept frame. A thread an element of the gathered row.
// w: 0 channels, 1 frames a seat, 2 context offset in the state, 3 seats.
kernel void vox_up_gather(device const float *x [[buffer(0)]],
                          device const uint *bases [[buffer(1)]],
                          device const float *state [[buffer(2)]],
                          device const float *scale [[buffer(3)]],
                          device const float *shift [[buffer(4)]],
                          device const float *alpha [[buffer(5)]],
                          device float *out [[buffer(6)]],
                          constant P16 &p [[buffer(7)]],
                          uint2 at [[thread_position_in_grid]]) {
    const uint channels = p.w[0], frames = p.w[1];
    const uint seat = at.y / frames, t = at.y % frames;
    if (at.x >= 2 * channels || seat >= p.w[3]) {
        return;
    }
    const uint state_base = bases[seat];
    const uint first_row = seat * frames;
    const uint c = at.x % channels;
    const bool before = at.x >= channels;
    float v;
    if (before && t == 0) {
        v = state[ulong(state_base) + p.w[2] + c];
    } else {
        const uint frame = before ? t - 1 : t;
        v = snake(x[ulong(first_row + frame) * channels + c] * scale[c] + shift[c], alpha[c]);
    }
    out[ulong(first_row + t) * 2 * channels + at.x] = v;
}

// vox_last: the decoder's end: `tanh(b + sum_{c, j} w[c 7 + j] ext[t + j][c])`, `ext` the context then Snake(x) by
// `alpha`. A thread a sample. w: 0 channels, 1 frames a seat, 2 context offset, 3 seats, 4 bias bits.
kernel void vox_last(device const float *x [[buffer(0)]],
                     device const uint *bases [[buffer(1)]],
                     device const float *state [[buffer(2)]],
                     device const float *weight [[buffer(3)]],
                     device const float *alpha [[buffer(4)]],
                     device float *samples [[buffer(5)]],
                     constant P16 &p [[buffer(6)]],
                     uint at [[thread_position_in_grid]]) {
    const uint channels = p.w[0], frames = p.w[1];
    const uint seat = at / frames, t = at % frames;
    if (seat >= p.w[3]) {
        return;
    }
    const uint state_base = bases[seat];
    const uint first_row = seat * frames;
    device const float *kept = state + ulong(state_base) + p.w[2];
    device const float *rows = x + ulong(first_row) * channels;
    float sum = 0.0f;
    for (uint c = 0; c < channels; ++c) {
        for (uint j = 0; j < 7; ++j) {
            const uint e = t + j;
            const float v = e < 6 ? kept[ulong(e) * channels + c] : snake(rows[ulong(e - 6) * channels + c], alpha[c]);
            sum = fma(weight[c * 7 + j], v, sum);
        }
    }
    samples[ulong(first_row) + t] = precise::tanh(sum + word_f(p, 4));
}

// ---------------------------------------------------------------------------------------------------------------
// vox_gemm: `C[m][n] = (accumulate ? C[m][n] : 0) + sum_k A[m][k] W[n][k] + bias[n % period]` in f32 on the SIMD
// group matrices: a threadgroup of four SIMD groups a 32 x 64 tile, each SIMD group 16 x 32 (2 x 4 matrices of 8 x 8),
// A (32 rows) and W (64 rows) staged by 32 k in threadgroup memory in four-value loads (zeros past M and N), an 8-row
// block past M given no product. N a multiple of 32 (a half tile), K of 32, A's rows, W and its offset whole four-value
// runs. The sum runs k in order in the same 8 x 8 x 8 steps, so a row is the same in any batch, and the same bits as the
// product that read W in place (evidence/TF-P02-082/apple-voxcpm2-vae-product-staged-20261218.md).
// w: 0 M, 1 N, 2 K, 3 lda, 4 ldc, 5 accumulate, 6 bias period.
// ---------------------------------------------------------------------------------------------------------------
// `vox_gemm_ha` is the same product over half rows of A, each widened exactly: the guard's diagnostic of a DiT whose
// products run here over dequantised planes (ADR-0050 amendment of 2026-12-18), never a served road.
template <typename TA>
kernel void vox_gemm_t(device const TA *a [[buffer(0)]],
                     device const float *w [[buffer(1)]],
                     device const float *bias [[buffer(2)]],
                     device float *c [[buffer(3)]],
                     constant P16 &p [[buffer(4)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    // A then W while the sum runs, the C tile after it
    threadgroup float shared[32 * 32 + 64 * 32];
    threadgroup float *a_tile = shared;
    threadgroup float *w_tile = shared + 32 * 32;
    const uint M = p.w[0], N = p.w[1], K = p.w[2], lda = p.w[3], ldc = p.w[4];
    const uint m0 = group.y * 32, n0 = group.x * 64;
    const uint simd = tid / 32;
    const uint sm = (simd % 2) * 16, sn = (simd / 2) * 32;
    const bool live = n0 + sn < N;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k0 = 0; k0 < K; k0 += 32) {
        for (uint e = tid; e < 32 * 8; e += 128) {
            const uint r = e / 8, k = (e % 8) * 4;
            float4 v = 0.0f;
            if (m0 + r < M) {
                v = float4(*(device const vec<TA, 4> *)(a + ulong(m0 + r) * lda + k0 + k));
            }
            *(threadgroup float4 *)(a_tile + r * 32 + k) = v;
        }
        for (uint e = tid; e < 64 * 8; e += 128) {
            const uint r = e / 8, k = (e % 8) * 4;
            float4 v = 0.0f;
            if (n0 + r < N) {
                v = *(device const float4 *)(w + ulong(n0 + r) * K + k0 + k);
            }
            *(threadgroup float4 *)(w_tile + r * 32 + k) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 am[2], wm[4];
                simdgroup_load(am[0], a_tile + (sm) * 32 + kk, 32);
                simdgroup_load(am[1], a_tile + (sm + 8) * 32 + kk, 32);
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(wm[j], w_tile + (sn + 8 * j) * 32 + kk, 32, ulong2(0, 0), true);
                }
                for (uint i = 0; i < 2; ++i) {
                    if (m0 + sm + 8 * i >= M) {
                        break;
                    }
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], am[i], wm[j], acc[i][j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *c_tile = shared;
    if (live) {
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], c_tile + (sm + 8 * i) * 64 + sn + 8 * j, 64);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint period = p.w[6];
    for (uint e = tid; e < 32 * 64; e += 128) {
        const uint r = e / 64, n = e % 64;
        if (m0 + r >= M || n0 + n >= N) {
            continue;
        }
        device float *slot = c + ulong(m0 + r) * ldc + n0 + n;
        const float v = c_tile[e] + bias[(n0 + n) % period];
        *slot = p.w[5] != 0 ? *slot + v : v;
    }
}
#define VOX_GEMM_INSTANCE(name, TA)                                                                \
    template [[host_name(name)]] kernel void vox_gemm_t<TA>(                                    \
        device const TA *a [[buffer(0)]], device const float *w [[buffer(1)]],                 \
        device const float *bias [[buffer(2)]], device float *c [[buffer(3)]],                 \
        constant P16 &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],           \
        uint tid [[thread_index_in_threadgroup]]);
VOX_GEMM_INSTANCE("vox_gemm", float)
VOX_GEMM_INSTANCE("vox_gemm_ha", half)

// ---------------------------------------------------------------------------------------------------------------
// vox_im2col: a strided causal convolution's input rows, the VAE encoder's: `out[t][i kernel + tap]` is
// `pre(x[t stride + tap - pad][i])`, where that frame lies in the left padding the window before's frame `kept` holds
// (`pad` frames of `inputs` from float w[8], pre already taken; zeros before a reference's first window), and zero past
// `inputs kernel` up to the row's width (a product's K, a multiple of 32). pre: Snake by `alpha` where w[6]. A thread an
// element. w: 0 inputs, 1 frames in, 2 kernel, 3 stride, 4 pad, 5 frames out, 6 snake, 7 row width, 8 kept's float.
// ---------------------------------------------------------------------------------------------------------------
kernel void vox_im2col(device const float *x [[buffer(0)]],
                       device const float *alpha [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       device const float *kept [[buffer(3)]],
                       constant P16 &p [[buffer(4)]],
                       uint2 at [[thread_position_in_grid]]) {
    const uint inputs = p.w[0], kernel_width = p.w[2], width = p.w[7];
    const uint t = at.y, column = at.x;
    if (column >= width || t >= p.w[5]) {
        return;
    }
    float v = 0.0f;
    if (column < inputs * kernel_width) {
        const uint i = column / kernel_width, tap = column % kernel_width;
        const uint e = t * p.w[3] + tap;
        if (e >= p.w[4]) {
            v = x[ulong(e - p.w[4]) * inputs + i];
            if (p.w[6] != 0) {
                v = snake(v, alpha[i]);
            }
        } else {
            // the window before's last frames, kept as this convolution read them (Snake already taken)
            v = kept[ulong(p.w[8]) + ulong(e) * inputs + i];
        }
    }
    out[ulong(t) * width + column] = v;
}
