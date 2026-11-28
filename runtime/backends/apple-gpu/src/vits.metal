// VITS (Piper) kernels (TF-P02-082): the text encoder, duration predictor, coupling flow and HiFi-GAN
// vocoder of a Piper voice on Metal. Every tensor is f32, [channels][time] row-major; every kernel takes
// its parameters as eight 32-bit words (floats as bits), the block the host always sends.
#include <metal_stdlib>
using namespace metal;

struct V8 {
    uint w[8];
};

// Cody-style erf is not in the Metal library: the Numerical Recipes Chebyshev fit of erfc, relative
// error under 1.2e-7 (the reference uses the same).
inline float vt_erf(float x) {
    float z = fabs(x);
    float t = 1.0f / (1.0f + 0.5f * z);
    float poly = -z * z - 1.26551223f +
        t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
        t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
    float erfc_value = t * exp(poly);
    float value = 1.0f - erfc_value;
    return x >= 0.0f ? value : -value;
}

// out[co][t] = bias[co] + sum over (ci, k) of w[co][ci][k] * in[ci][t * 1 + k * dil - pad].
// p = {cin, cout, tin, tout, kernel, dilation, pad, groups | has_bias << 16}.
kernel void vt_conv1d(device const float *input [[buffer(0)]], device const float *weight [[buffer(1)]],
                      device const float *bias [[buffer(2)]], device float *output [[buffer(3)]],
                      constant V8 &args [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint cin = p[0], cout = p[1], tin = p[2], tout = p[3], kernel_size = p[4], dilation = p[5], pad = p[6];
    uint groups = p[7] & 0xFFFFu;
    bool has_bias = (p[7] >> 16) != 0;
    uint t = gid.x, co = gid.y;
    if (t >= tout || co >= cout) {
        return;
    }
    uint per_group_in = cin / groups, per_group_out = cout / groups;
    uint first = (co / per_group_out) * per_group_in;
    float acc = 0.0f;
    for (uint ci = 0; ci < per_group_in; ++ci) {
        device const float *row = input + ulong(first + ci) * tin;
        device const float *taps = weight + (ulong(co) * per_group_in + ci) * kernel_size;
        for (uint k = 0; k < kernel_size; ++k) {
            int at = int(t + k * dilation) - int(pad);
            if (at >= 0 && at < int(tin)) {
                acc += taps[k] * row[at];
            }
        }
    }
    output[ulong(co) * tout + t] = has_bias ? acc + bias[co] : acc;
}

// Transposed convolution: out[co][to] = bias[co] + sum over (ci, k) with (to + pad - k) = stride * ti of
// w[ci][co][k] * in[ci][ti]. p = {cin, cout, tin, tout, kernel, stride, pad, has_bias}.
kernel void vt_conv_t1d(device const float *input [[buffer(0)]], device const float *weight [[buffer(1)]],
                        device const float *bias [[buffer(2)]], device float *output [[buffer(3)]],
                        constant V8 &args [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint cin = p[0], cout = p[1], tin = p[2], tout = p[3], kernel_size = p[4], stride = p[5], pad = p[6];
    uint to = gid.x, co = gid.y;
    if (to >= tout || co >= cout) {
        return;
    }
    float acc = p[7] != 0 ? bias[co] : 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        int numerator = int(to + pad) - int(k);
        if (numerator < 0 || numerator % int(stride) != 0) {
            continue;
        }
        uint ti = uint(numerator) / stride;
        if (ti >= tin) {
            continue;
        }
        for (uint ci = 0; ci < cin; ++ci) {
            acc += weight[(ulong(ci) * cout + co) * kernel_size + k] * input[ulong(ci) * tin + ti];
        }
    }
    output[ulong(co) * tout + to] = acc;
}

// LayerNorm over the channels of every time step: out[c][t] = (in - mean) / sqrt(var + 1e-5) * gamma + beta.
// p = {channels, time}.
kernel void vt_layer_norm(device const float *input [[buffer(0)]], device const float *gamma [[buffer(1)]],
                          device const float *beta [[buffer(2)]], device float *output [[buffer(3)]],
                          constant V8 &args [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint channels = p[0], time = p[1];
    if (t >= time) {
        return;
    }
    float sum = 0.0f;
    for (uint c = 0; c < channels; ++c) {
        sum += input[ulong(c) * time + t];
    }
    float mean = sum / float(channels);
    float squares = 0.0f;
    for (uint c = 0; c < channels; ++c) {
        float d = input[ulong(c) * time + t] - mean;
        squares += d * d;
    }
    float inverse = 1.0f / sqrt(squares / float(channels) + 1.0e-5f);
    for (uint c = 0; c < channels; ++c) {
        output[ulong(c) * time + t] = (input[ulong(c) * time + t] - mean) * inverse * gamma[c] + beta[c];
    }
}

// Elementwise. p = {n, op, a (float bits), b (float bits)}.
// 0 relu, 1 gelu, 2 leaky relu (slope a), 3 tanh, 4 scale (x * a), 5 copy, 6 affine ((x - a) * b), 7 divide (x / a).
kernel void vt_unary(device const float *input [[buffer(0)]], device float *output [[buffer(1)]],
                     constant V8 &args [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    if (index >= p[0]) {
        return;
    }
    float x = input[index];
    float a = as_type<float>(p[2]), b = as_type<float>(p[3]);
    float y;
    switch (p[1]) {
        case 0: y = max(x, 0.0f); break;
        case 1: y = 0.5f * x * (1.0f + vt_erf(x * 0.70710678118654752f)); break;
        case 2: y = x >= 0.0f ? x : x * a; break;
        case 3: y = tanh(x); break;
        case 4: y = x * a; break;
        case 6: y = (x - a) * b; break;
        case 7: y = x / a; break;
        default: y = x; break;
    }
    output[index] = y;
}

// out = x + y (op 0) or x - y (op 1). p = {n, op}.
kernel void vt_binary(device const float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                      device float *output [[buffer(2)]], constant V8 &args [[buffer(3)]],
                      uint index [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    if (index < p[0]) {
        output[index] = p[1] == 0 ? x[index] + y[index] : x[index] - y[index];
    }
}

// out[c][t] = table[ids[t]][c] * scale. p = {channels, time, scale bits}.
kernel void vt_embed(device const float *table [[buffer(0)]], device const uint *ids [[buffer(1)]],
                     device float *output [[buffer(2)]], constant V8 &args [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint t = gid.x, c = gid.y;
    if (t < p[1] && c < p[0]) {
        output[ulong(c) * p[1] + t] = table[ulong(ids[t]) * p[0] + c] * as_type<float>(p[2]);
    }
}

// out[c][t] = tanh(in[c][t]) * sigmoid(in[channels + c][t]). p = {channels, time}.
kernel void vt_gate(device const float *input [[buffer(0)]], device float *output [[buffer(1)]],
                    constant V8 &args [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint t = gid.x, c = gid.y;
    if (t < p[1] && c < p[0]) {
        float a = input[ulong(c) * p[1] + t];
        float b = input[ulong(p[0] + c) * p[1] + t];
        output[ulong(c) * p[1] + t] = tanh(a) * (1.0f / (1.0f + exp(-b)));
    }
}

// out[c][t] = in[rows - 1 - c][t]. p = {rows, time}.
kernel void vt_flip(device const float *input [[buffer(0)]], device float *output [[buffer(1)]],
                    constant V8 &args [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint t = gid.x, c = gid.y;
    if (t < p[1] && c < p[0]) {
        output[ulong(c) * p[1] + t] = input[ulong(p[0] - 1 - c) * p[1] + t];
    }
}

// Windowed relative-position attention of one head and one query position per threadgroup.
// q, k, v: [heads * kc][time]; rel_k, rel_v: [2 * window + 1][kc]; out: [heads * kc][time].
// score(i, j) = (q_i . k_j + [|j - i| <= window] q_i . rel_k[j - i + window]) / sqrt(kc);
// out_i = sum_j p_ij (v_j + [|j - i| <= window] rel_v[j - i + window]).
// p = {time, heads, kc, window}.
kernel void vt_attention(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device const float *rel_k [[buffer(3)]],
                         device const float *rel_v [[buffer(4)]], device float *output [[buffer(5)]],
                         constant V8 &args [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constant uint *p = args.w;
    uint time = p[0], kc = p[2], window = p[3];
    uint i = group.x, head = group.y;
    threadgroup float scores[1024];
    threadgroup float shared[64];
    float scale = rsqrt(float(kc));
    float local_max = -INFINITY;
    for (uint j = tid; j < time; j += 64) {
        float s = 0.0f;
        int offset = int(j) - int(i) + int(window);
        bool near = offset >= 0 && offset <= int(2 * window);
        for (uint c = 0; c < kc; ++c) {
            float qc = q[ulong(head * kc + c) * time + i] * scale;
            float kj = k[ulong(head * kc + c) * time + j];
            if (near) {
                kj += rel_k[ulong(offset) * kc + c];
            }
            s += qc * kj;
        }
        scores[j] = s;
        local_max = max(local_max, s);
    }
    shared[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = max(shared[tid], shared[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float maximum = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_sum = 0.0f;
    for (uint j = tid; j < time; j += 64) {
        float e = exp(scores[j] - maximum);
        scores[j] = e;
        local_sum += e;
    }
    shared[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < kc; c += 64) {
        float acc = 0.0f;
        for (uint j = 0; j < time; ++j) {
            int offset = int(j) - int(i) + int(window);
            float vj = v[ulong(head * kc + c) * time + j];
            if (offset >= 0 && offset <= int(2 * window)) {
                vj += rel_v[ulong(offset) * kc + c];
            }
            acc += scores[j] * vj;
        }
        output[ulong(head * kc + c) * time + i] = acc / total;
    }
}

// The inverse of the monotone rational quadratic spline with linear tails (bound 5, ten bins) at every
// time step: z1_out[t] from z1[t] and the 29 projected values hh[0..29][t]. p = {time}.
kernel void vt_spline(device const float *z1 [[buffer(0)]], device const float *hh [[buffer(1)]],
                      device float *output [[buffer(2)]], constant V8 &args [[buffer(3)]],
                      uint t [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint time = p[0];
    if (t >= time) {
        return;
    }
    const float bound = 5.0f, min_width = 1.0e-3f, min_derivative = 1.0e-3f;
    const int bins = 10;
    float x = z1[t];
    if (x < -bound || x > bound) {
        output[t] = x;
        return;
    }
    float widths[10], heights[10], cum_w[11], cum_h[11], derivatives[11];
    float inv = rsqrt(192.0f);
    float max_w = -INFINITY, max_h = -INFINITY;
    for (int i = 0; i < bins; ++i) {
        widths[i] = hh[ulong(i) * time + t] * inv;
        heights[i] = hh[ulong(10 + i) * time + t] * inv;
        max_w = max(max_w, widths[i]);
        max_h = max(max_h, heights[i]);
    }
    float sum_w = 0.0f, sum_h = 0.0f;
    for (int i = 0; i < bins; ++i) {
        widths[i] = exp(widths[i] - max_w);
        heights[i] = exp(heights[i] - max_h);
        sum_w += widths[i];
        sum_h += heights[i];
    }
    cum_w[0] = 0.0f;
    cum_h[0] = 0.0f;
    for (int i = 0; i < bins; ++i) {
        widths[i] = min_width + (1.0f - min_width * float(bins)) * (widths[i] / sum_w);
        heights[i] = min_width + (1.0f - min_width * float(bins)) * (heights[i] / sum_h);
        cum_w[i + 1] = cum_w[i] + widths[i];
        cum_h[i + 1] = cum_h[i] + heights[i];
    }
    for (int i = 0; i <= bins; ++i) {
        cum_w[i] = 2.0f * bound * cum_w[i] - bound;
        cum_h[i] = 2.0f * bound * cum_h[i] - bound;
    }
    cum_w[0] = -bound;
    cum_w[bins] = bound;
    cum_h[0] = -bound;
    cum_h[bins] = bound;
    float constant_slope = log(exp(1.0f - min_derivative) - 1.0f);
    derivatives[0] = constant_slope;
    derivatives[bins] = constant_slope;
    for (int i = 0; i < 9; ++i) {
        derivatives[i + 1] = hh[ulong(20 + i) * time + t];
    }
    for (int i = 0; i <= bins; ++i) {
        derivatives[i] = min_derivative + log(1.0f + exp(derivatives[i]));
    }
    int bin = -1;
    for (int i = 0; i <= bins; ++i) {
        float edge = i == bins ? cum_h[i] + 1.0e-6f : cum_h[i];
        if (edge <= x) {
            bin += 1;
        }
    }
    bin = clamp(bin, 0, bins - 1);
    float bw = cum_w[bin + 1] - cum_w[bin];
    float bh = cum_h[bin + 1] - cum_h[bin];
    float delta = bh / bw;
    float d0 = derivatives[bin], d1 = derivatives[bin + 1];
    float dx = x - cum_h[bin];
    float a = dx * (d0 + d1 - 2.0f * delta) + bh * (delta - d0);
    float b = bh * d0 - dx * (d0 + d1 - 2.0f * delta);
    float c = -delta * dx;
    float discriminant = max(b * b - 4.0f * a * c, 0.0f);
    float root = (2.0f * c) / (-b - sqrt(discriminant));
    output[t] = root * bw + cum_w[bin];
}

// The prior sample, expanded to frames: out[c][f] = mean[c][idx[f]] + draw[c][f] * exp(logs[c][idx[f]]) * scale,
// with mean and logs the two halves of the encoder's statistics [2 * channels][time].
// p = {channels, time, frames, noise_scale bits}.
kernel void vt_expand(device const float *stats [[buffer(0)]], device const uint *index [[buffer(1)]],
                      device const float *draws [[buffer(2)]], device float *output [[buffer(3)]],
                      constant V8 &args [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint f = gid.x, c = gid.y;
    if (f >= p[2] || c >= p[0]) {
        return;
    }
    uint token = index[f];
    float mean = stats[ulong(c) * p[1] + token];
    float logs = stats[ulong(p[0] + c) * p[1] + token];
    output[ulong(c) * p[2] + f] = mean + draws[ulong(c) * p[2] + f] * exp(logs) * as_type<float>(p[3]);
}
