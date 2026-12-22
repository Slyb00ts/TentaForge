// =============================================================================
// File: nano_attention.metal
// Description: Local Nano attention logits and mergeable head statistics.
// Example: Dispatch one warp per selected row per query head, then one group per head.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

inline float nano_read(device const uchar *plane, uint i, uint half_kv) {
    if (half_kv != 0) return float(reinterpret_cast<device const half *>(plane)[i]);
    return nano_e4m3(plane[i]);
}

kernel void nano_logits(device const uchar *keys [[buffer(0)]],
                        device const float *q [[buffer(1)]],
                        device const uint *rows [[buffer(2)]],
                        device float *scores [[buffer(3)]],
                        constant uint3 &args [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint i = rows[group.x];
    float sum = 0;
    if (i < args.y) {
        for (uint j = lane; j < 256; j += 32)
            sum = fma(q[256*group.y+j], nano_read(keys,i*256+j,args.z), sum);
    } else {
        sum = as_type<float>(0x7fc00000u);
    }
    for (ushort d = 16; d != 0; d >>= 1) sum += simd_shuffle_xor(sum,d);
    if (lane==0) scores[group.y*args.x+group.x] = i < args.y ? sum*(1.f/16) : as_type<float>(0x7fc00000u);
}

kernel void nano_partial(device const uchar *values [[buffer(0)]],
                         device const float *scores [[buffer(1)]],
                         device const uint *rows [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         constant uint3 &args [[buffer(4)]],
                         uint head [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float w[2048];
    threadgroup float peaks[8];
    threadgroup float totals[8];
    float peak=-INFINITY;
    for(uint i=tid;i<args.x;i+=256) {
        float s=scores[head*args.x+i];
        w[i]=s;
        peak=max(peak,isfinite(s)?s:INFINITY);
    }
    peak=simd_max(peak);
    if(lane==0) peaks[sg]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=simd_max(lane<8?peaks[lane]:-INFINITY);
    float mass=0;
    for(uint i=tid;i<args.x;i+=256) {
        float p=exp(w[i]-peak);
        w[i]=p;
        mass+=p;
    }
    mass=simd_sum(mass);
    if(lane==0) totals[sg]=mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mass=simd_sum(lane<8?totals[lane]:0.f);
    bool invalid=false;
    float sum=0;
    for(uint i=0;i<args.x;i++) {
        uint j=rows[i];
        invalid |= j>=args.y;
        if(j<args.y) sum=fma(w[i],nano_read(values,j*256+tid,args.z),sum);
    }
    out[head*258+tid]=sum;
    if(tid==0) {
        out[head*258+256]=peak;
        out[head*258+257]=invalid ? as_type<float>(0x7fc00000u) : mass;
    }
}
