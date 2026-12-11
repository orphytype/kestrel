// SealKV (arXiv:2612.02036): CPTC L=10 + RHT H_256 + BMS (B=16) + FP16 Sink(128)/Window(256)
// Optimized Intel Arc (Xe2 / Alchemist) SG16 OpenCL C 3.0 kernels for D = 256, G = 2, q_per_kv = 8.

inline void fwht256_sg16(float v[16], int lane) {
    for (int i = 0; i < 16; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 16; i += 4) {
        const float a0 = v[i + 0], b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i + 0] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    for (int j = 0; j < 8; ++j) {
        const float a = v[j], b = v[j + 8];
        v[j] = a + b; v[j + 8] = a - b;
    }
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        for (int j = 0; j < 16; ++j) {
            const float peer = intel_sub_group_shuffle_xor(v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
    for (int j = 0; j < 16; ++j) v[j] *= 0.0625f;
}

// Single-token decode prep: RMSNorm + RoPE + forward RHT + FP16 sink/ring store
SG16 kernel void sealkv_prep_append_sg16(
    global const float* q_gate_in,
    global const float* k_in,
    global const float* v_in,
    global const float* q_norm,
    global const float* k_norm,
    global const float* rht_signs,
    global float* q_out,
    global float* gate_out,
    global half* sink_k,
    global half* sink_v,
    global half* ring_k,
    global half* ring_v,
    int pos)
{
    __local float ktmp[64];
    const int h = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    const float rope_base = 10000000.0f;

    if (h < 16) {
        global const float* qsrc = q_gate_in + (ulong)h * 512;
        global const float* gsrc = qsrc + 256;
        float vals[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            const float x = qsrc[d];
            vals[j] = x;
            ss += x * x;
            gate_out[h * 256 + d] = gsrc[d];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) vals[j] *= inv * q_norm[d0 + j];

        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = vals[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float ang = (float)pos * pow(rope_base, -2.0f * (float)i / 64.0f);
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) vals[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) vals[j] *= rht_signs[d0 + j];
        fwht256_sg16(vals, lane);
        for (int j = 0; j < 16; ++j) q_out[h * 256 + d0 + j] = vals[j];
    } else {
        const int kv = h - 16;
        global const float* ksrc = k_in + (ulong)kv * 256;
        global const float* vsrc = v_in + (ulong)kv * 256;
        float kval[16], vval[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            kval[j] = ksrc[d]; vval[j] = vsrc[d]; ss += kval[j] * kval[j];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) kval[j] *= inv * k_norm[d0 + j];

        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = kval[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float ang = (float)pos * pow(rope_base, -2.0f * (float)i / 64.0f);
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) kval[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) {
            const float sg_s = rht_signs[d0 + j];
            kval[j] *= sg_s;
            vval[j] *= sg_s;
        }
        fwht256_sg16(kval, lane);
        fwht256_sg16(vval, lane);

        global half* kdst;
        global half* vdst;
        if (pos < 128) {
            const ulong off = ((ulong)kv * 128 + (ulong)pos) * 256 + (ulong)d0;
            kdst = sink_k + off; vdst = sink_v + off;
        } else {
            const ulong slot = (ulong)((pos - 128) & 255);
            const ulong off = ((ulong)kv * 256 + slot) * 256 + (ulong)d0;
            kdst = ring_k + off; vdst = ring_v + off;
        }
        for (int j = 0; j < 16; ++j) {
            kdst[j] = (half)kval[j];
            vdst[j] = (half)vval[j];
        }
    }
}

// Batched prefill/verify prep: RMSNorm + RoPE + forward RHT -> writes FP16 K'/V' to staging buffer
SG16 kernel void sealkv_prep_stage_batched_sg16(
    global const float* q_gate_in,
    global const float* k_in,
    global const float* v_in,
    global const float* q_norm,
    global const float* k_norm,
    global const float* rht_signs,
    global float* q_out,
    global float* gate_out,
    global half* stage_k,
    global half* stage_v,
    int pos0, int T, int stage_stride, int stage_off)
{
    __local float ktmp[64];
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (t >= T) return;
    const int pos = pos0 + t;
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    const float rope_base = 10000000.0f;

    if (h < 16) {
        global const float* qsrc = q_gate_in + ((ulong)t * 16 + h) * 512;
        global const float* gsrc = qsrc + 256;
        global float* qdst = q_out + ((ulong)t * 16 + h) * 256;
        global float* gdst = gate_out + ((ulong)t * 16 + h) * 256;
        float vals[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            const float x = qsrc[d];
            vals[j] = x; ss += x * x; gdst[d] = gsrc[d];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) vals[j] *= inv * q_norm[d0 + j];
        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = vals[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float ang = (float)pos * pow(rope_base, -2.0f * (float)i / 64.0f);
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) vals[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) vals[j] *= rht_signs[d0 + j];
        fwht256_sg16(vals, lane);
        for (int j = 0; j < 16; ++j) qdst[d0 + j] = vals[j];
    } else {
        const int kv = h - 16;
        global const float* ksrc = k_in + ((ulong)t * 2 + kv) * 256;
        global const float* vsrc = v_in + ((ulong)t * 2 + kv) * 256;
        float kval[16], vval[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = d0 + j;
            kval[j] = ksrc[d]; vval[j] = vsrc[d]; ss += kval[j] * kval[j];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) * (1.0f / 256.0f) + 1e-6f);
        for (int j = 0; j < 16; ++j) kval[j] *= inv * k_norm[d0 + j];
        if (lane < 4) for (int j = 0; j < 16; ++j) ktmp[d0 + j] = kval[j];
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float ang = (float)pos * pow(rope_base, -2.0f * (float)i / 64.0f);
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 4) for (int j = 0; j < 16; ++j) kval[j] = ktmp[d0 + j];
        for (int j = 0; j < 16; ++j) {
            const float sg_s = rht_signs[d0 + j];
            kval[j] *= sg_s;
            vval[j] *= sg_s;
        }
        fwht256_sg16(kval, lane);
        fwht256_sg16(vval, lane);

        const ulong off = ((ulong)kv * (ulong)stage_stride + (ulong)(stage_off + t)) * 256 + (ulong)d0;
        for (int j = 0; j < 16; ++j) {
            stage_k[off + j] = (half)kval[j];
            stage_v[off + j] = (half)vval[j];
        }
    }
}

// Copy committed stage tokens [pos0, pos0 + m) into FP16 sink (<128) and ring (>= new_M)
SG16 kernel void sealkv_copy_stage_to_dense_sg16(
    global const half* stage_k,
    global const half* stage_v,
    global half* sink_k,
    global half* sink_v,
    global half* ring_k,
    global half* ring_v,
    int pos0, int m, int stage_stride, int new_M)
{
    const int kv = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (t >= m) return;
    const int p = pos0 + t;
    if (p >= 128 && p < new_M) return;
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    const ulong src_off = ((ulong)kv * (ulong)stage_stride + (ulong)t) * 256 + (ulong)d0;
    global half* kdst;
    global half* vdst;
    if (p < 128) {
        const ulong off = ((ulong)kv * 128 + (ulong)p) * 256 + (ulong)d0;
        kdst = sink_k + off; vdst = sink_v + off;
    } else {
        const ulong slot = (ulong)((p - 128) & 255);
        const ulong off = ((ulong)kv * 256 + slot) * 256 + (ulong)d0;
        kdst = ring_k + off; vdst = ring_v + off;
    }
    vstore8(vload8(0, stage_k + src_off), 0, kdst);
    vstore8(vload8(0, stage_k + src_off + 8), 0, kdst + 8);
    vstore8(vload8(0, stage_v + src_off), 0, vdst);
    vstore8(vload8(0, stage_v + src_off + 8), 0, vdst + 8);
}

// Compute INT4 BMS block-mean records for blocks [blk0, blk0 + n_blocks) of K or V.
SG16 kernel void sealkv_compute_means_sg16(
    global const half* ring_buf,
    global const half* stage_buf,
    global uchar* mean_u,
    global half* mean_s,
    int blk0, int n_blocks, int max_blocks, int stage_pos0, int stage_stride)
{
    const int bi = (int)get_group_id(0);
    const int kv = (int)get_group_id(1);
    if (bi >= n_blocks) return;
    const int blk = blk0 + bi;
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;

    float8 mu0 = (float8)(0.0f), mu1 = (float8)(0.0f);
    const int p_base = 128 + blk * 16;
    for (int ti = 0; ti < 16; ++ti) {
        const int p = p_base + ti;
        global const half* src = (p < stage_pos0)
            ? (ring_buf + ((ulong)kv * 256 + (ulong)((p - 128) & 255)) * 256 + (ulong)d0)
            : (stage_buf + ((ulong)kv * (ulong)stage_stride + (ulong)(p - stage_pos0)) * 256 + (ulong)d0);
        mu0 += convert_float8(vload8(0, src));
        mu1 += convert_float8(vload8(0, src + 8));
    }
    mu0 *= (1.0f / 16.0f);
    mu1 *= (1.0f / 16.0f);

    float mu[16];
    mu[0]=mu0.s0; mu[1]=mu0.s1; mu[2]=mu0.s2; mu[3]=mu0.s3; mu[4]=mu0.s4; mu[5]=mu0.s5; mu[6]=mu0.s6; mu[7]=mu0.s7;
    mu[8]=mu1.s0; mu[9]=mu1.s1; mu[10]=mu1.s2; mu[11]=mu1.s3; mu[12]=mu1.s4; mu[13]=mu1.s5; mu[14]=mu1.s6; mu[15]=mu1.s7;

    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) amax = fmax(amax, fabs(mu[j]));
    amax = sub_group_reduce_max(amax);
    const half m_h = (half)(amax * (1.0f / 7.0f));
    const float m_f = (float)m_h;
    const ulong blk_idx = (ulong)kv * (ulong)max_blocks + (ulong)blk;
    if (lane == 0) mean_s[blk_idx] = m_h;

    global uchar* udst = mean_u + blk_idx * 128 + (ulong)lane * 8;
    if (m_f <= 0.0f) {
        for (int k = 0; k < 8; ++k) udst[k] = 0x88u;
    } else {
        const float inv_m = 1.0f / m_f;
        for (int k = 0; k < 8; ++k) {
            const uint q0 = (uint)clamp((int)rint(mu[k * 2 + 0] * inv_m) + 8, 0, 15);
            const uint q1 = (uint)clamp((int)rint(mu[k * 2 + 1] * inv_m) + 8, 0, 15);
            udst[k] = (uchar)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

// 4-subgroup (local_size=64, 1 thread per state, 8 KiB packed bp_slm -> 7x higher Xe2 occupancy!)
// Tail-biting CPTC L=10 Viterbi encoder for b = 4 (64 states, 16 branches/state).
SG16 kernel void sealkv_viterbi_b4_sg16(
    global const half* ring_buf,
    global const half* stage_buf,
    global const uchar* mean_u,
    global const half* mean_s,
    global const float* codebook,
    global uchar* codes_out,
    global half* scales_out,
    int blk0, int n_rows, int max_sealed_rows, int max_blocks, int stage_pos0, int stage_stride)
{
    __local float cb_slm[64][17];
    __local float z_slm[256];
    __local float cost_a[64];
    __local float cost_b[64];
    __local float sg_min[4];
    __local int sg_idx[4];
    __local uchar bp_slm[256][32];

    const int ri = (int)get_group_id(0);
    const int kv = (int)get_group_id(1);
    if (ri >= n_rows) return;
    const int lid = (int)get_local_id(0); // 0..63 = exact state sp!
    const int sg = lid >> 4;              // 0..3
    const int lane = lid & 15;            // 0..15

    // 1. Load 1024-entry codebook cooperatively (16 floats/thread) into bank-conflict-free [64][17] SLM
    for (int lo = 0; lo < 16; ++lo) cb_slm[lid][lo] = codebook[(lid << 4) | lo];

    // 2. Subtract BMS mean and normalize residual row (sg == 0 handles all 256 dims)
    const int s_row = blk0 * 16 + ri;
    if (sg == 0) {
        const int blk = s_row >> 4;
        const int p = 128 + s_row;
        const ulong blk_idx = (ulong)kv * (ulong)max_blocks + (ulong)blk;
        const float m_f = (float)mean_s[blk_idx];
        const int d0 = lane * 16;
        const uint2 mpk = ((global const uint2*)(mean_u + blk_idx * 128))[lane];
        global const half* src_row = (p < stage_pos0)
            ? (ring_buf + ((ulong)kv * 256 + (ulong)((p - 128) & 255)) * 256 + (ulong)d0)
            : (stage_buf + ((ulong)kv * (ulong)stage_stride + (ulong)(p - stage_pos0)) * 256 + (ulong)d0);

        float s1 = 0.0f, s2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.x >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[j] - mu_hat;
            z_slm[d0 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.y >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[8 + j] - mu_hat;
            z_slm[d0 + 8 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        const float tot_s1 = sub_group_reduce_add(s1);
        const float tot_s2 = sub_group_reduce_add(s2);
        const float mean_e = tot_s1 * (1.0f / 256.0f);
        const float var_e = fmax(tot_s2 * (1.0f / 256.0f) - mean_e * mean_e, 0.0f);
        const float rho = fmax(sqrt(var_e), 1e-12f);
        const half a_h = (half)(rho * 0.5f);
        const float a_f = (float)a_h;
        const float inv_a = (a_f > 0.0f) ? (1.0f / a_f) : 0.0f;
        if (lane == 0) scales_out[(ulong)kv * (ulong)max_sealed_rows + (ulong)s_row] = a_h;
        for (int j = 0; j < 16; ++j) z_slm[d0 + j] *= inv_a;
    }
    cost_a[lid] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int base_s = (lid & 3) << 4;

    // 3. 8-step circular warmup (d = 248..255)
    for (int step = 0; step < 8; ++step) {
        const float zd = z_slm[248 + step];
        const bool ping = (step & 1) == 0;
        __local const float* c_in = ping ? cost_a : cost_b;
        __local float* c_out = ping ? cost_b : cost_a;
        float best_c = 1e30f;
        for (int lo = 0; lo < 16; ++lo) {
            const float diff = zd - cb_slm[lid][lo];
            best_c = fmin(best_c, fma(diff, diff, c_in[base_s | lo]));
        }
        const float m_sg = sub_group_reduce_min(best_c);
        if (lane == 0) sg_min[sg] = m_sg;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float min_all = fmin(fmin(sg_min[0], sg_min[1]), fmin(sg_min[2], sg_min[3]));
        c_out[lid] = best_c - min_all;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Pick best circular boundary state s_init
    const float my_v = cost_a[lid];
    const float m_sg = sub_group_reduce_min(my_v);
    const int i_sg = sub_group_reduce_min((my_v == m_sg) ? lid : 64);
    if (lane == 0) { sg_min[sg] = m_sg; sg_idx[sg] = i_sg; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float g_best = sg_min[0];
    int s_init = sg_idx[0];
    for (int sgi = 1; sgi < 4; ++sgi) {
        if (sg_min[sgi] < g_best || (sg_min[sgi] == g_best && sg_idx[sgi] < s_init)) {
            g_best = sg_min[sgi];
            s_init = sg_idx[sgi];
        }
    }

    // 4. Main pass (d = 0..255) with fixed tail-biting boundary s_init -> s_init
    cost_a[lid] = (lid == s_init) ? 0.0f : 1e30f;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int d = 0; d < 256; ++d) {
        const float zd = z_slm[d];
        const bool ping = (d & 1) == 0;
        __local const float* c_in = ping ? cost_a : cost_b;
        __local float* c_out = ping ? cost_b : cost_a;
        float best_c = 1e30f;
        uint best_lo = 0u;
        for (uint lo = 0u; lo < 16u; ++lo) {
            const float diff = zd - cb_slm[lid][(int)lo];
            const float c = fma(diff, diff, c_in[base_s | (int)lo]);
            if (c < best_c) { best_c = c; best_lo = lo; }
        }
        c_out[lid] = best_c;
        const uint peer_lo = intel_sub_group_shuffle_xor(best_lo, 1);
        if ((lid & 1) == 0) bp_slm[d][lid >> 1] = (uchar)((best_lo & 0x0Fu) | ((peer_lo & 0x0Fu) << 4));
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 5. Traceback from s_init and pack 128 bytes
    if (lid == 0) {
        global uchar* dst = codes_out + ((ulong)kv * (ulong)max_sealed_rows + (ulong)s_row) * 128;
        int s = s_init;
        for (int byte_i = 127; byte_i >= 0; --byte_i) {
            const uchar pk1 = bp_slm[byte_i * 2 + 1][s >> 1];
            const uint sym1 = (uint)((s & 1) ? (pk1 >> 4) : (pk1 & 0x0Fu));
            s = ((s & 3) << 4) | (int)sym1;
            const uchar pk0 = bp_slm[byte_i * 2][s >> 1];
            const uint sym0 = (uint)((s & 1) ? (pk0 >> 4) : (pk0 & 0x0Fu));
            s = ((s & 3) << 4) | (int)sym0;
            dst[byte_i] = (uchar)((sym0 & 0x0Fu) | ((sym1 & 0x0Fu) << 4));
        }
    }
}

// 4-subgroup (local_size=64, 4 states per thread -> 4x faster inner loop + 4x higher Xe2 occupancy!)
// Tail-biting CPTC L=10 Viterbi encoder for b = 2 (256 states, 4 branches/state).
SG16 kernel void sealkv_viterbi_b2_sg16(
    global const half* ring_buf,
    global const half* stage_buf,
    global const uchar* mean_u,
    global const half* mean_s,
    global const float* codebook,
    global uchar* codes_out,
    global half* scales_out,
    int blk0, int n_rows, int max_sealed_rows, int max_blocks, int stage_pos0, int stage_stride)
{
    __local float cb_slm[256][5];
    __local float z_slm[256];
    __local float cost_a[64][5];
    __local float cost_b[64][5];
    __local float sg_min[4];
    __local int sg_idx[4];
    __local uchar bp_slm[256][64];

    const int ri = (int)get_group_id(0);
    const int kv = (int)get_group_id(1);
    if (ri >= n_rows) return;
    const int lid = (int)get_local_id(0); // 0..63
    const int sg = lid >> 4;
    const int lane = lid & 15;

    // 1. Load 1024-entry codebook cooperatively (16 floats/thread) into bank-conflict-free [256][5] SLM
    for (int i = lid; i < 1024; i += 64) cb_slm[i >> 2][i & 3] = codebook[i];

    // 2. Subtract BMS mean and normalize residual row
    const int s_row = blk0 * 16 + ri;
    if (sg == 0) {
        const int blk = s_row >> 4;
        const int p = 128 + s_row;
        const ulong blk_idx = (ulong)kv * (ulong)max_blocks + (ulong)blk;
        const float m_f = (float)mean_s[blk_idx];
        const int d0 = lane * 16;
        const uint2 mpk = ((global const uint2*)(mean_u + blk_idx * 128))[lane];
        global const half* src_row = (p < stage_pos0)
            ? (ring_buf + ((ulong)kv * 256 + (ulong)((p - 128) & 255)) * 256 + (ulong)d0)
            : (stage_buf + ((ulong)kv * (ulong)stage_stride + (ulong)(p - stage_pos0)) * 256 + (ulong)d0);

        float s1 = 0.0f, s2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.x >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[j] - mu_hat;
            z_slm[d0 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        for (int j = 0; j < 8; ++j) {
            const float mu_hat = m_f * (float)((int)((mpk.y >> (j * 4)) & 0x0Fu) - 8);
            const float e = (float)src_row[8 + j] - mu_hat;
            z_slm[d0 + 8 + j] = e; s1 += e; s2 = fma(e, e, s2);
        }
        const float tot_s1 = sub_group_reduce_add(s1);
        const float tot_s2 = sub_group_reduce_add(s2);
        const float mean_e = tot_s1 * (1.0f / 256.0f);
        const float var_e = fmax(tot_s2 * (1.0f / 256.0f) - mean_e * mean_e, 0.0f);
        const float rho = fmax(sqrt(var_e), 1e-12f);
        const half a_h = (half)(rho * 0.5f);
        const float a_f = (float)a_h;
        const float inv_a = (a_f > 0.0f) ? (1.0f / a_f) : 0.0f;
        if (lane == 0) scales_out[(ulong)kv * (ulong)max_sealed_rows + (ulong)s_row] = a_h;
        for (int j = 0; j < 16; ++j) z_slm[d0 + j] *= inv_a;
    }
    for (int j = 0; j < 4; ++j) {
        const int sp = (j << 6) | lid;
        cost_a[sp >> 2][sp & 3] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int sr_idx = lid; // (sp & 63) == lid for all j = 0..3!

    // 3. 12-step circular warmup (d = 244..255)
    for (int step = 0; step < 12; ++step) {
        const float zd = z_slm[244 + step];
        const bool ping = (step & 1) == 0;
        const float prev0 = ping ? cost_a[sr_idx][0] : cost_b[sr_idx][0];
        const float prev1 = ping ? cost_a[sr_idx][1] : cost_b[sr_idx][1];
        const float prev2 = ping ? cost_a[sr_idx][2] : cost_b[sr_idx][2];
        const float prev3 = ping ? cost_a[sr_idx][3] : cost_b[sr_idx][3];
        float bc[4];
        float th_min = 1e30f;
        for (int j = 0; j < 4; ++j) {
            const int sp = (j << 6) | lid;
            const float d0 = zd - cb_slm[sp][0];
            const float d1 = zd - cb_slm[sp][1];
            const float d2 = zd - cb_slm[sp][2];
            const float d3 = zd - cb_slm[sp][3];
            const float best_c = fmin(fmin(fma(d0, d0, prev0), fma(d1, d1, prev1)), fmin(fma(d2, d2, prev2), fma(d3, d3, prev3)));
            bc[j] = best_c;
            th_min = fmin(th_min, best_c);
        }
        const float m_sg = sub_group_reduce_min(th_min);
        if (lane == 0) sg_min[sg] = m_sg;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float min_all = fmin(fmin(sg_min[0], sg_min[1]), fmin(sg_min[2], sg_min[3]));
        for (int j = 0; j < 4; ++j) {
            const int sp = (j << 6) | lid;
            if (ping) cost_b[sp >> 2][sp & 3] = bc[j] - min_all;
            else cost_a[sp >> 2][sp & 3] = bc[j] - min_all;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float my_best = 1e30f;
    int my_idx = 256;
    for (int j = 0; j < 4; ++j) {
        const int sp = (j << 6) | lid;
        const float v = cost_a[sp >> 2][sp & 3];
        if (v < my_best) { my_best = v; my_idx = sp; }
    }
    const float m_sg = sub_group_reduce_min(my_best);
    const int i_sg = sub_group_reduce_min((my_best == m_sg) ? my_idx : 256);
    if (lane == 0) { sg_min[sg] = m_sg; sg_idx[sg] = i_sg; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float g_best = sg_min[0];
    int s_init = sg_idx[0];
    for (int sgi = 1; sgi < 4; ++sgi) {
        if (sg_min[sgi] < g_best || (sg_min[sgi] == g_best && sg_idx[sgi] < s_init)) {
            g_best = sg_min[sgi];
            s_init = sg_idx[sgi];
        }
    }

    for (int j = 0; j < 4; ++j) {
        const int sp = (j << 6) | lid;
        cost_a[sp >> 2][sp & 3] = (sp == s_init) ? 0.0f : 1e30f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. Main pass (d = 0..255)
    for (int d = 0; d < 256; ++d) {
        const float zd = z_slm[d];
        const bool ping = (d & 1) == 0;
        const float prev0 = ping ? cost_a[sr_idx][0] : cost_b[sr_idx][0];
        const float prev1 = ping ? cost_a[sr_idx][1] : cost_b[sr_idx][1];
        const float prev2 = ping ? cost_a[sr_idx][2] : cost_b[sr_idx][2];
        const float prev3 = ping ? cost_a[sr_idx][3] : cost_b[sr_idx][3];
        uint packed_bp = 0u;
        for (int j = 0; j < 4; ++j) {
            const int sp = (j << 6) | lid;
            const float d0 = zd - cb_slm[sp][0];
            const float d1 = zd - cb_slm[sp][1];
            const float d2 = zd - cb_slm[sp][2];
            const float d3 = zd - cb_slm[sp][3];
            float best_c = fma(d0, d0, prev0); uint best_lo = 0u;
            const float c1 = fma(d1, d1, prev1); if (c1 < best_c) { best_c = c1; best_lo = 1u; }
            const float c2 = fma(d2, d2, prev2); if (c2 < best_c) { best_c = c2; best_lo = 2u; }
            const float c3 = fma(d3, d3, prev3); if (c3 < best_c) { best_c = c3; best_lo = 3u; }
            if (ping) cost_b[sp >> 2][sp & 3] = best_c;
            else cost_a[sp >> 2][sp & 3] = best_c;
            packed_bp |= (best_lo << (j * 2));
        }
        bp_slm[d][lid] = (uchar)packed_bp;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 5. Traceback from s_init and pack 64 bytes
    if (lid == 0) {
        global uchar* dst = codes_out + ((ulong)kv * (ulong)max_sealed_rows + (ulong)s_row) * 64;
        int s = s_init;
        for (int byte_i = 63; byte_i >= 0; --byte_i) {
            uint bval = 0u;
            for (int k = 3; k >= 0; --k) {
                const int d = byte_i * 4 + k;
                const int j = s >> 6;
                const int ln = s & 63;
                const uint sym = ((uint)bp_slm[d][ln] >> (j * 2)) & 3u;
                bval |= (sym << (k * 2));
                s = ((s & 63) << 2) | (int)sym;
            }
            dst[byte_i] = (uchar)bval;
        }
    }
}

// Helper: decode 16 CPTC values + scale + BMS mean directly to half8 x 2 into SLM
inline void cptc_decode_row_to_slm_b4(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half* dst_row)
{
    const uint2 lo2 = ((global const uint2*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    const half8 h0 = (half8)(
        (half)fma((float)cb[(uint)((s0 >>  0) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >>  0) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s0 >>  4) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >>  4) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s0 >>  8) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >>  8) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s0 >> 12) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 12) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s0 >> 16) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 16) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s0 >> 20) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 20) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s0 >> 24) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 24) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s0 >> 28) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 28) & 0x0Fu) - 8))
    );
    const half8 h1 = (half8)(
        (half)fma((float)cb[(uint)((s1 >>  0) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >>  0) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s1 >>  4) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >>  4) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s1 >>  8) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >>  8) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s1 >> 12) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 12) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s1 >> 16) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 16) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s1 >> 20) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 20) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s1 >> 24) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 24) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s1 >> 28) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 28) & 0x0Fu) - 8))
    );
    vstore8(h0, 0, dst_row + d0);
    vstore8(h1, 0, dst_row + d0 + 8);
}

inline void cptc_decode_row_to_slm_b2(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half* dst_row)
{
    const uint lo = ((global const uint*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
    const ulong s = ((ulong)hi << 32) | (ulong)lo;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    const half8 h0 = (half8)(
        (half)fma((float)cb[(uint)((s >>  0) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >>  0) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >>  2) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >>  4) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >>  4) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >>  8) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >>  6) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 12) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >>  8) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 16) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 10) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 20) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 12) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 24) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 14) & 0x3FFu)], scale, m_f * (float)((int)((pk.x >> 28) & 0x0Fu) - 8))
    );
    const half8 h1 = (half8)(
        (half)fma((float)cb[(uint)((s >> 16) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >>  0) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 18) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >>  4) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 20) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >>  8) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 22) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 12) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 24) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 16) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 26) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 20) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 28) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 24) & 0x0Fu) - 8)),
        (half)fma((float)cb[(uint)((s >> 30) & 0x3FFu)], scale, m_f * (float)((int)((pk.y >> 28) & 0x0Fu) - 8))
    );
    vstore8(h0, 0, dst_row + d0);
    vstore8(h1, 0, dst_row + d0 + 8);
}

// Raw CPTC decode (no BMS mean / scale) using pre-converted uint(half) SLM codebook + uint4 SLM stores (0 f2h, 0 d16u32!)
inline void cptc_decode_raw_to_slm_b4(
    global const uchar* row128, int lane, __local const uint* cb, __local half* dst_row)
{
    const uint2 lo2 = ((global const uint2*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
    const int d0 = lane * 16;
    const uint4 u0 = (uint4)(
        cb[(uint)((s0 >>  0) & 0x3FFu)] | (cb[(uint)((s0 >>  4) & 0x3FFu)] << 16),
        cb[(uint)((s0 >>  8) & 0x3FFu)] | (cb[(uint)((s0 >> 12) & 0x3FFu)] << 16),
        cb[(uint)((s0 >> 16) & 0x3FFu)] | (cb[(uint)((s0 >> 20) & 0x3FFu)] << 16),
        cb[(uint)((s0 >> 24) & 0x3FFu)] | (cb[(uint)((s0 >> 28) & 0x3FFu)] << 16)
    );
    const uint4 u1 = (uint4)(
        cb[(uint)((s1 >>  0) & 0x3FFu)] | (cb[(uint)((s1 >>  4) & 0x3FFu)] << 16),
        cb[(uint)((s1 >>  8) & 0x3FFu)] | (cb[(uint)((s1 >> 12) & 0x3FFu)] << 16),
        cb[(uint)((s1 >> 16) & 0x3FFu)] | (cb[(uint)((s1 >> 20) & 0x3FFu)] << 16),
        cb[(uint)((s1 >> 24) & 0x3FFu)] | (cb[(uint)((s1 >> 28) & 0x3FFu)] << 16)
    );
    ((__local uint4*)(dst_row + d0))[0] = u0;
    ((__local uint4*)(dst_row + d0 + 8))[0] = u1;
}

inline void cptc_decode_raw_to_slm_b2(
    global const uchar* row64, int lane, __local const uint* cb, __local half* dst_row)
{
    const uint lo = ((global const uint*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
    const ulong s = ((ulong)hi << 32) | (ulong)lo;
    const int d0 = lane * 16;
    const uint4 u0 = (uint4)(
        cb[(uint)((s >>  0) & 0x3FFu)] | (cb[(uint)((s >>  2) & 0x3FFu)] << 16),
        cb[(uint)((s >>  4) & 0x3FFu)] | (cb[(uint)((s >>  6) & 0x3FFu)] << 16),
        cb[(uint)((s >>  8) & 0x3FFu)] | (cb[(uint)((s >> 10) & 0x3FFu)] << 16),
        cb[(uint)((s >> 12) & 0x3FFu)] | (cb[(uint)((s >> 14) & 0x3FFu)] << 16)
    );
    const uint4 u1 = (uint4)(
        cb[(uint)((s >> 16) & 0x3FFu)] | (cb[(uint)((s >> 18) & 0x3FFu)] << 16),
        cb[(uint)((s >> 20) & 0x3FFu)] | (cb[(uint)((s >> 22) & 0x3FFu)] << 16),
        cb[(uint)((s >> 24) & 0x3FFu)] | (cb[(uint)((s >> 26) & 0x3FFu)] << 16),
        cb[(uint)((s >> 28) & 0x3FFu)] | (cb[(uint)((s >> 30) & 0x3FFu)] << 16)
    );
    ((__local uint4*)(dst_row + d0))[0] = u0;
    ((__local uint4*)(dst_row + d0 + 8))[0] = u1;
}

#ifndef KESTREL_ARCH_ACM
// Helper: decode a pair of raw V rows (2*sg, 2*sg+1) into transposed vt_slm[256][18] (0 f2h, 0 d16u32!)
inline void cptc_decode_raw_pair_to_vt_b4(
    global const uchar* row_a, global const uchar* row_b,
    bool has_a, bool has_b, int lane, int sg,
    __local const uint* cb, __local half* vt_base)
{
    uint a[16], b[16];
    if (has_a) {
        const uint2 lo2 = ((global const uint2*)row_a)[lane];
        const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
        const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
        const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
        a[ 0] = cb[(uint)((s0 >>  0) & 0x3FFu)]; a[ 1] = cb[(uint)((s0 >>  4) & 0x3FFu)];
        a[ 2] = cb[(uint)((s0 >>  8) & 0x3FFu)]; a[ 3] = cb[(uint)((s0 >> 12) & 0x3FFu)];
        a[ 4] = cb[(uint)((s0 >> 16) & 0x3FFu)]; a[ 5] = cb[(uint)((s0 >> 20) & 0x3FFu)];
        a[ 6] = cb[(uint)((s0 >> 24) & 0x3FFu)]; a[ 7] = cb[(uint)((s0 >> 28) & 0x3FFu)];
        a[ 8] = cb[(uint)((s1 >>  0) & 0x3FFu)]; a[ 9] = cb[(uint)((s1 >>  4) & 0x3FFu)];
        a[10] = cb[(uint)((s1 >>  8) & 0x3FFu)]; a[11] = cb[(uint)((s1 >> 12) & 0x3FFu)];
        a[12] = cb[(uint)((s1 >> 16) & 0x3FFu)]; a[13] = cb[(uint)((s1 >> 20) & 0x3FFu)];
        a[14] = cb[(uint)((s1 >> 24) & 0x3FFu)]; a[15] = cb[(uint)((s1 >> 28) & 0x3FFu)];
    } else {
        for (int j = 0; j < 16; ++j) a[j] = 0u;
    }
    if (has_b) {
        const uint2 lo2 = ((global const uint2*)row_b)[lane];
        const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
        const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
        const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
        b[ 0] = cb[(uint)((s0 >>  0) & 0x3FFu)]; b[ 1] = cb[(uint)((s0 >>  4) & 0x3FFu)];
        b[ 2] = cb[(uint)((s0 >>  8) & 0x3FFu)]; b[ 3] = cb[(uint)((s0 >> 12) & 0x3FFu)];
        b[ 4] = cb[(uint)((s0 >> 16) & 0x3FFu)]; b[ 5] = cb[(uint)((s0 >> 20) & 0x3FFu)];
        b[ 6] = cb[(uint)((s0 >> 24) & 0x3FFu)]; b[ 7] = cb[(uint)((s0 >> 28) & 0x3FFu)];
        b[ 8] = cb[(uint)((s1 >>  0) & 0x3FFu)]; b[ 9] = cb[(uint)((s1 >>  4) & 0x3FFu)];
        b[10] = cb[(uint)((s1 >>  8) & 0x3FFu)]; b[11] = cb[(uint)((s1 >> 12) & 0x3FFu)];
        b[12] = cb[(uint)((s1 >> 16) & 0x3FFu)]; b[13] = cb[(uint)((s1 >> 20) & 0x3FFu)];
        b[14] = cb[(uint)((s1 >> 24) & 0x3FFu)]; b[15] = cb[(uint)((s1 >> 28) & 0x3FFu)];
    } else {
        for (int j = 0; j < 16; ++j) b[j] = 0u;
    }
    const int d0 = lane * 16;
    __local uint* vt_u = (__local uint*)vt_base;
    for (int j = 0; j < 16; ++j) vt_u[(d0 + j) * 9 + sg] = a[j] | (b[j] << 16);
}

inline void cptc_decode_raw_pair_to_vt_b2(
    global const uchar* row_a, global const uchar* row_b,
    bool has_a, bool has_b, int lane, int sg,
    __local const uint* cb, __local half* vt_base)
{
    uint a[16], b[16];
    if (has_a) {
        const uint lo = ((global const uint*)row_a)[lane];
        const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
        const ulong s = ((ulong)hi << 32) | (ulong)lo;
        a[ 0] = cb[(uint)((s >>  0) & 0x3FFu)]; a[ 1] = cb[(uint)((s >>  2) & 0x3FFu)];
        a[ 2] = cb[(uint)((s >>  4) & 0x3FFu)]; a[ 3] = cb[(uint)((s >>  6) & 0x3FFu)];
        a[ 4] = cb[(uint)((s >>  8) & 0x3FFu)]; a[ 5] = cb[(uint)((s >> 10) & 0x3FFu)];
        a[ 6] = cb[(uint)((s >> 12) & 0x3FFu)]; a[ 7] = cb[(uint)((s >> 14) & 0x3FFu)];
        a[ 8] = cb[(uint)((s >> 16) & 0x3FFu)]; a[ 9] = cb[(uint)((s >> 18) & 0x3FFu)];
        a[10] = cb[(uint)((s >> 20) & 0x3FFu)]; a[11] = cb[(uint)((s >> 22) & 0x3FFu)];
        a[12] = cb[(uint)((s >> 24) & 0x3FFu)]; a[13] = cb[(uint)((s >> 26) & 0x3FFu)];
        a[14] = cb[(uint)((s >> 28) & 0x3FFu)]; a[15] = cb[(uint)((s >> 30) & 0x3FFu)];
    } else {
        for (int j = 0; j < 16; ++j) a[j] = 0u;
    }
    if (has_b) {
        const uint lo = ((global const uint*)row_b)[lane];
        const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
        const ulong s = ((ulong)hi << 32) | (ulong)lo;
        b[ 0] = cb[(uint)((s >>  0) & 0x3FFu)]; b[ 1] = cb[(uint)((s >>  2) & 0x3FFu)];
        b[ 2] = cb[(uint)((s >>  4) & 0x3FFu)]; b[ 3] = cb[(uint)((s >>  6) & 0x3FFu)];
        b[ 4] = cb[(uint)((s >>  8) & 0x3FFu)]; b[ 5] = cb[(uint)((s >> 10) & 0x3FFu)];
        b[ 6] = cb[(uint)((s >> 12) & 0x3FFu)]; b[ 7] = cb[(uint)((s >> 14) & 0x3FFu)];
        b[ 8] = cb[(uint)((s >> 16) & 0x3FFu)]; b[ 9] = cb[(uint)((s >> 18) & 0x3FFu)];
        b[10] = cb[(uint)((s >> 20) & 0x3FFu)]; b[11] = cb[(uint)((s >> 22) & 0x3FFu)];
        b[12] = cb[(uint)((s >> 24) & 0x3FFu)]; b[13] = cb[(uint)((s >> 26) & 0x3FFu)];
        b[14] = cb[(uint)((s >> 28) & 0x3FFu)]; b[15] = cb[(uint)((s >> 30) & 0x3FFu)];
    } else {
        for (int j = 0; j < 16; ++j) b[j] = 0u;
    }
    const int d0 = lane * 16;
    __local uint* vt_u = (__local uint*)vt_base;
    for (int j = 0; j < 16; ++j) vt_u[(d0 + j) * 9 + sg] = a[j] | (b[j] << 16);
}
#endif

inline int sealkv_split_boundary(int total_rows, int sealed_end, int sp, int split_k) {
    if (sp <= 0) return 0;
    if (sp >= split_k) return total_rows;
    int r = (total_rows * sp) / split_k;
    if (r > 128 && r < sealed_end) {
        r = 128 + (((r - 128) + 8) & ~15);
        if (r > sealed_end) r = sealed_end;
    }
    return r;
}

// Cooperative Split-K SealKV Decode Attention:
// - Exact 16-token BMS-block aligned Split-K partition (zero partial blocks in sealed middle)
// - Block-factored K AND V: raw L1-cached codebook decode (0 FP32 ALU, 0 per-token mean loads)
// - Xe2: full hardware XMX DPAS for BOTH Q*K^T (2 DPAS/sg) AND P*V (2 DPAS/sg), 0 token loops!
// - Sink-primed bitmask lazy-V: skips V decode + VRAM reads on irrelevant sealed tokens with exact math
SG16 kernel void sealkv_decode_splitk_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const float* codebook,
    global const float* q,
    int pos, int sealed_end, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int split_k,
    global float* terms_out, global float* terms_peak, global float* terms_mass)
{
#ifndef KESTREL_ARCH_ACM
    // Aliased 9.0 KiB buffer: kv_slm[ti*272 + d] for K (16x272), kv_slm[d*18 + ti] for transposed V (256x18, 9-uint stride)
    __local uint cb_slm[1024];
    __local half kv_slm[4608];
    __local float sp_slm[8][8][16];
    __local short p_slm[16][8];
    __local half ks_slm[16];
    __local half vs_slm[16];
    __local float alpha_slm[8];
    __local float psum_slm[8];
    __local float sum_slm[8];
    __local uint v_mask_sg[8];

    const int lid = (int)get_local_id(0);
    const int kv = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int h = kv * 8 + sg;
    const int H = 16;
    const int total_rows = pos + 1;
    const int r_start = sealkv_split_boundary(total_rows, sealed_end, sp, split_k);
    const int r_end = sealkv_split_boundary(total_rows, sealed_end, sp + 1, split_k);

    if (r_start >= r_end) {
        if (lane == 0) {
            terms_peak[sp * H + h] = -INFINITY;
            terms_mass[sp * H + h] = 0.0f;
        }
        return;
    }

    const int d0 = lane * 16;
    const int d_off = sg << 5;
    const int d_a0 = d_off + lane;
    const int d_a1 = d_a0 + 16;

    // Pre-pack all 8 Q-heads for this subgroup's 32-dim slice [sg*32 .. sg*32+31] into 2 DPAS short8 registers!
    const short8 aq0 = (short8)(
        as_short((half)(q[(kv * 8 + 0) * 256 + d_a0] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 1) * 256 + d_a0] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 2) * 256 + d_a0] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 3) * 256 + d_a0] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 4) * 256 + d_a0] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 5) * 256 + d_a0] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 6) * 256 + d_a0] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 7) * 256 + d_a0] * 0.0625f))
    );
    const short8 aq1 = (short8)(
        as_short((half)(q[(kv * 8 + 0) * 256 + d_a1] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 1) * 256 + d_a1] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 2) * 256 + d_a1] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 3) * 256 + d_a1] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 4) * 256 + d_a1] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 5) * 256 + d_a1] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 6) * 256 + d_a1] * 0.0625f)),
        as_short((half)(q[(kv * 8 + 7) * 256 + d_a1] * 0.0625f))
    );

    // Output accumulators for ALL 8 Q-heads at dims [d_a0] (o0) and [d_a1] (o1)
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f);
    // Online softmax state for query head qh = sg
    float m = -INFINITY, sum = 0.0f;

    // Helper macros: dense FP16 16-row XMX DPAS Q*K^T + online softmax and P*V step (Sink & Recent)
    #define XE2_DENSE_QK(R_CNT) \
        barrier(CLK_LOCAL_MEM_FENCE); \
        { \
            const int8 bk0 = *((__local const int8*)(&kv_slm[lane * 272 + d_off])); \
            const int8 bk1 = *((__local const int8*)(&kv_slm[lane * 272 + d_off + 16])); \
            float8 d_sp = intel_sub_group_f16_f16_matrix_mad_k16(aq0, bk0, (float8)(0.0f)); \
            d_sp = intel_sub_group_f16_f16_matrix_mad_k16(aq1, bk1, d_sp); \
            sp_slm[sg][0][lane] = d_sp.s0; sp_slm[sg][1][lane] = d_sp.s1; \
            sp_slm[sg][2][lane] = d_sp.s2; sp_slm[sg][3][lane] = d_sp.s3; \
            sp_slm[sg][4][lane] = d_sp.s4; sp_slm[sg][5][lane] = d_sp.s5; \
            sp_slm[sg][6][lane] = d_sp.s6; sp_slm[sg][7][lane] = d_sp.s7; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        { \
            const bool ok = (lane < (R_CNT)); \
            const float score = ok ? ( \
                (sp_slm[0][sg][lane] + sp_slm[1][sg][lane] + sp_slm[2][sg][lane] + sp_slm[3][sg][lane]) + \
                (sp_slm[4][sg][lane] + sp_slm[5][sg][lane] + sp_slm[6][sg][lane] + sp_slm[7][sg][lane])) : -INFINITY; \
            const float blk_max = sub_group_reduce_max(score); \
            const float nm = fmax(m, blk_max); \
            const float alpha = (m == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp(m - nm); \
            const float pv = (ok && score > nm - 16.0f) ? native_exp(score - nm) : 0.0f; \
            sum = sum * alpha + sub_group_reduce_add(pv); \
            m = nm; \
            if (lane == 0) alpha_slm[sg] = alpha; \
            p_slm[lane][sg] = as_short((half)pv); \
        }

    #define XE2_DENSE_PV() \
        barrier(CLK_LOCAL_MEM_FENCE); \
        { \
            o0.s0 *= alpha_slm[0]; o1.s0 *= alpha_slm[0]; \
            o0.s1 *= alpha_slm[1]; o1.s1 *= alpha_slm[1]; \
            o0.s2 *= alpha_slm[2]; o1.s2 *= alpha_slm[2]; \
            o0.s3 *= alpha_slm[3]; o1.s3 *= alpha_slm[3]; \
            o0.s4 *= alpha_slm[4]; o1.s4 *= alpha_slm[4]; \
            o0.s5 *= alpha_slm[5]; o1.s5 *= alpha_slm[5]; \
            o0.s6 *= alpha_slm[6]; o1.s6 *= alpha_slm[6]; \
            o0.s7 *= alpha_slm[7]; o1.s7 *= alpha_slm[7]; \
            const short8 p_mat = *((__local const short8*)(&p_slm[lane][0])); \
            const int8 bv0 = *((__local const int8*)(&kv_slm[d_a0 * 18])); \
            const int8 bv1 = *((__local const int8*)(&kv_slm[d_a1 * 18])); \
            o0 = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, bv0, o0); \
            o1 = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, bv1, o1); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE);

    // 1. Dense FP16 Sink: [r_start, min(r_end, min(128, total_rows)))
    const int sink_lim = min(128, total_rows);
    const int s1_a = r_start;
    const int s1_b = min(r_end, sink_lim);
    if (s1_a < s1_b) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = s1_a; r0 < s1_b; r0 += 16) {
            const int r_cnt = min(16, s1_b - r0);
            if (sg < r_cnt) {
                const ulong off0 = (ulong)(r0 + sg) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg * 272 + d0]))[0] = ((global const uint4*)(sk + off0))[0];
                ((__local uint4*)(&kv_slm[sg * 272 + d0 + 8]))[0] = ((global const uint4*)(sk + off0 + 8))[0];
            }
            if (sg + 8 < r_cnt) {
                const ulong off1 = (ulong)(r0 + sg + 8) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[(sg + 8) * 272 + d0]))[0] = ((global const uint4*)(sk + off1))[0];
                ((__local uint4*)(&kv_slm[(sg + 8) * 272 + d0 + 8]))[0] = ((global const uint4*)(sk + off1 + 8))[0];
            }
            XE2_DENSE_QK(r_cnt)
            {
                const int t_a = sg * 2;
                const int t_b = sg * 2 + 1;
                const half8 va0 = (t_a < r_cnt) ? as_half8(((global const uint4*)(sv + (ulong)(r0 + t_a) * 256 + d0))[0]) : (half8)(0.0h);
                const half8 va1 = (t_a < r_cnt) ? as_half8(((global const uint4*)(sv + (ulong)(r0 + t_a) * 256 + d0 + 8))[0]) : (half8)(0.0h);
                const half8 vb0 = (t_b < r_cnt) ? as_half8(((global const uint4*)(sv + (ulong)(r0 + t_b) * 256 + d0))[0]) : (half8)(0.0h);
                const half8 vb1 = (t_b < r_cnt) ? as_half8(((global const uint4*)(sv + (ulong)(r0 + t_b) * 256 + d0 + 8))[0]) : (half8)(0.0h);
                __local uint* vt_u = (__local uint*)kv_slm;
                vt_u[(d0 +  0) * 9 + sg] = as_uint((half2)(va0.s0, vb0.s0));
                vt_u[(d0 +  1) * 9 + sg] = as_uint((half2)(va0.s1, vb0.s1));
                vt_u[(d0 +  2) * 9 + sg] = as_uint((half2)(va0.s2, vb0.s2));
                vt_u[(d0 +  3) * 9 + sg] = as_uint((half2)(va0.s3, vb0.s3));
                vt_u[(d0 +  4) * 9 + sg] = as_uint((half2)(va0.s4, vb0.s4));
                vt_u[(d0 +  5) * 9 + sg] = as_uint((half2)(va0.s5, vb0.s5));
                vt_u[(d0 +  6) * 9 + sg] = as_uint((half2)(va0.s6, vb0.s6));
                vt_u[(d0 +  7) * 9 + sg] = as_uint((half2)(va0.s7, vb0.s7));
                vt_u[(d0 +  8) * 9 + sg] = as_uint((half2)(va1.s0, vb1.s0));
                vt_u[(d0 +  9) * 9 + sg] = as_uint((half2)(va1.s1, vb1.s1));
                vt_u[(d0 + 10) * 9 + sg] = as_uint((half2)(va1.s2, vb1.s2));
                vt_u[(d0 + 11) * 9 + sg] = as_uint((half2)(va1.s3, vb1.s3));
                vt_u[(d0 + 12) * 9 + sg] = as_uint((half2)(va1.s4, vb1.s4));
                vt_u[(d0 + 13) * 9 + sg] = as_uint((half2)(va1.s5, vb1.s5));
                vt_u[(d0 + 14) * 9 + sg] = as_uint((half2)(va1.s6, vb1.s6));
                vt_u[(d0 + 15) * 9 + sg] = as_uint((half2)(va1.s7, vb1.s7));
            }
            XE2_DENSE_PV()
        }
    }

    // 2. Sealed CPTC Middle: [s2_a, s2_b) — exact multiples of 16-token BMS blocks!
    const int s2_a = max(r_start, 128);
    const int s2_b = min(r_end, sealed_end);
    if (s2_a < s2_b) {
        for (int i = lid; i < 1024; i += 128) cb_slm[i] = (uint)(ushort)as_short((half)codebook[i]);
        barrier(CLK_LOCAL_MEM_FENCE);
        const float8 q0 = vload8(0, q + h * 256 + d0) * 0.0625f;
        const float8 q1 = vload8(0, q + h * 256 + d0 + 8) * 0.0625f;

        // Prime exact pruning lower bound from 4 sink tokens + 4 most recent tokens via 2 XMX DPAS!
        float m_prune = m;
        if (s1_a >= s1_b && total_rows >= 384) {
            global const half* sk = sink_k + (ulong)kv * 128 * 256;
            global const half* rk = ring_k + (ulong)kv * 256 * 256;
            if (sg < 4) {
                const ulong off = (ulong)sg * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg * 272 + d0]))[0] = ((global const uint4*)(sk + off))[0];
                ((__local uint4*)(&kv_slm[sg * 272 + d0 + 8]))[0] = ((global const uint4*)(sk + off + 8))[0];
            } else {
                const int r_rec = pos - 3 + (sg - 4);
                const ulong off = (ulong)((r_rec - 128) & 255) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg * 272 + d0]))[0] = ((global const uint4*)(rk + off))[0];
                ((__local uint4*)(&kv_slm[sg * 272 + d0 + 8]))[0] = ((global const uint4*)(rk + off + 8))[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const int8 bk0 = *((__local const int8*)(&kv_slm[(lane & 7) * 272 + d_off]));
            const int8 bk1 = *((__local const int8*)(&kv_slm[(lane & 7) * 272 + d_off + 16]));
            float8 d_sp = intel_sub_group_f16_f16_matrix_mad_k16(aq0, bk0, (float8)(0.0f));
            d_sp = intel_sub_group_f16_f16_matrix_mad_k16(aq1, bk1, d_sp);
            sp_slm[sg][0][lane] = d_sp.s0; sp_slm[sg][1][lane] = d_sp.s1;
            sp_slm[sg][2][lane] = d_sp.s2; sp_slm[sg][3][lane] = d_sp.s3;
            sp_slm[sg][4][lane] = d_sp.s4; sp_slm[sg][5][lane] = d_sp.s5;
            sp_slm[sg][6][lane] = d_sp.s6; sp_slm[sg][7][lane] = d_sp.s7;
            barrier(CLK_LOCAL_MEM_FENCE);
            const float sc_p = (lane < 8) ? (
                (sp_slm[0][sg][lane] + sp_slm[1][sg][lane] + sp_slm[2][sg][lane] + sp_slm[3][sg][lane]) +
                (sp_slm[4][sg][lane] + sp_slm[5][sg][lane] + sp_slm[6][sg][lane] + sp_slm[7][sg][lane])) : -INFINITY;
            m_prune = fmax(m_prune, sub_group_reduce_max(sc_p));
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        for (int r0 = s2_a; r0 < s2_b; r0 += 16) {
            const int sr_base = r0 - 128;
            const int blk = sr_base >> 4;
            if (bits_k == 4) {
                cptc_decode_raw_to_slm_b4(kc_base + (ulong)(sr_base + sg) * 128, lane, cb_slm, &kv_slm[sg * 272]);
                cptc_decode_raw_to_slm_b4(kc_base + (ulong)(sr_base + sg + 8) * 128, lane, cb_slm, &kv_slm[(sg + 8) * 272]);
            } else {
                cptc_decode_raw_to_slm_b2(kc_base + (ulong)(sr_base + sg) * 64, lane, cb_slm, &kv_slm[sg * 272]);
                cptc_decode_raw_to_slm_b2(kc_base + (ulong)(sr_base + sg + 8) * 64, lane, cb_slm, &kv_slm[(sg + 8) * 272]);
            }
            if (sg == 0) ks_slm[lane] = ks_base[sr_base + lane];
            if (sg == 1) vs_slm[lane] = vs_base[sr_base + lane];

            // Compute q_dot_mu ONCE per 16-token BMS block
            const uint2 kpk = ((global const uint2*)(kmu_base + (ulong)blk * 128))[lane];
            const float kmf = (float)kms_base[blk];
            const float8 mu0 = (float8)(
                (float)((int)((kpk.x >>  0) & 0x0Fu) - 8), (float)((int)((kpk.x >>  4) & 0x0Fu) - 8),
                (float)((int)((kpk.x >>  8) & 0x0Fu) - 8), (float)((int)((kpk.x >> 12) & 0x0Fu) - 8),
                (float)((int)((kpk.x >> 16) & 0x0Fu) - 8), (float)((int)((kpk.x >> 20) & 0x0Fu) - 8),
                (float)((int)((kpk.x >> 24) & 0x0Fu) - 8), (float)((int)((kpk.x >> 28) & 0x0Fu) - 8));
            const float8 mu1 = (float8)(
                (float)((int)((kpk.y >>  0) & 0x0Fu) - 8), (float)((int)((kpk.y >>  4) & 0x0Fu) - 8),
                (float)((int)((kpk.y >>  8) & 0x0Fu) - 8), (float)((int)((kpk.y >> 12) & 0x0Fu) - 8),
                (float)((int)((kpk.y >> 16) & 0x0Fu) - 8), (float)((int)((kpk.y >> 20) & 0x0Fu) - 8),
                (float)((int)((kpk.y >> 24) & 0x0Fu) - 8), (float)((int)((kpk.y >> 28) & 0x0Fu) - 8));
            const float8 mp = fma(mu0, q0, mu1 * q1);
            const float q_dot_mu = kmf * sub_group_reduce_add((mp.s0 + mp.s1 + mp.s2 + mp.s3) + (mp.s4 + mp.s5 + mp.s6 + mp.s7));

            barrier(CLK_LOCAL_MEM_FENCE);

            // Xe2 XMX DPAS Q*K^T: all 8 Q-heads x 16 K-tokens in 2 DPAS instructions/subgroup!
            const int8 bk0 = *((__local const int8*)(&kv_slm[lane * 272 + d_off]));
            const int8 bk1 = *((__local const int8*)(&kv_slm[lane * 272 + d_off + 16]));
            float8 d_sp = intel_sub_group_f16_f16_matrix_mad_k16(aq0, bk0, (float8)(0.0f));
            d_sp = intel_sub_group_f16_f16_matrix_mad_k16(aq1, bk1, d_sp);
            sp_slm[sg][0][lane] = d_sp.s0; sp_slm[sg][1][lane] = d_sp.s1;
            sp_slm[sg][2][lane] = d_sp.s2; sp_slm[sg][3][lane] = d_sp.s3;
            sp_slm[sg][4][lane] = d_sp.s4; sp_slm[sg][5][lane] = d_sp.s5;
            sp_slm[sg][6][lane] = d_sp.s6; sp_slm[sg][7][lane] = d_sp.s7;
            barrier(CLK_LOCAL_MEM_FENCE);

            const float raw_dot =
                (sp_slm[0][sg][lane] + sp_slm[1][sg][lane] + sp_slm[2][sg][lane] + sp_slm[3][sg][lane]) +
                (sp_slm[4][sg][lane] + sp_slm[5][sg][lane] + sp_slm[6][sg][lane] + sp_slm[7][sg][lane]);
            const float score = fma(raw_dot, (float)ks_slm[lane], q_dot_mu);
            const float blk_max = sub_group_reduce_max(score);
            const float m_tmp = fmax(fmax(m, m_prune), blk_max);
            const bool need = (score > m_tmp - 16.0f);
            const uint my_mask = sub_group_reduce_add(need ? (1u << lane) : 0u);
            if (lane == 0) v_mask_sg[sg] = my_mask;
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint any_mask = v_mask_sg[0] | v_mask_sg[1] | v_mask_sg[2] | v_mask_sg[3] |
                                  v_mask_sg[4] | v_mask_sg[5] | v_mask_sg[6] | v_mask_sg[7];
            if (any_mask != 0u) {
                // Vectorized online softmax (0 token loops!) + fold vs[lane] into p_mat!
                const float nm = (my_mask != 0u) ? fmax(m, blk_max) : m;
                const float alpha = (my_mask != 0u && m != -INFINITY) ? native_exp(m - nm) : 1.0f;
                const float p_raw = need ? native_exp(score - nm) : 0.0f;
                const float blk_p_sum = sub_group_reduce_add(p_raw);
                if (my_mask != 0u) {
                    sum = sum * alpha + blk_p_sum;
                    m = nm;
                }
                if (lane == 0) {
                    alpha_slm[sg] = alpha;
                    psum_slm[sg] = blk_p_sum;
                }
                p_slm[lane][sg] = as_short((half)(p_raw * (float)vs_slm[lane]));

                // Block-factored raw V decode into transposed vt_slm (0 v_mean_u per token, 0 FP32 ALU, 0 d16u32 stores!)
                const bool has_a = ((any_mask >> (sg * 2)) & 1u) != 0u;
                const bool has_b = ((any_mask >> (sg * 2 + 1)) & 1u) != 0u;
                if (bits_v == 4) {
                    cptc_decode_raw_pair_to_vt_b4(
                        vc_base + (ulong)(sr_base + sg * 2) * 128,
                        vc_base + (ulong)(sr_base + sg * 2 + 1) * 128,
                        has_a, has_b, lane, sg, cb_slm, kv_slm);
                } else {
                    cptc_decode_raw_pair_to_vt_b2(
                        vc_base + (ulong)(sr_base + sg * 2) * 64,
                        vc_base + (ulong)(sr_base + sg * 2 + 1) * 64,
                        has_a, has_b, lane, sg, cb_slm, kv_slm);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                // Rescale o0, o1 + add once-per-16-tokens BMS V-mean + 2 XMX DPAS for P*V!
                global const uchar* vmu = vmu_base + (ulong)blk * 128;
                const float vmf = (float)vms_base[blk];
                const float v_mu0 = vmf * (float)((int)((vmu[d_a0 >> 1] >> ((d_a0 & 1) << 2)) & 0x0Fu) - 8);
                const float v_mu1 = vmf * (float)((int)((vmu[d_a1 >> 1] >> ((d_a1 & 1) << 2)) & 0x0Fu) - 8);
                o0.s0 = fma(o0.s0, alpha_slm[0], psum_slm[0] * v_mu0); o1.s0 = fma(o1.s0, alpha_slm[0], psum_slm[0] * v_mu1);
                o0.s1 = fma(o0.s1, alpha_slm[1], psum_slm[1] * v_mu0); o1.s1 = fma(o1.s1, alpha_slm[1], psum_slm[1] * v_mu1);
                o0.s2 = fma(o0.s2, alpha_slm[2], psum_slm[2] * v_mu0); o1.s2 = fma(o1.s2, alpha_slm[2], psum_slm[2] * v_mu1);
                o0.s3 = fma(o0.s3, alpha_slm[3], psum_slm[3] * v_mu0); o1.s3 = fma(o1.s3, alpha_slm[3], psum_slm[3] * v_mu1);
                o0.s4 = fma(o0.s4, alpha_slm[4], psum_slm[4] * v_mu0); o1.s4 = fma(o1.s4, alpha_slm[4], psum_slm[4] * v_mu1);
                o0.s5 = fma(o0.s5, alpha_slm[5], psum_slm[5] * v_mu0); o1.s5 = fma(o1.s5, alpha_slm[5], psum_slm[5] * v_mu1);
                o0.s6 = fma(o0.s6, alpha_slm[6], psum_slm[6] * v_mu0); o1.s6 = fma(o1.s6, alpha_slm[6], psum_slm[6] * v_mu1);
                o0.s7 = fma(o0.s7, alpha_slm[7], psum_slm[7] * v_mu0); o1.s7 = fma(o1.s7, alpha_slm[7], psum_slm[7] * v_mu1);

                const short8 p_mat = *((__local const short8*)(&p_slm[lane][0]));
                const int8 bv0 = *((__local const int8*)(&kv_slm[d_a0 * 18]));
                const int8 bv1 = *((__local const int8*)(&kv_slm[d_a1 * 18]));
                o0 = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, bv0, o0);
                o1 = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, bv1, o1);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }

    // 3. Dense FP16 Recent Window: [max(r_start, sealed_end), min(r_end, total_rows))
    const int s3_a = max(r_start, sealed_end);
    const int s3_b = min(r_end, total_rows);
    if (s3_a < s3_b) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = s3_a; r0 < s3_b; r0 += 16) {
            const int r_cnt = min(16, s3_b - r0);
            if (sg < r_cnt) {
                const ulong off0 = (ulong)((r0 + sg - 128) & 255) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg * 272 + d0]))[0] = ((global const uint4*)(rk + off0))[0];
                ((__local uint4*)(&kv_slm[sg * 272 + d0 + 8]))[0] = ((global const uint4*)(rk + off0 + 8))[0];
            }
            if (sg + 8 < r_cnt) {
                const ulong off1 = (ulong)((r0 + sg + 8 - 128) & 255) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[(sg + 8) * 272 + d0]))[0] = ((global const uint4*)(rk + off1))[0];
                ((__local uint4*)(&kv_slm[(sg + 8) * 272 + d0 + 8]))[0] = ((global const uint4*)(rk + off1 + 8))[0];
            }
            XE2_DENSE_QK(r_cnt)
            {
                const int t_a = sg * 2;
                const int t_b = sg * 2 + 1;
                const ulong off_a = (ulong)((r0 + t_a - 128) & 255) * 256 + (ulong)d0;
                const ulong off_b = (ulong)((r0 + t_b - 128) & 255) * 256 + (ulong)d0;
                const half8 va0 = (t_a < r_cnt) ? as_half8(((global const uint4*)(rv + off_a))[0]) : (half8)(0.0h);
                const half8 va1 = (t_a < r_cnt) ? as_half8(((global const uint4*)(rv + off_a + 8))[0]) : (half8)(0.0h);
                const half8 vb0 = (t_b < r_cnt) ? as_half8(((global const uint4*)(rv + off_b))[0]) : (half8)(0.0h);
                const half8 vb1 = (t_b < r_cnt) ? as_half8(((global const uint4*)(rv + off_b + 8))[0]) : (half8)(0.0h);
                __local uint* vt_u = (__local uint*)kv_slm;
                vt_u[(d0 +  0) * 9 + sg] = as_uint((half2)(va0.s0, vb0.s0));
                vt_u[(d0 +  1) * 9 + sg] = as_uint((half2)(va0.s1, vb0.s1));
                vt_u[(d0 +  2) * 9 + sg] = as_uint((half2)(va0.s2, vb0.s2));
                vt_u[(d0 +  3) * 9 + sg] = as_uint((half2)(va0.s3, vb0.s3));
                vt_u[(d0 +  4) * 9 + sg] = as_uint((half2)(va0.s4, vb0.s4));
                vt_u[(d0 +  5) * 9 + sg] = as_uint((half2)(va0.s5, vb0.s5));
                vt_u[(d0 +  6) * 9 + sg] = as_uint((half2)(va0.s6, vb0.s6));
                vt_u[(d0 +  7) * 9 + sg] = as_uint((half2)(va0.s7, vb0.s7));
                vt_u[(d0 +  8) * 9 + sg] = as_uint((half2)(va1.s0, vb1.s0));
                vt_u[(d0 +  9) * 9 + sg] = as_uint((half2)(va1.s1, vb1.s1));
                vt_u[(d0 + 10) * 9 + sg] = as_uint((half2)(va1.s2, vb1.s2));
                vt_u[(d0 + 11) * 9 + sg] = as_uint((half2)(va1.s3, vb1.s3));
                vt_u[(d0 + 12) * 9 + sg] = as_uint((half2)(va1.s4, vb1.s4));
                vt_u[(d0 + 13) * 9 + sg] = as_uint((half2)(va1.s5, vb1.s5));
                vt_u[(d0 + 14) * 9 + sg] = as_uint((half2)(va1.s6, vb1.s6));
                vt_u[(d0 + 15) * 9 + sg] = as_uint((half2)(va1.s7, vb1.s7));
            }
            XE2_DENSE_PV()
        }
    }
    #undef XE2_DENSE_QK
    #undef XE2_DENSE_PV

    if (lane == 0) {
        terms_peak[sp * H + h] = m;
        terms_mass[sp * H + h] = sum;
        sum_slm[sg] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const ulong base_h0 = (ulong)(sp * H + kv * 8) * 256;
    if (sum_slm[0] > 0.0f) { terms_out[base_h0 + 0 * 256 + d_a0] = o0.s0; terms_out[base_h0 + 0 * 256 + d_a1] = o1.s0; }
    if (sum_slm[1] > 0.0f) { terms_out[base_h0 + 1 * 256 + d_a0] = o0.s1; terms_out[base_h0 + 1 * 256 + d_a1] = o1.s1; }
    if (sum_slm[2] > 0.0f) { terms_out[base_h0 + 2 * 256 + d_a0] = o0.s2; terms_out[base_h0 + 2 * 256 + d_a1] = o1.s2; }
    if (sum_slm[3] > 0.0f) { terms_out[base_h0 + 3 * 256 + d_a0] = o0.s3; terms_out[base_h0 + 3 * 256 + d_a1] = o1.s3; }
    if (sum_slm[4] > 0.0f) { terms_out[base_h0 + 4 * 256 + d_a0] = o0.s4; terms_out[base_h0 + 4 * 256 + d_a1] = o1.s4; }
    if (sum_slm[5] > 0.0f) { terms_out[base_h0 + 5 * 256 + d_a0] = o0.s5; terms_out[base_h0 + 5 * 256 + d_a1] = o1.s5; }
    if (sum_slm[6] > 0.0f) { terms_out[base_h0 + 6 * 256 + d_a0] = o0.s6; terms_out[base_h0 + 6 * 256 + d_a1] = o1.s6; }
    if (sum_slm[7] > 0.0f) { terms_out[base_h0 + 7 * 256 + d_a0] = o0.s7; terms_out[base_h0 + 7 * 256 + d_a1] = o1.s7; }
#else
    __local uint cb_slm_u[1024];
    __local half cb_slm[1024];
    __local half kv_slm[16][272];
    __local half ks_slm[16];
    __local uint v_mask_sg[8];

    const int lid = (int)get_local_id(0);
    const int kv = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int h = kv * 8 + sg;
    const int H = 16;
    const int total_rows = pos + 1;
    const int r_start = sealkv_split_boundary(total_rows, sealed_end, sp, split_k);
    const int r_end = sealkv_split_boundary(total_rows, sealed_end, sp + 1, split_k);

    if (r_start >= r_end) {
        if (lane == 0) {
            terms_peak[sp * H + h] = -INFINITY;
            terms_mass[sp * H + h] = 0.0f;
        }
        return;
    }

    const int s2_a = max(r_start, 128);
    const int s2_b = min(r_end, sealed_end);
    if (s2_a < s2_b) {
        for (int i = lid; i < 1024; i += 128) {
            const half ch = (half)codebook[i];
            cb_slm_u[i] = (uint)(ushort)as_short(ch);
            cb_slm[i] = ch;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int d0 = lane * 16;
    const float8 q0 = vload8(0, q + h * 256 + d0) * 0.0625f;
    const float8 q1 = vload8(0, q + h * 256 + d0 + 8) * 0.0625f;
    const half8 qh0 = convert_half8(q0);
    const half8 qh1 = convert_half8(q1);

    float8 ac0 = (float8)(0.0f), ac1 = (float8)(0.0f);
    float m = -INFINITY, sum = 0.0f;

    const int sink_lim = min(128, total_rows);
    const int s1_a = r_start;
    const int s1_b = min(r_end, sink_lim);
    if (s1_a < s1_b) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = s1_a; r0 < s1_b; r0 += 8) {
            const int r_cnt = min(8, s1_b - r0);
            if (sg < r_cnt) {
                const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg][d0]))[0] = ((global const uint4*)(sk + off))[0];
                ((__local uint4*)(&kv_slm[sg][d0 + 8]))[0] = ((global const uint4*)(sk + off + 8))[0];
                ((__local uint4*)(&kv_slm[sg + 8][d0]))[0] = ((global const uint4*)(sv + off))[0];
                ((__local uint4*)(&kv_slm[sg + 8][d0 + 8]))[0] = ((global const uint4*)(sv + off + 8))[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < r_cnt; ++ti) {
                const float8 k0 = convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0]))[0]));
                const float8 k1 = convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0 + 8]))[0]));
                const float8 p = fma(k0, q0, k1 * q1);
                const float score = sub_group_reduce_add((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7));
                if (score > m) {
                    const float c = (m == -INFINITY) ? 0.0f : native_exp(m - score);
                    sum = sum * c + 1.0f; m = score;
                    ac0 = fma(ac0, c, convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0]))[0])));
                    ac1 = fma(ac1, c, convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0 + 8]))[0])));
                } else if (score > m - 16.0f) {
                    const float w = native_exp(score - m);
                    sum += w;
                    ac0 = fma(convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0]))[0])), w, ac0);
                    ac1 = fma(convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0 + 8]))[0])), w, ac1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (s2_a < s2_b) {
        float m_prune = m;
        if (s1_a >= s1_b && total_rows >= 384) {
            global const half* sk = sink_k + (ulong)kv * 128 * 256;
            global const half* rk = ring_k + (ulong)kv * 256 * 256;
            if (sg < 4) {
                const ulong off = (ulong)sg * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg][d0]))[0] = ((global const uint4*)(sk + off))[0];
                ((__local uint4*)(&kv_slm[sg][d0 + 8]))[0] = ((global const uint4*)(sk + off + 8))[0];
            } else {
                const int r_rec = pos - 3 + (sg - 4);
                const ulong off = (ulong)((r_rec - 128) & 255) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg][d0]))[0] = ((global const uint4*)(rk + off))[0];
                ((__local uint4*)(&kv_slm[sg][d0 + 8]))[0] = ((global const uint4*)(rk + off + 8))[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < 8; ++ti) {
                const float8 k0 = convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0]))[0]));
                const float8 k1 = convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0 + 8]))[0]));
                const float8 p = fma(k0, q0, k1 * q1);
                m_prune = fmax(m_prune, sub_group_reduce_add((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        for (int r0 = s2_a; r0 < s2_b; r0 += 16) {
            const int sr_base = r0 - 128;
            const int blk = sr_base >> 4;
            if (bits_k == 4) {
                cptc_decode_raw_to_slm_b4(kc_base + (ulong)(sr_base + sg) * 128, lane, cb_slm_u, kv_slm[sg]);
                cptc_decode_raw_to_slm_b4(kc_base + (ulong)(sr_base + sg + 8) * 128, lane, cb_slm_u, kv_slm[sg + 8]);
            } else {
                cptc_decode_raw_to_slm_b2(kc_base + (ulong)(sr_base + sg) * 64, lane, cb_slm_u, kv_slm[sg]);
                cptc_decode_raw_to_slm_b2(kc_base + (ulong)(sr_base + sg + 8) * 64, lane, cb_slm_u, kv_slm[sg + 8]);
            }
            if (sg == 0) ks_slm[lane] = ks_base[sr_base + lane];

            const uint2 kpk = ((global const uint2*)(kmu_base + (ulong)blk * 128))[lane];
            const float kmf = (float)kms_base[blk];
            const float8 mu0 = (float8)(
                (float)((int)((kpk.x >>  0) & 0x0Fu) - 8), (float)((int)((kpk.x >>  4) & 0x0Fu) - 8),
                (float)((int)((kpk.x >>  8) & 0x0Fu) - 8), (float)((int)((kpk.x >> 12) & 0x0Fu) - 8),
                (float)((int)((kpk.x >> 16) & 0x0Fu) - 8), (float)((int)((kpk.x >> 20) & 0x0Fu) - 8),
                (float)((int)((kpk.x >> 24) & 0x0Fu) - 8), (float)((int)((kpk.x >> 28) & 0x0Fu) - 8));
            const float8 mu1 = (float8)(
                (float)((int)((kpk.y >>  0) & 0x0Fu) - 8), (float)((int)((kpk.y >>  4) & 0x0Fu) - 8),
                (float)((int)((kpk.y >>  8) & 0x0Fu) - 8), (float)((int)((kpk.y >> 12) & 0x0Fu) - 8),
                (float)((int)((kpk.y >> 16) & 0x0Fu) - 8), (float)((int)((kpk.y >> 20) & 0x0Fu) - 8),
                (float)((int)((kpk.y >> 24) & 0x0Fu) - 8), (float)((int)((kpk.y >> 28) & 0x0Fu) - 8));
            const float8 mp = fma(mu0, q0, mu1 * q1);
            const float q_dot_mu = kmf * sub_group_reduce_add((mp.s0 + mp.s1 + mp.s2 + mp.s3) + (mp.s4 + mp.s5 + mp.s6 + mp.s7));
            barrier(CLK_LOCAL_MEM_FENCE);

            float score_lane = -INFINITY;
            float m_tmp = fmax(m, m_prune);
            uint my_mask = 0u;
            for (int ti = 0; ti < 16; ++ti) {
                const half8 k0 = as_half8(((__local const uint4*)(&kv_slm[ti][d0]))[0]);
                const half8 k1 = as_half8(((__local const uint4*)(&kv_slm[ti][d0 + 8]))[0]);
                const float8 p = convert_float8(fma(k0, qh0, k1 * qh1));
                const float sc = fma(sub_group_reduce_add((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)), (float)ks_slm[ti], q_dot_mu);
                if (lane == ti) score_lane = sc;
                if (sc > m_tmp - 16.0f) {
                    if (sc > m_tmp) m_tmp = sc;
                    my_mask |= (1u << ti);
                }
            }
            if (lane == 0) v_mask_sg[sg] = my_mask;
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint any_mask = v_mask_sg[0] | v_mask_sg[1] | v_mask_sg[2] | v_mask_sg[3] |
                                  v_mask_sg[4] | v_mask_sg[5] | v_mask_sg[6] | v_mask_sg[7];
            if (any_mask != 0u) {
                global const uchar* vmu = vmu_base + (ulong)blk * 128;
                const float vmf = (float)vms_base[blk];
                if ((any_mask >> sg) & 1u) {
                    const int sr = sr_base + sg;
                    if (bits_v == 4) cptc_decode_row_to_slm_b4(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu, vmf, lane, cb_slm, kv_slm[sg]);
                    else cptc_decode_row_to_slm_b2(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu, vmf, lane, cb_slm, kv_slm[sg]);
                }
                if ((any_mask >> (sg + 8)) & 1u) {
                    const int sr = sr_base + sg + 8;
                    if (bits_v == 4) cptc_decode_row_to_slm_b4(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu, vmf, lane, cb_slm, kv_slm[sg + 8]);
                    else cptc_decode_row_to_slm_b2(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu, vmf, lane, cb_slm, kv_slm[sg + 8]);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                uint mm = my_mask;
                while (mm != 0u) {
                    const int ti = ctz(mm);
                    mm &= mm - 1u;
                    const float s_ti = intel_sub_group_shuffle(score_lane, ti);
                    const float thr = fmax(m, m_prune) - 16.0f;
                    if (s_ti > m && s_ti > thr) {
                        const float c = (m == -INFINITY) ? 0.0f : native_exp(m - s_ti);
                        sum = sum * c + 1.0f; m = s_ti;
                        ac0 = fma(ac0, c, convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0]))[0])));
                        ac1 = fma(ac1, c, convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0 + 8]))[0])));
                    } else if (s_ti > thr) {
                        const float w = native_exp(s_ti - m);
                        sum += w;
                        ac0 = fma(convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0]))[0])), w, ac0);
                        ac1 = fma(convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0 + 8]))[0])), w, ac1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }

    const int s3_a = max(r_start, sealed_end);
    const int s3_b = min(r_end, total_rows);
    if (s3_a < s3_b) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = s3_a; r0 < s3_b; r0 += 8) {
            const int r_cnt = min(8, s3_b - r0);
            if (sg < r_cnt) {
                const ulong slot = (ulong)((r0 + sg - 128) & 255);
                const ulong off = slot * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg][d0]))[0] = ((global const uint4*)(rk + off))[0];
                ((__local uint4*)(&kv_slm[sg][d0 + 8]))[0] = ((global const uint4*)(rk + off + 8))[0];
                ((__local uint4*)(&kv_slm[sg + 8][d0]))[0] = ((global const uint4*)(rv + off))[0];
                ((__local uint4*)(&kv_slm[sg + 8][d0 + 8]))[0] = ((global const uint4*)(rv + off + 8))[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int ti = 0; ti < r_cnt; ++ti) {
                const float8 k0 = convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0]))[0]));
                const float8 k1 = convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti][d0 + 8]))[0]));
                const float8 p = fma(k0, q0, k1 * q1);
                const float score = sub_group_reduce_add((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7));
                if (score > m) {
                    const float c = (m == -INFINITY) ? 0.0f : native_exp(m - score);
                    sum = sum * c + 1.0f; m = score;
                    ac0 = fma(ac0, c, convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0]))[0])));
                    ac1 = fma(ac1, c, convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0 + 8]))[0])));
                } else if (score > m - 16.0f) {
                    const float w = native_exp(score - m);
                    sum += w;
                    ac0 = fma(convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0]))[0])), w, ac0);
                    ac1 = fma(convert_float8(as_half8(((__local const uint4*)(&kv_slm[ti + 8][d0 + 8]))[0])), w, ac1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (sum > 0.0f) {
        global float* dst = terms_out + (ulong)(sp * H + h) * 256 + d0;
        vstore8(ac0, 0, dst);
        vstore8(ac1, 0, dst + 8);
    }
    if (lane == 0) {
        terms_peak[sp * H + h] = m;
        terms_mass[sp * H + h] = sum;
    }
#endif
}

// Merge Split-K LSE terms + Inverse RHT + Sigmoid Gate + fused ActQ8_32 quantization
SG16 kernel void sealkv_lse_merge_gate_sg16(
    global const float* terms_out,
    global const float* terms_peak,
    global const float* terms_mass,
    int n_terms,
    global const float* rht_signs,
    global const float* gate,
    global float* out,
    global ActQ8_32* xq)
{
    __local float y_slm[256];
    const int h = (int)get_group_id(0);
    const int H = (int)get_num_groups(0);
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;

    float best = -INFINITY;
    for (int t = 0; t < n_terms; ++t) best = fmax(best, terms_peak[t * H + h]);
    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float mass = 0.0f;
    for (int t = 0; t < n_terms; ++t) {
        const float mt = terms_mass[t * H + h];
        if (mt <= 0.0f) continue;
        const float dp = terms_peak[t * H + h] - best;
        if (dp < -20.0f) continue;
        const float w = native_exp(dp);
        mass += mt * w;
        global const float* src = terms_out + (ulong)(t * H + h) * 256 + d0;
        for (int j = 0; j < 16; ++j) acc[j] = fma(src[j], w, acc[j]);
    }
    const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
    for (int j = 0; j < 16; ++j) acc[j] *= inv;

    fwht256_sg16(acc, lane);
    for (int j = 0; j < 16; ++j) {
        const int d = d0 + j;
        const float v = (acc[j] * rht_signs[d]) / (1.0f + exp(-gate[h * 256 + d]));
        out[h * 256 + d] = v;
        y_slm[d] = v;
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = 0; b < 8; ++b) {
        const float v0 = y_slm[b * 32 + lane];
        const float v1 = y_slm[b * 32 + lane + 16];
        const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float d = amax * (1.0f / 127.0f);
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(v0 * qinv), -127, 127);
        const int q1 = clamp((int)rint(v1 * qinv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);
        const int base = (lane & 3) * 4;
        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        global ActQ8_32* dst = xq + h * 8 + b;
        if (lane < 4) {
            dst->q[lane] = pack4_s8(a0, a1, a2, a3);
            dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
        }
    if (lane == 0) {
        dst->d = d;
        dst->s = d * (float)qsum;
    }
    }
}

// Batched Merge Split-K LSE terms + Inverse RHT + Sigmoid Gate + fused ActQ8_32 quantization
// Grid: (16 query heads, T verify tokens), local_size = 16
SG16 kernel void sealkv_lse_merge_gate_batched_sg16(
    global const float* terms_out,
    global const float* terms_peak,
    global const float* terms_mass,
    int n_terms,
    global const float* rht_signs,
    global const float* gate,
    global float* out,
    global ActQ8_32* xq)
{
    __local float y_slm[256];
    const int h = (int)get_group_id(0);
    const int H = (int)get_num_groups(0);
    const int m_idx = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    const int base_t = m_idx * n_terms;

    float best = -INFINITY;
    for (int t = 0; t < n_terms; ++t) best = fmax(best, terms_peak[(base_t + t) * H + h]);
    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float mass = 0.0f;
    for (int t = 0; t < n_terms; ++t) {
        const float mt = terms_mass[(base_t + t) * H + h];
        if (mt <= 0.0f) continue;
        const float dp = terms_peak[(base_t + t) * H + h] - best;
        if (dp < -20.0f) continue;
        const float w = native_exp(dp);
        mass += mt * w;
        global const float* src = terms_out + (ulong)((base_t + t) * H + h) * 256 + d0;
        for (int j = 0; j < 16; ++j) acc[j] = fma(src[j], w, acc[j]);
    }
    const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
    for (int j = 0; j < 16; ++j) acc[j] *= inv;

    fwht256_sg16(acc, lane);
    const ulong tok_h = (ulong)m_idx * (ulong)H + (ulong)h;
    for (int j = 0; j < 16; ++j) {
        const int d = d0 + j;
        const float v = (acc[j] * rht_signs[d]) / (1.0f + exp(-gate[tok_h * 256 + d]));
        out[tok_h * 256 + d] = v;
        y_slm[d] = v;
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = 0; b < 8; ++b) {
        const float v0 = y_slm[b * 32 + lane];
        const float v1 = y_slm[b * 32 + lane + 16];
        const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float d = amax * (1.0f / 127.0f);
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(v0 * qinv), -127, 127);
        const int q1 = clamp((int)rint(v1 * qinv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);
        const int base = (lane & 3) * 4;
        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        global ActQ8_32* dst = xq + tok_h * 8 + b;
        if (lane < 4) {
            dst->q[lane] = pack4_s8(a0, a1, a2, a3);
            dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0) {
            dst->d = d;
            dst->s = d * (float)qsum;
        }
    }
}

// Helper: quantize 16 floats (one lane's slice of a 256-dim row) to 4x dp4a INT8 words with 32-dim pair scale
inline void quant_k16_to_dp4a(const float kv[16], int lane, __local int* dst_row64, __local float* dst_kd8) {
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) amax = fmax(amax, fabs(kv[j]));
    const float ap = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
    if ((lane & 1) == 0) dst_kd8[lane >> 1] = ap * (1.0f / 127.0f);
    const float inv = (ap > 0.0f) ? (127.0f / ap) : 0.0f;
    const int off4 = lane * 4;
    for (int p = 0; p < 4; ++p) {
        dst_row64[off4 + p] = pack4_s8(
            clamp((int)rint(kv[p * 4 + 0] * inv), -127, 127),
            clamp((int)rint(kv[p * 4 + 1] * inv), -127, 127),
            clamp((int)rint(kv[p * 4 + 2] * inv), -127, 127),
            clamp((int)rint(kv[p * 4 + 3] * inv), -127, 127)
        );
    }
}

inline void cptc_decode_k_to_dp4a_b4(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local int* dst_row64, __local float* dst_kd8)
{
    const uint2 lo2 = ((global const uint2*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    float kv[16];
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        kv[j] = fma((float)cb[(uint)((s0 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        kv[8 + j] = fma((float)cb[(uint)((s1 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    quant_k16_to_dp4a(kv, lane, dst_row64, dst_kd8);
}

inline void cptc_decode_k_to_dp4a_b2(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local int* dst_row64, __local float* dst_kd8)
{
    const uint lo = ((global const uint*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
    const ulong s = ((ulong)hi << 32) | (ulong)lo;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    float kv[16];
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        kv[j] = fma((float)cb[(uint)((s >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        kv[8 + j] = fma((float)cb[(uint)((s >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
    quant_k16_to_dp4a(kv, lane, dst_row64, dst_kd8);
}

inline void cptc_decode_row_to_vt_slm_b4(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half vt_slm[256][16], int sg_row)
{
    const uint2 lo2 = ((global const uint2*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + j][sg_row] = (half)fma((float)cb[(uint)((s0 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 8 + j][sg_row] = (half)fma((float)cb[(uint)((s1 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
}

inline void cptc_decode_row_to_vt_slm_b2(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half vt_slm[256][16], int sg_row)
{
    const uint lo = ((global const uint*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
    const ulong s = ((ulong)hi << 32) | (ulong)lo;
    const uint2 pk = ((global const uint2*)mean128)[lane];
    const int d0 = lane * 16;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + j][sg_row] = (half)fma((float)cb[(uint)((s >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 8 + j][sg_row] = (half)fma((float)cb[(uint)((s >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
}

#ifndef KESTREL_ARCH_ACM

// ============================================================================
// Xe2 Tiled L2-Resident FP16 Pre-Decode FlashAttention (100% Lossless SealKV!)
// Decodes 2048 sealed CPTC K+V rows ONCE into a 4 MiB L2-resident FP16 tile
// (64x fewer CPTC decodes per 1024-token chunk!), then runs pure-FP16 XMX
// FlashAttention with zero CPTC overhead and zero GRF256 register spill!
// ============================================================================

SG16 kernel void sealkv_decode_tile_f16_sg16(
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const float* codebook,
    int sr0_base, int tile_rows, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int tile_stride,
    global half* k_tile, global half* v_tile)
{
    __local half cb_slm[1024];
    __local float kmu_slm[256];
    __local float vmu_slm[256];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;   // 0..15 (row within 16-row BMS block)
    const int lane = lid & 15; // 0..15 (16 dims/lane = 256 dims)
    const int kv = (int)get_group_id(0);
    const int blk_local = (int)get_group_id(1);
    const int r_local = blk_local * 16 + sg;
    const int sr_blk = sr0_base + blk_local * 16;
    const int blk = sr_blk >> 4;
    const int d0 = lane * 16;

    for (int i = lid; i < 1024; i += 256) cb_slm[i] = (half)codebook[i];

    if (sg == 0) {
        global const uchar* kmu_base = k_mean_u + ((ulong)kv * (ulong)max_blocks + (ulong)blk) * 128;
        const float mf = (float)k_mean_s[(ulong)kv * (ulong)max_blocks + (ulong)blk];
        const uint2 pk = ((global const uint2*)kmu_base)[lane];
        kmu_slm[d0 +  0] = mf * (float)((int)((pk.x >>  0) & 0x0Fu) - 8);
        kmu_slm[d0 +  1] = mf * (float)((int)((pk.x >>  4) & 0x0Fu) - 8);
        kmu_slm[d0 +  2] = mf * (float)((int)((pk.x >>  8) & 0x0Fu) - 8);
        kmu_slm[d0 +  3] = mf * (float)((int)((pk.x >> 12) & 0x0Fu) - 8);
        kmu_slm[d0 +  4] = mf * (float)((int)((pk.x >> 16) & 0x0Fu) - 8);
        kmu_slm[d0 +  5] = mf * (float)((int)((pk.x >> 20) & 0x0Fu) - 8);
        kmu_slm[d0 +  6] = mf * (float)((int)((pk.x >> 24) & 0x0Fu) - 8);
        kmu_slm[d0 +  7] = mf * (float)((int)((pk.x >> 28) & 0x0Fu) - 8);
        kmu_slm[d0 +  8] = mf * (float)((int)((pk.y >>  0) & 0x0Fu) - 8);
        kmu_slm[d0 +  9] = mf * (float)((int)((pk.y >>  4) & 0x0Fu) - 8);
        kmu_slm[d0 + 10] = mf * (float)((int)((pk.y >>  8) & 0x0Fu) - 8);
        kmu_slm[d0 + 11] = mf * (float)((int)((pk.y >> 12) & 0x0Fu) - 8);
        kmu_slm[d0 + 12] = mf * (float)((int)((pk.y >> 16) & 0x0Fu) - 8);
        kmu_slm[d0 + 13] = mf * (float)((int)((pk.y >> 20) & 0x0Fu) - 8);
        kmu_slm[d0 + 14] = mf * (float)((int)((pk.y >> 24) & 0x0Fu) - 8);
        kmu_slm[d0 + 15] = mf * (float)((int)((pk.y >> 28) & 0x0Fu) - 8);
    } else if (sg == 1) {
        global const uchar* vmu_base = v_mean_u + ((ulong)kv * (ulong)max_blocks + (ulong)blk) * 128;
        const float mf = (float)v_mean_s[(ulong)kv * (ulong)max_blocks + (ulong)blk];
        const uint2 pk = ((global const uint2*)vmu_base)[lane];
        vmu_slm[d0 +  0] = mf * (float)((int)((pk.x >>  0) & 0x0Fu) - 8);
        vmu_slm[d0 +  1] = mf * (float)((int)((pk.x >>  4) & 0x0Fu) - 8);
        vmu_slm[d0 +  2] = mf * (float)((int)((pk.x >>  8) & 0x0Fu) - 8);
        vmu_slm[d0 +  3] = mf * (float)((int)((pk.x >> 12) & 0x0Fu) - 8);
        vmu_slm[d0 +  4] = mf * (float)((int)((pk.x >> 16) & 0x0Fu) - 8);
        vmu_slm[d0 +  5] = mf * (float)((int)((pk.x >> 20) & 0x0Fu) - 8);
        vmu_slm[d0 +  6] = mf * (float)((int)((pk.x >> 24) & 0x0Fu) - 8);
        vmu_slm[d0 +  7] = mf * (float)((int)((pk.x >> 28) & 0x0Fu) - 8);
        vmu_slm[d0 +  8] = mf * (float)((int)((pk.y >>  0) & 0x0Fu) - 8);
        vmu_slm[d0 +  9] = mf * (float)((int)((pk.y >>  4) & 0x0Fu) - 8);
        vmu_slm[d0 + 10] = mf * (float)((int)((pk.y >>  8) & 0x0Fu) - 8);
        vmu_slm[d0 + 11] = mf * (float)((int)((pk.y >> 12) & 0x0Fu) - 8);
        vmu_slm[d0 + 12] = mf * (float)((int)((pk.y >> 16) & 0x0Fu) - 8);
        vmu_slm[d0 + 13] = mf * (float)((int)((pk.y >> 20) & 0x0Fu) - 8);
        vmu_slm[d0 + 14] = mf * (float)((int)((pk.y >> 24) & 0x0Fu) - 8);
        vmu_slm[d0 + 15] = mf * (float)((int)((pk.y >> 28) & 0x0Fu) - 8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (r_local >= tile_rows) return;
    const int sr = sr_blk + sg;
    const ulong dst_off = ((ulong)kv * (ulong)tile_stride + (ulong)r_local) * 256 + (ulong)d0;

    // Decode K row -> k_tile
    {
        const float sc = (float)k_scales[(ulong)kv * (ulong)max_sealed_rows + (ulong)sr];
        half8 h0, h1;
        if (bits_k == 4) {
            global const uchar* row128 = k_codes + ((ulong)kv * (ulong)max_sealed_rows + (ulong)sr) * 128;
            const uint2 lo2 = ((global const uint2*)row128)[lane];
            const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
            const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
            const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
            h0 = (half8)(
                (half)fma((float)cb_slm[(uint)((s0 >>  0) & 0x3FFu)], sc, kmu_slm[d0 + 0]),
                (half)fma((float)cb_slm[(uint)((s0 >>  4) & 0x3FFu)], sc, kmu_slm[d0 + 1]),
                (half)fma((float)cb_slm[(uint)((s0 >>  8) & 0x3FFu)], sc, kmu_slm[d0 + 2]),
                (half)fma((float)cb_slm[(uint)((s0 >> 12) & 0x3FFu)], sc, kmu_slm[d0 + 3]),
                (half)fma((float)cb_slm[(uint)((s0 >> 16) & 0x3FFu)], sc, kmu_slm[d0 + 4]),
                (half)fma((float)cb_slm[(uint)((s0 >> 20) & 0x3FFu)], sc, kmu_slm[d0 + 5]),
                (half)fma((float)cb_slm[(uint)((s0 >> 24) & 0x3FFu)], sc, kmu_slm[d0 + 6]),
                (half)fma((float)cb_slm[(uint)((s0 >> 28) & 0x3FFu)], sc, kmu_slm[d0 + 7])
            );
            h1 = (half8)(
                (half)fma((float)cb_slm[(uint)((s1 >>  0) & 0x3FFu)], sc, kmu_slm[d0 +  8]),
                (half)fma((float)cb_slm[(uint)((s1 >>  4) & 0x3FFu)], sc, kmu_slm[d0 +  9]),
                (half)fma((float)cb_slm[(uint)((s1 >>  8) & 0x3FFu)], sc, kmu_slm[d0 + 10]),
                (half)fma((float)cb_slm[(uint)((s1 >> 12) & 0x3FFu)], sc, kmu_slm[d0 + 11]),
                (half)fma((float)cb_slm[(uint)((s1 >> 16) & 0x3FFu)], sc, kmu_slm[d0 + 12]),
                (half)fma((float)cb_slm[(uint)((s1 >> 20) & 0x3FFu)], sc, kmu_slm[d0 + 13]),
                (half)fma((float)cb_slm[(uint)((s1 >> 24) & 0x3FFu)], sc, kmu_slm[d0 + 14]),
                (half)fma((float)cb_slm[(uint)((s1 >> 28) & 0x3FFu)], sc, kmu_slm[d0 + 15])
            );
        } else {
            global const uchar* row64 = k_codes + ((ulong)kv * (ulong)max_sealed_rows + (ulong)sr) * 64;
            const uint lo = ((global const uint*)row64)[lane];
            const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
            const ulong s = ((ulong)hi << 32) | (ulong)lo;
            h0 = (half8)(
                (half)fma((float)cb_slm[(uint)((s >>  0) & 0x3FFu)], sc, kmu_slm[d0 + 0]),
                (half)fma((float)cb_slm[(uint)((s >>  2) & 0x3FFu)], sc, kmu_slm[d0 + 1]),
                (half)fma((float)cb_slm[(uint)((s >>  4) & 0x3FFu)], sc, kmu_slm[d0 + 2]),
                (half)fma((float)cb_slm[(uint)((s >>  6) & 0x3FFu)], sc, kmu_slm[d0 + 3]),
                (half)fma((float)cb_slm[(uint)((s >>  8) & 0x3FFu)], sc, kmu_slm[d0 + 4]),
                (half)fma((float)cb_slm[(uint)((s >> 10) & 0x3FFu)], sc, kmu_slm[d0 + 5]),
                (half)fma((float)cb_slm[(uint)((s >> 12) & 0x3FFu)], sc, kmu_slm[d0 + 6]),
                (half)fma((float)cb_slm[(uint)((s >> 14) & 0x3FFu)], sc, kmu_slm[d0 + 7])
            );
            h1 = (half8)(
                (half)fma((float)cb_slm[(uint)((s >> 16) & 0x3FFu)], sc, kmu_slm[d0 +  8]),
                (half)fma((float)cb_slm[(uint)((s >> 18) & 0x3FFu)], sc, kmu_slm[d0 +  9]),
                (half)fma((float)cb_slm[(uint)((s >> 20) & 0x3FFu)], sc, kmu_slm[d0 + 10]),
                (half)fma((float)cb_slm[(uint)((s >> 22) & 0x3FFu)], sc, kmu_slm[d0 + 11]),
                (half)fma((float)cb_slm[(uint)((s >> 24) & 0x3FFu)], sc, kmu_slm[d0 + 12]),
                (half)fma((float)cb_slm[(uint)((s >> 26) & 0x3FFu)], sc, kmu_slm[d0 + 13]),
                (half)fma((float)cb_slm[(uint)((s >> 28) & 0x3FFu)], sc, kmu_slm[d0 + 14]),
                (half)fma((float)cb_slm[(uint)((s >> 30) & 0x3FFu)], sc, kmu_slm[d0 + 15])
            );
        }
        vstore8(h0, 0, k_tile + dst_off);
        vstore8(h1, 0, k_tile + dst_off + 8);
    }

    // Decode V row -> v_tile
    {
        const float sc = (float)v_scales[(ulong)kv * (ulong)max_sealed_rows + (ulong)sr];
        half8 h0, h1;
        if (bits_v == 4) {
            global const uchar* row128 = v_codes + ((ulong)kv * (ulong)max_sealed_rows + (ulong)sr) * 128;
            const uint2 lo2 = ((global const uint2*)row128)[lane];
            const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 15);
            const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
            const ulong s1 = ((ulong)hi << 32) | (ulong)lo2.y;
            h0 = (half8)(
                (half)fma((float)cb_slm[(uint)((s0 >>  0) & 0x3FFu)], sc, vmu_slm[d0 + 0]),
                (half)fma((float)cb_slm[(uint)((s0 >>  4) & 0x3FFu)], sc, vmu_slm[d0 + 1]),
                (half)fma((float)cb_slm[(uint)((s0 >>  8) & 0x3FFu)], sc, vmu_slm[d0 + 2]),
                (half)fma((float)cb_slm[(uint)((s0 >> 12) & 0x3FFu)], sc, vmu_slm[d0 + 3]),
                (half)fma((float)cb_slm[(uint)((s0 >> 16) & 0x3FFu)], sc, vmu_slm[d0 + 4]),
                (half)fma((float)cb_slm[(uint)((s0 >> 20) & 0x3FFu)], sc, vmu_slm[d0 + 5]),
                (half)fma((float)cb_slm[(uint)((s0 >> 24) & 0x3FFu)], sc, vmu_slm[d0 + 6]),
                (half)fma((float)cb_slm[(uint)((s0 >> 28) & 0x3FFu)], sc, vmu_slm[d0 + 7])
            );
            h1 = (half8)(
                (half)fma((float)cb_slm[(uint)((s1 >>  0) & 0x3FFu)], sc, vmu_slm[d0 +  8]),
                (half)fma((float)cb_slm[(uint)((s1 >>  4) & 0x3FFu)], sc, vmu_slm[d0 +  9]),
                (half)fma((float)cb_slm[(uint)((s1 >>  8) & 0x3FFu)], sc, vmu_slm[d0 + 10]),
                (half)fma((float)cb_slm[(uint)((s1 >> 12) & 0x3FFu)], sc, vmu_slm[d0 + 11]),
                (half)fma((float)cb_slm[(uint)((s1 >> 16) & 0x3FFu)], sc, vmu_slm[d0 + 12]),
                (half)fma((float)cb_slm[(uint)((s1 >> 20) & 0x3FFu)], sc, vmu_slm[d0 + 13]),
                (half)fma((float)cb_slm[(uint)((s1 >> 24) & 0x3FFu)], sc, vmu_slm[d0 + 14]),
                (half)fma((float)cb_slm[(uint)((s1 >> 28) & 0x3FFu)], sc, vmu_slm[d0 + 15])
            );
        } else {
            global const uchar* row64 = v_codes + ((ulong)kv * (ulong)max_sealed_rows + (ulong)sr) * 64;
            const uint lo = ((global const uint*)row64)[lane];
            const uint hi = intel_sub_group_shuffle(lo, (lane + 1) & 15);
            const ulong s = ((ulong)hi << 32) | (ulong)lo;
            h0 = (half8)(
                (half)fma((float)cb_slm[(uint)((s >>  0) & 0x3FFu)], sc, vmu_slm[d0 + 0]),
                (half)fma((float)cb_slm[(uint)((s >>  2) & 0x3FFu)], sc, vmu_slm[d0 + 1]),
                (half)fma((float)cb_slm[(uint)((s >>  4) & 0x3FFu)], sc, vmu_slm[d0 + 2]),
                (half)fma((float)cb_slm[(uint)((s >>  6) & 0x3FFu)], sc, vmu_slm[d0 + 3]),
                (half)fma((float)cb_slm[(uint)((s >>  8) & 0x3FFu)], sc, vmu_slm[d0 + 4]),
                (half)fma((float)cb_slm[(uint)((s >> 10) & 0x3FFu)], sc, vmu_slm[d0 + 5]),
                (half)fma((float)cb_slm[(uint)((s >> 12) & 0x3FFu)], sc, vmu_slm[d0 + 6]),
                (half)fma((float)cb_slm[(uint)((s >> 14) & 0x3FFu)], sc, vmu_slm[d0 + 7])
            );
            h1 = (half8)(
                (half)fma((float)cb_slm[(uint)((s >> 16) & 0x3FFu)], sc, vmu_slm[d0 +  8]),
                (half)fma((float)cb_slm[(uint)((s >> 18) & 0x3FFu)], sc, vmu_slm[d0 +  9]),
                (half)fma((float)cb_slm[(uint)((s >> 20) & 0x3FFu)], sc, vmu_slm[d0 + 10]),
                (half)fma((float)cb_slm[(uint)((s >> 22) & 0x3FFu)], sc, vmu_slm[d0 + 11]),
                (half)fma((float)cb_slm[(uint)((s >> 24) & 0x3FFu)], sc, vmu_slm[d0 + 12]),
                (half)fma((float)cb_slm[(uint)((s >> 26) & 0x3FFu)], sc, vmu_slm[d0 + 13]),
                (half)fma((float)cb_slm[(uint)((s >> 28) & 0x3FFu)], sc, vmu_slm[d0 + 14]),
                (half)fma((float)cb_slm[(uint)((s >> 30) & 0x3FFu)], sc, vmu_slm[d0 + 15])
            );
        }
        vstore8(h0, 0, v_tile + dst_off);
        vstore8(h1, 0, v_tile + dst_off + 8);
    }
}

SG16 kernel void sealkv_prefill_f16_tile_sg16(
    global const half* k_tile, global const half* v_tile,
    global const float* q,
    int tile_rows, int tile_stride, int T, int is_first,
    global float* out_acc, global float* lse_mx, global float* lse_sm)
{
    __local short8 q_slm[16][256];
    __local half k_slm[16][272];
    __local half vt_slm[4608];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int qh = sg >> 1;
    const int qt = sg & 1;
    const int kv = (int)get_group_id(0);
    const int t0 = (int)get_group_id(1) * 16;
    if (t0 >= T) return;
    const int t_sg = t0 + (qt << 3);
    const int nt_sg = (t_sg < T) ? min(8, T - t_sg) : 0;
    const int h = kv * 8 + qh;
    const int d0 = lane * 16;

    for (int kb = 0; kb < 16; ++kb) {
        const int d_idx = (kb << 4) + lane;
        short8 qv = (short8)(0);
        if (0 < nt_sg) qv.s0 = as_short((half)(q[((ulong)(t_sg + 0) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (1 < nt_sg) qv.s1 = as_short((half)(q[((ulong)(t_sg + 1) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (2 < nt_sg) qv.s2 = as_short((half)(q[((ulong)(t_sg + 2) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (3 < nt_sg) qv.s3 = as_short((half)(q[((ulong)(t_sg + 3) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (4 < nt_sg) qv.s4 = as_short((half)(q[((ulong)(t_sg + 4) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (5 < nt_sg) qv.s5 = as_short((half)(q[((ulong)(t_sg + 5) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (6 < nt_sg) qv.s6 = as_short((half)(q[((ulong)(t_sg + 6) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (7 < nt_sg) qv.s7 = as_short((half)(q[((ulong)(t_sg + 7) * 16 + h) * 256 + d_idx] * 0.0625f));
        q_slm[sg][d_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 o8 = (float8)(0.0f), o9 = (float8)(0.0f), o10 = (float8)(0.0f), o11 = (float8)(0.0f);
    float8 o12 = (float8)(0.0f), o13 = (float8)(0.0f), o14 = (float8)(0.0f), o15 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float mx4 = -INFINITY, mx5 = -INFINITY, mx6 = -INFINITY, mx7 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;

    #define T_ROW_SM(SFIELD, MX, SM, R_CNT) { \
        const bool ok = (lane < (R_CNT)); \
        const float sc = ok ? sp.SFIELD : -INFINITY; \
        const float bmax = sub_group_reduce_max(sc); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv = (ok && nm != -INFINITY) ? native_exp(sc - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv); \
        (MX) = nm; \
        p_mat.SFIELD = as_short((half)pv); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
        o8.SFIELD *= alpha; o9.SFIELD *= alpha; o10.SFIELD *= alpha; o11.SFIELD *= alpha; \
        o12.SFIELD *= alpha; o13.SFIELD *= alpha; o14.SFIELD *= alpha; o15.SFIELD *= alpha; \
    }

    #define T_PV(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&vt_slm[(((DB) << 4) + lane) * 18])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    global const half* kt = k_tile + (ulong)kv * (ulong)tile_stride * 256;
    global const half* vt = v_tile + (ulong)kv * (ulong)tile_stride * 256;
    for (int r0 = 0; r0 < tile_rows; r0 += 16) {
        const int r_cnt = min(16, tile_rows - r0);
        if (sg < r_cnt) {
            const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
            ((__local uint4*)(&k_slm[sg][d0]))[0] = ((global const uint4*)(kt + off))[0];
            ((__local uint4*)(&k_slm[sg][d0 + 8]))[0] = ((global const uint4*)(kt + off + 8))[0];
        }
        if (sg < 8) {
            const int t_a = sg * 2;
            const int t_b = sg * 2 + 1;
            const ulong off_a = (ulong)(r0 + t_a) * 256 + (ulong)d0;
            const ulong off_b = (ulong)(r0 + t_b) * 256 + (ulong)d0;
            const half8 va0 = (t_a < r_cnt) ? as_half8(((global const uint4*)(vt + off_a))[0]) : (half8)(0.0h);
            const half8 va1 = (t_a < r_cnt) ? as_half8(((global const uint4*)(vt + off_a + 8))[0]) : (half8)(0.0h);
            const half8 vb0 = (t_b < r_cnt) ? as_half8(((global const uint4*)(vt + off_b))[0]) : (half8)(0.0h);
            const half8 vb1 = (t_b < r_cnt) ? as_half8(((global const uint4*)(vt + off_b + 8))[0]) : (half8)(0.0h);
            __local uint* vt_u = (__local uint*)vt_slm;
            vt_u[(d0 +  0) * 9 + sg] = as_uint((half2)(va0.s0, vb0.s0));
            vt_u[(d0 +  1) * 9 + sg] = as_uint((half2)(va0.s1, vb0.s1));
            vt_u[(d0 +  2) * 9 + sg] = as_uint((half2)(va0.s2, vb0.s2));
            vt_u[(d0 +  3) * 9 + sg] = as_uint((half2)(va0.s3, vb0.s3));
            vt_u[(d0 +  4) * 9 + sg] = as_uint((half2)(va0.s4, vb0.s4));
            vt_u[(d0 +  5) * 9 + sg] = as_uint((half2)(va0.s5, vb0.s5));
            vt_u[(d0 +  6) * 9 + sg] = as_uint((half2)(va0.s6, vb0.s6));
            vt_u[(d0 +  7) * 9 + sg] = as_uint((half2)(va0.s7, vb0.s7));
            vt_u[(d0 +  8) * 9 + sg] = as_uint((half2)(va1.s0, vb1.s0));
            vt_u[(d0 +  9) * 9 + sg] = as_uint((half2)(va1.s1, vb1.s1));
            vt_u[(d0 + 10) * 9 + sg] = as_uint((half2)(va1.s2, vb1.s2));
            vt_u[(d0 + 11) * 9 + sg] = as_uint((half2)(va1.s3, vb1.s3));
            vt_u[(d0 + 12) * 9 + sg] = as_uint((half2)(va1.s4, vb1.s4));
            vt_u[(d0 + 13) * 9 + sg] = as_uint((half2)(va1.s5, vb1.s5));
            vt_u[(d0 + 14) * 9 + sg] = as_uint((half2)(va1.s6, vb1.s6));
            vt_u[(d0 + 15) * 9 + sg] = as_uint((half2)(va1.s7, vb1.s7));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 sp = (float8)(0.0f);
        for (int kb = 0; kb < 16; ++kb) {
            const int d_off = kb << 4;
            const int8 b_k = *((__local const int8*)(&k_slm[lane][d_off]));
            const short8 a_q = q_slm[sg][d_off + lane];
            sp = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k, sp);
        }
        short8 p_mat;
        T_ROW_SM(s0, mx0, sm0, r_cnt)
        T_ROW_SM(s1, mx1, sm1, r_cnt)
        T_ROW_SM(s2, mx2, sm2, r_cnt)
        T_ROW_SM(s3, mx3, sm3, r_cnt)
        T_ROW_SM(s4, mx4, sm4, r_cnt)
        T_ROW_SM(s5, mx5, sm5, r_cnt)
        T_ROW_SM(s6, mx6, sm6, r_cnt)
        T_ROW_SM(s7, mx7, sm7, r_cnt)
        T_PV(0, o0) T_PV(1, o1) T_PV(2, o2) T_PV(3, o3)
        T_PV(4, o4) T_PV(5, o5) T_PV(6, o6) T_PV(7, o7)
        T_PV(8, o8) T_PV(9, o9) T_PV(10, o10) T_PV(11, o11)
        T_PV(12, o12) T_PV(13, o13) T_PV(14, o14) T_PV(15, o15)
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #undef T_PV
    #undef T_ROW_SM

    #define T_MERGE_OUT(M_IDX, SFIELD, MX, SM) \
        if ((M_IDX) < nt_sg) { \
            const ulong slot = (ulong)(t_sg + (M_IDX)) * 16 + (ulong)h; \
            global float* dst = out_acc + slot * 256; \
            if (is_first != 0) { \
                dst[  0 + lane] = o0.SFIELD; dst[ 16 + lane] = o1.SFIELD; \
                dst[ 32 + lane] = o2.SFIELD; dst[ 48 + lane] = o3.SFIELD; \
                dst[ 64 + lane] = o4.SFIELD; dst[ 80 + lane] = o5.SFIELD; \
                dst[ 96 + lane] = o6.SFIELD; dst[112 + lane] = o7.SFIELD; \
                dst[128 + lane] = o8.SFIELD; dst[144 + lane] = o9.SFIELD; \
                dst[160 + lane] = o10.SFIELD; dst[176 + lane] = o11.SFIELD; \
                dst[192 + lane] = o12.SFIELD; dst[208 + lane] = o13.SFIELD; \
                dst[224 + lane] = o14.SFIELD; dst[240 + lane] = o15.SFIELD; \
                if (lane == 0) { lse_mx[slot] = (MX); lse_sm[slot] = (SM); } \
            } else { \
                const float mx_p = lse_mx[slot]; \
                const float sm_p = lse_sm[slot]; \
                const float nm = fmax(mx_p, (MX)); \
                const float ap = (mx_p == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp(mx_p - nm); \
                const float ac = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
                dst[  0 + lane] = dst[  0 + lane] * ap + o0.SFIELD * ac; \
                dst[ 16 + lane] = dst[ 16 + lane] * ap + o1.SFIELD * ac; \
                dst[ 32 + lane] = dst[ 32 + lane] * ap + o2.SFIELD * ac; \
                dst[ 48 + lane] = dst[ 48 + lane] * ap + o3.SFIELD * ac; \
                dst[ 64 + lane] = dst[ 64 + lane] * ap + o4.SFIELD * ac; \
                dst[ 80 + lane] = dst[ 80 + lane] * ap + o5.SFIELD * ac; \
                dst[ 96 + lane] = dst[ 96 + lane] * ap + o6.SFIELD * ac; \
                dst[112 + lane] = dst[112 + lane] * ap + o7.SFIELD * ac; \
                dst[128 + lane] = dst[128 + lane] * ap + o8.SFIELD * ac; \
                dst[144 + lane] = dst[144 + lane] * ap + o9.SFIELD * ac; \
                dst[160 + lane] = dst[160 + lane] * ap + o10.SFIELD * ac; \
                dst[176 + lane] = dst[176 + lane] * ap + o11.SFIELD * ac; \
                dst[192 + lane] = dst[192 + lane] * ap + o12.SFIELD * ac; \
                dst[208 + lane] = dst[208 + lane] * ap + o13.SFIELD * ac; \
                dst[224 + lane] = dst[224 + lane] * ap + o14.SFIELD * ac; \
                dst[240 + lane] = dst[240 + lane] * ap + o15.SFIELD * ac; \
                if (lane == 0) { lse_mx[slot] = nm; lse_sm[slot] = sm_p * ap + (SM) * ac; } \
            } \
        }

    T_MERGE_OUT(0, s0, mx0, sm0)
    T_MERGE_OUT(1, s1, mx1, sm1)
    T_MERGE_OUT(2, s2, mx2, sm2)
    T_MERGE_OUT(3, s3, mx3, sm3)
    T_MERGE_OUT(4, s4, mx4, sm4)
    T_MERGE_OUT(5, s5, mx5, sm5)
    T_MERGE_OUT(6, s6, mx6, sm6)
    T_MERGE_OUT(7, s7, mx7, sm7)
    #undef T_MERGE_OUT
}

SG16 kernel void sealkv_prefill_dense_final_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const half* stage_k, global const half* stage_v,
    global const float* rht_signs,
    global const float* q, global const float* gate,
    global float* out,
    global const float* lse_mx, global const float* lse_sm,
    int stage_pos0, int old_M, int T, int stage_stride, int stage_q_off)
{
    __local short8 q_slm[16][256];
    __local half k_slm[16][272];
    __local half vt_slm[256][16];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int qh = sg >> 1;
    const int qt = sg & 1;
    const int kv = (int)get_group_id(0);
    const int t0 = (int)get_group_id(1) * 16;
    if (t0 >= T) return;
    const int nt_wg = min(16, T - t0);
    const int t_sg = t0 + (qt << 3);
    const int nt_sg = (t_sg < T) ? min(8, T - t_sg) : 0;
    const int h = kv * 8 + qh;
    const int d0 = lane * 16;

    for (int kb = 0; kb < 16; ++kb) {
        const int d_idx = (kb << 4) + lane;
        short8 qv = (short8)(0);
        if (0 < nt_sg) qv.s0 = as_short((half)(q[((ulong)(t_sg + 0) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (1 < nt_sg) qv.s1 = as_short((half)(q[((ulong)(t_sg + 1) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (2 < nt_sg) qv.s2 = as_short((half)(q[((ulong)(t_sg + 2) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (3 < nt_sg) qv.s3 = as_short((half)(q[((ulong)(t_sg + 3) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (4 < nt_sg) qv.s4 = as_short((half)(q[((ulong)(t_sg + 4) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (5 < nt_sg) qv.s5 = as_short((half)(q[((ulong)(t_sg + 5) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (6 < nt_sg) qv.s6 = as_short((half)(q[((ulong)(t_sg + 6) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (7 < nt_sg) qv.s7 = as_short((half)(q[((ulong)(t_sg + 7) * 16 + h) * 256 + d_idx] * 0.0625f));
        q_slm[sg][d_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 o8 = (float8)(0.0f), o9 = (float8)(0.0f), o10 = (float8)(0.0f), o11 = (float8)(0.0f);
    float8 o12 = (float8)(0.0f), o13 = (float8)(0.0f), o14 = (float8)(0.0f), o15 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float mx4 = -INFINITY, mx5 = -INFINITY, mx6 = -INFINITY, mx7 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;

    #define DF_ROW_SM(M_IDX, SFIELD, MX, SM, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        const bool ok = (lane < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + lane <= (Q_BASE) + (M_IDX))); \
        const float sc = ok ? sp.SFIELD : -INFINITY; \
        const float bmax = sub_group_reduce_max(sc); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv = (ok && nm != -INFINITY) ? native_exp(sc - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv); \
        (MX) = nm; \
        p_mat.SFIELD = as_short((half)pv); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
        o8.SFIELD *= alpha; o9.SFIELD *= alpha; o10.SFIELD *= alpha; o11.SFIELD *= alpha; \
        o12.SFIELD *= alpha; o13.SFIELD *= alpha; o14.SFIELD *= alpha; o15.SFIELD *= alpha; \
    }

    #define DF_PV(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&vt_slm[((DB) << 4) + lane][0])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    #define DF_STEP(R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        float8 sp = (float8)(0.0f); \
        for (int kb = 0; kb < 16; ++kb) { \
            const int d_off = kb << 4; \
            const int8 b_k = *((__local const int8*)(&k_slm[lane][d_off])); \
            const short8 a_q = q_slm[sg][d_off + lane]; \
            sp = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k, sp); \
        } \
        short8 p_mat; \
        DF_ROW_SM(0, s0, mx0, sm0, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_ROW_SM(1, s1, mx1, sm1, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_ROW_SM(2, s2, mx2, sm2, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_ROW_SM(3, s3, mx3, sm3, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_ROW_SM(4, s4, mx4, sm4, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_ROW_SM(5, s5, mx5, sm5, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_ROW_SM(6, s6, mx6, sm6, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_ROW_SM(7, s7, mx7, sm7, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DF_PV(0, o0) DF_PV(1, o1) DF_PV(2, o2) DF_PV(3, o3) \
        DF_PV(4, o4) DF_PV(5, o5) DF_PV(6, o6) DF_PV(7, o7) \
        DF_PV(8, o8) DF_PV(9, o9) DF_PV(10, o10) DF_PV(11, o11) \
        DF_PV(12, o12) DF_PV(13, o13) DF_PV(14, o14) DF_PV(15, o15) \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    #define DF_LOAD(K_PTR, V_PTR, VALID) { \
        if (VALID) { \
            vstore8(vload8(0, (K_PTR)), 0, &k_slm[sg][d0]); \
            vstore8(vload8(0, (K_PTR) + 8), 0, &k_slm[sg][d0 + 8]); \
            const half8 v0 = vload8(0, (V_PTR)); \
            const half8 v1 = vload8(0, (V_PTR) + 8); \
            vt_slm[d0 + 0][sg] = v0.s0; vt_slm[d0 + 1][sg] = v0.s1; vt_slm[d0 + 2][sg] = v0.s2; vt_slm[d0 + 3][sg] = v0.s3; \
            vt_slm[d0 + 4][sg] = v0.s4; vt_slm[d0 + 5][sg] = v0.s5; vt_slm[d0 + 6][sg] = v0.s6; vt_slm[d0 + 7][sg] = v0.s7; \
            vt_slm[d0 + 8][sg] = v1.s0; vt_slm[d0 + 9][sg] = v1.s1; vt_slm[d0 + 10][sg] = v1.s2; vt_slm[d0 + 11][sg] = v1.s3; \
            vt_slm[d0 + 12][sg] = v1.s4; vt_slm[d0 + 13][sg] = v1.s5; vt_slm[d0 + 14][sg] = v1.s6; vt_slm[d0 + 15][sg] = v1.s7; \
        } else { \
            for (int j = 0; j < 16; ++j) vt_slm[d0 + j][sg] = (half)0.0f; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    // 1. Dense FP16 Sink: [0, min(128, stage_pos0))
    const int sink_end = min(128, stage_pos0);
    if (sink_end > 0) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = 0; r0 < sink_end; r0 += 16) {
            const int r_cnt = min(16, sink_end - r0);
            const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
            DF_LOAD(sk + off, sv + off, sg < r_cnt)
            DF_STEP(r_cnt, false, 0, 0)
        }
    }

    // 2. Dense FP16 Ring: [old_M, stage_pos0)
    if (stage_pos0 > old_M) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = old_M; r0 < stage_pos0; r0 += 16) {
            const int r_cnt = min(16, stage_pos0 - r0);
            const ulong slot = (ulong)((r0 + sg - 128) & 255);
            const ulong off = slot * 256 + (ulong)d0;
            DF_LOAD(rk + off, rv + off, sg < r_cnt)
            DF_STEP(r_cnt, false, 0, 0)
        }
    }

    // 3. Dense FP16 Stage: [0, stage_q_off + t0 + nt_wg)
    {
        const int q_base_wg = stage_q_off + t0;
        const int q_base_sg = stage_q_off + t_sg;
        const int st_lim = q_base_wg + nt_wg;
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        for (int s0 = 0; s0 < st_lim; s0 += 16) {
            const int s_cnt = min(16, st_lim - s0);
            const ulong off = (ulong)(s0 + sg) * 256 + (ulong)d0;
            DF_LOAD(stk + off, stv + off, sg < s_cnt)
            if (s0 + 15 <= q_base_wg) {
                DF_STEP(16, false, 0, 0)
            } else {
                DF_STEP(s_cnt, true, s0, q_base_sg)
            }
        }
    }

    #undef DF_LOAD
    #undef DF_STEP
    #undef DF_PV
    #undef DF_ROW_SM

    __local float* obuf = ((__local float*)q_slm) + sg * 256;
    #define DF_EPILOGUE(M_IDX, SFIELD, MX, SM) \
        if ((M_IDX) < nt_sg) { \
            const ulong slot = (ulong)(t_sg + (M_IDX)) * 16 + (ulong)h; \
            const float mx_s = lse_mx[slot]; \
            const float sm_s = lse_sm[slot]; \
            const float nm = fmax((MX), mx_s); \
            const float ad = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
            const float as = (mx_s == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp(mx_s - nm); \
            const float sm_tot = (SM) * ad + sm_s * as; \
            const float inv = (sm_tot > 0.0f) ? (1.0f / sm_tot) : 0.0f; \
            const float wd = ad * inv; \
            const float ws = as * inv; \
            global float* dst = out + slot * 256; \
            obuf[  0 + lane] = o0.SFIELD * wd + dst[  0 + lane] * ws; \
            obuf[ 16 + lane] = o1.SFIELD * wd + dst[ 16 + lane] * ws; \
            obuf[ 32 + lane] = o2.SFIELD * wd + dst[ 32 + lane] * ws; \
            obuf[ 48 + lane] = o3.SFIELD * wd + dst[ 48 + lane] * ws; \
            obuf[ 64 + lane] = o4.SFIELD * wd + dst[ 64 + lane] * ws; \
            obuf[ 80 + lane] = o5.SFIELD * wd + dst[ 80 + lane] * ws; \
            obuf[ 96 + lane] = o6.SFIELD * wd + dst[ 96 + lane] * ws; \
            obuf[112 + lane] = o7.SFIELD * wd + dst[112 + lane] * ws; \
            obuf[128 + lane] = o8.SFIELD * wd + dst[128 + lane] * ws; \
            obuf[144 + lane] = o9.SFIELD * wd + dst[144 + lane] * ws; \
            obuf[160 + lane] = o10.SFIELD * wd + dst[160 + lane] * ws; \
            obuf[176 + lane] = o11.SFIELD * wd + dst[176 + lane] * ws; \
            obuf[192 + lane] = o12.SFIELD * wd + dst[192 + lane] * ws; \
            obuf[208 + lane] = o13.SFIELD * wd + dst[208 + lane] * ws; \
            obuf[224 + lane] = o14.SFIELD * wd + dst[224 + lane] * ws; \
            obuf[240 + lane] = o15.SFIELD * wd + dst[240 + lane] * ws; \
            sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
            float row_o[16]; \
            for (int j = 0; j < 16; ++j) row_o[j] = obuf[d0 + j]; \
            fwht256_sg16(row_o, lane); \
            global const float* gk = gate + slot * 256 + d0; \
            global float* ok = dst + d0; \
            for (int j = 0; j < 16; ++j) ok[j] = (row_o[j] * rht_signs[d0 + j]) / (1.0f + exp(-gk[j])); \
            sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
        }

    DF_EPILOGUE(0, s0, mx0, sm0)
    DF_EPILOGUE(1, s1, mx1, sm1)
    DF_EPILOGUE(2, s2, mx2, sm2)
    DF_EPILOGUE(3, s3, mx3, sm3)
    DF_EPILOGUE(4, s4, mx4, sm4)
    DF_EPILOGUE(5, s5, mx5, sm5)
    DF_EPILOGUE(6, s6, mx6, sm6)
    DF_EPILOGUE(7, s7, mx7, sm7)
    #undef DF_EPILOGUE
}

// Xe2 Hardware XMX FP16 FlashAttention-2 for SealKV Causal Prefill (BM=16, barrier-free QK->SM->PV)!
// 16 SG16 subgroups (local_size=256): 8 GQA query heads x 2 query tiles (8 tokens each = 16 tokens/WG).
// Each subgroup computes full D=256 (0 s_slm, 2 barriers/KV-tile instead of 4, 2x less KV VRAM & CPTC decode!).
SG16 kernel void sealkv_causal_prefill_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const half* stage_k, global const half* stage_v,
    global const float* codebook,
    global const float* rht_signs,
    global const float* q, global const float* gate,
    global float* out,
    int stage_pos0, int old_M, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int T, int stage_stride, int stage_q_off)
{
    // q_slm[sg][d][0..7]: 16-byte aligned short8 per (qh*2 + qt, d)! Total = 64 KiB (reused as obuf in epilogue)
    __local short8 q_slm[16][256];
    __local half k_slm[16][272];
    __local half vt_slm[256][16];
    __local half cb_slm[1024];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;   // 0..15
    const int lane = lid & 15; // 0..15
    const int qh = sg >> 1;    // 0..7
    const int qt = sg & 1;     // 0..1 (token tile: 0..7 or 8..15)
    const int kv = (int)get_group_id(0);
    const int t0 = (int)get_group_id(1) * 16;
    if (t0 >= T) return;
    const int nt_wg = min(16, T - t0);
    const int t_sg = t0 + (qt << 3);
    const int nt_sg = (t_sg < T) ? min(8, T - t_sg) : 0;
    const int h = kv * 8 + qh;
    const int d0 = lane * 16;

    if (old_M > 128) {
        for (int i = lid; i < 1024; i += 256) cb_slm[i] = (half)codebook[i];
    }

    // Load & pre-transpose 8 query tokens per subgroup (16 tokens/WG, pre-scaled by 1/sqrt(256) = 0.0625f)
    for (int kb = 0; kb < 16; ++kb) {
        const int d_idx = (kb << 4) + lane;
        short8 qv = (short8)(0);
        if (0 < nt_sg) qv.s0 = as_short((half)(q[((ulong)(t_sg + 0) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (1 < nt_sg) qv.s1 = as_short((half)(q[((ulong)(t_sg + 1) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (2 < nt_sg) qv.s2 = as_short((half)(q[((ulong)(t_sg + 2) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (3 < nt_sg) qv.s3 = as_short((half)(q[((ulong)(t_sg + 3) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (4 < nt_sg) qv.s4 = as_short((half)(q[((ulong)(t_sg + 4) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (5 < nt_sg) qv.s5 = as_short((half)(q[((ulong)(t_sg + 5) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (6 < nt_sg) qv.s6 = as_short((half)(q[((ulong)(t_sg + 6) * 16 + h) * 256 + d_idx] * 0.0625f));
        if (7 < nt_sg) qv.s7 = as_short((half)(q[((ulong)(t_sg + 7) * 16 + h) * 256 + d_idx] * 0.0625f));
        q_slm[sg][d_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 o8 = (float8)(0.0f), o9 = (float8)(0.0f), o10 = (float8)(0.0f), o11 = (float8)(0.0f);
    float8 o12 = (float8)(0.0f), o13 = (float8)(0.0f), o14 = (float8)(0.0f), o15 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float mx4 = -INFINITY, mx5 = -INFINITY, mx6 = -INFINITY, mx7 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;

    #define DO_ROW_SM(M_IDX, SFIELD, MX, SM, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        const bool ok = (lane < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + lane <= (Q_BASE) + (M_IDX))); \
        const float sc = ok ? sp.SFIELD : -INFINITY; \
        const float bmax = sub_group_reduce_max(sc); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv = (ok && nm != -INFINITY) ? native_exp(sc - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv); \
        (MX) = nm; \
        p_mat.SFIELD = as_short((half)pv); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
        o8.SFIELD *= alpha; o9.SFIELD *= alpha; o10.SFIELD *= alpha; o11.SFIELD *= alpha; \
        o12.SFIELD *= alpha; o13.SFIELD *= alpha; o14.SFIELD *= alpha; o15.SFIELD *= alpha; \
    }

    #define DO_PV(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&vt_slm[((DB) << 4) + lane][0])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    #define XMX_ATTN_STEP(R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        float8 sp = (float8)(0.0f); \
        for (int kb = 0; kb < 16; ++kb) { \
            const int d_off = kb << 4; \
            const int8 b_k = *((__local const int8*)(&k_slm[lane][d_off])); \
            const short8 a_q = q_slm[sg][d_off + lane]; \
            sp = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k, sp); \
        } \
        short8 p_mat; \
        DO_ROW_SM(0, s0, mx0, sm0, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(1, s1, mx1, sm1, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(2, s2, mx2, sm2, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(3, s3, mx3, sm3, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(4, s4, mx4, sm4, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(5, s5, mx5, sm5, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(6, s6, mx6, sm6, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM(7, s7, mx7, sm7, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_PV(0, o0) DO_PV(1, o1) DO_PV(2, o2) DO_PV(3, o3) \
        DO_PV(4, o4) DO_PV(5, o5) DO_PV(6, o6) DO_PV(7, o7) \
        DO_PV(8, o8) DO_PV(9, o9) DO_PV(10, o10) DO_PV(11, o11) \
        DO_PV(12, o12) DO_PV(13, o13) DO_PV(14, o14) DO_PV(15, o15) \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    #define LOAD_DENSE_KV16(K_PTR, V_PTR, VALID) { \
        if (VALID) { \
            const half8 k0 = vload8(0, (K_PTR)); \
            const half8 k1 = vload8(0, (K_PTR) + 8); \
            vstore8(k0, 0, &k_slm[sg][d0]); \
            vstore8(k1, 0, &k_slm[sg][d0 + 8]); \
            const half8 v0 = vload8(0, (V_PTR)); \
            const half8 v1 = vload8(0, (V_PTR) + 8); \
            vt_slm[d0 + 0][sg] = v0.s0; vt_slm[d0 + 1][sg] = v0.s1; vt_slm[d0 + 2][sg] = v0.s2; vt_slm[d0 + 3][sg] = v0.s3; \
            vt_slm[d0 + 4][sg] = v0.s4; vt_slm[d0 + 5][sg] = v0.s5; vt_slm[d0 + 6][sg] = v0.s6; vt_slm[d0 + 7][sg] = v0.s7; \
            vt_slm[d0 + 8][sg] = v1.s0; vt_slm[d0 + 9][sg] = v1.s1; vt_slm[d0 + 10][sg] = v1.s2; vt_slm[d0 + 11][sg] = v1.s3; \
            vt_slm[d0 + 12][sg] = v1.s4; vt_slm[d0 + 13][sg] = v1.s5; vt_slm[d0 + 14][sg] = v1.s6; vt_slm[d0 + 15][sg] = v1.s7; \
        } else { \
            for (int j = 0; j < 16; ++j) vt_slm[d0 + j][sg] = (half)0.0f; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    // 1. Dense FP16 Sink: [0, min(128, stage_pos0))
    const int sink_end = min(128, stage_pos0);
    if (sink_end > 0) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = 0; r0 < sink_end; r0 += 16) {
            const int r_cnt = min(16, sink_end - r0);
            const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
            LOAD_DENSE_KV16(sk + off, sv + off, sg < r_cnt)
            XMX_ATTN_STEP(r_cnt, false, 0, 0)
        }
    }

    // 2. Sealed CPTC Middle: [128, old_M) — 16x cooperative CPTC decode amortized across 16 query tokens!
    if (old_M > 128) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        const int n_sealed = old_M - 128;
        for (int sr0 = 0; sr0 < n_sealed; sr0 += 16) {
            const int r_cnt = min(16, n_sealed - sr0);
            if (sg < r_cnt) {
                const int sr = sr0 + sg;
                const int blk = sr >> 4;
                if (bits_k == 4) cptc_decode_row_to_slm_b4(kc_base + (ulong)sr * 128, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                else cptc_decode_row_to_slm_b2(kc_base + (ulong)sr * 64, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                if (bits_v == 4) cptc_decode_row_to_vt_slm_b4(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
                else cptc_decode_row_to_vt_slm_b2(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
            } else {
                for (int j = 0; j < 16; ++j) vt_slm[d0 + j][sg] = (half)0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            XMX_ATTN_STEP(r_cnt, false, 0, 0)
        }
    }

    // 3. Dense FP16 Ring: [old_M, stage_pos0)
    if (stage_pos0 > old_M) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = old_M; r0 < stage_pos0; r0 += 16) {
            const int r_cnt = min(16, stage_pos0 - r0);
            const ulong slot = (ulong)((r0 + sg - 128) & 255);
            const ulong off = slot * 256 + (ulong)d0;
            LOAD_DENSE_KV16(rk + off, rv + off, sg < r_cnt)
            XMX_ATTN_STEP(r_cnt, false, 0, 0)
        }
    }

    // 4. Dense FP16 Stage: [0, stage_q_off + t0 + nt_wg) with causal mask s_kv <= stage_q_off + t_sg + m
    {
        const int q_base_wg = stage_q_off + t0;
        const int q_base_sg = stage_q_off + t_sg;
        const int st_lim = q_base_wg + nt_wg;
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        for (int s0 = 0; s0 < st_lim; s0 += 16) {
            const int s_cnt = min(16, st_lim - s0);
            const ulong off = (ulong)(s0 + sg) * 256 + (ulong)d0;
            LOAD_DENSE_KV16(stk + off, stv + off, sg < s_cnt)
            if (s0 + 15 <= q_base_wg) {
                XMX_ATTN_STEP(16, false, 0, 0)
            } else {
                XMX_ATTN_STEP(s_cnt, true, s0, q_base_sg)
            }
        }
    }

    #undef LOAD_DENSE_KV16
    #undef XMX_ATTN_STEP
    #undef DO_PV
    #undef DO_ROW_SM

    // Epilogue: reuse q_slm (64 KiB >= 16 * 256 * 4 = 16 KiB) per subgroup to transpose o0..o15 -> inverse RHT + gate!
    // Zero workgroup barriers needed since each subgroup owns all 256 dims of its 8 tokens.
    __local float* obuf = ((__local float*)q_slm) + sg * 256;
    #define DO_EPILOGUE(M_IDX, SFIELD, SM) \
        if ((M_IDX) < nt_sg) { \
            const float inv = ((SM) > 0.0f) ? (1.0f / (SM)) : 0.0f; \
            obuf[  0 + lane] = o0.SFIELD * inv; \
            obuf[ 16 + lane] = o1.SFIELD * inv; \
            obuf[ 32 + lane] = o2.SFIELD * inv; \
            obuf[ 48 + lane] = o3.SFIELD * inv; \
            obuf[ 64 + lane] = o4.SFIELD * inv; \
            obuf[ 80 + lane] = o5.SFIELD * inv; \
            obuf[ 96 + lane] = o6.SFIELD * inv; \
            obuf[112 + lane] = o7.SFIELD * inv; \
            obuf[128 + lane] = o8.SFIELD * inv; \
            obuf[144 + lane] = o9.SFIELD * inv; \
            obuf[160 + lane] = o10.SFIELD * inv; \
            obuf[176 + lane] = o11.SFIELD * inv; \
            obuf[192 + lane] = o12.SFIELD * inv; \
            obuf[208 + lane] = o13.SFIELD * inv; \
            obuf[224 + lane] = o14.SFIELD * inv; \
            obuf[240 + lane] = o15.SFIELD * inv; \
            sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
            float row_o[16]; \
            for (int j = 0; j < 16; ++j) row_o[j] = obuf[d0 + j]; \
            fwht256_sg16(row_o, lane); \
            global const float* gk = gate + ((ulong)(t_sg + (M_IDX)) * 16 + h) * 256 + d0; \
            global float* ok = out + ((ulong)(t_sg + (M_IDX)) * 16 + h) * 256 + d0; \
            for (int j = 0; j < 16; ++j) ok[j] = (row_o[j] * rht_signs[d0 + j]) / (1.0f + exp(-gk[j])); \
            sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
        }

    DO_EPILOGUE(0, s0, sm0)
    DO_EPILOGUE(1, s1, sm1)
    DO_EPILOGUE(2, s2, sm2)
    DO_EPILOGUE(3, s3, sm3)
    DO_EPILOGUE(4, s4, sm4)
    DO_EPILOGUE(5, s5, sm5)
    DO_EPILOGUE(6, s6, sm6)
    DO_EPILOGUE(7, s7, sm7)
    #undef DO_EPILOGUE
}

// Xe2 Split-K Hardware XMX FP16 SealKV Verify Attention (T <= 8 speculative tokens):
// Grid: (kv_heads=2, split_k), local_size=256. Amortizes 1x KV read + CPTC decode across all T tokens
// while saturating all Xe-cores across 4K..256K context!
SG16 kernel void sealkv_verify_splitk_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const half* stage_k, global const half* stage_v,
    global const float* codebook,
    global const float* q,
    int stage_pos0, int old_M, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int T, int stage_stride, int split_k,
    global float* terms_out, global float* terms_peak, global float* terms_mass)
{
    __local short8 q_slm[8][256];
    __local half k_slm[16][272];
    __local half vt_slm[256][16];
    __local float s_slm[8][8][16];
    __local half cb_slm[1024];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;   // 0..15
    const int lane = lid & 15; // 0..15
    const int qh = sg >> 1;    // 0..7
    const int dh = sg & 1;     // 0..1
    const int d_base = dh << 7;
    const int kv = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    const int h = kv * 8 + qh;
    const int nt = min(8, T);
    const int d0 = lane * 16;

    const int total_rows = stage_pos0 + nt;
    const int r_start = sealkv_split_boundary(total_rows, old_M, sp, split_k);
    const int r_end = sealkv_split_boundary(total_rows, old_M, sp + 1, split_k);

    if (r_start >= r_end) {
        if (dh == 0 && lane == 0) {
            for (int mi = 0; mi < nt; ++mi) {
                const int slot = (mi * split_k + sp) * 16 + h;
                terms_peak[slot] = -INFINITY;
                terms_mass[slot] = 0.0f;
            }
        }
        return;
    }

    const int seal_lo = max(r_start, 128);
    const int seal_hi = min(r_end, old_M);
    if (seal_hi > seal_lo) {
        for (int i = lid; i < 1024; i += 256) cb_slm[i] = (half)codebook[i];
    }

    for (int kb = 0; kb < 8; ++kb) {
        const int d_idx = d_base + (kb << 4) + lane;
        short8 qv = (short8)(0);
        if (0 < nt) qv.s0 = as_short((half)(q[(0ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (1 < nt) qv.s1 = as_short((half)(q[(1ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (2 < nt) qv.s2 = as_short((half)(q[(2ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (3 < nt) qv.s3 = as_short((half)(q[(3ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (4 < nt) qv.s4 = as_short((half)(q[(4ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (5 < nt) qv.s5 = as_short((half)(q[(5ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (6 < nt) qv.s6 = as_short((half)(q[(6ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (7 < nt) qv.s7 = as_short((half)(q[(7ul * 16 + h) * 256 + d_idx] * 0.0625f));
        q_slm[qh][d_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float mx4 = -INFINITY, mx5 = -INFINITY, mx6 = -INFINITY, mx7 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;

    #define VDO_ROW_SM(M_IDX, SFIELD, MX, SM, R_CNT, MASK_CAUSAL, KEY_BASE) { \
        const bool ok = (lane < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + lane <= (M_IDX))); \
        const float sc = ok ? s_slm[qh][M_IDX][lane] : -INFINITY; \
        const float bmax = sub_group_reduce_max(sc); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv = (ok && nm != -INFINITY) ? native_exp(sc - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv); \
        (MX) = nm; \
        p_mat.SFIELD = as_short((half)pv); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
    }

    #define VDO_PV(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&vt_slm[d_base + ((DB) << 4) + lane][0])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    #define VXMX_ATTN_STEP(R_CNT, MASK_CAUSAL, KEY_BASE) { \
        float8 spv = (float8)(0.0f); \
        for (int kb = 0; kb < 8; ++kb) { \
            const int d_off = d_base + (kb << 4); \
            const int8 b_k = *((__local const int8*)(&k_slm[lane][d_off])); \
            const short8 a_q = q_slm[qh][d_off + lane]; \
            spv = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k, spv); \
        } \
        if (dh == 0) { \
            s_slm[qh][0][lane] = spv.s0; s_slm[qh][1][lane] = spv.s1; \
            s_slm[qh][2][lane] = spv.s2; s_slm[qh][3][lane] = spv.s3; \
            if (nt > 4) { \
                s_slm[qh][4][lane] = spv.s4; s_slm[qh][5][lane] = spv.s5; \
                s_slm[qh][6][lane] = spv.s6; s_slm[qh][7][lane] = spv.s7; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (dh == 1) { \
            s_slm[qh][0][lane] += spv.s0; s_slm[qh][1][lane] += spv.s1; \
            s_slm[qh][2][lane] += spv.s2; s_slm[qh][3][lane] += spv.s3; \
            if (nt > 4) { \
                s_slm[qh][4][lane] += spv.s4; s_slm[qh][5][lane] += spv.s5; \
                s_slm[qh][6][lane] += spv.s6; s_slm[qh][7][lane] += spv.s7; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        short8 p_mat = (short8)(0); \
        VDO_ROW_SM(0, s0, mx0, sm0, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM(1, s1, mx1, sm1, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM(2, s2, mx2, sm2, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM(3, s3, mx3, sm3, R_CNT, MASK_CAUSAL, KEY_BASE) \
        if (nt > 4) { \
            VDO_ROW_SM(4, s4, mx4, sm4, R_CNT, MASK_CAUSAL, KEY_BASE) \
            VDO_ROW_SM(5, s5, mx5, sm5, R_CNT, MASK_CAUSAL, KEY_BASE) \
            VDO_ROW_SM(6, s6, mx6, sm6, R_CNT, MASK_CAUSAL, KEY_BASE) \
            VDO_ROW_SM(7, s7, mx7, sm7, R_CNT, MASK_CAUSAL, KEY_BASE) \
        } \
        VDO_PV(0, o0) VDO_PV(1, o1) VDO_PV(2, o2) VDO_PV(3, o3) \
        VDO_PV(4, o4) VDO_PV(5, o5) VDO_PV(6, o6) VDO_PV(7, o7) \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    #define VLOAD_DENSE_KV16(K_PTR, V_PTR, VALID) { \
        if (VALID) { \
            const half8 k0 = vload8(0, (K_PTR)); \
            const half8 k1 = vload8(0, (K_PTR) + 8); \
            vstore8(k0, 0, &k_slm[sg][d0]); \
            vstore8(k1, 0, &k_slm[sg][d0 + 8]); \
            const half8 v0 = vload8(0, (V_PTR)); \
            const half8 v1 = vload8(0, (V_PTR) + 8); \
            vt_slm[d0 + 0][sg] = v0.s0; vt_slm[d0 + 1][sg] = v0.s1; vt_slm[d0 + 2][sg] = v0.s2; vt_slm[d0 + 3][sg] = v0.s3; \
            vt_slm[d0 + 4][sg] = v0.s4; vt_slm[d0 + 5][sg] = v0.s5; vt_slm[d0 + 6][sg] = v0.s6; vt_slm[d0 + 7][sg] = v0.s7; \
            vt_slm[d0 + 8][sg] = v1.s0; vt_slm[d0 + 9][sg] = v1.s1; vt_slm[d0 + 10][sg] = v1.s2; vt_slm[d0 + 11][sg] = v1.s3; \
            vt_slm[d0 + 12][sg] = v1.s4; vt_slm[d0 + 13][sg] = v1.s5; vt_slm[d0 + 14][sg] = v1.s6; vt_slm[d0 + 15][sg] = v1.s7; \
        } else { \
            for (int j = 0; j < 16; ++j) vt_slm[d0 + j][sg] = (half)0.0f; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    // 1. Sink: [r_start, min(r_end, min(128, stage_pos0)))
    const int sink_lo = r_start;
    const int sink_hi = min(r_end, min(128, stage_pos0));
    if (sink_hi > sink_lo) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = sink_lo; r0 < sink_hi; r0 += 16) {
            const int r_cnt = min(16, sink_hi - r0);
            const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
            VLOAD_DENSE_KV16(sk + off, sv + off, sg < r_cnt)
            VXMX_ATTN_STEP(r_cnt, false, 0)
        }
    }

    // 2. Sealed CPTC: [max(r_start, 128), min(r_end, old_M))
    if (seal_hi > seal_lo) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;
        for (int r0 = seal_lo; r0 < seal_hi; r0 += 16) {
            const int r_cnt = min(16, seal_hi - r0);
            if (sg < r_cnt) {
                const int sr = (r0 - 128) + sg;
                const int blk = sr >> 4;
                if (bits_k == 4) cptc_decode_row_to_slm_b4(kc_base + (ulong)sr * 128, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                else cptc_decode_row_to_slm_b2(kc_base + (ulong)sr * 64, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                if (bits_v == 4) cptc_decode_row_to_vt_slm_b4(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
                else cptc_decode_row_to_vt_slm_b2(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
            } else {
                for (int j = 0; j < 16; ++j) vt_slm[d0 + j][sg] = (half)0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            VXMX_ATTN_STEP(r_cnt, false, 0)
        }
    }

    // 3. Ring: [max(r_start, old_M), min(r_end, stage_pos0))
    const int ring_lo = max(r_start, old_M);
    const int ring_hi = min(r_end, stage_pos0);
    if (ring_hi > ring_lo) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = ring_lo; r0 < ring_hi; r0 += 16) {
            const int r_cnt = min(16, ring_hi - r0);
            const ulong slot = (ulong)((r0 + sg - 128) & 255);
            const ulong off = slot * 256 + (ulong)d0;
            VLOAD_DENSE_KV16(rk + off, rv + off, sg < r_cnt)
            VXMX_ATTN_STEP(r_cnt, false, 0)
        }
    }

    // 4. Stage: [max(r_start, stage_pos0), min(r_end, stage_pos0 + nt)) with causal mask
    const int st_lo = max(r_start, stage_pos0) - stage_pos0;
    const int st_hi = min(r_end, stage_pos0 + nt) - stage_pos0;
    if (st_hi > st_lo) {
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        const int s_cnt = st_hi - st_lo;
        const ulong off = (ulong)(st_lo + sg) * 256 + (ulong)d0;
        VLOAD_DENSE_KV16(stk + off, stv + off, sg < s_cnt)
        VXMX_ATTN_STEP(s_cnt, true, st_lo)
    }

    #undef VLOAD_DENSE_KV16
    #undef VXMX_ATTN_STEP
    #undef VDO_PV
    #undef VDO_ROW_SM

    // Store unnormalized partial terms for each token mi < nt
    #define VSTORE_TERM(M_IDX, SFIELD, MX, SM) \
        if ((M_IDX) < nt) { \
            const int slot = ((M_IDX) * split_k + sp) * 16 + h; \
            global float* dst = terms_out + (ulong)slot * 256 + d_base; \
            dst[  0 + lane] = o0.SFIELD; \
            dst[ 16 + lane] = o1.SFIELD; \
            dst[ 32 + lane] = o2.SFIELD; \
            dst[ 48 + lane] = o3.SFIELD; \
            dst[ 64 + lane] = o4.SFIELD; \
            dst[ 80 + lane] = o5.SFIELD; \
            dst[ 96 + lane] = o6.SFIELD; \
            dst[112 + lane] = o7.SFIELD; \
            if (dh == 0 && lane == 0) { \
                terms_peak[slot] = (MX); \
                terms_mass[slot] = (SM); \
            } \
        }

    VSTORE_TERM(0, s0, mx0, sm0)
    VSTORE_TERM(1, s1, mx1, sm1)
    VSTORE_TERM(2, s2, mx2, sm2)
    VSTORE_TERM(3, s3, mx3, sm3)
    VSTORE_TERM(4, s4, mx4, sm4)
    VSTORE_TERM(5, s5, mx5, sm5)
    VSTORE_TERM(6, s6, mx6, sm6)
    VSTORE_TERM(7, s7, mx7, sm7)
    #undef VSTORE_TERM
}

// Lean Xe2 Split-K Hardware XMX FP16 SealKV Verify Attention for T <= 4 speculative tokens:
// - 32 KiB SLM (short4 q_slm + aliased 9 KiB kv_slm for K & transposed V -> 2x occupancy vs T<=8)
// - 100%-exact block-factored raw CPTC K & V decode (0 per-element FMA/f2h, 16x fewer BMS mean reads)
SG16 kernel void sealkv_verify_m4_splitk_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const half* stage_k, global const half* stage_v,
    global const float* codebook,
    global const float* q,
    int stage_pos0, int old_M, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int T, int stage_stride, int split_k,
    global float* terms_out, global float* terms_peak, global float* terms_mass)
{
    __local short4 q_slm[8][256];
    __local half kv_slm[4608];
    __local float s_slm[8][4][16];
    __local uint cb_slm[1024];
    __local float mu_slm[256];
    __local half ks_slm[16];
    __local half vs_slm[16];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;   // 0..15
    const int lane = lid & 15; // 0..15
    const int qh = sg >> 1;    // 0..7
    const int dh = sg & 1;     // 0..1
    const int d_base = dh << 7;
    const int kv = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    const int h = kv * 8 + qh;
    const int nt = min(4, T);
    const int d0 = lane * 16;

    const int total_rows = stage_pos0 + nt;
    const int r_start = sealkv_split_boundary(total_rows, old_M, sp, split_k);
    const int r_end = sealkv_split_boundary(total_rows, old_M, sp + 1, split_k);

    if (r_start >= r_end) {
        if (dh == 0 && lane == 0) {
            for (int mi = 0; mi < nt; ++mi) {
                const int slot = (mi * split_k + sp) * 16 + h;
                terms_peak[slot] = -INFINITY;
                terms_mass[slot] = 0.0f;
            }
        }
        return;
    }

    const int seal_lo = max(r_start, 128);
    const int seal_hi = min(r_end, old_M);
    if (seal_hi > seal_lo) {
        for (int i = lid; i < 1024; i += 256) cb_slm[i] = (uint)(ushort)as_short((half)codebook[i]);
    }

    for (int kb = 0; kb < 8; ++kb) {
        const int d_idx = d_base + (kb << 4) + lane;
        short4 qv = (short4)(0);
        if (0 < nt) qv.s0 = as_short((half)(q[(0ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (1 < nt) qv.s1 = as_short((half)(q[(1ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (2 < nt) qv.s2 = as_short((half)(q[(2ul * 16 + h) * 256 + d_idx] * 0.0625f));
        if (3 < nt) qv.s3 = as_short((half)(q[(3ul * 16 + h) * 256 + d_idx] * 0.0625f));
        q_slm[qh][d_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;

    #define M4_ROW_SM_DENSE(M_IDX, SFIELD, MX, SM, R_CNT, MASK_CAUSAL, KEY_BASE) { \
        const bool ok = (lane < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + lane <= (M_IDX))); \
        const float sc = ok ? s_slm[qh][M_IDX][lane] : -INFINITY; \
        const float bmax = sub_group_reduce_max(sc); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv = (ok && nm != -INFINITY) ? native_exp(sc - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv); \
        (MX) = nm; \
        p_mat.SFIELD = as_short((half)pv); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
    }

    #define M4_PV(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&kv_slm[(d_base + ((DB) << 4) + lane) * 18])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    #define M4_DENSE_STEP(R_CNT, MASK_CAUSAL, KEY_BASE, V_BASE_PTR, V_ROW_A_EXPR, V_ROW_B_EXPR) { \
        float8 spv = (float8)(0.0f); \
        for (int kb = 0; kb < 8; ++kb) { \
            const int d_off = d_base + (kb << 4); \
            const int8 b_k = *((__local const int8*)(&kv_slm[lane * 272 + d_off])); \
            const short8 a_q = (short8)(q_slm[qh][d_off + lane], (short4)(0)); \
            spv = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k, spv); \
        } \
        if (dh == 0) { \
            s_slm[qh][0][lane] = spv.s0; s_slm[qh][1][lane] = spv.s1; \
            s_slm[qh][2][lane] = spv.s2; s_slm[qh][3][lane] = spv.s3; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (dh == 1) { \
            s_slm[qh][0][lane] += spv.s0; s_slm[qh][1][lane] += spv.s1; \
            s_slm[qh][2][lane] += spv.s2; s_slm[qh][3][lane] += spv.s3; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        short8 p_mat = (short8)(0); \
        M4_ROW_SM_DENSE(0, s0, mx0, sm0, R_CNT, MASK_CAUSAL, KEY_BASE) \
        M4_ROW_SM_DENSE(1, s1, mx1, sm1, R_CNT, MASK_CAUSAL, KEY_BASE) \
        M4_ROW_SM_DENSE(2, s2, mx2, sm2, R_CNT, MASK_CAUSAL, KEY_BASE) \
        M4_ROW_SM_DENSE(3, s3, mx3, sm3, R_CNT, MASK_CAUSAL, KEY_BASE) \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg < 8) { \
            const int t_a = sg * 2; \
            const int t_b = sg * 2 + 1; \
            const half8 va0 = (t_a < (R_CNT)) ? as_half8(((global const uint4*)((V_BASE_PTR) + (V_ROW_A_EXPR) * 256 + d0))[0]) : (half8)(0.0h); \
            const half8 va1 = (t_a < (R_CNT)) ? as_half8(((global const uint4*)((V_BASE_PTR) + (V_ROW_A_EXPR) * 256 + d0 + 8))[0]) : (half8)(0.0h); \
            const half8 vb0 = (t_b < (R_CNT)) ? as_half8(((global const uint4*)((V_BASE_PTR) + (V_ROW_B_EXPR) * 256 + d0))[0]) : (half8)(0.0h); \
            const half8 vb1 = (t_b < (R_CNT)) ? as_half8(((global const uint4*)((V_BASE_PTR) + (V_ROW_B_EXPR) * 256 + d0 + 8))[0]) : (half8)(0.0h); \
            __local uint* vt_u = (__local uint*)kv_slm; \
            vt_u[(d0 +  0) * 9 + sg] = as_uint((half2)(va0.s0, vb0.s0)); \
            vt_u[(d0 +  1) * 9 + sg] = as_uint((half2)(va0.s1, vb0.s1)); \
            vt_u[(d0 +  2) * 9 + sg] = as_uint((half2)(va0.s2, vb0.s2)); \
            vt_u[(d0 +  3) * 9 + sg] = as_uint((half2)(va0.s3, vb0.s3)); \
            vt_u[(d0 +  4) * 9 + sg] = as_uint((half2)(va0.s4, vb0.s4)); \
            vt_u[(d0 +  5) * 9 + sg] = as_uint((half2)(va0.s5, vb0.s5)); \
            vt_u[(d0 +  6) * 9 + sg] = as_uint((half2)(va0.s6, vb0.s6)); \
            vt_u[(d0 +  7) * 9 + sg] = as_uint((half2)(va0.s7, vb0.s7)); \
            vt_u[(d0 +  8) * 9 + sg] = as_uint((half2)(va1.s0, vb1.s0)); \
            vt_u[(d0 +  9) * 9 + sg] = as_uint((half2)(va1.s1, vb1.s1)); \
            vt_u[(d0 + 10) * 9 + sg] = as_uint((half2)(va1.s2, vb1.s2)); \
            vt_u[(d0 + 11) * 9 + sg] = as_uint((half2)(va1.s3, vb1.s3)); \
            vt_u[(d0 + 12) * 9 + sg] = as_uint((half2)(va1.s4, vb1.s4)); \
            vt_u[(d0 + 13) * 9 + sg] = as_uint((half2)(va1.s5, vb1.s5)); \
            vt_u[(d0 + 14) * 9 + sg] = as_uint((half2)(va1.s6, vb1.s6)); \
            vt_u[(d0 + 15) * 9 + sg] = as_uint((half2)(va1.s7, vb1.s7)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        M4_PV(0, o0) M4_PV(1, o1) M4_PV(2, o2) M4_PV(3, o3) \
        M4_PV(4, o4) M4_PV(5, o5) M4_PV(6, o6) M4_PV(7, o7) \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    // 1. Sink: [r_start, min(r_end, min(128, stage_pos0)))
    const int sink_lo = r_start;
    const int sink_hi = min(r_end, min(128, stage_pos0));
    if (sink_hi > sink_lo) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = sink_lo; r0 < sink_hi; r0 += 16) {
            const int r_cnt = min(16, sink_hi - r0);
            if (sg < r_cnt) {
                const ulong off = (ulong)(r0 + sg) * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg * 272 + d0]))[0] = ((global const uint4*)(sk + off))[0];
                ((__local uint4*)(&kv_slm[sg * 272 + d0 + 8]))[0] = ((global const uint4*)(sk + off + 8))[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            M4_DENSE_STEP(r_cnt, false, 0, sv, (ulong)(r0 + t_a), (ulong)(r0 + t_b))
        }
    }

    // 2. Sealed CPTC: [max(r_start, 128), min(r_end, old_M)) — exact 16-row BMS blocks!
    if (seal_hi > seal_lo) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        #define M4_UNPACK_MU(MU_BASE, MS_BASE, BLK_IDX) { \
            const uint2 pk = ((global const uint2*)((MU_BASE) + (ulong)(BLK_IDX) * 128))[lane]; \
            const float mf = (float)(MS_BASE)[BLK_IDX]; \
            mu_slm[d0 +  0] = mf * (float)((int)((pk.x >>  0) & 0x0Fu) - 8); \
            mu_slm[d0 +  1] = mf * (float)((int)((pk.x >>  4) & 0x0Fu) - 8); \
            mu_slm[d0 +  2] = mf * (float)((int)((pk.x >>  8) & 0x0Fu) - 8); \
            mu_slm[d0 +  3] = mf * (float)((int)((pk.x >> 12) & 0x0Fu) - 8); \
            mu_slm[d0 +  4] = mf * (float)((int)((pk.x >> 16) & 0x0Fu) - 8); \
            mu_slm[d0 +  5] = mf * (float)((int)((pk.x >> 20) & 0x0Fu) - 8); \
            mu_slm[d0 +  6] = mf * (float)((int)((pk.x >> 24) & 0x0Fu) - 8); \
            mu_slm[d0 +  7] = mf * (float)((int)((pk.x >> 28) & 0x0Fu) - 8); \
            mu_slm[d0 +  8] = mf * (float)((int)((pk.y >>  0) & 0x0Fu) - 8); \
            mu_slm[d0 +  9] = mf * (float)((int)((pk.y >>  4) & 0x0Fu) - 8); \
            mu_slm[d0 + 10] = mf * (float)((int)((pk.y >>  8) & 0x0Fu) - 8); \
            mu_slm[d0 + 11] = mf * (float)((int)((pk.y >> 12) & 0x0Fu) - 8); \
            mu_slm[d0 + 12] = mf * (float)((int)((pk.y >> 16) & 0x0Fu) - 8); \
            mu_slm[d0 + 13] = mf * (float)((int)((pk.y >> 20) & 0x0Fu) - 8); \
            mu_slm[d0 + 14] = mf * (float)((int)((pk.y >> 24) & 0x0Fu) - 8); \
            mu_slm[d0 + 15] = mf * (float)((int)((pk.y >> 28) & 0x0Fu) - 8); \
        }

        #define M4_ROW_SM_SEALED(M_IDX, SFIELD, MX, SM) { \
            const float sc = s_slm[qh][M_IDX][lane]; \
            const float bmax = sub_group_reduce_max(sc); \
            const float nm = fmax((MX), bmax); \
            const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
            const float pv = (nm != -INFINITY) ? native_exp(sc - nm) : 0.0f; \
            const float bps = sub_group_reduce_add(pv); \
            (SM) = (SM) * alpha + bps; \
            (MX) = nm; \
            p_mat.SFIELD = as_short((half)(pv * vs_f)); \
            psum.SFIELD = bps; \
            o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
            o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
        }

        #define M4_PV_SEALED(DB, OACC) { \
            const int d_i = d_base + ((DB) << 4) + lane; \
            const int8 b_v = *((__local const int8*)(&kv_slm[d_i * 18])); \
            (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
            (OACC).lo = fma(psum, (float4)(mu_slm[d_i]), (OACC).lo); \
        }

        for (int r0 = seal_lo; r0 < seal_hi; r0 += 16) {
            const int sr_base = r0 - 128;
            const int blk = sr_base >> 4;
            if (bits_k == 4) cptc_decode_raw_to_slm_b4(kc_base + (ulong)(sr_base + sg) * 128, lane, cb_slm, &kv_slm[sg * 272]);
            else cptc_decode_raw_to_slm_b2(kc_base + (ulong)(sr_base + sg) * 64, lane, cb_slm, &kv_slm[sg * 272]);
            if (sg == 0) ks_slm[lane] = ks_base[sr_base + lane];
            if (sg == 1) vs_slm[lane] = vs_base[sr_base + lane];
            if (sg == 2) M4_UNPACK_MU(kmu_base, kms_base, blk)
            barrier(CLK_LOCAL_MEM_FENCE);

            float8 spv = (float8)(0.0f);
            float4 q_mu = (float4)(0.0f);
            for (int kb = 0; kb < 8; ++kb) {
                const int d_off = d_base + (kb << 4);
                const short4 q4 = q_slm[qh][d_off + lane];
                const int8 b_k = *((__local const int8*)(&kv_slm[lane * 272 + d_off]));
                spv = intel_sub_group_f16_f16_matrix_mad_k16((short8)(q4, (short4)(0)), b_k, spv);
                const float km = mu_slm[d_off + lane];
                q_mu.s0 = fma((float)as_half(q4.s0), km, q_mu.s0);
                q_mu.s1 = fma((float)as_half(q4.s1), km, q_mu.s1);
                q_mu.s2 = fma((float)as_half(q4.s2), km, q_mu.s2);
                q_mu.s3 = fma((float)as_half(q4.s3), km, q_mu.s3);
            }
            q_mu.s0 = sub_group_reduce_add(q_mu.s0);
            q_mu.s1 = sub_group_reduce_add(q_mu.s1);
            q_mu.s2 = sub_group_reduce_add(q_mu.s2);
            q_mu.s3 = sub_group_reduce_add(q_mu.s3);
            const float ks_f = (float)ks_slm[lane];
            if (dh == 0) {
                s_slm[qh][0][lane] = fma(spv.s0, ks_f, q_mu.s0);
                s_slm[qh][1][lane] = fma(spv.s1, ks_f, q_mu.s1);
                s_slm[qh][2][lane] = fma(spv.s2, ks_f, q_mu.s2);
                s_slm[qh][3][lane] = fma(spv.s3, ks_f, q_mu.s3);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (dh == 1) {
                s_slm[qh][0][lane] += fma(spv.s0, ks_f, q_mu.s0);
                s_slm[qh][1][lane] += fma(spv.s1, ks_f, q_mu.s1);
                s_slm[qh][2][lane] += fma(spv.s2, ks_f, q_mu.s2);
                s_slm[qh][3][lane] += fma(spv.s3, ks_f, q_mu.s3);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            short8 p_mat = (short8)(0);
            float4 psum = (float4)(0.0f);
            const float vs_f = (float)vs_slm[lane];
            M4_ROW_SM_SEALED(0, s0, mx0, sm0)
            M4_ROW_SM_SEALED(1, s1, mx1, sm1)
            M4_ROW_SM_SEALED(2, s2, mx2, sm2)
            M4_ROW_SM_SEALED(3, s3, mx3, sm3)
            barrier(CLK_LOCAL_MEM_FENCE);

            if (sg < 8) {
                if (bits_v == 4) {
                    cptc_decode_raw_pair_to_vt_b4(
                        vc_base + (ulong)(sr_base + sg * 2) * 128,
                        vc_base + (ulong)(sr_base + sg * 2 + 1) * 128,
                        true, true, lane, sg, cb_slm, kv_slm);
                } else {
                    cptc_decode_raw_pair_to_vt_b2(
                        vc_base + (ulong)(sr_base + sg * 2) * 64,
                        vc_base + (ulong)(sr_base + sg * 2 + 1) * 64,
                        true, true, lane, sg, cb_slm, kv_slm);
                }
            } else if (sg == 8) {
                M4_UNPACK_MU(vmu_base, vms_base, blk)
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            M4_PV_SEALED(0, o0) M4_PV_SEALED(1, o1) M4_PV_SEALED(2, o2) M4_PV_SEALED(3, o3)
            M4_PV_SEALED(4, o4) M4_PV_SEALED(5, o5) M4_PV_SEALED(6, o6) M4_PV_SEALED(7, o7)
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        #undef M4_UNPACK_MU
    }

    // 3. Ring: [max(r_start, old_M), min(r_end, stage_pos0))
    const int ring_lo = max(r_start, old_M);
    const int ring_hi = min(r_end, stage_pos0);
    if (ring_hi > ring_lo) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = ring_lo; r0 < ring_hi; r0 += 16) {
            const int r_cnt = min(16, ring_hi - r0);
            if (sg < r_cnt) {
                const ulong slot = (ulong)((r0 + sg - 128) & 255);
                const ulong off = slot * 256 + (ulong)d0;
                ((__local uint4*)(&kv_slm[sg * 272 + d0]))[0] = ((global const uint4*)(rk + off))[0];
                ((__local uint4*)(&kv_slm[sg * 272 + d0 + 8]))[0] = ((global const uint4*)(rk + off + 8))[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            M4_DENSE_STEP(r_cnt, false, 0, rv, (ulong)((r0 + t_a - 128) & 255), (ulong)((r0 + t_b - 128) & 255))
        }
    }

    // 4. Stage: [max(r_start, stage_pos0), min(r_end, stage_pos0 + nt)) with causal mask
    const int st_lo = max(r_start, stage_pos0) - stage_pos0;
    const int st_hi = min(r_end, stage_pos0 + nt) - stage_pos0;
    if (st_hi > st_lo) {
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        const int s_cnt = st_hi - st_lo;
        if (sg < s_cnt) {
            const ulong off = (ulong)(st_lo + sg) * 256 + (ulong)d0;
            ((__local uint4*)(&kv_slm[sg * 272 + d0]))[0] = ((global const uint4*)(stk + off))[0];
            ((__local uint4*)(&kv_slm[sg * 272 + d0 + 8]))[0] = ((global const uint4*)(stk + off + 8))[0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        M4_DENSE_STEP(s_cnt, true, st_lo, stv, (ulong)(st_lo + t_a), (ulong)(st_lo + t_b))
    }

    #undef M4_DENSE_STEP
    #undef M4_PV
    #undef M4_ROW_SM_DENSE

    #define M4_STORE_TERM(M_IDX, SFIELD, MX, SM) \
        if ((M_IDX) < nt) { \
            const int slot = ((M_IDX) * split_k + sp) * 16 + h; \
            global float* dst = terms_out + (ulong)slot * 256 + d_base; \
            dst[  0 + lane] = o0.SFIELD; \
            dst[ 16 + lane] = o1.SFIELD; \
            dst[ 32 + lane] = o2.SFIELD; \
            dst[ 48 + lane] = o3.SFIELD; \
            dst[ 64 + lane] = o4.SFIELD; \
            dst[ 80 + lane] = o5.SFIELD; \
            dst[ 96 + lane] = o6.SFIELD; \
            dst[112 + lane] = o7.SFIELD; \
            if (dh == 0 && lane == 0) { \
                terms_peak[slot] = (MX); \
                terms_mass[slot] = (SM); \
            } \
        }

    M4_STORE_TERM(0, s0, mx0, sm0)
    M4_STORE_TERM(1, s1, mx1, sm1)
    M4_STORE_TERM(2, s2, mx2, sm2)
    M4_STORE_TERM(3, s3, mx3, sm3)
    #undef M4_STORE_TERM
}
#else
// Alchemist (ACM) SIMD8 Hardware XMX FP16 FlashAttention-2 for SealKV Causal Prefill!
// 32 SG8 subgroups (local_size=256): 8 GQA query heads x 4 D-quarters (64 dims each) x 8 query tokens.
// Pre-transposed int8 q_slm[8][128] + 32B-aligned int8 vt_slm[256][16], native FP16 dpas.8x8!
inline void fwht256_sg8(float v[32], int lane) {
    for (int i = 0; i < 32; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 32; i += 4) {
        const float a0 = v[i + 0], b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i + 0] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    for (int i = 0; i < 32; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    for (int i = 0; i < 32; i += 16) {
        for (int j = 0; j < 8; ++j) {
            const float a = v[i + j], b = v[i + j + 8];
            v[i + j] = a + b; v[i + j + 8] = a - b;
        }
    }
    for (int j = 0; j < 16; ++j) {
        const float a = v[j], b = v[j + 16];
        v[j] = a + b; v[j + 16] = a - b;
    }
    for (int mask = 1; mask <= 4; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        for (int j = 0; j < 32; ++j) {
            const float peer = intel_sub_group_shuffle_xor(v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
    for (int j = 0; j < 32; ++j) v[j] *= 0.0625f;
}

inline void cptc_decode_row_to_slm_b4_sg8(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half* dst_row)
{
    const uint4 lo4 = ((global const uint4*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo4.x, (lane + 1) & 7);
    const ulong s0 = ((ulong)lo4.y << 32) | (ulong)lo4.x;
    const ulong s1 = ((ulong)lo4.z << 32) | (ulong)lo4.y;
    const ulong s2 = ((ulong)lo4.w << 32) | (ulong)lo4.z;
    const ulong s3 = ((ulong)hi    << 32) | (ulong)lo4.w;
    const uint4 pk = ((global const uint4*)mean128)[lane];
    const int d0 = lane * 32;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + j] = (half)fma((float)cb[(uint)((s0 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 8 + j] = (half)fma((float)cb[(uint)((s1 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.z >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 16 + j] = (half)fma((float)cb[(uint)((s2 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.w >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 24 + j] = (half)fma((float)cb[(uint)((s3 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
}

inline void cptc_decode_row_to_slm_b2_sg8(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half* dst_row)
{
    const uint2 lo2 = ((global const uint2*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 7);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi    << 32) | (ulong)lo2.y;
    const uint4 pk = ((global const uint4*)mean128)[lane];
    const int d0 = lane * 32;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + j] = (half)fma((float)cb[(uint)((s0 >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 8 + j] = (half)fma((float)cb[(uint)((s0 >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.z >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 16 + j] = (half)fma((float)cb[(uint)((s1 >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.w >> (j * 4)) & 0x0Fu) - 8);
        dst_row[d0 + 24 + j] = (half)fma((float)cb[(uint)((s1 >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
}

inline void cptc_decode_row_to_vt_slm_b4_sg8(
    global const uchar* row128, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half vt_slm[256][16], int sg_row)
{
    const uint4 lo4 = ((global const uint4*)row128)[lane];
    const uint hi = intel_sub_group_shuffle(lo4.x, (lane + 1) & 7);
    const ulong s0 = ((ulong)lo4.y << 32) | (ulong)lo4.x;
    const ulong s1 = ((ulong)lo4.z << 32) | (ulong)lo4.y;
    const ulong s2 = ((ulong)lo4.w << 32) | (ulong)lo4.z;
    const ulong s3 = ((ulong)hi    << 32) | (ulong)lo4.w;
    const uint4 pk = ((global const uint4*)mean128)[lane];
    const int d0 = lane * 32;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + j][sg_row] = (half)fma((float)cb[(uint)((s0 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 8 + j][sg_row] = (half)fma((float)cb[(uint)((s1 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.z >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 16 + j][sg_row] = (half)fma((float)cb[(uint)((s2 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.w >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 24 + j][sg_row] = (half)fma((float)cb[(uint)((s3 >> (j * 4)) & 0x3FFu)], scale, mu);
    }
}

inline void cptc_decode_row_to_vt_slm_b2_sg8(
    global const uchar* row64, float scale, global const uchar* mean128, float m_f,
    int lane, __local const half* cb, __local half vt_slm[256][16], int sg_row)
{
    const uint2 lo2 = ((global const uint2*)row64)[lane];
    const uint hi = intel_sub_group_shuffle(lo2.x, (lane + 1) & 7);
    const ulong s0 = ((ulong)lo2.y << 32) | (ulong)lo2.x;
    const ulong s1 = ((ulong)hi    << 32) | (ulong)lo2.y;
    const uint4 pk = ((global const uint4*)mean128)[lane];
    const int d0 = lane * 32;
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.x >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + j][sg_row] = (half)fma((float)cb[(uint)((s0 >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.y >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 8 + j][sg_row] = (half)fma((float)cb[(uint)((s0 >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.z >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 16 + j][sg_row] = (half)fma((float)cb[(uint)((s1 >> (j * 2)) & 0x3FFu)], scale, mu);
    }
    for (int j = 0; j < 8; ++j) {
        const float mu = m_f * (float)((int)((pk.w >> (j * 4)) & 0x0Fu) - 8);
        vt_slm[d0 + 24 + j][sg_row] = (half)fma((float)cb[(uint)((s1 >> ((8 + j) * 2)) & 0x3FFu)], scale, mu);
    }
}

XMX_SG kernel void sealkv_causal_prefill_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const half* stage_k, global const half* stage_v,
    global const float* codebook,
    global const float* rht_signs,
    global const float* q, global const float* gate,
    global float* out,
    int stage_pos0, int old_M, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int T, int stage_stride, int stage_q_off)
{
    // q_slm[qh][pair_idx]: 32-byte aligned int8 per (qh, 2-dim pair), 8*128*32 = 32 KiB
    __local int8 q_slm[8][128];
    __local half k_slm[16][272];
    __local half vt_slm[256][16];
    __local float s_slm[8][2][8][16];
    __local half cb_slm[1024];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 3;   // 0..31
    const int lane = lid & 7;  // 0..7
    const int qh = sg >> 2;    // 0..7
    const int dq = sg & 3;     // 0..3 (d_base = 0, 64, 128, 192)
    const int d_base = dq << 6;
    const int kv = (int)get_group_id(0);
    const int t0 = (int)get_group_id(1) * 8;
    if (t0 >= T) return;
    const int nt = min(8, T - t0);
    const int h = kv * 8 + qh;

    const int kv_row = sg >> 1;  // 0..15
    const int kv_half = sg & 1;  // 0..1
    const int ld_d0 = (kv_half << 7) + (lane << 4); // 0,16,..,240

    if (old_M > 128) {
        for (int i = lid; i < 1024; i += 256) cb_slm[i] = (half)codebook[i];
    }

    // Load & pre-transpose 8 query tokens (pre-scaled by 1/sqrt(256) = 0.0625f) into int8 q_slm[qh][pair_idx]
    for (int kp = 0; kp < 4; ++kp) {
        const int pair_idx = (d_base >> 1) + (kp << 3) + lane;
        const int d_idx = pair_idx << 1;
        int8 qv = (int8)(0);
        #define LD_QPAIR(M_IDX, FIELD) if ((M_IDX) < nt) { \
            const ulong qo = ((ulong)(t0 + (M_IDX)) * 16 + h) * 256 + (ulong)d_idx; \
            qv.FIELD = as_int((half2)((half)(q[qo] * 0.0625f), (half)(q[qo + 1] * 0.0625f))); \
        }
        LD_QPAIR(0, s0) LD_QPAIR(1, s1) LD_QPAIR(2, s2) LD_QPAIR(3, s3)
        LD_QPAIR(4, s4) LD_QPAIR(5, s5) LD_QPAIR(6, s6) LD_QPAIR(7, s7)
        #undef LD_QPAIR
        q_slm[qh][pair_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float mx4 = -INFINITY, mx5 = -INFINITY, mx6 = -INFINITY, mx7 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;

    #define DO_ROW_SM_ACM(M_IDX, SFIELD, MX, SM, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        const int k0 = lane << 1; \
        const int k1 = k0 + 1; \
        const bool ok0 = (k0 < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + k0 <= (Q_BASE) + (M_IDX))); \
        const bool ok1 = (k1 < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + k1 <= (Q_BASE) + (M_IDX))); \
        const float sc0 = ok0 ? (s_slm[qh][0][M_IDX][k0] + s_slm[qh][1][M_IDX][k0]) : -INFINITY; \
        const float sc1 = ok1 ? (s_slm[qh][0][M_IDX][k1] + s_slm[qh][1][M_IDX][k1]) : -INFINITY; \
        const float bmax = sub_group_reduce_max(fmax(sc0, sc1)); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv0 = (ok0 && nm != -INFINITY) ? native_exp(sc0 - nm) : 0.0f; \
        const float pv1 = (ok1 && nm != -INFINITY) ? native_exp(sc1 - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv0 + pv1); \
        (MX) = nm; \
        p_mat.SFIELD = as_int((half2)((half)pv0, (half)pv1)); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
    }

    #define DO_PV_ACM(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&vt_slm[d_base + ((DB) << 3) + lane][0])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    #define XMX_ATTN_STEP_ACM(R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) { \
        float8 sp0 = (float8)(0.0f), sp1 = (float8)(0.0f); \
        for (int kb = 0; kb < 4; ++kb) { \
            const int d_off = d_base + (kb << 4); \
            const int8 a_q = q_slm[qh][(d_off >> 1) + lane]; \
            const int8 b_k0 = *((__local const int8*)(&k_slm[lane][d_off])); \
            const int8 b_k1 = *((__local const int8*)(&k_slm[8 + lane][d_off])); \
            sp0 = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k0, sp0); \
            sp1 = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k1, sp1); \
        } \
        if (dq < 2) { \
            s_slm[qh][dq][0][lane] = sp0.s0; s_slm[qh][dq][0][8 + lane] = sp1.s0; \
            s_slm[qh][dq][1][lane] = sp0.s1; s_slm[qh][dq][1][8 + lane] = sp1.s1; \
            s_slm[qh][dq][2][lane] = sp0.s2; s_slm[qh][dq][2][8 + lane] = sp1.s2; \
            s_slm[qh][dq][3][lane] = sp0.s3; s_slm[qh][dq][3][8 + lane] = sp1.s3; \
            s_slm[qh][dq][4][lane] = sp0.s4; s_slm[qh][dq][4][8 + lane] = sp1.s4; \
            s_slm[qh][dq][5][lane] = sp0.s5; s_slm[qh][dq][5][8 + lane] = sp1.s5; \
            s_slm[qh][dq][6][lane] = sp0.s6; s_slm[qh][dq][6][8 + lane] = sp1.s6; \
            s_slm[qh][dq][7][lane] = sp0.s7; s_slm[qh][dq][7][8 + lane] = sp1.s7; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (dq >= 2) { \
            const int slot = dq - 2; \
            s_slm[qh][slot][0][lane] += sp0.s0; s_slm[qh][slot][0][8 + lane] += sp1.s0; \
            s_slm[qh][slot][1][lane] += sp0.s1; s_slm[qh][slot][1][8 + lane] += sp1.s1; \
            s_slm[qh][slot][2][lane] += sp0.s2; s_slm[qh][slot][2][8 + lane] += sp1.s2; \
            s_slm[qh][slot][3][lane] += sp0.s3; s_slm[qh][slot][3][8 + lane] += sp1.s3; \
            s_slm[qh][slot][4][lane] += sp0.s4; s_slm[qh][slot][4][8 + lane] += sp1.s4; \
            s_slm[qh][slot][5][lane] += sp0.s5; s_slm[qh][slot][5][8 + lane] += sp1.s5; \
            s_slm[qh][slot][6][lane] += sp0.s6; s_slm[qh][slot][6][8 + lane] += sp1.s6; \
            s_slm[qh][slot][7][lane] += sp0.s7; s_slm[qh][slot][7][8 + lane] += sp1.s7; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        int8 p_mat; \
        DO_ROW_SM_ACM(0, s0, mx0, sm0, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM_ACM(1, s1, mx1, sm1, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM_ACM(2, s2, mx2, sm2, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM_ACM(3, s3, mx3, sm3, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM_ACM(4, s4, mx4, sm4, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM_ACM(5, s5, mx5, sm5, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM_ACM(6, s6, mx6, sm6, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_ROW_SM_ACM(7, s7, mx7, sm7, R_CNT, MASK_CAUSAL, KEY_BASE, Q_BASE) \
        DO_PV_ACM(0, o0) DO_PV_ACM(1, o1) DO_PV_ACM(2, o2) DO_PV_ACM(3, o3) \
        DO_PV_ACM(4, o4) DO_PV_ACM(5, o5) DO_PV_ACM(6, o6) DO_PV_ACM(7, o7) \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    #define LOAD_DENSE_KV16_ACM(K_PTR, V_PTR, VALID) { \
        if (VALID) { \
            const half8 k0 = vload8(0, (K_PTR)); \
            const half8 k1 = vload8(0, (K_PTR) + 8); \
            vstore8(k0, 0, &k_slm[kv_row][ld_d0]); \
            vstore8(k1, 0, &k_slm[kv_row][ld_d0 + 8]); \
            const half8 v0 = vload8(0, (V_PTR)); \
            const half8 v1 = vload8(0, (V_PTR) + 8); \
            vt_slm[ld_d0 +  0][kv_row] = v0.s0; vt_slm[ld_d0 +  1][kv_row] = v0.s1; \
            vt_slm[ld_d0 +  2][kv_row] = v0.s2; vt_slm[ld_d0 +  3][kv_row] = v0.s3; \
            vt_slm[ld_d0 +  4][kv_row] = v0.s4; vt_slm[ld_d0 +  5][kv_row] = v0.s5; \
            vt_slm[ld_d0 +  6][kv_row] = v0.s6; vt_slm[ld_d0 +  7][kv_row] = v0.s7; \
            vt_slm[ld_d0 +  8][kv_row] = v1.s0; vt_slm[ld_d0 +  9][kv_row] = v1.s1; \
            vt_slm[ld_d0 + 10][kv_row] = v1.s2; vt_slm[ld_d0 + 11][kv_row] = v1.s3; \
            vt_slm[ld_d0 + 12][kv_row] = v1.s4; vt_slm[ld_d0 + 13][kv_row] = v1.s5; \
            vt_slm[ld_d0 + 14][kv_row] = v1.s6; vt_slm[ld_d0 + 15][kv_row] = v1.s7; \
        } else { \
            for (int j = 0; j < 16; ++j) vt_slm[ld_d0 + j][kv_row] = (half)0.0f; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    // 1. Dense FP16 Sink: [0, min(128, stage_pos0))
    const int sink_end = min(128, stage_pos0);
    if (sink_end > 0) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = 0; r0 < sink_end; r0 += 16) {
            const int r_cnt = min(16, sink_end - r0);
            const ulong off = (ulong)(r0 + kv_row) * 256 + (ulong)ld_d0;
            LOAD_DENSE_KV16_ACM(sk + off, sv + off, kv_row < r_cnt)
            XMX_ATTN_STEP_ACM(r_cnt, false, 0, 0)
        }
    }

    // 2. Sealed CPTC Middle: [128, old_M) — 16x cooperative SG8 CPTC decode!
    if (old_M > 128) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        const int n_sealed = old_M - 128;
        for (int sr0 = 0; sr0 < n_sealed; sr0 += 16) {
            const int r_cnt = min(16, n_sealed - sr0);
            if (sg < r_cnt) {
                const int sr = sr0 + sg;
                const int blk = sr >> 4;
                if (bits_k == 4) cptc_decode_row_to_slm_b4_sg8(kc_base + (ulong)sr * 128, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                else cptc_decode_row_to_slm_b2_sg8(kc_base + (ulong)sr * 64, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                if (bits_v == 4) cptc_decode_row_to_vt_slm_b4_sg8(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
                else cptc_decode_row_to_vt_slm_b2_sg8(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
            } else if (sg < 16) {
                const int zd0 = lane * 32;
                for (int j = 0; j < 32; ++j) vt_slm[zd0 + j][sg] = (half)0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            XMX_ATTN_STEP_ACM(r_cnt, false, 0, 0)
        }
    }

    // 3. Dense FP16 Ring: [old_M, stage_pos0)
    if (stage_pos0 > old_M) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = old_M; r0 < stage_pos0; r0 += 16) {
            const int r_cnt = min(16, stage_pos0 - r0);
            const ulong slot = (ulong)((r0 + kv_row - 128) & 255);
            const ulong off = slot * 256 + (ulong)ld_d0;
            LOAD_DENSE_KV16_ACM(rk + off, rv + off, kv_row < r_cnt)
            XMX_ATTN_STEP_ACM(r_cnt, false, 0, 0)
        }
    }

    // 4. Dense FP16 Stage: [0, stage_q_off + t0 + nt) with causal mask s_kv <= stage_q_off + t0 + m
    {
        const int q_base = stage_q_off + t0;
        const int st_lim = q_base + nt;
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        for (int s0 = 0; s0 < st_lim; s0 += 16) {
            const int s_cnt = min(16, st_lim - s0);
            const ulong off = (ulong)(s0 + kv_row) * 256 + (ulong)ld_d0;
            LOAD_DENSE_KV16_ACM(stk + off, stv + off, kv_row < s_cnt)
            if (s0 + 15 <= q_base) {
                XMX_ATTN_STEP_ACM(16, false, 0, 0)
            } else {
                XMX_ATTN_STEP_ACM(s_cnt, true, s0, q_base)
            }
        }
    }

    #undef LOAD_DENSE_KV16_ACM
    #undef XMX_ATTN_STEP_ACM
    #undef DO_PV_ACM
    #undef DO_ROW_SM_ACM

    // Epilogue: reuse k_slm (>= 8 * 256 * 4 = 8192 bytes) to transpose o0..o7 -> inverse RHT + gate!
    __local float* obuf = ((__local float*)k_slm) + qh * 256;
    const int ep_d0 = lane * 32;
    float row_o[32];
    #define DO_EPILOGUE_ACM(M_IDX, SFIELD, SM) \
        if ((M_IDX) < nt) { \
            const float inv = ((SM) > 0.0f) ? (1.0f / (SM)) : 0.0f; \
            obuf[d_base +  0 + lane] = o0.SFIELD * inv; \
            obuf[d_base +  8 + lane] = o1.SFIELD * inv; \
            obuf[d_base + 16 + lane] = o2.SFIELD * inv; \
            obuf[d_base + 24 + lane] = o3.SFIELD * inv; \
            obuf[d_base + 32 + lane] = o4.SFIELD * inv; \
            obuf[d_base + 40 + lane] = o5.SFIELD * inv; \
            obuf[d_base + 48 + lane] = o6.SFIELD * inv; \
            obuf[d_base + 56 + lane] = o7.SFIELD * inv; \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (dq == 0) { \
                for (int j = 0; j < 32; ++j) row_o[j] = obuf[ep_d0 + j]; \
                fwht256_sg8(row_o, lane); \
                global const float* gk = gate + ((ulong)(t0 + (M_IDX)) * 16 + h) * 256 + ep_d0; \
                global float* ok = out + ((ulong)(t0 + (M_IDX)) * 16 + h) * 256 + ep_d0; \
                for (int j = 0; j < 32; ++j) ok[j] = (row_o[j] * rht_signs[ep_d0 + j]) / (1.0f + exp(-gk[j])); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        }

    DO_EPILOGUE_ACM(0, s0, sm0)
    DO_EPILOGUE_ACM(1, s1, sm1)
    DO_EPILOGUE_ACM(2, s2, sm2)
    DO_EPILOGUE_ACM(3, s3, sm3)
    DO_EPILOGUE_ACM(4, s4, sm4)
    DO_EPILOGUE_ACM(5, s5, sm5)
    DO_EPILOGUE_ACM(6, s6, sm6)
    DO_EPILOGUE_ACM(7, s7, sm7)
    #undef DO_EPILOGUE_ACM
}

XMX_SG kernel void sealkv_verify_splitk_sg16(
    global const half* sink_k, global const half* sink_v,
    global const half* ring_k, global const half* ring_v,
    global const uchar* k_codes, global const uchar* v_codes,
    global const half* k_scales, global const half* v_scales,
    global const uchar* k_mean_u, global const half* k_mean_s,
    global const uchar* v_mean_u, global const half* v_mean_s,
    global const half* stage_k, global const half* stage_v,
    global const float* codebook,
    global const float* q,
    int stage_pos0, int old_M, int max_sealed_rows, int max_blocks,
    int bits_k, int bits_v, int T, int stage_stride, int split_k,
    global float* terms_out, global float* terms_peak, global float* terms_mass)
{
    __local int8 q_slm[8][128];
    __local half k_slm[16][272];
    __local half vt_slm[256][16];
    __local float s_slm[8][2][8][16];
    __local half cb_slm[1024];

    const int lid = (int)get_local_id(0);
    const int sg = lid >> 3;
    const int lane = lid & 7;
    const int qh = sg >> 2;
    const int dq = sg & 3;
    const int d_base = dq << 6;
    const int kv = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    const int nt = min(8, T);
    const int h = kv * 8 + qh;

    const int kv_row = sg >> 1;
    const int kv_half = sg & 1;
    const int ld_d0 = (kv_half << 7) + (lane << 4);

    const int total_rows = stage_pos0 + nt;
    const int r_start = sealkv_split_boundary(total_rows, old_M, sp, split_k);
    const int r_end = sealkv_split_boundary(total_rows, old_M, sp + 1, split_k);

    if (r_start >= r_end) {
        if (dq == 0 && lane == 0) {
            for (int mi = 0; mi < nt; ++mi) {
                const int slot = (mi * split_k + sp) * 16 + h;
                terms_peak[slot] = -INFINITY;
                terms_mass[slot] = 0.0f;
            }
        }
        return;
    }

    const int seal_lo = max(r_start, 128);
    const int seal_hi = min(r_end, old_M);
    if (seal_hi > seal_lo) {
        for (int i = lid; i < 1024; i += 256) cb_slm[i] = (half)codebook[i];
    }

    for (int kp = 0; kp < 4; ++kp) {
        const int pair_idx = (d_base >> 1) + (kp << 3) + lane;
        const int d_idx = pair_idx << 1;
        int8 qv = (int8)(0);
        #define VLD_QPAIR(M_IDX, FIELD) if ((M_IDX) < nt) { \
            const ulong qo = ((ulong)(M_IDX) * 16 + h) * 256 + (ulong)d_idx; \
            qv.FIELD = as_int((half2)((half)(q[qo] * 0.0625f), (half)(q[qo + 1] * 0.0625f))); \
        }
        VLD_QPAIR(0, s0) VLD_QPAIR(1, s1) VLD_QPAIR(2, s2) VLD_QPAIR(3, s3)
        VLD_QPAIR(4, s4) VLD_QPAIR(5, s5) VLD_QPAIR(6, s6) VLD_QPAIR(7, s7)
        #undef VLD_QPAIR
        q_slm[qh][pair_idx] = qv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
    float mx4 = -INFINITY, mx5 = -INFINITY, mx6 = -INFINITY, mx7 = -INFINITY;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;

    #define VDO_ROW_SM_ACM(M_IDX, SFIELD, MX, SM, R_CNT, MASK_CAUSAL, KEY_BASE) { \
        const int k0 = lane << 1; \
        const int k1 = k0 + 1; \
        const bool ok0 = (k0 < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + k0 <= (M_IDX))); \
        const bool ok1 = (k1 < (R_CNT)) && (!(MASK_CAUSAL) || ((KEY_BASE) + k1 <= (M_IDX))); \
        const float sc0 = ok0 ? (s_slm[qh][0][M_IDX][k0] + s_slm[qh][1][M_IDX][k0]) : -INFINITY; \
        const float sc1 = ok1 ? (s_slm[qh][0][M_IDX][k1] + s_slm[qh][1][M_IDX][k1]) : -INFINITY; \
        const float bmax = sub_group_reduce_max(fmax(sc0, sc1)); \
        const float nm = fmax((MX), bmax); \
        const float alpha = ((MX) == -INFINITY || nm == -INFINITY) ? 0.0f : native_exp((MX) - nm); \
        const float pv0 = (ok0 && nm != -INFINITY) ? native_exp(sc0 - nm) : 0.0f; \
        const float pv1 = (ok1 && nm != -INFINITY) ? native_exp(sc1 - nm) : 0.0f; \
        (SM) = (SM) * alpha + sub_group_reduce_add(pv0 + pv1); \
        (MX) = nm; \
        p_mat.SFIELD = as_int((half2)((half)pv0, (half)pv1)); \
        o0.SFIELD *= alpha; o1.SFIELD *= alpha; o2.SFIELD *= alpha; o3.SFIELD *= alpha; \
        o4.SFIELD *= alpha; o5.SFIELD *= alpha; o6.SFIELD *= alpha; o7.SFIELD *= alpha; \
    }

    #define VDO_PV_ACM(DB, OACC) { \
        const int8 b_v = *((__local const int8*)(&vt_slm[d_base + ((DB) << 3) + lane][0])); \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(p_mat, b_v, (OACC)); \
    }

    #define VXMX_ATTN_STEP_ACM(R_CNT, MASK_CAUSAL, KEY_BASE) { \
        float8 sp0 = (float8)(0.0f), sp1 = (float8)(0.0f); \
        for (int kb = 0; kb < 4; ++kb) { \
            const int d_off = d_base + (kb << 4); \
            const int8 a_q = q_slm[qh][(d_off >> 1) + lane]; \
            const int8 b_k0 = *((__local const int8*)(&k_slm[lane][d_off])); \
            const int8 b_k1 = *((__local const int8*)(&k_slm[8 + lane][d_off])); \
            sp0 = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k0, sp0); \
            sp1 = intel_sub_group_f16_f16_matrix_mad_k16(a_q, b_k1, sp1); \
        } \
        if (dq < 2) { \
            s_slm[qh][dq][0][lane] = sp0.s0; s_slm[qh][dq][0][8 + lane] = sp1.s0; \
            s_slm[qh][dq][1][lane] = sp0.s1; s_slm[qh][dq][1][8 + lane] = sp1.s1; \
            s_slm[qh][dq][2][lane] = sp0.s2; s_slm[qh][dq][2][8 + lane] = sp1.s2; \
            s_slm[qh][dq][3][lane] = sp0.s3; s_slm[qh][dq][3][8 + lane] = sp1.s3; \
            s_slm[qh][dq][4][lane] = sp0.s4; s_slm[qh][dq][4][8 + lane] = sp1.s4; \
            s_slm[qh][dq][5][lane] = sp0.s5; s_slm[qh][dq][5][8 + lane] = sp1.s5; \
            s_slm[qh][dq][6][lane] = sp0.s6; s_slm[qh][dq][6][8 + lane] = sp1.s6; \
            s_slm[qh][dq][7][lane] = sp0.s7; s_slm[qh][dq][7][8 + lane] = sp1.s7; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (dq >= 2) { \
            const int slot = dq - 2; \
            s_slm[qh][slot][0][lane] += sp0.s0; s_slm[qh][slot][0][8 + lane] += sp1.s0; \
            s_slm[qh][slot][1][lane] += sp0.s1; s_slm[qh][slot][1][8 + lane] += sp1.s1; \
            s_slm[qh][slot][2][lane] += sp0.s2; s_slm[qh][slot][2][8 + lane] += sp1.s2; \
            s_slm[qh][slot][3][lane] += sp0.s3; s_slm[qh][slot][3][8 + lane] += sp1.s3; \
            s_slm[qh][slot][4][lane] += sp0.s4; s_slm[qh][slot][4][8 + lane] += sp1.s4; \
            s_slm[qh][slot][5][lane] += sp0.s5; s_slm[qh][slot][5][8 + lane] += sp1.s5; \
            s_slm[qh][slot][6][lane] += sp0.s6; s_slm[qh][slot][6][8 + lane] += sp1.s6; \
            s_slm[qh][slot][7][lane] += sp0.s7; s_slm[qh][slot][7][8 + lane] += sp1.s7; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        int8 p_mat; \
        VDO_ROW_SM_ACM(0, s0, mx0, sm0, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM_ACM(1, s1, mx1, sm1, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM_ACM(2, s2, mx2, sm2, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM_ACM(3, s3, mx3, sm3, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM_ACM(4, s4, mx4, sm4, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM_ACM(5, s5, mx5, sm5, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM_ACM(6, s6, mx6, sm6, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_ROW_SM_ACM(7, s7, mx7, sm7, R_CNT, MASK_CAUSAL, KEY_BASE) \
        VDO_PV_ACM(0, o0) VDO_PV_ACM(1, o1) VDO_PV_ACM(2, o2) VDO_PV_ACM(3, o3) \
        VDO_PV_ACM(4, o4) VDO_PV_ACM(5, o5) VDO_PV_ACM(6, o6) VDO_PV_ACM(7, o7) \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    #define VLOAD_DENSE_KV16_ACM(K_PTR, V_PTR, VALID) { \
        if (VALID) { \
            const half8 k0 = vload8(0, (K_PTR)); \
            const half8 k1 = vload8(0, (K_PTR) + 8); \
            vstore8(k0, 0, &k_slm[kv_row][ld_d0]); \
            vstore8(k1, 0, &k_slm[kv_row][ld_d0 + 8]); \
            const half8 v0 = vload8(0, (V_PTR)); \
            const half8 v1 = vload8(0, (V_PTR) + 8); \
            vt_slm[ld_d0 +  0][kv_row] = v0.s0; vt_slm[ld_d0 +  1][kv_row] = v0.s1; \
            vt_slm[ld_d0 +  2][kv_row] = v0.s2; vt_slm[ld_d0 +  3][kv_row] = v0.s3; \
            vt_slm[ld_d0 +  4][kv_row] = v0.s4; vt_slm[ld_d0 +  5][kv_row] = v0.s5; \
            vt_slm[ld_d0 +  6][kv_row] = v0.s6; vt_slm[ld_d0 +  7][kv_row] = v0.s7; \
            vt_slm[ld_d0 +  8][kv_row] = v1.s0; vt_slm[ld_d0 +  9][kv_row] = v1.s1; \
            vt_slm[ld_d0 + 10][kv_row] = v1.s2; vt_slm[ld_d0 + 11][kv_row] = v1.s3; \
            vt_slm[ld_d0 + 12][kv_row] = v1.s4; vt_slm[ld_d0 + 13][kv_row] = v1.s5; \
            vt_slm[ld_d0 + 14][kv_row] = v1.s6; vt_slm[ld_d0 + 15][kv_row] = v1.s7; \
        } else { \
            for (int j = 0; j < 16; ++j) vt_slm[ld_d0 + j][kv_row] = (half)0.0f; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    }

    const int sink_lo = r_start;
    const int sink_hi = min(r_end, min(128, stage_pos0));
    if (sink_hi > sink_lo) {
        global const half* sk = sink_k + (ulong)kv * 128 * 256;
        global const half* sv = sink_v + (ulong)kv * 128 * 256;
        for (int r0 = sink_lo; r0 < sink_hi; r0 += 16) {
            const int r_cnt = min(16, sink_hi - r0);
            const ulong off = (ulong)(r0 + kv_row) * 256 + (ulong)ld_d0;
            VLOAD_DENSE_KV16_ACM(sk + off, sv + off, kv_row < r_cnt)
            VXMX_ATTN_STEP_ACM(r_cnt, false, 0)
        }
    }

    if (seal_hi > seal_lo) {
        const ulong k_row_bytes = (bits_k == 4) ? 128ul : 64ul;
        const ulong v_row_bytes = (bits_v == 4) ? 128ul : 64ul;
        global const uchar* kc_base = k_codes + (ulong)kv * (ulong)max_sealed_rows * k_row_bytes;
        global const uchar* vc_base = v_codes + (ulong)kv * (ulong)max_sealed_rows * v_row_bytes;
        global const half* ks_base = k_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const half* vs_base = v_scales + (ulong)kv * (ulong)max_sealed_rows;
        global const uchar* kmu_base = k_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* kms_base = k_mean_s + (ulong)kv * (ulong)max_blocks;
        global const uchar* vmu_base = v_mean_u + (ulong)kv * (ulong)max_blocks * 128;
        global const half* vms_base = v_mean_s + (ulong)kv * (ulong)max_blocks;

        for (int r0 = seal_lo; r0 < seal_hi; r0 += 16) {
            const int r_cnt = min(16, seal_hi - r0);
            if (sg < r_cnt) {
                const int sr = (r0 - 128) + sg;
                const int blk = sr >> 4;
                if (bits_k == 4) cptc_decode_row_to_slm_b4_sg8(kc_base + (ulong)sr * 128, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                else cptc_decode_row_to_slm_b2_sg8(kc_base + (ulong)sr * 64, (float)ks_base[sr], kmu_base + (ulong)blk * 128, (float)kms_base[blk], lane, cb_slm, k_slm[sg]);
                if (bits_v == 4) cptc_decode_row_to_vt_slm_b4_sg8(vc_base + (ulong)sr * 128, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
                else cptc_decode_row_to_vt_slm_b2_sg8(vc_base + (ulong)sr * 64, (float)vs_base[sr], vmu_base + (ulong)blk * 128, (float)vms_base[blk], lane, cb_slm, vt_slm, sg);
            } else if (sg < 16) {
                const int zd0 = lane * 32;
                for (int j = 0; j < 32; ++j) vt_slm[zd0 + j][sg] = (half)0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            VXMX_ATTN_STEP_ACM(r_cnt, false, 0)
        }
    }

    const int ring_lo = max(r_start, old_M);
    const int ring_hi = min(r_end, stage_pos0);
    if (ring_hi > ring_lo) {
        global const half* rk = ring_k + (ulong)kv * 256 * 256;
        global const half* rv = ring_v + (ulong)kv * 256 * 256;
        for (int r0 = ring_lo; r0 < ring_hi; r0 += 16) {
            const int r_cnt = min(16, ring_hi - r0);
            const ulong slot = (ulong)((r0 + kv_row - 128) & 255);
            const ulong off = slot * 256 + (ulong)ld_d0;
            VLOAD_DENSE_KV16_ACM(rk + off, rv + off, kv_row < r_cnt)
            VXMX_ATTN_STEP_ACM(r_cnt, false, 0)
        }
    }

    const int st_lo = max(r_start, stage_pos0) - stage_pos0;
    const int st_hi = min(r_end, stage_pos0 + nt) - stage_pos0;
    if (st_hi > st_lo) {
        global const half* stk = stage_k + (ulong)kv * (ulong)stage_stride * 256;
        global const half* stv = stage_v + (ulong)kv * (ulong)stage_stride * 256;
        const int s_cnt = st_hi - st_lo;
        const ulong off = (ulong)(st_lo + kv_row) * 256 + (ulong)ld_d0;
        VLOAD_DENSE_KV16_ACM(stk + off, stv + off, kv_row < s_cnt)
        VXMX_ATTN_STEP_ACM(s_cnt, true, st_lo)
    }

    #undef VLOAD_DENSE_KV16_ACM
    #undef VXMX_ATTN_STEP_ACM
    #undef VDO_PV_ACM
    #undef VDO_ROW_SM_ACM

    #define VSTORE_TERM_ACM(M_IDX, SFIELD, MX, SM) \
        if ((M_IDX) < nt) { \
            const int slot = ((M_IDX) * split_k + sp) * 16 + h; \
            global float* dst = terms_out + (ulong)slot * 256 + d_base; \
            dst[ 0 + lane] = o0.SFIELD; \
            dst[ 8 + lane] = o1.SFIELD; \
            dst[16 + lane] = o2.SFIELD; \
            dst[24 + lane] = o3.SFIELD; \
            dst[32 + lane] = o4.SFIELD; \
            dst[40 + lane] = o5.SFIELD; \
            dst[48 + lane] = o6.SFIELD; \
            dst[56 + lane] = o7.SFIELD; \
            if (dq == 0 && lane == 0) { \
                terms_peak[slot] = (MX); \
                terms_mass[slot] = (SM); \
            } \
        }

    VSTORE_TERM_ACM(0, s0, mx0, sm0)
    VSTORE_TERM_ACM(1, s1, mx1, sm1)
    VSTORE_TERM_ACM(2, s2, mx2, sm2)
    VSTORE_TERM_ACM(3, s3, mx3, sm3)
    VSTORE_TERM_ACM(4, s4, mx4, sm4)
    VSTORE_TERM_ACM(5, s5, mx5, sm5)
    VSTORE_TERM_ACM(6, s6, mx6, sm6)
    VSTORE_TERM_ACM(7, s7, mx7, sm7)
    #undef VSTORE_TERM_ACM
}
#endif
