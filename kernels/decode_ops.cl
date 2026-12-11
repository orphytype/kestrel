SG16 kernel void hc_norm(global const float* x, global const float* w, global float* out, int per_stream) {
    __local float partial[16];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int stream = (int)get_group_id(0);
    global const float* xs = x + (ulong)stream * (ulong)per_stream;
    global const float* ws = w + (ulong)stream * (ulong)per_stream;
    global float* os = out + (ulong)stream * (ulong)per_stream;
    float sum = 0.0f;
    for (int j = lid; j < per_stream; j += 256) {
        const float v = xs[j];
        sum += v * v;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) partial[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 16; ++i) total += partial[i];
        partial[0] = rsqrt(total / (float)per_stream + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = partial[0];
    for (int j = lid; j < per_stream; j += 256) os[j] = xs[j] * inv * ws[j];
}

kernel void hc_prepare(global float* low, global float* inject, int n, int streams) {
    const int i = (int)get_global_id(0);
    if (i < n) {
        const float v = low[i] / (float)streams;
        low[i] = v / (1.0f + exp(-v));
    } else if (i < n + streams) {
        inject[i - n] *= 1.0f / (float)streams;
    }
}

kernel void hc_reduce(global const float* norm, global const float* gate, global float* out, int hidden, int streams) {
    const int j = (int)get_global_id(0);
    if (j >= hidden) return;
    float sum = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const int at = s * hidden + j;
        sum += norm[at] * (1.0f / (1.0f + exp(-gate[at])));
    }
    out[j] = sum / (float)streams;
}

SG16 kernel void hc_reduce_q8(global const float* norm, global const float* gate, global float* out,
                              global ActQ8_32* xq, int hidden, int streams) {
    const int b = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int j0 = b * 32 + lane;
    const int j1 = j0 + 16;
    if (j1 >= hidden) return;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const int a0 = s * hidden + j0;
        const int a1 = s * hidden + j1;
        sum0 += norm[a0] * (1.0f / (1.0f + exp(-gate[a0])));
        sum1 += norm[a1] * (1.0f / (1.0f + exp(-gate[a1])));
    }
    const float inv_s = 1.0f / (float)streams;
    const float v0 = sum0 * inv_s;
    const float v1 = sum1 * inv_s;
    out[j0] = v0;
    out[j1] = v1;

    const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = clamp((int)rint(v0 * inv), -127, 127);
    const int q1 = clamp((int)rint(v1 * inv), -127, 127);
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
    global ActQ8_32* dst = xq + b;
    if (lane < 4) {
        dst->q[lane] = pack4_s8(a0, a1, a2, a3);
        dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
    }
    if (lane == 0) {
        dst->d = d;
        dst->s = (float)qsum * d;
    }
}

kernel void gdn_conv(global float* qkv, global float* hist, global const float* coeff, int pos) {
    const int c = (int)get_global_id(0);
    const int width = 8192;
    const int ring = 3;
    float y = qkv[c] * coeff[c * 4 + 3];
    for (int k = 0; k < ring; ++k) y += coeff[c * 4 + k] * hist[((pos + k) % ring) * width + c];
    hist[(pos % ring) * width + c] = qkv[c];
    qkv[c] = y / (1.0f + exp(-y));
}

SG16 SG16 kernel void gdn_qk_norm(global float* qkv) {
    const int i = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (i >= 32) return;
    global float* q = qkv + i * 128;
    float sum = 0.0f;
    for (int j = lane; j < 128; j += 16) sum += q[j] * q[j];
    sum = sub_group_reduce_add(sum);
    const float inv = rsqrt(sum + 1e-6f);
    for (int j = lane; j < 128; j += 16) q[j] *= inv;
}

kernel void gdn_gates(global const float* a, global const float* dt,
                      global float* alpha, global float* beta) {
    const int i = (int)get_global_id(0);
    if (i >= 32) return;
    const float x = alpha[i] + dt[i];
    const float sp = fmax(x, 0.0f) + log(1.0f + exp(-fabs(x)));
    alpha[i] = exp(a[i] * sp);
    beta[i] = 1.0f / (1.0f + exp(-beta[i]));
}

SG16 SG16 kernel void gdn_post(global float* value, global const float* gate, global const float* norm) {
    const int h = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (h >= 32) return;
    global float* v = value + h * 128;
    float sum = 0.0f;
    for (int j = lane; j < 128; j += 16) sum += v[j] * v[j];
    sum = sub_group_reduce_add(sum);
    const float inv = rsqrt(sum / 128.0f + 1e-6f);
    for (int j = lane; j < 128; j += 16) {
        const float z = v[j] * inv * norm[j];
        v[j] = z * (1.0f / (1.0f + exp(-gate[h * 128 + j])));
    }
}

SG16 kernel void gdn_conv_qk_gates(global float* qkv, global float* hist, global const float* coeff,
                                   global const float* a, global const float* dt,
                                   global float* alpha, global float* beta, int pos) {
    const int sg_g = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (sg_g >= 64) return;
    const int width = 8192;
    const int ring = 3;
    const int base_c = sg_g * 128;
    const int p0 = (pos + 0) % ring;
    const int p1 = (pos + 1) % ring;
    const int p2 = (pos + 2) % ring;
    float vals[8];
    float sum_sq = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const int c = base_c + k * 16 + lane;
        const float cur = qkv[c];
        float y = cur * coeff[c * 4 + 3]
                + coeff[c * 4 + 0] * hist[p0 * width + c]
                + coeff[c * 4 + 1] * hist[p1 * width + c]
                + coeff[c * 4 + 2] * hist[p2 * width + c];
        hist[p0 * width + c] = cur;
        y = y / (1.0f + exp(-y));
        vals[k] = y;
        if (sg_g < 32) sum_sq += y * y;
    }
    if (sg_g < 32) {
        const float inv = rsqrt(sub_group_reduce_add(sum_sq) + 1e-6f);
        for (int k = 0; k < 8; ++k) qkv[base_c + k * 16 + lane] = vals[k] * inv;
    } else {
        for (int k = 0; k < 8; ++k) qkv[base_c + k * 16 + lane] = vals[k];
    }
    if (sg_g == 0) {
        for (int k = 0; k < 2; ++k) {
            const int i = k * 16 + lane;
            const float x = alpha[i] + dt[i];
            const float sp = fmax(x, 0.0f) + log(1.0f + exp(-fabs(x)));
            alpha[i] = exp(a[i] * sp);
            beta[i] = 1.0f / (1.0f + exp(-beta[i]));
        }
    }
}

SG16 kernel void gdn_post_q8(global float* value, global const float* gate, global const float* norm,
                             global ActQ8_32* xq) {
    const int h = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (h >= 32) return;
    global float* v = value + h * 128;
    global const float* g_ptr = gate + h * 128;
    float sum = 0.0f;
    for (int j = lane; j < 128; j += 16) sum += v[j] * v[j];
    sum = sub_group_reduce_add(sum);
    const float inv_rms = rsqrt(sum / 128.0f + 1e-6f);
    const int base = (lane & 3) * 4;
    for (int blk = 0; blk < 4; ++blk) {
        const int j0 = blk * 32 + lane;
        const int j1 = j0 + 16;
        const float z0 = v[j0] * inv_rms * norm[j0];
        const float z1 = v[j1] * inv_rms * norm[j1];
        const float o0 = z0 * (1.0f / (1.0f + exp(-g_ptr[j0])));
        const float o1 = z1 * (1.0f / (1.0f + exp(-g_ptr[j1])));
        v[j0] = o0;
        v[j1] = o1;

        const float amax = sub_group_reduce_max(fmax(fabs(o0), fabs(o1)));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(o0 * inv), -127, 127);
        const int q1 = clamp((int)rint(o1 * inv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);

        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        global ActQ8_32* dst = xq + h * 4 + blk;
        if (lane < 4) {
            dst->q[lane] = pack4_s8(a0, a1, a2, a3);
            dst->q[lane + 4] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0) {
            dst->d = d;
            dst->s = (float)qsum * d;
        }
    }
}

kernel void usm_probe(global const ulong* ptr_buf, global float* out) {
    global const float* p = (global const float*)(uintptr_t)ptr_buf[0];
    const int i = (int)get_global_id(0);
    out[i] = p[i];
}

kernel void usm_stream(global const ulong* ptr_buf, global float* out, int n) {
    global const float* p = (global const float*)(uintptr_t)ptr_buf[0];
    const int i = (int)get_global_id(0);
    const int stride = (int)get_global_size(0);
    float s = 0.0f;
    for (int k = i; k < n; k += stride) s += p[k];
    out[i] = s;
}

SG16 kernel void router_top8_sg16(global const float* logits, global const float* shared,
                                 global int* sel_ids, global float* sel_w) {
    const int m = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    global const float* row = logits + (ulong)m * 256;
    float vals[16];
    int idx[16];
    for (int i = 0; i < 16; ++i) {
        const int id = lane * 16 + i;
        vals[i] = row[id];
        idx[i] = id;
    }
    int top_id[8];
    float top_v[8];
    for (int k = 0; k < 8; ++k) {
        float best_v = -INFINITY;
        int best_i = 256;
        int best_slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (vals[i] > best_v) { best_v = vals[i]; best_i = idx[i]; best_slot = i; }
        }
        const float gmax = sub_group_reduce_max(best_v);
        const int winner_id = sub_group_reduce_min((best_v == gmax) ? best_i : 256);
        if (best_i == winner_id && best_slot >= 0) vals[best_slot] = -INFINITY;
        top_id[k] = winner_id;
        top_v[k] = gmax;
    }
    if (lane == 0) {
        const float mx = top_v[0];
        float total = 0.0f;
        for (int k = 0; k < 8; ++k) { top_v[k] = exp(top_v[k] - mx); total += top_v[k]; }
        const float inv = 1.0f / total;
        global int* o_id = sel_ids + (ulong)m * 9;
        global float* o_w = sel_w + (ulong)m * 9;
        for (int k = 0; k < 8; ++k) { o_id[k] = top_id[k]; o_w[k] = top_v[k] * inv; }
        o_id[8] = 256;
        o_w[8] = 1.0f / (1.0f + exp(-shared[m]));
    }
}

// Fused speculative-verify top-8 router + ActQ8_32 Host-USM copy + system-scope atomic mailbox release:
// Replaces 4 Level Zero commands + WDDM copySync per layer with 1 single 1-WG kernel & 1-2us spin wakeup!
// Grid: 1 WG, local = m * 16 (m <= 16).
SG16 kernel void router_top8_verify_mb_sg16(
    global const float* logits,
    global const float* shared,
    global const uint* act_xq,
    global uchar* host_mb,
    global uint* host_act,
    uint xq_u32_cnt,
    uint expected_seq)
{
    const int ti = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const uint lid = (uint)get_local_id(0);
    const uint lsz = (uint)get_local_size(0);

    global const float* row = logits + (ulong)ti * 256;
    float vals[16];
    int idx[16];
    for (int i = 0; i < 16; ++i) {
        const int id = lane * 16 + i;
        vals[i] = row[id];
        idx[i] = id;
    }
    int top_id[8];
    float top_v[8];
    for (int k = 0; k < 8; ++k) {
        float best_v = -INFINITY;
        int best_i = 256;
        int best_slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (vals[i] > best_v) { best_v = vals[i]; best_i = idx[i]; best_slot = i; }
        }
        const float gmax = sub_group_reduce_max(best_v);
        const int winner_id = sub_group_reduce_min((best_v == gmax) ? best_i : 256);
        if (best_i == winner_id && best_slot >= 0) vals[best_slot] = -INFINITY;
        top_id[k] = winner_id;
        top_v[k] = gmax;
    }
    if (lane == 0) {
        const float mx = top_v[0];
        float total = 0.0f;
        for (int k = 0; k < 8; ++k) { top_v[k] = exp(top_v[k] - mx); total += top_v[k]; }
        const float inv = 1.0f / total;
        global int* o_id = ((global int*)host_mb) + (ulong)ti * 9;
        global float* o_w = ((global float*)(host_mb + 512)) + (ulong)ti * 9;
        for (int k = 0; k < 8; ++k) { o_id[k] = top_id[k]; o_w[k] = top_v[k] * inv; }
        o_id[8] = 256;
        o_w[8] = 1.0f / (1.0f + exp(-shared[ti]));
    }
    for (uint i = lid; i < xq_u32_cnt; i += lsz) {
        host_act[i] = act_xq[i];
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (lid == 0) {
        atomic_store_explicit((volatile global atomic_uint*)(host_mb + 2752), expected_seq, memory_order_release, memory_scope_all_svm_devices);
    }
}

SG16 kernel void moe_gu_idx_dp4a(global const Expert* table, global const int* sel_ids,
                                global const ActQ8_32* xq, global const uchar* grid, global float* hidden) {
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint route = j >> 9;
    const Expert e = table[sel_ids[route]];
    const uint row = j & 511;
    const float gate = dot_codec(e.gate, row, xq, grid, 2048, lane);
    const float up = dot_codec(e.up, row, xq, grid, 2048, lane);
    if (lane == 0) hidden[j] = gate * up / (1.0f + exp(-gate));
}

SG16 kernel void moe_dn_idx_dp4a(global const Expert* table, global const int* sel_ids, global const float* sel_w,
                                global const ActQ8_32* hq, global const uchar* grid, global float* partial) {
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint route = j >> 11;
    const Expert e = table[sel_ids[route]];
    const float y = dot_codec(e.down, j & 2047, hq + route * 16, grid, 512, lane);
    if (lane == 0) partial[j] = y * sel_w[route];
}

kernel void usm_check(global const ulong* ptr_buf, global int* bad, int n) {
    global const uchar* p = (global const uchar*)(uintptr_t)ptr_buf[0];
    const int i = (int)get_global_id(0);
    const int stride = (int)get_global_size(0);
    int local_bad = 0;
    for (int k = i; k < n; k += stride) if (p[k] != (uchar)(k & 0xFF)) local_bad = 1;
    if (local_bad) atomic_add(bad, 1);
}

SG16 kernel void hc_norm_q8(global const float* x, global const float* w, global float* out,
                           global ActQ8_32* xq, int per_stream) {
    __local float partial[16];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int stream = (int)get_group_id(0);
    global const float* xs = x + (ulong)stream * (ulong)per_stream;
    global const float* ws = w + (ulong)stream * (ulong)per_stream;
    global float* os = out + (ulong)stream * (ulong)per_stream;
    float sum = 0.0f;
    for (int j = lid; j < per_stream; j += 256) {
        const float v = xs[j];
        sum += v * v;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) partial[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 16; ++i) total += partial[i];
        partial[0] = rsqrt(total / (float)per_stream + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = partial[0];
    for (int j = lid; j < per_stream; j += 256) os[j] = xs[j] * inv * ws[j];
    barrier(CLK_GLOBAL_MEM_FENCE);

    const int blocks = per_stream >> 5;
    const int nsub = (int)get_local_size(0) >> 4;
    for (int b = sg; b < blocks; b += nsub)
        quant32(os + (ulong)b * 32, xq + (ulong)stream * blocks + b, lane);
}

SG16 kernel void hc_scatter_norm_q8(global float* x, global const float* upd, global const float* inj,
                                   global const float* w, global float* out,
                                   global ActQ8_32* xq, int per_stream) {
    __local float partial[16];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int stream = (int)get_group_id(0);
    global float* xs = x + (ulong)stream * (ulong)per_stream;
    global const float* ws = w + (ulong)stream * (ulong)per_stream;
    global float* os = out + (ulong)stream * (ulong)per_stream;
    const float sc = 2.0f / (1.0f + exp(-inj[stream]));
    float sum = 0.0f;
    for (int j = lid; j < per_stream; j += 256) {
        const float v = fma(upd[j], sc, xs[j]);
        xs[j] = v;
        sum += v * v;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) partial[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 16; ++i) total += partial[i];
        partial[0] = rsqrt(total / (float)per_stream + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = partial[0];
    for (int j = lid; j < per_stream; j += 256) os[j] = xs[j] * inv * ws[j];
    barrier(CLK_GLOBAL_MEM_FENCE);
    const int blocks = per_stream >> 5;
    const int nsub = (int)get_local_size(0) >> 4;
    for (int b = sg; b < blocks; b += nsub)
        quant32(os + (ulong)b * 32, xq + (ulong)stream * blocks + b, lane);
}

SG16 kernel void hc_prepare_q8(global float* low, global float* inject, global ActQ8_32* lq, int n, int streams) {
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int total = n + streams;
    for (int i = lid; i < total; i += (int)get_local_size(0)) {
        if (i < n) {
            const float v = low[i] / (float)streams;
            low[i] = v / (1.0f + exp(-v));
        } else {
            inject[i - n] *= 1.0f / (float)streams;
        }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    const int blocks = n >> 5;
    const int nsub = (int)get_local_size(0) >> 4;
    for (int b = sg; b < blocks; b += nsub) quant32(low + (ulong)b * 32, lq + b, lane);
}

SG16 kernel void qsa_exact_sg16(global const uchar* kbuf, global const uchar* vbuf,
                               global const float* q, global const float* gate,
                               global float* out, int pos, int q_per_kv, int rows, int D) {
    const int h = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int kv = h / q_per_kv;
    const int stride = (D >> 5) * 18;
    global const uchar* kr = kbuf + ((ulong)kv * rows) * stride;
    global const uchar* vr = vbuf + ((ulong)kv * rows) * stride;
    const int d0 = lane * 16;
    const int blk = d0 >> 5;
    const int is_hi = lane & 1;
    const float scale = 1.0f / sqrt((float)D);
    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float m = -INFINITY, sum = 0.0f;
    for (int r = 0; r <= pos; ++r) {
        global const uchar* krow = kr + (ulong)r * stride + blk * 18;
        const float kd = ld_f16_al(krow);
        global const uchar* kq = krow + 2;
        float partial = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int qv = is_hi ? ((int)(kq[j] >> 4) - 8) : ((int)(kq[j] & 0x0Fu) - 8);
            partial += q[h * D + d0 + j] * ((float)qv * kd);
        }
        const float score = sub_group_reduce_add(partial) * scale;
        const float mn = fmax(m, score);
        const float c = (m == -INFINITY) ? 0.0f : exp(m - mn);
        const float w = exp(score - mn);
        sum = sum * c + w;
        m = mn;
        global const uchar* vrow = vr + (ulong)r * stride + blk * 18;
        const float vd = ld_f16_al(vrow);
        global const uchar* vq = vrow + 2;
        for (int j = 0; j < 16; ++j) {
            const int vv = is_hi ? ((int)(vq[j] >> 4) - 8) : ((int)(vq[j] & 0x0Fu) - 8);
            acc[j] = acc[j] * c + w * ((float)vv * vd);
        }
    }
    for (int j = 0; j < 16; ++j) {
        const int d = d0 + j;
        out[h * D + d] = acc[j] / sum * (1.0f / (1.0f + exp(-gate[h * D + d])));
    }
}

SG16 kernel void qsa_packets_sg16(global const uchar* kc_in, global const uchar* vc_in,
                                 global const uchar* tab,
                                 global const float* q, global const uint* rows,
                                 int n_rows, int pos, int chunk_rows, int q_per_kv, int D,
                                 int kc_stride, int vc_stride,
                                 global float* out, global float* peak, global float* mass) {
    const int h = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int kv = h / q_per_kv;
    const int slot = D * D + 14 * D + 4;
    global const uchar* kc = kc_in + (ulong)kv * (ulong)kc_stride;
    global const uchar* vc = vc_in + (ulong)kv * (ulong)vc_stride;

    global const char* kinv = (global const char*)(tab + (ulong)kv * 2 * slot);
    global const float* kaux = (global const float*)(kinv + D * D);
    const uint kcount = *((global const uint*)(kinv + D * D + 12 * D));
    global const ushort* kfield = (global const ushort*)(kinv + D * D + 12 * D + 4);

    global const char* vinv = kinv + slot;
    global const float* vaux = (global const float*)(vinv + D * D);
    const uint vcount = *((global const uint*)(vinv + D * D + 12 * D));
    global const ushort* vfield = (global const ushort*)(vinv + D * D + 12 * D + 4);

    const int c0 = lane * 16;

    int kpack[16], vpack[16];
    for (int j = 0; j < 16; ++j) {
        const int c = c0 + j;
        kpack[j] = ((int)kfield[c] << 8) | (int)kaux[2 * D + c];
        vpack[j] = ((int)vfield[c] << 8) | (int)vaux[2 * D + c];
    }

    float kp[16];
    for (int j = 0; j < 16; ++j) kp[j] = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float qi = q[h * D + i];
        for (int j = 0; j < 16; ++j) kp[j] += qi * (float)kinv[i * D + c0 + j];
    }
    for (int j = 0; j < 16; ++j) kp[j] *= kaux[c0 + j];
    float mu = 0.0f;
    for (int i = c0; i < c0 + 16; ++i) mu += q[h * D + i] * kaux[D + i];
    mu = sub_group_reduce_add(mu);

    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const float scale = 1.0f / sqrt((float)D);

    for (int t = 0; t < n_rows; ++t) {
        const int row = (int)rows[t];
        if (row < 4 || pos - row < 128) continue;
        const int r = row % chunk_rows;
        const int kbase = (r >> 4) * (int)kcount * 16 + (r & 15);
        float partial = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int bits = kpack[j] & 0xFF;
            const uchar raw = kc[kbase + ((kpack[j] >> 8) >> 3) * 16];
            const float code = (float)((raw >> ((kpack[j] >> 8) & 7)) & ((1 << bits) - 1))
                             + 0.5f - (float)(1 << (bits ? bits - 1 : 0));
            partial += kp[j] * code;
        }
        const float score = (mu + sub_group_reduce_add(partial)) * scale;
        const float mn = fmax(m, score);
        const float old = (m == -INFINITY) ? 0.0f : exp(m - mn);
        const float w = exp(score - mn);
        l = l * old + w;
        const int vbase = (r >> 4) * (int)vcount * 16 + (r & 15);
        for (int j = 0; j < 16; ++j) {
            const int bits = vpack[j] & 0xFF;
            const uchar raw = vc[vbase + ((vpack[j] >> 8) >> 3) * 16];
            const float code = (float)((raw >> ((vpack[j] >> 8) & 7)) & ((1 << bits) - 1))
                             + 0.5f - (float)(1 << (bits ? bits - 1 : 0));
            acc[j] = acc[j] * old + w * code;
        }
        m = mn;
    }

    __local float wv[256];
    for (int j = 0; j < 16; ++j) wv[c0 + j] = acc[j] * vaux[c0 + j];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = 0; j < 16; ++j) {
        const int y = c0 + j;
        float s = l * vaux[D + y];
        for (int c = 0; c < D; ++c) s += wv[c] * (float)vinv[c * D + y];
        out[h * D + y] = s;
    }
    if (lane == 0) {
        peak[h] = m;
        mass[h] = l;
    }
}

SG16 kernel void qsa_exact_rows_sg16(global const uchar* kbuf, global const uchar* vbuf,
                                    global const float* q, global const uint* rows, int n_rows,
                                    int q_per_kv, int D, int ring, int sink, int cap, int map,
                                    global float* out, global float* peak, global float* mass) {
    const int h = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int kv = h / q_per_kv;
    const int stride = (D >> 5) * 34;
    global const uchar* kr = kbuf + ((ulong)kv * (ulong)cap) * stride;
    global const uchar* vr = vbuf + ((ulong)kv * (ulong)cap) * stride;
    const int d0 = lane * 16;
    const int blk = d0 >> 5;
    const int off = d0 & 31;
    const float scale = 1.0f / sqrt((float)D);
    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float m = -INFINITY, sum = 0.0f;
    for (int t = 0; t < n_rows; ++t) {
        const int row = (int)rows[t];
        const int r = (map == 0) ? ((row < sink) ? row : sink + (row % ring)) : (row % cap);
        global const uchar* krow = kr + (ulong)r * stride + blk * 34;
        const float kd = ld_f16_al(krow);
        global const char* kq = (global const char*)(krow + 2);
        float partial = 0.0f;
        for (int j = 0; j < 16; ++j) partial += q[h * D + d0 + j] * ((float)kq[off + j] * kd);
        const float score = sub_group_reduce_add(partial) * scale;
        const float mn = fmax(m, score);
        const float c = (m == -INFINITY) ? 0.0f : exp(m - mn);
        const float w = exp(score - mn);
        sum = sum * c + w;
        m = mn;
        global const uchar* vrow = vr + (ulong)r * stride + blk * 34;
        const float vd = ld_f16_al(vrow);
        global const char* vq = (global const char*)(vrow + 2);
        for (int j = 0; j < 16; ++j) acc[j] = acc[j] * c + w * ((float)vq[off + j] * vd);
    }
    for (int j = 0; j < 16; ++j) out[h * D + d0 + j] = acc[j];
    if (lane == 0) {
        peak[h] = m;
        mass[h] = sum;
    }
}

SG16 kernel void qsa_lse_merge_gate_sg16(global const float* terms_out, global const float* terms_peak,
                                        global const float* terms_mass, int n_terms,
                                        global const float* gate, global float* out, int D) {
    const int h = (int)get_group_id(0);
    const int H = (int)get_num_groups(0);
    const int lane = (int)get_sub_group_local_id();
    const int d0 = lane * 16;
    float mp = -INFINITY;
    for (int t = 0; t < n_terms; ++t) {
        if (terms_mass[t * H + h] <= 0.0f) continue;
        mp = fmax(mp, terms_peak[t * H + h]);
    }
    float total = 0.0f;
    for (int t = 0; t < n_terms; ++t) {
        const float ms = terms_mass[t * H + h];
        if (ms > 0.0f) total += ms * exp(terms_peak[t * H + h] - mp);
    }
    const float inv = (total > 0.0f) ? 1.0f / total : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const int d = d0 + j;
        float a = 0.0f;
        for (int t = 0; t < n_terms; ++t) {
            const float ms = terms_mass[t * H + h];
            if (ms > 0.0f) a += terms_out[(t * H + h) * D + d] * exp(terms_peak[t * H + h] - mp);
        }
        out[h * D + d] = a * inv * (1.0f / (1.0f + exp(-gate[h * D + d])));
    }
}

#define LINEAR_ROW_M2(KERNEL, DOT) \
SG16 kernel void KERNEL(global const uchar* W, global const ActQ8_32* Xq, global float* Y, \
                        int N, int K, ulong row_bytes) { \
    const int nsg = (int)get_local_size(0) >> 4; \
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15; \
    const int r = ((int)get_group_id(0) * nsg + sg) * 2; \
    if (r >= N) return; \
    const float s0 = DOT(W + (ulong)r * row_bytes, Xq, K, lane); \
    const float s1 = (r + 1 < N) ? DOT(W + (ulong)(r + 1) * row_bytes, Xq, K, lane) : 0.0f; \
    if (lane == 0) { \
        Y[r] = s0; \
        if (r + 1 < N) Y[r + 1] = s1; \
    } \
}

#define LINEAR_ROW_M2_SLM(KERNEL, DOT_SLM, DOT_GLB) \
SG16 kernel void KERNEL(global const uchar* W, global const ActQ8_32* Xq, global float* Y, \
                        int N, int K, ulong row_bytes) { \
    __local ActQ8_32 x_slm[256]; \
    const int lid = (int)get_local_id(0); \
    const int lsz = (int)get_local_size(0); \
    const int nsg = lsz >> 4; \
    const int sg = lid >> 4, lane = lid & 15; \
    const int r = ((int)get_group_id(0) * nsg + sg) * 2; \
    const int nb = K >> 5; \
    if (nb <= 256) { \
        for (int b = lid; b < nb; b += lsz) x_slm[b] = Xq[b]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (r >= N) return; \
        const float s0 = DOT_SLM(W + (ulong)r * row_bytes, x_slm, K, lane); \
        const float s1 = (r + 1 < N) ? DOT_SLM(W + (ulong)(r + 1) * row_bytes, x_slm, K, lane) : 0.0f; \
        if (lane == 0) { Y[r] = s0; if (r + 1 < N) Y[r + 1] = s1; } \
    } else { \
        if (r >= N) return; \
        const float s0 = DOT_GLB(W + (ulong)r * row_bytes, Xq, K, lane); \
        const float s1 = (r + 1 < N) ? DOT_GLB(W + (ulong)(r + 1) * row_bytes, Xq, K, lane) : 0.0f; \
        if (lane == 0) { Y[r] = s0; if (r + 1 < N) Y[r + 1] = s1; } \
    } \
}

LINEAR_ROW_M2(linear_q4k_m2_sg16, dot_q4k_row)
LINEAR_ROW_M2(linear_q5k_m2_sg16, dot_q5k_row)
LINEAR_ROW_M2(linear_q8_0_m2_sg16, dot_q8_0_row)
LINEAR_ROW_M2(linear_q6k_m2_sg16, dot_q6k_row)
LINEAR_ROW_M2(linear_iq4xs_m2_sg16, dot_iq4xs_row)
LINEAR_ROW_M2(linear_iq4nl_m2_sg16, dot_iq4nl_row)

SG16 kernel void linear_iq3s_m2_sg16(global const uchar* W, global const ActQ8_32* Xq,
                                     global const uchar* grid, global float* Y,
                                     int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = ((int)get_group_id(0) * nsg + sg) * 2;
    if (r >= N) return;
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    const float s0 = dot_iq3s_row(W + (ulong)r * row_bytes, Xq, gt, K >> 8, lane);
    const float s1 = (r + 1 < N) ? dot_iq3s_row(W + (ulong)(r + 1) * row_bytes, Xq, gt, K >> 8, lane) : 0.0f;
    if (lane == 0) { Y[r] = s0; if (r + 1 < N) Y[r + 1] = s1; }
}

SG16 kernel void linear_iq3xxs_m2_sg16(global const uchar* W, global const ActQ8_32* Xq,
                                       global const uchar* grid, global float* Y,
                                       int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = ((int)get_group_id(0) * nsg + sg) * 2;
    if (r >= N) return;
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    global const uchar* ks = grid + OFF_KSIGNS;
    const float s0 = dot_iq3xxs_row(W + (ulong)r * row_bytes, Xq, gt, ks, K >> 8, lane);
    const float s1 = (r + 1 < N) ? dot_iq3xxs_row(W + (ulong)(r + 1) * row_bytes, Xq, gt, ks, K >> 8, lane) : 0.0f;
    if (lane == 0) { Y[r] = s0; if (r + 1 < N) Y[r + 1] = s1; }
}

SG16 kernel void moe_merge_scatter(global const float* partial, global float* residual, global const float* inject) {
    const uint j = get_global_id(0);
    if (j >= 2048) return;
    float sum = 0.0f;
    for (uint id = 0; id < 9; ++id) sum += partial[id * 2048 + j];
    for (uint s = 0; s < 4; ++s) {
        const float w = 2.0f / (1.0f + exp(-inject[s]));
        residual[s * 2048 + j] += sum * w;
    }
}

SG16 kernel void ple_post_sg16(
    global float* residual,
    global float* key,
    global const float* value,
    global const float* norm_k,
    global const float* norm_q,
    global const float* norm_c,
    global const float* conv,
    global float* history,
    int pos)
{
    __local float partial[16];
    __local float gated_s[2048];
    const int s = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int at = s * 2048;

    float ss_k = 0.0f, ss_q = 0.0f;
    for (int j = lid; j < 2048; j += 256) {
        const float kv = key[at + j];
        const float hv = residual[at + j];
        ss_k += kv * kv;
        ss_q += hv * hv;
    }
    ss_k = sub_group_reduce_add(ss_k);
    if (lane == 0) partial[sg] = ss_k;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
        partial[0] = rsqrt(t / 2048.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_k = partial[0];

    ss_q = sub_group_reduce_add(ss_q);
    if (lane == 0) partial[sg] = ss_q;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
        partial[0] = rsqrt(t / 2048.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_q = partial[0];

    float d_acc = 0.0f;
    for (int j = lid; j < 2048; j += 256) {
        const float ks = key[at + j] * inv_k * norm_k[at + j];
        const float qs = residual[at + j] * inv_q * norm_q[at + j];
        d_acc += ks * qs;
    }
    d_acc = sub_group_reduce_add(d_acc);
    if (lane == 0) partial[sg] = d_acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float d = 0.0f; for (int i = 0; i < 16; ++i) d += partial[i];
        d /= sqrt(2048.0f);
        const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        const float score = sgn * sqrt(fmax(fabs(d), 1e-6f));
        partial[0] = 1.0f / (1.0f + exp(-score));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gate = partial[0];

    float ss_g = 0.0f;
    for (int j = lid; j < 2048; j += 256) {
        const float gv = gate * value[j];
        gated_s[j] = gv;
        ss_g += gv * gv;
    }
    ss_g = sub_group_reduce_add(ss_g);
    if (lane == 0) partial[sg] = ss_g;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
        partial[0] = rsqrt(t / 2048.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_g = partial[0];

    const int ring = 9;
    for (int j = lid; j < 2048; j += 256) {
        const int c = at + j;
        const float plain = gated_s[j];
        const float cur = plain * inv_g * norm_c[c];
        float res = cur * conv[c * 4 + 3];
        for (int t = 0; t < 3; ++t) {
            res += history[((pos + t * 3) % ring) * 8192 + c] * conv[c * 4 + t];
        }
        history[(pos % ring) * 8192 + c] = cur;
        residual[c] += plain + res / (1.0f + exp(-res));
    }
}

SG16 kernel void ple_post_batched_sg16(
    global float* residual_all,
    global float* key_all,
    global const float* val_all,
    global const float* norm_k,
    global const float* norm_q,
    global const float* norm_c,
    global const float* conv,
    global float* history,
    int pos0, int T)
{
    __local float partial[16];
    __local float gated_s[2048];
    const int s = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int at = s * 2048;
    const int ring = 9;

    for (int ti = 0; ti < T; ++ti) {
        const int pos = pos0 + ti;
        global float* residual = residual_all + (ulong)ti * 8192;
        global float* key = key_all + (ulong)ti * 8192;
        global const float* value = val_all + (ulong)ti * 2048;

        float ss_k = 0.0f, ss_q = 0.0f;
        for (int j = lid; j < 2048; j += 256) {
            const float kv = key[at + j];
            const float hv = residual[at + j];
            ss_k += kv * kv;
            ss_q += hv * hv;
        }
        ss_k = sub_group_reduce_add(ss_k);
        if (lane == 0) partial[sg] = ss_k;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
            partial[0] = rsqrt(t / 2048.0f + 1e-6f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_k = partial[0];

        ss_q = sub_group_reduce_add(ss_q);
        if (lane == 0) partial[sg] = ss_q;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
            partial[0] = rsqrt(t / 2048.0f + 1e-6f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_q = partial[0];

        float d_acc = 0.0f;
        for (int j = lid; j < 2048; j += 256) {
            const float ks = key[at + j] * inv_k * norm_k[at + j];
            const float qs = residual[at + j] * inv_q * norm_q[at + j];
            d_acc += ks * qs;
        }
        d_acc = sub_group_reduce_add(d_acc);
        if (lane == 0) partial[sg] = d_acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float d = 0.0f; for (int i = 0; i < 16; ++i) d += partial[i];
            d /= sqrt(2048.0f);
            const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
            const float score = sgn * sqrt(fmax(fabs(d), 1e-6f));
            partial[0] = 1.0f / (1.0f + exp(-score));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float gate = partial[0];

        float ss_g = 0.0f;
        for (int j = lid; j < 2048; j += 256) {
            const float gv = gate * value[j];
            gated_s[j] = gv;
            ss_g += gv * gv;
        }
        ss_g = sub_group_reduce_add(ss_g);
        if (lane == 0) partial[sg] = ss_g;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
            partial[0] = rsqrt(t / 2048.0f + 1e-6f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_g = partial[0];

        for (int j = lid; j < 2048; j += 256) {
            const int c = at + j;
            const float plain = gated_s[j];
            const float cur = plain * inv_g * norm_c[c];
            float res = cur * conv[c * 4 + 3];
            for (int t = 0; t < 3; ++t) {
                res += history[((pos + t * 3) % ring) * 8192 + c] * conv[c * 4 + t];
            }
            history[(pos % ring) * 8192 + c] = cur;
            residual[c] += plain + res / (1.0f + exp(-res));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Parallel 3-pass batched PLE post for prefill (T > 8): 512x more workgroups than serial ple_post_batched_sg16!
// Eliminates the 4.3s Layer-1 prefill stall on Alchemist (A770) and ~1-9s on 16K-128K prefill on B580.
// Pass 1: Grid = (4 streams, T tokens), local = 256. Overwrites key_all[ti] with cur[ti] and adds plain[ti] to residual_all[ti].
SG16 kernel void ple_norm_gate_batched_sg16(
    global float* residual_all,
    global float* key_all,
    global const float* val_all,
    global const float* norm_k,
    global const float* norm_q,
    global const float* norm_c,
    int T)
{
    __local float partial[16];
    __local float gated_s[2048];
    const int s = (int)get_group_id(0);
    const int ti = (int)get_group_id(1);
    if (ti >= T) return;
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int at = s * 2048;

    global float* residual = residual_all + (ulong)ti * 8192;
    global float* key = key_all + (ulong)ti * 8192;
    global const float* value = val_all + (ulong)ti * 2048;

    float ss_k = 0.0f, ss_q = 0.0f;
    for (int j = lid; j < 2048; j += 256) {
        const float kv = key[at + j];
        const float hv = residual[at + j];
        ss_k += kv * kv;
        ss_q += hv * hv;
    }
    ss_k = sub_group_reduce_add(ss_k);
    if (lane == 0) partial[sg] = ss_k;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
        partial[0] = rsqrt(t / 2048.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_k = partial[0];

    ss_q = sub_group_reduce_add(ss_q);
    if (lane == 0) partial[sg] = ss_q;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
        partial[0] = rsqrt(t / 2048.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_q = partial[0];

    float d_acc = 0.0f;
    for (int j = lid; j < 2048; j += 256) {
        const float ks = key[at + j] * inv_k * norm_k[at + j];
        const float qs = residual[at + j] * inv_q * norm_q[at + j];
        d_acc += ks * qs;
    }
    d_acc = sub_group_reduce_add(d_acc);
    if (lane == 0) partial[sg] = d_acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float d = 0.0f; for (int i = 0; i < 16; ++i) d += partial[i];
        d /= sqrt(2048.0f);
        const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        const float score = sgn * sqrt(fmax(fabs(d), 1e-6f));
        partial[0] = 1.0f / (1.0f + exp(-score));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gate = partial[0];

    float ss_g = 0.0f;
    for (int j = lid; j < 2048; j += 256) {
        const float gv = gate * value[j];
        gated_s[j] = gv;
        ss_g += gv * gv;
    }
    ss_g = sub_group_reduce_add(ss_g);
    if (lane == 0) partial[sg] = ss_g;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float t = 0.0f; for (int i = 0; i < 16; ++i) t += partial[i];
        partial[0] = rsqrt(t / 2048.0f + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_g = partial[0];

    for (int j = lid; j < 2048; j += 256) {
        const int c = at + j;
        const float plain = gated_s[j];
        key[c] = plain * inv_g * norm_c[c];
        residual[c] += plain;
    }
}

// Pass 2: Grid = (32, T), local = 256. Parallel 4-tap dilated causal conv1d (offsets 9, 6, 3, 0).
kernel void ple_conv_apply_batched(
    global float* residual_all,
    global const float* cur_all,
    global const float* conv,
    global const float* history,
    int pos0, int T)
{
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int ti = (int)get_group_id(1);
    if (c >= 8192 || ti >= T) return;
    const int pos = pos0 + ti;
    const float w0 = conv[c * 4 + 0];
    const float w1 = conv[c * 4 + 1];
    const float w2 = conv[c * 4 + 2];
    const float w3 = conv[c * 4 + 3];
    const float h0 = (ti >= 9) ? cur_all[(ulong)(ti - 9) * 8192 + c] : history[(pos % 9) * 8192 + c];
    const float h1 = (ti >= 6) ? cur_all[(ulong)(ti - 6) * 8192 + c] : history[((pos + 3) % 9) * 8192 + c];
    const float h2 = (ti >= 3) ? cur_all[(ulong)(ti - 3) * 8192 + c] : history[((pos + 6) % 9) * 8192 + c];
    const float h3 = cur_all[(ulong)ti * 8192 + c];
    const float res = h0 * w0 + h1 * w1 + h2 * w2 + h3 * w3;
    residual_all[(ulong)ti * 8192 + c] += res / (1.0f + exp(-res));
}

// Pass 3: Grid = (32), local = 256. Writes the last min(T, 9) tokens into history ring buffer.
kernel void ple_hist_update_batched(
    global const float* cur_all,
    global float* history,
    int pos0, int T)
{
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    if (c >= 8192) return;
    const int start_ti = (T > 9) ? (T - 9) : 0;
    for (int ti = start_ti; ti < T; ++ti) {
        history[((pos0 + ti) % 9) * 8192 + c] = cur_all[(ulong)ti * 8192 + c];
    }
}

SG16 kernel void qsa_prep_append_sg16(
    global const float* q_gate_in,
    global const float* k_in,
    global const float* v_in,
    global const float* q_norm,
    global const float* k_norm,
    global float* q_out,
    global float* gate_out,
    global uchar* k_cache,
    global uchar* v_cache,
    int pos, int rows)
{
    __local float ktmp[256];
    __local float vtmp[256];
    const int h = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const float rope_base = 10000000.0f;

    if (h < 16) {
        global const float* qsrc = q_gate_in + (ulong)h * 512;
        global const float* gsrc = qsrc + 256;
        float vals[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = lane * 16 + j;
            const float x = qsrc[d];
            vals[j] = x;
            ss += x * x;
            gate_out[h * 256 + d] = gsrc[d];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) / 256.0f + 1e-6f);
        for (int j = 0; j < 16; ++j) vals[j] *= inv * q_norm[lane * 16 + j];

        if (lane < 4) {
            for (int j = 0; j < 16; ++j) ktmp[lane * 16 + j] = vals[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float freq = pow(rope_base, -2.0f * (float)i / 64.0f);
                const float ang = (float)pos * freq;
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; ++j) {
            const int d = lane * 16 + j;
            q_out[h * 256 + d] = (d < 64) ? ktmp[d] : vals[j];
        }
    } else {
        const int kv = h - 16;
        global const float* ksrc = k_in + (ulong)kv * 256;
        global const float* vsrc = v_in + (ulong)kv * 256;
        float kval[16], vval[16];
        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int d = lane * 16 + j;
            kval[j] = ksrc[d];
            vval[j] = vsrc[d];
            ss += kval[j] * kval[j];
        }
        const float inv = rsqrt(sub_group_reduce_add(ss) / 256.0f + 1e-6f);
        for (int j = 0; j < 16; ++j) kval[j] *= inv * k_norm[lane * 16 + j];

        for (int j = 0; j < 16; ++j) {
            ktmp[lane * 16 + j] = kval[j];
            vtmp[lane * 16 + j] = vval[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 2) {
            for (int j = 0; j < 16; ++j) {
                const int i = lane * 16 + j;
                const float freq = pow(rope_base, -2.0f * (float)i / 64.0f);
                const float ang = (float)pos * freq;
                const float c = cos(ang), s = sin(ang);
                const float a = ktmp[i], b = ktmp[i + 32];
                ktmp[i] = a * c - b * s;
                ktmp[i + 32] = b * c + a * s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const ulong stride = 8 * 18;
        global uchar* kdst = k_cache + ((ulong)kv * rows + (ulong)pos) * stride;
        global uchar* vdst = v_cache + ((ulong)kv * rows + (ulong)pos) * stride;
        for (int blk = 0; blk < 8; ++blk) {
            const float ka = ktmp[blk * 32 + lane], kb = ktmp[blk * 32 + lane + 16];
            const float kamax = sub_group_reduce_max(fmax(fabs(ka), fabs(kb)));
            const half kd_h = (half)(kamax * (1.0f / 7.0f));
            const float kinv = (kamax > 0.0f && (float)kd_h > 0.0f) ? (1.0f / (float)kd_h) : 0.0f;
            if (lane == 0) *((global half*)(kdst + blk * 18)) = kd_h;
            const uchar kq0 = (uchar)(clamp((int)rint(ka * kinv), -8, 7) + 8);
            const uchar kq1 = (uchar)(clamp((int)rint(kb * kinv), -8, 7) + 8);
            kdst[blk * 18 + 2 + lane] = (kq0 & 0x0Fu) | ((kq1 & 0x0Fu) << 4);

            const float va = vtmp[blk * 32 + lane], vb = vtmp[blk * 32 + lane + 16];
            const float vamax = sub_group_reduce_max(fmax(fabs(va), fabs(vb)));
            const half vd_h = (half)(vamax * (1.0f / 7.0f));
            const float vinv = (vamax > 0.0f && (float)vd_h > 0.0f) ? (1.0f / (float)vd_h) : 0.0f;
            if (lane == 0) *((global half*)(vdst + blk * 18)) = vd_h;
            const uchar vq0 = (uchar)(clamp((int)rint(va * vinv), -8, 7) + 8);
            const uchar vq1 = (uchar)(clamp((int)rint(vb * vinv), -8, 7) + 8);
            vdst[blk * 18 + 2 + lane] = (vq0 & 0x0Fu) | ((vq1 & 0x0Fu) << 4);
        }
    }
}

// Full-width RMSNorm for Qwen4 MTP (enorm over hidden=2048, hnorm over full residual=8192 per llama.cpp #33778).
// Grid: 1 WG, local = 256 (16 subgroups of 16).
SG16 kernel void mtp_rms_norm_sg16(
    global const float* x,
    global const float* w,
    global float* out,
    int n)
{
    __local float sg_ss[16];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    float ss = 0.0f;
    for (int i = lid; i < n; i += 256) {
        const float v = x[i];
        ss += v * v;
    }
    ss = sub_group_reduce_add(ss);
    if (lane == 0) sg_ss[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (lane < 16) ? sg_ss[lane] : 0.0f;
    total = sub_group_reduce_add(total);
    const float inv = rsqrt(total / (float)n + 1e-6f);
    for (int i = lid; i < n; i += 256) {
        out[i] = x[i] * inv * w[i];
    }
}

// Broadcast-add e_proj[0..hidden] into each HC stream of dst[streams * hidden].
kernel void mtp_add_broadcast_f32(
    global float* dst,
    global const float* src,
    int hidden,
    int streams)
{
    const int i = (int)get_global_id(0);
    const int total = hidden * streams;
    if (i >= total) return;
    dst[i] += src[i % hidden];
}
