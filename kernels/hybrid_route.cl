typedef struct {
    int n_miss;
    int n_gpu;
    int pad0;
    int pad1;
    int miss_ids[8];
    float miss_w[8];
    int all_ids[8];
} HybridRoutePkt;

typedef struct {
    ulong cache_base;
    uint slot_stride;
    uint pad0;
    uint off[3];
    uint codec[3];
    uint mat_stride[3];
    uint pad1;
    Expert shared;
} LayerMoEInfo;

SG16 kernel void router_top8_hybrid_sg16(
    global const float* logits,
    global const float* shared_logit,
    global const short* slot_map,
    global const LayerMoEInfo* info,
    global Expert* out_experts,
    global HybridRoutePkt* out_pkt,
    global const uint* act_xq,
    global uchar* host_mb,
    uint xq_u32_cnt,
    uint expected_seq)
{
    const int lane = (int)get_sub_group_local_id();
    float vals[16];
    for (int i = 0; i < 16; ++i) {
        vals[i] = logits[lane * 16 + i];
    }
    int top_id[8];
    float top_v[8];
    for (int k = 0; k < 8; ++k) {
        float best_v = -INFINITY;
        int best_slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (vals[i] > best_v) { best_v = vals[i]; best_slot = i; }
        }
        const int best_i = (best_slot >= 0) ? (lane * 16 + best_slot) : 256;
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

        const LayerMoEInfo li = info[0];
        Expert sh = li.shared;
        sh.scale = 1.0f / (1.0f + exp(-shared_logit[0]));
        out_experts[0] = sh;

        int ng = 1;
        int nm = 0;
        for (int k = 0; k < 8; ++k) {
            const int eid = top_id[k];
            const float w = top_v[k] * inv;
            out_pkt->all_ids[k] = eid;
            const short slot = slot_map[eid];
            if (slot >= 0) {
                const ulong ebase = li.cache_base + (ulong)(uint)slot * (ulong)li.slot_stride;
                Expert e;
                e.gate.address = ebase + (ulong)li.off[0];
                e.gate.codec = li.codec[0];
                e.gate.stride = li.mat_stride[0];
                e.up.address = ebase + (ulong)li.off[1];
                e.up.codec = li.codec[1];
                e.up.stride = li.mat_stride[1];
                e.down.address = ebase + (ulong)li.off[2];
                e.down.codec = li.codec[2];
                e.down.stride = li.mat_stride[2];
                e.scale = w;
                e.padding = 0;
                out_experts[ng++] = e;
            } else {
                out_pkt->miss_ids[nm] = eid;
                out_pkt->miss_w[nm] = w;
                nm++;
            }
        }
        out_pkt->n_miss = nm;
        out_pkt->n_gpu = ng;
        out_pkt->pad0 = 0;
        out_pkt->pad1 = 0;

        ((global HybridRoutePkt*)host_mb)[0] = out_pkt[0];
    }
    const int nm_bcast = sub_group_broadcast(out_pkt->n_miss, 0);
    if (nm_bcast > 0) {
        global uint* dst_xq = (global uint*)(host_mb + 128);
        for (uint i = (uint)lane; i < xq_u32_cnt; i += 16u) {
            dst_xq[i] = act_xq[i];
        }
    }
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
    if (lane == 0) {
        atomic_store_explicit((volatile global atomic_uint*)(host_mb + 2752), expected_seq, memory_order_release, memory_scope_all_svm_devices);
    }
}

SG16 kernel void router_top8_resident_sg16(
    global const float* logits,
    global const float* shared_logit,
    global const LayerMoEInfo* info,
    global Expert* out_experts,
    global HybridRoutePkt* out_pkt)
{
    const int lane = (int)get_sub_group_local_id();
    float vals[16];
    for (int i = 0; i < 16; ++i) {
        vals[i] = logits[lane * 16 + i];
    }
    int top_id[8];
    float top_v[8];
    for (int k = 0; k < 8; ++k) {
        float best_v = -INFINITY;
        int best_slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (vals[i] > best_v) { best_v = vals[i]; best_slot = i; }
        }
        const int best_i = (best_slot >= 0) ? (lane * 16 + best_slot) : 256;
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

        const LayerMoEInfo li = info[0];
        Expert sh = li.shared;
        sh.scale = 1.0f / (1.0f + exp(-shared_logit[0]));
        out_experts[0] = sh;

        for (int k = 0; k < 8; ++k) {
            const int eid = top_id[k];
            const ulong ebase = li.cache_base + (ulong)(uint)eid * (ulong)li.slot_stride;
            Expert e;
            e.gate.address = ebase + (ulong)li.off[0];
            e.gate.codec = li.codec[0];
            e.gate.stride = li.mat_stride[0];
            e.up.address = ebase + (ulong)li.off[1];
            e.up.codec = li.codec[1];
            e.up.stride = li.mat_stride[1];
            e.down.address = ebase + (ulong)li.off[2];
            e.down.codec = li.codec[2];
            e.down.stride = li.mat_stride[2];
            e.scale = top_v[k] * inv;
            e.padding = 0;
            out_experts[k + 1] = e;
        }
        out_pkt->n_miss = 0;
        out_pkt->n_gpu = 9;
        out_pkt->pad0 = 0;
        out_pkt->pad1 = 0;
    }
}

#ifndef KESTREL_GRF256_ONLY
SG16 kernel void moe_gu_hybrid_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* xq,
    global const uchar* grid,
    global float* hidden)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 9;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 x_slm[64];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    for (int b = lid; b < 64; b += lsz) x_slm[b] = xq[b];
    const uint lane = get_sub_group_local_id();
    const Expert e = experts[route];
    const uint row = j & 511;
    if (e.gate.codec == 21u || e.up.codec == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        for (int i = lid; i < 512; i += lsz) g3s_slm[i] = gt[i];
    }
    if (e.gate.codec == 18u || e.up.codec == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        global const uchar* ks = grid + OFF_KSIGNS;
        for (int i = lid; i < 256; i += lsz) g3x_slm[i] = gt[i];
        for (int i = lid; i < 128; i += lsz) ks_slm[i] = ks[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e.gate.codec == 2u && e.up.codec == 2u) {
        global const uchar* wg = (global const uchar*)e.gate.address + (ulong)row * e.gate.stride;
        global const uchar* wu = (global const uchar*)e.up.address + (ulong)row * e.up.stride;
        global const uint4* qsg = (global const uint4*)wg;
        global const half* scg = (global const half*)(wg + 1024);
        global const uint4* qsu = (global const uint4*)wu;
        global const half* scu = (global const half*)(wu + 1024);
        float ag = 0.0f, au = 0.0f;
        for (int b = (int)lane; b < 64; b += 16) {
            const ActQ8_32 x = x_slm[b];
            const uint4 qg = qsg[b];
            int ig = __builtin_IB_dp4a_ss(0, (int)(qg.s0 & 0x0F0F0F0Fu), x.q[0]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s1 & 0x0F0F0F0Fu), x.q[1]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s2 & 0x0F0F0F0Fu), x.q[2]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s3 & 0x0F0F0F0Fu), x.q[3]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            ag += (float)scg[b] * ((float)ig * x.d - 8.0f * x.s);
            const uint4 qu = qsu[b];
            int iu = __builtin_IB_dp4a_ss(0, (int)(qu.s0 & 0x0F0F0F0Fu), x.q[0]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s1 & 0x0F0F0F0Fu), x.q[1]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s2 & 0x0F0F0F0Fu), x.q[2]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s3 & 0x0F0F0F0Fu), x.q[3]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            au += (float)scu[b] * ((float)iu * x.d - 8.0f * x.s);
        }
        const float gate = sub_group_reduce_add(ag);
        const float up = sub_group_reduce_add(au);
        if (lane == 0) hidden[j] = gate * up / (1.0f + exp(-gate));
        return;
    }
    const float gate = dot_codec_slm(e.gate, row, x_slm, xq, g3s_slm, g3x_slm, ks_slm, grid, 2048, (int)lane);
    const float up   = dot_codec_slm(e.up,   row, x_slm, xq, g3s_slm, g3x_slm, ks_slm, grid, 2048, (int)lane);
    if (lane == 0) hidden[j] = gate * up / (1.0f + exp(-gate));
}

SG16 kernel void moe_dn_hybrid_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* hq,
    global const uchar* grid,
    global float* partial)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 11;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 h_slm[16];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const uint lane = get_sub_group_local_id();
    const Expert e = experts[route];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    if (lid < 16) h_slm[lid] = hq[route * 16 + lid];
    if (e.down.codec == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        for (int i = lid; i < 512; i += lsz) g3s_slm[i] = gt[i];
    } else if (e.down.codec == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        global const uchar* ks = grid + OFF_KSIGNS;
        for (int i = lid; i < 256; i += lsz) g3x_slm[i] = gt[i];
        for (int i = lid; i < 128; i += lsz) ks_slm[i] = ks[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e.down.codec == 2u) {
        global const uchar* w = (global const uchar*)e.down.address + (ulong)(j & 2047) * e.down.stride;
        global const uint4* qs = (global const uint4*)w;
        global const half* sc = (global const half*)(w + 256);
        const uint4 q = qs[lane];
        const ActQ8_32 x = h_slm[lane];
        int id = __builtin_IB_dp4a_ss(0, (int)(q.s0 & 0x0F0F0F0Fu), x.q[0]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s1 & 0x0F0F0F0Fu), x.q[1]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s2 & 0x0F0F0F0Fu), x.q[2]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s3 & 0x0F0F0F0Fu), x.q[3]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
        const float y = sub_group_reduce_add((float)sc[lane] * ((float)id * x.d - 8.0f * x.s));
        if (lane == 0) partial[j] = y * e.scale;
        return;
    }
    const float y = dot_codec_slm(e.down, j & 2047, h_slm, hq + route * 16, g3s_slm, g3x_slm, ks_slm, grid, 512, (int)lane);
    if (lane == 0) partial[j] = y * e.scale;
}

SG16 kernel void moe_merge_scatter_hybrid(
    global const float* partial,
    global const HybridRoutePkt* pkt,
    global float* residual,
    global const float* inject)
{
    const uint j = get_global_id(0);
    if (j >= 2048) return;
    const int n_exp = pkt->n_gpu;
    float sum = 0.0f;
    for (int id = 0; id < n_exp; ++id) sum += partial[(ulong)id * 2048 + j];
    for (uint s = 0; s < 4; ++s) {
        const float w = 2.0f / (1.0f + exp(-inject[s]));
        residual[s * 2048 + j] += sum * w;
    }
}

// Lean XE2-only (q4_xe2 / q8_xe2) hybrid decode MoE kernels: ~150x smaller ISA (~200 lines vs 26k lines)
// and 2.3-6x smaller SLM (no dead IQ3 lookup tables), maximizing L1 I-cache & EU occupancy on Alchemist & Xe2.
SG16 kernel void moe_gu_hybrid_xe2_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* xq,
    global float* hidden)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 9;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 x_slm[64];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    for (int b = lid; b < 64; b += lsz) x_slm[b] = xq[b];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint lane = get_sub_group_local_id();
    const Expert e = experts[route];
    const uint row = j & 511;
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)row * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)row * e.up.stride;

    float ag = 0.0f, au = 0.0f;
    if (e.gate.codec == 2u && e.up.codec == 2u) {
        global const uint4* qsg = (global const uint4*)wg;
        global const half* scg = (global const half*)(wg + 1024);
        global const uint4* qsu = (global const uint4*)wu;
        global const half* scu = (global const half*)(wu + 1024);
        for (int b = (int)lane; b < 64; b += 16) {
            const ActQ8_32 x = x_slm[b];
            const uint4 qg = qsg[b];
            int ig = __builtin_IB_dp4a_ss(0, (int)(qg.s0 & 0x0F0F0F0Fu), x.q[0]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s1 & 0x0F0F0F0Fu), x.q[1]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s2 & 0x0F0F0F0Fu), x.q[2]);
            ig = __builtin_IB_dp4a_ss(ig, (int)(qg.s3 & 0x0F0F0F0Fu), x.q[3]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            ig = __builtin_IB_dp4a_ss(ig, (int)((qg.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            ag += (float)scg[b] * ((float)ig * x.d - 8.0f * x.s);
            const uint4 qu = qsu[b];
            int iu = __builtin_IB_dp4a_ss(0, (int)(qu.s0 & 0x0F0F0F0Fu), x.q[0]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s1 & 0x0F0F0F0Fu), x.q[1]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s2 & 0x0F0F0F0Fu), x.q[2]);
            iu = __builtin_IB_dp4a_ss(iu, (int)(qu.s3 & 0x0F0F0F0Fu), x.q[3]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            iu = __builtin_IB_dp4a_ss(iu, (int)((qu.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            au += (float)scu[b] * ((float)iu * x.d - 8.0f * x.s);
        }
    } else {
        global const int4* qsg = (global const int4*)wg;
        global const half* scg = (global const half*)(wg + 2048);
        global const int4* qsu = (global const int4*)wu;
        global const half* scu = (global const half*)(wu + 2048);
        for (int b = (int)lane; b < 64; b += 16) {
            const ActQ8_32 x = x_slm[b];
            const int4 g0 = qsg[2 * b], g1 = qsg[2 * b + 1];
            int ig = __builtin_IB_dp4a_ss(0, g0.s0, x.q[0]);
            ig = __builtin_IB_dp4a_ss(ig, g0.s1, x.q[1]);
            ig = __builtin_IB_dp4a_ss(ig, g0.s2, x.q[2]);
            ig = __builtin_IB_dp4a_ss(ig, g0.s3, x.q[3]);
            ig = __builtin_IB_dp4a_ss(ig, g1.s0, x.q[4]);
            ig = __builtin_IB_dp4a_ss(ig, g1.s1, x.q[5]);
            ig = __builtin_IB_dp4a_ss(ig, g1.s2, x.q[6]);
            ig = __builtin_IB_dp4a_ss(ig, g1.s3, x.q[7]);
            ag += (float)ig * ((float)scg[b] * x.d);
            const int4 u0 = qsu[2 * b], u1 = qsu[2 * b + 1];
            int iu = __builtin_IB_dp4a_ss(0, u0.s0, x.q[0]);
            iu = __builtin_IB_dp4a_ss(iu, u0.s1, x.q[1]);
            iu = __builtin_IB_dp4a_ss(iu, u0.s2, x.q[2]);
            iu = __builtin_IB_dp4a_ss(iu, u0.s3, x.q[3]);
            iu = __builtin_IB_dp4a_ss(iu, u1.s0, x.q[4]);
            iu = __builtin_IB_dp4a_ss(iu, u1.s1, x.q[5]);
            iu = __builtin_IB_dp4a_ss(iu, u1.s2, x.q[6]);
            iu = __builtin_IB_dp4a_ss(iu, u1.s3, x.q[7]);
            au += (float)iu * ((float)scu[b] * x.d);
        }
    }
    const float gate = sub_group_reduce_add(ag);
    const float up = sub_group_reduce_add(au);
    if (lane == 0) hidden[j] = gate * up / (1.0f + exp(-gate));
}

SG16 kernel void moe_dn_hybrid_xe2_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* hq,
    global float* partial)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 11;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 h_slm[16];
    const int lid = (int)get_local_id(0);
    if (lid < 16) h_slm[lid] = hq[route * 16 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint lane = get_sub_group_local_id();
    const Expert e = experts[route];
    global const uchar* w = (global const uchar*)e.down.address + (ulong)(j & 2047) * e.down.stride;
    const ActQ8_32 x = h_slm[lane];
    float acc;
    if (e.down.codec == 2u) {
        global const uint4* qs = (global const uint4*)w;
        global const half* sc = (global const half*)(w + 256);
        const uint4 q = qs[lane];
        int id = __builtin_IB_dp4a_ss(0, (int)(q.s0 & 0x0F0F0F0Fu), x.q[0]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s1 & 0x0F0F0F0Fu), x.q[1]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s2 & 0x0F0F0F0Fu), x.q[2]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s3 & 0x0F0F0F0Fu), x.q[3]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
        acc = (float)sc[lane] * ((float)id * x.d - 8.0f * x.s);
    } else {
        global const int4* qs = (global const int4*)w;
        global const half* sc = (global const half*)(w + 512);
        const int4 q0 = qs[2 * lane], q1 = qs[2 * lane + 1];
        int id = __builtin_IB_dp4a_ss(0, q0.s0, x.q[0]);
        id = __builtin_IB_dp4a_ss(id, q0.s1, x.q[1]);
        id = __builtin_IB_dp4a_ss(id, q0.s2, x.q[2]);
        id = __builtin_IB_dp4a_ss(id, q0.s3, x.q[3]);
        id = __builtin_IB_dp4a_ss(id, q1.s0, x.q[4]);
        id = __builtin_IB_dp4a_ss(id, q1.s1, x.q[5]);
        id = __builtin_IB_dp4a_ss(id, q1.s2, x.q[6]);
        id = __builtin_IB_dp4a_ss(id, q1.s3, x.q[7]);
        acc = (float)id * ((float)sc[lane] * x.d);
    }
    const float y = sub_group_reduce_add(acc);
    if (lane == 0) partial[j] = y * e.scale;
}

// Fused lean XE2 gate/up + Q8 activation quantizer:
// Grid: (n_routes * 16) workgroups, local = 256 (16 subgroups of 16).
// Each WG computes 32 consecutive rows (2 rows per subgroup) and quantizes them
// directly into one ActQ8_32 block in SLM, removing 40 quant_x_q8_32 launches/token.
SG16 kernel void moe_gu_hybrid_xe2_q8_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* xq,
    global ActQ8_32* hq)
{
    const uint gid = get_group_id(0);
    const uint route = gid >> 4;
    if ((int)route >= pkt->n_gpu) return;
    const uint blk = gid & 15u;
    const uint row_base = blk * 32u;

    __local ActQ8_32 x_slm[64];
    __local float h_slm[32];
    const int lid = (int)get_local_id(0);
    if (lid < 64) x_slm[lid] = xq[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint sg = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const Expert e = experts[route];
    const uint r0 = row_base + sg;
    const uint r1 = row_base + 16u + sg;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (e.gate.codec == 2u && e.up.codec == 2u) {
        global const uchar* wg0 = (global const uchar*)e.gate.address + (ulong)r0 * e.gate.stride;
        global const uchar* wu0 = (global const uchar*)e.up.address + (ulong)r0 * e.up.stride;
        global const uchar* wg1 = (global const uchar*)e.gate.address + (ulong)r1 * e.gate.stride;
        global const uchar* wu1 = (global const uchar*)e.up.address + (ulong)r1 * e.up.stride;
        global const uint4* qsg0 = (global const uint4*)wg0;
        global const half*  scg0 = (global const half*)(wg0 + 1024);
        global const uint4* qsu0 = (global const uint4*)wu0;
        global const half*  scu0 = (global const half*)(wu0 + 1024);
        global const uint4* qsg1 = (global const uint4*)wg1;
        global const half*  scg1 = (global const half*)(wg1 + 1024);
        global const uint4* qsu1 = (global const uint4*)wu1;
        global const half*  scu1 = (global const half*)(wu1 + 1024);
        for (int b = (int)lane; b < 64; b += 16) {
            const ActQ8_32 x = x_slm[b];
            const float xd = x.d, xs8 = 8.0f * x.s;

            const uint4 qg0 = qsg0[b];
            int ig0 = __builtin_IB_dp4a_ss(0, (int)(qg0.s0 & 0x0F0F0F0Fu), x.q[0]);
            ig0 = __builtin_IB_dp4a_ss(ig0, (int)(qg0.s1 & 0x0F0F0F0Fu), x.q[1]);
            ig0 = __builtin_IB_dp4a_ss(ig0, (int)(qg0.s2 & 0x0F0F0F0Fu), x.q[2]);
            ig0 = __builtin_IB_dp4a_ss(ig0, (int)(qg0.s3 & 0x0F0F0F0Fu), x.q[3]);
            ig0 = __builtin_IB_dp4a_ss(ig0, (int)((qg0.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            ig0 = __builtin_IB_dp4a_ss(ig0, (int)((qg0.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            ig0 = __builtin_IB_dp4a_ss(ig0, (int)((qg0.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            ig0 = __builtin_IB_dp4a_ss(ig0, (int)((qg0.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            ag0 += (float)scg0[b] * ((float)ig0 * xd - xs8);

            const uint4 qu0 = qsu0[b];
            int iu0 = __builtin_IB_dp4a_ss(0, (int)(qu0.s0 & 0x0F0F0F0Fu), x.q[0]);
            iu0 = __builtin_IB_dp4a_ss(iu0, (int)(qu0.s1 & 0x0F0F0F0Fu), x.q[1]);
            iu0 = __builtin_IB_dp4a_ss(iu0, (int)(qu0.s2 & 0x0F0F0F0Fu), x.q[2]);
            iu0 = __builtin_IB_dp4a_ss(iu0, (int)(qu0.s3 & 0x0F0F0F0Fu), x.q[3]);
            iu0 = __builtin_IB_dp4a_ss(iu0, (int)((qu0.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            iu0 = __builtin_IB_dp4a_ss(iu0, (int)((qu0.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            iu0 = __builtin_IB_dp4a_ss(iu0, (int)((qu0.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            iu0 = __builtin_IB_dp4a_ss(iu0, (int)((qu0.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            au0 += (float)scu0[b] * ((float)iu0 * xd - xs8);

            const uint4 qg1 = qsg1[b];
            int ig1 = __builtin_IB_dp4a_ss(0, (int)(qg1.s0 & 0x0F0F0F0Fu), x.q[0]);
            ig1 = __builtin_IB_dp4a_ss(ig1, (int)(qg1.s1 & 0x0F0F0F0Fu), x.q[1]);
            ig1 = __builtin_IB_dp4a_ss(ig1, (int)(qg1.s2 & 0x0F0F0F0Fu), x.q[2]);
            ig1 = __builtin_IB_dp4a_ss(ig1, (int)(qg1.s3 & 0x0F0F0F0Fu), x.q[3]);
            ig1 = __builtin_IB_dp4a_ss(ig1, (int)((qg1.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            ig1 = __builtin_IB_dp4a_ss(ig1, (int)((qg1.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            ig1 = __builtin_IB_dp4a_ss(ig1, (int)((qg1.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            ig1 = __builtin_IB_dp4a_ss(ig1, (int)((qg1.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            ag1 += (float)scg1[b] * ((float)ig1 * xd - xs8);

            const uint4 qu1 = qsu1[b];
            int iu1 = __builtin_IB_dp4a_ss(0, (int)(qu1.s0 & 0x0F0F0F0Fu), x.q[0]);
            iu1 = __builtin_IB_dp4a_ss(iu1, (int)(qu1.s1 & 0x0F0F0F0Fu), x.q[1]);
            iu1 = __builtin_IB_dp4a_ss(iu1, (int)(qu1.s2 & 0x0F0F0F0Fu), x.q[2]);
            iu1 = __builtin_IB_dp4a_ss(iu1, (int)(qu1.s3 & 0x0F0F0F0Fu), x.q[3]);
            iu1 = __builtin_IB_dp4a_ss(iu1, (int)((qu1.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            iu1 = __builtin_IB_dp4a_ss(iu1, (int)((qu1.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            iu1 = __builtin_IB_dp4a_ss(iu1, (int)((qu1.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            iu1 = __builtin_IB_dp4a_ss(iu1, (int)((qu1.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            au1 += (float)scu1[b] * ((float)iu1 * xd - xs8);
        }
    } else {
        global const uchar* wg0 = (global const uchar*)e.gate.address + (ulong)r0 * e.gate.stride;
        global const uchar* wu0 = (global const uchar*)e.up.address + (ulong)r0 * e.up.stride;
        global const uchar* wg1 = (global const uchar*)e.gate.address + (ulong)r1 * e.gate.stride;
        global const uchar* wu1 = (global const uchar*)e.up.address + (ulong)r1 * e.up.stride;
        global const int4* qsg0 = (global const int4*)wg0;
        global const half* scg0 = (global const half*)(wg0 + 2048);
        global const int4* qsu0 = (global const int4*)wu0;
        global const half* scu0 = (global const half*)(wu0 + 2048);
        global const int4* qsg1 = (global const int4*)wg1;
        global const half* scg1 = (global const half*)(wg1 + 2048);
        global const int4* qsu1 = (global const int4*)wu1;
        global const half* scu1 = (global const half*)(wu1 + 2048);
        for (int b = (int)lane; b < 64; b += 16) {
            const ActQ8_32 x = x_slm[b];
            const float xd = x.d;

            const int4 g0a = qsg0[2 * b], g0b = qsg0[2 * b + 1];
            int ig0 = __builtin_IB_dp4a_ss(0, g0a.s0, x.q[0]);
            ig0 = __builtin_IB_dp4a_ss(ig0, g0a.s1, x.q[1]);
            ig0 = __builtin_IB_dp4a_ss(ig0, g0a.s2, x.q[2]);
            ig0 = __builtin_IB_dp4a_ss(ig0, g0a.s3, x.q[3]);
            ig0 = __builtin_IB_dp4a_ss(ig0, g0b.s0, x.q[4]);
            ig0 = __builtin_IB_dp4a_ss(ig0, g0b.s1, x.q[5]);
            ig0 = __builtin_IB_dp4a_ss(ig0, g0b.s2, x.q[6]);
            ig0 = __builtin_IB_dp4a_ss(ig0, g0b.s3, x.q[7]);
            ag0 += (float)ig0 * ((float)scg0[b] * xd);

            const int4 u0a = qsu0[2 * b], u0b = qsu0[2 * b + 1];
            int iu0 = __builtin_IB_dp4a_ss(0, u0a.s0, x.q[0]);
            iu0 = __builtin_IB_dp4a_ss(iu0, u0a.s1, x.q[1]);
            iu0 = __builtin_IB_dp4a_ss(iu0, u0a.s2, x.q[2]);
            iu0 = __builtin_IB_dp4a_ss(iu0, u0a.s3, x.q[3]);
            iu0 = __builtin_IB_dp4a_ss(iu0, u0b.s0, x.q[4]);
            iu0 = __builtin_IB_dp4a_ss(iu0, u0b.s1, x.q[5]);
            iu0 = __builtin_IB_dp4a_ss(iu0, u0b.s2, x.q[6]);
            iu0 = __builtin_IB_dp4a_ss(iu0, u0b.s3, x.q[7]);
            au0 += (float)iu0 * ((float)scu0[b] * xd);

            const int4 g1a = qsg1[2 * b], g1b = qsg1[2 * b + 1];
            int ig1 = __builtin_IB_dp4a_ss(0, g1a.s0, x.q[0]);
            ig1 = __builtin_IB_dp4a_ss(ig1, g1a.s1, x.q[1]);
            ig1 = __builtin_IB_dp4a_ss(ig1, g1a.s2, x.q[2]);
            ig1 = __builtin_IB_dp4a_ss(ig1, g1a.s3, x.q[3]);
            ig1 = __builtin_IB_dp4a_ss(ig1, g1b.s0, x.q[4]);
            ig1 = __builtin_IB_dp4a_ss(ig1, g1b.s1, x.q[5]);
            ig1 = __builtin_IB_dp4a_ss(ig1, g1b.s2, x.q[6]);
            ig1 = __builtin_IB_dp4a_ss(ig1, g1b.s3, x.q[7]);
            ag1 += (float)ig1 * ((float)scg1[b] * xd);

            const int4 u1a = qsu1[2 * b], u1b = qsu1[2 * b + 1];
            int iu1 = __builtin_IB_dp4a_ss(0, u1a.s0, x.q[0]);
            iu1 = __builtin_IB_dp4a_ss(iu1, u1a.s1, x.q[1]);
            iu1 = __builtin_IB_dp4a_ss(iu1, u1a.s2, x.q[2]);
            iu1 = __builtin_IB_dp4a_ss(iu1, u1a.s3, x.q[3]);
            iu1 = __builtin_IB_dp4a_ss(iu1, u1b.s0, x.q[4]);
            iu1 = __builtin_IB_dp4a_ss(iu1, u1b.s1, x.q[5]);
            iu1 = __builtin_IB_dp4a_ss(iu1, u1b.s2, x.q[6]);
            iu1 = __builtin_IB_dp4a_ss(iu1, u1b.s3, x.q[7]);
            au1 += (float)iu1 * ((float)scu1[b] * xd);
        }
    }

    const float g0 = sub_group_reduce_add(ag0);
    const float u0 = sub_group_reduce_add(au0);
    const float g1 = sub_group_reduce_add(ag1);
    const float u1 = sub_group_reduce_add(au1);
    if (lane == 0) {
        h_slm[sg] = g0 * u0 / (1.0f + exp(-g0));
        h_slm[sg + 16u] = g1 * u1 / (1.0f + exp(-g1));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        const float v0 = h_slm[lane];
        const float v1 = h_slm[lane + 16u];
        const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(v0 * inv), -127, 127);
        const int q1 = clamp((int)rint(v1 * inv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);

        const int base = ((int)lane & 3) * 4;
        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        global ActQ8_32* dst = hq + route * 16u + blk;
        if (lane < 4u) {
            dst->q[lane] = pack4_s8(a0, a1, a2, a3);
            dst->q[lane + 4u] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0u) {
            dst->d = d;
            dst->s = d * (float)qsum;
        }
    }
}
#endif

#ifndef KESTREL_GRF256_ONLY
// Lean IQ3_S (+ Q8_0_XE2 shared) fused gate/up + Q8 activation quantizer for decode.
// Grid: (n_routes * 16) WGs, local = 256 (16 subgroups of 16).
SG16 kernel void moe_gu_hybrid_iq3s_q8_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* xq,
    global const uchar* grid,
    global ActQ8_32* hq)
{
    const uint gid = get_group_id(0);
    const uint route = gid >> 4;
    if ((int)route >= pkt->n_gpu) return;
    const uint blk = gid & 15u;
    const uint row_base = blk * 32u;

    __local ActQ8_32 x_slm[64];
    __local float h_slm[32];
    __local uint g3s_slm[512];
    const int lid = (int)get_local_id(0);
    if (lid < 64) x_slm[lid] = xq[lid];
    const Expert e = experts[route];
    if (e.gate.codec == 21u || e.up.codec == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        g3s_slm[lid] = gt[lid];
        g3s_slm[lid + 256] = gt[lid + 256];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint sg = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint r0 = row_base + sg;
    const uint r1 = row_base + 16u + sg;
    global const uchar* wg0 = (global const uchar*)e.gate.address + (ulong)r0 * e.gate.stride;
    global const uchar* wu0 = (global const uchar*)e.up.address + (ulong)r0 * e.up.stride;
    global const uchar* wg1 = (global const uchar*)e.gate.address + (ulong)r1 * e.gate.stride;
    global const uchar* wu1 = (global const uchar*)e.up.address + (ulong)r1 * e.up.stride;

    float g0, u0, g1, u1;
    if (e.gate.codec == 21u && e.up.codec == 21u) {
        g0 = dot_iq3s_slm(wg0, x_slm, g3s_slm, 8, (int)lane);
        u0 = dot_iq3s_slm(wu0, x_slm, g3s_slm, 8, (int)lane);
        g1 = dot_iq3s_slm(wg1, x_slm, g3s_slm, 8, (int)lane);
        u1 = dot_iq3s_slm(wu1, x_slm, g3s_slm, 8, (int)lane);
    } else {
        g0 = dot_q8xe2_slm(wg0, x_slm, 2048, (int)lane);
        u0 = dot_q8xe2_slm(wu0, x_slm, 2048, (int)lane);
        g1 = dot_q8xe2_slm(wg1, x_slm, 2048, (int)lane);
        u1 = dot_q8xe2_slm(wu1, x_slm, 2048, (int)lane);
    }

    if (lane == 0) {
        h_slm[sg] = g0 * u0 / (1.0f + exp(-g0));
        h_slm[sg + 16u] = g1 * u1 / (1.0f + exp(-g1));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        const float v0 = h_slm[lane];
        const float v1 = h_slm[lane + 16u];
        const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(v0 * inv), -127, 127);
        const int q1 = clamp((int)rint(v1 * inv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);
        const int base = ((int)lane & 3) * 4;
        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        global ActQ8_32* dst = hq + route * 16u + blk;
        if (lane < 4u) {
            dst->q[lane] = pack4_s8(a0, a1, a2, a3);
            dst->q[lane + 4u] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0u) {
            dst->d = d;
            dst->s = d * (float)qsum;
        }
    }
}

SG16 kernel void moe_dn_hybrid_iq3s_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* hq,
    global const uchar* grid,
    global float* partial)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 11;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 h_slm[16];
    __local uint g3s_slm[512];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    if (lid < 16) h_slm[lid] = hq[route * 16u + (uint)lid];
    const Expert e = experts[route];
    if (e.down.codec == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        for (int i = lid; i < 512; i += lsz) g3s_slm[i] = gt[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint lane = get_sub_group_local_id();
    global const uchar* w = (global const uchar*)e.down.address + (ulong)(j & 2047u) * e.down.stride;
    const float y = (e.down.codec == 21u)
        ? dot_iq3s_slm(w, h_slm, g3s_slm, 2, (int)lane)
        : dot_q8xe2_slm(w, h_slm, 512, (int)lane);
    if (lane == 0) partial[j] = y * e.scale;
}

// Lean IQ3_XXS (+ Q8_0_XE2 shared) fused gate/up + Q8 activation quantizer for decode.
SG16 kernel void moe_gu_hybrid_iq3xxs_q8_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* xq,
    global const uchar* grid,
    global ActQ8_32* hq)
{
    const uint gid = get_group_id(0);
    const uint route = gid >> 4;
    if ((int)route >= pkt->n_gpu) return;
    const uint blk = gid & 15u;
    const uint row_base = blk * 32u;

    __local ActQ8_32 x_slm[64];
    __local float h_slm[32];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const int lid = (int)get_local_id(0);
    if (lid < 64) x_slm[lid] = xq[lid];
    const Expert e = experts[route];
    if (e.gate.codec == 18u || e.up.codec == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        g3x_slm[lid] = gt[lid];
        if (lid < 128) ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint sg = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint r0 = row_base + sg;
    const uint r1 = row_base + 16u + sg;
    global const uchar* wg0 = (global const uchar*)e.gate.address + (ulong)r0 * e.gate.stride;
    global const uchar* wu0 = (global const uchar*)e.up.address + (ulong)r0 * e.up.stride;
    global const uchar* wg1 = (global const uchar*)e.gate.address + (ulong)r1 * e.gate.stride;
    global const uchar* wu1 = (global const uchar*)e.up.address + (ulong)r1 * e.up.stride;

    float g0, u0, g1, u1;
    if (e.gate.codec == 18u && e.up.codec == 18u) {
        g0 = dot_iq3xxs_slm(wg0, x_slm, g3x_slm, ks_slm, 8, (int)lane);
        u0 = dot_iq3xxs_slm(wu0, x_slm, g3x_slm, ks_slm, 8, (int)lane);
        g1 = dot_iq3xxs_slm(wg1, x_slm, g3x_slm, ks_slm, 8, (int)lane);
        u1 = dot_iq3xxs_slm(wu1, x_slm, g3x_slm, ks_slm, 8, (int)lane);
    } else {
        g0 = dot_q8xe2_slm(wg0, x_slm, 2048, (int)lane);
        u0 = dot_q8xe2_slm(wu0, x_slm, 2048, (int)lane);
        g1 = dot_q8xe2_slm(wg1, x_slm, 2048, (int)lane);
        u1 = dot_q8xe2_slm(wu1, x_slm, 2048, (int)lane);
    }

    if (lane == 0) {
        h_slm[sg] = g0 * u0 / (1.0f + exp(-g0));
        h_slm[sg + 16u] = g1 * u1 / (1.0f + exp(-g1));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        const float v0 = h_slm[lane];
        const float v1 = h_slm[lane + 16u];
        const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = clamp((int)rint(v0 * inv), -127, 127);
        const int q1 = clamp((int)rint(v1 * inv), -127, 127);
        const int qsum = sub_group_reduce_add(q0 + q1);
        const int base = ((int)lane & 3) * 4;
        const int a0 = intel_sub_group_shuffle(q0, base + 0);
        const int a1 = intel_sub_group_shuffle(q0, base + 1);
        const int a2 = intel_sub_group_shuffle(q0, base + 2);
        const int a3 = intel_sub_group_shuffle(q0, base + 3);
        const int b0 = intel_sub_group_shuffle(q1, base + 0);
        const int b1 = intel_sub_group_shuffle(q1, base + 1);
        const int b2 = intel_sub_group_shuffle(q1, base + 2);
        const int b3 = intel_sub_group_shuffle(q1, base + 3);
        global ActQ8_32* dst = hq + route * 16u + blk;
        if (lane < 4u) {
            dst->q[lane] = pack4_s8(a0, a1, a2, a3);
            dst->q[lane + 4u] = pack4_s8(b0, b1, b2, b3);
        }
        if (lane == 0u) {
            dst->d = d;
            dst->s = d * (float)qsum;
        }
    }
}

SG16 kernel void moe_dn_hybrid_iq3xxs_dp4a(
    global const Expert* experts,
    global const HybridRoutePkt* pkt,
    global const ActQ8_32* hq,
    global const uchar* grid,
    global float* partial)
{
    const uint j = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    const uint route = j >> 11;
    if ((int)route >= pkt->n_gpu) return;

    __local ActQ8_32 h_slm[16];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    if (lid < 16) h_slm[lid] = hq[route * 16u + (uint)lid];
    const Expert e = experts[route];
    if (e.down.codec == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        for (int i = lid; i < 256; i += lsz) g3x_slm[i] = gt[i];
        for (int i = lid; i < 128; i += lsz) ks_slm[i] = (grid + OFF_KSIGNS)[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint lane = get_sub_group_local_id();
    global const uchar* w = (global const uchar*)e.down.address + (ulong)(j & 2047u) * e.down.stride;
    const float y = (e.down.codec == 18u)
        ? dot_iq3xxs_slm(w, h_slm, g3x_slm, ks_slm, 2, (int)lane)
        : dot_q8xe2_slm(w, h_slm, 512, (int)lane);
    if (lane == 0) partial[j] = y * e.scale;
}
#endif
