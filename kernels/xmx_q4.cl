#ifndef KESTREL_GRF256_ONLY
LINEAR_ROW(linear_q4xe2_m1_sg16, dot_q4xe2_row)

SG16 kernel void linear_q4xe2_m2_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                      int N, int K, ulong row_bytes) {
    __local ActQ8_32 x_slm[64];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const int nb = K >> 5;
    const bool use_slm = (nb <= 64);
    if (use_slm) {
        for (int b = lid; b < nb; b += lsz) x_slm[b] = Xq[b];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int nsg = lsz >> 4;
    const int sg = lid >> 4, lane = lid & 15;
    const int r = ((int)get_group_id(0) * nsg + sg) * 2;
    if (r >= N) return;
    const bool second = (r + 1 < N);
    global const uchar* wa = W + (ulong)r * row_bytes;
    global const uchar* wb = wa + row_bytes;
    global const uint4* qsa = (global const uint4*)wa;
    global const half* sca = (global const half*)(wa + (ulong)(K >> 1));
    global const uint4* qsb = (global const uint4*)wb;
    global const half* scb = (global const half*)(wb + (ulong)(K >> 1));
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 16) {
        const ActQ8_32 x = use_slm ? x_slm[b] : Xq[b];
        const uint4 qa = qsa[b];
        const float da = (float)sca[b];
        int ia = __builtin_IB_dp4a_ss(0, (int)(qa.s0 & 0x0F0F0F0Fu), x.q[0]);
        ia = __builtin_IB_dp4a_ss(ia, (int)(qa.s1 & 0x0F0F0F0Fu), x.q[1]);
        ia = __builtin_IB_dp4a_ss(ia, (int)(qa.s2 & 0x0F0F0F0Fu), x.q[2]);
        ia = __builtin_IB_dp4a_ss(ia, (int)(qa.s3 & 0x0F0F0F0Fu), x.q[3]);
        ia = __builtin_IB_dp4a_ss(ia, (int)((qa.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
        ia = __builtin_IB_dp4a_ss(ia, (int)((qa.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
        ia = __builtin_IB_dp4a_ss(ia, (int)((qa.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
        ia = __builtin_IB_dp4a_ss(ia, (int)((qa.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
        acc0 += da * ((float)ia * x.d - 8.0f * x.s);
        if (second) {
            const uint4 qb = qsb[b];
            const float db = (float)scb[b];
            int ib = __builtin_IB_dp4a_ss(0, (int)(qb.s0 & 0x0F0F0F0Fu), x.q[0]);
            ib = __builtin_IB_dp4a_ss(ib, (int)(qb.s1 & 0x0F0F0F0Fu), x.q[1]);
            ib = __builtin_IB_dp4a_ss(ib, (int)(qb.s2 & 0x0F0F0F0Fu), x.q[2]);
            ib = __builtin_IB_dp4a_ss(ib, (int)(qb.s3 & 0x0F0F0F0Fu), x.q[3]);
            ib = __builtin_IB_dp4a_ss(ib, (int)((qb.s0 >> 4) & 0x0F0F0F0Fu), x.q[4]);
            ib = __builtin_IB_dp4a_ss(ib, (int)((qb.s1 >> 4) & 0x0F0F0F0Fu), x.q[5]);
            ib = __builtin_IB_dp4a_ss(ib, (int)((qb.s2 >> 4) & 0x0F0F0F0Fu), x.q[6]);
            ib = __builtin_IB_dp4a_ss(ib, (int)((qb.s3 >> 4) & 0x0F0F0F0Fu), x.q[7]);
            acc1 += db * ((float)ib * x.d - 8.0f * x.s);
        }
    }
    acc0 = sub_group_reduce_add(acc0);
    acc1 = sub_group_reduce_add(acc1);
    if (lane == 0) {
        Y[r] = acc0;
        if (second) Y[r + 1] = acc1;
    }
}

SG16 kernel void linear_q4xe2_splitk4_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* partial,
                                           int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int sp = (int)get_group_id(1);
    if (r >= N) return;
    const int nb = K >> 5;
    const int b0 = (nb * sp) >> 2, b1 = (nb * (sp + 1)) >> 2;
    global const uchar* row = W + (ulong)r * row_bytes;
    global const uint4* qs = (global const uint4*)row;
    global const half* sc = (global const half*)(row + (ulong)(K >> 1));
    float acc = 0.0f;
    for (int b = b0 + lane; b < b1; b += 16) {
        const uint4 q = qs[b];
        const float dw = (float)sc[b];
        global const ActQ8_32* xp = Xq + b;
        int id = __builtin_IB_dp4a_ss(0, (int)(q.s0 & 0x0F0F0F0Fu), xp->q[0]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s1 & 0x0F0F0F0Fu), xp->q[1]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s2 & 0x0F0F0F0Fu), xp->q[2]);
        id = __builtin_IB_dp4a_ss(id, (int)(q.s3 & 0x0F0F0F0Fu), xp->q[3]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s0 >> 4) & 0x0F0F0F0Fu), xp->q[4]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s1 >> 4) & 0x0F0F0F0Fu), xp->q[5]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s2 >> 4) & 0x0F0F0F0Fu), xp->q[6]);
        id = __builtin_IB_dp4a_ss(id, (int)((q.s3 >> 4) & 0x0F0F0F0Fu), xp->q[7]);
        acc += dw * ((float)id * xp->d - 8.0f * xp->s);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) partial[(ulong)sp * N + r] = acc;
}

SG16 kernel void gemm_q4xe2_m16_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                     int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int m0 = (int)get_group_id(1) * 16;
    if (r >= N || m0 >= M) return;
    const int nb = K >> 5;
    global const uchar* row = W + (ulong)r * row_bytes;
    global const uint4* qs = (global const uint4*)row;
    global const half* sc = (global const half*)(row + (ulong)(K >> 1));
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    const int m_cnt = min(16, M - m0);
    for (int b = lane; b < nb; b += 16) {
        const uint4 q = qs[b];
        const float dw = (float)sc[b];
        const int l0 = (int)(q.s0 & 0x0F0F0F0Fu), l1 = (int)(q.s1 & 0x0F0F0F0Fu);
        const int l2 = (int)(q.s2 & 0x0F0F0F0Fu), l3 = (int)(q.s3 & 0x0F0F0F0Fu);
        const int h0 = (int)((q.s0 >> 4) & 0x0F0F0F0Fu), h1 = (int)((q.s1 >> 4) & 0x0F0F0F0Fu);
        const int h2 = (int)((q.s2 >> 4) & 0x0F0F0F0Fu), h3 = (int)((q.s3 >> 4) & 0x0F0F0F0Fu);
        for (int t = 0; t < m_cnt; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)(m0 + t) * nb + b;
            int id = __builtin_IB_dp4a_ss(0, l0, xp->q[0]);
            id = __builtin_IB_dp4a_ss(id, l1, xp->q[1]);
            id = __builtin_IB_dp4a_ss(id, l2, xp->q[2]);
            id = __builtin_IB_dp4a_ss(id, l3, xp->q[3]);
            id = __builtin_IB_dp4a_ss(id, h0, xp->q[4]);
            id = __builtin_IB_dp4a_ss(id, h1, xp->q[5]);
            id = __builtin_IB_dp4a_ss(id, h2, xp->q[6]);
            id = __builtin_IB_dp4a_ss(id, h3, xp->q[7]);
            acc[t] += dw * ((float)id * xp->d - 8.0f * xp->s);
        }
    }
    for (int t = 0; t < m_cnt; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)(m0 + t) * N + r] = s;
    }
}

SG16 kernel void moe_gu_q4xe2_m16_sg16(
    global const Expert* expert_ptr,
    global const ActQ8_32* Xq,
    global const int* tok_ids,
    int n_tok,
    global float* hidden_out)
{
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int row = (int)get_group_id(0) * nsg + sg;
    const int t0 = (int)get_group_id(1) * 16;
    if (row >= 512 || t0 >= n_tok) return;
    const Expert e = expert_ptr[0];
    const int t_cnt = min(16, n_tok - t0);
    global const ActQ8_32* xptrs[16];
    for (int t = 0; t < t_cnt; ++t) xptrs[t] = Xq + (ulong)tok_ids[t0 + t] * 64;
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)row * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)row * e.up.stride;
    global const uint4* qsg = (global const uint4*)wg;
    global const half* scg = (global const half*)(wg + 1024);
    global const uint4* qsu = (global const uint4*)wu;
    global const half* scu = (global const half*)(wu + 1024);
    float ag[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    float au[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    for (int b = lane; b < 64; b += 16) {
        const uint4 qg = qsg[b]; const float dg = (float)scg[b];
        const int gl0 = (int)(qg.s0 & 0x0F0F0F0Fu), gl1 = (int)(qg.s1 & 0x0F0F0F0Fu);
        const int gl2 = (int)(qg.s2 & 0x0F0F0F0Fu), gl3 = (int)(qg.s3 & 0x0F0F0F0Fu);
        const int gh0 = (int)((qg.s0 >> 4) & 0x0F0F0F0Fu), gh1 = (int)((qg.s1 >> 4) & 0x0F0F0F0Fu);
        const int gh2 = (int)((qg.s2 >> 4) & 0x0F0F0F0Fu), gh3 = (int)((qg.s3 >> 4) & 0x0F0F0F0Fu);
        const uint4 qu = qsu[b]; const float du = (float)scu[b];
        const int ul0 = (int)(qu.s0 & 0x0F0F0F0Fu), ul1 = (int)(qu.s1 & 0x0F0F0F0Fu);
        const int ul2 = (int)(qu.s2 & 0x0F0F0F0Fu), ul3 = (int)(qu.s3 & 0x0F0F0F0Fu);
        const int uh0 = (int)((qu.s0 >> 4) & 0x0F0F0F0Fu), uh1 = (int)((qu.s1 >> 4) & 0x0F0F0F0Fu);
        const int uh2 = (int)((qu.s2 >> 4) & 0x0F0F0F0Fu), uh3 = (int)((qu.s3 >> 4) & 0x0F0F0F0Fu);
        for (int t = 0; t < t_cnt; ++t) {
            global const ActQ8_32* xp = xptrs[t] + b;
            const int x0 = xp->q[0], x1 = xp->q[1], x2 = xp->q[2], x3 = xp->q[3];
            const int x4 = xp->q[4], x5 = xp->q[5], x6 = xp->q[6], x7 = xp->q[7];
            const float xd = xp->d, xs8 = 8.0f * xp->s;
            int ig = __builtin_IB_dp4a_ss(0, gl0, x0);
            ig = __builtin_IB_dp4a_ss(ig, gl1, x1);
            ig = __builtin_IB_dp4a_ss(ig, gl2, x2);
            ig = __builtin_IB_dp4a_ss(ig, gl3, x3);
            ig = __builtin_IB_dp4a_ss(ig, gh0, x4);
            ig = __builtin_IB_dp4a_ss(ig, gh1, x5);
            ig = __builtin_IB_dp4a_ss(ig, gh2, x6);
            ig = __builtin_IB_dp4a_ss(ig, gh3, x7);
            ag[t] += dg * ((float)ig * xd - xs8);
            int iu = __builtin_IB_dp4a_ss(0, ul0, x0);
            iu = __builtin_IB_dp4a_ss(iu, ul1, x1);
            iu = __builtin_IB_dp4a_ss(iu, ul2, x2);
            iu = __builtin_IB_dp4a_ss(iu, ul3, x3);
            iu = __builtin_IB_dp4a_ss(iu, uh0, x4);
            iu = __builtin_IB_dp4a_ss(iu, uh1, x5);
            iu = __builtin_IB_dp4a_ss(iu, uh2, x6);
            iu = __builtin_IB_dp4a_ss(iu, uh3, x7);
            au[t] += du * ((float)iu * xd - xs8);
        }
    }
    for (int t = 0; t < t_cnt; ++t) {
        const float g = sub_group_reduce_add(ag[t]);
        const float u = sub_group_reduce_add(au[t]);
        if (lane == 0) hidden_out[(ulong)(t0 + t) * 512 + row] = g * u / (1.0f + exp(-g));
    }
}

SG16 kernel void moe_dn_q4xe2_m16_sg16(
    global const Expert* expert_ptr,
    global const ActQ8_32* Hq,
    global const int* tok_ids,
    global const float* tok_weights,
    int n_tok,
    global float* batch_out)
{
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int row = (int)get_group_id(0) * nsg + sg;
    const int t0 = (int)get_group_id(1) * 16;
    if (row >= 2048 || t0 >= n_tok) return;
    const Expert e = expert_ptr[0];
    const int t_cnt = min(16, n_tok - t0);
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)row * e.down.stride;
    global const uint4* qs = (global const uint4*)wd;
    global const half* sc = (global const half*)(wd + 256);
    const uint4 q = qs[lane];
    const float dw = (float)sc[lane];
    const int l0 = (int)(q.s0 & 0x0F0F0F0Fu), l1 = (int)(q.s1 & 0x0F0F0F0Fu);
    const int l2 = (int)(q.s2 & 0x0F0F0F0Fu), l3 = (int)(q.s3 & 0x0F0F0F0Fu);
    const int h0 = (int)((q.s0 >> 4) & 0x0F0F0F0Fu), h1 = (int)((q.s1 >> 4) & 0x0F0F0F0Fu);
    const int h2 = (int)((q.s2 >> 4) & 0x0F0F0F0Fu), h3 = (int)((q.s3 >> 4) & 0x0F0F0F0Fu);
    for (int t = 0; t < t_cnt; ++t) {
        global const ActQ8_32* xp = Hq + (ulong)(t0 + t) * 16 + lane;
        int id = __builtin_IB_dp4a_ss(0, l0, xp->q[0]);
        id = __builtin_IB_dp4a_ss(id, l1, xp->q[1]);
        id = __builtin_IB_dp4a_ss(id, l2, xp->q[2]);
        id = __builtin_IB_dp4a_ss(id, l3, xp->q[3]);
        id = __builtin_IB_dp4a_ss(id, h0, xp->q[4]);
        id = __builtin_IB_dp4a_ss(id, h1, xp->q[5]);
        id = __builtin_IB_dp4a_ss(id, h2, xp->q[6]);
        id = __builtin_IB_dp4a_ss(id, h3, xp->q[7]);
        const float y = sub_group_reduce_add(dw * ((float)id * xp->d - 8.0f * xp->s));
        if (lane == 0) batch_out[(ulong)tok_ids[t0 + t] * 2048 + row] += y * tok_weights[t0 + t];
    }
}

XMX_SG kernel void gemm_q4xe2_xmx_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                     int M, int N, int K, ulong row_bytes) {
    __local ActQ8_32 x_slm[16][4];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 16;
    const bool valid_r = (r < N);
    const int nb = K >> 5;
    const int m_cnt = min(16, M - m0);
    const int m_cnt0 = min(8, m_cnt);
    const int m_cnt1 = max(0, m_cnt - 8);
    global const uchar* row = W + (ulong)(valid_r ? r : (N - 1)) * row_bytes;
    global const uint4* qs = (global const uint4*)row;
    global const half* sc = (global const half*)(row + (ulong)(K >> 1));

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b_cnt = min(4, nb - b0);

        if (b_cnt == 4) {
            if (lid < (m_cnt << 2)) {
                const int ti = lid >> 2;
                const int bi = lid & 3;
                x_slm[ti][bi] = Xq[(ulong)(m0 + ti) * nb + (b0 + bi)];
            }
        } else if (lid < m_cnt * b_cnt) {
            const int ti = lid / b_cnt;
            const int bi = lid - ti * b_cnt;
            x_slm[ti][bi] = Xq[(ulong)(m0 + ti) * nb + (b0 + bi)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (r0 < N && m0 < M) {
            for (int bi = 0; bi < b_cnt; ++bi) {
                const int b = b0 + bi;
                const uint4 q = qs[b];
                const float dw = (float)sc[b];
                const int8 b_mat = (int8)(
                    (int)(q.s0 & 0x0F0F0F0Fu), (int)(q.s1 & 0x0F0F0F0Fu),
                    (int)(q.s2 & 0x0F0F0F0Fu), (int)(q.s3 & 0x0F0F0F0Fu),
                    (int)((q.s0 >> 4) & 0x0F0F0F0Fu), (int)((q.s1 >> 4) & 0x0F0F0F0Fu),
                    (int)((q.s2 >> 4) & 0x0F0F0F0Fu), (int)((q.s3 >> 4) & 0x0F0F0F0Fu)
                );
                XMX_A_TYPE a0 = (XMX_A_TYPE)(0);
                float8 xd0 = (float8)(0.0f), xs0 = (float8)(0.0f);
                #define LOAD_S0(IDX, FIELD) if (IDX < m_cnt0) {                     a0.FIELD = ((__local const XMX_A_ELEM*)(x_slm[IDX][bi].q))[lane];                     xd0.FIELD = x_slm[IDX][bi].d; xs0.FIELD = 8.0f * x_slm[IDX][bi].s;                 }
                LOAD_S0(0, s0) LOAD_S0(1, s1) LOAD_S0(2, s2) LOAD_S0(3, s3)
                LOAD_S0(4, s4) LOAD_S0(5, s5) LOAD_S0(6, s6) LOAD_S0(7, s7)
                #undef LOAD_S0
                const int8 d0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b_mat, (int8)(0));
                acc0 += dw * (convert_float8(d0) * xd0 - xs0);

                if (m_cnt1 > 0) {
                    XMX_A_TYPE a1 = (XMX_A_TYPE)(0);
                    float8 xd1 = (float8)(0.0f), xs1 = (float8)(0.0f);
                    #define LOAD_S1(IDX, FIELD) if (IDX < m_cnt1) {                         a1.FIELD = ((__local const XMX_A_ELEM*)(x_slm[8 + IDX][bi].q))[lane];                         xd1.FIELD = x_slm[8 + IDX][bi].d; xs1.FIELD = 8.0f * x_slm[8 + IDX][bi].s;                     }
                    LOAD_S1(0, s0) LOAD_S1(1, s1) LOAD_S1(2, s2) LOAD_S1(3, s3)
                    LOAD_S1(4, s4) LOAD_S1(5, s5) LOAD_S1(6, s6) LOAD_S1(7, s7)
                    #undef LOAD_S1
                    const int8 d1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b_mat, (int8)(0));
                    acc1 += dw * (convert_float8(d1) * xd1 - xs1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid_r && m0 < M) {
        if (0 < m_cnt0) Y[(ulong)(m0 + 0) * N + r] = acc0.s0;
        if (1 < m_cnt0) Y[(ulong)(m0 + 1) * N + r] = acc0.s1;
        if (2 < m_cnt0) Y[(ulong)(m0 + 2) * N + r] = acc0.s2;
        if (3 < m_cnt0) Y[(ulong)(m0 + 3) * N + r] = acc0.s3;
        if (4 < m_cnt0) Y[(ulong)(m0 + 4) * N + r] = acc0.s4;
        if (5 < m_cnt0) Y[(ulong)(m0 + 5) * N + r] = acc0.s5;
        if (6 < m_cnt0) Y[(ulong)(m0 + 6) * N + r] = acc0.s6;
        if (7 < m_cnt0) Y[(ulong)(m0 + 7) * N + r] = acc0.s7;
        if (0 < m_cnt1) Y[(ulong)(m0 + 8) * N + r] = acc1.s0;
        if (1 < m_cnt1) Y[(ulong)(m0 + 9) * N + r] = acc1.s1;
        if (2 < m_cnt1) Y[(ulong)(m0 + 10) * N + r] = acc1.s2;
        if (3 < m_cnt1) Y[(ulong)(m0 + 11) * N + r] = acc1.s3;
        if (4 < m_cnt1) Y[(ulong)(m0 + 12) * N + r] = acc1.s4;
        if (5 < m_cnt1) Y[(ulong)(m0 + 13) * N + r] = acc1.s5;
        if (6 < m_cnt1) Y[(ulong)(m0 + 14) * N + r] = acc1.s6;
        if (7 < m_cnt1) Y[(ulong)(m0 + 15) * N + r] = acc1.s7;
    }
}

XMX_SG kernel void moe_gu_q4xe2_xmx_sg16(
    global const Expert* expert_ptr,
    global const ActQ8_32* Xq,
    global const int* tok_ids,
    int n_tok,
    global float* hidden_out)
{
    __local ActQ8_32 x_slm[32][4];
    __local int tids_slm[32];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane;
    const int t0 = (int)get_group_id(1) * 32;
    const int t_cnt = min(32, n_tok - t0);
    const int t_cnt0 = min(8, t_cnt);
    const int t_cnt1 = clamp(t_cnt - 8, 0, 8);
    const int t_cnt2 = clamp(t_cnt - 16, 0, 8);
    const int t_cnt3 = clamp(t_cnt - 24, 0, 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[t0 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const bool valid = (r < 512 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)(valid ? r : 0) * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)(valid ? r : 0) * e.up.stride;
    global const uint4* qsg = (global const uint4*)wg;
    global const half* scg = (global const half*)(wg + 1024);
    global const uint4* qsu = (global const uint4*)wu;
    global const half* scu = (global const half*)(wu + 1024);

    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f);
    float8 ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    float8 ag2 = (float8)(0.0f), au2 = (float8)(0.0f);
    float8 ag3 = (float8)(0.0f), au3 = (float8)(0.0f);

    #define LOAD_Q4_A(BASE, BI, CNT, AV, XDV, XSV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f), XSV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+0][BI].q))[lane]; XDV.s0 = x_slm[(BASE)+0][BI].d; XSV.s0 = 8.0f * x_slm[(BASE)+0][BI].s; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+1][BI].q))[lane]; XDV.s1 = x_slm[(BASE)+1][BI].d; XSV.s1 = 8.0f * x_slm[(BASE)+1][BI].s; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+2][BI].q))[lane]; XDV.s2 = x_slm[(BASE)+2][BI].d; XSV.s2 = 8.0f * x_slm[(BASE)+2][BI].s; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+3][BI].q))[lane]; XDV.s3 = x_slm[(BASE)+3][BI].d; XSV.s3 = 8.0f * x_slm[(BASE)+3][BI].s; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+4][BI].q))[lane]; XDV.s4 = x_slm[(BASE)+4][BI].d; XSV.s4 = 8.0f * x_slm[(BASE)+4][BI].s; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+5][BI].q))[lane]; XDV.s5 = x_slm[(BASE)+5][BI].d; XSV.s5 = 8.0f * x_slm[(BASE)+5][BI].s; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+6][BI].q))[lane]; XDV.s6 = x_slm[(BASE)+6][BI].d; XSV.s6 = 8.0f * x_slm[(BASE)+6][BI].s; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+7][BI].q))[lane]; XDV.s7 = x_slm[(BASE)+7][BI].d; XSV.s7 = 8.0f * x_slm[(BASE)+7][BI].s; }

    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                const int b = b0 + bi;
                const uint4 qg = qsg[b]; const float dg_s = (float)scg[b];
                const int8 bg = (int8)(
                    (int)(qg.s0 & 0x0F0F0F0Fu), (int)(qg.s1 & 0x0F0F0F0Fu),
                    (int)(qg.s2 & 0x0F0F0F0Fu), (int)(qg.s3 & 0x0F0F0F0Fu),
                    (int)((qg.s0 >> 4) & 0x0F0F0F0Fu), (int)((qg.s1 >> 4) & 0x0F0F0F0Fu),
                    (int)((qg.s2 >> 4) & 0x0F0F0F0Fu), (int)((qg.s3 >> 4) & 0x0F0F0F0Fu)
                );
                const uint4 qu = qsu[b]; const float du_s = (float)scu[b];
                const int8 bu = (int8)(
                    (int)(qu.s0 & 0x0F0F0F0Fu), (int)(qu.s1 & 0x0F0F0F0Fu),
                    (int)(qu.s2 & 0x0F0F0F0Fu), (int)(qu.s3 & 0x0F0F0F0Fu),
                    (int)((qu.s0 >> 4) & 0x0F0F0F0Fu), (int)((qu.s1 >> 4) & 0x0F0F0F0Fu),
                    (int)((qu.s2 >> 4) & 0x0F0F0F0Fu), (int)((qu.s3 >> 4) & 0x0F0F0F0Fu)
                );
                LOAD_Q4_A(0, bi, t_cnt0, a0, xd0, xs0)
                ag0 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0 - xs0);
                au0 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0 - xs0);
                if (t_cnt1 > 0) {
                    LOAD_Q4_A(8, bi, t_cnt1, a1, xd1, xs1)
                    ag1 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1 - xs1);
                    au1 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1 - xs1);
                }
                if (t_cnt2 > 0) {
                    LOAD_Q4_A(16, bi, t_cnt2, a2, xd2, xs2)
                    ag2 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bg, (int8)(0))) * xd2 - xs2);
                    au2 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bu, (int8)(0))) * xd2 - xs2);
                }
                if (t_cnt3 > 0) {
                    LOAD_Q4_A(24, bi, t_cnt3, a3, xd3, xs3)
                    ag3 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bg, (int8)(0))) * xd3 - xs3);
                    au3 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bu, (int8)(0))) * xd3 - xs3);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LOAD_Q4_A
    if (valid) {
        #define STORE_H8(BASE, CNT, AG, AU) { \
            const float8 o = (AG) * (AU) / (1.0f + exp(-(AG))); \
            if (0 < (CNT)) hidden_out[(ulong)((BASE) + 0) * 512 + r] = o.s0; \
            if (1 < (CNT)) hidden_out[(ulong)((BASE) + 1) * 512 + r] = o.s1; \
            if (2 < (CNT)) hidden_out[(ulong)((BASE) + 2) * 512 + r] = o.s2; \
            if (3 < (CNT)) hidden_out[(ulong)((BASE) + 3) * 512 + r] = o.s3; \
            if (4 < (CNT)) hidden_out[(ulong)((BASE) + 4) * 512 + r] = o.s4; \
            if (5 < (CNT)) hidden_out[(ulong)((BASE) + 5) * 512 + r] = o.s5; \
            if (6 < (CNT)) hidden_out[(ulong)((BASE) + 6) * 512 + r] = o.s6; \
            if (7 < (CNT)) hidden_out[(ulong)((BASE) + 7) * 512 + r] = o.s7; \
        }
        STORE_H8(t0 + 0, t_cnt0, ag0, au0)
        if (t_cnt1 > 0) STORE_H8(t0 + 8,  t_cnt1, ag1, au1)
        if (t_cnt2 > 0) STORE_H8(t0 + 16, t_cnt2, ag2, au2)
        if (t_cnt3 > 0) STORE_H8(t0 + 24, t_cnt3, ag3, au3)
        #undef STORE_H8
    }
}

XMX_SG kernel void moe_dn_q4xe2_xmx_sg16(
    global const Expert* expert_ptr,
    global const ActQ8_32* Hq,
    global const int* tok_ids,
    global const float* tok_weights,
    int n_tok,
    global float* batch_out)
{
    __local ActQ8_32 h_slm[32][4];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane;
    const int t0 = (int)get_group_id(1) * 32;
    const int t_cnt = min(32, n_tok - t0);
    const int t_cnt0 = min(8, t_cnt);
    const int t_cnt1 = clamp(t_cnt - 8, 0, 8);
    const int t_cnt2 = clamp(t_cnt - 16, 0, 8);
    const int t_cnt3 = clamp(t_cnt - 24, 0, 8);
    const bool valid = (r < 2048 && t0 < n_tok);
    const Expert e = expert_ptr[0];

    global const uchar* wd = (global const uchar*)e.down.address + (ulong)(valid ? r : 0) * e.down.stride;
    global const uint4* qs = (global const uint4*)wd;
    global const half* sc = (global const half*)(wd + 256);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    #define LOAD_H4_A(BASE, BI, CNT, AV, XDV, XSV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f), XSV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+0][BI].q))[lane]; XDV.s0 = h_slm[(BASE)+0][BI].d; XSV.s0 = 8.0f * h_slm[(BASE)+0][BI].s; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+1][BI].q))[lane]; XDV.s1 = h_slm[(BASE)+1][BI].d; XSV.s1 = 8.0f * h_slm[(BASE)+1][BI].s; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+2][BI].q))[lane]; XDV.s2 = h_slm[(BASE)+2][BI].d; XSV.s2 = 8.0f * h_slm[(BASE)+2][BI].s; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+3][BI].q))[lane]; XDV.s3 = h_slm[(BASE)+3][BI].d; XSV.s3 = 8.0f * h_slm[(BASE)+3][BI].s; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+4][BI].q))[lane]; XDV.s4 = h_slm[(BASE)+4][BI].d; XSV.s4 = 8.0f * h_slm[(BASE)+4][BI].s; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+5][BI].q))[lane]; XDV.s5 = h_slm[(BASE)+5][BI].d; XSV.s5 = 8.0f * h_slm[(BASE)+5][BI].s; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+6][BI].q))[lane]; XDV.s6 = h_slm[(BASE)+6][BI].d; XSV.s6 = 8.0f * h_slm[(BASE)+6][BI].s; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+7][BI].q))[lane]; XDV.s7 = h_slm[(BASE)+7][BI].d; XSV.s7 = 8.0f * h_slm[(BASE)+7][BI].s; }

    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            h_slm[lid >> 2][lid & 3] = Hq[(ulong)(t0 + (lid >> 2)) * 16 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                const int b = b0 + bi;
                const uint4 q = qs[b]; const float ds = (float)sc[b];
                const int8 b_mat = (int8)(
                    (int)(q.s0 & 0x0F0F0F0Fu), (int)(q.s1 & 0x0F0F0F0Fu),
                    (int)(q.s2 & 0x0F0F0F0Fu), (int)(q.s3 & 0x0F0F0F0Fu),
                    (int)((q.s0 >> 4) & 0x0F0F0F0Fu), (int)((q.s1 >> 4) & 0x0F0F0F0Fu),
                    (int)((q.s2 >> 4) & 0x0F0F0F0Fu), (int)((q.s3 >> 4) & 0x0F0F0F0Fu)
                );
                LOAD_H4_A(0, bi, t_cnt0, a0, xd0, xs0)
                acc0 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b_mat, (int8)(0))) * xd0 - xs0);
                if (t_cnt1 > 0) {
                    LOAD_H4_A(8, bi, t_cnt1, a1, xd1, xs1)
                    acc1 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b_mat, (int8)(0))) * xd1 - xs1);
                }
                if (t_cnt2 > 0) {
                    LOAD_H4_A(16, bi, t_cnt2, a2, xd2, xs2)
                    acc2 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b_mat, (int8)(0))) * xd2 - xs2);
                }
                if (t_cnt3 > 0) {
                    LOAD_H4_A(24, bi, t_cnt3, a3, xd3, xs3)
                    acc3 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b_mat, (int8)(0))) * xd3 - xs3);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LOAD_H4_A
    if (valid) {
        #define ACCUM_D8(BASE, CNT, ACC) { \
            if (0 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 0] * 2048 + r] += (ACC).s0 * tok_weights[(BASE) + 0]; \
            if (1 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 1] * 2048 + r] += (ACC).s1 * tok_weights[(BASE) + 1]; \
            if (2 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 2] * 2048 + r] += (ACC).s2 * tok_weights[(BASE) + 2]; \
            if (3 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 3] * 2048 + r] += (ACC).s3 * tok_weights[(BASE) + 3]; \
            if (4 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 4] * 2048 + r] += (ACC).s4 * tok_weights[(BASE) + 4]; \
            if (5 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 5] * 2048 + r] += (ACC).s5 * tok_weights[(BASE) + 5]; \
            if (6 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 6] * 2048 + r] += (ACC).s6 * tok_weights[(BASE) + 6]; \
            if (7 < (CNT)) batch_out[(ulong)tok_ids[(BASE) + 7] * 2048 + r] += (ACC).s7 * tok_weights[(BASE) + 7]; \
        }
        ACCUM_D8(t0 + 0, t_cnt0, acc0)
        if (t_cnt1 > 0) ACCUM_D8(t0 + 8,  t_cnt1, acc1)
        if (t_cnt2 > 0) ACCUM_D8(t0 + 16, t_cnt2, acc2)
        if (t_cnt3 > 0) ACCUM_D8(t0 + 24, t_cnt3, acc3)
        #undef ACCUM_D8
    }
}
#endif

#ifdef KESTREL_ARCH_ACM
inline void quant32_from_slm_xmx(__local const float* xp, global ActQ8_32* dst, int lane) {
    const float v0 = xp[lane];
    const float v1 = xp[lane + 8];
    const float v2 = xp[lane + 16];
    const float v3 = xp[lane + 24];
    const float amax = sub_group_reduce_max(fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3))));
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = clamp((int)rint(v0 * inv), -127, 127);
    const int q1 = clamp((int)rint(v1 * inv), -127, 127);
    const int q2 = clamp((int)rint(v2 * inv), -127, 127);
    const int q3 = clamp((int)rint(v3 * inv), -127, 127);
    const int qsum = sub_group_reduce_add((q0 + q1) + (q2 + q3));

    const int base = (lane & 1) * 4;
    const int a0 = intel_sub_group_shuffle(q0, base + 0);
    const int a1 = intel_sub_group_shuffle(q0, base + 1);
    const int a2 = intel_sub_group_shuffle(q0, base + 2);
    const int a3 = intel_sub_group_shuffle(q0, base + 3);
    const int b0 = intel_sub_group_shuffle(q1, base + 0);
    const int b1 = intel_sub_group_shuffle(q1, base + 1);
    const int b2 = intel_sub_group_shuffle(q1, base + 2);
    const int b3 = intel_sub_group_shuffle(q1, base + 3);
    const int c0 = intel_sub_group_shuffle(q2, base + 0);
    const int c1 = intel_sub_group_shuffle(q2, base + 1);
    const int c2 = intel_sub_group_shuffle(q2, base + 2);
    const int c3 = intel_sub_group_shuffle(q2, base + 3);
    const int d0 = intel_sub_group_shuffle(q3, base + 0);
    const int d1 = intel_sub_group_shuffle(q3, base + 1);
    const int d2 = intel_sub_group_shuffle(q3, base + 2);
    const int d3 = intel_sub_group_shuffle(q3, base + 3);
    if (lane < 2) {
        dst->q[lane + 0] = pack4_s8(a0, a1, a2, a3);
        dst->q[lane + 2] = pack4_s8(b0, b1, b2, b3);
        dst->q[lane + 4] = pack4_s8(c0, c1, c2, c3);
        dst->q[lane + 6] = pack4_s8(d0, d1, d2, d3);
    }
    if (lane == 0) {
        dst->d = d;
        dst->s = d * (float)qsum;
    }
}
#else
inline void quant32_from_slm_xmx(__local const float* xp, global ActQ8_32* dst, int lane) {
    quant32_from_slm(xp, dst, lane);
}
#endif

// Batched + Fused-Q8 MoE Gate+Up XMX kernel: processes ALL experts in a burst (or all resident experts)
// in ONE launch and quantizes SiLU(gate)*up directly from SLM into Hq (0 moe_hidden VRAM traffic, 0 quant launches!).
// Task layout (uint4): x=expert_id, y=tok_off, z=t_cnt (1..32), w=hq_off (token index into Hq).
// Works on both Xe2 (SG16/short8) and Alchemist (SG8/int8).
XMX_SG kernel void moe_gu_q4xe2_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[32][4];
    __local float h_slm[32][128];
    __local int tids_slm[32];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int c = (sg << XMX_SG_SHIFT) | lane; // 0..127
    const int r = ((int)get_group_id(0) << 7) + c;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = (int)tk.z;
    const int t_cnt0 = min(8, t_cnt);
    const int t_cnt1 = clamp(t_cnt - 8, 0, 8);
    const int t_cnt2 = clamp(t_cnt - 16, 0, 8);
    const int t_cnt3 = clamp(t_cnt - 24, 0, 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[tk.y + (uint)lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const Expert e = experts[tk.x];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)r * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)r * e.up.stride;
    global const uint4* qsg = (global const uint4*)wg;
    global const half* scg = (global const half*)(wg + 1024);
    global const uint4* qsu = (global const uint4*)wu;
    global const half* scu = (global const half*)(wu + 1024);

    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f);
    float8 ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    float8 ag2 = (float8)(0.0f), au2 = (float8)(0.0f);
    float8 ag3 = (float8)(0.0f), au3 = (float8)(0.0f);

    #define LD_BQ4_A(BASE, BI, CNT, AV, XDV, XSV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f), XSV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+0][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+0][BI].d); XDV.s0 = _ds.x; XSV.s0 = 8.0f * _ds.y; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+1][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+1][BI].d); XDV.s1 = _ds.x; XSV.s1 = 8.0f * _ds.y; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+2][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+2][BI].d); XDV.s2 = _ds.x; XSV.s2 = 8.0f * _ds.y; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+3][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+3][BI].d); XDV.s3 = _ds.x; XSV.s3 = 8.0f * _ds.y; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+4][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+4][BI].d); XDV.s4 = _ds.x; XSV.s4 = 8.0f * _ds.y; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+5][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+5][BI].d); XDV.s5 = _ds.x; XSV.s5 = 8.0f * _ds.y; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+6][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+6][BI].d); XDV.s6 = _ds.x; XSV.s6 = 8.0f * _ds.y; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+7][BI].q))[lane]; const float2 _ds = vload2(0, &x_slm[(BASE)+7][BI].d); XDV.s7 = _ds.x; XSV.s7 = 8.0f * _ds.y; }

    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int bi = 0; bi < 4; ++bi) {
            const int b = b0 + bi;
            const uint4 qg = qsg[b]; const float dg_s = (float)scg[b];
            const int8 bg = (int8)(
                (int)(qg.s0 & 0x0F0F0F0Fu), (int)(qg.s1 & 0x0F0F0F0Fu),
                (int)(qg.s2 & 0x0F0F0F0Fu), (int)(qg.s3 & 0x0F0F0F0Fu),
                (int)((qg.s0 >> 4) & 0x0F0F0F0Fu), (int)((qg.s1 >> 4) & 0x0F0F0F0Fu),
                (int)((qg.s2 >> 4) & 0x0F0F0F0Fu), (int)((qg.s3 >> 4) & 0x0F0F0F0Fu)
            );
            const uint4 qu = qsu[b]; const float du_s = (float)scu[b];
            const int8 bu = (int8)(
                (int)(qu.s0 & 0x0F0F0F0Fu), (int)(qu.s1 & 0x0F0F0F0Fu),
                (int)(qu.s2 & 0x0F0F0F0Fu), (int)(qu.s3 & 0x0F0F0F0Fu),
                (int)((qu.s0 >> 4) & 0x0F0F0F0Fu), (int)((qu.s1 >> 4) & 0x0F0F0F0Fu),
                (int)((qu.s2 >> 4) & 0x0F0F0F0Fu), (int)((qu.s3 >> 4) & 0x0F0F0F0Fu)
            );
            LD_BQ4_A(0, bi, t_cnt0, a0, xd0, xs0)
            ag0 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0 - xs0);
            au0 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0 - xs0);
            if (t_cnt1 > 0) {
                LD_BQ4_A(8, bi, t_cnt1, a1, xd1, xs1)
                ag1 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1 - xs1);
                au1 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1 - xs1);
            }
            if (t_cnt2 > 0) {
                LD_BQ4_A(16, bi, t_cnt2, a2, xd2, xs2)
                ag2 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bg, (int8)(0))) * xd2 - xs2);
                au2 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bu, (int8)(0))) * xd2 - xs2);
            }
            if (t_cnt3 > 0) {
                LD_BQ4_A(24, bi, t_cnt3, a3, xd3, xs3)
                ag3 += dg_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bg, (int8)(0))) * xd3 - xs3);
                au3 += du_s * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bu, (int8)(0))) * xd3 - xs3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_BQ4_A

    #define ST_SLM8(BASE, CNT, AG, AU) { \
        const float8 o = (AG) * (AU) / (1.0f + exp(-(AG))); \
        if (0 < (CNT)) h_slm[(BASE)+0][c] = o.s0; \
        if (1 < (CNT)) h_slm[(BASE)+1][c] = o.s1; \
        if (2 < (CNT)) h_slm[(BASE)+2][c] = o.s2; \
        if (3 < (CNT)) h_slm[(BASE)+3][c] = o.s3; \
        if (4 < (CNT)) h_slm[(BASE)+4][c] = o.s4; \
        if (5 < (CNT)) h_slm[(BASE)+5][c] = o.s5; \
        if (6 < (CNT)) h_slm[(BASE)+6][c] = o.s6; \
        if (7 < (CNT)) h_slm[(BASE)+7][c] = o.s7; \
    }
    ST_SLM8(0,  t_cnt0, ag0, au0)
    if (t_cnt1 > 0) ST_SLM8(8,  t_cnt1, ag1, au1)
    if (t_cnt2 > 0) ST_SLM8(16, t_cnt2, ag2, au2)
    if (t_cnt3 > 0) ST_SLM8(24, t_cnt3, ag3, au3)
    #undef ST_SLM8
    barrier(CLK_LOCAL_MEM_FENCE);

    const int blk_base = (int)get_group_id(0) * 4;
    const int total_blks = t_cnt * 4;
    for (int idx = sg; idx < total_blks; idx += nsg) {
        const int ti = idx >> 2;
        const int bi = idx & 3;
        quant32_from_slm_xmx(&h_slm[ti][bi * 32], Hq + (ulong)(tk.w + (uint)ti) * 16 + (ulong)(blk_base + bi), lane);
    }
}

#ifndef KESTREL_GRF256_ONLY
// 100%-Coalesced SG16 DP4A multi-token helpers (1 <= tc <= 4) for speculative verify (m <= 8):
// All 16 lanes of a subgroup cooperate on ONE contiguous weight row (100% cache-line utilization),
// decoding weights ONCE and dotting against tc (1..4) Q8 activation vectors in SLM.
inline float4 dot_q4xe2_m4_slm(
    global const uchar* row, __local const ActQ8_32* Xq, int x_stride,
    int nb_blocks, int tc, int lane)
{
    global const uint4* qs = (global const uint4*)row;
    global const half* sc = (global const half*)(row + nb_blocks * 16);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = lane; b < nb_blocks; b += 16) {
        const uint4 q = qs[b];
        const float ds = (float)sc[b];
        const int w0 = (int)(q.s0 & 0x0F0F0F0Fu), w1 = (int)(q.s1 & 0x0F0F0F0Fu);
        const int w2 = (int)(q.s2 & 0x0F0F0F0Fu), w3 = (int)(q.s3 & 0x0F0F0F0Fu);
        const int w4 = (int)((q.s0 >> 4) & 0x0F0F0F0Fu), w5 = (int)((q.s1 >> 4) & 0x0F0F0F0Fu);
        const int w6 = (int)((q.s2 >> 4) & 0x0F0F0F0Fu), w7 = (int)((q.s3 >> 4) & 0x0F0F0F0Fu);
        {
            const ActQ8_32 x = Xq[0 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, w0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, w1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, w2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, w3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, w4, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, w5, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, w6, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, w7, x.q[7]);
            a0 += ds * ((float)id * x.d - 8.0f * x.s);
        }
        if (tc > 1) {
            const ActQ8_32 x = Xq[1 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, w0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, w1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, w2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, w3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, w4, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, w5, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, w6, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, w7, x.q[7]);
            a1 += ds * ((float)id * x.d - 8.0f * x.s);
        }
        if (tc > 2) {
            const ActQ8_32 x = Xq[2 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, w0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, w1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, w2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, w3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, w4, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, w5, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, w6, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, w7, x.q[7]);
            a2 += ds * ((float)id * x.d - 8.0f * x.s);
        }
        if (tc > 3) {
            const ActQ8_32 x = Xq[3 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, w0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, w1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, w2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, w3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, w4, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, w5, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, w6, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, w7, x.q[7]);
            a3 += ds * ((float)id * x.d - 8.0f * x.s);
        }
    }
    return (float4)(
        sub_group_reduce_add(a0),
        (tc > 1) ? sub_group_reduce_add(a1) : 0.0f,
        (tc > 2) ? sub_group_reduce_add(a2) : 0.0f,
        (tc > 3) ? sub_group_reduce_add(a3) : 0.0f
    );
}

inline float4 dot_q8xe2_m4_slm(
    global const uchar* row, __local const ActQ8_32* Xq, int x_stride,
    int nb_blocks, int tc, int lane)
{
    global const int4* qs = (global const int4*)row;
    global const half* sc = (global const half*)(row + (ulong)nb_blocks * 32);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = lane; b < nb_blocks; b += 16) {
        const int4 q0 = qs[2 * b];
        const int4 q1 = qs[2 * b + 1];
        const float dw = (float)sc[b];
        {
            const ActQ8_32 x = Xq[0 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, q0.s0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, q0.s1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, q0.s2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, q0.s3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, q1.s0, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, q1.s1, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, q1.s2, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, q1.s3, x.q[7]);
            a0 += (float)id * (dw * x.d);
        }
        if (tc > 1) {
            const ActQ8_32 x = Xq[1 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, q0.s0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, q0.s1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, q0.s2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, q0.s3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, q1.s0, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, q1.s1, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, q1.s2, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, q1.s3, x.q[7]);
            a1 += (float)id * (dw * x.d);
        }
        if (tc > 2) {
            const ActQ8_32 x = Xq[2 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, q0.s0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, q0.s1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, q0.s2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, q0.s3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, q1.s0, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, q1.s1, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, q1.s2, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, q1.s3, x.q[7]);
            a2 += (float)id * (dw * x.d);
        }
        if (tc > 3) {
            const ActQ8_32 x = Xq[3 * x_stride + b];
            int id = __builtin_IB_dp4a_ss(0, q0.s0, x.q[0]);
            id = __builtin_IB_dp4a_ss(id, q0.s1, x.q[1]);
            id = __builtin_IB_dp4a_ss(id, q0.s2, x.q[2]);
            id = __builtin_IB_dp4a_ss(id, q0.s3, x.q[3]);
            id = __builtin_IB_dp4a_ss(id, q1.s0, x.q[4]);
            id = __builtin_IB_dp4a_ss(id, q1.s1, x.q[5]);
            id = __builtin_IB_dp4a_ss(id, q1.s2, x.q[6]);
            id = __builtin_IB_dp4a_ss(id, q1.s3, x.q[7]);
            a3 += (float)id * (dw * x.d);
        }
    }
    return (float4)(
        sub_group_reduce_add(a0),
        (tc > 1) ? sub_group_reduce_add(a1) : 0.0f,
        (tc > 2) ? sub_group_reduce_add(a2) : 0.0f,
        (tc > 3) ? sub_group_reduce_add(a3) : 0.0f
    );
}

inline float4 dot_iq3s_m4_slm(
    global const uchar* row, __local const ActQ8_32* Xq, int x_stride,
    __local const uint* gt, int nb, int tc, int lane)
{
    const int ib = lane >> 1, l0 = (lane & 1) * 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 110;
        const uchar scb = blk[106 + (ib >> 1)];
        const float db = ld_f16_al(blk) * (float)(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 15u)));
        const uchar qh = blk[66 + ib];
        const uint q4 = ld_u32_u16(blk + 2 + lane * 4);
        const uint sg2 = ld_u16_al(blk + 74 + lane * 2);
        const uchar sg0 = (uchar)(sg2 & 0xFFu), sg1 = (uchar)(sg2 >> 8);
        const int w0 = apply_sign4_swar(gt[(q4 & 0xFFu) | (((uint)qh << (8 - 2 * l0)) & 256u)], sg0, 0);
        const int w1 = apply_sign4_swar(gt[((q4 >> 8) & 0xFFu) | (((uint)qh << (7 - 2 * l0)) & 256u)], sg0, 4);
        const int w2 = apply_sign4_swar(gt[((q4 >> 16) & 0xFFu) | (((uint)qh << (6 - 2 * l0)) & 256u)], sg1, 0);
        const int w3 = apply_sign4_swar(gt[(q4 >> 24) | (((uint)qh << (5 - 2 * l0)) & 256u)], sg1, 4);
        const int xoff = sb * 8 + ib;
        {
            const int xidx = 0 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a0 += (float)id * (db * Xq[xidx].d);
        }
        if (tc > 1) {
            const int xidx = 1 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a1 += (float)id * (db * Xq[xidx].d);
        }
        if (tc > 2) {
            const int xidx = 2 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a2 += (float)id * (db * Xq[xidx].d);
        }
        if (tc > 3) {
            const int xidx = 3 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a3 += (float)id * (db * Xq[xidx].d);
        }
    }
    return (float4)(
        sub_group_reduce_add(a0),
        (tc > 1) ? sub_group_reduce_add(a1) : 0.0f,
        (tc > 2) ? sub_group_reduce_add(a2) : 0.0f,
        (tc > 3) ? sub_group_reduce_add(a3) : 0.0f
    );
}

inline float4 dot_iq3xxs_m4_slm(
    global const uchar* row, __local const ActQ8_32* Xq, int x_stride,
    __local const uint* gt, __local const uchar* ks, int nb, int tc, int lane)
{
    const int ib = lane >> 1, l0 = (lane & 1) * 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 98;
        const uint aux = ld_u32_u16(blk + 66 + ib * 4);
        const float db = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint q4 = ld_u32_u16(blk + 2 + lane * 4);
        const uchar s0 = ks[(aux >> (7 * l0)) & 127u], s1 = ks[(aux >> (7 * (l0 + 1))) & 127u];
        const int w0 = apply_sign4_swar(gt[q4 & 0xFFu], s0, 0);
        const int w1 = apply_sign4_swar(gt[(q4 >> 8) & 0xFFu], s0, 4);
        const int w2 = apply_sign4_swar(gt[(q4 >> 16) & 0xFFu], s1, 0);
        const int w3 = apply_sign4_swar(gt[q4 >> 24], s1, 4);
        const int xoff = sb * 8 + ib;
        {
            const int xidx = 0 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a0 += (float)id * (db * Xq[xidx].d);
        }
        if (tc > 1) {
            const int xidx = 1 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a1 += (float)id * (db * Xq[xidx].d);
        }
        if (tc > 2) {
            const int xidx = 2 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a2 += (float)id * (db * Xq[xidx].d);
        }
        if (tc > 3) {
            const int xidx = 3 * x_stride + xoff;
            int id = __builtin_IB_dp4a_ss(0, w0, Xq[xidx].q[l0 * 2 + 0]);
            id = __builtin_IB_dp4a_ss(id, w1, Xq[xidx].q[l0 * 2 + 1]);
            id = __builtin_IB_dp4a_ss(id, w2, Xq[xidx].q[l0 * 2 + 2]);
            id = __builtin_IB_dp4a_ss(id, w3, Xq[xidx].q[l0 * 2 + 3]);
            a3 += (float)id * (db * Xq[xidx].d);
        }
    }
    return (float4)(
        sub_group_reduce_add(a0),
        (tc > 1) ? sub_group_reduce_add(a1) : 0.0f,
        (tc > 2) ? sub_group_reduce_add(a2) : 0.0f,
        (tc > 3) ? sub_group_reduce_add(a3) : 0.0f
    );
}

// 100%-Coalesced SG16 DP4A Batched + Fused-Q8 MoE Gate+Up kernel for speculative verify (t_cnt <= 8):
// Grid: (16, n_tiles), local = 256 (16 subgroups of 16 lanes; 2 rows/sg = 32 rows/WG = 1 ActQ8_32 block).
SG16 kernel void moe_gu_q4xe2_m8_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[256]; // 4 tokens * 64 blocks = 10.24 KiB
    __local float h_slm[4][32];
    __local int tids_slm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int blk = (int)get_group_id(0);
    const int r0 = blk * 32 + sg;
    const int r1 = r0 + 16;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = min(8, (int)tk.z);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[tk.y + (uint)lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const Expert e = experts[tk.x];
    global const uchar* wg0 = (global const uchar*)e.gate.address + (ulong)r0 * e.gate.stride;
    global const uchar* wu0 = (global const uchar*)e.up.address + (ulong)r0 * e.up.stride;
    global const uchar* wg1 = (global const uchar*)e.gate.address + (ulong)r1 * e.gate.stride;
    global const uchar* wu1 = (global const uchar*)e.up.address + (ulong)r1 * e.up.stride;

    for (int t0 = 0; t0 < t_cnt; t0 += 4) {
        const int tc = min(4, t_cnt - t0);
        if (lid < tc * 64) {
            x_slm[lid] = Xq[(ulong)tids_slm[t0 + (lid >> 6)] * 64 + (lid & 63)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const bool is_q8 = (e.gate.codec == 9u);
        const float4 g0 = is_q8 ? dot_q8xe2_m4_slm(wg0, x_slm, 64, 64, tc, lane) : dot_q4xe2_m4_slm(wg0, x_slm, 64, 64, tc, lane);
        const float4 u0 = is_q8 ? dot_q8xe2_m4_slm(wu0, x_slm, 64, 64, tc, lane) : dot_q4xe2_m4_slm(wu0, x_slm, 64, 64, tc, lane);
        const float4 g1 = is_q8 ? dot_q8xe2_m4_slm(wg1, x_slm, 64, 64, tc, lane) : dot_q4xe2_m4_slm(wg1, x_slm, 64, 64, tc, lane);
        const float4 u1 = is_q8 ? dot_q8xe2_m4_slm(wu1, x_slm, 64, 64, tc, lane) : dot_q4xe2_m4_slm(wu1, x_slm, 64, 64, tc, lane);

        if (lane == 0) {
            const float4 o0 = g0 * u0 / (1.0f + exp(-g0));
            const float4 o1 = g1 * u1 / (1.0f + exp(-g1));
            h_slm[0][sg] = o0.s0; h_slm[0][sg + 16] = o1.s0;
            if (tc > 1) { h_slm[1][sg] = o0.s1; h_slm[1][sg + 16] = o1.s1; }
            if (tc > 2) { h_slm[2][sg] = o0.s2; h_slm[2][sg + 16] = o1.s2; }
            if (tc > 3) { h_slm[3][sg] = o0.s3; h_slm[3][sg + 16] = o1.s3; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < tc) {
            quant32_from_slm(&h_slm[sg][0], Hq + (ulong)(tk.w + (uint)(t0 + sg)) * 16 + (ulong)blk, lane);
        }
        if (t0 + 4 < t_cnt) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Batched MoE Down XMX kernel: processes ALL experts in a burst (or all resident experts) in ONE launch
// using native Xe2 / Alchemist hardware FP32 atomic_fetch_add!
XMX_SG kernel void moe_dn_q4xe2_batch_sg16(
    global const Expert* experts,
    global const ActQ8_32* Hq,
    global const int* tok_ids,
    global const float* tok_weights,
    global const uint4* tasks,
    global float* batch_out)
{
    __local ActQ8_32 h_slm[32][4];
    __local int tids_slm[32];
    __local float tw_slm[32];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) << 7) + (sg << XMX_SG_SHIFT) + lane;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = (int)tk.z;
    const int t_cnt0 = min(8, t_cnt);
    const int t_cnt1 = clamp(t_cnt - 8, 0, 8);
    const int t_cnt2 = clamp(t_cnt - 16, 0, 8);
    const int t_cnt3 = clamp(t_cnt - 24, 0, 8);
    if (lid < t_cnt) {
        tids_slm[lid] = tok_ids[tk.y + (uint)lid];
        tw_slm[lid] = tok_weights[tk.y + (uint)lid];
    }
    const Expert e = experts[tk.x];
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)r * e.down.stride;
    global const uint4* qs = (global const uint4*)wd;
    global const half* sc = (global const half*)(wd + 256);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    #define LD_BH4_A(BASE, BI, CNT, AV, XDV, XSV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f), XSV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+0][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+0][BI].d); XDV.s0 = _ds.x; XSV.s0 = 8.0f * _ds.y; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+1][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+1][BI].d); XDV.s1 = _ds.x; XSV.s1 = 8.0f * _ds.y; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+2][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+2][BI].d); XDV.s2 = _ds.x; XSV.s2 = 8.0f * _ds.y; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+3][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+3][BI].d); XDV.s3 = _ds.x; XSV.s3 = 8.0f * _ds.y; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+4][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+4][BI].d); XDV.s4 = _ds.x; XSV.s4 = 8.0f * _ds.y; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+5][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+5][BI].d); XDV.s5 = _ds.x; XSV.s5 = 8.0f * _ds.y; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+6][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+6][BI].d); XDV.s6 = _ds.x; XSV.s6 = 8.0f * _ds.y; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+7][BI].q))[lane]; const float2 _ds = vload2(0, &h_slm[(BASE)+7][BI].d); XDV.s7 = _ds.x; XSV.s7 = 8.0f * _ds.y; }

    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            h_slm[lid >> 2][lid & 3] = Hq[(ulong)(tk.w + (uint)(lid >> 2)) * 16 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int bi = 0; bi < 4; ++bi) {
            const int b = b0 + bi;
            const uint4 q = qs[b]; const float ds = (float)sc[b];
            const int8 b_mat = (int8)(
                (int)(q.s0 & 0x0F0F0F0Fu), (int)(q.s1 & 0x0F0F0F0Fu),
                (int)(q.s2 & 0x0F0F0F0Fu), (int)(q.s3 & 0x0F0F0F0Fu),
                (int)((q.s0 >> 4) & 0x0F0F0F0Fu), (int)((q.s1 >> 4) & 0x0F0F0F0Fu),
                (int)((q.s2 >> 4) & 0x0F0F0F0Fu), (int)((q.s3 >> 4) & 0x0F0F0F0Fu)
            );
            LD_BH4_A(0, bi, t_cnt0, a0, xd0, xs0)
            acc0 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b_mat, (int8)(0))) * xd0 - xs0);
            if (t_cnt1 > 0) {
                LD_BH4_A(8, bi, t_cnt1, a1, xd1, xs1)
                acc1 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b_mat, (int8)(0))) * xd1 - xs1);
            }
            if (t_cnt2 > 0) {
                LD_BH4_A(16, bi, t_cnt2, a2, xd2, xs2)
                acc2 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b_mat, (int8)(0))) * xd2 - xs2);
            }
            if (t_cnt3 > 0) {
                LD_BH4_A(24, bi, t_cnt3, a3, xd3, xs3)
                acc3 += ds * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b_mat, (int8)(0))) * xd3 - xs3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_BH4_A

    #define ATOM_D8(BASE, CNT, ACC) { \
        if (0 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+0] * 2048 + r), (ACC).s0 * tw_slm[(BASE)+0], memory_order_relaxed, memory_scope_device); \
        if (1 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+1] * 2048 + r), (ACC).s1 * tw_slm[(BASE)+1], memory_order_relaxed, memory_scope_device); \
        if (2 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+2] * 2048 + r), (ACC).s2 * tw_slm[(BASE)+2], memory_order_relaxed, memory_scope_device); \
        if (3 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+3] * 2048 + r), (ACC).s3 * tw_slm[(BASE)+3], memory_order_relaxed, memory_scope_device); \
        if (4 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+4] * 2048 + r), (ACC).s4 * tw_slm[(BASE)+4], memory_order_relaxed, memory_scope_device); \
        if (5 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+5] * 2048 + r), (ACC).s5 * tw_slm[(BASE)+5], memory_order_relaxed, memory_scope_device); \
        if (6 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+6] * 2048 + r), (ACC).s6 * tw_slm[(BASE)+6], memory_order_relaxed, memory_scope_device); \
        if (7 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+7] * 2048 + r), (ACC).s7 * tw_slm[(BASE)+7], memory_order_relaxed, memory_scope_device); \
    }
    ATOM_D8(0,  t_cnt0, acc0)
    if (t_cnt1 > 0) ATOM_D8(8,  t_cnt1, acc1)
    if (t_cnt2 > 0) ATOM_D8(16, t_cnt2, acc2)
    if (t_cnt3 > 0) ATOM_D8(24, t_cnt3, acc3)
    #undef ATOM_D8
}

// 100%-Coalesced SG16 DP4A Batched MoE Down kernel for speculative verify (t_cnt <= 8):
// Grid: (64, n_tiles), local = 256 (16 subgroups of 16 lanes; 2 output rows/sg = 32 rows/WG).
SG16 kernel void moe_dn_q4xe2_m8_batch_sg16(
    global const Expert* experts,
    global const ActQ8_32* Hq,
    global const int* tok_ids,
    global const float* tok_weights,
    global const uint4* tasks,
    uint n_tiles,
    uint m_tok,
    global float* batch_out)
{
    __local ActQ8_32 h_slm[64]; // 4 tokens * 16 blocks = 2.56 KiB
    __local int tids_slm[8];
    __local float tw_slm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int r0 = (int)get_group_id(0) * 32 + sg;
    const int r1 = r0 + 16;

    float8 a0 = (float8)(0.0f);
    float8 a1 = (float8)(0.0f);

    #define DN_ACC_TID(TID, V0, V1) { \
        if ((TID) == 0) { a0.s0 += (V0); a1.s0 += (V1); } \
        else if ((TID) == 1) { a0.s1 += (V0); a1.s1 += (V1); } \
        else if ((TID) == 2) { a0.s2 += (V0); a1.s2 += (V1); } \
        else if ((TID) == 3) { a0.s3 += (V0); a1.s3 += (V1); } \
        else if ((TID) == 4) { a0.s4 += (V0); a1.s4 += (V1); } \
        else if ((TID) == 5) { a0.s5 += (V0); a1.s5 += (V1); } \
        else if ((TID) == 6) { a0.s6 += (V0); a1.s6 += (V1); } \
        else if ((TID) == 7) { a0.s7 += (V0); a1.s7 += (V1); } \
    }

    for (uint ti = 0; ti < n_tiles; ++ti) {
        const uint4 tk = tasks[ti];
        const int t_cnt = min(8, (int)tk.z);
        if (lid < t_cnt) {
            tids_slm[lid] = tok_ids[tk.y + (uint)lid];
            tw_slm[lid] = tok_weights[tk.y + (uint)lid];
        }
        const Expert e = experts[tk.x];
        global const uchar* wd0 = (global const uchar*)e.down.address + (ulong)r0 * e.down.stride;
        global const uchar* wd1 = (global const uchar*)e.down.address + (ulong)r1 * e.down.stride;

        for (int t0 = 0; t0 < t_cnt; t0 += 4) {
            const int tc = min(4, t_cnt - t0);
            if (lid < tc * 16) {
                h_slm[lid] = Hq[(ulong)(tk.w + (uint)(t0 + (lid >> 4))) * 16 + (lid & 15)];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const bool is_q8 = (e.down.codec == 9u);
            const float4 y0 = is_q8 ? dot_q8xe2_m4_slm(wd0, h_slm, 16, 16, tc, lane) : dot_q4xe2_m4_slm(wd0, h_slm, 16, 16, tc, lane);
            const float4 y1 = is_q8 ? dot_q8xe2_m4_slm(wd1, h_slm, 16, 16, tc, lane) : dot_q4xe2_m4_slm(wd1, h_slm, 16, 16, tc, lane);

            if (lane == 0) {
                DN_ACC_TID(tids_slm[t0 + 0], y0.s0 * tw_slm[t0 + 0], y1.s0 * tw_slm[t0 + 0])
                if (tc > 1) DN_ACC_TID(tids_slm[t0 + 1], y0.s1 * tw_slm[t0 + 1], y1.s1 * tw_slm[t0 + 1])
                if (tc > 2) DN_ACC_TID(tids_slm[t0 + 2], y0.s2 * tw_slm[t0 + 2], y1.s2 * tw_slm[t0 + 2])
                if (tc > 3) DN_ACC_TID(tids_slm[t0 + 3], y0.s3 * tw_slm[t0 + 3], y1.s3 * tw_slm[t0 + 3])
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (lane == 0) {
        if (0u < m_tok) { batch_out[0ul * 2048 + r0] += a0.s0; batch_out[0ul * 2048 + r1] += a1.s0; }
        if (1u < m_tok) { batch_out[1ul * 2048 + r0] += a0.s1; batch_out[1ul * 2048 + r1] += a1.s1; }
        if (2u < m_tok) { batch_out[2ul * 2048 + r0] += a0.s2; batch_out[2ul * 2048 + r1] += a1.s2; }
        if (3u < m_tok) { batch_out[3ul * 2048 + r0] += a0.s3; batch_out[3ul * 2048 + r1] += a1.s3; }
        if (4u < m_tok) { batch_out[4ul * 2048 + r0] += a0.s4; batch_out[4ul * 2048 + r1] += a1.s4; }
        if (5u < m_tok) { batch_out[5ul * 2048 + r0] += a0.s5; batch_out[5ul * 2048 + r1] += a1.s5; }
        if (6u < m_tok) { batch_out[6ul * 2048 + r0] += a0.s6; batch_out[6ul * 2048 + r1] += a1.s6; }
        if (7u < m_tok) { batch_out[7ul * 2048 + r0] += a0.s7; batch_out[7ul * 2048 + r1] += a1.s7; }
    }
    #undef DN_ACC_TID
}
#endif

