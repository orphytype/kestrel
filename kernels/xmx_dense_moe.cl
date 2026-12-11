#define XMX_LOAD_A0(SLM, BI, MCNT0) \
    XMX_A_TYPE a0 = (XMX_A_TYPE)(0); float8 xd0 = (float8)(0.0f); \
    if (0 < (MCNT0)) { a0.s0 = ((__local const XMX_A_ELEM*)(SLM[0][BI].q))[lane]; xd0.s0 = SLM[0][BI].d; } \
    if (1 < (MCNT0)) { a0.s1 = ((__local const XMX_A_ELEM*)(SLM[1][BI].q))[lane]; xd0.s1 = SLM[1][BI].d; } \
    if (2 < (MCNT0)) { a0.s2 = ((__local const XMX_A_ELEM*)(SLM[2][BI].q))[lane]; xd0.s2 = SLM[2][BI].d; } \
    if (3 < (MCNT0)) { a0.s3 = ((__local const XMX_A_ELEM*)(SLM[3][BI].q))[lane]; xd0.s3 = SLM[3][BI].d; } \
    if (4 < (MCNT0)) { a0.s4 = ((__local const XMX_A_ELEM*)(SLM[4][BI].q))[lane]; xd0.s4 = SLM[4][BI].d; } \
    if (5 < (MCNT0)) { a0.s5 = ((__local const XMX_A_ELEM*)(SLM[5][BI].q))[lane]; xd0.s5 = SLM[5][BI].d; } \
    if (6 < (MCNT0)) { a0.s6 = ((__local const XMX_A_ELEM*)(SLM[6][BI].q))[lane]; xd0.s6 = SLM[6][BI].d; } \
    if (7 < (MCNT0)) { a0.s7 = ((__local const XMX_A_ELEM*)(SLM[7][BI].q))[lane]; xd0.s7 = SLM[7][BI].d; }

#define XMX_LOAD_A1(SLM, BI, MCNT1) \
    XMX_A_TYPE a1 = (XMX_A_TYPE)(0); float8 xd1 = (float8)(0.0f); \
    if (0 < (MCNT1)) { a1.s0 = ((__local const XMX_A_ELEM*)(SLM[8][BI].q))[lane];  xd1.s0 = SLM[8][BI].d; } \
    if (1 < (MCNT1)) { a1.s1 = ((__local const XMX_A_ELEM*)(SLM[9][BI].q))[lane];  xd1.s1 = SLM[9][BI].d; } \
    if (2 < (MCNT1)) { a1.s2 = ((__local const XMX_A_ELEM*)(SLM[10][BI].q))[lane]; xd1.s2 = SLM[10][BI].d; } \
    if (3 < (MCNT1)) { a1.s3 = ((__local const XMX_A_ELEM*)(SLM[11][BI].q))[lane]; xd1.s3 = SLM[11][BI].d; } \
    if (4 < (MCNT1)) { a1.s4 = ((__local const XMX_A_ELEM*)(SLM[12][BI].q))[lane]; xd1.s4 = SLM[12][BI].d; } \
    if (5 < (MCNT1)) { a1.s5 = ((__local const XMX_A_ELEM*)(SLM[13][BI].q))[lane]; xd1.s5 = SLM[13][BI].d; } \
    if (6 < (MCNT1)) { a1.s6 = ((__local const XMX_A_ELEM*)(SLM[14][BI].q))[lane]; xd1.s6 = SLM[14][BI].d; } \
    if (7 < (MCNT1)) { a1.s7 = ((__local const XMX_A_ELEM*)(SLM[15][BI].q))[lane]; xd1.s7 = SLM[15][BI].d; }

#define XMX_LOAD_XS0(SLM, BI, MCNT0) \
    float8 xs0 = (float8)(0.0f); \
    if (0 < (MCNT0)) xs0.s0 = SLM[0][BI].s; if (1 < (MCNT0)) xs0.s1 = SLM[1][BI].s; \
    if (2 < (MCNT0)) xs0.s2 = SLM[2][BI].s; if (3 < (MCNT0)) xs0.s3 = SLM[3][BI].s; \
    if (4 < (MCNT0)) xs0.s4 = SLM[4][BI].s; if (5 < (MCNT0)) xs0.s5 = SLM[5][BI].s; \
    if (6 < (MCNT0)) xs0.s6 = SLM[6][BI].s; if (7 < (MCNT0)) xs0.s7 = SLM[7][BI].s;

#define XMX_LOAD_XS1(SLM, BI, MCNT1) \
    float8 xs1 = (float8)(0.0f); \
    if (0 < (MCNT1)) xs1.s0 = SLM[8][BI].s;  if (1 < (MCNT1)) xs1.s1 = SLM[9][BI].s; \
    if (2 < (MCNT1)) xs1.s2 = SLM[10][BI].s; if (3 < (MCNT1)) xs1.s3 = SLM[11][BI].s; \
    if (4 < (MCNT1)) xs1.s4 = SLM[12][BI].s; if (5 < (MCNT1)) xs1.s5 = SLM[13][BI].s; \
    if (6 < (MCNT1)) xs1.s6 = SLM[14][BI].s; if (7 < (MCNT1)) xs1.s7 = SLM[15][BI].s;

#define XMX_STORE_Y(Y, M0, N, R, MCNT0, MCNT1, ACC0, ACC1) \
    if (0 < (MCNT0)) (Y)[(ulong)((M0) + 0) * (N) + (R)] = (ACC0).s0; \
    if (1 < (MCNT0)) (Y)[(ulong)((M0) + 1) * (N) + (R)] = (ACC0).s1; \
    if (2 < (MCNT0)) (Y)[(ulong)((M0) + 2) * (N) + (R)] = (ACC0).s2; \
    if (3 < (MCNT0)) (Y)[(ulong)((M0) + 3) * (N) + (R)] = (ACC0).s3; \
    if (4 < (MCNT0)) (Y)[(ulong)((M0) + 4) * (N) + (R)] = (ACC0).s4; \
    if (5 < (MCNT0)) (Y)[(ulong)((M0) + 5) * (N) + (R)] = (ACC0).s5; \
    if (6 < (MCNT0)) (Y)[(ulong)((M0) + 6) * (N) + (R)] = (ACC0).s6; \
    if (7 < (MCNT0)) (Y)[(ulong)((M0) + 7) * (N) + (R)] = (ACC0).s7; \
    if (0 < (MCNT1)) (Y)[(ulong)((M0) + 8) * (N) + (R)] = (ACC1).s0; \
    if (1 < (MCNT1)) (Y)[(ulong)((M0) + 9) * (N) + (R)] = (ACC1).s1; \
    if (2 < (MCNT1)) (Y)[(ulong)((M0) + 10) * (N) + (R)] = (ACC1).s2; \
    if (3 < (MCNT1)) (Y)[(ulong)((M0) + 11) * (N) + (R)] = (ACC1).s3; \
    if (4 < (MCNT1)) (Y)[(ulong)((M0) + 12) * (N) + (R)] = (ACC1).s4; \
    if (5 < (MCNT1)) (Y)[(ulong)((M0) + 13) * (N) + (R)] = (ACC1).s5; \
    if (6 < (MCNT1)) (Y)[(ulong)((M0) + 14) * (N) + (R)] = (ACC1).s6; \
    if (7 < (MCNT1)) (Y)[(ulong)((M0) + 15) * (N) + (R)] = (ACC1).s7;

XMX_SG kernel void gemm_q8_0_xmx_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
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
    const int m_cnt = min(16, M - m0), m_cnt0 = min(8, m_cnt), m_cnt1 = max(0, m_cnt - 8);
    global const uchar* row = W + (ulong)(valid_r ? r : (N - 1)) * row_bytes;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b_cnt = min(4, nb - b0);
        if (b_cnt == 4) {
            if (lid < (m_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)(m0 + (lid >> 2)) * nb + (b0 + (lid & 3))];
        } else if (lid < m_cnt * b_cnt) {
            const int ti = lid / b_cnt, bi = lid - ti * b_cnt;
            x_slm[ti][bi] = Xq[(ulong)(m0 + ti) * nb + (b0 + bi)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r0 < N && m0 < M) {
            for (int bi = 0; bi < b_cnt; ++bi) {
                global const uchar* blk = row + (ulong)(b0 + bi) * 34;
                const float dw = ld_f16_al(blk);
                const int8 bm = (int8)(
                    (int)ld_u32_u16(blk + 2),  (int)ld_u32_u16(blk + 6),
                    (int)ld_u32_u16(blk + 10), (int)ld_u32_u16(blk + 14),
                    (int)ld_u32_u16(blk + 18), (int)ld_u32_u16(blk + 22),
                    (int)ld_u32_u16(blk + 26), (int)ld_u32_u16(blk + 30)
                );
                XMX_LOAD_A0(x_slm, bi, m_cnt0)
                acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0);
                if (m_cnt1 > 0) {
                    XMX_LOAD_A1(x_slm, bi, m_cnt1)
                    acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid_r && m0 < M) { XMX_STORE_Y(Y, m0, N, r, m_cnt0, m_cnt1, acc0, acc1) }
}

XMX_SG kernel void gemm_q4k_xmx_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                   int M, int N, int K, ulong row_bytes) {
    __local ActQ8_32 x_slm[16][4];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 16;
    const bool valid_r = (r < N);
    const int nb = K >> 5, nsb = K >> 8;
    const int m_cnt = min(16, M - m0), m_cnt0 = min(8, m_cnt), m_cnt1 = max(0, m_cnt - 8);
    global const uchar* row = W + (ulong)(valid_r ? r : (N - 1)) * row_bytes;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int sb = 0; sb < nsb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 144;
        const float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int b0 = sb * 8 + half_i * 4;
            if (lid < (m_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)(m0 + (lid >> 2)) * nb + (b0 + (lid & 3))];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (r0 < N && m0 < M) {
                for (int bi = 0; bi < 4; ++bi) {
                    const int ib = half_i * 4 + bi;
                    uchar sc, mn; get_scale_min_k4_dev(ib, blk + 4, &sc, &mn);
                    const float dw = d * (float)sc, dmin = dm * (float)mn;
                    global const uchar* q = blk + 16 + (ib >> 1) * 32;
                    const uint sh = (ib & 1) ? 4u : 0u;
                    const int8 bm = (int8)(
                        (int)((ld_u32_u16(q + 0)  >> sh) & 0x0F0F0F0Fu), (int)((ld_u32_u16(q + 4)  >> sh) & 0x0F0F0F0Fu),
                        (int)((ld_u32_u16(q + 8)  >> sh) & 0x0F0F0F0Fu), (int)((ld_u32_u16(q + 12) >> sh) & 0x0F0F0F0Fu),
                        (int)((ld_u32_u16(q + 16) >> sh) & 0x0F0F0F0Fu), (int)((ld_u32_u16(q + 20) >> sh) & 0x0F0F0F0Fu),
                        (int)((ld_u32_u16(q + 24) >> sh) & 0x0F0F0F0Fu), (int)((ld_u32_u16(q + 28) >> sh) & 0x0F0F0F0Fu)
                    );
                    XMX_LOAD_A0(x_slm, bi, m_cnt0) XMX_LOAD_XS0(x_slm, bi, m_cnt0)
                    acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0) - dmin * xs0;
                    if (m_cnt1 > 0) {
                        XMX_LOAD_A1(x_slm, bi, m_cnt1) XMX_LOAD_XS1(x_slm, bi, m_cnt1)
                        acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1) - dmin * xs1;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (valid_r && m0 < M) { XMX_STORE_Y(Y, m0, N, r, m_cnt0, m_cnt1, acc0, acc1) }
}

XMX_SG kernel void gemm_q5k_xmx_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                   int M, int N, int K, ulong row_bytes) {
    __local ActQ8_32 x_slm[16][4];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 16;
    const bool valid_r = (r < N);
    const int nb = K >> 5, nsb = K >> 8;
    const int m_cnt = min(16, M - m0), m_cnt0 = min(8, m_cnt), m_cnt1 = max(0, m_cnt - 8);
    global const uchar* row = W + (ulong)(valid_r ? r : (N - 1)) * row_bytes;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int sb = 0; sb < nsb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 176;
        const float d = ld_f16_al(blk), dm = ld_f16_al(blk + 2);
        const uint qh0 = ld_u32_u16(blk + 16), qh1 = ld_u32_u16(blk + 20), qh2 = ld_u32_u16(blk + 24), qh3 = ld_u32_u16(blk + 28);
        const uint qh4 = ld_u32_u16(blk + 32), qh5 = ld_u32_u16(blk + 36), qh6 = ld_u32_u16(blk + 40), qh7 = ld_u32_u16(blk + 44);
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int b0 = sb * 8 + half_i * 4;
            if (lid < (m_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)(m0 + (lid >> 2)) * nb + (b0 + (lid & 3))];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (r0 < N && m0 < M) {
                for (int bi = 0; bi < 4; ++bi) {
                    const int ib = half_i * 4 + bi;
                    uchar sc, mn; get_scale_min_k4_dev(ib, blk + 4, &sc, &mn);
                    const float dw = d * (float)sc, dmin = dm * (float)mn;
                    global const uchar* ql = blk + 48 + (ib >> 1) * 32;
                    const uint qsh = (ib & 1) ? 4u : 0u;
                    const uint hsh = (uint)ib;
                    const int8 bm = (int8)(
                        (int)(((ld_u32_u16(ql + 0)  >> qsh) & 0x0F0F0F0Fu) | (((qh0 >> hsh) & 0x01010101u) << 4)),
                        (int)(((ld_u32_u16(ql + 4)  >> qsh) & 0x0F0F0F0Fu) | (((qh1 >> hsh) & 0x01010101u) << 4)),
                        (int)(((ld_u32_u16(ql + 8)  >> qsh) & 0x0F0F0F0Fu) | (((qh2 >> hsh) & 0x01010101u) << 4)),
                        (int)(((ld_u32_u16(ql + 12) >> qsh) & 0x0F0F0F0Fu) | (((qh3 >> hsh) & 0x01010101u) << 4)),
                        (int)(((ld_u32_u16(ql + 16) >> qsh) & 0x0F0F0F0Fu) | (((qh4 >> hsh) & 0x01010101u) << 4)),
                        (int)(((ld_u32_u16(ql + 20) >> qsh) & 0x0F0F0F0Fu) | (((qh5 >> hsh) & 0x01010101u) << 4)),
                        (int)(((ld_u32_u16(ql + 24) >> qsh) & 0x0F0F0F0Fu) | (((qh6 >> hsh) & 0x01010101u) << 4)),
                        (int)(((ld_u32_u16(ql + 28) >> qsh) & 0x0F0F0F0Fu) | (((qh7 >> hsh) & 0x01010101u) << 4))
                    );
                    XMX_LOAD_A0(x_slm, bi, m_cnt0) XMX_LOAD_XS0(x_slm, bi, m_cnt0)
                    acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0) - dmin * xs0;
                    if (m_cnt1 > 0) {
                        XMX_LOAD_A1(x_slm, bi, m_cnt1) XMX_LOAD_XS1(x_slm, bi, m_cnt1)
                        acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1) - dmin * xs1;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (valid_r && m0 < M) { XMX_STORE_Y(Y, m0, N, r, m_cnt0, m_cnt1, acc0, acc1) }
}

XMX_SG kernel void gemm_q6k_xmx_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                   int M, int N, int K, ulong row_bytes) {
    __local ActQ8_32 x_slm[16][4];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 16;
    const bool valid_r = (r < N);
    const int nb = K >> 5, nsb = K >> 8;
    const int m_cnt = min(16, M - m0), m_cnt0 = min(8, m_cnt), m_cnt1 = max(0, m_cnt - 8);
    global const uchar* row = W + (ulong)(valid_r ? r : (N - 1)) * row_bytes;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int sb = 0; sb < nsb; ++sb) {
        global const uchar* blk = row + (ulong)sb * 210;
        const float d = ld_f16_al(blk + 208);
        global const char* sc_all = (global const char*)(blk + 192);
        for (int hi = 0; hi < 2; ++hi) {
            const int b0 = sb * 8 + hi * 4;
            if (lid < (m_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)(m0 + (lid >> 2)) * nb + (b0 + (lid & 3))];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (r0 < N && m0 < M) {
                global const uchar* qh = blk + 128 + hi * 32;
                const uint h0 = ld_u32_u16(qh + 0),  h1 = ld_u32_u16(qh + 4),  h2 = ld_u32_u16(qh + 8),  h3 = ld_u32_u16(qh + 12);
                const uint h4 = ld_u32_u16(qh + 16), h5 = ld_u32_u16(qh + 20), h6 = ld_u32_u16(qh + 24), h7 = ld_u32_u16(qh + 28);
                for (int qi = 0; qi < 4; ++qi) {
                    global const uchar* ql = blk + hi * 64 + ((qi & 1) ? 32 : 0);
                    const uint ql_sh = (qi >= 2) ? 4u : 0u;
                    const uint qh_sh = (uint)(qi * 2);
                    const float dw0 = d * (float)sc_all[hi * 8 + qi * 2 + 0];
                    const float dw1 = d * (float)sc_all[hi * 8 + qi * 2 + 1];
                    #define Q6W(O, HV) (int)(((((ld_u32_u16(ql + (O)) >> ql_sh) & 0x0F0F0F0Fu) | ((((HV) >> qh_sh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u)
                    const int8 bm0 = (int8)(Q6W(0, h0), Q6W(4, h1), Q6W(8, h2), Q6W(12, h3), 0, 0, 0, 0);
                    const int8 bm1 = (int8)(0, 0, 0, 0, Q6W(16, h4), Q6W(20, h5), Q6W(24, h6), Q6W(28, h7));
                    #undef Q6W
                    XMX_LOAD_A0(x_slm, qi, m_cnt0)
                    acc0 += dw0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm0, (int8)(0))) * xd0)
                          + dw1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm1, (int8)(0))) * xd0);
                    if (m_cnt1 > 0) {
                        XMX_LOAD_A1(x_slm, qi, m_cnt1)
                        acc1 += dw0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm0, (int8)(0))) * xd1)
                              + dw1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm1, (int8)(0))) * xd1);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (valid_r && m0 < M) { XMX_STORE_Y(Y, m0, N, r, m_cnt0, m_cnt1, acc0, acc1) }
}

inline void unpack_iq4xs_b32(global const uchar* row, int b, int8* bm, float* dw) {
    const int sb = b >> 3, ib = b & 7;
    global const uchar* blk = row + (ulong)sb * 136;
    const float d = ld_f16_al(blk);
    const uint sh = ld_u16_al(blk + 2);
    const int lo = (blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
    const int hi = (int)(((sh >> (2 * ib)) & 3u) << 4);
    *dw = d * (float)((lo | hi) - 32);
    global const uchar* q = blk + 8 + ib * 16;
    #define I4L(O) pack4_s8(IQ4NL_LUT[q[(O)+0]&15u], IQ4NL_LUT[q[(O)+1]&15u], IQ4NL_LUT[q[(O)+2]&15u], IQ4NL_LUT[q[(O)+3]&15u])
    #define I4H(O) pack4_s8(IQ4NL_LUT[q[(O)+0]>>4],  IQ4NL_LUT[q[(O)+1]>>4],  IQ4NL_LUT[q[(O)+2]>>4],  IQ4NL_LUT[q[(O)+3]>>4])
    *bm = (int8)(I4L(0), I4L(4), I4L(8), I4L(12), I4H(0), I4H(4), I4H(8), I4H(12));
    #undef I4L
    #undef I4H
}

inline void unpack_iq3s_b32_slm(global const uchar* row, int b, __local const uint* gt, int8* bm, float* dw) {
    const int sb = b >> 3, ib = b & 7;
    global const uchar* blk = row + (ulong)sb * 110;
    const uchar scb = blk[106 + (ib >> 1)];
    *dw = ld_f16_al(blk) * (float)(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 15u)));
    const uchar qh = blk[66 + ib];
    global const uchar* qs = blk + 2 + ib * 8;
    global const uchar* sg = blk + 74 + ib * 4;
    *bm = (int8)(
        apply_sign4_swar(gt[qs[0] | (((uint)qh << 8) & 256u)], sg[0], 0),
        apply_sign4_swar(gt[qs[1] | (((uint)qh << 7) & 256u)], sg[0], 4),
        apply_sign4_swar(gt[qs[2] | (((uint)qh << 6) & 256u)], sg[1], 0),
        apply_sign4_swar(gt[qs[3] | (((uint)qh << 5) & 256u)], sg[1], 4),
        apply_sign4_swar(gt[qs[4] | (((uint)qh << 4) & 256u)], sg[2], 0),
        apply_sign4_swar(gt[qs[5] | (((uint)qh << 3) & 256u)], sg[2], 4),
        apply_sign4_swar(gt[qs[6] | (((uint)qh << 2) & 256u)], sg[3], 0),
        apply_sign4_swar(gt[qs[7] | (((uint)qh << 1) & 256u)], sg[3], 4)
    );
}

inline void unpack_iq3xxs_b32_slm(global const uchar* row, int b, __local const uint* gt, __local const uchar* ks, int8* bm, float* dw) {
    const int sb = b >> 3, ib = b & 7;
    global const uchar* blk = row + (ulong)sb * 98;
    const uint aux = ld_u32_u16(blk + 66 + ib * 4);
    *dw = ld_f16_al(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
    global const uchar* qs = blk + 2 + ib * 8;
    const uchar s0 = ks[(aux >> 0) & 127u], s1 = ks[(aux >> 7) & 127u];
    const uchar s2 = ks[(aux >> 14) & 127u], s3 = ks[(aux >> 21) & 127u];
    *bm = (int8)(
        apply_sign4_swar(gt[qs[0]], s0, 0), apply_sign4_swar(gt[qs[1]], s0, 4),
        apply_sign4_swar(gt[qs[2]], s1, 0), apply_sign4_swar(gt[qs[3]], s1, 4),
        apply_sign4_swar(gt[qs[4]], s2, 0), apply_sign4_swar(gt[qs[5]], s2, 4),
        apply_sign4_swar(gt[qs[6]], s3, 0), apply_sign4_swar(gt[qs[7]], s3, 4)
    );
}

XMX_SG kernel void moe_gu_iq4xs_xmx_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Xq, global const uchar* grid,
    global const int* tok_ids, int n_tok, global float* hidden_out)
{
    __local ActQ8_32 x_slm[16][4];
    __local int tids_slm[16];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[t0 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool valid = (r < 512 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)(valid ? r : 0) * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)(valid ? r : 0) * e.up.stride;
    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f), ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bg, bu; float dg, du;
                unpack_iq4xs_b32(wg, b0 + bi, &bg, &dg);
                unpack_iq4xs_b32(wu, b0 + bi, &bu, &du);
                XMX_LOAD_A0(x_slm, bi, t_cnt0)
                ag0 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0);
                au0 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(x_slm, bi, t_cnt1)
                    ag1 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1);
                    au1 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        const float8 o0 = ag0 * au0 / (1.0f + exp(-ag0));
        const float8 o1 = ag1 * au1 / (1.0f + exp(-ag1));
        XMX_STORE_Y(hidden_out, t0, 512, r, t_cnt0, t_cnt1, o0, o1)
    }
}

XMX_SG kernel void moe_dn_iq4xs_xmx_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Hq, global const uchar* grid,
    global const int* tok_ids, global const float* tok_weights, int n_tok, global float* batch_out)
{
    __local ActQ8_32 h_slm[16][4];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    const bool valid = (r < 2048 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)(valid ? r : 0) * e.down.stride;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) h_slm[lid >> 2][lid & 3] = Hq[(ulong)(t0 + (lid >> 2)) * 16 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bm; float dw;
                unpack_iq4xs_b32(wd, b0 + bi, &bm, &dw);
                XMX_LOAD_A0(h_slm, bi, t_cnt0)
                acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(h_slm, bi, t_cnt1)
                    acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        if (0 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 0] * 2048 + r] += acc0.s0 * tok_weights[t0 + 0];
        if (1 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 1] * 2048 + r] += acc0.s1 * tok_weights[t0 + 1];
        if (2 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 2] * 2048 + r] += acc0.s2 * tok_weights[t0 + 2];
        if (3 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 3] * 2048 + r] += acc0.s3 * tok_weights[t0 + 3];
        if (4 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 4] * 2048 + r] += acc0.s4 * tok_weights[t0 + 4];
        if (5 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 5] * 2048 + r] += acc0.s5 * tok_weights[t0 + 5];
        if (6 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 6] * 2048 + r] += acc0.s6 * tok_weights[t0 + 6];
        if (7 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 7] * 2048 + r] += acc0.s7 * tok_weights[t0 + 7];
        if (t_cnt1 > 0) {
            if (0 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 8] * 2048 + r] += acc1.s0 * tok_weights[t0 + 8];
            if (1 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 9] * 2048 + r] += acc1.s1 * tok_weights[t0 + 9];
            if (2 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 10] * 2048 + r] += acc1.s2 * tok_weights[t0 + 10];
            if (3 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 11] * 2048 + r] += acc1.s3 * tok_weights[t0 + 11];
            if (4 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 12] * 2048 + r] += acc1.s4 * tok_weights[t0 + 12];
            if (5 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 13] * 2048 + r] += acc1.s5 * tok_weights[t0 + 13];
            if (6 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 14] * 2048 + r] += acc1.s6 * tok_weights[t0 + 14];
            if (7 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 15] * 2048 + r] += acc1.s7 * tok_weights[t0 + 15];
        }
    }
}

XMX_SG kernel void moe_gu_iq3s_xmx_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Xq, global const uchar* grid,
    global const int* tok_ids, int n_tok, global float* hidden_out)
{
    __local ActQ8_32 x_slm[16][4];
    __local uint g3s_slm[512];
    __local int tids_slm[16];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[t0 + lid];
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    g3s_slm[lid] = gt[lid]; g3s_slm[lid + 128] = gt[lid + 128];
    g3s_slm[lid + 256] = gt[lid + 256]; g3s_slm[lid + 384] = gt[lid + 384];
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool valid = (r < 512 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)(valid ? r : 0) * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)(valid ? r : 0) * e.up.stride;
    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f), ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bg, bu; float dg, du;
                unpack_iq3s_b32_slm(wg, b0 + bi, g3s_slm, &bg, &dg);
                unpack_iq3s_b32_slm(wu, b0 + bi, g3s_slm, &bu, &du);
                XMX_LOAD_A0(x_slm, bi, t_cnt0)
                ag0 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0);
                au0 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(x_slm, bi, t_cnt1)
                    ag1 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1);
                    au1 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        const float8 o0 = ag0 * au0 / (1.0f + exp(-ag0));
        const float8 o1 = ag1 * au1 / (1.0f + exp(-ag1));
        XMX_STORE_Y(hidden_out, t0, 512, r, t_cnt0, t_cnt1, o0, o1)
    }
}

XMX_SG kernel void moe_dn_iq3s_xmx_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Hq, global const uchar* grid,
    global const int* tok_ids, global const float* tok_weights, int n_tok, global float* batch_out)
{
    __local ActQ8_32 h_slm[16][4];
    __local uint g3s_slm[512];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    g3s_slm[lid] = gt[lid]; g3s_slm[lid + 128] = gt[lid + 128];
    g3s_slm[lid + 256] = gt[lid + 256]; g3s_slm[lid + 384] = gt[lid + 384];
    const bool valid = (r < 2048 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)(valid ? r : 0) * e.down.stride;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) h_slm[lid >> 2][lid & 3] = Hq[(ulong)(t0 + (lid >> 2)) * 16 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bm; float dw;
                unpack_iq3s_b32_slm(wd, b0 + bi, g3s_slm, &bm, &dw);
                XMX_LOAD_A0(h_slm, bi, t_cnt0)
                acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(h_slm, bi, t_cnt1)
                    acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        if (0 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 0] * 2048 + r] += acc0.s0 * tok_weights[t0 + 0];
        if (1 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 1] * 2048 + r] += acc0.s1 * tok_weights[t0 + 1];
        if (2 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 2] * 2048 + r] += acc0.s2 * tok_weights[t0 + 2];
        if (3 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 3] * 2048 + r] += acc0.s3 * tok_weights[t0 + 3];
        if (4 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 4] * 2048 + r] += acc0.s4 * tok_weights[t0 + 4];
        if (5 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 5] * 2048 + r] += acc0.s5 * tok_weights[t0 + 5];
        if (6 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 6] * 2048 + r] += acc0.s6 * tok_weights[t0 + 6];
        if (7 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 7] * 2048 + r] += acc0.s7 * tok_weights[t0 + 7];
        if (t_cnt1 > 0) {
            if (0 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 8] * 2048 + r] += acc1.s0 * tok_weights[t0 + 8];
            if (1 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 9] * 2048 + r] += acc1.s1 * tok_weights[t0 + 9];
            if (2 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 10] * 2048 + r] += acc1.s2 * tok_weights[t0 + 10];
            if (3 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 11] * 2048 + r] += acc1.s3 * tok_weights[t0 + 11];
            if (4 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 12] * 2048 + r] += acc1.s4 * tok_weights[t0 + 12];
            if (5 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 13] * 2048 + r] += acc1.s5 * tok_weights[t0 + 13];
            if (6 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 14] * 2048 + r] += acc1.s6 * tok_weights[t0 + 14];
            if (7 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 15] * 2048 + r] += acc1.s7 * tok_weights[t0 + 15];
        }
    }
}

XMX_SG kernel void moe_gu_iq3xxs_xmx_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Xq, global const uchar* grid,
    global const int* tok_ids, int n_tok, global float* hidden_out)
{
    __local ActQ8_32 x_slm[16][4];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    __local int tids_slm[16];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[t0 + lid];
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    g3x_slm[lid] = gt[lid]; g3x_slm[lid + 128] = gt[lid + 128];
    ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool valid = (r < 512 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)(valid ? r : 0) * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)(valid ? r : 0) * e.up.stride;
    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f), ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bg, bu; float dg, du;
                unpack_iq3xxs_b32_slm(wg, b0 + bi, g3x_slm, ks_slm, &bg, &dg);
                unpack_iq3xxs_b32_slm(wu, b0 + bi, g3x_slm, ks_slm, &bu, &du);
                XMX_LOAD_A0(x_slm, bi, t_cnt0)
                ag0 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0);
                au0 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(x_slm, bi, t_cnt1)
                    ag1 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1);
                    au1 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        const float8 o0 = ag0 * au0 / (1.0f + exp(-ag0));
        const float8 o1 = ag1 * au1 / (1.0f + exp(-ag1));
        XMX_STORE_Y(hidden_out, t0, 512, r, t_cnt0, t_cnt1, o0, o1)
    }
}

XMX_SG kernel void moe_dn_iq3xxs_xmx_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Hq, global const uchar* grid,
    global const int* tok_ids, global const float* tok_weights, int n_tok, global float* batch_out)
{
    __local ActQ8_32 h_slm[16][4];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    g3x_slm[lid] = gt[lid]; g3x_slm[lid + 128] = gt[lid + 128];
    ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
    const bool valid = (r < 2048 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)(valid ? r : 0) * e.down.stride;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) h_slm[lid >> 2][lid & 3] = Hq[(ulong)(t0 + (lid >> 2)) * 16 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bm; float dw;
                unpack_iq3xxs_b32_slm(wd, b0 + bi, g3x_slm, ks_slm, &bm, &dw);
                XMX_LOAD_A0(h_slm, bi, t_cnt0)
                acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(h_slm, bi, t_cnt1)
                    acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        if (0 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 0] * 2048 + r] += acc0.s0 * tok_weights[t0 + 0];
        if (1 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 1] * 2048 + r] += acc0.s1 * tok_weights[t0 + 1];
        if (2 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 2] * 2048 + r] += acc0.s2 * tok_weights[t0 + 2];
        if (3 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 3] * 2048 + r] += acc0.s3 * tok_weights[t0 + 3];
        if (4 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 4] * 2048 + r] += acc0.s4 * tok_weights[t0 + 4];
        if (5 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 5] * 2048 + r] += acc0.s5 * tok_weights[t0 + 5];
        if (6 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 6] * 2048 + r] += acc0.s6 * tok_weights[t0 + 6];
        if (7 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 7] * 2048 + r] += acc0.s7 * tok_weights[t0 + 7];
        if (t_cnt1 > 0) {
            if (0 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 8] * 2048 + r] += acc1.s0 * tok_weights[t0 + 8];
            if (1 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 9] * 2048 + r] += acc1.s1 * tok_weights[t0 + 9];
            if (2 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 10] * 2048 + r] += acc1.s2 * tok_weights[t0 + 10];
            if (3 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 11] * 2048 + r] += acc1.s3 * tok_weights[t0 + 11];
            if (4 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 12] * 2048 + r] += acc1.s4 * tok_weights[t0 + 12];
            if (5 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 13] * 2048 + r] += acc1.s5 * tok_weights[t0 + 13];
            if (6 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 14] * 2048 + r] += acc1.s6 * tok_weights[t0 + 14];
            if (7 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 15] * 2048 + r] += acc1.s7 * tok_weights[t0 + 15];
        }
    }
}

inline void unpack_misc_b32(global const uchar* row, uint codec, int b, int K, global const uchar* grid,
                            int8* b0, float* dw0, float* dmin, int* has2, int8* b1, float* dw1) {
    *dmin = 0.0f; *has2 = 0;
    if (codec == 12u) {
        const int sb = b >> 3, ib = b & 7, is_hi = ib & 1;
        global const uchar* blk = row + (ulong)sb * 144;
        uchar sc, mn; get_scale_min_k4_dev(ib, blk + 4, &sc, &mn);
        *dw0 = ld_f16_al(blk) * (float)sc; *dmin = ld_f16_al(blk + 2) * (float)mn;
        global const uchar* q = blk + 16 + (ib >> 1) * 32;
        const uint sh = is_hi ? 4u : 0u;
        *b0 = (int8)(
            (int)((ld_u32_u16(q+0)>>sh)&0x0F0F0F0Fu),  (int)((ld_u32_u16(q+4)>>sh)&0x0F0F0F0Fu),
            (int)((ld_u32_u16(q+8)>>sh)&0x0F0F0F0Fu),  (int)((ld_u32_u16(q+12)>>sh)&0x0F0F0F0Fu),
            (int)((ld_u32_u16(q+16)>>sh)&0x0F0F0F0Fu), (int)((ld_u32_u16(q+20)>>sh)&0x0F0F0F0Fu),
            (int)((ld_u32_u16(q+24)>>sh)&0x0F0F0F0Fu), (int)((ld_u32_u16(q+28)>>sh)&0x0F0F0F0Fu)
        );
    } else if (codec == 8u) {
        global const uchar* blk = row + (ulong)b * 34;
        *dw0 = ld_f16_al(blk);
        *b0 = (int8)((int)ld_u32_u16(blk+2),(int)ld_u32_u16(blk+6),(int)ld_u32_u16(blk+10),(int)ld_u32_u16(blk+14),
                     (int)ld_u32_u16(blk+18),(int)ld_u32_u16(blk+22),(int)ld_u32_u16(blk+26),(int)ld_u32_u16(blk+30));
    } else if (codec == 9u) {
        global const int4* qs = (global const int4*)row;
        global const half* sc = (global const half*)(row + (ulong)K);
        const int4 q0 = qs[2 * b];
        const int4 q1 = qs[2 * b + 1];
        *dw0 = (float)sc[b];
        *b0 = (int8)(q0.s0, q0.s1, q0.s2, q0.s3, q1.s0, q1.s1, q1.s2, q1.s3);
    } else if (codec == 14u) {
        const int sb = b >> 3, ib = b & 7, hi = ib >> 2, qi = ib & 3;
        global const uchar* blk = row + (ulong)sb * 210;
        const float d = ld_f16_al(blk + 208);
        global const uchar* ql = blk + hi * 64 + ((qi & 1) ? 32 : 0);
        const uint ql_sh = (qi >= 2) ? 4u : 0u;
        global const uchar* qh = blk + 128 + hi * 32;
        const uint qh_sh = (uint)(qi * 2);
        global const char* sc = (global const char*)(blk + 192 + hi * 8 + qi * 2);
        *dw0 = d * (float)sc[0]; *dw1 = d * (float)sc[1]; *has2 = 1;
        #define Q6M(O) (int)(((((ld_u32_u16(ql+(O))>>ql_sh)&0x0F0F0F0Fu)|(((ld_u32_u16(qh+(O))>>qh_sh)&0x03030303u)<<4))+0x60606060u)^0x80808080u)
        *b0 = (int8)(Q6M(0), Q6M(4), Q6M(8), Q6M(12), 0, 0, 0, 0);
        *b1 = (int8)(0, 0, 0, 0, Q6M(16), Q6M(20), Q6M(24), Q6M(28));
        #undef Q6M
    } else if (codec == 13u) {
        const int sb = b >> 3, ib = b & 7;
        global const uchar* blk = row + (ulong)sb * 176;
        uchar sc, mn; get_scale_min_k4_dev(ib, blk + 4, &sc, &mn);
        *dw0 = ld_f16_al(blk) * (float)sc; *dmin = ld_f16_al(blk + 2) * (float)mn;
        global const uchar* qh = blk + 16; global const uchar* ql = blk + 48 + (ib >> 1) * 32;
        const uint qsh = (ib & 1) ? 4u : 0u, hsh = (uint)ib;
        #define Q5M(O) (int)(((ld_u32_u16(ql+(O))>>qsh)&0x0F0F0F0Fu)|(((ld_u32_u16(qh+(O))>>hsh)&0x01010101u)<<4))
        *b0 = (int8)(Q5M(0), Q5M(4), Q5M(8), Q5M(12), Q5M(16), Q5M(20), Q5M(24), Q5M(28));
        #undef Q5M
    } else if (codec == 23u) {
        unpack_iq4xs_b32(row, b, b0, dw0);
    } else {
        *b0 = (int8)(0); *dw0 = 0.0f;
    }
}

XMX_SG kernel void moe_gu_xmx_all_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Xq, global const uchar* grid,
    global const int* tok_ids, int n_tok, global float* hidden_out)
{
    __local ActQ8_32 x_slm[16][4];
    __local int tids_slm[16];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[t0 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool valid = (r < 512 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)(valid ? r : 0) * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)(valid ? r : 0) * e.up.stride;
    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f), ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bg0, bg1, bu0, bu1; float dg0, dg1, dmg, du0, du1, dmu; int hg2, hu2;
                unpack_misc_b32(wg, e.gate.codec, b0 + bi, 2048, grid, &bg0, &dg0, &dmg, &hg2, &bg1, &dg1);
                unpack_misc_b32(wu, e.up.codec,   b0 + bi, 2048, grid, &bu0, &du0, &dmu, &hu2, &bu1, &du1);
                XMX_LOAD_A0(x_slm, bi, t_cnt0) XMX_LOAD_XS0(x_slm, bi, t_cnt0)
                ag0 += dg0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, (int8)(0))) * xd0) - dmg * xs0;
                if (hg2) ag0 += dg1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg1, (int8)(0))) * xd0);
                au0 += du0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, (int8)(0))) * xd0) - dmu * xs0;
                if (hu2) au0 += du1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu1, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(x_slm, bi, t_cnt1) XMX_LOAD_XS1(x_slm, bi, t_cnt1)
                    ag1 += dg0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg0, (int8)(0))) * xd1) - dmg * xs1;
                    if (hg2) ag1 += dg1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, (int8)(0))) * xd1);
                    au1 += du0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu0, (int8)(0))) * xd1) - dmu * xs1;
                    if (hu2) au1 += du1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        const float8 o0 = ag0 * au0 / (1.0f + exp(-ag0));
        const float8 o1 = ag1 * au1 / (1.0f + exp(-ag1));
        XMX_STORE_Y(hidden_out, t0, 512, r, t_cnt0, t_cnt1, o0, o1)
    }
}

XMX_SG kernel void moe_dn_xmx_all_sg16(
    global const Expert* expert_ptr, global const ActQ8_32* Hq, global const uchar* grid,
    global const int* tok_ids, global const float* tok_weights, int n_tok, global float* batch_out)
{
    __local ActQ8_32 h_slm[16][4];
    const int lid = (int)get_local_id(0), nsg = (int)get_local_size(0) >> XMX_SG_SHIFT, sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH + lane, t0 = (int)get_group_id(1) * 16;
    const int t_cnt = min(16, n_tok - t0), t_cnt0 = min(8, t_cnt), t_cnt1 = max(0, t_cnt - 8);
    const bool valid = (r < 2048 && t0 < n_tok);
    const Expert e = expert_ptr[0];
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)(valid ? r : 0) * e.down.stride;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) h_slm[lid >> 2][lid & 3] = Hq[(ulong)(t0 + (lid >> 2)) * 16 + (b0 + (lid & 3))];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            for (int bi = 0; bi < 4; ++bi) {
                int8 bm0, bm1; float dw0, dw1, dmin; int has2;
                unpack_misc_b32(wd, e.down.codec, b0 + bi, 512, grid, &bm0, &dw0, &dmin, &has2, &bm1, &dw1);
                XMX_LOAD_A0(h_slm, bi, t_cnt0) XMX_LOAD_XS0(h_slm, bi, t_cnt0)
                acc0 += dw0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm0, (int8)(0))) * xd0) - dmin * xs0;
                if (has2) acc0 += dw1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm1, (int8)(0))) * xd0);
                if (t_cnt1 > 0) {
                    XMX_LOAD_A1(h_slm, bi, t_cnt1) XMX_LOAD_XS1(h_slm, bi, t_cnt1)
                    acc1 += dw0 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm0, (int8)(0))) * xd1) - dmin * xs1;
                    if (has2) acc1 += dw1 * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm1, (int8)(0))) * xd1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) {
        if (0 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 0] * 2048 + r] += acc0.s0 * tok_weights[t0 + 0];
        if (1 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 1] * 2048 + r] += acc0.s1 * tok_weights[t0 + 1];
        if (2 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 2] * 2048 + r] += acc0.s2 * tok_weights[t0 + 2];
        if (3 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 3] * 2048 + r] += acc0.s3 * tok_weights[t0 + 3];
        if (4 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 4] * 2048 + r] += acc0.s4 * tok_weights[t0 + 4];
        if (5 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 5] * 2048 + r] += acc0.s5 * tok_weights[t0 + 5];
        if (6 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 6] * 2048 + r] += acc0.s6 * tok_weights[t0 + 6];
        if (7 < t_cnt0) batch_out[(ulong)tok_ids[t0 + 7] * 2048 + r] += acc0.s7 * tok_weights[t0 + 7];
        if (t_cnt1 > 0) {
            if (0 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 8] * 2048 + r] += acc1.s0 * tok_weights[t0 + 8];
            if (1 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 9] * 2048 + r] += acc1.s1 * tok_weights[t0 + 9];
            if (2 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 10] * 2048 + r] += acc1.s2 * tok_weights[t0 + 10];
            if (3 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 11] * 2048 + r] += acc1.s3 * tok_weights[t0 + 11];
            if (4 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 12] * 2048 + r] += acc1.s4 * tok_weights[t0 + 12];
            if (5 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 13] * 2048 + r] += acc1.s5 * tok_weights[t0 + 13];
            if (6 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 14] * 2048 + r] += acc1.s6 * tok_weights[t0 + 14];
            if (7 < t_cnt1) batch_out[(ulong)tok_ids[t0 + 15] * 2048 + r] += acc1.s7 * tok_weights[t0 + 15];
        }
    }
}

LINEAR_ROW(linear_q8xe2_m1_sg16, dot_q8xe2_row)

SG16 kernel void linear_q8xe2_m2_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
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
    global const int4* qsa = (global const int4*)wa;
    global const half* sca = (global const half*)(wa + (ulong)K);
    global const int4* qsb = (global const int4*)wb;
    global const half* scb = (global const half*)(wb + (ulong)K);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 16) {
        const ActQ8_32 x = use_slm ? x_slm[b] : Xq[b];
        const int4 a0 = qsa[2 * b];
        const int4 a1 = qsa[2 * b + 1];
        const float da = (float)sca[b];
        int ia = __builtin_IB_dp4a_ss(0, a0.s0, x.q[0]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s1, x.q[1]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s2, x.q[2]);
        ia = __builtin_IB_dp4a_ss(ia, a0.s3, x.q[3]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s0, x.q[4]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s1, x.q[5]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s2, x.q[6]);
        ia = __builtin_IB_dp4a_ss(ia, a1.s3, x.q[7]);
        acc0 += (float)ia * (da * x.d);
        if (second) {
            const int4 b0 = qsb[2 * b];
            const int4 b1 = qsb[2 * b + 1];
            const float db = (float)scb[b];
            int ib = __builtin_IB_dp4a_ss(0, b0.s0, x.q[0]);
            ib = __builtin_IB_dp4a_ss(ib, b0.s1, x.q[1]);
            ib = __builtin_IB_dp4a_ss(ib, b0.s2, x.q[2]);
            ib = __builtin_IB_dp4a_ss(ib, b0.s3, x.q[3]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s0, x.q[4]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s1, x.q[5]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s2, x.q[6]);
            ib = __builtin_IB_dp4a_ss(ib, b1.s3, x.q[7]);
            acc1 += (float)ib * (db * x.d);
        }
    }
    acc0 = sub_group_reduce_add(acc0);
    acc1 = sub_group_reduce_add(acc1);
    if (lane == 0) {
        Y[r] = acc0;
        if (second) Y[r + 1] = acc1;
    }
}

SG16 kernel void linear_q8xe2_splitk4_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* partial,
                                           int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    const int sp = (int)get_group_id(1);
    if (r >= N) return;
    const int nb = K >> 5;
    const int b0 = (nb * sp) >> 2, b1 = (nb * (sp + 1)) >> 2;
    global const uchar* row = W + (ulong)r * row_bytes;
    global const int4* qs = (global const int4*)row;
    global const half* sc = (global const half*)(row + (ulong)K);
    float acc = 0.0f;
    for (int b = b0 + lane; b < b1; b += 16) {
        const int4 q0 = qs[2 * b];
        const int4 q1 = qs[2 * b + 1];
        const float dw = (float)sc[b];
        global const ActQ8_32* xp = Xq + b;
        int id = __builtin_IB_dp4a_ss(0, q0.s0, xp->q[0]);
        id = __builtin_IB_dp4a_ss(id, q0.s1, xp->q[1]);
        id = __builtin_IB_dp4a_ss(id, q0.s2, xp->q[2]);
        id = __builtin_IB_dp4a_ss(id, q0.s3, xp->q[3]);
        id = __builtin_IB_dp4a_ss(id, q1.s0, xp->q[4]);
        id = __builtin_IB_dp4a_ss(id, q1.s1, xp->q[5]);
        id = __builtin_IB_dp4a_ss(id, q1.s2, xp->q[6]);
        id = __builtin_IB_dp4a_ss(id, q1.s3, xp->q[7]);
        acc += (float)id * (dw * xp->d);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) partial[(ulong)sp * N + r] = acc;
}

// High-occupancy small-M (M <= 8) Q8_0_XE2 GEMM: 1 subgroup (16 lanes) per output row,
// 8 rows per workgroup (16x more workgroups than M_tile=64 XMX!), zero SLM barriers.
SG16 kernel void gemm_q8xe2_smallm_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                        int M, int N, int K, ulong row_bytes) {
    const int nsg = (int)get_local_size(0) >> 4;
    const int sg = (int)get_local_id(0) >> 4, lane = (int)get_local_id(0) & 15;
    const int r = (int)get_group_id(0) * nsg + sg;
    if (r >= N) return;
    const int nb = K >> 5;
    global const uchar* row = W + (ulong)r * row_bytes;
    global const int4* qs = (global const int4*)row;
    global const half* sc = (global const half*)(row + (ulong)K);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = lane; b < nb; b += 16) {
        const int4 q0 = qs[2 * b];
        const int4 q1 = qs[2 * b + 1];
        const float dw = (float)sc[b];
        for (int t = 0; t < M; ++t) {
            global const ActQ8_32* xp = Xq + (ulong)t * nb + b;
            int id = __builtin_IB_dp4a_ss(0, q0.s0, xp->q[0]);
            id = __builtin_IB_dp4a_ss(id, q0.s1, xp->q[1]);
            id = __builtin_IB_dp4a_ss(id, q0.s2, xp->q[2]);
            id = __builtin_IB_dp4a_ss(id, q0.s3, xp->q[3]);
            id = __builtin_IB_dp4a_ss(id, q1.s0, xp->q[4]);
            id = __builtin_IB_dp4a_ss(id, q1.s1, xp->q[5]);
            id = __builtin_IB_dp4a_ss(id, q1.s2, xp->q[6]);
            id = __builtin_IB_dp4a_ss(id, q1.s3, xp->q[7]);
            acc[t] += (float)id * (dw * xp->d);
        }
    }
    for (int t = 0; t < M; ++t) {
        const float s = sub_group_reduce_add(acc[t]);
        if (lane == 0) Y[(ulong)t * N + r] = s;
    }
}

#define XMX_LOAD_A_BASE(SLM, BASE, BI, MCNT, AV, XDV)     XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f);     if (0 < (MCNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+0][BI].q))[lane]; XDV.s0 = SLM[(BASE)+0][BI].d; }     if (1 < (MCNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+1][BI].q))[lane]; XDV.s1 = SLM[(BASE)+1][BI].d; }     if (2 < (MCNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+2][BI].q))[lane]; XDV.s2 = SLM[(BASE)+2][BI].d; }     if (3 < (MCNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+3][BI].q))[lane]; XDV.s3 = SLM[(BASE)+3][BI].d; }     if (4 < (MCNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+4][BI].q))[lane]; XDV.s4 = SLM[(BASE)+4][BI].d; }     if (5 < (MCNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+5][BI].q))[lane]; XDV.s5 = SLM[(BASE)+5][BI].d; }     if (6 < (MCNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+6][BI].q))[lane]; XDV.s6 = SLM[(BASE)+6][BI].d; }     if (7 < (MCNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+7][BI].q))[lane]; XDV.s7 = SLM[(BASE)+7][BI].d; }

#define XMX_STORE_Y8(Y, MBASE, N, R, MCNT, ACC)     if (0 < (MCNT)) (Y)[(ulong)((MBASE) + 0) * (N) + (R)] = (ACC).s0;     if (1 < (MCNT)) (Y)[(ulong)((MBASE) + 1) * (N) + (R)] = (ACC).s1;     if (2 < (MCNT)) (Y)[(ulong)((MBASE) + 2) * (N) + (R)] = (ACC).s2;     if (3 < (MCNT)) (Y)[(ulong)((MBASE) + 3) * (N) + (R)] = (ACC).s3;     if (4 < (MCNT)) (Y)[(ulong)((MBASE) + 4) * (N) + (R)] = (ACC).s4;     if (5 < (MCNT)) (Y)[(ulong)((MBASE) + 5) * (N) + (R)] = (ACC).s5;     if (6 < (MCNT)) (Y)[(ulong)((MBASE) + 6) * (N) + (R)] = (ACC).s6;     if (7 < (MCNT)) (Y)[(ulong)((MBASE) + 7) * (N) + (R)] = (ACC).s7;

#define XMX_LOAD_A_FULL(SLM, BASE, BI, AV, XDV) \
    XMX_A_TYPE AV; float8 XDV; \
    AV.s0 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+0][BI].q))[lane]; XDV.s0 = SLM[(BASE)+0][BI].d; \
    AV.s1 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+1][BI].q))[lane]; XDV.s1 = SLM[(BASE)+1][BI].d; \
    AV.s2 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+2][BI].q))[lane]; XDV.s2 = SLM[(BASE)+2][BI].d; \
    AV.s3 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+3][BI].q))[lane]; XDV.s3 = SLM[(BASE)+3][BI].d; \
    AV.s4 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+4][BI].q))[lane]; XDV.s4 = SLM[(BASE)+4][BI].d; \
    AV.s5 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+5][BI].q))[lane]; XDV.s5 = SLM[(BASE)+5][BI].d; \
    AV.s6 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+6][BI].q))[lane]; XDV.s6 = SLM[(BASE)+6][BI].d; \
    AV.s7 = ((__local const XMX_A_ELEM*)(SLM[(BASE)+7][BI].q))[lane]; XDV.s7 = SLM[(BASE)+7][BI].d;

XMX_SG kernel void gemm_q8xe2_xmx_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                     int M, int N, int K, ulong row_bytes) {
    __local ActQ8_32 x_slm[64][4];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 64;
    const bool valid_r = (r < N);
    const int nb = K >> 5;
    const int m_cnt = min(64, M - m0);
    const bool full_m = (m_cnt == 64);
    global const uchar* row = W + (ulong)(valid_r ? r : (N - 1)) * row_bytes;
    global const int4* qs = (global const int4*)row;
    global const half* sc = (global const half*)(row + (ulong)K);
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f), acc6 = (float8)(0.0f), acc7 = (float8)(0.0f);

    if (full_m && ((nb & 3) == 0)) {
        for (int b0 = 0; b0 < nb; b0 += 4) {
            x_slm[lid >> 2][lid & 3] = Xq[(ulong)(m0 + (lid >> 2)) * nb + (b0 + (lid & 3))];
            x_slm[32 + (lid >> 2)][lid & 3] = Xq[(ulong)(m0 + 32 + (lid >> 2)) * nb + (b0 + (lid & 3))];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (r0 < N) {
                for (int bi = 0; bi < 4; ++bi) {
                    const int b = b0 + bi;
                    const int4 q0 = qs[2 * b];
                    const int4 q1 = qs[2 * b + 1];
                    const float dw = (float)sc[b];
                    const int8 bm = (int8)(q0.s0, q0.s1, q0.s2, q0.s3, q1.s0, q1.s1, q1.s2, q1.s3);
                    XMX_LOAD_A_FULL(x_slm,  0, bi, a0, xd0) acc0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))), xd0 * dw, acc0);
                    XMX_LOAD_A_FULL(x_slm,  8, bi, a1, xd1) acc1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))), xd1 * dw, acc1);
                    XMX_LOAD_A_FULL(x_slm, 16, bi, a2, xd2) acc2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bm, (int8)(0))), xd2 * dw, acc2);
                    XMX_LOAD_A_FULL(x_slm, 24, bi, a3, xd3) acc3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bm, (int8)(0))), xd3 * dw, acc3);
                    XMX_LOAD_A_FULL(x_slm, 32, bi, a4, xd4) acc4 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a4, bm, (int8)(0))), xd4 * dw, acc4);
                    XMX_LOAD_A_FULL(x_slm, 40, bi, a5, xd5) acc5 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a5, bm, (int8)(0))), xd5 * dw, acc5);
                    XMX_LOAD_A_FULL(x_slm, 48, bi, a6, xd6) acc6 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a6, bm, (int8)(0))), xd6 * dw, acc6);
                    XMX_LOAD_A_FULL(x_slm, 56, bi, a7, xd7) acc7 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a7, bm, (int8)(0))), xd7 * dw, acc7);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (valid_r) {
            XMX_STORE_Y8(Y, m0 +  0, N, r, 8, acc0)
            XMX_STORE_Y8(Y, m0 +  8, N, r, 8, acc1)
            XMX_STORE_Y8(Y, m0 + 16, N, r, 8, acc2)
            XMX_STORE_Y8(Y, m0 + 24, N, r, 8, acc3)
            XMX_STORE_Y8(Y, m0 + 32, N, r, 8, acc4)
            XMX_STORE_Y8(Y, m0 + 40, N, r, 8, acc5)
            XMX_STORE_Y8(Y, m0 + 48, N, r, 8, acc6)
            XMX_STORE_Y8(Y, m0 + 56, N, r, 8, acc7)
        }
        return;
    }

    const int m_cnt0 = min(8, m_cnt);
    const int m_cnt1 = clamp(m_cnt - 8, 0, 8);
    const int m_cnt2 = clamp(m_cnt - 16, 0, 8);
    const int m_cnt3 = clamp(m_cnt - 24, 0, 8);
    const int m_cnt4 = clamp(m_cnt - 32, 0, 8);
    const int m_cnt5 = clamp(m_cnt - 40, 0, 8);
    const int m_cnt6 = clamp(m_cnt - 48, 0, 8);
    const int m_cnt7 = clamp(m_cnt - 56, 0, 8);

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b_cnt = min(4, nb - b0);
        const int total = m_cnt * b_cnt;
        for (int idx = lid; idx < total; idx += 128) {
            const int ti = idx / b_cnt, bi = idx - ti * b_cnt;
            x_slm[ti][bi] = Xq[(ulong)(m0 + ti) * nb + (b0 + bi)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r0 < N && m0 < M) {
            for (int bi = 0; bi < b_cnt; ++bi) {
                const int b = b0 + bi;
                const int4 q0 = qs[2 * b];
                const int4 q1 = qs[2 * b + 1];
                const float dw = (float)sc[b];
                const int8 bm = (int8)(q0.s0, q0.s1, q0.s2, q0.s3, q1.s0, q1.s1, q1.s2, q1.s3);
                XMX_LOAD_A_BASE(x_slm, 0, bi, m_cnt0, a0, xd0) acc0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))), xd0 * dw, acc0);
                if (m_cnt1 > 0) { XMX_LOAD_A_BASE(x_slm,  8, bi, m_cnt1, a1, xd1) acc1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))), xd1 * dw, acc1); }
                if (m_cnt2 > 0) { XMX_LOAD_A_BASE(x_slm, 16, bi, m_cnt2, a2, xd2) acc2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bm, (int8)(0))), xd2 * dw, acc2); }
                if (m_cnt3 > 0) { XMX_LOAD_A_BASE(x_slm, 24, bi, m_cnt3, a3, xd3) acc3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bm, (int8)(0))), xd3 * dw, acc3); }
                if (m_cnt4 > 0) { XMX_LOAD_A_BASE(x_slm, 32, bi, m_cnt4, a4, xd4) acc4 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a4, bm, (int8)(0))), xd4 * dw, acc4); }
                if (m_cnt5 > 0) { XMX_LOAD_A_BASE(x_slm, 40, bi, m_cnt5, a5, xd5) acc5 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a5, bm, (int8)(0))), xd5 * dw, acc5); }
                if (m_cnt6 > 0) { XMX_LOAD_A_BASE(x_slm, 48, bi, m_cnt6, a6, xd6) acc6 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a6, bm, (int8)(0))), xd6 * dw, acc6); }
                if (m_cnt7 > 0) { XMX_LOAD_A_BASE(x_slm, 56, bi, m_cnt7, a7, xd7) acc7 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a7, bm, (int8)(0))), xd7 * dw, acc7); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid_r && m0 < M) {
        XMX_STORE_Y8(Y, m0 +  0, N, r, m_cnt0, acc0)
        if (m_cnt1 > 0) { XMX_STORE_Y8(Y, m0 +  8, N, r, m_cnt1, acc1) }
        if (m_cnt2 > 0) { XMX_STORE_Y8(Y, m0 + 16, N, r, m_cnt2, acc2) }
        if (m_cnt3 > 0) { XMX_STORE_Y8(Y, m0 + 24, N, r, m_cnt3, acc3) }
        if (m_cnt4 > 0) { XMX_STORE_Y8(Y, m0 + 32, N, r, m_cnt4, acc4) }
        if (m_cnt5 > 0) { XMX_STORE_Y8(Y, m0 + 40, N, r, m_cnt5, acc5) }
        if (m_cnt6 > 0) { XMX_STORE_Y8(Y, m0 + 48, N, r, m_cnt6, acc6) }
        if (m_cnt7 > 0) { XMX_STORE_Y8(Y, m0 + 56, N, r, m_cnt7, acc7) }
    }
}

XMX_SG kernel void gemm_q8xe2_xmx_m32_sg16(global const uchar* W, global const ActQ8_32* Xq, global float* Y,
                                         int M, int N, int K, ulong row_bytes) {
    __local ActQ8_32 x_slm[32][4];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int r0 = ((int)get_group_id(0) * nsg + sg) * XMX_SG_WIDTH;
    const int r = r0 + lane;
    const int m0 = (int)get_group_id(1) * 32;
    const bool valid_r = (r < N);
    const int nb = K >> 5;
    const int m_cnt = min(32, M - m0);
    global const uchar* row = W + (ulong)(valid_r ? r : (N - 1)) * row_bytes;
    global const int4* qs = (global const int4*)row;
    global const half* sc = (global const half*)(row + (ulong)K);
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    if (m_cnt == 32 && ((nb & 3) == 0)) {
        for (int b0 = 0; b0 < nb; b0 += 4) {
            x_slm[lid >> 2][lid & 3] = Xq[(ulong)(m0 + (lid >> 2)) * nb + (b0 + (lid & 3))];
            barrier(CLK_LOCAL_MEM_FENCE);
            if (r0 < N) {
                for (int bi = 0; bi < 4; ++bi) {
                    const int b = b0 + bi;
                    const int4 q0 = qs[2 * b];
                    const int4 q1 = qs[2 * b + 1];
                    const float dw = (float)sc[b];
                    const int8 bm = (int8)(q0.s0, q0.s1, q0.s2, q0.s3, q1.s0, q1.s1, q1.s2, q1.s3);
                    XMX_LOAD_A_FULL(x_slm,  0, bi, a0, xd0) acc0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))), xd0 * dw, acc0);
                    XMX_LOAD_A_FULL(x_slm,  8, bi, a1, xd1) acc1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))), xd1 * dw, acc1);
                    XMX_LOAD_A_FULL(x_slm, 16, bi, a2, xd2) acc2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bm, (int8)(0))), xd2 * dw, acc2);
                    XMX_LOAD_A_FULL(x_slm, 24, bi, a3, xd3) acc3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bm, (int8)(0))), xd3 * dw, acc3);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (valid_r) {
            XMX_STORE_Y8(Y, m0 +  0, N, r, 8, acc0)
            XMX_STORE_Y8(Y, m0 +  8, N, r, 8, acc1)
            XMX_STORE_Y8(Y, m0 + 16, N, r, 8, acc2)
            XMX_STORE_Y8(Y, m0 + 24, N, r, 8, acc3)
        }
        return;
    }

    const int m_cnt0 = min(8, m_cnt);
    const int m_cnt1 = clamp(m_cnt - 8, 0, 8);
    const int m_cnt2 = clamp(m_cnt - 16, 0, 8);
    const int m_cnt3 = clamp(m_cnt - 24, 0, 8);
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b_cnt = min(4, nb - b0);
        const int total = m_cnt * b_cnt;
        for (int idx = lid; idx < total; idx += 128) {
            const int ti = idx / b_cnt, bi = idx - ti * b_cnt;
            x_slm[ti][bi] = Xq[(ulong)(m0 + ti) * nb + (b0 + bi)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r0 < N && m0 < M) {
            for (int bi = 0; bi < b_cnt; ++bi) {
                const int b = b0 + bi;
                const int4 q0 = qs[2 * b];
                const int4 q1 = qs[2 * b + 1];
                const float dw = (float)sc[b];
                const int8 bm = (int8)(q0.s0, q0.s1, q0.s2, q0.s3, q1.s0, q1.s1, q1.s2, q1.s3);
                XMX_LOAD_A_BASE(x_slm, 0, bi, m_cnt0, a0, xd0) acc0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))), xd0 * dw, acc0);
                if (m_cnt1 > 0) { XMX_LOAD_A_BASE(x_slm,  8, bi, m_cnt1, a1, xd1) acc1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))), xd1 * dw, acc1); }
                if (m_cnt2 > 0) { XMX_LOAD_A_BASE(x_slm, 16, bi, m_cnt2, a2, xd2) acc2 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bm, (int8)(0))), xd2 * dw, acc2); }
                if (m_cnt3 > 0) { XMX_LOAD_A_BASE(x_slm, 24, bi, m_cnt3, a3, xd3) acc3 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bm, (int8)(0))), xd3 * dw, acc3); }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid_r && m0 < M) {
        XMX_STORE_Y8(Y, m0 +  0, N, r, m_cnt0, acc0)
        if (m_cnt1 > 0) { XMX_STORE_Y8(Y, m0 +  8, N, r, m_cnt1, acc1) }
        if (m_cnt2 > 0) { XMX_STORE_Y8(Y, m0 + 16, N, r, m_cnt2, acc2) }
        if (m_cnt3 > 0) { XMX_STORE_Y8(Y, m0 + 24, N, r, m_cnt3, acc3) }
    }
}
#undef XMX_LOAD_A_FULL

// Batched + Fused-Q8 MoE Gate+Up XMX super-kernel for native IQ3_S (zero re-quant bloat):
// Task layout (uint4): x=expert_id, y=tok_off, z=t_cnt (1..32), w=hq_off (token index into Hq).
XMX_SG kernel void moe_gu_iq3s_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const uchar* grid,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[32][4];
    __local float h_slm[32][128];
    __local uint g3s_slm[512];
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
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    g3s_slm[lid] = gt[lid];
    g3s_slm[lid + 128] = gt[lid + 128];
    g3s_slm[lid + 256] = gt[lid + 256];
    g3s_slm[lid + 384] = gt[lid + 384];
    barrier(CLK_LOCAL_MEM_FENCE);

    const Expert e = experts[tk.x];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)r * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)r * e.up.stride;

    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f);
    float8 ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    float8 ag2 = (float8)(0.0f), au2 = (float8)(0.0f);
    float8 ag3 = (float8)(0.0f), au3 = (float8)(0.0f);

    #define LD_BIQ_A(BASE, BI, CNT, AV, XDV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+0][BI].q))[lane]; XDV.s0 = x_slm[(BASE)+0][BI].d; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+1][BI].q))[lane]; XDV.s1 = x_slm[(BASE)+1][BI].d; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+2][BI].q))[lane]; XDV.s2 = x_slm[(BASE)+2][BI].d; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+3][BI].q))[lane]; XDV.s3 = x_slm[(BASE)+3][BI].d; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+4][BI].q))[lane]; XDV.s4 = x_slm[(BASE)+4][BI].d; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+5][BI].q))[lane]; XDV.s5 = x_slm[(BASE)+5][BI].d; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+6][BI].q))[lane]; XDV.s6 = x_slm[(BASE)+6][BI].d; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+7][BI].q))[lane]; XDV.s7 = x_slm[(BASE)+7][BI].d; }

    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int bi = 0; bi < 4; ++bi) {
            int8 bg, bu; float dg, du;
            unpack_iq3s_b32_slm(wg, b0 + bi, g3s_slm, &bg, &dg);
            unpack_iq3s_b32_slm(wu, b0 + bi, g3s_slm, &bu, &du);
            LD_BIQ_A(0, bi, t_cnt0, a0, xd0)
            ag0 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0);
            au0 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0);
            if (t_cnt1 > 0) {
                LD_BIQ_A(8, bi, t_cnt1, a1, xd1)
                ag1 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1);
                au1 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1);
            }
            if (t_cnt2 > 0) {
                LD_BIQ_A(16, bi, t_cnt2, a2, xd2)
                ag2 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bg, (int8)(0))) * xd2);
                au2 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bu, (int8)(0))) * xd2);
            }
            if (t_cnt3 > 0) {
                LD_BIQ_A(24, bi, t_cnt3, a3, xd3)
                ag3 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bg, (int8)(0))) * xd3);
                au3 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bu, (int8)(0))) * xd3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_BIQ_A

    #define ST_SLM8_IQ(BASE, CNT, AG, AU) { \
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
    ST_SLM8_IQ(0,  t_cnt0, ag0, au0)
    if (t_cnt1 > 0) ST_SLM8_IQ(8,  t_cnt1, ag1, au1)
    if (t_cnt2 > 0) ST_SLM8_IQ(16, t_cnt2, ag2, au2)
    if (t_cnt3 > 0) ST_SLM8_IQ(24, t_cnt3, ag3, au3)
    #undef ST_SLM8_IQ
    barrier(CLK_LOCAL_MEM_FENCE);

    const int blk_base = (int)get_group_id(0) * 4;
    const int total_blks = t_cnt * 4;
    for (int idx = sg; idx < total_blks; idx += nsg) {
        const int ti = idx >> 2;
        const int bi = idx & 3;
        quant32_from_slm_xmx(&h_slm[ti][bi * 32], Hq + (ulong)(tk.w + (uint)ti) * 16 + (ulong)(blk_base + bi), lane);
    }
}

XMX_SG kernel void moe_dn_iq3s_batch_sg16(
    global const Expert* experts,
    global const ActQ8_32* Hq,
    global const uchar* grid,
    global const int* tok_ids,
    global const float* tok_weights,
    global const uint4* tasks,
    global float* batch_out)
{
    __local ActQ8_32 h_slm[32][4];
    __local uint g3s_slm[512];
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
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    g3s_slm[lid] = gt[lid];
    g3s_slm[lid + 128] = gt[lid + 128];
    g3s_slm[lid + 256] = gt[lid + 256];
    g3s_slm[lid + 384] = gt[lid + 384];
    const Expert e = experts[tk.x];
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)r * e.down.stride;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    #define LD_BHIQ_A(BASE, BI, CNT, AV, XDV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+0][BI].q))[lane]; XDV.s0 = h_slm[(BASE)+0][BI].d; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+1][BI].q))[lane]; XDV.s1 = h_slm[(BASE)+1][BI].d; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+2][BI].q))[lane]; XDV.s2 = h_slm[(BASE)+2][BI].d; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+3][BI].q))[lane]; XDV.s3 = h_slm[(BASE)+3][BI].d; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+4][BI].q))[lane]; XDV.s4 = h_slm[(BASE)+4][BI].d; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+5][BI].q))[lane]; XDV.s5 = h_slm[(BASE)+5][BI].d; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+6][BI].q))[lane]; XDV.s6 = h_slm[(BASE)+6][BI].d; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+7][BI].q))[lane]; XDV.s7 = h_slm[(BASE)+7][BI].d; }

    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            h_slm[lid >> 2][lid & 3] = Hq[(ulong)(tk.w + (uint)(lid >> 2)) * 16 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int bi = 0; bi < 4; ++bi) {
            int8 bm; float dw;
            unpack_iq3s_b32_slm(wd, b0 + bi, g3s_slm, &bm, &dw);
            LD_BHIQ_A(0, bi, t_cnt0, a0, xd0)
            acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0);
            if (t_cnt1 > 0) {
                LD_BHIQ_A(8, bi, t_cnt1, a1, xd1)
                acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1);
            }
            if (t_cnt2 > 0) {
                LD_BHIQ_A(16, bi, t_cnt2, a2, xd2)
                acc2 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bm, (int8)(0))) * xd2);
            }
            if (t_cnt3 > 0) {
                LD_BHIQ_A(24, bi, t_cnt3, a3, xd3)
                acc3 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bm, (int8)(0))) * xd3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_BHIQ_A

    #define ATOM_IQ8(BASE, CNT, ACC) { \
        if (0 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+0] * 2048 + r), (ACC).s0 * tw_slm[(BASE)+0], memory_order_relaxed, memory_scope_device); \
        if (1 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+1] * 2048 + r), (ACC).s1 * tw_slm[(BASE)+1], memory_order_relaxed, memory_scope_device); \
        if (2 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+2] * 2048 + r), (ACC).s2 * tw_slm[(BASE)+2], memory_order_relaxed, memory_scope_device); \
        if (3 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+3] * 2048 + r), (ACC).s3 * tw_slm[(BASE)+3], memory_order_relaxed, memory_scope_device); \
        if (4 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+4] * 2048 + r), (ACC).s4 * tw_slm[(BASE)+4], memory_order_relaxed, memory_scope_device); \
        if (5 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+5] * 2048 + r), (ACC).s5 * tw_slm[(BASE)+5], memory_order_relaxed, memory_scope_device); \
        if (6 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+6] * 2048 + r), (ACC).s6 * tw_slm[(BASE)+6], memory_order_relaxed, memory_scope_device); \
        if (7 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+7] * 2048 + r), (ACC).s7 * tw_slm[(BASE)+7], memory_order_relaxed, memory_scope_device); \
    }
    ATOM_IQ8(0,  t_cnt0, acc0)
    if (t_cnt1 > 0) ATOM_IQ8(8,  t_cnt1, acc1)
    if (t_cnt2 > 0) ATOM_IQ8(16, t_cnt2, acc2)
    if (t_cnt3 > 0) ATOM_IQ8(24, t_cnt3, acc3)
    #undef ATOM_IQ8
}

// Batched + Fused-Q8 MoE Gate+Up XMX super-kernel for native IQ3_XXS:
XMX_SG kernel void moe_gu_iq3xxs_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const uchar* grid,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[32][4];
    __local float h_slm[32][128];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    __local int tids_slm[32];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int c = (sg << XMX_SG_SHIFT) | lane;
    const int r = ((int)get_group_id(0) << 7) + c;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = (int)tk.z;
    const int t_cnt0 = min(8, t_cnt);
    const int t_cnt1 = clamp(t_cnt - 8, 0, 8);
    const int t_cnt2 = clamp(t_cnt - 16, 0, 8);
    const int t_cnt3 = clamp(t_cnt - 24, 0, 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[tk.y + (uint)lid];
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    g3x_slm[lid] = gt[lid];
    g3x_slm[lid + 128] = gt[lid + 128];
    ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const Expert e = experts[tk.x];
    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)r * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)r * e.up.stride;

    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f);
    float8 ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    float8 ag2 = (float8)(0.0f), au2 = (float8)(0.0f);
    float8 ag3 = (float8)(0.0f), au3 = (float8)(0.0f);

    #define LD_BIQX_A(BASE, BI, CNT, AV, XDV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+0][BI].q))[lane]; XDV.s0 = x_slm[(BASE)+0][BI].d; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+1][BI].q))[lane]; XDV.s1 = x_slm[(BASE)+1][BI].d; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+2][BI].q))[lane]; XDV.s2 = x_slm[(BASE)+2][BI].d; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+3][BI].q))[lane]; XDV.s3 = x_slm[(BASE)+3][BI].d; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+4][BI].q))[lane]; XDV.s4 = x_slm[(BASE)+4][BI].d; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+5][BI].q))[lane]; XDV.s5 = x_slm[(BASE)+5][BI].d; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+6][BI].q))[lane]; XDV.s6 = x_slm[(BASE)+6][BI].d; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+7][BI].q))[lane]; XDV.s7 = x_slm[(BASE)+7][BI].d; }

    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int bi = 0; bi < 4; ++bi) {
            int8 bg, bu; float dg, du;
            unpack_iq3xxs_b32_slm(wg, b0 + bi, g3x_slm, ks_slm, &bg, &dg);
            unpack_iq3xxs_b32_slm(wu, b0 + bi, g3x_slm, ks_slm, &bu, &du);
            LD_BIQX_A(0, bi, t_cnt0, a0, xd0)
            ag0 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0);
            au0 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0);
            if (t_cnt1 > 0) {
                LD_BIQX_A(8, bi, t_cnt1, a1, xd1)
                ag1 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1);
                au1 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1);
            }
            if (t_cnt2 > 0) {
                LD_BIQX_A(16, bi, t_cnt2, a2, xd2)
                ag2 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bg, (int8)(0))) * xd2);
                au2 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bu, (int8)(0))) * xd2);
            }
            if (t_cnt3 > 0) {
                LD_BIQX_A(24, bi, t_cnt3, a3, xd3)
                ag3 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bg, (int8)(0))) * xd3);
                au3 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bu, (int8)(0))) * xd3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_BIQX_A

    #define ST_SLM8_IQX(BASE, CNT, AG, AU) { \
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
    ST_SLM8_IQX(0,  t_cnt0, ag0, au0)
    if (t_cnt1 > 0) ST_SLM8_IQX(8,  t_cnt1, ag1, au1)
    if (t_cnt2 > 0) ST_SLM8_IQX(16, t_cnt2, ag2, au2)
    if (t_cnt3 > 0) ST_SLM8_IQX(24, t_cnt3, ag3, au3)
    #undef ST_SLM8_IQX
    barrier(CLK_LOCAL_MEM_FENCE);

    const int blk_base = (int)get_group_id(0) * 4;
    const int total_blks = t_cnt * 4;
    for (int idx = sg; idx < total_blks; idx += nsg) {
        const int ti = idx >> 2;
        const int bi = idx & 3;
        quant32_from_slm_xmx(&h_slm[ti][bi * 32], Hq + (ulong)(tk.w + (uint)ti) * 16 + (ulong)(blk_base + bi), lane);
    }
}

XMX_SG kernel void moe_dn_iq3xxs_batch_sg16(
    global const Expert* experts,
    global const ActQ8_32* Hq,
    global const uchar* grid,
    global const int* tok_ids,
    global const float* tok_weights,
    global const uint4* tasks,
    global float* batch_out)
{
    __local ActQ8_32 h_slm[32][4];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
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
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    g3x_slm[lid] = gt[lid];
    g3x_slm[lid + 128] = gt[lid + 128];
    ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
    const Expert e = experts[tk.x];
    global const uchar* wd = (global const uchar*)e.down.address + (ulong)r * e.down.stride;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    #define LD_BHIQX_A(BASE, BI, CNT, AV, XDV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+0][BI].q))[lane]; XDV.s0 = h_slm[(BASE)+0][BI].d; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+1][BI].q))[lane]; XDV.s1 = h_slm[(BASE)+1][BI].d; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+2][BI].q))[lane]; XDV.s2 = h_slm[(BASE)+2][BI].d; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+3][BI].q))[lane]; XDV.s3 = h_slm[(BASE)+3][BI].d; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+4][BI].q))[lane]; XDV.s4 = h_slm[(BASE)+4][BI].d; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+5][BI].q))[lane]; XDV.s5 = h_slm[(BASE)+5][BI].d; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+6][BI].q))[lane]; XDV.s6 = h_slm[(BASE)+6][BI].d; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(h_slm[(BASE)+7][BI].q))[lane]; XDV.s7 = h_slm[(BASE)+7][BI].d; }

    for (int b0 = 0; b0 < 16; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            h_slm[lid >> 2][lid & 3] = Hq[(ulong)(tk.w + (uint)(lid >> 2)) * 16 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int bi = 0; bi < 4; ++bi) {
            int8 bm; float dw;
            unpack_iq3xxs_b32_slm(wd, b0 + bi, g3x_slm, ks_slm, &bm, &dw);
            LD_BHIQX_A(0, bi, t_cnt0, a0, xd0)
            acc0 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bm, (int8)(0))) * xd0);
            if (t_cnt1 > 0) {
                LD_BHIQX_A(8, bi, t_cnt1, a1, xd1)
                acc1 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bm, (int8)(0))) * xd1);
            }
            if (t_cnt2 > 0) {
                LD_BHIQX_A(16, bi, t_cnt2, a2, xd2)
                acc2 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bm, (int8)(0))) * xd2);
            }
            if (t_cnt3 > 0) {
                LD_BHIQX_A(24, bi, t_cnt3, a3, xd3)
                acc3 += dw * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bm, (int8)(0))) * xd3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_BHIQX_A

    #define ATOM_IQX8(BASE, CNT, ACC) { \
        if (0 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+0] * 2048 + r), (ACC).s0 * tw_slm[(BASE)+0], memory_order_relaxed, memory_scope_device); \
        if (1 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+1] * 2048 + r), (ACC).s1 * tw_slm[(BASE)+1], memory_order_relaxed, memory_scope_device); \
        if (2 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+2] * 2048 + r), (ACC).s2 * tw_slm[(BASE)+2], memory_order_relaxed, memory_scope_device); \
        if (3 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+3] * 2048 + r), (ACC).s3 * tw_slm[(BASE)+3], memory_order_relaxed, memory_scope_device); \
        if (4 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+4] * 2048 + r), (ACC).s4 * tw_slm[(BASE)+4], memory_order_relaxed, memory_scope_device); \
        if (5 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+5] * 2048 + r), (ACC).s5 * tw_slm[(BASE)+5], memory_order_relaxed, memory_scope_device); \
        if (6 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+6] * 2048 + r), (ACC).s6 * tw_slm[(BASE)+6], memory_order_relaxed, memory_scope_device); \
        if (7 < (CNT)) atomic_fetch_add_explicit((volatile global atomic_float*)(batch_out + (ulong)tids_slm[(BASE)+7] * 2048 + r), (ACC).s7 * tw_slm[(BASE)+7], memory_order_relaxed, memory_scope_device); \
    }
    ATOM_IQX8(0,  t_cnt0, acc0)
    if (t_cnt1 > 0) ATOM_IQX8(8,  t_cnt1, acc1)
    if (t_cnt2 > 0) ATOM_IQX8(16, t_cnt2, acc2)
    if (t_cnt3 > 0) ATOM_IQX8(24, t_cnt3, acc3)
    #undef ATOM_IQX8
}

// Unpack one 32-element Q4_0_XE2 block (hidden=2048 -> 64 blocks, 1024 B qs + 128 B half scales)
// into exact signed int8 (-8..+7) for XMX i8_i8 MAD (bit-identical to unsigned nibble - 8).
inline int q4xe2_u8_to_i8(uint w) {
    return as_int(convert_char4(as_uchar4(w)) - (char4)(8));
}

inline void unpack_q4xe2_b32_i8(
    global const uchar* w_row,
    int b,
    int8* b_out,
    float* d_out)
{
    const uint4 q = ((global const uint4*)w_row)[b];
    *d_out = (float)(((global const half*)(w_row + 1024))[b]);
    *b_out = (int8)(
        q4xe2_u8_to_i8(q.s0 & 0x0F0F0F0Fu), q4xe2_u8_to_i8(q.s1 & 0x0F0F0F0Fu),
        q4xe2_u8_to_i8(q.s2 & 0x0F0F0F0Fu), q4xe2_u8_to_i8(q.s3 & 0x0F0F0F0Fu),
        q4xe2_u8_to_i8((q.s0 >> 4) & 0x0F0F0F0Fu), q4xe2_u8_to_i8((q.s1 >> 4) & 0x0F0F0F0Fu),
        q4xe2_u8_to_i8((q.s2 >> 4) & 0x0F0F0F0Fu), q4xe2_u8_to_i8((q.s3 >> 4) & 0x0F0F0F0Fu)
    );
}

// Batched + Fused-Q8 MoE Gate+Up XMX super-kernel for mixed (gate_codec != up_codec) layers
// across Q4_0_XE2 (2), IQ3_XXS (18), and IQ3_S (21) — used on Ora-3.5bpw L25..L39.
// SLM = 24.8 KiB (fits both Xe2 B580 and ACM A770).
XMX_SG kernel void moe_gu_mixed_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const uchar* grid,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[32][4];
    __local float h_slm[32][128];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    __local int tids_slm[32];
    const int lid = (int)get_local_id(0);
    const int nsg = (int)get_local_size(0) >> XMX_SG_SHIFT;
    const int sg = lid >> XMX_SG_SHIFT, lane = lid & XMX_SG_MASK;
    const int c = (sg << XMX_SG_SHIFT) | lane;
    const int r = ((int)get_group_id(0) << 7) + c;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = (int)tk.z;
    const int t_cnt0 = min(8, t_cnt);
    const int t_cnt1 = clamp(t_cnt - 8, 0, 8);
    const int t_cnt2 = clamp(t_cnt - 16, 0, 8);
    const int t_cnt3 = clamp(t_cnt - 24, 0, 8);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[tk.y + (uint)lid];

    const Expert e = experts[tk.x];
    const uint gc = e.gate.codec;
    const uint uc = e.up.codec;
    if (gc == 21u || uc == 21u) {
        global const uint* gt3s = (global const uint*)(grid + OFF_IQ3S);
        g3s_slm[lid] = gt3s[lid];
        g3s_slm[lid + 128] = gt3s[lid + 128];
        g3s_slm[lid + 256] = gt3s[lid + 256];
        g3s_slm[lid + 384] = gt3s[lid + 384];
    }
    if (gc == 18u || uc == 18u) {
        global const uint* gt3x = (global const uint*)(grid + OFF_IQ3XXS);
        g3x_slm[lid] = gt3x[lid];
        g3x_slm[lid + 128] = gt3x[lid + 128];
        ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    global const uchar* wg = (global const uchar*)e.gate.address + (ulong)r * e.gate.stride;
    global const uchar* wu = (global const uchar*)e.up.address + (ulong)r * e.up.stride;

    float8 ag0 = (float8)(0.0f), au0 = (float8)(0.0f);
    float8 ag1 = (float8)(0.0f), au1 = (float8)(0.0f);
    float8 ag2 = (float8)(0.0f), au2 = (float8)(0.0f);
    float8 ag3 = (float8)(0.0f), au3 = (float8)(0.0f);

    #define LD_BMIX_A(BASE, BI, CNT, AV, XDV) \
        XMX_A_TYPE AV = (XMX_A_TYPE)(0); float8 XDV = (float8)(0.0f); \
        if (0 < (CNT)) { AV.s0 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+0][BI].q))[lane]; XDV.s0 = x_slm[(BASE)+0][BI].d; } \
        if (1 < (CNT)) { AV.s1 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+1][BI].q))[lane]; XDV.s1 = x_slm[(BASE)+1][BI].d; } \
        if (2 < (CNT)) { AV.s2 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+2][BI].q))[lane]; XDV.s2 = x_slm[(BASE)+2][BI].d; } \
        if (3 < (CNT)) { AV.s3 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+3][BI].q))[lane]; XDV.s3 = x_slm[(BASE)+3][BI].d; } \
        if (4 < (CNT)) { AV.s4 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+4][BI].q))[lane]; XDV.s4 = x_slm[(BASE)+4][BI].d; } \
        if (5 < (CNT)) { AV.s5 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+5][BI].q))[lane]; XDV.s5 = x_slm[(BASE)+5][BI].d; } \
        if (6 < (CNT)) { AV.s6 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+6][BI].q))[lane]; XDV.s6 = x_slm[(BASE)+6][BI].d; } \
        if (7 < (CNT)) { AV.s7 = ((__local const XMX_A_ELEM*)(x_slm[(BASE)+7][BI].q))[lane]; XDV.s7 = x_slm[(BASE)+7][BI].d; }

    for (int b0 = 0; b0 < 64; b0 += 4) {
        if (lid < (t_cnt << 2)) {
            x_slm[lid >> 2][lid & 3] = Xq[(ulong)tids_slm[lid >> 2] * 64 + (b0 + (lid & 3))];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int bi = 0; bi < 4; ++bi) {
            const int b = b0 + bi;
            int8 bg, bu; float dg, du;
            if (gc == 2u) {
                unpack_q4xe2_b32_i8(wg, b, &bg, &dg);
            } else if (gc == 21u) {
                unpack_iq3s_b32_slm(wg, b, g3s_slm, &bg, &dg);
            } else {
                unpack_iq3xxs_b32_slm(wg, b, g3x_slm, ks_slm, &bg, &dg);
            }
            if (uc == 2u) {
                unpack_q4xe2_b32_i8(wu, b, &bu, &du);
            } else if (uc == 21u) {
                unpack_iq3s_b32_slm(wu, b, g3s_slm, &bu, &du);
            } else {
                unpack_iq3xxs_b32_slm(wu, b, g3x_slm, ks_slm, &bu, &du);
            }
            LD_BMIX_A(0, bi, t_cnt0, a0, xd0)
            ag0 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bg, (int8)(0))) * xd0);
            au0 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, bu, (int8)(0))) * xd0);
            if (t_cnt1 > 0) {
                LD_BMIX_A(8, bi, t_cnt1, a1, xd1)
                ag1 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bg, (int8)(0))) * xd1);
                au1 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, bu, (int8)(0))) * xd1);
            }
            if (t_cnt2 > 0) {
                LD_BMIX_A(16, bi, t_cnt2, a2, xd2)
                ag2 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bg, (int8)(0))) * xd2);
                au2 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, bu, (int8)(0))) * xd2);
            }
            if (t_cnt3 > 0) {
                LD_BMIX_A(24, bi, t_cnt3, a3, xd3)
                ag3 += dg * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bg, (int8)(0))) * xd3);
                au3 += du * (convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, bu, (int8)(0))) * xd3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LD_BMIX_A

    #define ST_SLM8_MIX(BASE, CNT, AG, AU) { \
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
    ST_SLM8_MIX(0,  t_cnt0, ag0, au0)
    if (t_cnt1 > 0) ST_SLM8_MIX(8,  t_cnt1, ag1, au1)
    if (t_cnt2 > 0) ST_SLM8_MIX(16, t_cnt2, ag2, au2)
    if (t_cnt3 > 0) ST_SLM8_MIX(24, t_cnt3, ag3, au3)
    #undef ST_SLM8_MIX
    barrier(CLK_LOCAL_MEM_FENCE);

    const int blk_base = (int)get_group_id(0) * 4;
    const int total_blks = t_cnt * 4;
    for (int idx = sg; idx < total_blks; idx += nsg) {
        const int ti = idx >> 2;
        const int bi = idx & 3;
        quant32_from_slm_xmx(&h_slm[ti][bi * 32], Hq + (ulong)(tk.w + (uint)ti) * 16 + (ulong)(blk_base + bi), lane);
    }
}

// 100%-Coalesced SG16 DP4A Batched + Fused-Q8 MoE Gate+Up & Down kernels for speculative verify (t_cnt <= 8):
// Grid: GU (16, n_tiles, local=256), DN (64, n_tiles, local=256). 2 rows/subgroup = 32 rows/WG.
SG16 kernel void moe_gu_iq3s_m8_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const uchar* grid,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[256];
    __local float h_slm[4][32];
    __local uint g3s_slm[512];
    __local int tids_slm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int blk = (int)get_group_id(0);
    const int r0 = blk * 32 + sg;
    const int r1 = r0 + 16;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = min(8, (int)tk.z);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[tk.y + (uint)lid];
    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    g3s_slm[lid] = gt[lid];
    g3s_slm[lid + 256] = gt[lid + 256];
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
        const float4 g0 = is_q8 ? dot_q8xe2_m4_slm(wg0, x_slm, 64, 64, tc, lane) : dot_iq3s_m4_slm(wg0, x_slm, 64, g3s_slm, 8, tc, lane);
        const float4 u0 = is_q8 ? dot_q8xe2_m4_slm(wu0, x_slm, 64, 64, tc, lane) : dot_iq3s_m4_slm(wu0, x_slm, 64, g3s_slm, 8, tc, lane);
        const float4 g1 = is_q8 ? dot_q8xe2_m4_slm(wg1, x_slm, 64, 64, tc, lane) : dot_iq3s_m4_slm(wg1, x_slm, 64, g3s_slm, 8, tc, lane);
        const float4 u1 = is_q8 ? dot_q8xe2_m4_slm(wu1, x_slm, 64, 64, tc, lane) : dot_iq3s_m4_slm(wu1, x_slm, 64, g3s_slm, 8, tc, lane);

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

SG16 kernel void moe_gu_iq3xxs_m8_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const uchar* grid,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[256];
    __local float h_slm[4][32];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    __local int tids_slm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int blk = (int)get_group_id(0);
    const int r0 = blk * 32 + sg;
    const int r1 = r0 + 16;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = min(8, (int)tk.z);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[tk.y + (uint)lid];
    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    g3x_slm[lid] = gt[lid];
    if (lid < 128) ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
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
        const float4 g0 = is_q8 ? dot_q8xe2_m4_slm(wg0, x_slm, 64, 64, tc, lane) : dot_iq3xxs_m4_slm(wg0, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);
        const float4 u0 = is_q8 ? dot_q8xe2_m4_slm(wu0, x_slm, 64, 64, tc, lane) : dot_iq3xxs_m4_slm(wu0, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);
        const float4 g1 = is_q8 ? dot_q8xe2_m4_slm(wg1, x_slm, 64, 64, tc, lane) : dot_iq3xxs_m4_slm(wg1, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);
        const float4 u1 = is_q8 ? dot_q8xe2_m4_slm(wu1, x_slm, 64, 64, tc, lane) : dot_iq3xxs_m4_slm(wu1, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);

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

SG16 kernel void moe_gu_mixed_m8_batch_q8_sg16(
    global const Expert* experts,
    global const ActQ8_32* Xq,
    global const uchar* grid,
    global const int* tok_ids,
    global const uint4* tasks,
    global ActQ8_32* Hq)
{
    __local ActQ8_32 x_slm[256];
    __local float h_slm[4][32];
    __local uint g3s_slm[512];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    __local int tids_slm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int blk = (int)get_group_id(0);
    const int r0 = blk * 32 + sg;
    const int r1 = r0 + 16;
    const uint4 tk = tasks[get_group_id(1)];
    const int t_cnt = min(8, (int)tk.z);
    if (lid < t_cnt) tids_slm[lid] = tok_ids[tk.y + (uint)lid];
    const Expert e = experts[tk.x];
    const uint gc = e.gate.codec;
    const uint uc = e.up.codec;
    if (gc == 21u || uc == 21u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
        g3s_slm[lid] = gt[lid];
        g3s_slm[lid + 256] = gt[lid + 256];
    }
    if (gc == 18u || uc == 18u) {
        global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
        g3x_slm[lid] = gt[lid];
        if (lid < 128) ks_slm[lid] = (grid + OFF_KSIGNS)[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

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

        float4 g0, g1, u0, u1;
        if (gc == 9u) {
            g0 = dot_q8xe2_m4_slm(wg0, x_slm, 64, 64, tc, lane);
            g1 = dot_q8xe2_m4_slm(wg1, x_slm, 64, 64, tc, lane);
        } else if (gc == 2u) {
            g0 = dot_q4xe2_m4_slm(wg0, x_slm, 64, 64, tc, lane);
            g1 = dot_q4xe2_m4_slm(wg1, x_slm, 64, 64, tc, lane);
        } else if (gc == 21u) {
            g0 = dot_iq3s_m4_slm(wg0, x_slm, 64, g3s_slm, 8, tc, lane);
            g1 = dot_iq3s_m4_slm(wg1, x_slm, 64, g3s_slm, 8, tc, lane);
        } else {
            g0 = dot_iq3xxs_m4_slm(wg0, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);
            g1 = dot_iq3xxs_m4_slm(wg1, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);
        }
        if (uc == 9u) {
            u0 = dot_q8xe2_m4_slm(wu0, x_slm, 64, 64, tc, lane);
            u1 = dot_q8xe2_m4_slm(wu1, x_slm, 64, 64, tc, lane);
        } else if (uc == 2u) {
            u0 = dot_q4xe2_m4_slm(wu0, x_slm, 64, 64, tc, lane);
            u1 = dot_q4xe2_m4_slm(wu1, x_slm, 64, 64, tc, lane);
        } else if (uc == 21u) {
            u0 = dot_iq3s_m4_slm(wu0, x_slm, 64, g3s_slm, 8, tc, lane);
            u1 = dot_iq3s_m4_slm(wu1, x_slm, 64, g3s_slm, 8, tc, lane);
        } else {
            u0 = dot_iq3xxs_m4_slm(wu0, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);
            u1 = dot_iq3xxs_m4_slm(wu1, x_slm, 64, g3x_slm, ks_slm, 8, tc, lane);
        }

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

SG16 kernel void moe_dn_iq3s_m8_batch_sg16(
    global const Expert* experts,
    global const ActQ8_32* Hq,
    global const uchar* grid,
    global const int* tok_ids,
    global const float* tok_weights,
    global const uint4* tasks,
    uint n_tiles,
    uint m_tok,
    global float* batch_out)
{
    __local ActQ8_32 h_slm[64];
    __local uint g3s_slm[512];
    __local int tids_slm[8];
    __local float tw_slm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int r0 = (int)get_group_id(0) * 32 + sg;
    const int r1 = r0 + 16;

    global const uint* gt = (global const uint*)(grid + OFF_IQ3S);
    g3s_slm[lid] = gt[lid];
    g3s_slm[lid + 256] = gt[lid + 256];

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
            const float4 y0 = is_q8 ? dot_q8xe2_m4_slm(wd0, h_slm, 16, 16, tc, lane) : dot_iq3s_m4_slm(wd0, h_slm, 16, g3s_slm, 2, tc, lane);
            const float4 y1 = is_q8 ? dot_q8xe2_m4_slm(wd1, h_slm, 16, 16, tc, lane) : dot_iq3s_m4_slm(wd1, h_slm, 16, g3s_slm, 2, tc, lane);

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

SG16 kernel void moe_dn_iq3xxs_m8_batch_sg16(
    global const Expert* experts,
    global const ActQ8_32* Hq,
    global const uchar* grid,
    global const int* tok_ids,
    global const float* tok_weights,
    global const uint4* tasks,
    uint n_tiles,
    uint m_tok,
    global float* batch_out)
{
    __local ActQ8_32 h_slm[64];
    __local uint g3x_slm[256];
    __local uchar ks_slm[128];
    __local int tids_slm[8];
    __local float tw_slm[8];
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const int r0 = (int)get_group_id(0) * 32 + sg;
    const int r1 = r0 + 16;

    global const uint* gt = (global const uint*)(grid + OFF_IQ3XXS);
    g3x_slm[lid] = gt[lid];
    if (lid < 128) ks_slm[lid] = (grid + OFF_KSIGNS)[lid];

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
            const float4 y0 = is_q8 ? dot_q8xe2_m4_slm(wd0, h_slm, 16, 16, tc, lane) : dot_iq3xxs_m4_slm(wd0, h_slm, 16, g3x_slm, ks_slm, 2, tc, lane);
            const float4 y1 = is_q8 ? dot_q8xe2_m4_slm(wd1, h_slm, 16, 16, tc, lane) : dot_iq3xxs_m4_slm(wd1, h_slm, 16, g3x_slm, ks_slm, 2, tc, lane);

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
