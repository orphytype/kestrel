const std = @import("std");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const ops = @import("ops.zig");
const pack = @import("pack.zig");
const quant = @import("quant_cpu.zig");

pub const MissExpert = struct {
    slot_bytes: []const u8,
    layout: pack.ExpertLayout,
    scale: f32,
};

pub const PrefillMiss = struct {
    slot_bytes: []const u8,
    layout: pack.ExpertLayout,
    tok_ids: []const i32,
    tok_w: []const f32,
};

const max_workers: usize = 15;

pub const Pool = struct {
    threads: [max_workers]std.Thread = undefined,
    n_workers: usize = 5,
    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    done: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    phase: u32 = 0,

    misses: [g.routed]MissExpert = undefined,
    n_miss: usize = 0,
    xq: [g.hidden / 32]quant.ActQ8_32Cpu = undefined,
    hq: [g.routed][g.feed_forward / 32]quant.ActQ8_32Cpu = undefined,
    hidden: [g.routed][g.feed_forward]f32 = undefined,
    out: [g.hidden]f32 = undefined,

    pf_misses: []const PrefillMiss = &.{},
    pf_xq: []const quant.ActQ8_32Cpu = &.{},
    pf_out: []f32 = &.{},
    pf_m: usize = 0,
    pf_thread_out: [][g.prefill_chunk * g.hidden]f32 = &.{},

    verify_hq: [][8 * (g.feed_forward / 32)]quant.ActQ8_32Cpu = &.{},
    verify_next_task: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    verify_chunks_per_exp: usize = 2,
    verify_out: []f32 = &.{},

    cp_srcs: [16][*]const u8 = undefined,
    cp_dst: [*]u8 = undefined,
    cp_stride: usize = 0,
    cp_count: usize = 0,
    sc_x: [*]f32 = undefined,
    sc_upd: [*]const f32 = undefined,
    sc_inj: [*]const f32 = undefined,
    sc_m: usize = 0,
    sc_x_bf16: [*]u16 = undefined,

    pub fn init(alloc: std.mem.Allocator) !*Pool {
        const self = try alloc.create(Pool);
        errdefer alloc.destroy(self);
        self.* = .{};
        const logical = std.Thread.getCpuCount() catch 12;

        const phys = if (logical >= 4) @max(@as(usize, 2), logical / 2) else @max(@as(usize, 1), logical);
        const total = @min(max_workers + 1, phys);
        self.n_workers = if (total > 1) total - 1 else 0;
        self.pf_thread_out = try alloc.alloc([g.prefill_chunk * g.hidden]f32, self.n_workers + 1);
        errdefer alloc.free(self.pf_thread_out);
        self.verify_hq = try alloc.alloc([8 * (g.feed_forward / 32)]quant.ActQ8_32Cpu, 64);
        errdefer alloc.free(self.verify_hq);
        for (0..self.n_workers) |i| {
            self.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ self, i + 1 });
        }
        return self;
    }

    pub fn deinit(self: *Pool, alloc: std.mem.Allocator) void {
        self.stop.store(1, .release);
        _ = self.gen.fetchAdd(1, .acq_rel);
        for (self.threads[0..self.n_workers]) |*t| t.join();
        if (self.pf_thread_out.len > 0) alloc.free(self.pf_thread_out);
        if (self.verify_hq.len > 0) alloc.free(self.verify_hq);
        alloc.destroy(self);
    }

    fn runSlice(self: *Pool, tid: usize) void {
        const total_threads = self.n_workers + 1;
        if (self.phase == 0) {

            const n_blk = g.feed_forward / 32;
            const base_blk = n_blk / total_threads;
            const rem_blk = n_blk % total_threads;
            const b0 = tid * base_blk + @min(tid, rem_blk);
            const b1 = b0 + base_blk + @as(usize, if (tid < rem_blk) 1 else 0);
            const r0 = b0 * 32;
            const r1 = b1 * 32;
            if (r0 >= r1) return;
            for (0..self.n_miss) |mi| {
                const me = self.misses[mi];
                const gate_raw = me.layout.matrix(me.slot_bytes, 0);
                const up_raw = me.layout.matrix(me.slot_bytes, 1);
                const g_rb: usize = @intCast(me.layout.codec[0].rowBytes(g.hidden));
                const u_rb: usize = @intCast(me.layout.codec[1].rowBytes(g.hidden));
                const c0 = me.layout.codec[0];
                const c1 = me.layout.codec[1];
                const c0_fast = (c0 == .q4_xe2 or c0 == .iq3_s or c0 == .iq3_xxs);
                const c1_fast = (c1 == .q4_xe2 or c1 == .iq3_s or c1 == .iq3_xxs);
                if (c0_fast and c1_fast) {
                    var gbuf: [g.feed_forward]f32 = undefined;
                    var r = r0;
                    while (r + 3 < r1) : (r += 4) {
                        const gv4 = switch (c0) {
                            .q4_xe2 => quant.dot4RowsQ4Xe2Avx2(gate_raw[r * g_rb ..][0..g_rb], gate_raw[(r + 1) * g_rb ..][0..g_rb], gate_raw[(r + 2) * g_rb ..][0..g_rb], gate_raw[(r + 3) * g_rb ..][0..g_rb], &self.xq, g.hidden / 32),
                            .iq3_s => quant.dot4RowsIq3sAvx2(gate_raw[r * g_rb ..][0..g_rb], gate_raw[(r + 1) * g_rb ..][0..g_rb], gate_raw[(r + 2) * g_rb ..][0..g_rb], gate_raw[(r + 3) * g_rb ..][0..g_rb], &self.xq, g.hidden / 32),
                            .iq3_xxs => quant.dot4RowsIq3xxsAvx2(gate_raw[r * g_rb ..][0..g_rb], gate_raw[(r + 1) * g_rb ..][0..g_rb], gate_raw[(r + 2) * g_rb ..][0..g_rb], gate_raw[(r + 3) * g_rb ..][0..g_rb], &self.xq, g.hidden / 32),
                            else => unreachable,
                        };
                        gbuf[r - r0] = ops.silu(gv4[0]);
                        gbuf[r + 1 - r0] = ops.silu(gv4[1]);
                        gbuf[r + 2 - r0] = ops.silu(gv4[2]);
                        gbuf[r + 3 - r0] = ops.silu(gv4[3]);
                    }
                    while (r < r1) : (r += 1) {
                        var gv: [12]f32 = undefined;
                        quant.dotRowQ8BatchAvx2(c0, gate_raw[r * g_rb ..][0..g_rb], &self.xq, g.hidden / 32, 1, &gv);
                        gbuf[r - r0] = ops.silu(gv[0]);
                    }
                    r = r0;
                    while (r + 3 < r1) : (r += 4) {
                        const uv4 = switch (c1) {
                            .q4_xe2 => quant.dot4RowsQ4Xe2Avx2(up_raw[r * u_rb ..][0..u_rb], up_raw[(r + 1) * u_rb ..][0..u_rb], up_raw[(r + 2) * u_rb ..][0..u_rb], up_raw[(r + 3) * u_rb ..][0..u_rb], &self.xq, g.hidden / 32),
                            .iq3_s => quant.dot4RowsIq3sAvx2(up_raw[r * u_rb ..][0..u_rb], up_raw[(r + 1) * u_rb ..][0..u_rb], up_raw[(r + 2) * u_rb ..][0..u_rb], up_raw[(r + 3) * u_rb ..][0..u_rb], &self.xq, g.hidden / 32),
                            .iq3_xxs => quant.dot4RowsIq3xxsAvx2(up_raw[r * u_rb ..][0..u_rb], up_raw[(r + 1) * u_rb ..][0..u_rb], up_raw[(r + 2) * u_rb ..][0..u_rb], up_raw[(r + 3) * u_rb ..][0..u_rb], &self.xq, g.hidden / 32),
                            else => unreachable,
                        };
                        self.hidden[mi][r] = gbuf[r - r0] * uv4[0];
                        self.hidden[mi][r + 1] = gbuf[r + 1 - r0] * uv4[1];
                        self.hidden[mi][r + 2] = gbuf[r + 2 - r0] * uv4[2];
                        self.hidden[mi][r + 3] = gbuf[r + 3 - r0] * uv4[3];
                    }
                    while (r < r1) : (r += 1) {
                        var uv: [12]f32 = undefined;
                        quant.dotRowQ8BatchAvx2(c1, up_raw[r * u_rb ..][0..u_rb], &self.xq, g.hidden / 32, 1, &uv);
                        self.hidden[mi][r] = gbuf[r - r0] * uv[0];
                    }
                } else {
                    var gv: [12]f32 = undefined;
                    var uv: [12]f32 = undefined;
                    for (r0..r1) |r| {
                        quant.dotRowQ8BatchAvx2(c0, gate_raw[r * g_rb ..][0..g_rb], &self.xq, g.hidden / 32, 1, &gv);
                        quant.dotRowQ8BatchAvx2(c1, up_raw[r * u_rb ..][0..u_rb], &self.xq, g.hidden / 32, 1, &uv);
                        self.hidden[mi][r] = ops.silu(gv[0]) * uv[0];
                    }
                }
                quant.quantizeX_Q8_32_cpu(self.hidden[mi][r0..r1], self.hq[mi][b0..b1]);
            }
        } else if (self.phase == 1) {
            const rows_per = (g.hidden + total_threads - 1) / total_threads;
            const r0 = tid * rows_per;
            const r1 = @min(g.hidden, r0 + rows_per);
            if (r0 >= r1) return;

            @memset(self.out[r0..r1], 0.0);
            var dv: [12]f32 = undefined;
            for (0..self.n_miss) |mi| {
                const me = self.misses[mi];
                const dn_raw = me.layout.matrix(me.slot_bytes, 2);
                const d_rb: usize = @intCast(me.layout.codec[2].rowBytes(g.feed_forward));
                const sc = me.scale;
                const c2 = me.layout.codec[2];
                if (c2 == .q4_xe2 or c2 == .iq3_s or c2 == .iq3_xxs) {
                    var r = r0;
                    while (r + 3 < r1) : (r += 4) {
                        const dv4 = switch (c2) {
                            .q4_xe2 => quant.dot4RowsQ4Xe2Avx2(dn_raw[r * d_rb ..][0..d_rb], dn_raw[(r + 1) * d_rb ..][0..d_rb], dn_raw[(r + 2) * d_rb ..][0..d_rb], dn_raw[(r + 3) * d_rb ..][0..d_rb], &self.hq[mi], g.feed_forward / 32),
                            .iq3_s => quant.dot4RowsIq3sAvx2(dn_raw[r * d_rb ..][0..d_rb], dn_raw[(r + 1) * d_rb ..][0..d_rb], dn_raw[(r + 2) * d_rb ..][0..d_rb], dn_raw[(r + 3) * d_rb ..][0..d_rb], &self.hq[mi], g.feed_forward / 32),
                            .iq3_xxs => quant.dot4RowsIq3xxsAvx2(dn_raw[r * d_rb ..][0..d_rb], dn_raw[(r + 1) * d_rb ..][0..d_rb], dn_raw[(r + 2) * d_rb ..][0..d_rb], dn_raw[(r + 3) * d_rb ..][0..d_rb], &self.hq[mi], g.feed_forward / 32),
                            else => unreachable,
                        };
                        self.out[r] += dv4[0] * sc;
                        self.out[r + 1] += dv4[1] * sc;
                        self.out[r + 2] += dv4[2] * sc;
                        self.out[r + 3] += dv4[3] * sc;
                    }
                    while (r < r1) : (r += 1) {
                        quant.dotRowQ8BatchAvx2(c2, dn_raw[r * d_rb ..][0..d_rb], &self.hq[mi], g.feed_forward / 32, 1, &dv);
                        self.out[r] += dv[0] * sc;
                    }
                } else {
                    for (r0..r1) |r| {
                        quant.dotRowQ8BatchAvx2(c2, dn_raw[r * d_rb ..][0..d_rb], &self.hq[mi], g.feed_forward / 32, 1, &dv);
                        self.out[r] += dv[0] * sc;
                    }
                }
            }
        } else if (self.phase == 3) {

            const total_bytes = self.cp_count * self.cp_stride;
            const chunk = (total_bytes + total_threads - 1) / total_threads;
            const b0 = tid * chunk;
            const b1 = @min(total_bytes, b0 + chunk);
            var pos = b0;
            while (pos < b1) {
                const idx = pos / self.cp_stride;
                const off = pos % self.cp_stride;
                const len = @min(b1 - pos, self.cp_stride - off);
                @memcpy((self.cp_dst + pos)[0..len], (self.cp_srcs[idx] + off)[0..len]);
                pos += len;
            }
        } else if (self.phase == 4) {

            const per = (self.sc_m + total_threads - 1) / total_threads;
            const t0 = tid * per;
            const t1 = @min(self.sc_m, t0 + per);
            const Vec = @Vector(8, f32);
            for (t0..t1) |ti| {
                const u_row = self.sc_upd + ti * g.hidden;
                const x_row = self.sc_x + ti * g.residual;
                const inj = self.sc_inj + ti * g.streams;
                for (0..g.streams) |s| {
                    const sc: Vec = @splat(2.0 / (1.0 + @exp(-inj[s])));
                    const xs = x_row + s * g.hidden;
                    var d: usize = 0;
                    while (d < g.hidden) : (d += 8) {
                        const xv: Vec = xs[d..][0..8].*;
                        const uv: Vec = u_row[d..][0..8].*;
                        xs[d..][0..8].* = @mulAdd(Vec, sc, uv, xv);
                    }
                }
            }
        } else if (self.phase == 5) {

            const per = (self.sc_m + total_threads - 1) / total_threads;
            const t0 = tid * per;
            const t1 = @min(self.sc_m, t0 + per);
            const VecF = @Vector(8, f32);
            const VecU32 = @Vector(8, u32);
            const VecU16 = @Vector(8, u16);
            const sh16: @Vector(8, u5) = @splat(16);
            const bias: VecU32 = @splat(0x7FFF);
            const ones: VecU32 = @splat(1);
            for (t0..t1) |ti| {
                const u_row = self.sc_upd + ti * g.hidden;
                const x_row = self.sc_x_bf16 + ti * g.residual;
                const inj = self.sc_inj + ti * g.streams;
                for (0..g.streams) |s| {
                    const sc: VecF = @splat(2.0 / (1.0 + @exp(-inj[s])));
                    const xs = x_row + s * g.hidden;
                    var d: usize = 0;
                    while (d < g.hidden) : (d += 8) {
                        const raw16: VecU16 = xs[d..][0..8].*;
                        const bits32: VecU32 = @as(VecU32, raw16) << sh16;
                        const xv: VecF = @bitCast(bits32);
                        const uv: VecF = u_row[d..][0..8].*;
                        const res: VecF = @mulAdd(VecF, sc, uv, xv);
                        const rb: VecU32 = @bitCast(res);
                        const rounded = rb +% bias +% ((rb >> sh16) & ones);
                        const out16: VecU16 = @truncate(rounded >> sh16);
                        xs[d..][0..8].* = out16;
                    }
                }
            }
        } else if (self.phase == 6) {
            // Balanced 4-row AVX2+F16C Gate+Up+SiLU+Quant for speculative verify (m <= 8)
            const nb_h = g.hidden / 32;
            const nb_f = g.feed_forward / 32;
            const cpe = self.verify_chunks_per_exp;
            const total_tasks = self.pf_misses.len * cpe;
            const blk_per_chunk = nb_f / cpe;
            var local_xq: [8 * (g.hidden / 32)]quant.ActQ8_32Cpu = undefined;
            var h_chunk: [8][g.feed_forward]f32 = undefined;
            var gv4: [4][8]f32 = undefined;
            var uv4: [4][8]f32 = undefined;
            var gv: [12]f32 = undefined;
            var uv: [12]f32 = undefined;

            while (true) {
                const task = self.verify_next_task.fetchAdd(1, .monotonic);
                if (task >= total_tasks) break;
                const mi = task / cpe;
                const ci = task % cpe;
                const pm = self.pf_misses[mi];
                const nt = pm.tok_ids.len;
                const b0 = ci * blk_per_chunk;
                const b1 = if (ci + 1 == cpe) nb_f else b0 + blk_per_chunk;
                const r0 = b0 * 32;
                const r1 = b1 * 32;

                for (0..nt) |ti| {
                    const tok: usize = @intCast(pm.tok_ids[ti]);
                    @memcpy(local_xq[ti * nb_h ..][0..nb_h], self.pf_xq[tok * nb_h ..][0..nb_h]);
                }
                const gate_raw = pm.layout.matrix(pm.slot_bytes, 0);
                const up_raw = pm.layout.matrix(pm.slot_bytes, 1);
                const g_rb: usize = @intCast(pm.layout.codec[0].rowBytes(g.hidden));
                const u_rb: usize = @intCast(pm.layout.codec[1].rowBytes(g.hidden));

                const c0 = pm.layout.codec[0];
                const c1 = pm.layout.codec[1];
                const c0_fast = (c0 == .q4_xe2 or c0 == .iq3_s or c0 == .iq3_xxs);
                const c1_fast = (c1 == .q4_xe2 or c1 == .iq3_s or c1 == .iq3_xxs);
                if (c0_fast and c1_fast) {
                    var r = r0;
                    while (r + 3 < r1) : (r += 4) {
                        switch (c0) {
                            .q4_xe2 => quant.dot4RowsQ4Xe2BatchAvx2(gate_raw[r * g_rb ..][0..g_rb], gate_raw[(r + 1) * g_rb ..][0..g_rb], gate_raw[(r + 2) * g_rb ..][0..g_rb], gate_raw[(r + 3) * g_rb ..][0..g_rb], &local_xq, nb_h, nt, &gv4),
                            .iq3_s => quant.dot4RowsIq3sBatchAvx2(gate_raw[r * g_rb ..][0..g_rb], gate_raw[(r + 1) * g_rb ..][0..g_rb], gate_raw[(r + 2) * g_rb ..][0..g_rb], gate_raw[(r + 3) * g_rb ..][0..g_rb], &local_xq, nb_h, nt, &gv4),
                            .iq3_xxs => quant.dot4RowsIq3xxsBatchAvx2(gate_raw[r * g_rb ..][0..g_rb], gate_raw[(r + 1) * g_rb ..][0..g_rb], gate_raw[(r + 2) * g_rb ..][0..g_rb], gate_raw[(r + 3) * g_rb ..][0..g_rb], &local_xq, nb_h, nt, &gv4),
                            else => unreachable,
                        }
                        switch (c1) {
                            .q4_xe2 => quant.dot4RowsQ4Xe2BatchAvx2(up_raw[r * u_rb ..][0..u_rb], up_raw[(r + 1) * u_rb ..][0..u_rb], up_raw[(r + 2) * u_rb ..][0..u_rb], up_raw[(r + 3) * u_rb ..][0..u_rb], &local_xq, nb_h, nt, &uv4),
                            .iq3_s => quant.dot4RowsIq3sBatchAvx2(up_raw[r * u_rb ..][0..u_rb], up_raw[(r + 1) * u_rb ..][0..u_rb], up_raw[(r + 2) * u_rb ..][0..u_rb], up_raw[(r + 3) * u_rb ..][0..u_rb], &local_xq, nb_h, nt, &uv4),
                            .iq3_xxs => quant.dot4RowsIq3xxsBatchAvx2(up_raw[r * u_rb ..][0..u_rb], up_raw[(r + 1) * u_rb ..][0..u_rb], up_raw[(r + 2) * u_rb ..][0..u_rb], up_raw[(r + 3) * u_rb ..][0..u_rb], &local_xq, nb_h, nt, &uv4),
                            else => unreachable,
                        }
                        for (0..nt) |ti| {
                            h_chunk[ti][r + 0] = ops.silu(gv4[0][ti]) * uv4[0][ti];
                            h_chunk[ti][r + 1] = ops.silu(gv4[1][ti]) * uv4[1][ti];
                            h_chunk[ti][r + 2] = ops.silu(gv4[2][ti]) * uv4[2][ti];
                            h_chunk[ti][r + 3] = ops.silu(gv4[3][ti]) * uv4[3][ti];
                        }
                    }
                    while (r < r1) : (r += 1) {
                        quant.dotRowQ8BatchAvx2(c0, gate_raw[r * g_rb ..][0..g_rb], &local_xq, nb_h, nt, &gv);
                        quant.dotRowQ8BatchAvx2(c1, up_raw[r * u_rb ..][0..u_rb], &local_xq, nb_h, nt, &uv);
                        for (0..nt) |ti| h_chunk[ti][r] = ops.silu(gv[ti]) * uv[ti];
                    }
                } else {
                    for (r0..r1) |r| {
                        quant.dotRowQ8BatchAvx2(c0, gate_raw[r * g_rb ..][0..g_rb], &local_xq, nb_h, nt, &gv);
                        quant.dotRowQ8BatchAvx2(c1, up_raw[r * u_rb ..][0..u_rb], &local_xq, nb_h, nt, &uv);
                        for (0..nt) |ti| h_chunk[ti][r] = ops.silu(gv[ti]) * uv[ti];
                    }
                }
                for (0..nt) |ti| {
                    quant.quantizeX_Q8_32_cpu(h_chunk[ti][r0..r1], self.verify_hq[mi][ti * nb_f + b0 ..][0 .. b1 - b0]);
                }
            }
        } else if (self.phase == 7) {
            // Disjoint output-row 4-row AVX2+F16C Down projection directly into verify_out (0 reduction copy!)
            const nb_f = g.feed_forward / 32;
            const rows_per = ((g.hidden / 4) + total_threads - 1) / total_threads * 4;
            const r0 = @min(g.hidden, tid * rows_per);
            const r1 = @min(g.hidden, r0 + rows_per);
            if (r0 >= r1) return;

            for (0..self.pf_m) |tok| {
                @memset(self.verify_out[tok * g.hidden + r0 .. tok * g.hidden + r1], 0.0);
            }
            var dv4: [4][8]f32 = undefined;
            var dv: [12]f32 = undefined;
            for (0..self.pf_misses.len) |mi| {
                const pm = self.pf_misses[mi];
                const nt = pm.tok_ids.len;
                const dn_raw = pm.layout.matrix(pm.slot_bytes, 2);
                const d_rb: usize = @intCast(pm.layout.codec[2].rowBytes(g.feed_forward));
                const hq_slice = self.verify_hq[mi][0 .. nt * nb_f];
                const c2 = pm.layout.codec[2];
                if (c2 == .q4_xe2 or c2 == .iq3_s or c2 == .iq3_xxs) {
                    var r = r0;
                    while (r + 3 < r1) : (r += 4) {
                        switch (c2) {
                            .q4_xe2 => quant.dot4RowsQ4Xe2BatchAvx2(dn_raw[r * d_rb ..][0..d_rb], dn_raw[(r + 1) * d_rb ..][0..d_rb], dn_raw[(r + 2) * d_rb ..][0..d_rb], dn_raw[(r + 3) * d_rb ..][0..d_rb], hq_slice, nb_f, nt, &dv4),
                            .iq3_s => quant.dot4RowsIq3sBatchAvx2(dn_raw[r * d_rb ..][0..d_rb], dn_raw[(r + 1) * d_rb ..][0..d_rb], dn_raw[(r + 2) * d_rb ..][0..d_rb], dn_raw[(r + 3) * d_rb ..][0..d_rb], hq_slice, nb_f, nt, &dv4),
                            .iq3_xxs => quant.dot4RowsIq3xxsBatchAvx2(dn_raw[r * d_rb ..][0..d_rb], dn_raw[(r + 1) * d_rb ..][0..d_rb], dn_raw[(r + 2) * d_rb ..][0..d_rb], dn_raw[(r + 3) * d_rb ..][0..d_rb], hq_slice, nb_f, nt, &dv4),
                            else => unreachable,
                        }
                        for (0..nt) |ti| {
                            const tok: usize = @intCast(pm.tok_ids[ti]);
                            const w = pm.tok_w[ti];
                            const dst_row = self.verify_out[tok * g.hidden ..];
                            dst_row[r + 0] += dv4[0][ti] * w;
                            dst_row[r + 1] += dv4[1][ti] * w;
                            dst_row[r + 2] += dv4[2][ti] * w;
                            dst_row[r + 3] += dv4[3][ti] * w;
                        }
                    }
                    while (r < r1) : (r += 1) {
                        quant.dotRowQ8BatchAvx2(c2, dn_raw[r * d_rb ..][0..d_rb], hq_slice, nb_f, nt, &dv);
                        for (0..nt) |ti| {
                            const tok: usize = @intCast(pm.tok_ids[ti]);
                            self.verify_out[tok * g.hidden + r] += dv[ti] * pm.tok_w[ti];
                        }
                    }
                } else {
                    for (r0..r1) |r| {
                        quant.dotRowQ8BatchAvx2(c2, dn_raw[r * d_rb ..][0..d_rb], hq_slice, nb_f, nt, &dv);
                        for (0..nt) |ti| {
                            const tok: usize = @intCast(pm.tok_ids[ti]);
                            self.verify_out[tok * g.hidden + r] += dv[ti] * pm.tok_w[ti];
                        }
                    }
                }
            }
        } else {

            const out_buf = self.pf_thread_out[tid][0 .. self.pf_m * g.hidden];
            @memset(out_buf, 0);
            var local_xq: [12 * (g.hidden / 32)]quant.ActQ8_32Cpu = undefined;
            var local_h: [12][g.feed_forward]f32 = undefined;
            var local_hq: [12 * (g.feed_forward / 32)]quant.ActQ8_32Cpu = undefined;
            var gv: [12]f32 = undefined;
            var uv: [12]f32 = undefined;
            var dv: [12]f32 = undefined;

            var mi = tid;
            while (mi < self.pf_misses.len) : (mi += total_threads) {
                const pm = self.pf_misses[mi];
                const nt = pm.tok_ids.len;
                std.debug.assert(nt > 0 and nt <= 12);
                const nb_h = g.hidden / 32;
                const nb_f = g.feed_forward / 32;
                for (0..nt) |ti| {
                    const tok: usize = @intCast(pm.tok_ids[ti]);
                    @memcpy(local_xq[ti * nb_h ..][0..nb_h], self.pf_xq[tok * nb_h ..][0..nb_h]);
                }
                const gate_raw = pm.layout.matrix(pm.slot_bytes, 0);
                const up_raw = pm.layout.matrix(pm.slot_bytes, 1);
                const dn_raw = pm.layout.matrix(pm.slot_bytes, 2);
                const g_rb: usize = @intCast(pm.layout.codec[0].rowBytes(g.hidden));
                const u_rb: usize = @intCast(pm.layout.codec[1].rowBytes(g.hidden));
                const d_rb: usize = @intCast(pm.layout.codec[2].rowBytes(g.feed_forward));

                for (0..g.feed_forward) |r| {
                    quant.dotRowQ8BatchAvx2(pm.layout.codec[0], gate_raw[r * g_rb ..][0..g_rb], &local_xq, nb_h, nt, &gv);
                    quant.dotRowQ8BatchAvx2(pm.layout.codec[1], up_raw[r * u_rb ..][0..u_rb], &local_xq, nb_h, nt, &uv);
                    for (0..nt) |ti| local_h[ti][r] = ops.silu(gv[ti]) * uv[ti];
                }
                for (0..nt) |ti| {
                    quant.quantizeX_Q8_32_cpu(&local_h[ti], local_hq[ti * nb_f ..][0..nb_f]);
                }
                for (0..g.hidden) |r| {
                    quant.dotRowQ8BatchAvx2(pm.layout.codec[2], dn_raw[r * d_rb ..][0..d_rb], &local_hq, nb_f, nt, &dv);
                    for (0..nt) |ti| {
                        const tok: usize = @intCast(pm.tok_ids[ti]);
                        out_buf[tok * g.hidden + r] += dv[ti] * pm.tok_w[ti];
                    }
                }
            }
        }
    }

    fn workerMain(self: *Pool, tid: usize) void {
        var seen: u32 = 0;
        while (true) {
            var spins: u32 = 0;
            while (true) {
                const cur = self.gen.load(.acquire);
                if (cur != seen) {
                    seen = cur;
                    break;
                }
                if (self.stop.load(.acquire) != 0) return;
                spins += 1;
                if (spins < 300_000) {
                    std.atomic.spinLoopHint();
                } else {
                    std.Thread.yield() catch {};
                }
            }
            if (self.stop.load(.acquire) != 0) return;
            self.runSlice(tid);
            _ = self.done.fetchAdd(1, .acq_rel);
        }
    }

    fn dispatch(self: *Pool, phase: u32) void {
        self.phase = phase;
        self.done.store(0, .release);
        _ = self.gen.fetchAdd(1, .acq_rel);
        self.runSlice(0);
        while (self.done.load(.acquire) < self.n_workers) {
            std.atomic.spinLoopHint();
        }
    }

    pub fn run(self: *Pool, x: *const [g.hidden]f32, misses: []const MissExpert) *const [g.hidden]f32 {
        self.n_miss = misses.len;
        @memcpy(self.misses[0..misses.len], misses);
        quant.quantizeX_Q8_32_cpu(x, &self.xq);
        self.dispatch(0);
        self.dispatch(1);
        return &self.out;
    }

    pub fn runPreQuant(self: *Pool, xq: *const [g.hidden / 32]quant.ActQ8_32Cpu, misses: []const MissExpert) *const [g.hidden]f32 {
        self.n_miss = misses.len;
        @memcpy(self.misses[0..misses.len], misses);
        @memcpy(&self.xq, xq);
        self.dispatch(0);
        self.dispatch(1);
        return &self.out;
    }

    pub fn runPreQuantGu(self: *Pool, xq: *const [g.hidden / 32]quant.ActQ8_32Cpu, misses: []const MissExpert) void {
        self.n_miss = misses.len;
        @memcpy(self.misses[0..misses.len], misses);
        @memcpy(&self.xq, xq);
        self.dispatch(0);
    }

    pub fn runPreQuantDn(self: *Pool) *const [g.hidden]f32 {
        self.dispatch(1);
        return &self.out;
    }

    pub fn parallelHcScatterBf16(self: *Pool, x_bf16: [*]u16, upd: [*]const f32, inj: [*]const f32, m: usize) void {
        self.sc_x_bf16 = x_bf16;
        self.sc_upd = upd;
        self.sc_inj = inj;
        self.sc_m = m;
        self.dispatch(5);
    }

    pub fn parallelHcScatter(self: *Pool, x: [*]f32, upd: [*]const f32, inj: [*]const f32, m: usize) void {
        self.sc_x = x;
        self.sc_upd = upd;
        self.sc_inj = inj;
        self.sc_m = m;
        self.dispatch(4);
    }

    pub fn parallelStageCopy(self: *Pool, dst: [*]u8, srcs: []const [*]const u8, stride: usize) void {
        self.cp_dst = dst;
        @memcpy(self.cp_srcs[0..srcs.len], srcs);
        self.cp_stride = stride;
        self.cp_count = srcs.len;
        self.dispatch(3);
    }

    pub fn runVerifyMisses(self: *Pool, xq_all: []const quant.ActQ8_32Cpu, m: usize, misses: []const PrefillMiss, dst: []f32) void {
        std.debug.assert(m <= 8 and misses.len <= 64);
        self.pf_misses = misses;
        self.pf_xq = xq_all;
        self.pf_m = m;
        self.verify_out = dst;
        self.verify_chunks_per_exp = if (misses.len <= 4) 4 else 2;
        self.verify_next_task.store(0, .release);
        self.dispatch(6);
        self.dispatch(7);
    }

    pub fn runPrefillMisses(self: *Pool, x_batch: []const f32, m: usize, misses: []const PrefillMiss, xq_scratch: []quant.ActQ8_32Cpu, dst: []f32) void {
        const nb_h = g.hidden / 32;
        for (0..m) |ti| {
            quant.quantizeX_Q8_32_cpu(x_batch[ti * g.hidden ..][0..g.hidden], xq_scratch[ti * nb_h ..][0..nb_h]);
        }
        self.pf_misses = misses;
        self.pf_xq = xq_scratch;
        self.pf_m = m;
        self.dispatch(2);
        const total = m * g.hidden;
        @memcpy(dst[0..total], self.pf_thread_out[0][0..total]);
        for (1..self.n_workers + 1) |tid| {
            const src = self.pf_thread_out[tid][0..total];
            for (dst[0..total], src) |*d, v| d.* += v;
        }
    }
};
