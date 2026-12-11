const std = @import("std");
const ui = @import("ui.zig");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const pack = @import("pack.zig");
const ops = @import("ops.zig");
const quant = @import("quant_cpu.zig");
const gpu = @import("gpu.zig");
const kvq = @import("kvq.zig");
const sealkv = @import("sealkv.zig");
const cpu_moe = @import("cpu_moe.zig");
const direct_io = @import("direct_io.zig");
const engine_mod = @import("engine.zig");
const Engine = engine_mod.Engine;
const dflash_mod = engine_mod.dflash_mod;
const Hc = engine_mod.Hc;
const Layer = engine_mod.Layer;
const Promotion = engine_mod.Promotion;
const Io = std.Io;
const hidden = g.hidden;
const residual = g.residual;
const nstate = g.value * g.state_dim;
const stage_batch = engine_mod.stage_batch;
const qsa_kv_row_bytes = engine_mod.qsa_kv_row_bytes;

pub fn mixBatched(self: *Engine, h: Hc, x: [*]const u8, out: [*]u8, inject: [*]u8, m: usize) !void {
    const b = &self.batch;
    try self.device.hcNormQ8Batched(x, h.norm_dev, b.norm, b.act, hidden, m);
    try self.device.gemmBatched(h.down, b.norm, b.act, m, residual, b.low, g.rank);
    if (h.inject) |w| try self.device.gemmBatched(w, b.norm, b.act, m, residual, inject, g.streams);
    try self.device.hcPrepareQ8Batched(b.low, inject, b.act, g.rank, g.streams, m);
    try self.device.gemmBatched(h.up, b.low, b.act, m, g.rank, b.gates, residual);
    try self.device.hcReduceBatched(b.norm, b.gates, out, hidden, g.streams, m);
}

pub fn mixBatchedQ8(self: *Engine, h: Hc, x: [*]const u8, out: [*]u8, xq_out: [*]u8, inject: [*]u8, m: usize) !void {
    const b = &self.batch;
    try self.device.hcNormQ8Batched(x, h.norm_dev, b.norm, b.act, hidden, m);
    const up_codec: gguf.GgmlType = @fromBackingInt(@intCast(h.up.codec));
    const can_fuse_down = m <= 8 and gpu.Gpu.isMultiCodec(h.down.codec) and (h.inject == null or gpu.Gpu.isMultiCodec(h.inject.?.codec));
    if (can_fuse_down and up_codec == .q8_xe2 and g.rank == 256) {
        try self.device.hcDownInjectSiluSmallM(h.down, h.inject, b.norm, b.act, b.low, inject, g.rank, if (h.inject != null) g.streams else 0, residual, m);
        try self.device.hcUpReduceQ8SmallM(h.up, b.low, b.norm, out, xq_out, hidden, g.rank, m);
        return;
    }
    try self.device.gemmBatched(h.down, b.norm, b.act, m, residual, b.low, g.rank);
    if (h.inject) |w| try self.device.gemmBatched(w, b.norm, b.act, m, residual, inject, g.streams);
    try self.device.hcPrepareQ8Batched(b.low, inject, b.act, g.rank, g.streams, m);
    try self.device.gemmBatched(h.up, b.low, b.act, m, g.rank, b.gates, residual);
    try self.device.hcReduceQ8Batched(b.norm, b.gates, out, xq_out, hidden, g.streams, m);
}

pub fn scatterMixBatchedQ8(self: *Engine, h: Hc, x: [*]u8, upd: [*]const u8, out: [*]u8, xq_out: [*]u8, inject: [*]u8, m: usize) !void {
    const b = &self.batch;
    try self.device.hcScatterNormQ8Batched(x, upd, inject, h.norm_dev, b.norm, b.act, hidden, m);
    const up_codec: gguf.GgmlType = @fromBackingInt(@intCast(h.up.codec));
    const can_fuse_down = m <= 8 and gpu.Gpu.isMultiCodec(h.down.codec) and (h.inject == null or gpu.Gpu.isMultiCodec(h.inject.?.codec));
    if (can_fuse_down and up_codec == .q8_xe2 and g.rank == 256) {
        try self.device.hcDownInjectSiluSmallM(h.down, h.inject, b.norm, b.act, b.low, inject, g.rank, if (h.inject != null) g.streams else 0, residual, m);
        try self.device.hcUpReduceQ8SmallM(h.up, b.low, b.norm, out, xq_out, hidden, g.rank, m);
        return;
    }
    try self.device.gemmBatched(h.down, b.norm, b.act, m, residual, b.low, g.rank);
    if (h.inject) |w| try self.device.gemmBatched(w, b.norm, b.act, m, residual, inject, g.streams);
    try self.device.hcPrepareQ8Batched(b.low, inject, b.act, g.rank, g.streams, m);
    try self.device.gemmBatched(h.up, b.low, b.act, m, g.rank, b.gates, residual);
    try self.device.hcReduceQ8Batched(b.norm, b.gates, out, xq_out, hidden, g.streams, m);
}

pub fn readPleBatch(self: *Engine, all_tokens: []const u32, s_off: usize, sm: usize, pos0: usize, host_plef: [*]f32) !void {
    const ple_hist_tokens = self.tokens.items;
    const total_ids = sm * g.ple_heads;
    const row_ids = try self.alloc.alloc(u32, total_ids);
    defer self.alloc.free(row_ids);
    const sorted_ids = try self.alloc.alloc(u32, total_ids);
    defer self.alloc.free(sorted_ids);

    for (0..sm) |ti| {
        const global_idx = s_off + ti;
        const tok_id = all_tokens[global_idx];
        const ids = if (global_idx == 0)
            self.ple.rows(tok_id, ple_hist_tokens)
        else blk: {
            var tmp_hist: [g.ple_order]u32 = undefined;
            var hlen: usize = 0;
            const total_prev = pos0 + global_idx;
            const need: usize = @min(total_prev, g.ple_order - 1);
            for (0..need) |k| {
                const idx = total_prev - need + k;
                tmp_hist[hlen] = if (idx < pos0) ple_hist_tokens[idx] else all_tokens[idx - pos0];
                hlen += 1;
            }
            break :blk self.ple.rows(tok_id, tmp_hist[0..hlen]);
        };
        @memcpy(row_ids[ti * g.ple_heads ..][0..g.ple_heads], &ids);
    }

    const mask = self.ple_cache.n_slots - 1;
    var n_miss: usize = 0;
    for (row_ids) |rid| {
        if (self.ple_cache.tags[@as(usize, rid) & mask] != rid) {
            sorted_ids[n_miss] = rid;
            n_miss += 1;
        }
    }
    if (n_miss > 0) {
        std.mem.sortUnstable(u32, sorted_ids[0..n_miss], {}, std.sort.asc(u32));
        try self.ple_cache.prefetchBatch(sorted_ids[0..n_miss]);
    }
    for (0..sm) |ti| {
        const dst = host_plef[ti * hidden ..][0..hidden];
        for (0..g.ple_heads) |h| {
            const rid = row_ids[ti * g.ple_heads + h];
            const raw = try self.ple_cache.readRow(rid);
            quant.dequantRowScalar(self.ple.info.ggml_type, raw, dst[h * g.ple_dim ..][0..g.ple_dim]);
        }
    }
}

pub fn stageExpertsBurst(
    self: *Engine,
    layer: *Layer,
    layer_idx: usize,
    miss_list: []const u16,
    miss_dst: []const [*]u8,
    miss_is_stage: ?[]const bool,
    hs: [*]u8,
    dev_stage: ?[*]u8,
    slot_idx: usize,
) !void {
    const lay = layer.cache.layout;
    const cnt = miss_list.len;
    if (cnt == 0) return;

    var nvme_offs: [stage_batch]u64 = undefined;
    var nvme_dsts: [stage_batch][*]u8 = undefined;
    var nvme_eids: [stage_batch]u16 = undefined;
    var nvme_is_st: [stage_batch]bool = undefined;
    var n_nvme: usize = 0;
    var ram_srcs: [stage_batch][*]const u8 = undefined;
    var has_ram: [stage_batch]bool = @splat(false);
    var evict_ram: [stage_batch]bool = @splat(false);
    var all_ram = true;
    var all_pinned = true;

    for (0..cnt) |sub| {
        const eid: usize = miss_list[sub];
        const dst_host = hs + sub * lay.stride;
        const is_st = if (miss_is_stage) |arr| arr[sub] else false;
        if (self.l2_cache.peekPinned(layer_idx, eid)) |hit| {
            ram_srcs[sub] = hit.ptr;
            has_ram[sub] = true;
            if (!hit.pinned) all_pinned = false;
            if (!is_st) evict_ram[sub] = true;
        } else {
            all_ram = false;
            all_pinned = false;
            nvme_offs[n_nvme] = layer.cache.slotFileOffset(eid);
            nvme_dsts[n_nvme] = dst_host;
            nvme_eids[n_nvme] = @intCast(eid);
            nvme_is_st[n_nvme] = is_st;
            n_nvme += 1;
        }
    }
    if (all_ram and all_pinned) {
        for (0..cnt) |sub| {
            try self.device.driver.copyAsyncDirect(miss_dst[sub], ram_srcs[sub], lay.stride);
        }
        try self.device.driver.signalCopyDone(slot_idx);
        return;
    }
    if (all_ram) {
        self.cpu_pool.parallelStageCopy(hs, ram_srcs[0..cnt], lay.stride);
    } else {
        for (0..cnt) |sub| {
            if (has_ram[sub]) {
                @memcpy((hs + sub * lay.stride)[0..lay.stride], ram_srcs[sub][0..lay.stride]);
            }
        }
    }

    for (0..cnt) |sub| {
        if (evict_ram[sub]) self.l2_cache.evictIfPresent(layer_idx, miss_list[sub]);
    }
    if (n_nvme > 0) {
        try self.direct_file.readBatchAsync(nvme_offs[0..n_nvme], nvme_dsts[0..n_nvme], lay.stride);

        for (0..n_nvme) |ni| {
            if (nvme_is_st[ni]) {
                self.l2_cache.insertIfFree(layer_idx, nvme_eids[ni], nvme_dsts[ni][0..lay.stride]);
            }
        }
    }
    var all_st = (dev_stage != null and miss_is_stage != null);
    if (all_st) {
        for (0..cnt) |sub| if (!miss_is_stage.?[sub]) { all_st = false; break; };
    }
    if (all_st) {
        try self.device.driver.copyAsyncDirect(dev_stage.?, hs, cnt * lay.stride);
    } else {
        for (0..cnt) |sub| {
            try self.device.driver.copyAsyncDirect(miss_dst[sub], hs + sub * lay.stride, lay.stride);
        }
    }
    try self.device.driver.signalCopyDone(slot_idx);
}

pub fn forwardPrefillBatch(self: *Engine, tokens: []const u32, want_logits: bool) !void {
    const m = tokens.len;
    if (m == 0 or m > g.prefill_chunk) return error.InvalidSettings;
    const pos0 = self.tokens.items.len;
    if (pos0 + m > self.context) return error.ContextFull;
    try self.tokens.ensureUnusedCapacity(self.alloc, m);
    const b = &self.batch;
    const f32_bytes = @sizeOf(f32);

    const host_xf: [*]f32 = @ptrCast(@alignCast(b.host_x.?));
    const host_plef: [*]f32 = @ptrCast(@alignCast(b.host_ple.?));
    const host_descs: [*]gpu.Expert = @ptrCast(@alignCast(b.host_desc.?));
    const bucket_tok: [*]i32 = @ptrCast(@alignCast(b.host_bucket_tok.?));
    const bucket_w: [*]f32 = @ptrCast(@alignCast(b.host_bucket_w.?));

    const t_emb = self.embedding;
    const raw_emb = self.embedding_data;
    const emb_row = t_emb.ggml_type.rowBytes(hidden);
    for (tokens, 0..) |tok_id, ti| {
        if (tok_id >= g.vocab) return error.InvalidToken;
        const dst = host_xf[ti * residual ..][0..residual];
        if (self.vision_embeds) |ve| if (self.image_pad_id == tok_id and (self.vision_cursor + 1) * hidden <= ve.len) {
            @memcpy(dst[0..hidden], ve[self.vision_cursor * hidden ..][0..hidden]);
            self.vision_cursor += 1;
        } else {
            quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
        } else {
            quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
        }
        for (1..g.streams) |s| @memcpy(dst[s * hidden ..][0..hidden], dst[0..hidden]);
    }
    try self.device.driver.copyQueued(b.x, b.host_x.?, m * residual * f32_bytes);

    var host_ids: [g.prefill_chunk * (g.routed + 1)]i32 align(4) = undefined;
    var host_w: [g.prefill_chunk * (g.routed + 1)]f32 align(4) = undefined;
    var counts: [g.experts + 1]u16 = undefined;
    var offsets: [g.experts + 1]u32 = undefined;

    const df_fpb_host: bool = (self.dflash != null and pos0 + m > self.dflash_tap_start and m > dflash_mod.DFlash2.max_ctx_chunk);
    const df_fpb_aux: ?[]f32 = if (df_fpb_host) try self.alloc.alloc(f32, m * 5 * hidden) else null;
    defer if (df_fpb_aux) |buf| self.alloc.free(buf);
    const df_fpb_tmp: ?[]f32 = if (df_fpb_host) try self.alloc.alloc(f32, m * hidden) else null;
    defer if (df_fpb_tmp) |buf| self.alloc.free(buf);
    var pf_clk = Io.Clock.awake.now(self.io);
    for (&self.layers, 0..) |*layer, l| {

        if (l == g.ple_layer) {
            const p = self.ple_weights;
            try self.readPleBatch(tokens, 0, m, pos0, host_plef);
            try self.device.driver.copyQueued(b.input, b.host_ple.?, m * hidden * f32_bytes);
            try self.device.quantActBatched(b.input, b.act, m, hidden);
            try self.device.gemmBatched(p.key, b.input, b.act, m, hidden, b.gates, residual);
            try self.device.gemmBatched(p.value, b.input, b.act, m, hidden, b.update, hidden);
            try self.device.plePostBatched(b.x, b.gates, b.update, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos0, m);
        }

        try self.mixBatched(layer.attn, b.x, b.input, b.inject, m);
        if (self.dflash != null and pos0 + m > self.dflash_tap_start) {
            if (dflash_mod.tapIndex(l)) |tidx| {
                if (df_fpb_aux) |aux_buf| {
                    try self.device.readBytes(std.mem.sliceAsBytes(df_fpb_tmp.?), b.input);
                    for (0..m) |jj| {
                        @memcpy(aux_buf[jj * 5 * hidden + tidx * hidden ..][0..hidden], df_fpb_tmp.?[jj * hidden ..][0..hidden]);
                    }
                } else {
                    try self.device.dflashCopyTap(b.input, self.dflash_aux_dev.?, m, tidx);
                }
            }
        }

        switch (layer.attention) {
            .gdn => |w| {
                try self.device.quantActBatched(b.input, b.act, m, hidden);
                try self.device.gemmBatched(w.qkv, b.input, b.act, m, hidden, b.qkv, g.conv_width);
                try self.device.gemmBatched(w.gate, b.input, b.act, m, hidden, b.gate, g.value);
                try self.device.gemmBatched(w.alpha, b.input, b.act, m, hidden, b.decay, g.gdn_v_heads);
                try self.device.gemmBatched(w.beta, b.input, b.act, m, hidden, b.beta, g.gdn_v_heads);
                const hist = self.dev.history + w.state * (g.conv_kernel - 1) * g.conv_width * f32_bytes;
                try self.device.gdnConvBatched(b.qkv, hist, w.conv_dev, pos0, m);
                try self.device.gdnQkNormBatched(b.qkv, m);
                try self.device.gdnGatesBatched(w.a_dev, w.bias_dev, b.decay, b.beta, m);
                try self.device.gdnStateChunked(self.gdn_state + w.state * nstate * f32_bytes, b.qkv, b.decay, b.beta, b.gvalue, m);
                try self.device.gdnPostBatched(b.gvalue, b.gate, w.norm_dev, m);
                try self.device.quantActBatched(b.gvalue, b.act, m, g.value);
                try self.device.gemmBatched(w.output, b.gvalue, b.act, m, g.value, b.update, hidden);
            },
            .qsa => |w| {
                const qg_n = g.q_heads * 2 * g.head_dim;
                const kv_n = g.kv_heads * g.head_dim;
                const iq_n = g.index_heads * g.index_dim;
                try self.device.quantActBatched(b.input, b.act, m, hidden);
                try self.device.gemmBatched(w.q, b.input, b.act, m, hidden, b.qkv, qg_n);
                try self.device.gemmBatched(w.k, b.input, b.act, m, hidden, b.k_tmp, kv_n);
                try self.device.gemmBatched(w.v, b.input, b.act, m, hidden, b.v_tmp, kv_n);
                const kv = self.qsa_kv[w.state];
                if (pos0 + m <= self.qsa_rows) {
                    const old_M = sealkv.sealedEnd(pos0);
                    const new_M = sealkv.sealedEnd(pos0 + m);
                    try self.device.sealkvPrepStageBatched(b.qkv, b.k_tmp, b.v_tmp, w.q_norm_dev, w.k_norm_dev, b.gate, b.gvalue, b.kv_stage_k, b.kv_stage_v, pos0, m);
                    try self.device.sealkvCausalPrefill(kv, self.kv_layout, b.kv_stage_k, b.kv_stage_v, b.gate, b.gvalue, b.y, pos0, old_M, m);
                    if (new_M > old_M) {
                        try self.device.sealkvSealRange(kv, self.kv_layout, b.kv_stage_k, b.kv_stage_v, old_M, new_M, pos0, m);
                    }
                    try self.device.sealkvCopyStageToDense(b.kv_stage_k, b.kv_stage_v, kv, pos0, m, m, new_M);
                } else {

                    try self.device.gemmBatched(w.idx_q, b.input, b.act, m, hidden, b.gate, iq_n);
                    try self.device.gemmBatched(w.idx_k, b.input, b.act, m, hidden, b.router_logits, g.index_dim);
                    const qg_host = try self.alloc.alloc(f32, m * qg_n);
                    defer self.alloc.free(qg_host);
                    const k_host = try self.alloc.alloc(f32, m * kv_n);
                    defer self.alloc.free(k_host);
                    const v_host = try self.alloc.alloc(f32, m * kv_n);
                    defer self.alloc.free(v_host);
                    const iq_host = try self.alloc.alloc(f32, m * iq_n);
                    defer self.alloc.free(iq_host);
                    const ik_host = try self.alloc.alloc(f32, m * g.index_dim);
                    defer self.alloc.free(ik_host);
                    try self.device.readBytes(std.mem.sliceAsBytes(qg_host[0 .. m * qg_n]), b.qkv);
                    try self.device.readBytes(std.mem.sliceAsBytes(k_host[0 .. m * kv_n]), b.k_tmp);
                    try self.device.readBytes(std.mem.sliceAsBytes(v_host[0 .. m * kv_n]), b.v_tmp);
                    try self.device.readBytes(std.mem.sliceAsBytes(iq_host[0 .. m * iq_n]), b.gate);
                    try self.device.readBytes(std.mem.sliceAsBytes(ik_host[0 .. m * g.index_dim]), b.router_logits);
                    for (0..m) |ti| {
                        const p = pos0 + ti;
                        var q_gate: [g.q_heads][2][g.head_dim]f32 = undefined;
                        var kt: [g.kv_heads][g.head_dim]f32 = undefined;
                        var vt: [g.kv_heads][g.head_dim]f32 = undefined;
                        var iqt: [g.index_heads][g.index_dim]f32 = undefined;
                        var ikt: [g.index_dim]f32 = undefined;
                        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&q_gate)), qg_host[ti * qg_n ..][0..qg_n]);
                        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&kt)), k_host[ti * kv_n ..][0..kv_n]);
                        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&vt)), v_host[ti * kv_n ..][0..kv_n]);
                        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&iqt)), iq_host[ti * iq_n ..][0..iq_n]);
                        @memcpy(&ikt, ik_host[ti * g.index_dim ..][0..g.index_dim]);
                        for (&iqt) |*iqh| {
                            ops.rmsInPlace(iqh, w.idx_q_norm);
                            ops.rope(iqh, p);
                        }
                        var qt: [g.q_heads][g.head_dim]f32 = undefined;
                        var gatet: [g.q_heads][g.head_dim]f32 = undefined;
                        for (&qt, &gatet, &q_gate) |*qh, *gt, *pair| {
                            ops.rms(&pair[0], w.q_norm, qh);
                            ops.rope(qh, p);
                            gt.* = pair[1];
                        }
                        for (&kt) |*kh| {
                            ops.rmsInPlace(kh, w.k_norm);
                            ops.rope(kh, p);
                        }
                        try self.sparse.store(w.state, p, &ikt, w.idx_k_norm, &kt, &vt);
                        try self.qsa_sparse.?.run(&self.sparse, w.state, p, &iqt, &qt, &gatet, self.qsa_sparse_tail_k.?, self.qsa_sparse_tail_v.?, kvq.chunk_rows, b.y + ti * g.q_heads * g.head_dim * f32_bytes);
                    }
                }
                try self.device.quantActBatched(b.y, b.act, m, g.q_heads * g.head_dim);
                try self.device.gemmBatched(w.output, b.y, b.act, m, g.q_heads * g.head_dim, b.update, hidden);
            },
        }
        try self.device.hcScatterBatched(b.x, b.update, b.inject, m);

        try self.mixBatched(layer.ffn, b.x, b.input, b.inject, m);
        try self.device.quantActBatched(b.input, b.act, m, hidden);
        try self.device.gemmBatched(layer.router, b.input, b.act, m, hidden, b.router_logits, g.experts);
        try self.device.gemmBatched(layer.shared_gate, b.input, b.act, m, hidden, b.shared_gate, 1);
        try self.device.routerTop8Batched(b.router_logits, b.shared_gate, b.sel_ids, b.sel_w, m);

        self.mark(&pf_clk, 8);

        const route_count = m * (g.routed + 1);
        if (!(self.all_experts_resident and self.l1_preloaded)) {
            try self.device.driver.copyQueued(b.host_pf_x.?, b.input, m * hidden * f32_bytes);
        }
        try self.device.readBytes(std.mem.sliceAsBytes(host_ids[0..route_count]), b.sel_ids);
        try self.device.readBytes(std.mem.sliceAsBytes(host_w[0..route_count]), b.sel_w);
        self.mark(&pf_clk, 9);

        @memset(&counts, 0);
        for (0..route_count) |ri| counts[@intCast(host_ids[ri])] += 1;
        var cursor: u32 = 0;
        for (0..g.experts + 1) |e| {
            offsets[e] = cursor;
            cursor += counts[e];
        }
        var fill = offsets;
        for (0..m) |ti| {
            for (0..g.routed + 1) |k| {
                const idx = ti * (g.routed + 1) + k;
                const eid: usize = @intCast(host_ids[idx]);
                const dst_i = fill[eid];
                fill[eid] += 1;
                bucket_tok[dst_i] = @intCast(ti);
                bucket_w[dst_i] = host_w[idx];
            }
        }

        const lay = layer.cache.layout;
        var res_list: [g.experts]u16 = undefined;
        var n_res: usize = 0;
        var miss_list: [g.experts]u16 = undefined;
        var miss_dst: [g.experts][*]u8 = undefined;
        var n_miss: usize = 0;
        var cpu_pf_misses: [g.experts]cpu_moe.PrefillMiss = undefined;
        var n_cpu_pf: usize = 0;
        const lay_b = layer.cache.layout;
        const gu_codec: gguf.GgmlType = if (lay_b.codec[0] == lay_b.codec[1]) lay_b.codec[0] else .f32;
        const dn_codec: gguf.GgmlType = lay_b.codec[2];
        const sh_gu_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.gate.codec));
        const sh_dn_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.down.codec));
        const cpu_max_tok: usize = if (m <= 64) 12 else 6;

        var order: [g.experts]u16 = undefined;
        var n_active: usize = 0;
        for (0..g.experts) |e| {
            if (counts[e] > 0) {
                order[n_active] = @intCast(e);
                n_active += 1;
            }
        }
        for (1..n_active) |ii| {
            const key = order[ii];
            var jj = ii;
            while (jj > 0 and counts[order[jj - 1]] < counts[key]) : (jj -= 1) order[jj] = order[jj - 1];
            order[jj] = key;
        }

        for (order[0..n_active]) |eu16| {
            const e: usize = eu16;
            if (layer.cache.slotOf(e)) |slot| {
                const base = layer.cache.memory + @as(usize, slot) * lay.stride;
                host_descs[e] = .{
                    .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                    .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                    .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                    .scale = 1.0,
                };
                res_list[n_res] = eu16;
                n_res += 1;
            } else {

                var free_slot: ?u16 = null;
                if (m > 64 or counts[e] >= 3) {
                    for (0..layer.cache.ways) |way| {
                        if (layer.cache.owner[way] == std.math.maxInt(u16)) {
                            free_slot = @intCast(way);
                            break;
                        }
                    }
                }
                if (free_slot == null and counts[e] <= cpu_max_tok) {
                    const off = offsets[e];
                    const nt: usize = counts[e];
                    const sb_bytes = try self.l2_cache.getOrRead(l, e, layer.cache.slotFileOffset(e), lay.stride, &self.direct_file);
                    cpu_pf_misses[n_cpu_pf] = .{
                        .slot_bytes = sb_bytes,
                        .layout = lay,
                        .tok_ids = bucket_tok[off..][0..nt],
                        .tok_w = bucket_w[off..][0..nt],
                    };
                    n_cpu_pf += 1;
                    continue;
                }
                const base: [*]u8 = if (free_slot) |slot| blk: {
                    layer.cache.owner[slot] = eu16;
                    layer.cache.map[e] = slot;
                    layer.cache.tick +%= 1;
                    layer.cache.stamps[slot] = layer.cache.tick;
                    break :blk layer.cache.memory + @as(usize, slot) * lay.stride;
                } else blk: {
                    const grp = n_miss / stage_batch;
                    const sub = n_miss % stage_batch;
                    break :blk b.moe_stage[grp & 1] + sub * lay.stride;
                };
                host_descs[e] = .{
                    .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                    .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                    .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                    .scale = 1.0,
                };
                miss_list[n_miss] = eu16;
                miss_dst[n_miss] = base;
                n_miss += 1;
            }
        }
        host_descs[g.experts] = layer.shared;

        try self.device.driver.copyQueued(b.moe_tok_ids, b.host_bucket_tok.?, route_count * @sizeOf(i32));
        try self.device.driver.copyQueued(b.moe_tok_w, b.host_bucket_w.?, route_count * f32_bytes);
        try self.device.driver.copyQueued(b.moe_desc, b.host_desc.?, (g.experts + 1) * @sizeOf(gpu.Expert));
        try self.device.driver.fillZero(self.device.driver.imm_compute, b.update, m * hidden * f32_bytes);

        const n_bursts = (n_miss + stage_batch - 1) / stage_batch;
        if (n_bursts > 0) {
            const end0 = @min(stage_batch, n_miss);
            try self.stageExpertsBurst(layer, l, miss_list[0..end0], miss_dst[0..end0], null, b.host_stage[0].?, null, 0);
        }

        {
            const n_tok = counts[g.experts];
            const off = offsets[g.experts];
            const dptr = b.moe_desc + g.experts * @sizeOf(gpu.Expert);
            const tptr = b.moe_tok_ids + off * @sizeOf(i32);
            const wptr = b.moe_tok_w + off * f32_bytes;
            try self.device.moeGroupedGu(dptr, b.act, tptr, n_tok, b.moe_hidden, sh_gu_codec);
            try self.device.quantActBatched(b.moe_hidden, b.act2, n_tok, g.feed_forward);
            try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, n_tok, b.update, sh_dn_codec);
        }
        for (res_list[0..n_res]) |eu16| {
            const e: usize = eu16;
            const n_tok = counts[e];
            const off = offsets[e];
            const dptr = b.moe_desc + e * @sizeOf(gpu.Expert);
            const tptr = b.moe_tok_ids + off * @sizeOf(i32);
            const wptr = b.moe_tok_w + off * f32_bytes;
            try self.device.moeGroupedGu(dptr, b.act, tptr, n_tok, b.moe_hidden, gu_codec);
            try self.device.quantActBatched(b.moe_hidden, b.act2, n_tok, g.feed_forward);
            try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, n_tok, b.update, dn_codec);
        }

        for (0..n_bursts) |bi| {
            const cur = bi & 1;
            const nxt = cur ^ 1;
            if (bi + 1 < n_bursts) {
                if (bi >= 1) {
                    try self.device.driver.waitCopyDoneHost(nxt);
                    try self.device.driver.waitComputeOnCopy(nxt);
                }
                const start_n = (bi + 1) * stage_batch;
                const end_n = @min(start_n + stage_batch, n_miss);
                try self.stageExpertsBurst(layer, l, miss_list[start_n..end_n], miss_dst[start_n..end_n], null, b.host_stage[nxt].?, null, nxt);
            }
            try self.device.driver.waitCopyOnCompute(cur);
            const start_c = bi * stage_batch;
            const end_c = @min(start_c + stage_batch, n_miss);
            for (start_c..end_c) |mi| {
                const e: usize = miss_list[mi];
                const n_tok = counts[e];
                const off = offsets[e];
                const dptr = b.moe_desc + e * @sizeOf(gpu.Expert);
                const tptr = b.moe_tok_ids + off * @sizeOf(i32);
                const wptr = b.moe_tok_w + off * f32_bytes;
                try self.device.moeGroupedGu(dptr, b.act, tptr, n_tok, b.moe_hidden, gu_codec);
                try self.device.quantActBatched(b.moe_hidden, b.act2, n_tok, g.feed_forward);
                try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, n_tok, b.update, dn_codec);
            }
            if (bi + 2 < n_bursts) try self.device.driver.signalComputeDone(cur);
        }
        self.mark(&pf_clk, 10);

        if (n_cpu_pf > 0) {
            const pf_xf: [*]const f32 = @ptrCast(@alignCast(b.host_pf_x.?));
            const pf_outf: [*]f32 = @ptrCast(@alignCast(b.host_pf_out.?));
            self.cpu_pool.runPrefillMisses(pf_xf[0 .. m * hidden], m, cpu_pf_misses[0..n_cpu_pf], b.pf_xq, pf_outf[0 .. m * hidden]);
            try self.device.driver.copyQueued(b.cpu_tmp, b.host_pf_out.?, m * hidden * f32_bytes);
            try self.device.vecAddF32(b.update, b.cpu_tmp, m * hidden);
        }
        self.mark(&pf_clk, 11);
        try self.device.hcScatterBatched(b.x, b.update, b.inject, m);
    }

    if (want_logits) {
        const last_x = b.x + (m - 1) * residual * f32_bytes;
        try self.mixDevice(self.head, last_x, self.dev.input, self.dev.inject);
        try self.device.quantAct(self.dev.input, hidden);
        const head_codec: gguf.GgmlType = @fromBackingInt(@intCast(self.output.codec));
        if (head_codec == .q6_k or head_codec == .q4_xe2 or head_codec == .q8_xe2)
            try self.device.projectHead(self.output, hidden, g.vocab, self.device.result)
        else
            try self.device.projectAct(self.output, self.dev.input, hidden, self.device.result, g.vocab);
        try self.device.readBytes(std.mem.sliceAsBytes(self.logits), self.device.result);
    } else {
        try self.device.driver.syncImm();
    }
    if (self.dflash) |df| {
        if (pos0 + m > self.dflash_tap_start) {
            if (df_fpb_aux) |aux_buf| {
                var c_off: usize = 0;
                while (c_off < m) {
                    const cm: usize = @min(dflash_mod.DFlash2.max_ctx_chunk, m - c_off);
                    try self.device.uploadBytes(self.dflash_aux_dev.?, std.mem.sliceAsBytes(aux_buf[c_off * 5 * hidden ..][0 .. cm * 5 * hidden]));
                    try df.appendContextKV(self.dflash_aux_dev.?, pos0 + c_off, cm);
                    c_off += cm;
                }
            } else {
                try df.appendContextKV(self.dflash_aux_dev.?, pos0, m);
            }
        }
    }
    self.mark(&pf_clk, 12);
    self.tokens.appendSliceAssumeCapacity(tokens);
}

pub const MacroScratch = struct {
    cap: usize,
    host_ids_raw: [*]u8,
    host_w_raw: [*]u8,
    macro_x_dev: ?[*]u8,
    macro_inj_dev: ?[*]u8,
    gpu_macro_res: bool,
    macro_x_raw: ?[*]u8,
    macro_inj_raw: ?[*]u8,
    macro_upd_raw: ?[*]u8,
    macro_k_f16: ?[*]u8,
    macro_v_f16: ?[*]u8,
    macro_kv_ok: bool,
    macro_hq_dev: ?[*]u8,
    macro_tasks_dev: ?[*]u8,
    macro_tasks_host_raw: ?[*]u8,
    batch_moe_ready: bool,

    pub fn init(self: *Engine, cap_tokens: usize) !MacroScratch {
        const cap: usize = @min(@as(usize, g.macro_prefill_max), @max(cap_tokens, 1));
        const f32_bytes = @sizeOf(f32);
        const route_count = cap * (g.routed + 1);

        const host_ids_raw = try self.device.driver.allocHost(route_count * @sizeOf(i32), 64);
        errdefer self.device.driver.freeMem(host_ids_raw);
        const host_w_raw = try self.device.driver.allocHost(route_count * f32_bytes, 64);
        errdefer self.device.driver.freeMem(host_w_raw);

        const macro_x_dev: ?[*]u8 = self.device.driver.allocDevice(cap * residual * f32_bytes, 64) catch null;
        errdefer if (macro_x_dev) |p| self.device.driver.freeMem(p);
        const macro_inj_dev: ?[*]u8 = if (macro_x_dev != null) (self.device.driver.allocDevice(cap * g.streams * f32_bytes, 64) catch null) else null;
        errdefer if (macro_inj_dev) |p| self.device.driver.freeMem(p);
        const gpu_macro_res = (macro_x_dev != null and macro_inj_dev != null);

        // Only allocate 420 MiB of pinned Host residual scratch if VRAM couldn't hold macro_x_dev.
        var macro_x_raw: ?[*]u8 = null;
        var macro_inj_raw: ?[*]u8 = null;
        var macro_upd_raw: ?[*]u8 = null;
        errdefer {
            if (macro_upd_raw) |p| self.device.driver.freeMem(p);
            if (macro_inj_raw) |p| self.device.driver.freeMem(p);
            if (macro_x_raw) |p| self.device.driver.freeMem(p);
        }
        if (!gpu_macro_res) {
            macro_x_raw = try self.device.driver.allocHost(cap * residual * f32_bytes, 64);
            macro_inj_raw = try self.device.driver.allocHost(cap * g.streams * f32_bytes, 64);
            macro_upd_raw = try self.device.driver.allocHost(cap * hidden * f32_bytes, 64);
        }

        // Shared temporary FP16 K/V buffer across all QSA layers -> 100% FP16 XMX FlashAttention + 1x Viterbi seal per layer!
        const macro_kv_bytes = g.kv_heads * cap * g.head_dim * @sizeOf(u16);
        const macro_k_f16: ?[*]u8 = self.device.driver.allocDevice(macro_kv_bytes, 64) catch null;
        errdefer if (macro_k_f16) |p| self.device.driver.freeMem(p);
        const macro_v_f16: ?[*]u8 = if (macro_k_f16 != null) (self.device.driver.allocDevice(macro_kv_bytes, 64) catch null) else null;
        errdefer if (macro_v_f16) |p| self.device.driver.freeMem(p);
        const macro_kv_ok = (macro_k_f16 != null and macro_v_f16 != null);

        // Batched fused-Q8 MoE scratch (10 MiB Hq + 64 KiB task list) -> 516 serial launches -> 18 launches/layer!
        const max_batch_hq_tok: usize = 16384;
        const max_batch_tasks: usize = 4096;
        const hq_tok_bytes: usize = (g.feed_forward / 32) * 40;
        const macro_hq_dev: ?[*]u8 = if (self.device.moe_gu_batch_q8_k != null) (self.device.driver.allocDevice(max_batch_hq_tok * hq_tok_bytes, 64) catch null) else null;
        errdefer if (macro_hq_dev) |p| self.device.driver.freeMem(p);
        const macro_tasks_dev: ?[*]u8 = if (macro_hq_dev != null) (self.device.driver.allocDevice(max_batch_tasks * @sizeOf(gpu.MoeTileTask), 64) catch null) else null;
        errdefer if (macro_tasks_dev) |p| self.device.driver.freeMem(p);
        const macro_tasks_host_raw: ?[*]u8 = if (macro_tasks_dev != null) (self.device.driver.allocHost(max_batch_tasks * @sizeOf(gpu.MoeTileTask), 64) catch null) else null;
        errdefer if (macro_tasks_host_raw) |p| self.device.driver.freeMem(p);
        const batch_moe_ready = (macro_hq_dev != null and macro_tasks_dev != null and macro_tasks_host_raw != null);

        return .{
            .cap = cap,
            .host_ids_raw = host_ids_raw,
            .host_w_raw = host_w_raw,
            .macro_x_dev = macro_x_dev,
            .macro_inj_dev = macro_inj_dev,
            .gpu_macro_res = gpu_macro_res,
            .macro_x_raw = macro_x_raw,
            .macro_inj_raw = macro_inj_raw,
            .macro_upd_raw = macro_upd_raw,
            .macro_k_f16 = macro_k_f16,
            .macro_v_f16 = macro_v_f16,
            .macro_kv_ok = macro_kv_ok,
            .macro_hq_dev = macro_hq_dev,
            .macro_tasks_dev = macro_tasks_dev,
            .macro_tasks_host_raw = macro_tasks_host_raw,
            .batch_moe_ready = batch_moe_ready,
        };
    }

    pub fn deinit(ms: *MacroScratch, self: *Engine) void {
        if (ms.macro_tasks_host_raw) |p| self.device.driver.freeMem(p);
        if (ms.macro_tasks_dev) |p| self.device.driver.freeMem(p);
        if (ms.macro_hq_dev) |p| self.device.driver.freeMem(p);
        if (ms.macro_v_f16) |p| self.device.driver.freeMem(p);
        if (ms.macro_k_f16) |p| self.device.driver.freeMem(p);
        if (ms.macro_upd_raw) |p| self.device.driver.freeMem(p);
        if (ms.macro_inj_raw) |p| self.device.driver.freeMem(p);
        if (ms.macro_x_raw) |p| self.device.driver.freeMem(p);
        if (ms.macro_inj_dev) |p| self.device.driver.freeMem(p);
        if (ms.macro_x_dev) |p| self.device.driver.freeMem(p);
        self.device.driver.freeMem(ms.host_w_raw);
        self.device.driver.freeMem(ms.host_ids_raw);
    }
};

pub fn forwardPrefillMacro(self: *Engine, tokens: []const u32, want_logits: bool) !void {
    var ms = try MacroScratch.init(self, tokens.len);
    defer ms.deinit(self);
    return forwardPrefillMacroWithScratch(self, tokens, want_logits, &ms);
}

pub fn forwardPrefillMacroWithScratch(self: *Engine, tokens: []const u32, want_logits: bool, ms: *const MacroScratch) !void {
    const m = tokens.len;
    if (m == 0 or m > g.macro_prefill_max or m > ms.cap) return error.InvalidSettings;
    const pos0 = self.tokens.items.len;
    if (pos0 + m > self.context or pos0 + m > self.qsa_rows) return error.ContextFull;
    try self.tokens.ensureUnusedCapacity(self.alloc, m);

    const b = &self.batch;
    const f32_bytes = @sizeOf(f32);
    const act_tok_bytes: usize = (hidden / 32) * 40;
    const route_count = m * (g.routed + 1);

    const host_ids_raw = ms.host_ids_raw;
    const host_w_raw = ms.host_w_raw;
    const macro_x_dev = ms.macro_x_dev;
    const macro_inj_dev = ms.macro_inj_dev;
    const gpu_macro_res = ms.gpu_macro_res;
    const macro_x_raw = ms.macro_x_raw;
    const macro_inj_raw = ms.macro_inj_raw;
    const macro_upd_raw = ms.macro_upd_raw;
    const macro_k_f16 = ms.macro_k_f16;
    const macro_v_f16 = ms.macro_v_f16;
    const macro_kv_ok = ms.macro_kv_ok;
    const macro_hq_dev = ms.macro_hq_dev;
    const macro_tasks_dev = ms.macro_tasks_dev;
    const macro_tasks_host_raw = ms.macro_tasks_host_raw;
    const batch_moe_ready = ms.batch_moe_ready;
    const max_batch_hq_tok: usize = 16384;
    const max_batch_tasks: usize = 4096;

    const host_ids: []i32 = @as([*]i32, @ptrCast(@alignCast(host_ids_raw)))[0..route_count];
    const host_w: []f32 = @as([*]f32, @ptrCast(@alignCast(host_w_raw)))[0..route_count];

    const host_plef: [*]f32 = @ptrCast(@alignCast(b.host_ple.?));
    const host_descs: [*]gpu.Expert = @ptrCast(@alignCast(b.host_desc.?));
    const bucket_tok: [*]i32 = @ptrCast(@alignCast(b.host_bucket_tok.?));
    const bucket_w: [*]f32 = @ptrCast(@alignCast(b.host_bucket_w.?));

    const df_cap_start: usize = if (self.dflash != null and pos0 + m > self.dflash_tap_start)
        (if (self.dflash_tap_start > pos0) self.dflash_tap_start - pos0 else 0)
    else
        m;
    const df_cap_n: usize = m - df_cap_start;
    const df_pf_aux: ?[]f32 = if (df_cap_n > 0) try self.alloc.alloc(f32, df_cap_n * 5 * hidden) else null;
    defer if (df_pf_aux) |buf| self.alloc.free(buf);
    const df_sub_tmp: ?[]f32 = if (df_cap_n > 0) try self.alloc.alloc(f32, g.prefill_chunk * hidden) else null;
    defer if (df_sub_tmp) |buf| self.alloc.free(buf);

    const t_emb = self.embedding;
    const raw_emb = self.embedding_data;
    const emb_row = t_emb.ggml_type.rowBytes(hidden);
    if (gpu_macro_res) {
        // Stream initial embeddings into VRAM in prefill_chunk slices using pre-allocated b.host_x (0 extra Host USM!).
        const stage_x: []f32 = @as([*]f32, @ptrCast(@alignCast(b.host_x.?)))[0 .. g.prefill_chunk * residual];
        var e_off: usize = 0;
        while (e_off < m) {
            const em: usize = @min(g.prefill_chunk, m - e_off);
            for (0..em) |ti| {
                const tok_id = tokens[e_off + ti];
                if (tok_id >= g.vocab) return error.InvalidToken;
                const dst = stage_x[ti * residual ..][0..residual];
                if (self.vision_embeds) |ve| if (self.image_pad_id == tok_id and (self.vision_cursor + 1) * hidden <= ve.len) {
                    @memcpy(dst[0..hidden], ve[self.vision_cursor * hidden ..][0..hidden]);
                    self.vision_cursor += 1;
                } else {
                    quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
                } else {
                    quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
                }
                for (1..g.streams) |s| @memcpy(dst[s * hidden ..][0..hidden], dst[0..hidden]);
            }
            try self.device.driver.copySync(macro_x_dev.? + e_off * residual * f32_bytes, b.host_x.?, em * residual * f32_bytes);
            e_off += em;
        }
    } else {
        const macro_x: []f32 = @as([*]f32, @ptrCast(@alignCast(macro_x_raw.?)))[0 .. m * residual];
        for (tokens, 0..) |tok_id, ti| {
            if (tok_id >= g.vocab) return error.InvalidToken;
            const dst = macro_x[ti * residual ..][0..residual];
            if (self.vision_embeds) |ve| if (self.image_pad_id == tok_id and (self.vision_cursor + 1) * hidden <= ve.len) {
                @memcpy(dst[0..hidden], ve[self.vision_cursor * hidden ..][0..hidden]);
                self.vision_cursor += 1;
            } else {
                quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
            } else {
                quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
            }
            for (1..g.streams) |s| @memcpy(dst[s * hidden ..][0..hidden], dst[0..hidden]);
        }
    }

    var counts: [g.experts + 1]u16 = undefined;
    var offsets: [g.experts + 1]u32 = undefined;
    var any_l1_swap = false;
    const all_l2_pinned = (self.l2_ready and self.l2_cache.capacity > 0 and self.l2_cache.pinned_slots == self.l2_cache.capacity);
    const t_macro0 = Io.Clock.awake.now(self.io);
    var sum_a_ns: i128 = 0;
    var sum_b_ns: i128 = 0;
    var sum_c_ns: i128 = 0;
    var sum_gdn_ns: i128 = 0;
    var sum_qsa_ns: i128 = 0;

    for (0..g.layers) |l| {
        if (l > 0 and self.isCancelled()) {
            try self.device.driver.syncImm();
            return error.ClientDisconnected;
        }
        const layer = &self.layers[l];
        const ta0 = Io.Clock.awake.now(self.io);
        const diag_l = self.profile_detail and (l == 0 or l == 3);
        var d_h2d_ns: i128 = 0;
        var d_hc_ns: i128 = 0;
        var d_att_ns: i128 = 0;
        var d_post_ns: i128 = 0;
        var d_hc2_ns: i128 = 0;
        var d_rtr_ns: i128 = 0;
        var d_shg_ns: i128 = 0;
        var d_top_ns: i128 = 0;
        var d_qkv_ns: i128 = 0;
        var d_core1_ns: i128 = 0;
        var d_core2_ns: i128 = 0;
        var d_core3_ns: i128 = 0;
        var d_out_ns: i128 = 0;
        var s_off: usize = 0;
        while (s_off < m) {
            const sm: usize = @min(g.prefill_chunk, m - s_off);
            const sub_tokens = tokens[s_off..][0..sm];
            const sub_pos0 = pos0 + s_off;
            const td0 = if (diag_l) Io.Clock.awake.now(self.io) else ta0;

            const bx: [*]u8 = if (gpu_macro_res) macro_x_dev.? + s_off * residual * f32_bytes else b.x;
            const binj: [*]u8 = if (gpu_macro_res) macro_inj_dev.? + s_off * g.streams * f32_bytes else b.inject;
            if (!gpu_macro_res) {
                try self.device.driver.copyQueued(b.x, macro_x_raw.? + s_off * residual * f32_bytes, sm * residual * f32_bytes);
            }
            if (diag_l) {
                try self.device.driver.syncImm();
                d_h2d_ns += Io.Clock.awake.now(self.io).nanoseconds - td0.nanoseconds;
            }

            if (l == g.ple_layer) {
                const p = self.ple_weights;
                _ = sub_tokens;
                try self.readPleBatch(tokens, s_off, sm, pos0, host_plef);
                try self.device.driver.copyQueued(b.input, b.host_ple.?, sm * hidden * f32_bytes);
                try self.device.quantActBatched(b.input, b.act, sm, hidden);
                try self.device.gemmBatched(p.key, b.input, b.act, sm, hidden, b.gates, residual);
                try self.device.gemmBatched(p.value, b.input, b.act, sm, hidden, b.update, hidden);
                try self.device.plePostBatched(bx, b.gates, b.update, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, sub_pos0, sm);
            }

            const td1 = if (diag_l) Io.Clock.awake.now(self.io) else ta0;
            try self.mixBatchedQ8(layer.attn, bx, b.input, b.act, binj, sm);
            if (df_pf_aux) |aux_buf| {
                if (dflash_mod.tapIndex(l)) |tidx| {
                    if (s_off + sm > df_cap_start) {
                        try self.device.readBytes(std.mem.sliceAsBytes(df_sub_tmp.?[0 .. sm * hidden]), b.input);
                        const j0: usize = if (df_cap_start > s_off) df_cap_start - s_off else 0;
                        for (j0..sm) |jj| {
                            const dst_idx = (s_off + jj - df_cap_start) * (5 * hidden) + tidx * hidden;
                            @memcpy(aux_buf[dst_idx..][0..hidden], df_sub_tmp.?[jj * hidden ..][0..hidden]);
                        }
                    }
                }
            }
            if (diag_l) {
                try self.device.driver.syncImm();
                d_hc_ns += Io.Clock.awake.now(self.io).nanoseconds - td1.nanoseconds;
            }
            const t_att0 = Io.Clock.awake.now(self.io);
            switch (layer.attention) {
                .gdn => |w| {
                    try self.device.gemmBatched(w.qkv, b.input, b.act, sm, hidden, b.qkv, g.conv_width);
                    try self.device.gemmBatched(w.gate, b.input, b.act, sm, hidden, b.gate, g.value);
                    try self.device.gemmBatched(w.alpha, b.input, b.act, sm, hidden, b.decay, g.gdn_v_heads);
                    try self.device.gemmBatched(w.beta, b.input, b.act, sm, hidden, b.beta, g.gdn_v_heads);
                    var ts = t_att0;
                    if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_qkv_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                    const hist = self.dev.history + w.state * (g.conv_kernel - 1) * g.conv_width * f32_bytes;
                    const st_ptr = self.gdn_state + w.state * nstate * f32_bytes;
                    try self.device.gdnConvBatched(b.qkv, hist, w.conv_dev, sub_pos0, sm);
                    try self.device.gdnQkNormBatched(b.qkv, sm);
                    try self.device.gdnGatesBatched(w.a_dev, w.bias_dev, b.decay, b.beta, sm);
                    if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_core1_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                    try self.device.gdnStateChunked(st_ptr, b.qkv, b.decay, b.beta, b.gvalue, sm);
                    if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_core2_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                    try self.device.gdnPostBatched(b.gvalue, b.gate, w.norm_dev, sm);
                    try self.device.quantActBatched(b.gvalue, b.act, sm, g.value);
                    try self.device.gemmBatched(w.output, b.gvalue, b.act, sm, g.value, b.update, hidden);
                    if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_out_ns += n.nanoseconds - ts.nanoseconds; }
                },
                .qsa => |w| {
                    const qg_n = g.q_heads * 2 * g.head_dim;
                    const kv_n = g.kv_heads * g.head_dim;
                    try self.device.gemmBatched(w.q, b.input, b.act, sm, hidden, b.qkv, qg_n);
                    try self.device.gemmBatched(w.k, b.input, b.act, sm, hidden, b.k_tmp, kv_n);
                    try self.device.gemmBatched(w.v, b.input, b.act, sm, hidden, b.v_tmp, kv_n);
                    var ts = t_att0;
                    if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_qkv_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                    const kv = self.qsa_kv[w.state];
                    if (macro_kv_ok) {
                        const old_M_all = sealkv.sealedEnd(pos0);
                        try self.device.sealkvPrepStageStrided(b.qkv, b.k_tmp, b.v_tmp, w.q_norm_dev, w.k_norm_dev, b.gate, b.gvalue, macro_k_f16.?, macro_v_f16.?, sub_pos0, sm, m, s_off);
                        if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_core1_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                        try self.device.sealkvCausalPrefillStrided(kv, self.kv_layout, macro_k_f16.?, macro_v_f16.?, b.gate, b.gvalue, b.y, pos0, old_M_all, sm, m, s_off);
                        if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_core2_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                    } else {
                        const old_M = sealkv.sealedEnd(sub_pos0);
                        const new_M = sealkv.sealedEnd(sub_pos0 + sm);
                        try self.device.sealkvPrepStageBatched(b.qkv, b.k_tmp, b.v_tmp, w.q_norm_dev, w.k_norm_dev, b.gate, b.gvalue, b.kv_stage_k, b.kv_stage_v, sub_pos0, sm);
                        if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_core1_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                        try self.device.sealkvCausalPrefill(kv, self.kv_layout, b.kv_stage_k, b.kv_stage_v, b.gate, b.gvalue, b.y, sub_pos0, old_M, sm);
                        if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_core2_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                        if (new_M > old_M) {
                            try self.device.sealkvSealRange(kv, self.kv_layout, b.kv_stage_k, b.kv_stage_v, old_M, new_M, sub_pos0, sm);
                        }
                        try self.device.sealkvCopyStageToDense(b.kv_stage_k, b.kv_stage_v, kv, sub_pos0, sm, sm, new_M);
                        if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_core3_ns += n.nanoseconds - ts.nanoseconds; ts = n; }
                    }
                    try self.device.quantActBatched(b.y, b.act, sm, g.q_heads * g.head_dim);
                    try self.device.gemmBatched(w.output, b.y, b.act, sm, g.q_heads * g.head_dim, b.update, hidden);
                    if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_out_ns += n.nanoseconds - ts.nanoseconds; }
                },
            }
            if (diag_l) {
                try self.device.driver.syncImm();
                d_att_ns += Io.Clock.awake.now(self.io).nanoseconds - t_att0.nanoseconds;
            }
            if (g.isQsa(l)) sum_qsa_ns += Io.Clock.awake.now(self.io).nanoseconds - t_att0.nanoseconds else sum_gdn_ns += Io.Clock.awake.now(self.io).nanoseconds - t_att0.nanoseconds;
            const td2 = if (diag_l) Io.Clock.awake.now(self.io) else ta0;

            const act_dst = b.macro_act + s_off * act_tok_bytes;
            try self.scatterMixBatchedQ8(layer.ffn, bx, b.update, b.input, act_dst, binj, sm);
            var tp = td2;
            if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_hc2_ns += n.nanoseconds - tp.nanoseconds; tp = n; }
            try self.device.gemmBatched(layer.router, b.input, act_dst, sm, hidden, b.router_logits, g.experts);
            if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_rtr_ns += n.nanoseconds - tp.nanoseconds; tp = n; }
            try self.device.gemmBatched(layer.shared_gate, b.input, act_dst, sm, hidden, b.shared_gate, 1);
            if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_shg_ns += n.nanoseconds - tp.nanoseconds; tp = n; }
            try self.device.routerTop8Batched(b.router_logits, b.shared_gate, b.sel_ids, b.sel_w, sm);
            if (diag_l) { try self.device.driver.syncImm(); const n = Io.Clock.awake.now(self.io); d_top_ns += n.nanoseconds - tp.nanoseconds; tp = n; }

            const sub_rc = sm * (g.routed + 1);
            if (!gpu_macro_res) {
                try self.device.driver.copyQueued(macro_x_raw.? + s_off * residual * f32_bytes, b.x, sm * residual * f32_bytes);
                try self.device.driver.copyQueued(macro_inj_raw.? + s_off * g.streams * f32_bytes, b.inject, sm * g.streams * f32_bytes);
            }
            try self.device.driver.copyQueued(host_ids_raw + s_off * (g.routed + 1) * @sizeOf(i32), b.sel_ids, sub_rc * @sizeOf(i32));
            try self.device.driver.copyQueued(host_w_raw + s_off * (g.routed + 1) * f32_bytes, b.sel_w, sub_rc * f32_bytes);
            if (diag_l) {
                try self.device.driver.syncImm();
                d_post_ns += Io.Clock.awake.now(self.io).nanoseconds - td2.nanoseconds;
            }
            s_off += sm;
        }
        if (macro_kv_ok) {
            switch (layer.attention) {
                .qsa => |w| {
                    const kv = self.qsa_kv[w.state];
                    const old_M_all = sealkv.sealedEnd(pos0);
                    const new_M_all = sealkv.sealedEnd(pos0 + m);
                    const ts_seal = if (diag_l) blk_s: {
                        try self.device.driver.syncImm();
                        break :blk_s Io.Clock.awake.now(self.io);
                    } else ta0;
                    if (new_M_all > old_M_all) {
                        try self.device.sealkvSealRange(kv, self.kv_layout, macro_k_f16.?, macro_v_f16.?, old_M_all, new_M_all, pos0, m);
                    }
                    try self.device.sealkvCopyStageToDense(macro_k_f16.?, macro_v_f16.?, kv, pos0, m, m, new_M_all);
                    if (diag_l) {
                        try self.device.driver.syncImm();
                        const dt_s = Io.Clock.awake.now(self.io).nanoseconds - ts_seal.nanoseconds;
                        d_core3_ns += dt_s;
                        d_att_ns += dt_s;
                    }
                },
                .gdn => {},
            }
        }
        try self.device.driver.syncImm();
        if (diag_l) {
            std.debug.print("[macro-diag] L{d}({s}): h2d={d:.1}ms hc_att={d:.1}ms attn={d:.1}ms (qkv={d:.1} c1={d:.1} c2={d:.1} c3={d:.1} out={d:.1}) hc_ffn+d2h={d:.1}ms (hc2={d:.1} rtr={d:.1}[{s}] shg={d:.1}[{s}] top={d:.1})\n", .{
                l, if (g.isQsa(l)) "QSA" else "GDN",
                @as(f64, @floatFromInt(d_h2d_ns)) / 1e6,
                @as(f64, @floatFromInt(d_hc_ns)) / 1e6,
                @as(f64, @floatFromInt(d_att_ns)) / 1e6,
                @as(f64, @floatFromInt(d_qkv_ns)) / 1e6,
                @as(f64, @floatFromInt(d_core1_ns)) / 1e6,
                @as(f64, @floatFromInt(d_core2_ns)) / 1e6,
                @as(f64, @floatFromInt(d_core3_ns)) / 1e6,
                @as(f64, @floatFromInt(d_out_ns)) / 1e6,
                @as(f64, @floatFromInt(d_post_ns)) / 1e6,
                @as(f64, @floatFromInt(d_hc2_ns)) / 1e6,
                @as(f64, @floatFromInt(d_rtr_ns)) / 1e6, @tagName(@as(gguf.GgmlType, @fromBackingInt(@intCast(layer.router.codec)))),
                @as(f64, @floatFromInt(d_shg_ns)) / 1e6, @tagName(@as(gguf.GgmlType, @fromBackingInt(@intCast(layer.shared_gate.codec)))),
                @as(f64, @floatFromInt(d_top_ns)) / 1e6,
            });
        }
        const tb0 = Io.Clock.awake.now(self.io);
        sum_a_ns += tb0.nanoseconds - ta0.nanoseconds;

        try self.device.driver.fillZero(self.device.driver.imm_compute, b.macro_update, m * hidden * f32_bytes);

        @memset(&counts, 0);
        for (0..route_count) |ri| counts[@intCast(host_ids[ri])] += 1;
        var cursor: u32 = 0;
        for (0..g.experts + 1) |e| {
            offsets[e] = cursor;
            cursor += counts[e];
        }
        var fill = offsets;
        for (0..m) |ti| {
            for (0..g.routed + 1) |k| {
                const idx = ti * (g.routed + 1) + k;
                const eid: usize = @intCast(host_ids[idx]);
                const dst_i = fill[eid];
                fill[eid] += 1;
                bucket_tok[dst_i] = @intCast(ti);
                bucket_w[dst_i] = host_w[idx];
            }
        }

        const lay = layer.cache.layout;
        var res_list: [g.experts]u16 = undefined;
        var n_res: usize = 0;
        var miss_list: [g.experts]u16 = undefined;
        var miss_dst: [g.experts][*]u8 = undefined;
        var miss_is_stage: [g.experts]bool = undefined;
        var n_miss: usize = 0;
        const gu_codec: gguf.GgmlType = if (lay.codec[0] == lay.codec[1]) lay.codec[0] else .f32;
        const dn_codec: gguf.GgmlType = lay.codec[2];
        const sh_gu_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.gate.codec));
        const sh_dn_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.down.codec));

        var order: [g.experts]u16 = undefined;
        var n_active: usize = 0;
        for (0..g.experts) |e| {
            if (counts[e] > 0) {
                order[n_active] = @intCast(e);
                n_active += 1;
            }
        }
        for (1..n_active) |ii| {
            const key = order[ii];
            var jj = ii;
            while (jj > 0 and counts[order[jj - 1]] < counts[key]) : (jj -= 1) order[jj] = order[jj - 1];
            order[jj] = key;
        }

        // Two-stage L1 VRAM warmup swap (zero extra H2D bytes!):
        // - swaps0 (up to 16): unused L1 slots (counts == 0) -> D2H before res_list, H2D in burst 0!
        // - swaps1 (up to 16): next coldest L1 slots (remaining counts == 0 or lowest counts) -> D2H after res_list finishes, H2D in final bursts!
        const L1Swap = struct { slot: u16, cold_e: u16, hot_e: u16 };
        var swaps0: [stage_batch]L1Swap = undefined;
        var n_sw0: usize = 0;
        var swaps1: [stage_batch]L1Swap = undefined;
        var n_sw1: usize = 0;

        // First collect resident and miss lists (preserving descending counts order)
        var raw_miss: [g.experts]u16 = undefined;
        var n_raw_miss: usize = 0;
        for (order[0..n_active]) |eu16| {
            const e: usize = eu16;
            if (layer.cache.slotOf(e)) |slot| {
                const base = layer.cache.memory + @as(usize, slot) * lay.stride;
                host_descs[e] = .{
                    .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                    .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                    .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                    .scale = 1.0,
                };
                res_list[n_res] = eu16;
                n_res += 1;
            } else {
                raw_miss[n_raw_miss] = eu16;
                n_raw_miss += 1;
            }
        }

        // Select up to 16 zero-count L1 victims for swaps0 + up to 16 coldest L1 victims for swaps1
        const can_swap = (all_l2_pinned and !self.all_experts_resident and m >= 256 and layer.cache.ways > 0 and b.host_stage[0] != null and b.host_stage[1] != null);
        if (can_swap and n_raw_miss > 0) {
            var cold_ways: [g.experts]u16 = undefined;
            var n_ways: usize = 0;
            for (0..layer.cache.ways) |way| {
                const owner = layer.cache.owner[way];
                if (owner < g.experts) {
                    cold_ways[n_ways] = @intCast(way);
                    n_ways += 1;
                }
            }
            // Insertion sort L1 ways by ascending counts[owner]
            for (1..n_ways) |ii| {
                const key = cold_ways[ii];
                const kc = counts[layer.cache.owner[key]];
                var jj = ii;
                while (jj > 0 and counts[layer.cache.owner[cold_ways[jj - 1]]] > kc) : (jj -= 1) cold_ways[jj] = cold_ways[jj - 1];
                cold_ways[jj] = key;
            }
            var wi: usize = 0;
            var mi: usize = 0;
            // Stage-0 swaps: strictly counts[owner] == 0 (never read by res_list!)
            while (n_sw0 < stage_batch and wi < n_ways and mi < n_raw_miss) {
                const way = cold_ways[wi];
                const cold_e = layer.cache.owner[way];
                if (counts[cold_e] != 0) break;
                const hot_e = raw_miss[mi];
                mi += 1;
                if (self.l2_cache.peekPinned(l, hot_e) == null) continue;
                swaps0[n_sw0] = .{ .slot = way, .cold_e = cold_e, .hot_e = hot_e };
                n_sw0 += 1;
                wi += 1;
            }
            // Stage-1 swaps: remaining coldest L1 slots where counts[hot] > counts[cold] (only when enough misses to sit in tail burst!)
            if (n_raw_miss >= 2 * stage_batch) {
                while (n_sw1 < stage_batch and wi < n_ways and mi < n_raw_miss) {
                    const way = cold_ways[wi];
                    const cold_e = layer.cache.owner[way];
                    const hot_e = raw_miss[mi];
                    if (counts[hot_e] <= counts[cold_e]) break;
                    mi += 1;
                    if (self.l2_cache.peekPinned(l, hot_e) == null) continue;
                    swaps1[n_sw1] = .{ .slot = way, .cold_e = cold_e, .hot_e = hot_e };
                    n_sw1 += 1;
                    wi += 1;
                }
            }
        }

        // Build final miss_list order: [swaps0 (burst 0)] ++ [normal stage misses] ++ [swaps1 (tail bursts)]
        var is_sw1_e: [g.experts]bool = @splat(false);
        var is_sw0_e: [g.experts]bool = @splat(false);
        for (swaps0[0..n_sw0]) |sw| is_sw0_e[sw.hot_e] = true;
        for (swaps1[0..n_sw1]) |sw| is_sw1_e[sw.hot_e] = true;

        for (swaps0[0..n_sw0]) |sw| {
            const e: usize = sw.hot_e;
            const base = layer.cache.memory + @as(usize, sw.slot) * lay.stride;
            host_descs[e] = .{
                .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                .scale = 1.0,
            };
            miss_list[n_miss] = sw.hot_e;
            miss_dst[n_miss] = base;
            miss_is_stage[n_miss] = false;
            n_miss += 1;
        }
        for (raw_miss[0..n_raw_miss]) |eu16| {
            if (is_sw0_e[eu16] or is_sw1_e[eu16]) continue;
            const e: usize = eu16;
            var free_slot: ?u16 = null;
            for (0..layer.cache.ways) |way| {
                if (layer.cache.owner[way] == std.math.maxInt(u16)) {
                    free_slot = @intCast(way);
                    break;
                }
            }
            const is_st = (free_slot == null);
            const base: [*]u8 = if (free_slot) |slot| blk: {
                layer.cache.owner[slot] = eu16;
                layer.cache.map[e] = slot;
                layer.cache.tick +%= 1;
                layer.cache.stamps[slot] = layer.cache.tick;
                break :blk layer.cache.memory + @as(usize, slot) * lay.stride;
            } else blk: {
                const grp = n_miss / stage_batch;
                const sub = n_miss % stage_batch;
                break :blk b.moe_stage[grp & 1] + sub * lay.stride;
            };
            host_descs[e] = .{
                .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                .scale = 1.0,
            };
            miss_list[n_miss] = eu16;
            miss_dst[n_miss] = base;
            miss_is_stage[n_miss] = is_st;
            n_miss += 1;
        }
        const sw1_start_mi: usize = n_miss;
        for (swaps1[0..n_sw1]) |sw| {
            const e: usize = sw.hot_e;
            const base = layer.cache.memory + @as(usize, sw.slot) * lay.stride;
            host_descs[e] = .{
                .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                .scale = 1.0,
            };
            miss_list[n_miss] = sw.hot_e;
            miss_dst[n_miss] = base;
            miss_is_stage[n_miss] = false;
            n_miss += 1;
        }
        host_descs[g.experts] = layer.shared;

        try self.device.driver.copyQueued(b.moe_tok_ids, b.host_bucket_tok.?, route_count * @sizeOf(i32));
        try self.device.driver.copyQueued(b.moe_tok_w, b.host_bucket_w.?, route_count * f32_bytes);
        try self.device.driver.copyQueued(b.moe_desc, b.host_desc.?, (g.experts + 1) * @sizeOf(gpu.Expert));

        // Enqueue full-duplex D2H of swaps0 (counts == 0) on imm_copy BEFORE res_list (zero hazard!)
        if (n_sw0 > 0) {
            for (0..n_sw0) |k| {
                const ev_dst = b.host_stage[0].? + k * lay.stride;
                const vram_src = layer.cache.memory + @as(usize, swaps0[k].slot) * lay.stride;
                try self.device.driver.copyAsyncDirect(ev_dst, vram_src, lay.stride);
            }
            try self.device.driver.signalCopyDone(16);
        }

        const n_bursts = (n_miss + stage_batch - 1) / stage_batch;
        const use_batch_moe = (batch_moe_ready and gpu.Gpu.supportsBatchMoe(lay.codec[0], lay.codec[1], lay.codec[2]));
        const batch_shared = (use_batch_moe and sh_gu_codec == gu_codec and sh_dn_codec == dn_codec);

        const BatchSpan = struct { task_off: usize, n_tiles: usize };
        var res_spans: [8]BatchSpan = undefined;
        var n_res_spans: usize = 0;
        var burst_spans: [16][4]BatchSpan = undefined;
        var n_burst_spans: [16]usize = @splat(0);
        var total_tasks: usize = 0;
        var batch_overflow = false;

        if (use_batch_moe) {
            const tasks_host: [*]gpu.MoeTileTask = @ptrCast(@alignCast(macro_tasks_host_raw.?));
            // 1. Pack shared (if q4_xe2) + res_list into 1..8 spans fitting max_batch_hq_tok
            var cur_hq: usize = 0;
            var span_start: usize = total_tasks;
            const add_expert = struct {
                fn run(
                    eid: usize,
                    e_nt: usize,
                    e_off: usize,
                    th: [*]gpu.MoeTileTask,
                    tot: *usize,
                    hq_cur: *usize,
                    sp_start: *usize,
                    spans: []BatchSpan,
                    n_sp: *usize,
                    ovf: *bool,
                ) void {
                    var toff: usize = 0;
                    while (toff < e_nt) {
                        const tc: usize = @min(@as(usize, 32), e_nt - toff);
                        if (hq_cur.* + tc > max_batch_hq_tok) {
                            if (n_sp.* >= spans.len) { ovf.* = true; return; }
                            spans[n_sp.*] = .{ .task_off = sp_start.*, .n_tiles = tot.* - sp_start.* };
                            n_sp.* += 1;
                            sp_start.* = tot.*;
                            hq_cur.* = 0;
                        }
                        if (tot.* >= max_batch_tasks) { ovf.* = true; return; }
                        th[tot.*] = .{
                            .expert_id = @intCast(eid),
                            .tok_off = @intCast(e_off + toff),
                            .t_cnt = @intCast(tc),
                            .hq_off = @intCast(hq_cur.*),
                        };
                        tot.* += 1;
                        hq_cur.* += tc;
                        toff += tc;
                    }
                }
            }.run;

            if (batch_shared and counts[g.experts] > 0) {
                add_expert(g.experts, counts[g.experts], offsets[g.experts], tasks_host, &total_tasks, &cur_hq, &span_start, &res_spans, &n_res_spans, &batch_overflow);
            }
            for (res_list[0..n_res]) |eu16| {
                add_expert(eu16, counts[eu16], offsets[eu16], tasks_host, &total_tasks, &cur_hq, &span_start, &res_spans, &n_res_spans, &batch_overflow);
            }
            if (total_tasks > span_start) {
                if (n_res_spans < res_spans.len) {
                    res_spans[n_res_spans] = .{ .task_off = span_start, .n_tiles = total_tasks - span_start };
                    n_res_spans += 1;
                } else batch_overflow = true;
            }
            // 2. Pack each miss burst into 1..4 spans
            for (0..@min(n_bursts, 16)) |bi| {
                cur_hq = 0;
                span_start = total_tasks;
                const sc = bi * stage_batch;
                const ec: usize = @min(sc + stage_batch, n_miss);
                for (sc..ec) |mi| {
                    const e: usize = miss_list[mi];
                    add_expert(e, counts[e], offsets[e], tasks_host, &total_tasks, &cur_hq, &span_start, &burst_spans[bi], &n_burst_spans[bi], &batch_overflow);
                }
                if (total_tasks > span_start) {
                    if (n_burst_spans[bi] < burst_spans[bi].len) {
                        burst_spans[bi][n_burst_spans[bi]] = .{ .task_off = span_start, .n_tiles = total_tasks - span_start };
                        n_burst_spans[bi] += 1;
                    } else batch_overflow = true;
                }
            }
            if (n_bursts > 16) batch_overflow = true;
            if (!batch_overflow and total_tasks > 0) {
                try self.device.driver.copyQueued(macro_tasks_dev.?, macro_tasks_host_raw.?, total_tasks * @sizeOf(gpu.MoeTileTask));
            }
        }
        const do_batch_moe = (use_batch_moe and !batch_overflow);

        var d_stage_ns: i128 = 0;
        var d_wait_ns: i128 = 0;
        var d_enq_ns: i128 = 0;

        // Enqueue shared + VRAM-resident experts on imm_compute FIRST (async), then immediately
        // stage burst 0 on imm_copy so PCIe DMA overlaps 100% with resident MoE compute!
        const tb_res0 = if (diag_l) Io.Clock.awake.now(self.io) else tb0;
        if (!do_batch_moe or !batch_shared) {
            const total_nt: usize = counts[g.experts];
            const base_off: usize = offsets[g.experts];
            const dptr = b.moe_desc + g.experts * @sizeOf(gpu.Expert);
            var toff: usize = 0;
            while (toff < total_nt) {
                const nt: usize = @min(g.prefill_chunk, total_nt - toff);
                const tptr = b.moe_tok_ids + (base_off + toff) * @sizeOf(i32);
                const wptr = b.moe_tok_w + (base_off + toff) * f32_bytes;
                try self.device.moeGroupedGu(dptr, b.macro_act, tptr, nt, b.moe_hidden, sh_gu_codec);
                try self.device.quantActBatched(b.moe_hidden, b.act2, nt, g.feed_forward);
                try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, nt, b.macro_update, sh_dn_codec);
                toff += nt;
            }
        }
        if (do_batch_moe) {
            for (res_spans[0..n_res_spans]) |sp| {
                const tdev = macro_tasks_dev.? + sp.task_off * @sizeOf(gpu.MoeTileTask);
                try self.device.moeBatch(b.moe_desc, b.macro_act, b.moe_tok_ids, b.moe_tok_w, tdev, sp.n_tiles, macro_hq_dev.?, b.macro_update, lay.codec[0], lay.codec[1], dn_codec);
            }
        } else {
            for (res_list[0..n_res]) |eu16| {
                const e: usize = eu16;
                const total_nt: usize = counts[e];
                const base_off: usize = offsets[e];
                const dptr = b.moe_desc + e * @sizeOf(gpu.Expert);
                var toff: usize = 0;
                while (toff < total_nt) {
                    const nt: usize = @min(g.prefill_chunk, total_nt - toff);
                    const tptr = b.moe_tok_ids + (base_off + toff) * @sizeOf(i32);
                    const wptr = b.moe_tok_w + (base_off + toff) * f32_bytes;
                    try self.device.moeGroupedGu(dptr, b.macro_act, tptr, nt, b.moe_hidden, gu_codec);
                    try self.device.quantActBatched(b.moe_hidden, b.act2, nt, g.feed_forward);
                    try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, nt, b.macro_update, dn_codec);
                    toff += nt;
                }
            }
        }
        if (n_sw1 > 0) {
            try self.device.driver.signalComputeDone(17);
        }
        if (n_bursts > 0) {
            const ts0 = if (diag_l) Io.Clock.awake.now(self.io) else tb0;
            const end0: usize = @min(stage_batch, n_miss);
            try self.stageExpertsBurst(layer, l, miss_list[0..end0], miss_dst[0..end0], miss_is_stage[0..end0], b.host_stage[0].?, b.moe_stage[0], 0);
            if (diag_l) d_stage_ns += Io.Clock.awake.now(self.io).nanoseconds - ts0.nanoseconds;
        }
        const tb_res1 = if (diag_l) Io.Clock.awake.now(self.io) else tb0;

        // When all L2 slots are pinned, host_stage is never touched by bursts -> pure GPU-side event sync (0 host waits!).
        const gpu_only_pipe = (all_l2_pinned and n_bursts <= 16);
        for (0..n_bursts) |bi| {
            const cur = bi & 1;
            const nxt = cur ^ 1;
            const cur_ev = if (gpu_only_pipe) bi else cur;
            try self.device.driver.waitCopyOnCompute(cur_ev);
            const te0 = if (diag_l) Io.Clock.awake.now(self.io) else tb0;
            if (do_batch_moe) {
                for (burst_spans[bi][0..n_burst_spans[bi]]) |sp| {
                    const tdev = macro_tasks_dev.? + sp.task_off * @sizeOf(gpu.MoeTileTask);
                    try self.device.moeBatch(b.moe_desc, b.macro_act, b.moe_tok_ids, b.moe_tok_w, tdev, sp.n_tiles, macro_hq_dev.?, b.macro_update, lay.codec[0], lay.codec[1], dn_codec);
                }
            } else {
                const start_c = bi * stage_batch;
                const end_c: usize = @min(start_c + stage_batch, n_miss);
                for (start_c..end_c) |mi| {
                    const e: usize = miss_list[mi];
                    const total_nt: usize = counts[e];
                    const base_off: usize = offsets[e];
                    const dptr = b.moe_desc + e * @sizeOf(gpu.Expert);
                    var toff: usize = 0;
                    while (toff < total_nt) {
                        const nt: usize = @min(g.prefill_chunk, total_nt - toff);
                        const tptr = b.moe_tok_ids + (base_off + toff) * @sizeOf(i32);
                        const wptr = b.moe_tok_w + (base_off + toff) * f32_bytes;
                        try self.device.moeGroupedGu(dptr, b.macro_act, tptr, nt, b.moe_hidden, gu_codec);
                        try self.device.quantActBatched(b.moe_hidden, b.act2, nt, g.feed_forward);
                        try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, nt, b.macro_update, dn_codec);
                        toff += nt;
                    }
                }
            }
            if (bi + 2 < n_bursts) try self.device.driver.signalComputeDone(cur_ev);
            if (diag_l) d_enq_ns += Io.Clock.awake.now(self.io).nanoseconds - te0.nanoseconds;

            if (bi + 1 < n_bursts) {
                const tw0 = if (diag_l) Io.Clock.awake.now(self.io) else tb0;
                if (gpu_only_pipe) {
                    if (bi >= 1) try self.device.driver.waitComputeOnCopy(bi - 1);
                } else if (bi >= 1) {
                    try self.device.driver.waitCopyDoneHost(nxt);
                    try self.device.driver.waitComputeOnCopy(nxt);
                }
                const ts1 = if (diag_l) Io.Clock.awake.now(self.io) else tb0;
                if (diag_l) d_wait_ns += ts1.nanoseconds - tw0.nanoseconds;
                const start_n = (bi + 1) * stage_batch;
                const end_n: usize = @min(start_n + stage_batch, n_miss);
                // Before the first burst that overwrites any swaps1 L1 slot, wait for res_list (event 17) & D2H swaps1!
                if (n_sw1 > 0 and (bi + 1) == (sw1_start_mi / stage_batch)) {
                    try self.device.driver.waitComputeOnCopy(17);
                    for (0..n_sw1) |k| {
                        const ev_dst = b.host_stage[1].? + k * lay.stride;
                        const vram_src = layer.cache.memory + @as(usize, swaps1[k].slot) * lay.stride;
                        try self.device.driver.copyAsyncDirect(ev_dst, vram_src, lay.stride);
                    }
                }
                const nxt_ev = if (gpu_only_pipe) (bi + 1) else nxt;
                try self.stageExpertsBurst(layer, l, miss_list[start_n..end_n], miss_dst[start_n..end_n], miss_is_stage[start_n..end_n], b.host_stage[nxt].?, b.moe_stage[nxt], nxt_ev);
                if (diag_l) d_stage_ns += Io.Clock.awake.now(self.io).nanoseconds - ts1.nanoseconds;
            }
        }
        // Complete swaps0 (burst 0) on CPU while GPU finishes bursts 1..n_bursts-1!
        if (n_sw0 > 0) {
            try self.device.driver.waitCopyDoneHost(0);
            for (0..n_sw0) |k| {
                const sw = swaps0[k];
                const ev_dst = b.host_stage[0].? + k * lay.stride;
                layer.cache.owner[sw.slot] = sw.hot_e;
                layer.cache.map[sw.cold_e] = std.math.maxInt(u16);
                layer.cache.map[sw.hot_e] = sw.slot;
                layer.cache.tick +%= 1;
                layer.cache.stamps[sw.slot] = layer.cache.tick;
                self.l2_cache.evictIfPresent(l, sw.hot_e);
                self.l2_cache.installEvicted(l, sw.cold_e, ev_dst[0..lay.stride]);
            }
            any_l1_swap = true;
        }
        const tc0 = Io.Clock.awake.now(self.io);
        sum_b_ns += tc0.nanoseconds - tb0.nanoseconds;
        if (diag_l) {
            try self.device.driver.syncImm();
            const tb_end = Io.Clock.awake.now(self.io);
            std.debug.print("[macro-moe]  L{d}: setup={d:.1}ms res({d})={d:.1}ms miss({d}, bursts={d}, gu={s}, dn={s})={d:.1}ms (stage={d:.1} wait={d:.1} enq={d:.1} tail_gpu={d:.1})\n", .{
                l,
                @as(f64, @floatFromInt(tb_res0.nanoseconds - tb0.nanoseconds)) / 1e6,
                n_res,
                @as(f64, @floatFromInt(tb_res1.nanoseconds - tb_res0.nanoseconds)) / 1e6,
                n_miss, n_bursts, @tagName(gu_codec), @tagName(dn_codec),
                @as(f64, @floatFromInt(tb_end.nanoseconds - tb_res1.nanoseconds)) / 1e6,
                @as(f64, @floatFromInt(d_stage_ns)) / 1e6,
                @as(f64, @floatFromInt(d_wait_ns)) / 1e6,
                @as(f64, @floatFromInt(d_enq_ns)) / 1e6,
                @as(f64, @floatFromInt(tb_end.nanoseconds - tc0.nanoseconds)) / 1e6,
            });
        }

        if (gpu_macro_res) {
            try self.device.hcScatterBatched(macro_x_dev.?, b.macro_update, macro_inj_dev.?, m);
            try self.device.driver.syncImm();
        } else {
            try self.device.driver.copySync(macro_upd_raw.?, b.macro_update, m * hidden * f32_bytes);
            const mx_ptr: [*]f32 = @ptrCast(@alignCast(macro_x_raw.?));
            const mu_ptr: [*]f32 = @ptrCast(@alignCast(macro_upd_raw.?));
            const mi_ptr: [*]f32 = @ptrCast(@alignCast(macro_inj_raw.?));
            self.cpu_pool.parallelHcScatter(mx_ptr, mu_ptr, mi_ptr, m);
        }
        // Complete swaps1 (tail bursts) now that syncImm guarantees all D2H & H2D are finished!
        if (n_sw1 > 0) {
            for (0..n_sw1) |k| {
                const sw = swaps1[k];
                const ev_dst = b.host_stage[1].? + k * lay.stride;
                layer.cache.owner[sw.slot] = sw.hot_e;
                layer.cache.map[sw.cold_e] = std.math.maxInt(u16);
                layer.cache.map[sw.hot_e] = sw.slot;
                layer.cache.tick +%= 1;
                layer.cache.stamps[sw.slot] = layer.cache.tick;
                self.l2_cache.evictIfPresent(l, sw.hot_e);
                self.l2_cache.installEvicted(l, sw.cold_e, ev_dst[0..lay.stride]);
            }
            any_l1_swap = true;
        }
        sum_c_ns += Io.Clock.awake.now(self.io).nanoseconds - tc0.nanoseconds;

        if (self.profile_detail) {
            if ((l + 1) % 10 == 0 or l + 1 == g.layers) {
                ui.clearLine();
                const dt_s = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t_macro0.nanoseconds)) / 1e9;
                const eff_tok = @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(l + 1)) / @as(f64, @floatFromInt(g.layers));
                std.debug.print("[macro-prefill] layer {d}/{d} ({d:.1}s | ~{d:.0} tok/s) [A={d:.1}s (gdn={d:.1} qsa={d:.1}) B={d:.1}s C={d:.1}s]\n", .{
                    l + 1, g.layers, dt_s, if (dt_s > 0) eff_tok / dt_s else 0,
                    @as(f64, @floatFromInt(sum_a_ns)) / 1e9,
                    @as(f64, @floatFromInt(sum_gdn_ns)) / 1e9,
                    @as(f64, @floatFromInt(sum_qsa_ns)) / 1e9,
                    @as(f64, @floatFromInt(sum_b_ns)) / 1e9,
                    @as(f64, @floatFromInt(sum_c_ns)) / 1e9,
                });
            }
        } else if ((l & 1) == 1 or l + 1 == g.layers) {
            const now_ns = Io.Clock.awake.now(self.io).nanoseconds;
            const chunk_done: usize = (m * (l + 1)) / g.layers;
            const global_done = self.prefill_base_off + chunk_done;
            const global_tot = if (self.prefill_total_new > 0) self.prefill_total_new else m;
            const base_ns = if (self.prefill_start_ns != 0) self.prefill_start_ns else t_macro0.nanoseconds;
            const dt_s = @as(f64, @floatFromInt(now_ns - base_ns)) / 1e9;
            const tps = if (dt_s > 0) @as(f64, @floatFromInt(global_done)) / dt_s else 0.0;
            ui.updatePrefill(@min(global_done, global_tot), global_tot, tps, l);
        }
    }

        if (any_l1_swap) try self.syncSlotMap();
    if (want_logits) {
        if (gpu_macro_res) {
            try self.device.driver.copyQueued(self.dev.x, macro_x_dev.? + (m - 1) * residual * f32_bytes, residual * f32_bytes);
        } else {
            const macro_x_last: []const f32 = @as([*]const f32, @ptrCast(@alignCast(macro_x_raw.?)))[(m - 1) * residual ..][0..residual];
            try self.device.uploadBytes(self.dev.x, std.mem.sliceAsBytes(macro_x_last));
        }
        if (self.mtp) |m_mtp| {
            try self.device.driver.copyQueued(m_mtp.last_h_dev, self.dev.x, residual * f32_bytes);
            m_mtp.has_h = true;
        }
        try self.mixDevice(self.head, self.dev.x, self.dev.input, self.dev.inject);
        try self.device.quantAct(self.dev.input, hidden);
        const head_codec: gguf.GgmlType = @fromBackingInt(@intCast(self.output.codec));
        if (head_codec == .q6_k or head_codec == .q4_xe2 or head_codec == .q8_xe2)
            try self.device.projectHead(self.output, hidden, g.vocab, self.device.result)
        else
            try self.device.projectAct(self.output, self.dev.input, hidden, self.device.result, g.vocab);
        try self.device.readBytes(std.mem.sliceAsBytes(self.logits), self.device.result);
    } else {
        try self.device.driver.syncImm();
    }
    if (df_pf_aux) |aux_buf| {
        const df = self.dflash.?;
        var c_off: usize = 0;
        while (c_off < df_cap_n) {
            const cm: usize = @min(dflash_mod.DFlash2.max_ctx_chunk, df_cap_n - c_off);
            try self.device.uploadBytes(self.dflash_aux_dev.?, std.mem.sliceAsBytes(aux_buf[c_off * 5 * hidden ..][0 .. cm * 5 * hidden]));
            try df.appendContextKV(self.dflash_aux_dev.?, pos0 + df_cap_start + c_off, cm);
            c_off += cm;
        }
    }
    self.tokens.appendSliceAssumeCapacity(tokens);
}
