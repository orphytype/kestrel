const std = @import("std");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const pack = @import("pack.zig");
const quant = @import("quant_cpu.zig");
const gpu = @import("gpu.zig");
const kvq = @import("kvq.zig");
const sealkv = @import("sealkv.zig");
const cpu_moe = @import("cpu_moe.zig");
const direct_io = @import("direct_io.zig");
const engine_mod = @import("engine.zig");
const Engine = engine_mod.Engine;
const Promotion = engine_mod.Promotion;
const dflash_mod = engine_mod.dflash_mod;
const hidden = g.hidden;
const residual = g.residual;
const nstate = g.value * g.state_dim;
const qsa_kv_row_bytes = engine_mod.qsa_kv_row_bytes;
const stage_batch = engine_mod.stage_batch;

pub fn verifyBlock(self: *Engine, block: []const u32) !void {
    return verifyBlockEx(self, block, false);
}

pub fn verifyBlockFullLogits(self: *Engine, block: []const u32) !void {
    return verifyBlockEx(self, block, true);
}

fn verifyBlockEx(self: *Engine, block: []const u32, want_full_logits: bool) !void {
    const m = block.len;
    if (m == 0 or m > dflash_mod.block_size) return error.InvalidSettings;
    const pos0 = self.tokens.items.len;
    if (pos0 + m > self.context or pos0 + m > self.qsa_rows) return error.ContextFull;
    try self.tokens.ensureUnusedCapacity(self.alloc, m);
    const b = &self.batch;
    const f32_bytes = @sizeOf(f32);

    if (self.pending.items.len > 0) {
        try self.device.driver.copyBatchWait();
        for (self.pending.items) |p| {
            const lc = &self.layers[p.layer].cache;
            if (lc.owner[p.slot] == std.math.maxInt(u16) and lc.map[p.expert] == std.math.maxInt(u16)) {
                lc.owner[p.slot] = p.expert;
                lc.map[p.expert] = p.slot;
                lc.tick +%= 1;
                lc.stamps[p.slot] = lc.tick;
                const freed_slot = self.l2_cache.evictAndGetSlot(p.layer, p.expert);
                if (p.evicted != std.math.maxInt(u16)) {
                    if (self.batch.host_stage[1]) |hs1| {
                        const ev_bytes = (hs1 + @as(usize, p.stage_idx) * self.max_slot_stride)[0..lc.layout.stride];
                        self.l2_cache.installEvictedAt(p.layer, p.evicted, ev_bytes, freed_slot);
                    }
                }
            }
        }
        self.pending.clearRetainingCapacity();
    }

    try self.device.driver.copyQueued(self.verify_gdn_state.?, self.gdn_state, g.gdn_layers * nstate * f32_bytes);
    try self.device.driver.copyQueued(self.verify_gdn_hist.?, self.dev.history, g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32_bytes);
    try self.device.driver.copyQueued(self.verify_ple_hist.?, self.ple_history_dev, (g.conv_kernel - 1) * g.ple_order * residual * f32_bytes);

    const host_xf: [*]f32 = @ptrCast(@alignCast(b.host_x.?));
    const host_plef: [*]f32 = @ptrCast(@alignCast(b.host_ple.?));
    const host_descs: [*]gpu.Expert = @ptrCast(@alignCast(b.host_desc.?));
    const bucket_tok: [*]i32 = @ptrCast(@alignCast(b.host_bucket_tok.?));
    const bucket_w: [*]f32 = @ptrCast(@alignCast(b.host_bucket_w.?));
    const host_tasks: [*]gpu.MoeTileTask = @ptrCast(@alignCast(self.verify_tasks_pin.?));
    const act_host_bytes = m * (hidden / 32) * @sizeOf(quant.ActQ8_32Cpu);
    const act_xq: [*]const quant.ActQ8_32Cpu = @ptrCast(@alignCast(self.verify_act_pin.?));

    const t_emb = self.embedding;
    const raw_emb = self.embedding_data;
    const emb_row = t_emb.ggml_type.rowBytes(hidden);
    for (block, 0..) |tok_id, ti| {
        if (tok_id >= g.vocab) return error.InvalidToken;
        const dst = host_xf[ti * residual ..][0..residual];
        quant.dequantRowScalar(t_emb.ggml_type, raw_emb[tok_id * emb_row ..][0..emb_row], dst[0..hidden]);
        for (1..g.streams) |s| @memcpy(dst[s * hidden ..][0..hidden], dst[0..hidden]);
    }
    try self.device.driver.copyQueued(b.x, b.host_x.?, m * residual * f32_bytes);

    const host_ids: [*]i32 = @ptrCast(@alignCast(self.host_mailbox.?));
    const host_w: [*]f32 = @ptrCast(@alignCast(self.host_mailbox.? + 512));
    var counts: [g.experts + 1]u16 = undefined;
    var offsets: [g.experts + 1]u32 = undefined;
    self.n_token_misses = 0;

    const p_on = self.profile_detail;
    const DiagState = struct {
        var calls: u64 = 0;
    };
    const diag_sync = p_on and (DiagState.calls == 32);
    if (p_on) DiagState.calls += 1;
    var d_hc_att: u64 = 0;
    var d_gdn: u64 = 0;
    var d_qsa_proj: u64 = 0;
    var d_qsa_attn: u64 = 0;
    var d_qsa_out: u64 = 0;
    var d_hc_rtr: u64 = 0;
    var d_moe_gpu: u64 = 0;
    var dt = if (diag_sync) std.Io.Clock.awake.now(self.io) else undefined;
    var prof_attn_ns: u64 = 0;
    var prof_sync_ns: u64 = 0;
    var prof_gpu_enq_ns: u64 = 0;
    var prof_cpu_ns: u64 = 0;
    var prof_head_ns: u64 = 0;
    var prof_miss_exps: usize = 0;
    var prof_dma_exps: usize = 0;
    var prof_res_exps: usize = 0;
    var t_clk = if (p_on) std.Io.Clock.awake.now(self.io) else undefined;

    for (&self.layers, 0..) |*layer, l| {
        if (p_on) t_clk = std.Io.Clock.awake.now(self.io);
        if (l == g.ple_layer) {
            const p = self.ple_weights;
            try self.readPleBatch(block, 0, m, pos0, host_plef);
            try self.device.driver.copyQueued(b.input, b.host_ple.?, m * hidden * f32_bytes);
            try self.device.quantActBatched(b.input, b.act, m, hidden);
            try self.device.gemmBatched(p.key, b.input, b.act, m, hidden, b.gates, residual);
            try self.device.gemmBatched(p.value, b.input, b.act, m, hidden, b.update, hidden);
            try self.device.driver.copyQueued(self.verify_ple_x0.?, b.x, m * residual * f32_bytes);
            try self.device.driver.copyQueued(self.verify_ple_key.?, b.gates, m * residual * f32_bytes);
            try self.device.driver.copyQueued(self.verify_ple_val.?, b.update, m * hidden * f32_bytes);
            try self.device.plePostBatched(b.x, b.gates, b.update, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos0, m);
        }

        if (diag_sync) { try self.device.driver.syncImm(); dt = std.Io.Clock.awake.now(self.io); }
        try self.mixBatchedQ8(layer.attn, b.x, b.input, b.act, b.inject, m);
        if (diag_sync) { try self.device.driver.syncImm(); const n = std.Io.Clock.awake.now(self.io); d_hc_att += @intCast(dt.durationTo(n).nanoseconds); dt = n; }
        if (self.dflash_aux_dev) |aux_dev| {
            if (dflash_mod.tapIndex(l)) |tidx| {
                try self.device.dflashCopyTap(b.input, aux_dev, m, tidx);
            }
        }

        switch (layer.attention) {
            .gdn => |w| {
                if (m <= 8 and gpu.Gpu.isMultiCodec(w.qkv.codec) and gpu.Gpu.isMultiCodec(w.gate.codec) and gpu.Gpu.isMultiCodec(w.alpha.codec) and gpu.Gpu.isMultiCodec(w.beta.codec)) {
                    try self.device.multiProj4SmallM(
                        w.qkv, b.qkv, g.conv_width,
                        w.gate, b.gate, g.value,
                        w.alpha, b.decay, g.gdn_v_heads,
                        w.beta, b.beta, g.gdn_v_heads,
                        b.input, b.act, hidden, m,
                    );
                } else {
                    try self.device.gemmBatched(w.qkv, b.input, b.act, m, hidden, b.qkv, g.conv_width);
                    try self.device.gemmBatched(w.gate, b.input, b.act, m, hidden, b.gate, g.value);
                    try self.device.gemmBatched(w.alpha, b.input, b.act, m, hidden, b.decay, g.gdn_v_heads);
                    try self.device.gemmBatched(w.beta, b.input, b.act, m, hidden, b.beta, g.gdn_v_heads);
                }
                const qkv_dst = self.verify_gdn_qkv.? + w.state * dflash_mod.block_size * g.conv_width * f32_bytes;
                try self.device.driver.copyQueued(qkv_dst, b.qkv, m * g.conv_width * f32_bytes);
                const hist = self.dev.history + w.state * (g.conv_kernel - 1) * g.conv_width * f32_bytes;
                try self.device.gdnConvBatched(b.qkv, hist, w.conv_dev, pos0, m);
                try self.device.gdnQkNormBatched(b.qkv, m);
                try self.device.gdnGatesBatched(w.a_dev, w.bias_dev, b.decay, b.beta, m);
                const dec_dst = self.verify_gdn_decay.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                const bet_dst = self.verify_gdn_beta.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                try self.device.driver.copyQueued(dec_dst, b.decay, m * g.gdn_v_heads * f32_bytes);
                try self.device.driver.copyQueued(bet_dst, b.beta, m * g.gdn_v_heads * f32_bytes);
                try self.device.gdnStateChunked(self.gdn_state + w.state * nstate * f32_bytes, b.qkv, b.decay, b.beta, b.gvalue, m);
                try self.device.gdnPostBatched(b.gvalue, b.gate, w.norm_dev, m);
                try self.device.quantActBatched(b.gvalue, b.act, m, g.value);
                try self.device.gemmBatched(w.output, b.gvalue, b.act, m, g.value, b.update, hidden);
                if (diag_sync) { try self.device.driver.syncImm(); const n = std.Io.Clock.awake.now(self.io); d_gdn += @intCast(dt.durationTo(n).nanoseconds); dt = n; }
            },
            .qsa => |w| {
                const qg_n = g.q_heads * 2 * g.head_dim;
                const kv_n = g.kv_heads * g.head_dim;
                if (m <= 8 and gpu.Gpu.isMultiCodec(w.q.codec) and gpu.Gpu.isMultiCodec(w.k.codec) and gpu.Gpu.isMultiCodec(w.v.codec)) {
                    try self.device.multiProj4SmallM(
                        w.q, b.qkv, qg_n,
                        w.k, b.k_tmp, kv_n,
                        w.v, b.v_tmp, kv_n,
                        null, b.v_tmp, 0,
                        b.input, b.act, hidden, m,
                    );
                } else {
                    try self.device.gemmBatched(w.q, b.input, b.act, m, hidden, b.qkv, qg_n);
                    try self.device.gemmBatched(w.k, b.input, b.act, m, hidden, b.k_tmp, kv_n);
                    try self.device.gemmBatched(w.v, b.input, b.act, m, hidden, b.v_tmp, kv_n);
                }
                const kv = self.qsa_kv[w.state];
                const layer_stage_bytes = dflash_mod.block_size * g.kv_heads * g.head_dim * @sizeOf(f16);
                const sk = self.verify_qsa_stage_k.? + w.state * layer_stage_bytes;
                const sv = self.verify_qsa_stage_v.? + w.state * layer_stage_bytes;
                const old_M = sealkv.sealedEnd(pos0);
                try self.device.sealkvPrepStageBatched(b.qkv, b.k_tmp, b.v_tmp, w.q_norm_dev, w.k_norm_dev, b.gate, b.gvalue, sk, sv, pos0, m);
                if (diag_sync) { try self.device.driver.syncImm(); const n = std.Io.Clock.awake.now(self.io); d_qsa_proj += @intCast(dt.durationTo(n).nanoseconds); dt = n; }
                if (pos0 >= 128) {
                    // Saturates all Xe-cores with Split-K XMX attention + fused ActQ8 quantization!
                    try self.device.sealkvVerifySplitK(kv, self.kv_layout, sk, sv, b.gate, b.gvalue, b.y, b.act, pos0, old_M, m);
                } else {
                    try self.device.sealkvCausalPrefill(kv, self.kv_layout, sk, sv, b.gate, b.gvalue, b.y, pos0, old_M, m);
                    try self.device.quantActBatched(b.y, b.act, m, g.q_heads * g.head_dim);
                }
                if (diag_sync) { try self.device.driver.syncImm(); const n = std.Io.Clock.awake.now(self.io); d_qsa_attn += @intCast(dt.durationTo(n).nanoseconds); dt = n; }
                try self.device.gemmBatched(w.output, b.y, b.act, m, g.q_heads * g.head_dim, b.update, hidden);
                if (diag_sync) { try self.device.driver.syncImm(); const n = std.Io.Clock.awake.now(self.io); d_qsa_out += @intCast(dt.durationTo(n).nanoseconds); dt = n; }
            },
        }

        try self.scatterMixBatchedQ8(layer.ffn, b.x, b.update, b.input, b.act, b.inject, m);
        if (m <= 8 and gpu.Gpu.isMultiCodec(layer.router.codec) and gpu.Gpu.isMultiCodec(layer.shared_gate.codec)) {
            try self.device.multiProj4SmallM(
                layer.router, b.router_logits, g.experts,
                layer.shared_gate, b.shared_gate, 1,
                null, b.shared_gate, 0,
                null, b.shared_gate, 0,
                b.input, b.act, hidden, m,
            );
        } else {
            try self.device.gemmBatched(layer.router, b.input, b.act, m, hidden, b.router_logits, g.experts);
            try self.device.gemmBatched(layer.shared_gate, b.input, b.act, m, hidden, b.shared_gate, 1);
        }
        const route_count = m * (g.routed + 1);
        self.decode_seq +%= 1;
        if (self.decode_seq == 0) self.decode_seq = 1;
        const expected_seq = self.decode_seq;
        const xq_u32_cnt: u32 = @intCast(act_host_bytes / 4);
        // Fused 1-WG top-8 router + ActQ8_32 PCIe posted write + system-scope atomic release (~1-2us wakeup vs ~150us WDDM copySync!)
        try self.device.routerTop8VerifyMailbox(
            b.router_logits,
            b.shared_gate,
            b.act,
            self.host_mailbox.?,
            self.verify_act_pin.?,
            xq_u32_cnt,
            expected_seq,
            m,
        );
        if (p_on) {
            const now = std.Io.Clock.awake.now(self.io);
            prof_attn_ns += @intCast(t_clk.durationTo(now).nanoseconds);
            t_clk = now;
        }
        const seq_ptr: *align(4) u32 = @ptrCast(@alignCast(self.host_mailbox.? + 2752));
        var spins: u32 = 0;
        while (@atomicLoad(u32, seq_ptr, .acquire) != expected_seq) {
            std.atomic.spinLoopHint();
            spins += 1;
            if (spins == 50_000_000) {
                try self.device.driver.syncImm();
                break;
            }
        }
        if (diag_sync) { const n = std.Io.Clock.awake.now(self.io); d_hc_rtr += @intCast(dt.durationTo(n).nanoseconds); dt = n; }
        if (p_on) {
            const now = std.Io.Clock.awake.now(self.io);
            prof_sync_ns += @intCast(t_clk.durationTo(now).nanoseconds);
            t_clk = now;
        }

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
        var all_miss_eids: [64]usize = undefined;
        var n_miss_all: usize = 0;
        var miss_eids: [64]usize = undefined;
        var miss_offs: [64]u64 = undefined;
        var miss_slices: [64][]const u8 = undefined;
        var n_cpu_pf: usize = 0;
        var dma_eids: [stage_batch]u16 = undefined;
        var dma_ptrs: [stage_batch][*]const u8 = undefined;
        var n_dma: usize = 0;
        const gu_codec: gguf.GgmlType = if (lay.codec[0] == lay.codec[1]) lay.codec[0] else .f32;
        const dn_codec: gguf.GgmlType = lay.codec[2];
        const sh_gu_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.gate.codec));
        const sh_up_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.up.codec));
        const sh_dn_codec: gguf.GgmlType = @fromBackingInt(@intCast(layer.shared.down.codec));
        const do_batch_moe = (gpu.Gpu.supportsBatchMoe(lay.codec[0], lay.codec[1], lay.codec[2]) and self.device.moe_gu_batch_q8_k != null);
        const batch_shared = (do_batch_moe and sh_gu_codec == sh_up_codec and (sh_gu_codec == gu_codec or sh_gu_codec == .q8_xe2) and (sh_dn_codec == dn_codec or sh_dn_codec == .q8_xe2));

        for (0..g.experts) |e| {
            if (counts[e] == 0) continue;
            if (layer.cache.slotOf(e)) |slot| {
                const base = layer.cache.memory + @as(usize, slot) * lay.stride;
                host_descs[e] = .{
                    .gate = .{ .memory = base + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                    .up = .{ .memory = base + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                    .down = .{ .memory = base + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                    .scale = 1.0,
                };
                res_list[n_res] = @intCast(e);
                n_res += 1;
                layer.cache.hits += counts[e];
                layer.cache.tick +%= 1;
                layer.cache.stamps[slot] = layer.cache.tick;
            } else {
                const nt: usize = counts[e];
                all_miss_eids[n_miss_all] = e;
                n_miss_all += 1;
                layer.cache.misses += counts[e];

                self.miss_freq[l][e] = self.miss_freq[l][e] +| @as(u8, @intCast(@min(nt, 8)));
                if (self.n_token_misses < self.token_misses.len and (nt >= 2 or self.miss_freq[l][e] >= 2)) {
                    self.token_misses[self.n_token_misses] = .{ .layer = @intCast(l), .expert = @intCast(e) };
                    self.n_token_misses += 1;
                }
            }
        }
        host_descs[g.experts] = layer.shared;

        // Hybrid PCIe DMA + CPU co-execution for cold misses:
        // Offload up to ~30% of pinned L2 cold misses (prioritizing multi-token counts[e] >= 2)
        // via async imm_copy DMA -> b.moe_stage[l&1] -> GPU XMX moeBatchQ4Xe2 concurrently with CPU AVX2!
        const dma_slot: usize = l & 1;
        // Optimal hybrid split for 4-row AVX2 IQ3_S/IQ3_XXS + Arc B580:
        // - 1..2 misses/layer: run purely on CPU (hidden under GPU res MoE, zero DMA/launch bubbles).
        // - >=3 misses/layer: offload ~60% to GPU DMA so cpu_moe stays <=12ms even on k=3/k=4.
        const target_dma: usize = if (do_batch_moe and n_miss_all >= 3)
            @min(stage_batch, (n_miss_all * 3) / 5)
        else
            0;
        var is_dma: [64]bool = @splat(false);
        if (target_dma > 0) {
            // Pass 1: multi-token cold experts (highest CPU compute cost per byte -> biggest GPU win)
            for (0..n_miss_all) |mi| {
                if (n_dma >= target_dma) break;
                const e = all_miss_eids[mi];
                if (counts[e] < 2) continue;
                if (self.l2_cache.peekPinned(l, e)) |hit| {
                    if (hit.pinned) {
                        is_dma[mi] = true;
                        dma_eids[n_dma] = @intCast(e);
                        dma_ptrs[n_dma] = hit.ptr;
                        n_dma += 1;
                    }
                }
            }
            // Pass 2: single-token pinned cold experts up to target_dma
            for (0..n_miss_all) |mi| {
                if (n_dma >= target_dma) break;
                if (is_dma[mi]) continue;
                const e = all_miss_eids[mi];
                if (self.l2_cache.peekPinned(l, e)) |hit| {
                    if (hit.pinned) {
                        is_dma[mi] = true;
                        dma_eids[n_dma] = @intCast(e);
                        dma_ptrs[n_dma] = hit.ptr;
                        n_dma += 1;
                    }
                }
            }
        }
        for (0..n_miss_all) |mi| {
            if (is_dma[mi]) continue;
            const e = all_miss_eids[mi];
            miss_eids[n_cpu_pf] = e;
            miss_offs[n_cpu_pf] = layer.cache.slotFileOffset(e);
            n_cpu_pf += 1;
        }
        if (n_dma > 0) {
            const stg_base = b.moe_stage[dma_slot];
            for (0..n_dma) |di| {
                const e: usize = dma_eids[di];
                const dst = stg_base + di * lay.stride;
                try self.device.driver.copyAsyncDirect(dst, dma_ptrs[di], lay.stride);
                host_descs[e] = .{
                    .gate = .{ .memory = dst + lay.offset[0], .codec = @backingInt(lay.codec[0]), .stride = @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])) },
                    .up = .{ .memory = dst + lay.offset[1], .codec = @backingInt(lay.codec[1]), .stride = @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])) },
                    .down = .{ .memory = dst + lay.offset[2], .codec = @backingInt(lay.codec[2]), .stride = @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])) },
                    .scale = 1.0,
                };
            }
            try self.device.driver.signalCopyDone(dma_slot);
        }

        // Upload routing + descriptors + zero update, then IMMEDIATELY submit GPU MoE super-kernel
        // BEFORE CPU starts L2 miss execution so GPU resident MoE, PCIe DMA staged MoE, & CPU cold misses overlap!
        try self.device.driver.copyQueued(b.moe_tok_ids, b.host_bucket_tok.?, route_count * @sizeOf(i32));
        try self.device.driver.copyQueued(b.moe_tok_w, b.host_bucket_w.?, route_count * f32_bytes);
        try self.device.driver.copyQueued(b.moe_desc, b.host_desc.?, (g.experts + 1) * @sizeOf(gpu.Expert));
        try self.device.driver.fillZero(self.device.driver.imm_compute, b.update, m * hidden * f32_bytes);

        if (!batch_shared) {
            const n_tok = counts[g.experts];
            const off = offsets[g.experts];
            const dptr = b.moe_desc + g.experts * @sizeOf(gpu.Expert);
            const tptr = b.moe_tok_ids + off * @sizeOf(i32);
            const wptr = b.moe_tok_w + off * f32_bytes;
            try self.device.moeGroupedGu(dptr, b.act, tptr, n_tok, b.moe_hidden, sh_gu_codec);
            try self.device.quantActBatched(b.moe_hidden, b.act2, n_tok, g.feed_forward);
            try self.device.moeGroupedDn(dptr, b.act2, tptr, wptr, n_tok, b.update, sh_dn_codec);
        }

        if (diag_sync) { try self.device.driver.syncImm(); dt = std.Io.Clock.awake.now(self.io); }
        if (do_batch_moe) {
            var n_res_tiles: usize = 0;
            var hq_cur: u32 = 0;
            if (batch_shared and counts[g.experts] > 0) {
                host_tasks[n_res_tiles] = .{
                    .expert_id = g.experts,
                    .tok_off = offsets[g.experts],
                    .t_cnt = counts[g.experts],
                    .hq_off = hq_cur,
                };
                hq_cur += counts[g.experts];
                n_res_tiles += 1;
            }
            for (res_list[0..n_res]) |eu16| {
                const e: usize = eu16;
                host_tasks[n_res_tiles] = .{
                    .expert_id = @intCast(e),
                    .tok_off = offsets[e],
                    .t_cnt = counts[e],
                    .hq_off = hq_cur,
                };
                hq_cur += counts[e];
                n_res_tiles += 1;
            }
            var n_total_tiles = n_res_tiles;
            for (dma_eids[0..n_dma]) |eu16| {
                const e: usize = eu16;
                host_tasks[n_total_tiles] = .{
                    .expert_id = @intCast(e),
                    .tok_off = offsets[e],
                    .t_cnt = counts[e],
                    .hq_off = hq_cur,
                };
                hq_cur += counts[e];
                n_total_tiles += 1;
            }
            if (n_total_tiles > 0) {
                try self.device.driver.copyQueued(self.verify_tasks_dev.?, self.verify_tasks_pin.?, n_total_tiles * @sizeOf(gpu.MoeTileTask));
            }
            if (n_res_tiles > 0) {
                // 2 fused super-kernel launches for ALL resident experts + shared expert!
                try self.device.moeBatchSmallM(b.moe_desc, b.act, b.moe_tok_ids, b.moe_tok_w, self.verify_tasks_dev.?, n_res_tiles, m, b.act2, b.update, lay.codec[0], lay.codec[1], dn_codec);
            }
            if (n_dma > 0) {
                // Wait on GPU for async PCIe DMA into b.moe_stage[dma_slot], then run staged cold experts on GPU while CPU runs the rest!
                try self.device.driver.waitCopyOnCompute(dma_slot);
                const dma_tasks_dev = self.verify_tasks_dev.? + n_res_tiles * @sizeOf(gpu.MoeTileTask);
                try self.device.moeBatchSmallM(b.moe_desc, b.act, b.moe_tok_ids, b.moe_tok_w, dma_tasks_dev, n_dma, m, b.act2, b.update, lay.codec[0], lay.codec[1], dn_codec);
            }
        } else {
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
        }

        if (diag_sync) { try self.device.driver.syncImm(); const n = std.Io.Clock.awake.now(self.io); d_moe_gpu += @intCast(dt.durationTo(n).nanoseconds); dt = n; }
        if (p_on) {
            prof_res_exps += n_res;
            prof_miss_exps += n_cpu_pf;
            prof_dma_exps += n_dma;
            const now = std.Io.Clock.awake.now(self.io);
            prof_gpu_enq_ns += @intCast(t_clk.durationTo(now).nanoseconds);
            t_clk = now;
        }

        // Concurrently execute cold misses on AVX2+F16C 4-row CPU worker pool while GPU runs moeBatchQ4Xe2!
        if (n_cpu_pf > 0) {
            try self.l2_cache.getOrReadBatch(l, miss_eids[0..n_cpu_pf], miss_offs[0..n_cpu_pf], lay.stride, &self.direct_file, miss_slices[0..n_cpu_pf]);
            var cpu_pf_misses: [64]cpu_moe.PrefillMiss = undefined;
            for (0..n_cpu_pf) |mi| {
                const e = miss_eids[mi];
                const off = offsets[e];
                const nt: usize = counts[e];
                cpu_pf_misses[mi] = .{
                    .slot_bytes = miss_slices[mi],
                    .layout = lay,
                    .tok_ids = bucket_tok[off..][0..nt],
                    .tok_w = bucket_w[off..][0..nt],
                };
            }
            const pf_outf: [*]f32 = @ptrCast(@alignCast(b.host_pf_out.?));
            self.cpu_pool.runVerifyMisses(act_xq[0 .. m * (hidden / 32)], m, cpu_pf_misses[0..n_cpu_pf], pf_outf[0 .. m * hidden]);
            try self.device.driver.copyQueued(b.cpu_tmp, b.host_pf_out.?, m * hidden * f32_bytes);
            try self.device.vecAddF32(b.update, b.cpu_tmp, m * hidden);
        }
        if (p_on) {
            const now = std.Io.Clock.awake.now(self.io);
            prof_cpu_ns += @intCast(t_clk.durationTo(now).nanoseconds);
            t_clk = now;
        }
        try self.device.hcScatterBatched(b.x, b.update, b.inject, m);
    }

    if (self.n_token_misses > 0 and !self.all_experts_resident) {
        const max_p: usize = if (self.n_token_misses > 48) 8 else 4;
        var n_sched: usize = 0;
        const n_tm = self.n_token_misses;
        const start_i = self.promote_cursor % n_tm;
        self.promote_cursor +%= max_p;
        const hs0 = b.host_stage[0].?;
        const hs1 = b.host_stage[1].?;
        var k_i: usize = 0;
        while (k_i < n_tm and n_sched < max_p) : (k_i += 1) {
            const tm = self.token_misses[(start_i + k_i) % n_tm];
            const l: usize = tm.layer;
            if (l == g.layers - 1) continue; // Layer 39 GPU MoE may still be executing during head overlap!
            const e: usize = tm.expert;
            const lc = &self.layers[l].cache;
            if (lc.map[e] != std.math.maxInt(u16)) continue;
            if (self.inFlight(l, e)) continue;
            const hit = self.l2_cache.peekPinned(l, e) orelse continue;
            var victim_opt: ?u16 = null;
            var min_stamp: u64 = std.math.maxInt(u64);
            for (0..lc.ways) |way| {
                if (lc.owner[way] == std.math.maxInt(u16)) {
                    var busy = false;
                    for (self.pending.items) |p| if (p.layer == l and p.slot == way) { busy = true; break; };
                    if (!busy) {
                        victim_opt = @intCast(way);
                        break;
                    }
                    continue;
                }
                if (lc.stamps[way] < min_stamp) {
                    min_stamp = lc.stamps[way];
                    victim_opt = @intCast(way);
                }
            }
            const victim_slot = victim_opt orelse continue;
            const old_e = lc.owner[victim_slot];
            if (old_e != std.math.maxInt(u16)) {
                lc.map[old_e] = std.math.maxInt(u16);
                lc.owner[victim_slot] = std.math.maxInt(u16);
            }
            const stride = lc.layout.stride;
            const h2d_src: [*]const u8 = if (hit.pinned) hit.ptr else blk_cp: {
                const dst_stage = hs0 + n_sched * self.max_slot_stride;
                @memcpy(dst_stage[0..stride], hit.ptr[0..stride]);
                break :blk_cp dst_stage;
            };
            const dst_vram = lc.memory + @as(usize, victim_slot) * stride;
            if (old_e != std.math.maxInt(u16)) {
                try self.device.driver.copyAsyncDirect(hs1 + n_sched * self.max_slot_stride, dst_vram, stride);
            }
            try self.device.driver.copyAsyncDirect(dst_vram, h2d_src, stride);
            try self.pending.append(self.alloc, .{
                .layer = @intCast(l),
                .expert = @intCast(e),
                .slot = victim_slot,
                .evicted = old_e,
                .stage_idx = @intCast(n_sched),
            });
            self.miss_freq[l][e] = 0;
            n_sched += 1;
        }
    }

    if (p_on) t_clk = std.Io.Clock.awake.now(self.io);
    if (self.mtp) |m_mtp| {
        try self.device.driver.copyQueued(m_mtp.verify_h_dev, b.x, m * residual * f32_bytes);
    }
    try self.mixBatchedQ8(self.head, b.x, b.input, b.act, b.inject, m);
    try self.device.gemmBatched(self.output, b.input, b.act, m, hidden, self.verify_logits_dev.?, g.vocab);
    if (want_full_logits) {
        try self.device.readBytes(std.mem.sliceAsBytes(self.verify_logits_host.?[0 .. m * g.vocab]), self.verify_logits_dev.?);
    } else {
        // GPU top-1024 candidate reduction: 64 KB PCIe copy instead of 4-8 MB + 50x faster CPU rejection sampling!
        try self.device.dflashTopk16Chunks(self.verify_logits_dev.?, self.verify_topk_ids_dev.?, self.verify_topk_vals_dev.?, g.vocab, m, dflash_mod.topk_chunks);
        const topk_n = m * dflash_mod.topk_chunks * dflash_mod.selector_top_k;
        try self.device.driver.copyQueued(self.verify_topk_ids_pin.?, self.verify_topk_ids_dev.?, topk_n * @sizeOf(u32));
        try self.device.driver.copySync(self.verify_topk_vals_pin.?, self.verify_topk_vals_dev.?, topk_n * f32_bytes);
    }
    if (diag_sync) {
        std.debug.print(
            "[vblk-gpu-diag pos={d} m={d}] hc_att={d:.2}ms gdn={d:.2}ms qsa_proj={d:.2}ms qsa_attn={d:.2}ms qsa_out={d:.2}ms hc_rtr={d:.2}ms moe_gpu={d:.2}ms (res={d} dma={d})\n",
            .{
                pos0, m,
                @as(f64, @floatFromInt(d_hc_att)) / 1e6,
                @as(f64, @floatFromInt(d_gdn)) / 1e6,
                @as(f64, @floatFromInt(d_qsa_proj)) / 1e6,
                @as(f64, @floatFromInt(d_qsa_attn)) / 1e6,
                @as(f64, @floatFromInt(d_qsa_out)) / 1e6,
                @as(f64, @floatFromInt(d_hc_rtr)) / 1e6,
                @as(f64, @floatFromInt(d_moe_gpu)) / 1e6,
                prof_res_exps, prof_dma_exps,
            },
        );
    }
    if (p_on) {
        prof_head_ns = @intCast(t_clk.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds);
        const S = struct {
            var cnt: u64 = 0;
            var a: u64 = 0;
            var s: u64 = 0;
            var g_e: u64 = 0;
            var c: u64 = 0;
            var h: u64 = 0;
            var rm: u64 = 0;
            var rd: u64 = 0;
            var rr: u64 = 0;
        };
        S.cnt += 1;
        S.a += prof_attn_ns;
        S.s += prof_sync_ns;
        S.g_e += prof_gpu_enq_ns;
        S.c += prof_cpu_ns;
        S.h += prof_head_ns;
        S.rm += prof_miss_exps;
        S.rd += prof_dma_exps;
        S.rr += prof_res_exps;
        if (S.cnt == 16) {
            const f: f64 = @floatFromInt(S.cnt);
            std.debug.print("[vblk-prof m={d}] enq_attn={d:.2}ms sync_wait={d:.2}ms gpu_moe_enq={d:.2}ms cpu_moe={d:.2}ms head={d:.2}ms | res={d:.0} dma={d:.0} cpu={d:.0}\n", .{
                m,
                @as(f64, @floatFromInt(S.a)) / (f * 1e6),
                @as(f64, @floatFromInt(S.s)) / (f * 1e6),
                @as(f64, @floatFromInt(S.g_e)) / (f * 1e6),
                @as(f64, @floatFromInt(S.c)) / (f * 1e6),
                @as(f64, @floatFromInt(S.h)) / (f * 1e6),
                @as(f64, @floatFromInt(S.rr)) / f,
                @as(f64, @floatFromInt(S.rd)) / f,
                @as(f64, @floatFromInt(S.rm)) / f,
            });
            S.cnt = 0;
            S.a = 0;
            S.s = 0;
            S.g_e = 0;
            S.c = 0;
            S.h = 0;
            S.rm = 0;
            S.rd = 0;
            S.rr = 0;
        }
    }
}

pub fn commitVerify(self: *Engine, k_acc: usize, m: usize, pos0: usize, block: []const u32) !void {
    const f32_bytes = @sizeOf(f32);
    if (k_acc < m) {
        const p = self.ple_weights;
        try self.device.driver.copyQueued(self.ple_history_dev, self.verify_ple_hist.?, (g.conv_kernel - 1) * g.ple_order * residual * f32_bytes);
        try self.device.plePostBatched(self.verify_ple_x0.?, self.verify_ple_key.?, self.verify_ple_val.?, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos0, k_acc);

        try self.device.driver.copyQueued(self.gdn_state, self.verify_gdn_state.?, g.gdn_layers * nstate * f32_bytes);
        try self.device.driver.copyQueued(self.dev.history, self.verify_gdn_hist.?, g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32_bytes);
        for (&self.layers) |*layer| {
            switch (layer.attention) {
                .gdn => |w| {
                    const qkv_s = self.verify_gdn_qkv.? + w.state * dflash_mod.block_size * g.conv_width * f32_bytes;
                    const dec_s = self.verify_gdn_decay.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                    const bet_s = self.verify_gdn_beta.? + w.state * dflash_mod.block_size * g.gdn_v_heads * f32_bytes;
                    const hist = self.dev.history + w.state * (g.conv_kernel - 1) * g.conv_width * f32_bytes;
                    const st = self.gdn_state + w.state * nstate * f32_bytes;
                    try self.device.gdnConvBatched(qkv_s, hist, w.conv_dev, pos0, k_acc);
                    try self.device.gdnQkNormBatched(qkv_s, k_acc);
                    try self.device.gdnStateChunked(st, qkv_s, dec_s, bet_s, self.batch.gvalue, k_acc);
                },
                .qsa => {},
            }
        }
    }
    // Commit ONLY the accepted k_acc QSA KV rows into SealKV (sink/ring/sealed)
    {
        const layer_stage_bytes = dflash_mod.block_size * g.kv_heads * g.head_dim * @sizeOf(f16);
        const old_M = sealkv.sealedEnd(pos0);
        const new_M = sealkv.sealedEnd(pos0 + k_acc);
        for (0..g.qsa_layers) |ql| {
            const kv = self.qsa_kv[ql];
            const sk = self.verify_qsa_stage_k.? + ql * layer_stage_bytes;
            const sv = self.verify_qsa_stage_v.? + ql * layer_stage_bytes;
            if (new_M > old_M) {
                try self.device.sealkvSealRange(kv, self.kv_layout, sk, sv, old_M, new_M, pos0, m);
            }
            try self.device.sealkvCopyStageToDense(sk, sv, kv, pos0, k_acc, m, new_M);
        }
    }
    self.tokens.appendSliceAssumeCapacity(block[0..k_acc]);
    if (self.dflash) |df| {
        try df.appendContextKV(self.dflash_aux_dev.?, pos0, k_acc);
    }
    if (self.mtp) |m_mtp| {
        if (k_acc > 0) {
            try self.device.driver.copyQueued(m_mtp.last_h_dev, m_mtp.verify_h_dev + (k_acc - 1) * residual * f32_bytes, residual * f32_bytes);
            m_mtp.has_h = true;
        }
    }
}
