const std = @import("std");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const gpu = @import("gpu.zig");
const pack = @import("pack.zig");
const quant = @import("quant_cpu.zig");
const sealkv = @import("sealkv.zig");
const cpu_moe = @import("cpu_moe.zig");
const dflash_mod = @import("dflash.zig");
const eng = @import("engine.zig");

const Allocator = std.mem.Allocator;
const Matrix = gpu.Matrix;
const hidden = g.hidden;
const residual = g.residual;
const ff = g.feed_forward;
const f32b = @sizeOf(f32);

pub const max_k: usize = 7;

pub const RouteTop8 = struct {
    ids: [g.routed]u16,
    weights: [g.routed]f32,
};

/// Exact Qwen4 MoE router: softmax over 256 logits, top-8 selection, renormalized weights.
pub fn routerTop8Cpu(logits: *const [g.experts]f32) RouteTop8 {
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (v > max_v) max_v = v;
    }
    var probs: [g.experts]f32 = undefined;
    var sum_exp: f32 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(v - max_v);
        probs[i] = e;
        sum_exp += e;
    }
    const inv_sum: f32 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
    for (&probs) |*p| p.* *= inv_sum;

    var ids: [g.routed]u16 = @splat(0);
    var weights: [g.routed]f32 = @splat(-1.0);
    for (probs, 0..) |p, idx| {
        if (p <= weights[g.routed - 1]) continue;
        var pos: usize = g.routed - 1;
        while (pos > 0 and p > weights[pos - 1]) : (pos -= 1) {
            weights[pos] = weights[pos - 1];
            ids[pos] = ids[pos - 1];
        }
        weights[pos] = p;
        ids[pos] = @intCast(idx);
    }

    var top_sum: f32 = 0.0;
    for (weights) |w| top_sum += w;
    if (top_sum > 0.0) {
        const inv = 1.0 / top_sum;
        for (&weights) |*w| w.* *= inv;
    }
    return .{ .ids = ids, .weights = weights };
}

pub const MtpHead = struct {
    alloc: Allocator,

    // MTP projection & norm weights (blk.40.nextn.*)
    enorm_dev: [*]u8,
    hnorm_dev: [*]u8,
    fc_embedding: Matrix,
    fc_hidden: Matrix,
    head: eng.Hc,

    // MTP transformer layer weights (blk.40.*)
    attn: eng.Hc,
    ffn: eng.Hc,
    qsa: eng.Qsa,
    router: Matrix,
    shared_gate: Matrix,
    shared: gpu.Expert,

    // MTP 1-layer SealKV cache (own KV state)
    kv: sealkv.LayerDev,
    kv_pos: usize = 0,

    // Routed experts in RAM (256 experts, ~448 MiB for Q4_0_XE2 -> 0 VRAM cost, 0 NVMe stalls)
    layout: pack.ExpertLayout,
    experts_ram: []u8,

    // Device scratch & trunk hidden-state capture buffers
    last_h_dev: [*]u8,
    verify_h_dev: [*]u8,
    cur_h_dev: [*]u8,
    emb_dev: [*]u8,
    e_norm_dev: [*]u8,
    h_norm_dev: [*]u8,
    e_proj_dev: [*]u8,
    res_hc_dev: [*]u8,
    sh_gate_dev: [*]u8,
    sh_up_dev: [*]u8,
    has_h: bool = false,

    // Speculative decoding stats
    total_steps: u64 = 0,
    total_accepted: u64 = 0,

    pub fn hasWeights(file: *const gguf.GgufFile) bool {
        return file.getTensor("blk.40.nextn.fc_embedding.weight") != null and
            file.getTensor("blk.40.nextn.fc_hidden.weight") != null and
            file.getTensor("blk.40.expert_slots") != null;
    }

    pub fn init(engine: *eng.Engine) !?*MtpHead {
        if (!hasWeights(&engine.file)) return null;
        if (!engine.qsa_gpu) return null;

        const self = try engine.alloc.create(MtpHead);
        errdefer engine.alloc.destroy(self);

        const src: eng.TensorSource = .{ .prefix = "blk.40.", .model = engine };
        const nextn: eng.TensorSource = .{ .prefix = "blk.40.nextn.", .model = engine };

        const layout = try pack.ExpertLayout.load(&engine.file, g.layers);
        const exp_t = try src.info("expert_slots");
        if (exp_t.ggml_type != .i8 or exp_t.n_dims != 2 or exp_t.cols() != layout.stride or exp_t.rows() != g.experts)
            return error.InvalidExpertShape;

        const experts_ram = try engine.alloc.alloc(u8, @intCast(exp_t.byte_size));
        errdefer engine.alloc.free(experts_ram);
        try engine.direct_file.readAt(engine.file.tensorFileOffset(exp_t), experts_ram);

        const kv_lay = engine.kv_layout;
        const kv: sealkv.LayerDev = .{
            .sink_k = try engine.device.allocDevice(kv_lay.sinkBytes()),
            .sink_v = try engine.device.allocDevice(kv_lay.sinkBytes()),
            .ring_k = try engine.device.allocDevice(kv_lay.ringBytes()),
            .ring_v = try engine.device.allocDevice(kv_lay.ringBytes()),
            .k_codes = try engine.device.allocDevice(@max(kv_lay.kCodesBytes(), 64)),
            .v_codes = try engine.device.allocDevice(@max(kv_lay.vCodesBytes(), 64)),
            .k_scales = try engine.device.allocDevice(@max(kv_lay.scalesBytes(), 64)),
            .v_scales = try engine.device.allocDevice(@max(kv_lay.scalesBytes(), 64)),
            .k_mean_u = try engine.device.allocDevice(@max(kv_lay.meanUBytes(), 64)),
            .v_mean_u = try engine.device.allocDevice(@max(kv_lay.meanUBytes(), 64)),
            .k_mean_s = try engine.device.allocDevice(@max(kv_lay.meanSBytes(), 64)),
            .v_mean_s = try engine.device.allocDevice(@max(kv_lay.meanSBytes(), 64)),
        };

        const enorm_vals = try nextn.values("enorm.weight", hidden);
        const hnorm_vals = try nextn.values("hnorm.weight", residual);

        self.* = .{
            .alloc = engine.alloc,
            .enorm_dev = try engine.deviceVec(enorm_vals),
            .hnorm_dev = try engine.deviceVec(hnorm_vals),
            .fc_embedding = try nextn.matrix("fc_embedding.weight", hidden, hidden),
            .fc_hidden = try nextn.matrix("fc_hidden.weight", hidden, hidden),
            .head = try nextn.hyper("hc_head_", false),
            .attn = try src.hyper("hc_attn_", true),
            .ffn = try src.hyper("hc_ffn_", true),
            .qsa = try src.qsa(0),
            .router = try src.matrix("ffn_gate_inp.weight", hidden, g.experts),
            .shared_gate = try src.matrix("ffn_gate_inp_shexp.weight", hidden, 1),
            .shared = .{
                .gate = try src.matrix("ffn_gate_shexp.weight", hidden, ff),
                .up = try src.matrix("ffn_up_shexp.weight", hidden, ff),
                .down = try src.matrix("ffn_down_shexp.weight", ff, hidden),
                .scale = 0,
            },
            .kv = kv,
            .layout = layout,
            .experts_ram = experts_ram,
            .last_h_dev = try engine.device.allocDevice(residual * f32b),
            .verify_h_dev = try engine.device.allocDevice(dflash_mod.block_size * residual * f32b),
            .cur_h_dev = try engine.device.allocDevice(residual * f32b),
            .emb_dev = try engine.device.allocDevice(hidden * f32b),
            .e_norm_dev = try engine.device.allocDevice(hidden * f32b),
            .h_norm_dev = try engine.device.allocDevice(residual * f32b),
            .e_proj_dev = try engine.device.allocDevice(hidden * f32b),
            .res_hc_dev = try engine.device.allocDevice(residual * f32b),
            .sh_gate_dev = try engine.device.allocDevice(ff * f32b),
            .sh_up_dev = try engine.device.allocDevice(ff * f32b),
        };

        try self.zeroKv(&engine.device, kv_lay);

        // MTP status is shown in ui.printStartupCard.
        return self;
    }

    pub fn deinit(self: *MtpHead) void {
        self.alloc.free(self.experts_ram);
        self.alloc.destroy(self);
    }

    fn zeroKv(self: *MtpHead, dev: *gpu.Gpu, kv_lay: sealkv.LayerLayout) !void {
        const cl = dev.driver.imm_compute;
        try dev.driver.fillZero(cl, self.kv.sink_k, kv_lay.sinkBytes());
        try dev.driver.fillZero(cl, self.kv.sink_v, kv_lay.sinkBytes());
        try dev.driver.fillZero(cl, self.kv.ring_k, kv_lay.ringBytes());
        try dev.driver.fillZero(cl, self.kv.ring_v, kv_lay.ringBytes());
        try dev.driver.fillZero(cl, self.kv.k_codes, @max(kv_lay.kCodesBytes(), 64));
        try dev.driver.fillZero(cl, self.kv.v_codes, @max(kv_lay.vCodesBytes(), 64));
        try dev.driver.fillZero(cl, self.kv.k_scales, @max(kv_lay.scalesBytes(), 64));
        try dev.driver.fillZero(cl, self.kv.v_scales, @max(kv_lay.scalesBytes(), 64));
        try dev.driver.fillZero(cl, self.kv.k_mean_u, @max(kv_lay.meanUBytes(), 64));
        try dev.driver.fillZero(cl, self.kv.v_mean_u, @max(kv_lay.meanUBytes(), 64));
        try dev.driver.fillZero(cl, self.kv.k_mean_s, @max(kv_lay.meanSBytes(), 64));
        try dev.driver.fillZero(cl, self.kv.v_mean_s, @max(kv_lay.meanSBytes(), 64));
        try dev.driver.syncImm();
    }

    pub fn reset(self: *MtpHead, dev: *gpu.Gpu, kv_lay: sealkv.LayerLayout) !void {
        self.kv_pos = 0;
        self.has_h = false;
        self.total_steps = 0;
        self.total_accepted = 0;
        try self.zeroKv(dev, kv_lay);
    }

    /// Core MTP draft forward up through LM head logits in `dev.result`.
    fn stepCore(
        self: *MtpHead,
        engine: *eng.Engine,
        token: u32,
        h_in_dev: [*]const u8,
        kv_pos: usize,
        h_out_dev: [*]u8,
    ) !void {
        const dev = &engine.device;
        const d = &engine.dev;

        // 1. Dequantize token embedding on CPU and upload (8 KB)
        var emb_host: [hidden]f32 = undefined;
        const emb_rb: usize = @intCast(engine.embedding.ggml_type.rowBytes(hidden));
        quant.dequantRowScalar(
            engine.embedding.ggml_type,
            engine.embedding_data[@as(usize, token) * emb_rb ..][0..emb_rb],
            &emb_host,
        );
        try dev.uploadBytes(self.emb_dev, std.mem.sliceAsBytes(&emb_host));

        // 2. Full-width RMSNorm on h (8192) and token embedding (2048), then split eh_proj:
        //    res_hc[s] = fc_embedding @ e_norm + fc_hidden @ h_norm[s]  for s in 0..4
        try dev.mtpRmsNorm(self.emb_dev, self.enorm_dev, self.e_norm_dev, hidden);
        try dev.mtpRmsNorm(h_in_dev, self.hnorm_dev, self.h_norm_dev, residual);

        try dev.quantAct(self.e_norm_dev, hidden);
        try dev.projectAct(self.fc_embedding, self.e_norm_dev, hidden, self.e_proj_dev, hidden);

        // Batch all 4 streams into ONE fc_hidden pass (reads fc_hidden 1x instead of 4x!)
        try dev.quantActBatched(self.h_norm_dev, engine.batch.act, g.streams, hidden);
        try dev.gemmBatched(self.fc_hidden, self.h_norm_dev, engine.batch.act, g.streams, hidden, self.res_hc_dev, hidden);
        try dev.mtpAddBroadcast(self.res_hc_dev, self.e_proj_dev, hidden, g.streams);

        // 3. MTP QSA Attention (with its own SealKV cache)
        try engine.mixDevice(self.attn, self.res_hc_dev, d.input, d.inject);
        const qg_n = g.q_heads * 2 * g.head_dim;
        const kv_n = g.kv_heads * g.head_dim;
        if (gpu.Gpu.isMultiCodec(self.qsa.q.codec) and gpu.Gpu.isMultiCodec(self.qsa.k.codec) and gpu.Gpu.isMultiCodec(self.qsa.v.codec)) {
            try dev.multiProj4(
                self.qsa.q, engine.qsa_qg_dev, qg_n,
                self.qsa.k, engine.qsa_k_dev, kv_n,
                self.qsa.v, engine.qsa_v_dev, kv_n,
                null, engine.qsa_v_dev, 0,
                d.input, hidden,
            );
        } else {
            try dev.projectAct(self.qsa.q, d.input, hidden, engine.qsa_qg_dev, qg_n);
            try dev.projectAct(self.qsa.k, d.input, hidden, engine.qsa_k_dev, kv_n);
            try dev.projectAct(self.qsa.v, d.input, hidden, engine.qsa_v_dev, kv_n);
        }
        try dev.sealkvPrepAppend(
            engine.qsa_qg_dev,
            engine.qsa_k_dev,
            engine.qsa_v_dev,
            self.qsa.q_norm_dev,
            self.qsa.k_norm_dev,
            engine.qsa_q,
            engine.qsa_gate,
            self.kv,
            kv_pos,
        );
        try dev.sealkvDecode(self.kv, engine.kv_layout, engine.qsa_q, engine.qsa_gate, d.y, kv_pos);
        try dev.quantAct(d.y, g.q_heads * g.head_dim);
        try dev.projectAct(self.qsa.output, d.y, g.q_heads * g.head_dim, d.update, hidden);

        // 4. HC scatter (attn) + FFN HC mix
        try engine.scatterMixDevice(self.ffn, self.res_hc_dev, d.update, d.input, d.inject);

        // 5. MTP MoE FFN with GPU shared / CPU routed overlap:
        //    - Run router + shared_gate, fetch router_and_sh + x_host in ONE sync
        //    - Immediately enqueue GPU shared expert, run CPU top-8 routed experts in parallel!
        const base = dev.result;
        if (gpu.Gpu.isMultiCodec(self.router.codec) and gpu.Gpu.isMultiCodec(self.shared_gate.codec)) {
            try dev.multiProj4(
                self.router, base, g.experts,
                self.shared_gate, base + g.experts * f32b, 1,
                null, base, 0,
                null, base, 0,
                d.input, hidden,
            );
        } else {
            try dev.projectAct(self.router, d.input, hidden, base, g.experts);
            try dev.projectAct(self.shared_gate, d.input, hidden, base + g.experts * f32b, 1);
        }
        try dev.driver.copyQueued(engine.host_mailbox.?, base, (g.experts + 1) * f32b);
        try dev.driver.copySync(engine.batch.host_x.?, d.input, hidden * f32b);

        // Enqueue GPU shared expert asynchronously while CPU runs top-8 routed experts (dev.act still holds d.input!)
        try dev.projectAct(self.shared.gate, d.input, hidden, self.sh_gate_dev, ff);
        try dev.projectAct(self.shared.up, d.input, hidden, self.sh_up_dev, ff);
        try dev.dflashSiluMul(self.sh_gate_dev, self.sh_up_dev, self.sh_gate_dev, ff);
        try dev.quantAct(self.sh_gate_dev, ff);
        try dev.projectAct(self.shared.down, self.sh_gate_dev, ff, d.update, hidden);

        const router_and_sh: *const [g.experts + 1]f32 = @ptrCast(@alignCast(engine.host_mailbox.?));
        const x_host: *const [hidden]f32 = @ptrCast(@alignCast(engine.batch.host_x.?));
        const route = routerTop8Cpu(router_and_sh[0..g.experts]);
        const sh_scale: f32 = 1.0 / (1.0 + @exp(-router_and_sh[g.experts]));

        var misses: [g.routed]cpu_moe.MissExpert = undefined;
        for (0..g.routed) |i| {
            misses[i] = .{
                .slot_bytes = self.layout.slot(self.experts_ram, route.ids[i]),
                .layout = self.layout,
                .scale = route.weights[i],
            };
        }
        const routed_out = engine.cpu_pool.run(x_host, &misses);

        var sh_out: [hidden]f32 = undefined;
        try dev.readBytes(std.mem.sliceAsBytes(&sh_out), d.update);

        var total_out: [hidden]f32 = undefined;
        for (0..hidden) |i| {
            total_out[i] = routed_out[i] + sh_scale * sh_out[i];
        }
        try dev.uploadBytes(d.update, std.mem.sliceAsBytes(&total_out));
        try dev.scatterDevice(self.res_hc_dev, d.update, d.inject);

        // 6. Save MTP residual for next self-fed draft step
        try dev.driver.copyQueued(h_out_dev, self.res_hc_dev, residual * f32b);

        // 7. MTP head HC mix + shared LM head (output.weight)
        try engine.mixDevice(self.head, self.res_hc_dev, d.input, d.inject);
        try dev.quantAct(d.input, hidden);
        const head_codec: gguf.GgmlType = @fromBackingInt(@intCast(engine.output.codec));
        if (head_codec == .q6_k or head_codec == .q4_xe2 or head_codec == .q8_xe2) {
            try dev.projectHead(engine.output, hidden, g.vocab, dev.result);
        } else {
            try dev.projectAct(engine.output, d.input, hidden, dev.result, g.vocab);
        }
    }

    /// Execute one MTP draft step and read full `[g.vocab]` logits to `out_logits`.
    pub fn step(
        self: *MtpHead,
        engine: *eng.Engine,
        token: u32,
        h_in_dev: [*]const u8,
        kv_pos: usize,
        h_out_dev: [*]u8,
        out_logits: []f32,
    ) !void {
        try self.stepCore(engine, token, h_in_dev, kv_pos, h_out_dev);
        try engine.device.readBytes(std.mem.sliceAsBytes(out_logits[0..g.vocab]), engine.device.result);
    }

    /// Execute one MTP draft step with GPU top-1024 reduction into `engine.verify_topk_{ids,vals}_pin`
    /// (8 KB PCIe copy instead of 1 MB full-vocab copy + 50x faster CPU top-k sampling).
    pub fn stepTopK(
        self: *MtpHead,
        engine: *eng.Engine,
        token: u32,
        h_in_dev: [*]const u8,
        kv_pos: usize,
        h_out_dev: [*]u8,
    ) !void {
        try self.stepCore(engine, token, h_in_dev, kv_pos, h_out_dev);
        const dev = &engine.device;
        try dev.dflashTopk16Chunks(dev.result, engine.verify_topk_ids_dev.?, engine.verify_topk_vals_dev.?, g.vocab, 1, dflash_mod.topk_chunks);
        const topk_n = dflash_mod.topk_chunks * dflash_mod.selector_top_k;
        try dev.driver.copyQueued(engine.verify_topk_ids_pin.?, engine.verify_topk_ids_dev.?, topk_n * @sizeOf(u32));
        try dev.driver.copySync(engine.verify_topk_vals_pin.?, engine.verify_topk_vals_dev.?, topk_n * f32b);
    }

    /// Lightweight KV-only append for an accepted token (enorm/hnorm -> eh_proj -> QKV -> sealkvPrepAppend).
    /// Used when all `k_draft` draft tokens are accepted (`k_acc == k_draft + 1`) so position `base_kv_pos + k_draft`
    /// is populated cleanly before advancing `kv_pos`, preventing an uninitialized hole in `self.kv`.
    fn appendKv(
        self: *MtpHead,
        engine: *eng.Engine,
        token: u32,
        h_in_dev: [*]const u8,
        kv_pos: usize,
    ) !void {
        const dev = &engine.device;
        const d = &engine.dev;

        var emb_host: [hidden]f32 = undefined;
        const emb_rb: usize = @intCast(engine.embedding.ggml_type.rowBytes(hidden));
        quant.dequantRowScalar(
            engine.embedding.ggml_type,
            engine.embedding_data[@as(usize, token) * emb_rb ..][0..emb_rb],
            &emb_host,
        );
        try dev.uploadBytes(self.emb_dev, std.mem.sliceAsBytes(&emb_host));

        try dev.mtpRmsNorm(self.emb_dev, self.enorm_dev, self.e_norm_dev, hidden);
        try dev.mtpRmsNorm(h_in_dev, self.hnorm_dev, self.h_norm_dev, residual);

        try dev.quantAct(self.e_norm_dev, hidden);
        try dev.projectAct(self.fc_embedding, self.e_norm_dev, hidden, self.e_proj_dev, hidden);

        try dev.quantActBatched(self.h_norm_dev, engine.batch.act, g.streams, hidden);
        try dev.gemmBatched(self.fc_hidden, self.h_norm_dev, engine.batch.act, g.streams, hidden, self.res_hc_dev, hidden);
        try dev.mtpAddBroadcast(self.res_hc_dev, self.e_proj_dev, hidden, g.streams);

        try engine.mixDevice(self.attn, self.res_hc_dev, d.input, d.inject);
        const qg_n = g.q_heads * 2 * g.head_dim;
        const kv_n = g.kv_heads * g.head_dim;
        if (gpu.Gpu.isMultiCodec(self.qsa.q.codec) and gpu.Gpu.isMultiCodec(self.qsa.k.codec) and gpu.Gpu.isMultiCodec(self.qsa.v.codec)) {
            try dev.multiProj4(
                self.qsa.q, engine.qsa_qg_dev, qg_n,
                self.qsa.k, engine.qsa_k_dev, kv_n,
                self.qsa.v, engine.qsa_v_dev, kv_n,
                null, engine.qsa_v_dev, 0,
                d.input, hidden,
            );
        } else {
            try dev.projectAct(self.qsa.q, d.input, hidden, engine.qsa_qg_dev, qg_n);
            try dev.projectAct(self.qsa.k, d.input, hidden, engine.qsa_k_dev, kv_n);
            try dev.projectAct(self.qsa.v, d.input, hidden, engine.qsa_v_dev, kv_n);
        }
        try dev.sealkvPrepAppend(
            engine.qsa_qg_dev,
            engine.qsa_k_dev,
            engine.qsa_v_dev,
            self.qsa.q_norm_dev,
            self.qsa.k_norm_dev,
            engine.qsa_q,
            engine.qsa_gate,
            self.kv,
            kv_pos,
        );
    }

    /// Commit `k_acc` accepted tokens into the MTP SealKV cache after `verifyBlock`:
    /// fills the `base_kv_pos + k_draft` KV slot if all `k_draft` drafts were accepted,
    /// then seals any newly eligible 16-row blocks strictly over accepted positions.
    pub fn commit(
        self: *MtpHead,
        engine: *eng.Engine,
        base_kv_pos: usize,
        k_draft: usize,
        k_acc: usize,
        last_draft_tok: u32,
    ) !void {
        if (k_acc > k_draft and k_draft > 0) {
            const h_in = self.verify_h_dev + (k_draft - 1) * residual * f32b;
            try self.appendKv(engine, last_draft_tok, h_in, base_kv_pos + k_draft);
        }
        const new_pos = base_kv_pos + k_acc;
        const old_M = sealkv.sealedEnd(base_kv_pos);
        const new_M = sealkv.sealedEnd(new_pos);
        if (new_M > old_M) {
            try engine.device.sealkvSealRange(
                self.kv,
                engine.kv_layout,
                self.kv.ring_k,
                self.kv.ring_v,
                old_M,
                new_M,
                new_pos,
                1,
            );
        }
        self.kv_pos = new_pos;
    }
};

test "routerTop8Cpu selects top-8 and normalizes weights to 1.0" {
    var logits: [g.experts]f32 = @splat(-10.0);
    logits[7] = 5.0;
    logits[42] = 4.0;
    logits[100] = 3.0;
    logits[200] = 2.0;
    logits[1] = 1.5;
    logits[2] = 1.0;
    logits[3] = 0.5;
    logits[4] = 0.25;
    const r = routerTop8Cpu(&logits);
    try std.testing.expectEqual(@as(u16, 7), r.ids[0]);
    try std.testing.expectEqual(@as(u16, 42), r.ids[1]);
    try std.testing.expectEqual(@as(u16, 100), r.ids[2]);
    try std.testing.expectEqual(@as(u16, 200), r.ids[3]);
    var sum: f32 = 0.0;
    for (r.weights) |w| sum += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
}
