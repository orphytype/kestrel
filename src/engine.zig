const std = @import("std");
const build_options = @import("build_options");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const pack = @import("pack.zig");
const ops = @import("ops.zig");
const quant = @import("quant_cpu.zig");
const gpu = @import("gpu.zig");
const Cache = @import("expert_cache.zig").Cache;
const Sparse = @import("sparse.zig").Sparse;
const QsaStage = @import("qsa.zig").Stage;
const tok = @import("tokenizer.zig");
const kvq = @import("kvq.zig");
pub const sealkv = @import("sealkv.zig");
const cpu_moe = @import("cpu_moe.zig");
const vision_mod = @import("vision.zig");
pub const dflash_mod = @import("dflash.zig");
pub const mtp_mod = @import("mtp.zig");
pub const lora_mod = @import("lora.zig");
const direct_io = @import("direct_io.zig");
const profiler = @import("profiler.zig");
const context_pool = @import("context_pool.zig");
const ui = @import("ui.zig");
const prefill = @import("prefill.zig");
const speculative = @import("speculative.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Matrix = gpu.Matrix;
const hidden = g.hidden;
const residual = g.residual;
const nstate = g.value * g.state_dim;
const max_cache_slots = g.layers * g.experts;
pub const stage_batch = 16;
pub const qsa_kv_row_bytes: usize = (g.head_dim / 32) * 18;

extern "kernel32" fn VirtualLock(*const anyopaque, usize) callconv(.winapi) i32;
extern "kernel32" fn SetProcessWorkingSetSize(?*anyopaque, usize, usize) callconv(.winapi) i32;
extern "kernel32" fn SetProcessWorkingSetSizeEx(?*anyopaque, usize, usize, u32) callconv(.winapi) i32;
extern "kernel32" fn GetCurrentProcess() callconv(.winapi) ?*anyopaque;

pub const Promotion = struct { layer: u16, slot: u16, expert: u16, evicted: u16 = std.math.maxInt(u16), stage_idx: u16 = 0 };

pub const Hc = struct {
    norm: []const f32,
    norm_dev: [*]u8,
    down: Matrix,
    up: Matrix,
    inject: ?Matrix,
};

const Gdn = struct {
    qkv: Matrix,
    gate: Matrix,
    alpha: Matrix,
    beta: Matrix,
    a: []const f32,
    bias: []const f32,
    conv: []const f32,
    norm: []const f32,
    a_dev: [*]u8,
    bias_dev: [*]u8,
    conv_dev: [*]u8,
    norm_dev: [*]u8,
    output: Matrix,
    state: usize,
};

const Dev = struct {
    x: [*]u8 = undefined,
    input: [*]u8 = undefined,
    update: [*]u8 = undefined,
    inject: [*]u8 = undefined,
    norm: [*]u8 = undefined,
    low: [*]u8 = undefined,
    gates: [*]u8 = undefined,
    qkv: [*]u8 = undefined,
    gvalue: [*]u8 = undefined,
    gate: [*]u8 = undefined,
    decay: [*]u8 = undefined,
    beta: [*]u8 = undefined,
    y: [*]u8 = undefined,
    history: [*]u8 = undefined,
};

pub const Qsa = struct {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: []const f32,
    k_norm: []const f32,
    q_norm_dev: [*]u8,
    k_norm_dev: [*]u8,
    idx_q: Matrix,
    idx_k: Matrix,
    idx_q_norm: []const f32,
    idx_k_norm: []const f32,
    output: Matrix,
    state: usize,
};

const Ple = struct {
    key: Matrix,
    value: Matrix,
    query_norm: []const f32,
    key_norm: []const f32,
    conv_norm: []const f32,
    conv: []const f32,
    query_norm_dev: [*]u8,
    key_norm_dev: [*]u8,
    conv_norm_dev: [*]u8,
    conv_dev: [*]u8,
};

const BatchDev = struct {
    x: [*]u8 = undefined,
    norm: [*]u8 = undefined,
    gates: [*]u8 = undefined,
    input: [*]u8 = undefined,
    update: [*]u8 = undefined,
    low: [*]u8 = undefined,
    inject: [*]u8 = undefined,
    act: [*]u8 = undefined,
    act2: [*]u8 = undefined,
    qkv: [*]u8 = undefined,
    gate: [*]u8 = undefined,
    gvalue: [*]u8 = undefined,
    y: [*]u8 = undefined,
    k_tmp: [*]u8 = undefined,
    v_tmp: [*]u8 = undefined,
    kv_stage_k: [*]u8 = undefined,
    kv_stage_v: [*]u8 = undefined,
    decay: [*]u8 = undefined,
    beta: [*]u8 = undefined,
    router_logits: [*]u8 = undefined,
    shared_gate: [*]u8 = undefined,
    sel_ids: [*]u8 = undefined,
    sel_w: [*]u8 = undefined,
    moe_hidden: [*]u8 = undefined,
    moe_tok_ids: [*]u8 = undefined,
    moe_tok_w: [*]u8 = undefined,
    moe_desc: [*]u8 = undefined,
    moe_stage: [2][*]u8 = undefined,
    host_x: ?[*]u8 = null,
    host_ple: ?[*]u8 = null,
    host_desc: ?[*]u8 = null,
    host_bucket_tok: ?[*]u8 = null,
    host_bucket_w: ?[*]u8 = null,
    host_pf_x: ?[*]u8 = null,
    host_pf_out: ?[*]u8 = null,
    host_stage: [2]?[*]u8 = .{ null, null },
    pf_xq: []quant.ActQ8_32Cpu = undefined,
    cpu_tmp: [*]u8 = undefined,
    macro_update: [*]u8 = undefined,
    macro_act: [*]u8 = undefined,
};

pub const Layer = struct {
    attn: Hc,
    ffn: Hc,
    attention: union(enum) { gdn: Gdn, qsa: Qsa },
    router: Matrix,
    shared_gate: Matrix,
    shared: gpu.Expert,
    cache: Cache,
};

pub const TensorSource = struct {
    prefix: []const u8,
    model: *Engine,

    pub fn info(self: TensorSource, stem: []const u8) !gguf.TensorInfo {
        var name: [112]u8 = undefined;
        const key = try std.fmt.bufPrint(&name, "{s}{s}", .{ self.prefix, stem });
        return self.model.file.getTensor(key) orelse {
            std.debug.print("Missing tensor {s}\n", .{key});
            return error.MissingTensor;
        };
    }

    pub fn matrix(self: TensorSource, stem: []const u8, cols: usize, rows: usize) !Matrix {
        const t = try self.info(stem);
        if (t.experts() != 1 or t.cols() != cols or t.rows() != rows or t.ggml_type == .i8)
            return error.InvalidMatrixShape;
        const total_bytes: usize = @intCast(t.byte_size);
        const device = try self.model.device.allocDevice(total_bytes);
        const file_off = self.model.file.tensorFileOffset(t);
        const stg = self.model.load_stage.?;
        const chunk_cap: usize = 32 * 1024 * 1024;
        const rb: usize = @intCast(t.ggml_type.rowBytes(cols));
        const has_lora = if (self.model.active_loras) |ls| ls.hasTarget(t.name) else false;
        if (has_lora) {
            const ls = self.model.active_loras.?;
            const rows_per_chunk = @max(@as(usize, 1), chunk_cap / rb);
            var row_off: usize = 0;
            var applied_here: usize = 0;
            while (row_off < rows) {
                const take_rows = @min(rows_per_chunk, rows - row_off);
                const byte_off = row_off * rb;
                const n = take_rows * rb;
                try self.model.direct_file.readAt(file_off + byte_off, stg[0..n]);
                applied_here = try lora_mod.applyRowRangeToBuffer(ls.matrices, t.name, t.ggml_type, cols, rows, row_off, take_rows, stg[0..n]);
                try self.model.device.driver.copySync(device + byte_off, stg, n);
                row_off += take_rows;
            }
            ls.applied_count += applied_here;
        } else {
            var off: usize = 0;
            while (off < total_bytes) {
                const n = @min(chunk_cap, total_bytes - off);
                try self.model.direct_file.readAt(file_off + off, stg[0..n]);
                try self.model.device.driver.copySync(device + off, stg, n);
                off += n;
            }
        }
        return .{ .memory = device, .codec = @backingInt(t.ggml_type), .stride = @intCast(rb) };
    }

    pub fn values(self: TensorSource, stem: []const u8, elements: usize) ![]const f32 {
        const t = try self.info(stem);
        if (t.cols() * t.rows() * t.experts() != elements) return error.InvalidVectorShape;
        const total_bytes: usize = @intCast(t.byte_size);
        const file_off = self.model.file.tensorFileOffset(t);
        const a = self.model.arena.allocator();
        if (t.ggml_type == .f32) {
            const f = try a.alloc(f32, elements);
            try self.model.direct_file.readAt(file_off, std.mem.sliceAsBytes(f));
            return f;
        }
        if (t.ggml_type != .f16 and t.ggml_type != .bf16) return error.InvalidVectorType;
        const raw = try self.model.alloc.alloc(u8, total_bytes);
        defer self.model.alloc.free(raw);
        try self.model.direct_file.readAt(file_off, raw);
        const f = try a.alloc(f32, elements);
        quant.dequantRowScalar(t.ggml_type, raw, f);
        return f;
    }

    pub fn hyper(self: TensorSource, comptime stem: []const u8, comptime inject: bool) !Hc {
        const norm = try self.values(stem ++ "norm.weight", residual);
        return .{
            .norm = norm,
            .norm_dev = try self.model.deviceVec(norm),
            .down = try self.matrix(stem ++ "down.weight", residual, g.rank),
            .up = try self.matrix(stem ++ "up.weight", g.rank, residual),
            .inject = if (inject) try self.matrix(stem ++ "inject.weight", residual, g.streams) else null,
        };
    }

    fn gdn(self: TensorSource, state: usize) !Gdn {
        const a = try self.values("ssm_a", g.gdn_v_heads);
        const bias = try self.values("ssm_dt.bias", g.gdn_v_heads);
        const conv = try self.values("ssm_conv1d.weight", g.conv_kernel * g.conv_width);
        const norm = try self.values("ssm_norm.weight", g.state_dim);
        return .{
            .qkv = try self.matrix("attn_qkv.weight", hidden, g.conv_width),
            .gate = try self.matrix("attn_gate.weight", hidden, g.value),
            .alpha = try self.matrix("ssm_alpha.weight", hidden, g.gdn_v_heads),
            .beta = try self.matrix("ssm_beta.weight", hidden, g.gdn_v_heads),
            .a = a,
            .bias = bias,
            .conv = conv,
            .norm = norm,
            .a_dev = try self.model.deviceVec(a),
            .bias_dev = try self.model.deviceVec(bias),
            .conv_dev = try self.model.deviceVec(conv),
            .norm_dev = try self.model.deviceVec(norm),
            .output = try self.matrix("ssm_out.weight", g.value, hidden),
            .state = state,
        };
    }

    pub fn qsa(self: TensorSource, state: usize) !Qsa {
        const q_norm = try self.values("attn_q_norm.weight", g.head_dim);
        const k_norm = try self.values("attn_k_norm.weight", g.head_dim);
        return .{
            .q = try self.matrix("attn_q.weight", hidden, 2 * g.q_heads * g.head_dim),
            .k = try self.matrix("attn_k.weight", hidden, g.kv_heads * g.head_dim),
            .v = try self.matrix("attn_v.weight", hidden, g.kv_heads * g.head_dim),
            .q_norm = q_norm,
            .k_norm = k_norm,
            .q_norm_dev = try self.model.deviceVec(q_norm),
            .k_norm_dev = try self.model.deviceVec(k_norm),
            .idx_q = try self.matrix("indexer.q_proj.weight", hidden, g.index_heads * g.index_dim),
            .idx_k = try self.matrix("indexer.k_proj.weight", hidden, g.index_dim),
            .idx_q_norm = try self.values("indexer.q_norm.weight", g.index_dim),
            .idx_k_norm = try self.values("indexer.k_norm.weight", g.index_dim),
            .output = try self.matrix("attn_output.weight", g.q_heads * g.head_dim, hidden),
            .state = state,
        };
    }
};

pub const Stats = struct {
    hits: u64,
    misses: u64,

    pub fn hitRate(s: Stats) f64 {
        const total = s.hits + s.misses;
        return if (total == 0) 0 else @as(f64, @floatFromInt(s.hits)) / @as(f64, @floatFromInt(total));
    }
};

pub const QsaKvDev = sealkv.LayerDev;

pub const AsstCacheEntry = struct {
    tool_id: []u8 = &.{},
    tokens: []u32 = &.{},
    had_thinking: bool = true,
};

pub const SamplingOverrides = struct {
    think_budget: usize = 0,
    temp: ?f32 = null,
    think_temp: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
    cjk_guard: ?tok.CjkGuard = null,
};

const MEMORYSTATUSEX = extern struct {
    dwLength: u32,
    dwMemoryLoad: u32,
    ullTotalPhys: u64,
    ullAvailPhys: u64,
    ullTotalPageFile: u64,
    ullAvailPageFile: u64,
    ullTotalVirtual: u64,
    ullAvailVirtual: u64,
    ullAvailExtendedVirtual: u64,
};

extern "kernel32" fn GlobalMemoryStatusEx(*MEMORYSTATUSEX) callconv(.winapi) i32;

fn querySystemRamBytes() struct { total: u64, avail: u64 } {
    var ms: MEMORYSTATUSEX = std.mem.zeroes(MEMORYSTATUSEX);
    ms.dwLength = @sizeOf(MEMORYSTATUSEX);
    if (GlobalMemoryStatusEx(&ms) == 0) return .{ .total = 0, .avail = 0 };
    return .{ .total = ms.ullTotalPhys, .avail = ms.ullAvailPhys };
}

pub fn clampAutoL2RamGb(target_gb: usize, total_phys_bytes: u64, avail_phys_bytes: u64) usize {
    if (total_phys_bytes == 0) return target_gb;
    const gib: u64 = 1024 * 1024 * 1024;
    const total_gb: usize = @intCast(total_phys_bytes / gib);
    const avail_gb: usize = @intCast(avail_phys_bytes / gib);
    // Reserve headroom for Windows, DWM, PLE cache, and active apps so L2 never swaps to pagefile.
    const reserve_total: usize = @max(@as(usize, 4), total_gb / 4);
    const max_from_total: usize = total_gb -| reserve_total;
    const max_from_avail: usize = avail_gb -| 2;
    const safe_cap: usize = @min(max_from_total, max_from_avail);
    return @min(target_gb, safe_cap);
}

pub const VramPlan = struct {
    cap_mib: usize,
    cap_bytes: usize,
    expert_slots: usize,
    all_experts_resident: bool,
    l2_slots_needed: usize,
};

pub fn computeVramPlan(
    vram_total_bytes: u64,
    vram_cap_mb: usize,
    est_fixed_bytes: usize,
    slot_est: usize,
    requested_slots: usize,
) VramPlan {
    const total_mib: usize = @intCast(vram_total_bytes / (1024 * 1024));
    const cap_mib: usize = if (vram_cap_mb > 0)
        vram_cap_mb
    else if (total_mib < 4096)
        8900
    else if (total_mib < 11 * 1024)
        (total_mib * 76) / 100
    else if (total_mib <= 13 * 1024)
        (total_mib * 75) / 100
    else if (total_mib <= 20 * 1024)
        (total_mib * 78) / 100
    else
        total_mib -| @max(@as(usize, 2048), (total_mib * 8) / 100);
    const cap_bytes = cap_mib * 1024 * 1024;
    const min_slots: usize = g.layers * g.routed;
    var eff_slots: usize = @min(requested_slots, @as(usize, max_cache_slots));
    if (est_fixed_bytes < cap_bytes) {
        const avail = cap_bytes - est_fixed_bytes;
        const max_safe = avail / @max(slot_est, 1);
        if (eff_slots > max_safe) {
            eff_slots = @max(min_slots, max_safe);
        }
    } else if (eff_slots > min_slots) {
        eff_slots = min_slots;
    }
    const all_res = (eff_slots >= max_cache_slots);
    return .{
        .cap_mib = cap_mib,
        .cap_bytes = cap_bytes,
        .expert_slots = eff_slots,
        .all_experts_resident = all_res,
        .l2_slots_needed = max_cache_slots -| eff_slots,
    };
}

pub const Engine = struct {

    alloc: Allocator,
    io: Io,
    arena: std.heap.ArenaAllocator,
    file: gguf.GgufFile,
    direct_file: direct_io.DirectFile,
    l2_cache: direct_io.L2ExpertCache = undefined,
    l2_ready: bool = false,
    shard: gguf.GgufFile,
    ple: pack.Ple,
    ple_cache: direct_io.PleCache,
    load_stage: ?[*]u8 = null,
    embedding_data: []u8 = &.{},

    vram_slot_map_host: [g.layers * g.experts]i16 = @splat(-1),
    vram_slot_map_stage: ?[*]u8 = null,
    vram_slot_map_dev: [*]u8 = undefined,
    layer_moe_info_dev: [*]u8 = undefined,
    dev_hybrid_experts: [*]u8 = undefined,
    dev_route_pkt: [*]u8 = undefined,
    host_mailbox: ?[*]u8 = null,
    host_cpu_out: ?[*]u8 = null,
    decode_seq: u32 = 0,
    token_misses: [g.layers * g.routed]struct { layer: u16, expert: u16 } = undefined,
    n_token_misses: usize = 0,
    miss_freq: [g.layers][g.experts]u8 = @splat(@splat(0)),
    promote_cursor: usize = 0,
    decode_tok_counter: u64 = 0,

    tokenizer: tok.Tokenizer,
    device: gpu.Gpu,
    staging: ?[*]u8 = null,
    gdn_state: [*]u8 = undefined,
    gdn_history: [g.gdn_layers][g.conv_kernel - 1][g.conv_width]f32 = undefined,
    ple_history: [(g.conv_kernel - 1) * g.ple_order][g.residual]f32 = undefined,
    sparse: Sparse,
    layers: [g.layers]Layer = undefined,
    ple_weights: Ple = undefined,
    embedding: gguf.TensorInfo = undefined,
    output: Matrix = undefined,
    head: Hc = undefined,
    context: usize,
    tokens: std.ArrayList(u32) = .empty,
    logits: []f32,
    locked_bytes: usize = 0,
    expert_slots: usize = 0,
    max_slot_stride: usize = 0,
    all_experts_resident: bool = false,
    l1_preloaded: bool = false,
    usm: bool = false,
    usm_ready: bool = false,
    usm_chunks: [g.layers][]u8 = undefined,
    table_host: []gpu.Expert = undefined,
    table_dev: [*]u8 = undefined,
    sel_ids: [*]u8 = undefined,
    sel_w: [*]u8 = undefined,
    route_host: [*]u8 = undefined,
    pending: std.ArrayListUnmanaged(Promotion) = .empty,

    prof: [13]u64 = @splat(0),
    profile_detail: bool = false,
    dprof: profiler.DecodeProfile = .{},
    moe_clock: Io.Timestamp = undefined,

    dev: Dev = .{},
    batch: BatchDev = .{},
    ple_history_dev: [*]u8 = undefined,
    ple_emb_dev: [*]u8 = undefined,
    ple_key_dev: [*]u8 = undefined,
    ple_val_dev: [*]u8 = undefined,
    qsa_qg_dev: [*]u8 = undefined,
    qsa_k_dev: [*]u8 = undefined,
    qsa_v_dev: [*]u8 = undefined,
    cpu_pool: *cpu_moe.Pool = undefined,

    vision: ?*vision_mod.Vision = null,
    vision_embeds: ?[]const f32 = null,
    vision_cursor: usize = 0,
    image_pad_id: ?u32 = null,
    last_vision_hash: u64 = 0,
    req_vision_hash: u64 = 0,

    dflash: ?*dflash_mod.DFlash2 = null,
    active_loras: ?*lora_mod.LoraSet = null,
    lora_label: []const u8 = "",
    dflash_aux_dev: ?[*]u8 = null,
    dflash_tap_start: usize = std.math.maxInt(usize),
    dflash_k: usize = 4,
    mtp: ?*mtp_mod.MtpHead = null,
    mtp_k: usize = 3,
    verify_gdn_state: ?[*]u8 = null,
    verify_gdn_hist: ?[*]u8 = null,
    verify_ple_hist: ?[*]u8 = null,
    verify_ple_x0: ?[*]u8 = null,
    verify_ple_key: ?[*]u8 = null,
    verify_ple_val: ?[*]u8 = null,
    verify_gdn_qkv: ?[*]u8 = null,
    verify_gdn_decay: ?[*]u8 = null,
    verify_gdn_beta: ?[*]u8 = null,
    verify_qsa_stage_k: ?[*]u8 = null,
    verify_qsa_stage_v: ?[*]u8 = null,
    verify_logits_dev: ?[*]u8 = null,
    verify_logits_host: ?[]f32 = null,
    verify_topk_ids_dev: ?[*]u8 = null,
    verify_topk_vals_dev: ?[*]u8 = null,
    verify_topk_ids_pin: ?[*]u8 = null,
    verify_topk_vals_pin: ?[*]u8 = null,
    verify_tasks_dev: ?[*]u8 = null,
    verify_tasks_pin: ?[*]u8 = null,
    verify_act_pin: ?[*]u8 = null,

    in_side_req: bool = false,
    prefill_base_off: usize = 0,
    prefill_total_new: usize = 0,
    prefill_start_ns: i128 = 0,
    cancel_cb: ?CancelFn = null,
    ctx_pool: [6]CtxSlot = @splat(.{}),
    ctx_pool_clock: u64 = 0,
    asst_cache: [256]AsstCacheEntry = @splat(.{}),
    asst_cache_next: usize = 0,
    sampling: SamplingOverrides = .{},
    ckpt_valid: bool = false,
    ckpt_tokens: std.ArrayList(u32) = .empty,
    ckpt_gdn: ?[]u8 = null,
    ckpt_hist: ?[]u8 = null,
    ckpt_ple_dev: ?[]u8 = null,
    ckpt_ring_k: ?[]u8 = null,
    ckpt_ring_v: ?[]u8 = null,
    ckpt_logits: ?[]f32 = null,
    ckpt_gdn_h: [g.gdn_layers][g.conv_kernel - 1][g.conv_width]f32 = undefined,
    ckpt_ple_h: [(g.conv_kernel - 1) * g.ple_order][g.residual]f32 = undefined,
    host_x: []f32 = undefined,
    prefer_batched_decode: bool = build_options.is_acm,
    batched_decode: bool = false,
    pending_cpu_out_layer: ?usize = null,

    kv_mode: sealkv.Mode = .k4v4,
    kv_layout: sealkv.LayerLayout = undefined,
    qsa_kv: [g.qsa_layers]QsaKvDev = undefined,
    qsa_rows: usize = 0,
    qsa_gpu: bool = true,
    qsa_q: [*]u8 = undefined,
    qsa_gate: [*]u8 = undefined,
    qsa_sparse: ?QsaStage = null,
    qsa_sparse_tail_k: ?[*]u8 = null,
    qsa_sparse_tail_v: ?[*]u8 = null,

    qsa_stage: [g.qsa_layers]struct {
        k: [g.kv_heads]kvq.Q8Row,
        v: [g.kv_heads]kvq.Q8Row,
        q: [g.q_heads][g.head_dim]f32,
        gate: [g.q_heads][g.head_dim]f32,
    } = undefined,

    pub fn init(io: Io, alloc: Allocator, path: []const u8, ple_path: []const u8, context: usize, cache_slots: usize, pin: bool, usm: bool, l2_ram_gb: usize, vram_cap_mb: usize, reserve_dflash_mb: usize) !*Engine {
        return initEx(io, alloc, path, ple_path, context, cache_slots, pin, usm, l2_ram_gb, vram_cap_mb, reserve_dflash_mb, null, .k4v4);
    }

    pub fn initEx(io: Io, alloc: Allocator, path: []const u8, ple_path: []const u8, context_opt: ?usize, cache_slots: usize, pin: bool, usm: bool, l2_ram_gb_opt: ?usize, vram_cap_mb: usize, reserve_dflash_mb: usize, gpu_index: ?usize, kv_mode_opt: ?sealkv.Mode) !*Engine {
        return initExLora(io, alloc, path, ple_path, context_opt, cache_slots, pin, usm, l2_ram_gb_opt, vram_cap_mb, reserve_dflash_mb, gpu_index, kv_mode_opt, &.{});
    }

    pub fn initExLora(io: Io, alloc: Allocator, path: []const u8, ple_path: []const u8, context_opt: ?usize, cache_slots: usize, pin: bool, usm: bool, l2_ram_gb_opt: ?usize, vram_cap_mb: usize, reserve_dflash_mb: usize, gpu_index: ?usize, kv_mode_opt: ?sealkv.Mode, lora_specs: []const []const u8) !*Engine {
        if (cache_slots < g.layers * g.routed or cache_slots > max_cache_slots)
            return error.InvalidSettings;
        try quant.requireAvx2();
        const self = try alloc.create(Engine);
        errdefer alloc.destroy(self);

        var file = try gguf.GgufFile.openHeaderOnly(io, alloc, path);
        errdefer file.close();
        try g.validateTrunk(&file);
        try pack.validateOraPack(&file);
        var direct_file = try direct_io.DirectFile.open(alloc, path);
        errdefer direct_file.close();
        var shard = try gguf.GgufFile.openHeaderOnly(io, alloc, ple_path);
        errdefer shard.close();
        const ple = try pack.Ple.init(&file, &shard);
        const ple_row_bytes: usize = @intCast(ple.info.ggml_type.rowBytes(g.ple_dim));
        var gpu_device = try gpu.Gpu.initDevice(alloc, 0, gpu_index);
        errdefer gpu_device.deinit();
        const vram_bytes = gpu_device.driver.vram_total_bytes;
        const is_8gb_class = vram_bytes >= 4 * 1024 * 1024 * 1024 and vram_bytes < 9 * 1024 * 1024 * 1024;
        const is_10gb_class = vram_bytes >= 9 * 1024 * 1024 * 1024 and vram_bytes < 11 * 1024 * 1024 * 1024;
        const kv_mode: sealkv.Mode = kv_mode_opt orelse if (is_8gb_class) .k4v2 else .k4v4;
        const context: usize = context_opt orelse if (is_8gb_class)
            (if (kv_mode == .k2v2) @as(usize, 131072) else @as(usize, 65536))
        else if (is_10gb_class and kv_mode != .k2v2)
            131072
        else
            196608;
        const ram = querySystemRamBytes();
        const raw_l2_gb: usize = l2_ram_gb_opt orelse if (is_8gb_class or is_10gb_class) 16 else 14;
        const l2_ram_gb: usize = if (l2_ram_gb_opt != null) raw_l2_gb else clampAutoL2RamGb(raw_l2_gb, ram.total, ram.avail);
        if (context == 0 or context > g.context_limit) return error.InvalidSettings;
        if (l2_ram_gb_opt == null and l2_ram_gb < raw_l2_gb) {
            ui.printWarn("clamped L2 RAM {d} -> {d} GiB ({d} GiB free)", .{
                raw_l2_gb, l2_ram_gb, ram.avail / (1024 * 1024 * 1024),
            });
        }
        const low_ram = ram.total > 0 and ram.total <= 18 * 1024 * 1024 * 1024;
        const ple_cache_mib: usize = if (low_ram) 256 else if (vram_bytes >= 22 * 1024 * 1024 * 1024) 1024 else if (is_8gb_class or is_10gb_class) 384 else 512;
        var ple_cache = try direct_io.PleCache.init(alloc, ple_path, ple.offset, ple_row_bytes, ple_cache_mib);
        errdefer ple_cache.deinit();
        var tokenizer = try tok.Tokenizer.init(alloc, &file);
        errdefer tokenizer.deinit();
        var sparse = try Sparse.init(alloc, context);
        errdefer sparse.deinit();
        const cpu_pool = try cpu_moe.Pool.init(alloc);
        errdefer cpu_pool.deinit(alloc);
        const logits = try alloc.alloc(f32, g.vocab);
        errdefer alloc.free(logits);
        self.* = .{
            .alloc = alloc,
            .io = io,
            .arena = std.heap.ArenaAllocator.init(alloc),
            .file = file,
            .direct_file = direct_file,
            .shard = shard,
            .ple = ple,
            .ple_cache = ple_cache,
            .tokenizer = tokenizer,
            .device = gpu_device,
            .sparse = sparse,
            .cpu_pool = cpu_pool,
            .context = context,
            .logits = logits,
            .usm = usm,
            .kv_mode = kv_mode,
        };
        errdefer {
            if (self.load_stage) |p| self.device.driver.freeMem(p);
            if (self.embedding_data.len > 0) alloc.free(self.embedding_data);
            if (self.l2_ready) self.l2_cache.deinit();
            if (self.staging) |staging| self.device.driver.freeMem(staging);
            if (self.vram_slot_map_stage) |p| self.device.driver.freeMem(p);
            if (self.host_mailbox) |p| self.device.driver.freeMem(p);
            if (self.host_cpu_out) |p| self.device.driver.freeMem(p);
            gpu_device = self.device;
            self.arena.deinit();
        }
        var lora_set: ?lora_mod.LoraSet = null;
        var lora_t0 = Io.Clock.awake.now(io);
        if (lora_specs.len > 0) {
            lora_t0 = Io.Clock.awake.now(io);
            lora_set = try lora_mod.loadSpecs(io, alloc, lora_specs);
            self.active_loras = &lora_set.?;
        }
        defer {
            self.active_loras = null;
            if (lora_set) |*ls| ls.deinit();
        }
        try self.load(cache_slots, pin, l2_ram_gb, vram_cap_mb, reserve_dflash_mb);
        if (lora_set) |*ls| {
            const ldt = @as(f64, @floatFromInt(lora_t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) * 1e-9;
            if (ls.applied_count == 0) {
                ui.printWarn("LoRA: 0/{d} adapter matrices matched packed tensors", .{ls.matrices.len});
            } else {
                std.debug.print("  {s}✓{s} LoRA merged {d}/{d} matrices in VRAM ({d:.2}s)\n", .{ ui.a(ui.bgrn), ui.a(ui.rst), ls.applied_count, ls.matrices.len, ldt });
            }
        }
        if (self.qsa_sparse != null) {
            self.sparse.setPacketSink(.{ .ctx = &self.qsa_sparse.?, .upload = QsaStage.uploadSealed });
        }
        self.image_pad_id = self.tokenizer.vocab.get("<|image_pad|>");
        try self.reset();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const alloc = self.alloc;
        self.tokens.deinit(alloc);
        self.ckpt_tokens.deinit(alloc);
        for (&self.asst_cache) |*e| {
            if (e.tool_id.len > 0) alloc.free(e.tool_id);
            if (e.tokens.len > 0) alloc.free(e.tokens);
        }
        for (&self.ctx_pool) |*slot| {
            if (slot.state) |st| {
                st.deinit(alloc);
                slot.state = null;
            }
        }
        if (self.ckpt_gdn) |p| alloc.free(p);
        if (self.ckpt_hist) |p| alloc.free(p);
        if (self.ckpt_ple_dev) |p| alloc.free(p);
        if (self.ckpt_ring_k) |p| alloc.free(p);
        if (self.ckpt_ring_v) |p| alloc.free(p);
        if (self.ckpt_logits) |p| alloc.free(p);
        alloc.free(self.logits);
        if (self.vision) |v| v.deinit();
        if (self.dflash) |df| df.deinit();
        if (self.mtp) |m| m.deinit();
        if (self.verify_logits_host) |vl| alloc.free(vl);
        if (self.verify_topk_ids_pin) |p| self.device.driver.freeMem(p);
        if (self.verify_topk_vals_pin) |p| self.device.driver.freeMem(p);
        if (self.verify_tasks_pin) |p| self.device.driver.freeMem(p);
        if (self.verify_act_pin) |p| self.device.driver.freeMem(p);
        self.cpu_pool.deinit(alloc);
        self.sparse.deinit();
        self.tokenizer.deinit();
        self.arena.deinit();

        if (self.embedding_data.len > 0) alloc.free(self.embedding_data);
        if (self.l2_ready) self.l2_cache.deinit();
        self.ple_cache.deinit();
        self.direct_file.close();
        if (self.vram_slot_map_stage) |p| self.device.driver.freeMem(p);
        if (self.host_mailbox) |p| self.device.driver.freeMem(p);
        if (self.host_cpu_out) |p| self.device.driver.freeMem(p);
        if (self.staging) |p| self.device.driver.freeMem(p);
        if (self.batch.host_x) |p| self.device.driver.freeMem(p);
        if (self.batch.host_ple) |p| self.device.driver.freeMem(p);
        if (self.batch.host_desc) |p| self.device.driver.freeMem(p);
        if (self.batch.host_bucket_tok) |p| self.device.driver.freeMem(p);
        if (self.batch.host_bucket_w) |p| self.device.driver.freeMem(p);
        if (self.batch.host_pf_x) |p| self.device.driver.freeMem(p);
        if (self.batch.host_pf_out) |p| self.device.driver.freeMem(p);
        if (self.batch.host_stage[0]) |p| self.device.driver.freeMem(p);
        if (self.batch.host_stage[1]) |p| self.device.driver.freeMem(p);
        if (self.qsa_sparse) |*qs| qs.deinit();
        self.device.deinit();
        self.shard.close();
        self.file.close();
        alloc.destroy(self);
    }

    fn load(self: *Engine, cache_slots: usize, pin: bool, l2_ram_gb: usize, vram_cap_mb: usize, reserve_dflash_mb: usize) !void {
        _ = pin;

        self.load_stage = try self.device.driver.allocHost(32 * 1024 * 1024, 4096);
        defer {
            if (self.load_stage) |p| self.device.driver.freeMem(p);
            self.load_stage = null;
        }
        const base: TensorSource = .{ .prefix = "", .model = self };
        self.embedding = try base.info("token_embd.weight");
        if (self.embedding.rows() != g.vocab or self.embedding.cols() != g.hidden) return error.InvalidEmbedding;
        self.embedding_data = try self.alloc.alloc(u8, @intCast(self.embedding.byte_size));
        try self.direct_file.readAt(self.file.tensorFileOffset(self.embedding), self.embedding_data);
        self.output = try base.matrix("output.weight", g.hidden, g.vocab);
        self.head = try base.hyper("output_hc_", false);
        self.gdn_state = try self.device.allocDevice(g.gdn_layers * nstate * @sizeOf(f32));

        self.qsa_rows = @min(self.context, 262144);
        self.kv_layout = sealkv.LayerLayout.init(self.kv_mode, self.qsa_rows);
        const kv_lay = self.kv_layout;
        for (&self.qsa_kv) |*kv| {
            kv.* = .{
                .sink_k = try self.device.allocDevice(kv_lay.sinkBytes()),
                .sink_v = try self.device.allocDevice(kv_lay.sinkBytes()),
                .ring_k = try self.device.allocDevice(kv_lay.ringBytes()),
                .ring_v = try self.device.allocDevice(kv_lay.ringBytes()),
                .k_codes = try self.device.allocDevice(@max(kv_lay.kCodesBytes(), 64)),
                .v_codes = try self.device.allocDevice(@max(kv_lay.vCodesBytes(), 64)),
                .k_scales = try self.device.allocDevice(@max(kv_lay.scalesBytes(), 64)),
                .v_scales = try self.device.allocDevice(@max(kv_lay.scalesBytes(), 64)),
                .k_mean_u = try self.device.allocDevice(@max(kv_lay.meanUBytes(), 64)),
                .v_mean_u = try self.device.allocDevice(@max(kv_lay.meanUBytes(), 64)),
                .k_mean_s = try self.device.allocDevice(@max(kv_lay.meanSBytes(), 64)),
                .v_mean_s = try self.device.allocDevice(@max(kv_lay.meanSBytes(), 64)),
            };
        }
        self.qsa_q = try self.device.allocDevice(g.q_heads * g.head_dim * @sizeOf(f32));
        self.qsa_gate = try self.device.allocDevice(g.q_heads * g.head_dim * @sizeOf(f32));
        if (self.context > self.qsa_rows) {
            self.qsa_sparse = try QsaStage.init(&self.device, self.context);
            const tail_bytes = kvq.chunk_rows * g.kv_heads * @sizeOf(kvq.Q8Row);
            self.qsa_sparse_tail_k = try self.device.allocDevice(tail_bytes);
            self.qsa_sparse_tail_v = try self.device.allocDevice(tail_bytes);
        }
        const f32_bytes = @sizeOf(f32);
        self.host_x = try self.arena.allocator().alloc(f32, residual);
        self.dev = .{
            .x = try self.device.allocDevice(residual * f32_bytes),
            .input = try self.device.allocDevice(hidden * f32_bytes),
            .update = try self.device.allocDevice(hidden * f32_bytes),
            .inject = try self.device.allocDevice(g.streams * f32_bytes),
            .norm = try self.device.allocDevice(residual * f32_bytes),
            .low = try self.device.allocDevice(g.rank * f32_bytes),
            .gates = try self.device.allocDevice(residual * f32_bytes),
            .qkv = try self.device.allocDevice(g.conv_width * f32_bytes),
            .gvalue = try self.device.allocDevice(g.value * f32_bytes),
            .gate = try self.device.allocDevice(g.value * f32_bytes),
            .decay = try self.device.allocDevice(g.gdn_v_heads * f32_bytes),
            .beta = try self.device.allocDevice(g.gdn_v_heads * f32_bytes),
            .y = try self.device.allocDevice(g.q_heads * g.head_dim * f32_bytes),
            .history = try self.device.allocDevice(g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32_bytes),
        };
        self.ple_history_dev = try self.device.allocDevice((g.conv_kernel - 1) * g.ple_order * residual * f32_bytes);
        self.ple_emb_dev = try self.device.allocDevice(hidden * f32_bytes);
        self.ple_key_dev = try self.device.allocDevice(residual * f32_bytes);
        self.ple_val_dev = try self.device.allocDevice(hidden * f32_bytes);
        self.qsa_qg_dev = try self.device.allocDevice(g.q_heads * 2 * g.head_dim * f32_bytes);
        self.qsa_k_dev = try self.device.allocDevice(g.kv_heads * g.head_dim * f32_bytes);
        self.qsa_v_dev = try self.device.allocDevice(g.kv_heads * g.head_dim * f32_bytes);
        const ple: TensorSource = .{ .prefix = "blk.1.", .model = self };
        const ple_qn = try ple.values("ple_norm_query.weight", residual);
        const ple_kn = try ple.values("ple_norm_key.weight", residual);
        const ple_cn = try ple.values("ple_norm_conv.weight", residual);
        const ple_cv = try ple.values("ple_conv1d.weight", residual * g.conv_kernel);
        self.ple_weights = .{
            .key = try ple.matrix("ple_key.weight", hidden, residual),
            .value = try ple.matrix("ple_value.weight", hidden, hidden),
            .query_norm = ple_qn,
            .key_norm = ple_kn,
            .conv_norm = ple_cn,
            .conv = ple_cv,
            .query_norm_dev = try self.deviceVec(ple_qn),
            .key_norm_dev = try self.deviceVec(ple_kn),
            .conv_norm_dev = try self.deviceVec(ple_cn),
            .conv_dev = try self.deviceVec(ple_cv),
        };

        var avg_stride: usize = 0;
        for (0..g.layers) |li| {
            const lay_tmp = try pack.ExpertLayout.load(&self.file, li);
            avg_stride += lay_tmp.stride;
        }
        const slot_est: usize = @max(avg_stride / g.layers, 1);
        const est_fixed_after_kv = self.device.vram + (2160 + reserve_dflash_mb) * 1024 * 1024;
        const plan = computeVramPlan(self.device.driver.vram_total_bytes, vram_cap_mb, est_fixed_after_kv, slot_est, cache_slots);
        const eff_cache_slots = plan.expert_slots;
        const total_vram_usize: usize = @intCast(self.device.driver.vram_total_bytes);
        if (total_vram_usize > 0) {
            self.device.cap = @min(total_vram_usize, plan.cap_bytes + 640 * 1024 * 1024);
        }
        // VRAM plan & L1/L2 slot breakdown are displayed cleanly in ui.printStartupCard.
        var ssm_index: usize = 0;
        var qsa_index: usize = 0;
        var largest_slot: usize = 0;
        var lockable: usize = 0;
        for (&self.layers, 0..) |*layer, l| {
            var name: [16]u8 = undefined;
            const source: TensorSource = .{ .prefix = try std.fmt.bufPrint(&name, "blk.{d}.", .{l}), .model = self };
            const layout = try pack.ExpertLayout.load(&self.file, l);
            const t = try source.info("expert_slots");
            if (t.ggml_type != .i8 or t.n_dims != 2 or t.cols() != layout.stride or t.rows() != g.experts)
                return error.InvalidExpertShape;
            const ways = eff_cache_slots / g.layers + @intFromBool(l < eff_cache_slots % g.layers);
            const cache = try Cache.initDirect(&self.device, layout, self.file.tensorFileOffset(t), @intCast(l), ways);
            self.expert_slots += cache.ways;
            largest_slot = @max(largest_slot, layout.stride);
            lockable += @intCast(t.byte_size);
            layer.* = .{
                .attn = try source.hyper("hc_attn_", true),
                .ffn = try source.hyper("hc_ffn_", true),
                .attention = if (g.isQsa(l)) .{ .qsa = try source.qsa(qsa_index) } else .{ .gdn = try source.gdn(ssm_index) },
                .router = try source.matrix("ffn_gate_inp.weight", hidden, g.experts),
                .shared_gate = try source.matrix("ffn_gate_inp_shexp.weight", hidden, 1),
                .shared = .{
                    .gate = try source.matrix("ffn_gate_shexp.weight", hidden, g.feed_forward),
                    .up = try source.matrix("ffn_up_shexp.weight", hidden, g.feed_forward),
                    .down = try source.matrix("ffn_down_shexp.weight", g.feed_forward, hidden),
                    .scale = 0,
                },
                .cache = cache,
            };
            if (g.isQsa(l)) qsa_index += 1 else ssm_index += 1;
        }

        const remaining_slots = g.layers * g.experts -| self.expert_slots;
        self.all_experts_resident = (remaining_slots == 0);
        const eff_l2_gb: usize = if (self.all_experts_resident) 0 else l2_ram_gb;
        self.max_slot_stride = largest_slot;
        self.l2_cache = try direct_io.L2ExpertCache.init(self.alloc, eff_l2_gb, largest_slot, remaining_slots, &self.device.driver);
        self.l2_ready = true;
        // L1+L2 memory coverage and PLE cache size are shown in ui.printStartupCard.
        self.staging = try self.device.driver.allocHost(largest_slot * g.routed, 4096);
        const B = g.prefill_chunk;
        self.batch = .{
            .x = try self.device.allocDevice(B * residual * f32_bytes),
            .norm = try self.device.allocDevice(B * residual * f32_bytes),
            .gates = try self.device.allocDevice(B * residual * f32_bytes),
            .input = try self.device.allocDevice(B * hidden * f32_bytes),
            .update = try self.device.allocDevice(B * hidden * f32_bytes),
            .low = try self.device.allocDevice(B * g.rank * f32_bytes),
            .inject = try self.device.allocDevice(B * g.streams * f32_bytes),
            .act = try self.device.allocDevice(B * (residual / 32) * 40),
            .act2 = try self.device.allocDevice(B * (g.feed_forward / 32) * 40),
            .qkv = try self.device.allocDevice(B * g.conv_width * f32_bytes),
            .gate = try self.device.allocDevice(B * g.value * f32_bytes),
            .gvalue = try self.device.allocDevice(B * g.value * f32_bytes),
            .y = try self.device.allocDevice(B * g.q_heads * g.head_dim * f32_bytes),
            .k_tmp = try self.device.allocDevice(B * g.kv_heads * g.head_dim * f32_bytes),
            .v_tmp = try self.device.allocDevice(B * g.kv_heads * g.head_dim * f32_bytes),
            .kv_stage_k = try self.device.allocDevice(B * g.kv_heads * g.head_dim * @sizeOf(f16)),
            .kv_stage_v = try self.device.allocDevice(B * g.kv_heads * g.head_dim * @sizeOf(f16)),
            .decay = try self.device.allocDevice(B * g.gdn_v_heads * f32_bytes),
            .beta = try self.device.allocDevice(B * g.gdn_v_heads * f32_bytes),
            .router_logits = try self.device.allocDevice(B * g.experts * f32_bytes),
            .shared_gate = try self.device.allocDevice(B * f32_bytes),
            .sel_ids = try self.device.allocDevice(B * (g.routed + 1) * @sizeOf(i32)),
            .sel_w = try self.device.allocDevice(B * (g.routed + 1) * f32_bytes),
            .moe_hidden = try self.device.allocDevice(B * g.feed_forward * f32_bytes),
            .moe_tok_ids = try self.device.allocDevice(g.macro_prefill_max * (g.routed + 1) * @sizeOf(i32)),
            .moe_tok_w = try self.device.allocDevice(g.macro_prefill_max * (g.routed + 1) * f32_bytes),
            .moe_desc = try self.device.allocDevice((g.experts + 1) * @sizeOf(gpu.Expert)),
            .moe_stage = .{
                try self.device.allocDevice(stage_batch * largest_slot),
                try self.device.allocDevice(stage_batch * largest_slot),
            },
            .host_x = try self.device.driver.allocHost(B * residual * f32_bytes, 64),
            .host_ple = try self.device.driver.allocHost(B * hidden * f32_bytes, 64),
            .host_desc = try self.device.driver.allocHost((g.experts + 1) * @sizeOf(gpu.Expert), 64),
            .host_bucket_tok = try self.device.driver.allocHost(g.macro_prefill_max * (g.routed + 1) * @sizeOf(i32), 64),
            .host_bucket_w = try self.device.driver.allocHost(g.macro_prefill_max * (g.routed + 1) * f32_bytes, 64),
            .host_pf_x = try self.device.driver.allocHost(B * hidden * f32_bytes, 64),
            .host_pf_out = try self.device.driver.allocHost(B * hidden * f32_bytes, 64),
            .host_stage = .{
                try self.device.driver.allocHost(stage_batch * largest_slot, 4096),
                try self.device.driver.allocHost(stage_batch * largest_slot, 4096),
            },
            .pf_xq = try self.arena.allocator().alloc(quant.ActQ8_32Cpu, B * (hidden / 32)),
            .cpu_tmp = try self.device.allocDevice(B * hidden * f32_bytes),
            .macro_update = try self.device.allocDevice(g.macro_prefill_max * hidden * f32_bytes),
            .macro_act = try self.device.allocDevice(g.macro_prefill_max * (hidden / 32) * 40),
        };
        self.sel_ids = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(i32));
        self.sel_w = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(f32));

        self.vram_slot_map_dev = try self.device.allocDevice(g.layers * g.experts * @sizeOf(i16));
        self.vram_slot_map_stage = try self.device.driver.allocHost(g.layers * g.experts * @sizeOf(i16), 64);
        self.layer_moe_info_dev = try self.device.allocDevice(g.layers * @sizeOf(gpu.LayerMoEInfo));
        self.dev_hybrid_experts = try self.device.allocDevice((g.routed + 1) * @sizeOf(gpu.Expert));
        self.dev_route_pkt = try self.device.allocDevice(@sizeOf(gpu.HybridRoutePkt));
        self.host_mailbox = try self.device.driver.allocHost(4096, 64);
        @memset(self.host_mailbox.?[0..4096], 0);
        self.host_cpu_out = try self.device.driver.allocHost(g.layers * hidden * f32_bytes, 64);

        var infos: [g.layers]gpu.LayerMoEInfo = undefined;
        for (&self.layers, 0..) |*layer, l| {
            const lay = layer.cache.layout;
            infos[l] = .{
                .cache_base = @intFromPtr(layer.cache.memory),
                .slot_stride = @intCast(lay.stride),
                .off = .{ @intCast(lay.offset[0]), @intCast(lay.offset[1]), @intCast(lay.offset[2]) },
                .codec = .{ @backingInt(lay.codec[0]), @backingInt(lay.codec[1]), @backingInt(lay.codec[2]) },
                .mat_stride = .{
                    @intCast(lay.codec[0].rowBytes(pack.expertDims(0)[0])),
                    @intCast(lay.codec[1].rowBytes(pack.expertDims(1)[0])),
                    @intCast(lay.codec[2].rowBytes(pack.expertDims(2)[0])),
                },
                .shared = layer.shared,
            };
        }
        try self.device.uploadBytes(self.layer_moe_info_dev, std.mem.sliceAsBytes(&infos));
        try self.syncSlotMap();
        try self.device.driver.syncImm();
    }

    pub fn syncSlotMap(self: *Engine) !void {
        const missing_u16 = std.math.maxInt(u16);
        for (&self.layers, 0..) |*layer, l| {
            for (0..g.experts) |e| {
                const slot = layer.cache.map[e];
                self.vram_slot_map_host[l * g.experts + e] = if (slot == missing_u16) -1 else @intCast(slot);
            }
        }
        const bytes = std.mem.sliceAsBytes(&self.vram_slot_map_host);
        @memcpy(self.vram_slot_map_stage.?[0..bytes.len], bytes);
        try self.device.driver.copyQueued(self.vram_slot_map_dev, self.vram_slot_map_stage.?, bytes.len);
    }

    fn loadArena(self: *Engine) !void {
        const a = self.arena.allocator();
        self.table_host = try a.alloc(gpu.Expert, g.layers * (g.experts + 1));
        for (&self.usm_chunks, 0..) |*chunk, l| {
            const layer = &self.layers[l];
            const src = layer.cache.source;
            chunk.* = try self.device.driver.allocHostUsm(src.len);
            @memcpy(chunk.*, src);

            layer.cache.source = chunk.*;
        }
        self.table_dev = try self.device.allocDevice(self.table_host.len * @sizeOf(gpu.Expert));
        self.sel_ids = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(i32));
        self.sel_w = try self.device.allocDevice(g.layers * (g.routed + 1) * @sizeOf(f32));
        self.route_host = try self.device.driver.allocHost(g.layers * (g.routed + 1) * @sizeOf(i32), 64);
        self.buildTable();
        try self.device.driver.copySync(self.table_dev, self.table_host.ptr, std.mem.sliceAsBytes(self.table_host).len);
    }

    pub fn buildTable(self: *Engine) void {
        for (&self.layers, 0..) |*layer, l| {
            const layout = layer.cache.layout;
            const shared = layer.shared;
            for (0..g.experts) |e| {
                var base: [*]u8 = self.usm_chunks[l].ptr + e * layout.stride;
                if (layer.cache.slotOf(e)) |slot| {
                    if (!self.inFlight(l, e)) base = layer.cache.memory + @as(usize, slot) * layout.stride;
                }
                var entry: gpu.Expert = .{ .gate = undefined, .up = undefined, .down = undefined, .scale = 0 };
                const mats = [3]*Matrix{ &entry.gate, &entry.up, &entry.down };
                for (mats, 0..) |m, i| m.* = .{
                    .memory = base + layout.offset[i],
                    .codec = @backingInt(layout.codec[i]),
                    .stride = @intCast(layout.codec[i].rowBytes(pack.expertDims(i)[0])),
                };
                self.table_host[l * (g.experts + 1) + e] = entry;
            }
            self.table_host[l * (g.experts + 1) + g.experts] = shared;
            self.table_host[l * (g.experts + 1) + g.experts].scale = 0;
        }
    }

    pub fn inFlight(self: *Engine, layer: usize, expert: usize) bool {
        for (self.pending.items) |p| {
            if (p.layer == layer and p.expert == expert) return true;
        }
        return false;
    }

    pub fn setUsmActive(self: *Engine, on: bool) void {
        const next = on and self.usm;
        if (!next and self.pending.items.len > 0) {
            self.device.driver.copyBatchWait() catch {};
            for (self.pending.items) |p| {
                const lc = &self.layers[p.layer].cache;
                if (lc.owner[p.slot] == std.math.maxInt(u16) and lc.map[p.expert] == std.math.maxInt(u16)) {
                    lc.owner[p.slot] = p.expert;
                    lc.map[p.expert] = p.slot;
                    lc.tick +%= 1;
                    lc.stamps[p.slot] = lc.tick;
                    self.l2_cache.evictIfPresent(p.layer, p.expert);
                    if (p.evicted != std.math.maxInt(u16)) {
                        if (self.batch.host_stage[1]) |hs1| {
                            const ev_bytes = (hs1 + @as(usize, p.stage_idx) * self.max_slot_stride)[0..lc.layout.stride];
                            self.l2_cache.installEvicted(p.layer, p.evicted, ev_bytes);
                        }
                    }
                }
            }
            self.pending.clearRetainingCapacity();
        }
        if (next and !self.usm_ready) {
            self.syncSlotMap() catch {};
        }
        self.usm_ready = next;
    }

    pub fn refreshRoutes(self: *Engine) !void {

        if (self.pending.items.len > 0) {
            try self.device.driver.copyBatchWait();
            self.pending.clearRetainingCapacity();
        }
        const ids: [*]const i32 = @ptrCast(@alignCast(self.route_host));
        for (&self.layers, 0..) |*layer, l| {
            for (0..g.routed) |k| {
                const e: usize = @intCast(ids[l * (g.routed + 1) + k]);
                if (layer.cache.touch(e)) |promo| {
                    const dst = layer.cache.memory + @as(usize, promo.slot) * layer.cache.layout.stride;
                    const src = self.usm_chunks[l].ptr + @as(usize, promo.expert) * layer.cache.layout.stride;
                    try self.device.driver.copyAsyncDirect(dst, src, layer.cache.layout.stride);
                    try self.pending.append(self.arena.allocator(), .{ .layer = @intCast(l), .slot = promo.slot, .expert = promo.expert });
                }
            }
        }
        self.buildTable();
        try self.device.driver.copyQueued(self.table_dev, self.table_host.ptr, std.mem.sliceAsBytes(self.table_host).len);
    }

    pub fn setRamCapGb(self: *Engine, cap_gb: usize) void {
        _ = self;
        if (cap_gb == 0) return;
        const max_ws: usize = cap_gb * 1024 * 1024 * 1024;
        const min_ws: usize = @min(max_ws / 4, 2 * 1024 * 1024 * 1024);

        if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), min_ws, max_ws, 0x0000000A) != 0) {
            std.debug.print("[ram-guard] capped process working set to {d} GiB (cold mmap pages -> OS Standby)\n", .{cap_gb});
        } else {

            _ = SetProcessWorkingSetSize(GetCurrentProcess(), min_ws, max_ws);
            std.debug.print("[ram-guard] soft working-set limit set to {d} GiB\n", .{cap_gb});
        }
    }

    pub fn preloadExperts(self: *Engine) !void {
        if (self.all_experts_resident) {
            try self.preloadL1();
        } else {
            try self.preloadL1Partial();
            try self.preloadL2();
        }
    }

    pub fn preloadL1Partial(self: *Engine) !void {
        if (self.all_experts_resident or self.l1_preloaded) return;
        const hs0 = self.batch.host_stage[0] orelse return;
        const hs1 = self.batch.host_stage[1] orelse return;
        const stages = [2][*]u8{ hs0, hs1 };
        const t0 = Io.Clock.awake.now(self.io);
        var loaded: usize = 0;
        var total_bytes: u64 = 0;
        var burst_idx: usize = 0;

        for (0..g.layers) |li| {
            const lc = &self.layers[li].cache;
            const limit = @min(lc.ways, g.experts);
            if (limit == 0) continue;
            const stride = lc.layout.stride;
            var eid: usize = 0;
            while (eid < limit) {
                const cnt = @min(stage_batch, limit - eid);
                const cur = burst_idx & 1;
                if (burst_idx >= 2) {
                    try self.device.driver.waitCopyDoneHost(cur);
                }
                var offs: [stage_batch]u64 = undefined;
                var dsts: [stage_batch][*]u8 = undefined;
                for (0..cnt) |k| {
                    offs[k] = lc.slotFileOffset(eid + k);
                    dsts[k] = stages[cur] + k * stride;
                }
                try self.direct_file.readBatchAsync(offs[0..cnt], dsts[0..cnt], stride);
                try self.device.driver.copyAsyncDirect(lc.memory + eid * stride, stages[cur], cnt * stride);
                try self.device.driver.signalCopyDone(cur);
                for (0..cnt) |k| {
                    const e_i = eid + k;
                    lc.owner[e_i] = @intCast(e_i);
                    lc.map[e_i] = @intCast(e_i);
                    lc.stamps[e_i] = 1;
                }
                loaded += cnt;
                total_bytes += @as(u64, cnt) * stride;
                eid += cnt;
                burst_idx += 1;
            }
            if ((li & 1) == 1 or li + 1 == g.layers) {
                const dt_now = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
                const gb_now = @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0);
                ui.updatePreload("L1 VRAM", loaded, self.expert_slots, gb_now, if (dt_now > 0) gb_now / dt_now else 0, li);
            }
        }
        if (loaded > 0) {
            try self.device.driver.copyBatchWait();
            try self.syncSlotMap();
            try self.device.driver.syncImm();
            const dt = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
            const gb = @as(f64, @floatFromInt(total_bytes)) / (1024 * 1024 * 1024);
            ui.finishPreload("L1 VRAM", loaded, self.expert_slots, gb, dt, if (dt > 0) gb / dt else 0, "");
        }
    }

    pub fn preloadL1(self: *Engine) !void {
        if (!self.all_experts_resident or self.l1_preloaded) return;
        const hs0 = self.batch.host_stage[0] orelse return;
        const hs1 = self.batch.host_stage[1] orelse return;
        const stages = [2][*]u8{ hs0, hs1 };
        const t0 = Io.Clock.awake.now(self.io);
        var loaded: usize = 0;
        var total_bytes: u64 = 0;
        var burst_idx: usize = 0;

        for (0..g.layers) |li| {
            const lc = &self.layers[li].cache;
            const stride = lc.layout.stride;
            var eid: usize = 0;
            while (eid < g.experts) {
                const cnt = @min(stage_batch, g.experts - eid);
                const cur = burst_idx & 1;
                if (burst_idx >= 2) {
                    try self.device.driver.waitCopyDoneHost(cur);
                }
                var offs: [stage_batch]u64 = undefined;
                var dsts: [stage_batch][*]u8 = undefined;
                for (0..cnt) |k| {
                    offs[k] = lc.slotFileOffset(eid + k);
                    dsts[k] = stages[cur] + k * stride;
                }
                try self.direct_file.readBatchAsync(offs[0..cnt], dsts[0..cnt], stride);
                try self.device.driver.copyAsyncDirect(lc.memory + eid * stride, stages[cur], cnt * stride);
                try self.device.driver.signalCopyDone(cur);
                for (0..cnt) |k| {
                    const e_i = eid + k;
                    lc.owner[e_i] = @intCast(e_i);
                    lc.map[e_i] = @intCast(e_i);
                    lc.stamps[e_i] = 1;
                }
                loaded += cnt;
                total_bytes += @as(u64, cnt) * stride;
                eid += cnt;
                burst_idx += 1;
            }
            if ((li & 1) == 1 or li + 1 == g.layers) {
                const dt_now = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
                const gb_now = @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0);
                ui.updatePreload("L1 VRAM", loaded, g.layers * g.experts, gb_now, if (dt_now > 0) gb_now / dt_now else 0, li);
            }
        }
        try self.device.driver.copyBatchWait();
        try self.syncSlotMap();
        try self.device.driver.syncImm();
        self.l1_preloaded = true;
        const dt = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
        const gb = @as(f64, @floatFromInt(total_bytes)) / (1024 * 1024 * 1024);
        ui.finishPreload("L1 VRAM", loaded, g.layers * g.experts, gb, dt, if (dt > 0) gb / dt else 0, " — 100% GPU-resident");
    }

    pub fn preloadL2(self: *Engine) !void {
        if (!self.l2_ready or self.l2_cache.capacity == 0) return;
        const t0 = Io.Clock.awake.now(self.io);
        const cap = self.l2_cache.capacity;
        var loaded: usize = 0;
        var offs: [stage_batch]u64 = undefined;
        var dsts: [stage_batch][*]u8 = undefined;
        var l_ids: [stage_batch]usize = undefined;
        var e_ids: [stage_batch]usize = undefined;
        var slots: [stage_batch]usize = undefined;
        var batch_n: usize = 0;

        for (0..g.layers) |li| {
            const lc = &self.layers[li].cache;
            const stride = lc.layout.stride;

            const start_e = @min(lc.ways, g.experts);
            for (start_e..g.experts) |eid| {
                if (loaded >= cap) break;
                if (lc.slotOf(eid) != null) continue;
                if (self.l2_cache.peek(li, eid) != null) continue;
                const s_idx = self.l2_cache.free_cursor;
                if (s_idx >= cap) break;
                self.l2_cache.free_cursor += 1;
                offs[batch_n] = lc.slotFileOffset(eid);
                dsts[batch_n] = self.l2_cache.slotPtr(s_idx);
                l_ids[batch_n] = li;
                e_ids[batch_n] = eid;
                slots[batch_n] = s_idx;
                batch_n += 1;
                loaded += 1;
                if (batch_n == stage_batch) {
                    try self.direct_file.readBatchAsync(offs[0..batch_n], dsts[0..batch_n], stride);
                    for (0..batch_n) |bi| {
                        const s_i = slots[bi];
                        self.l2_cache.owner_layer[s_i] = @intCast(l_ids[bi]);
                        self.l2_cache.owner_expert[s_i] = @intCast(e_ids[bi]);
                        self.l2_cache.map[l_ids[bi] * g.experts + e_ids[bi]] = @intCast(s_i);
                        self.l2_cache.tick +%= 1;
                        self.l2_cache.stamps[s_i] = self.l2_cache.tick;
                    }
                    batch_n = 0;
                }
            }
            if (batch_n > 0) {
                try self.direct_file.readBatchAsync(offs[0..batch_n], dsts[0..batch_n], stride);
                for (0..batch_n) |bi| {
                    const s_i = slots[bi];
                    self.l2_cache.owner_layer[s_i] = @intCast(l_ids[bi]);
                    self.l2_cache.owner_expert[s_i] = @intCast(e_ids[bi]);
                    self.l2_cache.map[l_ids[bi] * g.experts + e_ids[bi]] = @intCast(s_i);
                    self.l2_cache.tick +%= 1;
                    self.l2_cache.stamps[s_i] = self.l2_cache.tick;
                }
                batch_n = 0;
            }
            if ((li & 1) == 1 or li + 1 == g.layers or loaded >= cap) {
                const dt_now = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
                const gb_now = @as(f64, @floatFromInt(loaded * self.l2_cache.slot_stride)) / (1024.0 * 1024.0 * 1024.0);
                ui.updatePreload("L2 RAM ", loaded, cap, gb_now, if (dt_now > 0) gb_now / dt_now else 0, li);
            }
            if (loaded >= cap) break;
        }
        const dt = @as(f64, @floatFromInt(Io.Clock.awake.now(self.io).nanoseconds - t0.nanoseconds)) / 1e9;
        const gb = @as(f64, @floatFromInt(loaded * self.l2_cache.slot_stride)) / (1024 * 1024 * 1024);
        ui.finishPreload("L2 RAM ", loaded, cap, gb, dt, if (dt > 0) gb / dt else 0, "");
    }

    fn ensureVerifyBuffers(self: *Engine) !void {
        if (self.verify_gdn_state != null) return;
        const f32b = @sizeOf(f32);
        const B = dflash_mod.block_size;
        self.verify_gdn_state = try self.device.allocDevice(g.gdn_layers * nstate * f32b);
        self.verify_gdn_hist = try self.device.allocDevice(g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * f32b);
        self.verify_ple_hist = try self.device.allocDevice((g.conv_kernel - 1) * g.ple_order * residual * f32b);
        self.verify_ple_x0 = try self.device.allocDevice(B * residual * f32b);
        self.verify_ple_key = try self.device.allocDevice(B * residual * f32b);
        self.verify_ple_val = try self.device.allocDevice(B * hidden * f32b);
        self.verify_gdn_qkv = try self.device.allocDevice(g.gdn_layers * B * g.conv_width * f32b);
        self.verify_gdn_decay = try self.device.allocDevice(g.gdn_layers * B * g.gdn_v_heads * f32b);
        self.verify_gdn_beta = try self.device.allocDevice(g.gdn_layers * B * g.gdn_v_heads * f32b);
        self.verify_qsa_stage_k = try self.device.allocDevice(g.qsa_layers * B * g.kv_heads * g.head_dim * @sizeOf(f16));
        self.verify_qsa_stage_v = try self.device.allocDevice(g.qsa_layers * B * g.kv_heads * g.head_dim * @sizeOf(f16));
        self.verify_logits_dev = try self.device.allocDevice(B * g.vocab * f32b);
        self.verify_logits_host = try self.alloc.alloc(f32, B * g.vocab);
        const topk_elems = B * dflash_mod.topk_chunks * dflash_mod.selector_top_k;
        self.verify_topk_ids_dev = try self.device.allocDevice(topk_elems * @sizeOf(u32));
        self.verify_topk_vals_dev = try self.device.allocDevice(topk_elems * f32b);
        self.verify_topk_ids_pin = try self.device.driver.allocHost(topk_elems * @sizeOf(u32), 64);
        self.verify_topk_vals_pin = try self.device.driver.allocHost(topk_elems * f32b, 64);
        const max_tasks = B * (g.routed + 1);
        self.verify_tasks_dev = try self.device.allocDevice(max_tasks * @sizeOf(gpu.MoeTileTask));
        self.verify_tasks_pin = try self.device.driver.allocHost(max_tasks * @sizeOf(gpu.MoeTileTask), 64);
        self.verify_act_pin = try self.device.driver.allocHost(B * (hidden / 32) * @sizeOf(quant.ActQ8_32Cpu), 64);
    }

    pub fn loadDflash(self: *Engine, path: []const u8) !void {
        const df = try dflash_mod.DFlash2.load(self.io, self.alloc, &self.device, path);
        self.dflash = df;
        self.dflash_aux_dev = try self.device.allocDevice(dflash_mod.DFlash2.max_ctx_chunk * 5 * hidden * @sizeOf(f32));
        try self.ensureVerifyBuffers();
    }

    pub fn enableMtp(self: *Engine, k: usize) !bool {
        if (self.mtp != null) {
            self.mtp_k = std.math.clamp(k, 1, mtp_mod.max_k);
            return true;
        }
        const owned_stage = self.load_stage == null;
        if (owned_stage) self.load_stage = try self.device.driver.allocHost(32 * 1024 * 1024, 64);
        defer if (owned_stage) {
            if (self.load_stage) |p| self.device.driver.freeMem(p);
            self.load_stage = null;
        };
        const m = try mtp_mod.MtpHead.init(self);
        if (m == null) return false;
        self.mtp = m;
        self.mtp_k = std.math.clamp(k, 1, mtp_mod.max_k);
        try self.ensureVerifyBuffers();
        return true;
    }

    pub fn reset(self: *Engine) !void {
        self.miss_freq = @splat(@splat(0));
        self.dprof = .{};
        self.decode_tok_counter = 0;
        if (self.dflash) |df| df.reset();
        if (self.mtp) |m| try m.reset(&self.device, self.kv_layout);
        self.usm_ready = false;
        self.tokens.clearRetainingCapacity();
        self.sparse.clear();
        if (self.qsa_sparse) |*qs| qs.reset();
        for (&self.gdn_history) |*layer| for (layer) |*history| {
            @memset(history, 0);
        };
        for (&self.ple_history) |*row| @memset(row, 0);
        try self.device.zero(self.gdn_state, g.gdn_layers * nstate * @sizeOf(f32));
        try self.device.zero(self.dev.history, g.gdn_layers * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32));
        try self.device.zero(self.ple_history_dev, (g.conv_kernel - 1) * g.ple_order * residual * @sizeOf(f32));

    }

    pub const SideState = context_pool.SideState;
    pub const CtxSlot = context_pool.CtxSlot;
    pub const CancelFn = context_pool.CancelFn;
    pub const rememberAssistantTurn = context_pool.rememberAssistantTurn;
    pub const lookupAssistantTurn = context_pool.lookupAssistantTurn;
    pub const savePrefillCheckpoint = context_pool.savePrefillCheckpoint;
    pub const restorePrefillCheckpoint = context_pool.restorePrefillCheckpoint;
    pub const saveSideState = context_pool.saveSideState;
    pub const restoreSideState = context_pool.restoreSideState;
    pub const saveCurrentToPool = context_pool.saveCurrentToPool;
    pub const isCancelled = context_pool.isCancelled;
    pub const countImagePads = context_pool.countImagePads;
    pub const visionPrefixHash = context_pool.visionPrefixHash;
    pub const tryRestoreFromPool = context_pool.tryRestoreFromPool;
    pub const hasPinnedPrefix = context_pool.hasPinnedPrefix;
    pub const savePinnedPrefixToPool = context_pool.savePinnedPrefixToPool;
    pub const poolUsedCount = context_pool.poolUsedCount;

    pub fn stats(self: *const Engine) Stats {
        var s: Stats = .{ .hits = 0, .misses = 0 };
        for (&self.layers) |*layer| {
            s.hits += layer.cache.hits;
            s.misses += layer.cache.misses;
        }
        return s;
    }

    pub fn deviceVec(self: *Engine, values: []const f32) ![*]u8 {
        const bytes = values.len * @sizeOf(f32);
        const ptr = try self.device.allocDevice(bytes);
        try self.device.driver.copySync(ptr, @ptrCast(values.ptr), bytes);
        return ptr;
    }

    pub fn mixDevice(self: *Engine, h: Hc, x: [*]const u8, out: [*]u8, inject: [*]u8) !void {
        try self.device.hcNormQ8(x, h.norm_dev, self.dev.norm, hidden);
        const fast_hc = gpu.Gpu.isMultiCodec(h.down.codec) and
            (h.inject == null or gpu.Gpu.isMultiCodec(h.inject.?.codec)) and
            (@as(gguf.GgmlType, @fromBackingInt(@intCast(h.up.codec))) == .q8_xe2);
        if (fast_hc) {
            try self.device.hcDownInjectSilu(h.down, h.inject, self.dev.norm, self.dev.low, inject, g.rank, g.streams, residual);
            try self.device.hcUpReduceQ8Xe2(h.up, self.dev.low, self.dev.norm, out, hidden, g.rank);
        } else {
            try self.device.projectAct(h.down, self.dev.norm, residual, self.dev.low, g.rank);
            if (h.inject) |w| try self.device.projectAct(w, self.dev.norm, residual, inject, g.streams);
            try self.device.hcPrepareQ8(self.dev.low, inject, g.rank, g.streams);
            try self.device.projectAct(h.up, self.dev.low, g.rank, self.dev.gates, residual);
            try self.device.hcReduceQ8(self.dev.norm, self.dev.gates, out, hidden, g.streams);
        }
    }

    pub fn scatterMixDevice(self: *Engine, h: Hc, x: [*]u8, upd: [*]const u8, out: [*]u8, inject: [*]u8) !void {
        try self.device.hcScatterNormQ8(x, upd, inject, h.norm_dev, self.dev.norm, hidden);
        const fast_hc = gpu.Gpu.isMultiCodec(h.down.codec) and
            (h.inject == null or gpu.Gpu.isMultiCodec(h.inject.?.codec)) and
            (@as(gguf.GgmlType, @fromBackingInt(@intCast(h.up.codec))) == .q8_xe2);
        if (fast_hc) {
            try self.device.hcDownInjectSilu(h.down, h.inject, self.dev.norm, self.dev.low, inject, g.rank, g.streams, residual);
            try self.device.hcUpReduceQ8Xe2(h.up, self.dev.low, self.dev.norm, out, hidden, g.rank);
        } else {
            try self.device.projectAct(h.down, self.dev.norm, residual, self.dev.low, g.rank);
            if (h.inject) |w| try self.device.projectAct(w, self.dev.norm, residual, inject, g.streams);
            try self.device.hcPrepareQ8(self.dev.low, inject, g.rank, g.streams);
            try self.device.projectAct(h.up, self.dev.low, g.rank, self.dev.gates, residual);
            try self.device.hcReduceQ8(self.dev.norm, self.dev.gates, out, hidden, g.streams);
        }
    }

    fn recurrenceDevice(self: *Engine, w: Gdn, pos: usize) !void {
        const d = &self.dev;
        if (gpu.Gpu.isMultiCodec(w.qkv.codec) and gpu.Gpu.isMultiCodec(w.gate.codec) and
            gpu.Gpu.isMultiCodec(w.alpha.codec) and gpu.Gpu.isMultiCodec(w.beta.codec))
        {
            try self.device.multiProj4(
                w.qkv, d.qkv, g.conv_width,
                w.gate, d.gate, g.value,
                w.alpha, d.decay, g.gdn_v_heads,
                w.beta, d.beta, g.gdn_v_heads,
                d.input, hidden,
            );
        } else {
            try self.device.projectAct(w.qkv, d.input, hidden, d.qkv, g.conv_width);
            try self.device.projectAct(w.gate, d.input, hidden, d.gate, g.value);
            try self.device.projectAct(w.alpha, d.input, hidden, d.decay, g.gdn_v_heads);
            try self.device.projectAct(w.beta, d.input, hidden, d.beta, g.gdn_v_heads);
        }
        const hist = d.history + w.state * (g.conv_kernel - 1) * g.conv_width * @sizeOf(f32);
        const st_ptr = self.gdn_state + w.state * nstate * @sizeOf(f32);
        try self.device.gdnConvQkGates(d.qkv, hist, w.conv_dev, w.a_dev, w.bias_dev, d.decay, d.beta, pos);
        try self.device.deltaDevice(st_ptr, d.qkv, d.decay, d.beta, d.gvalue);
        try self.device.gdnPostQ8(d.gvalue, d.gate, w.norm_dev);
        try self.device.projectAct(w.output, d.gvalue, g.value, d.update, hidden);
    }

    fn attentionDevice(self: *Engine, w: Qsa, pos: usize) !void {
        const d = &self.dev;
        const qg_n = g.q_heads * 2 * g.head_dim;
        const kv_n = g.kv_heads * g.head_dim;

        if (self.qsa_gpu and pos < self.qsa_rows) {
            if (gpu.Gpu.isMultiCodec(w.q.codec) and gpu.Gpu.isMultiCodec(w.k.codec) and gpu.Gpu.isMultiCodec(w.v.codec)) {
                try self.device.multiProj4(
                    w.q, self.qsa_qg_dev, qg_n,
                    w.k, self.qsa_k_dev, kv_n,
                    w.v, self.qsa_v_dev, kv_n,
                    null, self.qsa_v_dev, 0,
                    d.input, hidden,
                );
            } else {
                try self.device.projectAct(w.q, d.input, hidden, self.qsa_qg_dev, qg_n);
                try self.device.projectAct(w.k, d.input, hidden, self.qsa_k_dev, kv_n);
                try self.device.projectAct(w.v, d.input, hidden, self.qsa_v_dev, kv_n);
            }
            const kv = self.qsa_kv[w.state];
            const old_M = sealkv.sealedEnd(pos);
            const new_M = sealkv.sealedEnd(pos + 1);
            if (new_M > old_M) {
                try self.device.sealkvSealRange(kv, self.kv_layout, kv.ring_k, kv.ring_v, old_M, new_M, pos, 1);
            }
            try self.device.sealkvPrepAppend(self.qsa_qg_dev, self.qsa_k_dev, self.qsa_v_dev, w.q_norm_dev, w.k_norm_dev, self.qsa_q, self.qsa_gate, kv, pos);
            try self.device.sealkvDecode(kv, self.kv_layout, self.qsa_q, self.qsa_gate, d.y, pos);
            try self.device.projectAct(w.output, d.y, g.q_heads * g.head_dim, d.update, hidden);
            return;
        }
        const iq_n = g.index_heads * g.index_dim;
        const ik_n = g.index_dim;
        const off_k = qg_n;
        const off_v = off_k + kv_n;
        const off_iq = off_v + kv_n;
        const off_ik = off_iq + iq_n;
        const total = off_ik + ik_n;
        const base = self.device.result;
        try self.device.quantAct(d.input, hidden);
        try self.device.projectAct(w.q, d.input, hidden, base + 0, qg_n);
        try self.device.projectAct(w.k, d.input, hidden, base + off_k * @sizeOf(f32), kv_n);
        try self.device.projectAct(w.v, d.input, hidden, base + off_v * @sizeOf(f32), kv_n);
        try self.device.projectAct(w.idx_q, d.input, hidden, base + off_iq * @sizeOf(f32), iq_n);
        try self.device.projectAct(w.idx_k, d.input, hidden, base + off_ik * @sizeOf(f32), ik_n);
        var host: [total]f32 align(4) = undefined;
        try self.device.readBytes(std.mem.sliceAsBytes(&host), base);

        var q_gate: [g.q_heads][2][g.head_dim]f32 = undefined;
        var k: [g.kv_heads][g.head_dim]f32 = undefined;
        var v: [g.kv_heads][g.head_dim]f32 = undefined;
        var iq: [g.index_heads][g.index_dim]f32 = undefined;
        var ik: [g.index_dim]f32 = undefined;
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&q_gate)), host[0..qg_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&k)), host[off_k..][0..kv_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&v)), host[off_v..][0..kv_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&iq)), host[off_iq..][0..iq_n]);
        @memcpy(std.mem.bytesAsSlice(f32, std.mem.asBytes(&ik)), host[off_ik..][0..ik_n]);

        for (&iq) |*iqh| {
            ops.rmsInPlace(iqh, w.idx_q_norm);
            ops.rope(iqh, pos);
        }
        var q: [g.q_heads][g.head_dim]f32 = undefined;
        for (&q, &q_gate) |*qh, *pair| {
            ops.rms(&pair[0], w.q_norm, qh);
            ops.rope(qh, pos);
        }
        for (&k) |*kh| {
            ops.rmsInPlace(kh, w.k_norm);
            ops.rope(kh, pos);
        }
        try self.sparse.store(w.state, pos, &ik, w.idx_k_norm, &k, &v);
        if (self.qsa_gpu and self.qsa_sparse != null) {
            var gate: [g.q_heads][g.head_dim]f32 = undefined;
            for (&gate, &q_gate) |*gt, *pair| gt.* = pair[1];
            try self.qsa_sparse.?.run(&self.sparse, w.state, pos, &iq, &q, &gate, self.qsa_sparse_tail_k.?, self.qsa_sparse_tail_v.?, kvq.chunk_rows, d.y);
        } else {
            var y: [g.q_heads][g.head_dim]f32 = undefined;
            try self.sparse.compute(w.state, pos, &iq, &q, &y);
            for (&y, &q_gate) |*head, *pair| {
                for (head, &pair[1]) |*o, a| o.* *= ops.sigmoid(a);
            }
            try self.device.uploadBytes(d.y, std.mem.sliceAsBytes(&y));
        }
        try self.device.quantAct(d.y, g.q_heads * g.head_dim);
        try self.device.projectAct(w.output, d.y, g.q_heads * g.head_dim, d.update, hidden);
    }

    fn moeDevice(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, out: [*]u8) !void {
        self.moe_clock = Io.Clock.awake.now(self.io);
        try self.device.quantAct(x, hidden);
        const base = self.device.result;
        try self.device.projectAct(layer.router, x, hidden, base, g.experts);
        try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        if (self.usm_ready) {
            const ids = self.sel_ids + layer_index * (g.routed + 1) * @sizeOf(i32);
            const weights = self.sel_w + layer_index * (g.routed + 1) * @sizeOf(f32);
            try self.device.routerTop8(base, base + g.experts * @sizeOf(f32), ids, weights);
            try self.device.expertBatchIndexed(self.table_dev + layer_index * (g.experts + 1) * @sizeOf(gpu.Expert), ids, weights, out);
            return;
        }
        var scratch: [g.experts + 1]f32 align(4) = undefined;
        self.mark(&self.moe_clock, 11);
        try self.device.readBytes(std.mem.sliceAsBytes(&scratch), base);
        self.mark(&self.moe_clock, 12);
        const routes = ops.route(@ptrCast(&scratch[0]));
        var entries: [g.routed + 1]gpu.Expert = undefined;
        var batch = layer.cache.beginBatch(&self.device, self.staging.?, &self.l2_cache, &self.direct_file);
        for (routes, entries[0..g.routed]) |route, *e| {
            const occupied = try batch.get(route.id);
            const l = layer.cache.layout;
            var w: [3]Matrix = undefined;
            for (&w, l.codec, l.offset, 0..) |*m, c, off, i| {
                m.* = .{
                    .memory = occupied + off,
                    .codec = @backingInt(c),
                    .stride = @intCast(c.rowBytes(pack.expertDims(i)[0])),
                };
            }
            e.* = .{ .gate = w[0], .up = w[1], .down = w[2], .scale = route.weight };
        }
        try batch.finish();
        entries[g.routed] = layer.shared;
        entries[g.routed].scale = ops.sigmoid(scratch[g.experts]);
        self.mark(&self.moe_clock, 9);
        try self.device.expertBatchDevice(&entries, out);
        self.mark(&self.moe_clock, 10);
    }

    pub fn mark(self: *Engine, begin: *Io.Timestamp, slot: usize) void {
        const now = Io.Clock.awake.now(self.io);
        self.prof[slot] += @intCast(begin.durationTo(now).nanoseconds);
        begin.* = now;
    }

    pub fn resetDecodeProfile(self: *Engine) void {
        self.dprof.reset();
    }

    pub fn printDecodeProfile(self: *Engine) void {
        self.dprof.print();
    }

    fn runSingleLayer(self: *Engine, i: usize, token: u32, pos: usize, clock: *Io.Timestamp) !void {
        const layer = &self.layers[i];
        const p_on = self.profile_detail;
        if (i == g.ple_layer) {
            const tp0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
            const p = self.ple_weights;
            defer self.mark(clock, 1);
            if (!self.usm_ready or !self.qsa_gpu) {
                var emb: [hidden]f32 = undefined;
                try self.ple.readCached(&self.ple_cache, token, self.tokens.items, &emb);
                try self.device.uploadBytes(self.ple_emb_dev, std.mem.sliceAsBytes(&emb));
            }
            if (self.batched_decode) {
                try self.device.driver.beginDecodeBatch(i);
                const ple_off = residual * @sizeOf(f32);
                try self.device.driver.copyQueued(self.ple_emb_dev, self.device.host.? + ple_off, hidden * @sizeOf(f32));
                if (self.pending_cpu_out_layer) |pl| {
                    const prev_host = self.host_cpu_out.? + pl * hidden * @sizeOf(f32);
                    try self.device.driver.copyQueued(self.dev.update, prev_host, hidden * @sizeOf(f32));
                    try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
                    self.pending_cpu_out_layer = null;
                }
            }
            try self.device.quantAct(self.ple_emb_dev, hidden);
            try self.device.projectAct(p.key, self.ple_emb_dev, hidden, self.ple_key_dev, residual);
            try self.device.projectAct(p.value, self.ple_emb_dev, hidden, self.ple_val_dev, hidden);
            try self.device.plePostDevice(self.dev.x, self.ple_key_dev, self.ple_val_dev, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos);
            if (p_on) self.dprof.ple_ns += @intCast(tp0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        } else if (self.batched_decode) {
            try self.device.driver.beginDecodeBatch(i);
            if (i == 0) {
                try self.device.driver.copyQueued(self.dev.x, self.device.host.?, residual * @sizeOf(f32));
            }
            if (self.pending_cpu_out_layer) |pl| {
                const prev_host = self.host_cpu_out.? + pl * hidden * @sizeOf(f32);
                try self.device.driver.copyQueued(self.dev.update, prev_host, hidden * @sizeOf(f32));
                try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
                self.pending_cpu_out_layer = null;
            }
        }
        const th0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
        try self.mixDevice(layer.attn, self.dev.x, self.dev.input, self.dev.inject);
        if (p_on) self.dprof.hc_att_ns += @intCast(th0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        if (self.dflash != null and pos >= self.dflash_tap_start) {
            if (dflash_mod.tapIndex(i)) |tidx| {
                try self.device.dflashCopyTap(self.dev.input, self.dflash_aux_dev.?, 1, tidx);
            }
        }
        self.mark(clock, 2);
        const ta0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
        switch (layer.attention) {
            .gdn => |w| try self.recurrenceDevice(w, pos),
            .qsa => |w| try self.attentionDevice(w, pos),
        }
        if (p_on) {
            const dt_a: u64 = @intCast(ta0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            if (g.isQsa(i)) self.dprof.qsa_ns += dt_a else self.dprof.gdn_ns += dt_a;
        }
        self.mark(clock, 3);
        const tf0 = if (p_on) Io.Clock.awake.now(self.io) else clock.*;
        try self.scatterMixDevice(layer.ffn, self.dev.x, self.dev.update, self.dev.input, self.dev.inject);
        if (p_on) self.dprof.hc_ffn_ns += @intCast(tf0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        self.mark(clock, 4);
        if (self.all_experts_resident and self.l1_preloaded and self.usm_ready) {
            try self.moeDeviceResident(layer, i, self.dev.input, self.dev.x, self.dev.inject);
            self.mark(clock, 5);
        } else if (self.usm_ready) {
            try self.moeDeviceHybrid(layer, i, self.dev.input, self.dev.x, self.dev.inject);
            self.mark(clock, 5);
        } else {
            try self.moeDevice(layer, i, self.dev.input, self.dev.update);
            self.mark(clock, 5);
            try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
            self.mark(clock, 6);
        }
    }

    pub fn forward(self: *Engine, token: u32, want_logits: bool) !void {
        var clock = Io.Clock.awake.now(self.io);
        const tok_t0 = clock;
        const p_on = self.profile_detail;
        self.moe_clock = clock;
        const pos = self.tokens.items.len;
        if (token >= g.vocab) return error.InvalidToken;
        if (pos == self.context) return error.ContextFull;
        try self.tokens.ensureUnusedCapacity(self.alloc, 1);
        const xh = self.host_x;
        if (self.vision_embeds) |ve| if (self.image_pad_id == token and (self.vision_cursor + 1) * hidden <= ve.len) {
            @memcpy(xh[0..hidden], ve[self.vision_cursor * hidden ..][0..hidden]);
            self.vision_cursor += 1;
        } else {
            const t = self.embedding;
            const raw = self.embedding_data;
            const row = t.ggml_type.rowBytes(hidden);
            quant.dequantRowScalar(t.ggml_type, raw[token * row ..][0..row], xh[0..hidden]);
        } else {
            const t = self.embedding;
            const raw = self.embedding_data;
            const row = t.ggml_type.rowBytes(hidden);
            quant.dequantRowScalar(t.ggml_type, raw[token * row ..][0..row], xh[0..hidden]);
        }
        const use_batched = self.prefer_batched_decode and self.usm_ready and !(self.all_experts_resident and self.l1_preloaded);
        for (1..g.streams) |stream| @memcpy(xh[stream * hidden ..][0..hidden], xh[0..hidden]);
        if (self.usm_ready and self.qsa_gpu) {
            // Stage token embedding + layer-1 PLE embedding into pinned host USM (0 copySync stalls on both BMG and ACM!)
            const x_bytes = std.mem.sliceAsBytes(xh);
            @memcpy(self.device.host.?[0..x_bytes.len], x_bytes);
            if (!use_batched) {
                try self.device.driver.copyQueued(self.dev.x, self.device.host.?, x_bytes.len);
            }
            if (p_on) self.dprof.emb_ns += @intCast(tok_t0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            self.mark(&clock, 0);
            const tp0 = if (p_on) Io.Clock.awake.now(self.io) else clock;
            var ple_emb: [hidden]f32 = undefined;
            try self.ple.readCached(&self.ple_cache, token, self.tokens.items, &ple_emb);
            const ple_bytes = std.mem.sliceAsBytes(&ple_emb);
            const ple_off = x_bytes.len;
            @memcpy(self.device.host.?[ple_off..][0..ple_bytes.len], ple_bytes);
            if (!use_batched) {
                try self.device.driver.copyQueued(self.ple_emb_dev, self.device.host.? + ple_off, ple_bytes.len);
            }
            if (p_on) self.dprof.ple_ns += @intCast(tp0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        } else {
            try self.device.uploadBytes(self.dev.x, std.mem.sliceAsBytes(xh));
            if (p_on) self.dprof.emb_ns += @intCast(tok_t0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            self.mark(&clock, 0);
        }

        self.batched_decode = use_batched;
        self.pending_cpu_out_layer = null;
        defer {
            self.batched_decode = false;
            self.pending_cpu_out_layer = null;
            self.device.driver.active_cl = self.device.driver.imm_compute;
        }

        for (0..g.layers) |i| try self.runSingleLayer(i, token, pos, &clock);

        var slot_map_dirty = false;
        const can_promote = self.usm_ready and !(self.all_experts_resident and self.l1_preloaded);

        if (use_batched) {
            const thead0 = if (p_on) Io.Clock.awake.now(self.io) else clock;
            try self.device.driver.beginDecodeBatch(g.layers);
            if (self.pending_cpu_out_layer) |pl| {
                const prev_host = self.host_cpu_out.? + pl * hidden * @sizeOf(f32);
                try self.device.driver.copyQueued(self.dev.update, prev_host, hidden * @sizeOf(f32));
                try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
                self.pending_cpu_out_layer = null;
            }
            if (want_logits) {
                try self.mixDevice(self.head, self.dev.x, self.dev.input, self.dev.inject);
                const head_codec: gguf.GgmlType = @fromBackingInt(@intCast(self.output.codec));
                if (head_codec == .q6_k or head_codec == .q4_xe2 or head_codec == .q8_xe2)
                    try self.device.projectHead(self.output, hidden, g.vocab, self.device.result)
                else
                    try self.device.projectAct(self.output, self.dev.input, hidden, self.device.result, g.vocab);
                try self.device.driver.copyQueued(self.device.host.?, self.device.result, std.mem.sliceAsBytes(self.logits).len);
            }
            try self.device.driver.submitDecodeBatch(g.layers);
            if (can_promote and self.pending.items.len > 0) {
                slot_map_dirty = try self.completePendingPromotions(p_on, clock) or slot_map_dirty;
            }
            try self.device.driver.syncCompute();
            if (want_logits) {
                const dst_bytes = std.mem.sliceAsBytes(self.logits);
                @memcpy(dst_bytes, self.device.host.?[0..dst_bytes.len]);
                self.device.syncs += 1;
                if (p_on) self.dprof.head_ns += @intCast(thead0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
                self.mark(&clock, 7);
            }
        } else if (want_logits) {
            const thead0 = if (p_on) Io.Clock.awake.now(self.io) else clock;
            try self.mixDevice(self.head, self.dev.x, self.dev.input, self.dev.inject);
            const head_codec: gguf.GgmlType = @fromBackingInt(@intCast(self.output.codec));
            if (head_codec == .q6_k or head_codec == .q4_xe2 or head_codec == .q8_xe2)
                try self.device.projectHead(self.output, hidden, g.vocab, self.device.result)
            else
                try self.device.projectAct(self.output, self.dev.input, hidden, self.device.result, g.vocab);
            // Overlap previous token's L1/L2 copy-engine wait + evicted RAM install with GPU LM-head compute (~1.4ms)!
            if (can_promote and self.pending.items.len > 0) {
                slot_map_dirty = try self.completePendingPromotions(p_on, clock) or slot_map_dirty;
            }
            try self.device.readBytes(std.mem.sliceAsBytes(self.logits), self.device.result);
            if (p_on) self.dprof.head_ns += @intCast(thead0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            self.mark(&clock, 7);
        }
        if (self.usm_ready) {
            if (!want_logits and !use_batched) {
                if (can_promote and self.pending.items.len > 0) {
                    slot_map_dirty = try self.completePendingPromotions(p_on, clock) or slot_map_dirty;
                }
                try self.device.driver.syncImm();
            }
            if (!(self.all_experts_resident and self.l1_preloaded)) {
                if (self.pending.items.len > 0) {
                    slot_map_dirty = try self.completePendingPromotions(p_on, clock) or slot_map_dirty;
                }
                const tps0 = if (p_on) Io.Clock.awake.now(self.io) else clock;

                const missing_u16 = std.math.maxInt(u16);
                const n_tm = self.n_token_misses;
                for (self.token_misses[0..n_tm]) |tm| {
                    self.miss_freq[tm.layer][tm.expert] = self.miss_freq[tm.layer][tm.expert] +| 1;
                }
                self.decode_tok_counter += 1;
                const cold_decode = (self.decode_tok_counter <= 256 and n_tm > 64);
                const regime_shift = (!cold_decode and n_tm > 80);
                const max_decode_promote: usize = if (cold_decode) 8 else if (regime_shift) 4 else 2;
                const min_freq: u8 = if (cold_decode or regime_shift) 1 else 2;
                const rot_start: usize = if (n_tm > 0) (self.promote_cursor % n_tm) else 0;
                self.promote_cursor +%= 7;
                for (0..n_tm) |tmi| {
                    if (self.pending.items.len >= max_decode_promote) break;
                    const tm = self.token_misses[(rot_start + tmi) % n_tm];
                    const li: usize = tm.layer;
                    const eid: usize = tm.expert;
                    if (self.miss_freq[li][eid] < min_freq) continue;
                    const lc = &self.layers[li].cache;
                    if (lc.slotOf(eid) != null) continue;
                    if (self.inFlight(li, eid)) continue;
                    var victim: ?u16 = null;
                    var best_stamp: u64 = std.math.maxInt(u64);
                    for (0..lc.ways) |way| {
                        const ow = lc.owner[way];
                        if (ow == missing_u16) {
                            var busy = false;
                            for (self.pending.items) |p| if (p.layer == li and p.slot == way) { busy = true; break; };
                            if (!busy) { victim = @intCast(way); break; }
                            continue;
                        }
                        if (lc.stamps[way] < best_stamp) {
                            best_stamp = lc.stamps[way];
                            victim = @intCast(way);
                        }
                    }
                    if (victim) |slot| {
                        if (self.batch.host_stage[0] != null and self.batch.host_stage[1] != null) {
                            const pend_idx = self.pending.items.len;
                            const old = lc.owner[slot];
                            if (old != missing_u16) {
                                lc.map[old] = missing_u16;
                                slot_map_dirty = true;
                            }
                            lc.owner[slot] = missing_u16;
                            const lay = lc.layout;
                            const vram_ptr = lc.memory + @as(usize, slot) * lay.stride;
                            const pinned_h2d = self.batch.host_stage[0].? + pend_idx * self.max_slot_stride;
                            const pinned_d2h = self.batch.host_stage[1].? + pend_idx * self.max_slot_stride;
                            const h2d_src: [*]const u8 = if (self.l2_cache.peekPinned(li, eid)) |hit| blk_p: {
                                if (hit.pinned) break :blk_p hit.ptr;
                                @memcpy(pinned_h2d[0..lay.stride], hit.ptr[0..lay.stride]);
                                break :blk_p pinned_h2d;
                            } else blk_p: {
                                const src = try self.l2_cache.getOrRead(li, eid, lc.slotFileOffset(eid), lay.stride, &self.direct_file);
                                @memcpy(pinned_h2d[0..lay.stride], src);
                                break :blk_p pinned_h2d;
                            };
                            if (old != missing_u16) {
                                try self.device.driver.copyAsyncDirect(pinned_d2h, vram_ptr, lay.stride);
                            }
                            try self.device.driver.copyAsyncDirect(vram_ptr, h2d_src, lay.stride);
                            try self.pending.append(self.arena.allocator(), .{
                                .layer = @intCast(li),
                                .slot = slot,
                                .expert = @intCast(eid),
                                .evicted = old,
                                .stage_idx = @intCast(pend_idx),
                            });
                        }
                    }
                }
                self.n_token_misses = 0;
                if (slot_map_dirty) try self.syncSlotMap();
                if (p_on) {
                    self.dprof.prom_sched_ns += @intCast(tps0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
                    self.dprof.promoted += self.pending.items.len;
                }
            }
        }
        if (p_on and want_logits) {
            self.dprof.total_ns += @intCast(tok_t0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
            self.dprof.tokens += 1;
        }
        if (self.dflash) |df| {
            if (pos >= self.dflash_tap_start) {
                try df.appendContextKV(self.dflash_aux_dev.?, pos, 1);
            }
        }
        if (self.mtp) |m| {
            try self.device.driver.copyQueued(m.last_h_dev, self.dev.x, residual * @sizeOf(f32));
            m.has_h = true;
        }
        self.tokens.appendAssumeCapacity(token);
    }

    fn completePendingPromotions(self: *Engine, p_on: bool, clock: Io.Timestamp) !bool {
        const tpw0 = if (p_on) Io.Clock.awake.now(self.io) else clock;
        var dirty = false;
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
                dirty = true;
            }
        }
        self.pending.clearRetainingCapacity();
        if (p_on) self.dprof.prom_wait_ns += @intCast(tpw0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        return dirty;
    }

    inline fn isXe2Codec(codec: u32) bool {
        const c: gguf.GgmlType = @fromBackingInt(@intCast(codec));
        return c == .q4_xe2 or c == .q8_xe2;
    }

    inline fn layerHybridGuMode(layer: *const Layer) gpu.Gpu.HybridCodec {
        const lay = layer.cache.layout;
        return gpu.Gpu.hybridGuCodec(
            lay.codec[0],
            lay.codec[1],
            @fromBackingInt(@intCast(layer.shared.gate.codec)),
            @fromBackingInt(@intCast(layer.shared.up.codec)),
        );
    }

    inline fn layerHybridDnMode(layer: *const Layer) gpu.Gpu.HybridCodec {
        const lay = layer.cache.layout;
        return gpu.Gpu.hybridDnCodec(
            lay.codec[2],
            @fromBackingInt(@intCast(layer.shared.down.codec)),
        );
    }

    fn moeDeviceResident(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, res_x: [*]u8, inject: [*]const u8) !void {
        const p_on = self.profile_detail;
        const tm0 = if (p_on) Io.Clock.awake.now(self.io) else self.moe_clock;
        const base = self.device.result;
        if (gpu.Gpu.isMultiCodec(layer.router.codec) and gpu.Gpu.isMultiCodec(layer.shared_gate.codec)) {
            try self.device.multiProj4(
                layer.router, base, g.experts,
                layer.shared_gate, base + g.experts * @sizeOf(f32), 1,
                null, base, 0,
                null, base, 0,
                x, hidden,
            );
        } else {
            try self.device.projectAct(layer.router, x, hidden, base, g.experts);
            try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        }
        const info_ptr = self.layer_moe_info_dev + layer_index * @sizeOf(gpu.LayerMoEInfo);
        try self.device.routerTop8Resident(base, base + g.experts * @sizeOf(f32), info_ptr, self.dev_hybrid_experts, self.dev_route_pkt);
        try self.device.expertBatchHybridScatter(self.dev_hybrid_experts, self.dev_route_pkt, res_x, inject, layerHybridGuMode(layer), layerHybridDnMode(layer));
        layer.cache.hits += g.routed;
        if (p_on) self.dprof.moe_enq_ns += @intCast(tm0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
    }

    fn moeDeviceHybrid(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, res_x: [*]u8, inject: [*]const u8) !void {
        const p_on = self.profile_detail;
        const tm0 = if (p_on) Io.Clock.awake.now(self.io) else self.moe_clock;
        const base = self.device.result;
        if (gpu.Gpu.isMultiCodec(layer.router.codec) and gpu.Gpu.isMultiCodec(layer.shared_gate.codec)) {
            try self.device.multiProj4(
                layer.router, base, g.experts,
                layer.shared_gate, base + g.experts * @sizeOf(f32), 1,
                null, base, 0,
                null, base, 0,
                x, hidden,
            );
        } else {
            try self.device.projectAct(layer.router, x, hidden, base, g.experts);
            try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        }

        const slot_map_ptr = self.vram_slot_map_dev + layer_index * g.experts * @sizeOf(i16);
        const info_ptr = self.layer_moe_info_dev + layer_index * @sizeOf(gpu.LayerMoEInfo);
        self.decode_seq +%= 1;
        if (self.decode_seq == 0) self.decode_seq = 1;
        const expected_seq = self.decode_seq;
        const mb = self.host_mailbox.?;
        const xq_u32_cnt: u32 = @intCast(((hidden / 32) * @sizeOf(quant.ActQ8_32Cpu)) / 4);
        // On Alchemist (batched_decode), zeEventHostSynchronize adds ~70-90us WDDM KMD round-trip per layer (~3.2ms/tok).
        // Polling the system-scope atomic sequence in pinned host_mb wakes up in ~1-2us via PCIe posted write!
        const use_route_event = !self.batched_decode;
        try self.device.routerTop8Hybrid(
            base,
            base + g.experts * @sizeOf(f32),
            slot_map_ptr,
            info_ptr,
            self.dev_hybrid_experts,
            self.dev_route_pkt,
            mb,
            xq_u32_cnt,
            expected_seq,
            use_route_event,
        );

        try self.device.expertBatchHybridScatter(self.dev_hybrid_experts, self.dev_route_pkt, res_x, inject, layerHybridGuMode(layer), layerHybridDnMode(layer));
        if (self.batched_decode) {
            try self.device.driver.submitDecodeBatch(layer_index);
        }

        const tm1 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        if (p_on) self.dprof.moe_enq_ns += @intCast(tm0.durationTo(tm1).nanoseconds);

        if (use_route_event) {
            try self.device.driver.waitRouteEvent();
        } else {
            const seq_ptr: *align(4) u32 = @ptrCast(@alignCast(mb + 2752));
            var spins: u32 = 0;
            while (@atomicLoad(u32, seq_ptr, .acquire) != expected_seq) {
                std.atomic.spinLoopHint();
                spins += 1;
                if (spins == 50_000_000) {
                    if (self.batched_decode) try self.device.driver.syncCompute() else try self.device.driver.syncImm();
                    break;
                }
            }
        }

        if (p_on) self.dprof.moe_spin_ns += @intCast(tm1.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
        const pkt: gpu.HybridRoutePkt = @as(*const gpu.HybridRoutePkt, @ptrCast(@alignCast(mb))).*;
        for (0..g.routed) |k| {
            const eid: usize = @intCast(pkt.all_ids[k]);
            if (layer.cache.slotOf(eid)) |slot| {
                layer.cache.hits += 1;
                layer.cache.tick +%= 1;
                layer.cache.stamps[slot] = layer.cache.tick;
            } else {
                layer.cache.misses += 1;
            }
        }

        if (pkt.n_miss == 0) return;

        const n_cpu: usize = @intCast(pkt.n_miss);
        const lay = layer.cache.layout;
        var miss_eids: [g.routed]usize = undefined;
        var miss_offs: [g.routed]u64 = undefined;
        var miss_slices: [g.routed][]const u8 = undefined;
        for (0..n_cpu) |mi| {
            const eid: usize = @intCast(pkt.miss_ids[mi]);
            miss_eids[mi] = eid;
            miss_offs[mi] = layer.cache.slotFileOffset(eid);
            if (self.n_token_misses < self.token_misses.len) {
                self.token_misses[self.n_token_misses] = .{ .layer = @intCast(layer_index), .expert = @intCast(eid) };
                self.n_token_misses += 1;
            }
        }
        const tm2 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        try self.l2_cache.getOrReadBatch(layer_index, miss_eids[0..n_cpu], miss_offs[0..n_cpu], lay.stride, &self.direct_file, miss_slices[0..n_cpu]);
        var cpu_misses: [g.routed]cpu_moe.MissExpert = undefined;
        for (0..n_cpu) |mi| {
            cpu_misses[mi] = .{
                .slot_bytes = miss_slices[mi],
                .layout = lay,
                .scale = pkt.miss_w[mi],
            };
        }
        const tm3 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        if (p_on) {
            self.dprof.moe_l2_ns += @intCast(tm2.durationTo(tm3).nanoseconds);
            self.dprof.miss_experts += n_cpu;
            self.dprof.miss_layers += 1;
        }

        const xq_ptr: *const [hidden / 32]quant.ActQ8_32Cpu = @ptrCast(@alignCast(mb + 128));
        const cpu_out = if (p_on) blk: {
            self.cpu_pool.runPreQuantGu(xq_ptr, cpu_misses[0..n_cpu]);
            const tm4 = Io.Clock.awake.now(self.io);
            self.dprof.moe_cpu_gu_ns += @intCast(tm3.durationTo(tm4).nanoseconds);
            const out_p = self.cpu_pool.runPreQuantDn();
            const tm5 = Io.Clock.awake.now(self.io);
            self.dprof.moe_cpu_dn_ns += @intCast(tm4.durationTo(tm5).nanoseconds);
            break :blk out_p;
        } else self.cpu_pool.runPreQuant(xq_ptr, cpu_misses[0..n_cpu]);
        const tm6 = if (p_on) Io.Clock.awake.now(self.io) else tm0;
        const cpu_bytes = std.mem.sliceAsBytes(cpu_out);
        const layer_out_host = self.host_cpu_out.? + layer_index * hidden * @sizeOf(f32);
        @memcpy(layer_out_host[0..cpu_bytes.len], cpu_bytes);
        if (self.batched_decode) {
            self.pending_cpu_out_layer = layer_index;
        } else {
            try self.device.driver.copyQueued(self.dev.update, layer_out_host, cpu_bytes.len);
            try self.device.scatterDevice(res_x, self.dev.update, inject);
        }
        if (p_on) self.dprof.moe_d2d_ns += @intCast(tm6.durationTo(Io.Clock.awake.now(self.io)).nanoseconds);
    }

    fn moeDeviceScatter(self: *Engine, layer: *Layer, layer_index: usize, x: [*]const u8, res_x: [*]u8, inject: [*]const u8) !void {
        try self.device.quantAct(x, hidden);
        const base = self.device.result;
        try self.device.projectAct(layer.router, x, hidden, base, g.experts);
        try self.device.projectAct(layer.shared_gate, x, hidden, base + g.experts * @sizeOf(f32), 1);
        const ids = self.sel_ids + layer_index * (g.routed + 1) * @sizeOf(i32);
        const weights = self.sel_w + layer_index * (g.routed + 1) * @sizeOf(f32);
        try self.device.routerTop8(base, base + g.experts * @sizeOf(f32), ids, weights);
        try self.device.expertBatchIndexedScatter(self.table_dev + layer_index * (g.experts + 1) * @sizeOf(gpu.Expert), ids, weights, res_x, inject);
    }

    pub const mixBatched = prefill.mixBatched;
    pub const mixBatchedQ8 = prefill.mixBatchedQ8;
    pub const scatterMixBatchedQ8 = prefill.scatterMixBatchedQ8;
    pub const readPleBatch = prefill.readPleBatch;
    pub const stageExpertsBurst = prefill.stageExpertsBurst;
    pub const forwardPrefillBatch = prefill.forwardPrefillBatch;
    pub const MacroScratch = prefill.MacroScratch;
    pub const forwardPrefillMacro = prefill.forwardPrefillMacro;
    pub const forwardPrefillMacroWithScratch = prefill.forwardPrefillMacroWithScratch;

    pub const verifyBlock = speculative.verifyBlock;
    pub const verifyBlockFullLogits = speculative.verifyBlockFullLogits;
    pub const commitVerify = speculative.commitVerify;

    pub const SubblockDump = struct {
        hc_in: [2][hidden]f32 = undefined,
        attn: [2][hidden]f32 = undefined,
        moe: [2][residual]f32 = undefined,
    };

    pub fn runSingleDiag(self: *Engine, tokens: []const u32, hybrid: bool) !SubblockDump {
        try self.reset();
        self.setUsmActive(hybrid);
        var dump: SubblockDump = .{};
        var clock = Io.Clock.awake.now(self.io);
        for (tokens, 0..) |token, t_idx| {
            const is_last = (t_idx + 1 == tokens.len);
            const pos = self.tokens.items.len;
            const xh = self.host_x;
            const t_emb = self.embedding;
            const row = t_emb.ggml_type.rowBytes(hidden);
            quant.dequantRowScalar(t_emb.ggml_type, self.embedding_data[token * row ..][0..row], xh[0..hidden]);
            for (1..g.streams) |stream| @memcpy(xh[stream * hidden ..][0..hidden], xh[0..hidden]);
            try self.device.uploadBytes(self.dev.x, std.mem.sliceAsBytes(xh));
            for (0..4) |i| {
                const layer = &self.layers[i];
                if (i == g.ple_layer) {
                    var emb: [hidden]f32 = undefined;
                    const p = self.ple_weights;
                    try self.ple.readCached(&self.ple_cache, token, self.tokens.items, &emb);
                    try self.device.uploadBytes(self.ple_emb_dev, std.mem.sliceAsBytes(&emb));
                    try self.device.quantAct(self.ple_emb_dev, hidden);
                    try self.device.projectAct(p.key, self.ple_emb_dev, hidden, self.ple_key_dev, residual);
                    try self.device.projectAct(p.value, self.ple_emb_dev, hidden, self.ple_val_dev, hidden);
                    try self.device.plePostDevice(self.dev.x, self.ple_key_dev, self.ple_val_dev, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos);
                }
                try self.mixDevice(layer.attn, self.dev.x, self.dev.input, self.dev.inject);
                if (is_last and (i == 0 or i == 3)) {
                    const slot: usize = if (i == 0) 0 else 1;
                    try self.device.readDevice(&dump.hc_in[slot], self.dev.input);
                }
                switch (layer.attention) {
                    .gdn => |w| try self.recurrenceDevice(w, pos),
                    .qsa => |w| try self.attentionDevice(w, pos),
                }
                if (is_last and (i == 0 or i == 3)) {
                    const slot: usize = if (i == 0) 0 else 1;
                    try self.device.readDevice(&dump.attn[slot], self.dev.update);
                }
                try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
                try self.mixDevice(layer.ffn, self.dev.x, self.dev.input, self.dev.inject);
                if (self.usm_ready) {
                    try self.moeDeviceHybrid(layer, i, self.dev.input, self.dev.x, self.dev.inject);
                } else {
                    try self.moeDevice(layer, i, self.dev.input, self.dev.update);
                    try self.device.scatterDevice(self.dev.x, self.dev.update, self.dev.inject);
                }
                if (is_last and (i == 0 or i == 3)) {
                    const slot: usize = if (i == 0) 0 else 1;
                    try self.device.readDevice(&dump.moe[slot], self.dev.x);
                }
                _ = &clock;
            }
            try self.tokens.append(self.alloc, token);
        }
        return dump;
    }

    pub fn printDecodeGpuDiag(self: *Engine, token: u32) !void {
        const pos = self.tokens.items.len;
        if (pos >= self.context or token >= g.vocab) return;
        const ts0 = Io.Clock.awake.now(self.io);
        for (0..50) |_| {
            try self.device.driver.fillZero(self.device.driver.imm_compute, self.device.result, 64);
            try self.device.driver.syncImm();
        }
        const sync_ms = @as(f64, @floatFromInt(ts0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds)) / (50.0 * 1e6);

        const xh = self.host_x;
        const t_emb = self.embedding;
        const row = t_emb.ggml_type.rowBytes(hidden);
        quant.dequantRowScalar(t_emb.ggml_type, self.embedding_data[token * row ..][0..row], xh[0..hidden]);
        for (1..g.streams) |stream| @memcpy(xh[stream * hidden ..][0..hidden], xh[0..hidden]);
        try self.device.uploadBytes(self.dev.x, std.mem.sliceAsBytes(xh));

        var hc_att_ns: i128 = 0;
        var gdn_ns: i128 = 0;
        var qsa_ns: i128 = 0;
        var hc_ffn_ns: i128 = 0;
        var rtr_ns: i128 = 0;
        var mb_ns: i128 = 0;
        var moe_gu_ns: i128 = 0;
        var moe_dn_ns: i128 = 0;

        for (0..g.layers) |i| {
            const layer = &self.layers[i];
            if (i == g.ple_layer) {
                var emb: [hidden]f32 = undefined;
                const p = self.ple_weights;
                try self.ple.readCached(&self.ple_cache, token, self.tokens.items, &emb);
                try self.device.uploadBytes(self.ple_emb_dev, std.mem.sliceAsBytes(&emb));
                try self.device.quantAct(self.ple_emb_dev, hidden);
                try self.device.projectAct(p.key, self.ple_emb_dev, hidden, self.ple_key_dev, residual);
                try self.device.projectAct(p.value, self.ple_emb_dev, hidden, self.ple_val_dev, hidden);
                try self.device.plePostDevice(self.dev.x, self.ple_key_dev, self.ple_val_dev, p.key_norm_dev, p.query_norm_dev, p.conv_norm_dev, p.conv_dev, self.ple_history_dev, pos);
                try self.device.driver.syncImm();
            }
            var t = Io.Clock.awake.now(self.io);
            try self.mixDevice(layer.attn, self.dev.x, self.dev.input, self.dev.inject);
            try self.device.driver.syncImm();
            var n = Io.Clock.awake.now(self.io);
            hc_att_ns += n.nanoseconds - t.nanoseconds;
            t = n;

            switch (layer.attention) {
                .gdn => |w| try self.recurrenceDevice(w, pos),
                .qsa => |w| try self.attentionDevice(w, pos),
            }
            try self.device.driver.syncImm();
            n = Io.Clock.awake.now(self.io);
            if (g.isQsa(i)) qsa_ns += n.nanoseconds - t.nanoseconds else gdn_ns += n.nanoseconds - t.nanoseconds;
            t = n;

            try self.scatterMixDevice(layer.ffn, self.dev.x, self.dev.update, self.dev.input, self.dev.inject);
            try self.device.driver.syncImm();
            n = Io.Clock.awake.now(self.io);
            hc_ffn_ns += n.nanoseconds - t.nanoseconds;
            t = n;

            const base = self.device.result;
            if (gpu.Gpu.isMultiCodec(layer.router.codec) and gpu.Gpu.isMultiCodec(layer.shared_gate.codec)) {
                try self.device.multiProj4(
                    layer.router, base, g.experts,
                    layer.shared_gate, base + g.experts * @sizeOf(f32), 1,
                    null, base, 0,
                    null, base, 0,
                    self.dev.input, hidden,
                );
            } else {
                try self.device.projectAct(layer.router, self.dev.input, hidden, base, g.experts);
                try self.device.projectAct(layer.shared_gate, self.dev.input, hidden, base + g.experts * @sizeOf(f32), 1);
            }
            try self.device.driver.syncImm();
            n = Io.Clock.awake.now(self.io);
            rtr_ns += n.nanoseconds - t.nanoseconds;
            t = n;

            if (self.usm_ready and self.host_mailbox != null) {
                const slot_map_ptr = self.vram_slot_map_dev + i * g.experts * @sizeOf(i16);
                const info_ptr = self.layer_moe_info_dev + i * @sizeOf(gpu.LayerMoEInfo);
                self.decode_seq +%= 1;
                if (self.decode_seq == 0) self.decode_seq = 1;
                const xq_u32_cnt: u32 = @intCast(((hidden / 32) * @sizeOf(quant.ActQ8_32Cpu)) / 4);
                try self.device.routerTop8Hybrid(
                    base, base + g.experts * @sizeOf(f32), slot_map_ptr, info_ptr,
                    self.dev_hybrid_experts, self.dev_route_pkt, self.host_mailbox.?, xq_u32_cnt, self.decode_seq, true,
                );
                try self.device.driver.waitRouteEvent();
                n = Io.Clock.awake.now(self.io);
                mb_ns += n.nanoseconds - t.nanoseconds;
                t = n;

                const gu_mode = layerHybridGuMode(layer);
                const dn_mode = layerHybridDnMode(layer);
                try self.device.expertBatchHybridGuQuant(self.dev_hybrid_experts, self.dev_route_pkt, gu_mode);
                try self.device.driver.syncImm();
                n = Io.Clock.awake.now(self.io);
                moe_gu_ns += n.nanoseconds - t.nanoseconds;
                t = n;

                try self.device.expertBatchHybridDnMerge(self.dev_hybrid_experts, self.dev_route_pkt, self.dev.x, self.dev.inject, dn_mode);
                try self.device.driver.syncImm();
                n = Io.Clock.awake.now(self.io);
                moe_dn_ns += n.nanoseconds - t.nanoseconds;
            }
        }
        const th0 = Io.Clock.awake.now(self.io);
        try self.mixDevice(self.head, self.dev.x, self.dev.input, self.dev.inject);
        const head_codec: gguf.GgmlType = @fromBackingInt(@intCast(self.output.codec));
        if (head_codec == .q6_k or head_codec == .q4_xe2 or head_codec == .q8_xe2)
            try self.device.projectHead(self.output, hidden, g.vocab, self.device.result)
        else
            try self.device.projectAct(self.output, self.dev.input, hidden, self.device.result, g.vocab);
        try self.device.readBytes(std.mem.sliceAsBytes(self.logits), self.device.result);
        const head_ms = @as(f64, @floatFromInt(th0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds)) / 1e6;

        const m = struct {
            fn f(ns: i128) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e6;
            }
        }.f;
        const tot = m(hc_att_ns + gdn_ns + qsa_ns + hc_ffn_ns + rtr_ns + mb_ns + moe_gu_ns + moe_dn_ns) + head_ms;
        std.debug.print(
            "[decode-gpu-diag pos={d} | fill+sync={d:.3}ms | synced_sum={d:.2}ms]\n" ++
                "  hc_att={d:.2}ms gdn={d:.2}ms qsa={d:.2}ms hc_ffn={d:.2}ms rtr={d:.2}ms mb={d:.2}ms moe_gu={d:.2}ms moe_dn={d:.2}ms head={d:.2}ms\n",
            .{
                pos, sync_ms, tot,
                m(hc_att_ns), m(gdn_ns), m(qsa_ns), m(hc_ffn_ns), m(rtr_ns), m(mb_ns), m(moe_gu_ns), m(moe_dn_ns), head_ms,
            },
        );
    }

    pub fn greedy(self: *const Engine) !u32 {
        if (!std.math.isFinite(self.logits[0])) return error.NonFiniteLogits;
        var best: u32 = 0;
        for (self.logits[1..], 1..) |value, id| {
            if (!std.math.isFinite(value)) return error.NonFiniteLogits;
            if (value > self.logits[best]) best = @intCast(id);
        }
        return best;
    }
};

test "computeVramPlan scales cleanly across 10GB, 12GB, 16GB, 24GB, and 32GB Intel Arc GPUs" {
    const fixed_256k: usize = 4_400 * 1024 * 1024;
    const fixed_128k: usize = 3_680 * 1024 * 1024;
    const slot_est: usize = 1_750_000;
    const all_slots: usize = g.layers * g.experts;

    const p10 = computeVramPlan(10 * 1024 * 1024 * 1024, 0, fixed_128k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 7782), p10.cap_mib);
    try std.testing.expect(!p10.all_experts_resident);
    try std.testing.expect(p10.expert_slots > 2000 and p10.expert_slots < 3000);

    const p12 = computeVramPlan(12 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 9216), p12.cap_mib);
    try std.testing.expect(!p12.all_experts_resident);
    try std.testing.expect(p12.expert_slots > 2000 and p12.expert_slots < 4000);

    const p16 = computeVramPlan(16 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 12779), p16.cap_mib);
    try std.testing.expect(!p16.all_experts_resident);
    try std.testing.expect(p16.expert_slots > 4500 and p16.expert_slots < 5500);

    const p24 = computeVramPlan(24 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expectEqual(@as(usize, 22528), p24.cap_mib);
    try std.testing.expect(p24.all_experts_resident);
    try std.testing.expectEqual(all_slots, p24.expert_slots);
    try std.testing.expectEqual(@as(usize, 0), p24.l2_slots_needed);

    const p32 = computeVramPlan(32 * 1024 * 1024 * 1024, 0, fixed_256k, slot_est, all_slots);
    try std.testing.expect(p32.all_experts_resident);
    try std.testing.expectEqual(all_slots, p32.expert_slots);
    try std.testing.expectEqual(@as(usize, 0), p32.l2_slots_needed);
}
