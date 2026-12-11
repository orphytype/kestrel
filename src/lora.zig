const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const gguf = @import("gguf.zig");
const g = @import("geometry.zig");
const quant = @import("quant_cpu.zig");

pub const pi_lora_filename = "Qwen4-35B-A3B-Pi-LoRA.gguf";
pub const pi_lora_path = "models\\" ++ pi_lora_filename;
pub const pi_lora_url = "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA/resolve/main/adapter.gguf";
pub const pi_lora_expected_bytes: u64 = 205_792;

pub const LoraMatrix = struct {
    target: []const u8, // Packed .kestrel tensor name (e.g. "blk.0.attn_qkv.weight")
    a: []f32, // [rank * cols] row-major
    b: []f32, // [rows * rank] row-major
    rank: usize,
    cols: usize,
    rows: usize,
    scale: f32, // user_scale * (alpha / original_rank)
};

pub const LoraSet = struct {
    arena: std.heap.ArenaAllocator,
    matrices: []LoraMatrix,
    applied_count: usize = 0,

    pub fn deinit(self: *LoraSet) void {
        self.arena.deinit();
    }

    pub fn findFirst(self: *const LoraSet, target: []const u8) ?*const LoraMatrix {
        for (self.matrices) |*lm| {
            if (std.mem.eql(u8, lm.target, target)) return lm;
        }
        return null;
    }

    pub fn hasTarget(self: *const LoraSet, target: []const u8) bool {
        return self.findFirst(target) != null;
    }
};

const FusedSplit = struct {
    source: []const u8,
    first: []const u8,
    second: []const u8,
    cols: usize,
    first_rows: usize,
    second_rows: usize,
};

const fused_splits = [_]FusedSplit{
    .{ .source = "attn_qkv_gate.weight", .first = "attn_qkv.weight", .second = "attn_gate.weight", .cols = g.hidden, .first_rows = g.conv_width, .second_rows = g.value },
    .{ .source = "ssm_beta_alpha.weight", .first = "ssm_beta.weight", .second = "ssm_alpha.weight", .cols = g.hidden, .first_rows = g.gdn_v_heads, .second_rows = g.gdn_v_heads },
    .{ .source = "hc_attn_down_inject.weight", .first = "hc_attn_down.weight", .second = "hc_attn_inject.weight", .cols = g.residual, .first_rows = g.rank, .second_rows = g.streams },
    .{ .source = "hc_ffn_down_inject.weight", .first = "hc_ffn_down.weight", .second = "hc_ffn_inject.weight", .cols = g.residual, .first_rows = g.rank, .second_rows = g.streams },
};

pub fn parseSpec(spec: []const u8) struct { path: []const u8, scale: f32 } {
    if (std.mem.lastIndexOfScalar(u8, spec, ':')) |colon| {
        const after = spec[colon + 1 ..];
        const has_sep = std.mem.indexOfAny(u8, after, "\\/") != null;
        if (!has_sep and after.len > 0) {
            if (std.fmt.parseFloat(f32, after)) |sc| {
                return .{ .path = spec[0..colon], .scale = sc };
            } else |_| {}
        }
    }
    return .{ .path = spec, .scale = 1.0 };
}

fn appendPrunedSubMatrix(
    alloc: Allocator,
    list: *std.ArrayList(LoraMatrix),
    target_name: []const u8,
    a_full: []const f32,
    b_full: []const f32,
    orig_rank: usize,
    cols: usize,
    row_start: usize,
    sub_rows: usize,
    scale: f32,
) !void {
    // Identify non-zero rank columns in B[row_start .. row_start + sub_rows, :].
    // Block-diagonal GGUF LoRAs (e.g. Pi-Agent v2 attn_qkv_gate / ssm_beta_alpha)
    // pad each half with zero columns; pruning them halves merge work bit-identically
    // while preserving `scale = user_scale * (alpha / orig_rank)`.
    var active = try alloc.alloc(usize, orig_rank);
    defer alloc.free(active);
    var n_act: usize = 0;
    for (0..orig_rank) |k| {
        var nz = false;
        for (0..sub_rows) |r| {
            if (b_full[(row_start + r) * orig_rank + k] != 0.0) {
                nz = true;
                break;
            }
        }
        if (nz) {
            active[n_act] = k;
            n_act += 1;
        }
    }
    if (n_act == 0) return;

    const a_sub = try alloc.alloc(f32, n_act * cols);
    const b_sub = try alloc.alloc(f32, sub_rows * n_act);
    for (active[0..n_act], 0..) |orig_k, dst_k| {
        @memcpy(a_sub[dst_k * cols ..][0..cols], a_full[orig_k * cols ..][0..cols]);
    }
    for (0..sub_rows) |r| {
        const src_row = b_full[(row_start + r) * orig_rank ..][0..orig_rank];
        const dst_row = b_sub[r * n_act ..][0..n_act];
        for (active[0..n_act], 0..) |orig_k, dst_k| {
            dst_row[dst_k] = src_row[orig_k];
        }
    }
    try list.append(alloc, .{
        .target = target_name,
        .a = a_sub,
        .b = b_sub,
        .rank = n_act,
        .cols = cols,
        .rows = sub_rows,
        .scale = scale,
    });
}

fn loadGgufInto(io: Io, alloc: Allocator, path: []const u8, user_scale: f32, list: *std.ArrayList(LoraMatrix)) !void {
    var lf = try gguf.GgufFile.open(io, alloc, path);
    defer lf.close();
    const alpha_meta = lf.getF32("adapter.lora.alpha");

    var loaded_any = false;
    for (lf.tensor_list.items) |ta| {
        if (!std.mem.endsWith(u8, ta.name, ".lora_a")) continue;
        const base_name = ta.name[0 .. ta.name.len - ".lora_a".len];
        const b_name = try std.fmt.allocPrint(alloc, "{s}.lora_b", .{base_name});
        const tb = lf.getTensor(b_name) orelse return error.MissingLoraB;
        if (ta.n_dims != 2 or tb.n_dims != 2) return error.InvalidLoraShape;
        const cols: usize = @intCast(ta.cols());
        const rank: usize = @intCast(ta.rows());
        const b_rank: usize = @intCast(tb.cols());
        const rows: usize = @intCast(tb.rows());
        if (rank == 0 or rank != b_rank) return error.InvalidLoraShape;

        const a_buf = try alloc.alloc(f32, rank * cols);
        const b_buf = try alloc.alloc(f32, rows * rank);
        const a_raw = lf.tensorSlice(ta);
        const b_raw = lf.tensorSlice(tb);
        const a_rb: usize = @intCast(ta.ggml_type.rowBytes(cols));
        const b_rb: usize = @intCast(tb.ggml_type.rowBytes(rank));
        for (0..rank) |k| quant.dequantRowScalar(ta.ggml_type, a_raw[k * a_rb ..][0..a_rb], a_buf[k * cols ..][0..cols]);
        for (0..rows) |r| quant.dequantRowScalar(tb.ggml_type, b_raw[r * b_rb ..][0..b_rb], b_buf[r * rank ..][0..rank]);

        const alpha = alpha_meta orelse @as(f32, @floatFromInt(rank));
        const scale = user_scale * (alpha / @as(f32, @floatFromInt(rank)));

        // Check if base_name is a fused GGUF tensor that .kestrel splits into two matrices.
        const period = if (std.mem.startsWith(u8, base_name, "blk.")) std.mem.indexOfScalarPos(u8, base_name, 4, '.') else null;
        const suffix = if (period) |dot| base_name[dot + 1 ..] else base_name;
        var matched_split: ?FusedSplit = null;
        if (period != null) {
            for (fused_splits) |sp| {
                if (std.mem.eql(u8, suffix, sp.source) and cols == sp.cols and rows == sp.first_rows + sp.second_rows) {
                    matched_split = sp;
                    break;
                }
            }
        }
        if (matched_split) |sp| {
            const prefix = base_name[0 .. period.? + 1];
            const first_name = try std.mem.concat(alloc, u8, &.{ prefix, sp.first });
            const second_name = try std.mem.concat(alloc, u8, &.{ prefix, sp.second });
            try appendPrunedSubMatrix(alloc, list, first_name, a_buf, b_buf, rank, cols, 0, sp.first_rows, scale);
            try appendPrunedSubMatrix(alloc, list, second_name, a_buf, b_buf, rank, cols, sp.first_rows, sp.second_rows, scale);
            loaded_any = true;
        } else {
            try list.append(alloc, .{
                .target = try alloc.dupe(u8, base_name),
                .a = a_buf,
                .b = b_buf,
                .rank = rank,
                .cols = cols,
                .rows = rows,
                .scale = scale,
            });
            loaded_any = true;
        }
    }
    if (!loaded_any) return error.EmptyLoraAdapter;
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn decodeSafetensorsF32(alloc: Allocator, dtype: []const u8, raw: []const u8, n_elems: usize) ![]f32 {
    const out = try alloc.alloc(f32, n_elems);
    if (std.mem.eql(u8, dtype, "BF16")) {
        if (raw.len != n_elems * 2) return error.InvalidLoraShape;
        for (0..n_elems) |i| out[i] = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
    } else if (std.mem.eql(u8, dtype, "F16")) {
        if (raw.len != n_elems * 2) return error.InvalidLoraShape;
        for (0..n_elems) |i| {
            const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            out[i] = @floatCast(h);
        }
    } else if (std.mem.eql(u8, dtype, "F32")) {
        if (raw.len != n_elems * 4) return error.InvalidLoraShape;
        @memcpy(std.mem.sliceAsBytes(out), raw);
    } else {
        return error.UnsupportedQuantType;
    }
    return out;
}

fn mapPeftTarget(alloc: Allocator, peft_base: []const u8) !?[]const u8 {
    const layers_marker = "layers.";
    const lpos = std.mem.indexOf(u8, peft_base, layers_marker) orelse return null;
    const after_l = peft_base[lpos + layers_marker.len ..];
    const dot = std.mem.indexOfScalar(u8, after_l, '.') orelse return null;
    const layer_str = after_l[0..dot];
    const rest = after_l[dot + 1 ..];

    const mapped: ?[]const u8 = if (std.mem.eql(u8, rest, "linear_attn.in_proj_qkv"))
        "attn_qkv.weight"
    else if (std.mem.eql(u8, rest, "linear_attn.in_proj_z"))
        "attn_gate.weight"
    else if (std.mem.eql(u8, rest, "linear_attn.in_proj_a"))
        "ssm_alpha.weight"
    else if (std.mem.eql(u8, rest, "linear_attn.in_proj_b"))
        "ssm_beta.weight"
    else if (std.mem.eql(u8, rest, "linear_attn.out_proj"))
        "ssm_out.weight"
    else if (std.mem.eql(u8, rest, "self_attn.q_proj"))
        "attn_q.weight"
    else if (std.mem.eql(u8, rest, "self_attn.k_proj"))
        "attn_k.weight"
    else if (std.mem.eql(u8, rest, "self_attn.v_proj"))
        "attn_v.weight"
    else if (std.mem.eql(u8, rest, "self_attn.o_proj"))
        "attn_output.weight"
    else if (std.mem.eql(u8, rest, "mlp.shared_expert.gate_proj"))
        "ffn_gate_shexp.weight"
    else if (std.mem.eql(u8, rest, "mlp.shared_expert.up_proj"))
        "ffn_up_shexp.weight"
    else if (std.mem.eql(u8, rest, "mlp.shared_expert.down_proj"))
        "ffn_down_shexp.weight"
    else
        null;

    if (mapped) |stem| {
        return try std.fmt.allocPrint(alloc, "blk.{s}.{s}", .{ layer_str, stem });
    }
    return null;
}

fn loadPeftSafetensorsInto(io: Io, alloc: Allocator, path: []const u8, user_scale: f32, list: *std.ArrayList(LoraMatrix)) !void {
    const is_file = std.mem.endsWith(u8, path, ".safetensors");
    const sep: []const u8 = if (path.len > 0 and (path[path.len - 1] == '/' or path[path.len - 1] == '\\')) "" else "/";
    const st_path = if (is_file) try alloc.dupe(u8, path) else try std.fmt.allocPrint(alloc, "{s}{s}adapter_model.safetensors", .{ path, sep });
    const dir_path = if (is_file) (std.fs.path.dirname(path) orelse ".") else path;
    const cfg_path = try std.fs.path.join(alloc, &.{ dir_path, "adapter_config.json" });

    var cfg_alpha: ?f32 = null;
    if (Io.Dir.cwd().readFileAlloc(io, cfg_path, alloc, .limited(256 * 1024))) |cfg_bytes| {
        if (std.json.parseFromSlice(std.json.Value, alloc, cfg_bytes, .{})) |cfg_parsed| {
            if (cfg_parsed.value == .object) {
                if (cfg_parsed.value.object.get("lora_alpha")) |av| {
                    cfg_alpha = switch (av) {
                        .float => |fv| @floatCast(fv),
                        .integer => |iv| @floatFromInt(iv),
                        else => null,
                    };
                }
            }
        } else |_| {}
    } else |_| {}

    const file = try Io.Dir.cwd().openFile(io, st_path, .{ .mode = .read_only });
    defer file.close(io);
    const st = try file.stat(io);
    if (st.size < 16) return error.InvalidSafetensors;

    var mm = try Io.File.MemoryMap.create(io, file, .{
        .len = @intCast(st.size),
        .protection = .{ .read = true, .write = false },
        .populate = false,
    });
    defer mm.destroy(io);

    const hdr_len = std.mem.readInt(u64, mm.memory[0..8], .little);
    if (8 + hdr_len > mm.memory.len) return error.InvalidSafetensors;
    const hdr_json = mm.memory[8..][0..@intCast(hdr_len)];
    const payload = mm.memory[@intCast(8 + hdr_len)..];

    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, hdr_json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    var loaded_any = false;
    var it = root.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (!std.mem.endsWith(u8, name, ".lora_A.weight")) continue;
        const base = name[0 .. name.len - ".lora_A.weight".len];
        const target = (try mapPeftTarget(alloc, base)) orelse continue;
        const b_key = try std.fmt.allocPrint(alloc, "{s}.lora_B.weight", .{base});
        const b_val = root.get(b_key) orelse return error.MissingLoraB;

        const a_obj = entry.value_ptr.object;
        const b_obj = b_val.object;
        const a_shape = a_obj.get("shape").?.array.items;
        const b_shape = b_obj.get("shape").?.array.items;
        if (a_shape.len != 2 or b_shape.len != 2) return error.InvalidLoraShape;
        const rank: usize = @intCast(a_shape[0].integer);
        const cols: usize = @intCast(a_shape[1].integer);
        const rows: usize = @intCast(b_shape[0].integer);
        const b_rank: usize = @intCast(b_shape[1].integer);
        if (rank == 0 or rank != b_rank) return error.InvalidLoraShape;

        const a_offs = a_obj.get("data_offsets").?.array.items;
        const b_offs = b_obj.get("data_offsets").?.array.items;
        const a_raw = payload[@intCast(a_offs[0].integer)..@intCast(a_offs[1].integer)];
        const b_raw = payload[@intCast(b_offs[0].integer)..@intCast(b_offs[1].integer)];
        const a_f32 = try decodeSafetensorsF32(alloc, a_obj.get("dtype").?.string, a_raw, rank * cols);
        const b_f32 = try decodeSafetensorsF32(alloc, b_obj.get("dtype").?.string, b_raw, rows * rank);

        const alpha = cfg_alpha orelse @as(f32, @floatFromInt(rank));
        try list.append(alloc, .{
            .target = target,
            .a = a_f32,
            .b = b_f32,
            .rank = rank,
            .cols = cols,
            .rows = rows,
            .scale = user_scale * (alpha / @as(f32, @floatFromInt(rank))),
        });
        loaded_any = true;
    }
    if (!loaded_any) return error.EmptyLoraAdapter;
}

pub fn loadSpecs(io: Io, backing_alloc: Allocator, specs: []const []const u8) !LoraSet {
    var arena = std.heap.ArenaAllocator.init(backing_alloc);
    errdefer arena.deinit();
    const a = arena.allocator();
    var list: std.ArrayList(LoraMatrix) = .empty;

    for (specs) |spec| {
        const parsed = parseSpec(spec);
        if (std.mem.endsWith(u8, parsed.path, ".gguf")) {
            try loadGgufInto(io, a, parsed.path, parsed.scale, &list);
        } else {
            try loadPeftSafetensorsInto(io, a, parsed.path, parsed.scale, &list);
        }
    }
    return .{
        .arena = arena,
        .matrices = try list.toOwnedSlice(a),
    };
}

pub fn addLoraRow(lm: *const LoraMatrix, row: usize, dst: []f32) void {
    const F32x8 = @Vector(8, f32);
    const cols = lm.cols;
    const b_row = lm.b[row * lm.rank ..][0..lm.rank];
    for (0..lm.rank) |k| {
        const coeff = lm.scale * b_row[k];
        if (coeff == 0.0) continue;
        const a_row = lm.a[k * cols ..][0..cols];
        const vc: F32x8 = @splat(coeff);
        var c: usize = 0;
        while (c + 8 <= cols) : (c += 8) {
            const vd: F32x8 = dst[c..][0..8].*;
            const va: F32x8 = a_row[c..][0..8].*;
            dst[c..][0..8].* = @mulAdd(F32x8, vc, va, vd);
        }
        while (c < cols) : (c += 1) dst[c] += coeff * a_row[c];
    }
}

fn requantRow(codec: gguf.GgmlType, src: []const f32, dst: []u8) !void {
    switch (codec) {
        .q8_xe2 => quant.quantQ8Xe2Row(src, dst),
        .q4_xe2 => quant.quantQ4Xe2Row(src, dst),
        .f32 => @memcpy(dst, std.mem.sliceAsBytes(src)),
        .f16 => {
            for (src, 0..) |v, i| {
                const h: f16 = @floatCast(v);
                std.mem.writeInt(u16, dst[i * 2 ..][0..2], @bitCast(h), .little);
            }
        },
        .bf16 => {
            for (src, 0..) |v, i| {
                const bits: u32 = @bitCast(v);
                const rounded = bits +% 0x7FFF +% ((bits >> 16) & 1);
                std.mem.writeInt(u16, dst[i * 2 ..][0..2], @truncate(rounded >> 16), .little);
            }
        },
        else => return error.UnsupportedLoraTargetCodec,
    }
}

fn applyChunkWorker(
    matches: []const *const LoraMatrix,
    codec: gguf.GgmlType,
    cols: usize,
    rb: usize,
    buf: []u8,
    row_base: usize,
    r0: usize,
    r1: usize,
    err_flag: *std.atomic.Value(u32),
) void {
    var values: [g.residual]f32 = undefined;
    for (r0..r1) |r| {
        const row_slice = buf[r * rb ..][0..rb];
        quant.dequantRowScalar(codec, row_slice, values[0..cols]);
        for (matches) |lm| addLoraRow(lm, row_base + r, values[0..cols]);
        requantRow(codec, values[0..cols], row_slice) catch {
            err_flag.store(1, .release);
            return;
        };
    }
}

/// Applies all matching LoRA matrices in-place to rows `[row_base .. row_base + take_rows)`
/// of a raw tensor buffer in host memory before VRAM upload.
pub fn applyRowRangeToBuffer(
    loras: []const LoraMatrix,
    target_name: []const u8,
    codec: gguf.GgmlType,
    cols: usize,
    total_rows: usize,
    row_base: usize,
    take_rows: usize,
    buf: []u8,
) !usize {
    var matches_buf: [16]*const LoraMatrix = undefined;
    var n_match: usize = 0;
    for (loras) |*lm| {
        if (std.mem.eql(u8, lm.target, target_name)) {
            if (lm.cols != cols or lm.rows != total_rows) return error.InvalidLoraShape;
            if (n_match >= matches_buf.len) return error.TooManyLoras;
            matches_buf[n_match] = lm;
            n_match += 1;
        }
    }
    if (n_match == 0 or take_rows == 0) return 0;
    if (cols > g.residual or row_base + take_rows > total_rows) return error.InvalidLoraShape;

    const rb: usize = @intCast(codec.rowBytes(cols));
    if (buf.len != take_rows * rb) return error.InvalidLoraShape;

    const matches = matches_buf[0..n_match];
    var err_flag = std.atomic.Value(u32).init(0);

    const n_threads: usize = if (take_rows >= 256) blk: {
        const logical = std.Thread.getCpuCount() catch 4;
        const phys = if (logical >= 4) @max(@as(usize, 2), logical / 2) else @max(@as(usize, 1), logical);
        break :blk @min(@as(usize, 8), phys);
    } else 1;

    if (n_threads <= 1) {
        applyChunkWorker(matches, codec, cols, rb, buf, row_base, 0, take_rows, &err_flag);
    } else {
        var threads: [7]std.Thread = undefined;
        var spawned: usize = 0;
        const chunk = (take_rows + n_threads - 1) / n_threads;
        for (1..n_threads) |t| {
            const r0 = t * chunk;
            if (r0 >= take_rows) break;
            const r1 = @min(take_rows, r0 + chunk);
            threads[spawned] = try std.Thread.spawn(.{}, applyChunkWorker, .{ matches, codec, cols, rb, buf, row_base, r0, r1, &err_flag });
            spawned += 1;
        }
        applyChunkWorker(matches, codec, cols, rb, buf, row_base, 0, @min(take_rows, chunk), &err_flag);
        for (threads[0..spawned]) |*th| th.join();
    }
    if (err_flag.load(.acquire) != 0) return error.UnsupportedLoraTargetCodec;
    return n_match;
}

/// Applies all matching LoRA matrices in-place to a raw tensor buffer in host memory
/// before VRAM upload (0 runtime overhead, never touches the .kestrel file on disk).
pub fn applyToBuffer(
    loras: []const LoraMatrix,
    target_name: []const u8,
    codec: gguf.GgmlType,
    cols: usize,
    rows: usize,
    buf: []u8,
) !usize {
    return applyRowRangeToBuffer(loras, target_name, codec, cols, rows, 0, rows, buf);
}

test "parseSpec handles Windows paths with and without scale" {
    const a = parseSpec("C:\\models\\pi-lora.gguf");
    try std.testing.expectEqualStrings("C:\\models\\pi-lora.gguf", a.path);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), a.scale, 1e-6);

    const b = parseSpec("C:\\models\\pi-lora.gguf:0.75");
    try std.testing.expectEqualStrings("C:\\models\\pi-lora.gguf", b.path);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), b.scale, 1e-6);
}

test "block-diagonal split pruning preserves exact scale * (B @ A) and Q8_0_XE2 roundtrip" {
    const alloc = std.testing.allocator;
    // Simulate a 2-block fused tensor (cols=32, rows=4 = 2+2, orig_rank=4, alpha=2 => scale=0.5)
    var a_full: [4 * 32]f32 = @splat(0);
    for (0..4) |k| for (0..32) |c| {
        a_full[k * 32 + c] = @as(f32, @floatFromInt((k + 1) * (c % 7))) * 0.05;
    };
    var b_full: [4 * 4]f32 = @splat(0);
    // Top 2 rows only use rank 0..1; bottom 2 rows only use rank 2..3 (block-diagonal)
    b_full[0 * 4 + 0] = 1.0;
    b_full[0 * 4 + 1] = -0.5;
    b_full[1 * 4 + 0] = 0.25;
    b_full[1 * 4 + 1] = 0.75;
    b_full[2 * 4 + 2] = -1.0;
    b_full[2 * 4 + 3] = 0.5;
    b_full[3 * 4 + 2] = 0.4;
    b_full[3 * 4 + 3] = -0.2;

    var list: std.ArrayList(LoraMatrix) = .empty;
    defer {
        for (list.items) |lm| {
            alloc.free(lm.a);
            alloc.free(lm.b);
        }
        list.deinit(alloc);
    }
    try appendPrunedSubMatrix(alloc, &list, "blk.0.attn_qkv.weight", &a_full, &b_full, 4, 32, 0, 2, 0.5);
    try appendPrunedSubMatrix(alloc, &list, "blk.0.attn_gate.weight", &a_full, &b_full, 4, 32, 2, 2, 0.5);
    try std.testing.expectEqual(@as(usize, 2), list.items.len);
    try std.testing.expectEqual(@as(usize, 2), list.items[0].rank);
    try std.testing.expectEqual(@as(usize, 2), list.items[1].rank);

    // Check Q8_0_XE2 applyToBuffer matches FP32 reference closely
    const rb: usize = @intCast(gguf.GgmlType.q8_xe2.rowBytes(32));
    var q8_buf = try alloc.alloc(u8, 2 * rb);
    defer alloc.free(q8_buf);
    var base_row: [32]f32 = @splat(1.0);
    quant.quantQ8Xe2Row(&base_row, q8_buf[0..rb]);
    quant.quantQ8Xe2Row(&base_row, q8_buf[rb .. 2 * rb]);

    const applied = try applyToBuffer(list.items, "blk.0.attn_qkv.weight", .q8_xe2, 32, 2, q8_buf);
    try std.testing.expectEqual(@as(usize, 1), applied);

    var got: [32]f32 = undefined;
    quant.dequantRowScalar(.q8_xe2, q8_buf[0..rb], &got);
    var ref: [32]f32 = @splat(1.0);
    for (0..4) |k| for (0..32) |c| {
        ref[c] += 0.5 * b_full[0 * 4 + k] * a_full[k * 32 + c];
    };
    for (0..32) |c| {
        try std.testing.expectApproxEqAbs(ref[c], got[c], 0.02);
    }
}
