const std = @import("std");
const gguf = @import("gguf.zig");
const g = @import("geometry.zig");
const quant = @import("quant_cpu.zig");
const iq = @import("iq_grids.zig");
const direct_io = @import("direct_io.zig");
const Io = std.Io;
const alignment = 4096;
const mat_align = 64;
pub const version: u32 = 5;
pub const required_model_name = "Qwen4-35B-A3B-Ora-3.5bpw";
pub const required_ple_type = gguf.GgmlType.iq4_nl;

pub fn validateOraSource(trunk: *const gguf.GgufFile) !void {
    const name = trunk.getStr("general.name") orelse "";
    if (!std.mem.eql(u8, name, required_model_name)) {
        std.debug.print(
            "error: unsupported weights ('{s}').\n" ++
                "kestrel only supports {s} (Ora Computing 3.5bpw). Run `kestrel pull` to download it.\n",
            .{ name, required_model_name },
        );
        return error.UnsupportedModelWeights;
    }
}

pub fn validateOraPack(file: *const gguf.GgufFile) !void {
    const fmt = file.getU32("zeqwen.format") orelse {
        std.debug.print(
            "error: unrecognized or unpacked model file. Run `kestrel pull`, or pack {s} with `kestrel pack`.\n",
            .{required_model_name},
        );
        return error.PackedModelRequired;
    };
    const src = file.getStr("zeqwen.source") orelse "";
    const name = file.getStr("general.name") orelse "";
    if (fmt != version or !std.mem.eql(u8, src, required_model_name) or !std.mem.eql(u8, name, required_model_name)) {
        std.debug.print(
            "error: incompatible .kestrel pack (format=v{d}, source='{s}', name='{s}').\n" ++
                "This build expects v{d} {s}. Run `kestrel pull` or repack from {s}-00001-of-00002.gguf.\n",
            .{ fmt, src, name, version, required_model_name, required_model_name },
        );
        return error.UnsupportedModelWeights;
    }
}

pub const Ple = struct {
    info: gguf.TensorInfo,
    offset: u64,
    multipliers: [g.ple_order]u64,
    offsets: [g.ple_heads]u64,
    vocab: [g.ple_heads]u64,

    pub fn init(trunk: *const gguf.GgufFile, shard: *const gguf.GgufFile) !Ple {
        const info = shard.getTensor("per_layer_token_embd.weight") orelse return error.MissingPle;
        if (info.n_dims != 2 or info.cols() != g.ple_dim or info.rows() != g.ple_rows)
            return error.WrongPleShard;
        if (info.ggml_type != required_ple_type) {
            std.debug.print(
                "error: incompatible PLE shard (type={s}).\n" ++
                    "Expected the Ora 3.5bpw IQ4_NL shard (Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf). Run `kestrel pull` to fetch it.\n",
                .{@tagName(info.ggml_type)},
            );
            return error.WrongPleShard;
        }
        var p: Ple = .{
            .info = info,
            .offset = shard.tensor_data_base + info.data_offset,
            .multipliers = undefined,
            .offsets = undefined,
            .vocab = undefined,
        };
        try trunk.readUIntArray(u64, "qwen4exp.ple.layer_multipliers", &p.multipliers);
        try trunk.readUIntArray(u64, "qwen4exp.ple.head_offsets", &p.offsets);
        try trunk.readUIntArray(u64, "qwen4exp.ple.head_vocab_sizes", &p.vocab);
        for (p.offsets, p.vocab) |start, count| {
            if (start >= info.rows() or count == 0 or count > info.rows() - start) return error.InvalidPleRows;
        }
        if (trunk.getU32("zeqwen.format") != null and trunk.getU32("zeqwen.ple_offset") != @as(u32, @intCast(p.offset)))
            return error.WrongPleShard;
        return p;
    }

    pub fn rows(self: *const Ple, current: u32, history: []const u32) [g.ple_heads]u32 {
        var ids: [g.ple_heads]u32 = undefined;
        var mixed = @as(u64, current) *% self.multipliers[0];
        var cut = false;
        for (1..g.ple_order) |back| {
            const previous = if (back <= history.len) history[history.len - back] else g.ple_eos;
            cut = cut or previous == g.ple_eos;
            mixed ^= @as(u64, if (cut) g.ple_eos else previous) *% self.multipliers[back];
            const base = (back - 1) * g.ple_heads_per_order;
            for (base..base + g.ple_heads_per_order) |h| {
                ids[h] = @intCast(self.offsets[h] + mixed % self.vocab[h]);
            }
        }
        return ids;
    }

    pub fn read(self: *const Ple, shard: *const gguf.GgufFile, token: u32, history: []const u32, dst: *[g.hidden]f32) !void {
        const row_size: usize = @intCast(self.info.ggml_type.rowBytes(g.ple_dim));
        const base = shard.mmap.?.memory[@intCast(self.offset)..];
        for (self.rows(token, history), 0..) |id, h| {
            const off = @as(usize, id) * row_size;
            if (off + row_size > base.len) return error.TruncatedPle;
            quant.dequantRowScalar(self.info.ggml_type, base[off..][0..row_size], dst[h * g.ple_dim ..][0..g.ple_dim]);
        }
    }

    pub fn readCached(self: *const Ple, cache: *direct_io.PleCache, token: u32, history: []const u32, dst: *[g.hidden]f32) !void {
        const ids = self.rows(token, history);
        try cache.prefetchBatch(&ids);
        for (ids, 0..) |id, h| {
            const raw = try cache.readRow(id);
            quant.dequantRowScalar(self.info.ggml_type, raw, dst[h * g.ple_dim ..][0..g.ple_dim]);
        }
    }
};

pub const ExpertLayout = struct {
    codec: [3]gguf.GgmlType,
    offset: [3]usize,
    size: [3]usize,
    stride: usize,

    pub fn init(codec: [3]gguf.GgmlType) ExpertLayout {
        var out: ExpertLayout = .{ .codec = codec, .offset = undefined, .size = undefined, .stride = 0 };
        for (codec, 0..) |t, i| {
            const dims = expertDims(i);
            out.offset[i] = out.stride;
            out.size[i] = @intCast(t.rowBytes(dims[0]) * dims[1]);
            out.stride += std.mem.alignForward(usize, out.size[i], mat_align);
        }
        out.stride = std.mem.alignForward(usize, out.stride, alignment);
        return out;
    }

    pub fn load(file: *const gguf.GgufFile, layer: usize) !ExpertLayout {
        const fmt = file.getU32("zeqwen.format") orelse return error.WrongPackVersion;
        if (layer >= g.layers + g.mtp_layers or fmt != version) return error.WrongPackVersion;
        var codec: [3]gguf.GgmlType = undefined;
        for (&codec, codec_keys) |*c, key| {
            var ids41: [g.layers + g.mtp_layers]u32 = undefined;
            var ids40: [g.layers]u32 = undefined;
            const raw_id: u32 = if (file.readUIntArray(u32, key, &ids41)) |_| ids41[layer] else |_| blk: {
                if (layer >= g.layers) return error.WrongPackVersion;
                try file.readUIntArray(u32, key, &ids40);
                break :blk ids40[layer];
            };
            c.* = @fromBackingInt(@intCast(raw_id));
            if (c.* != .q4_xe2 and c.* != .q8_xe2 and c.* != .iq4_nl and c.* != .iq3_s and c.* != .iq3_xxs and c.* != .iq4_xs and
                c.* != .q4_k and c.* != .q5_k and c.* != .q6_k and c.* != .q8_0)
                return error.InvalidExpertCodec;
        }
        return init(codec);
    }

    pub fn slot(self: ExpertLayout, all: []const u8, id: usize) []const u8 {
        return all[id * self.stride ..][0..self.stride];
    }

    pub fn matrix(self: ExpertLayout, bytes: []const u8, component: usize) []const u8 {
        return bytes[self.offset[component]..][0..self.size[component]];
    }
};

pub fn expertDims(i: usize) [2]usize {
    return if (i == 2) .{ g.feed_forward, g.hidden } else .{ g.hidden, g.feed_forward };
}

const codec_keys = [3][]const u8{ "zeqwen.gate_types", "zeqwen.up_types", "zeqwen.down_types" };
const stems = [3][]const u8{ "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
const MatrixSplit = struct { source: []const u8, first: []const u8, second: []const u8, cols: usize, first_rows: usize, second_rows: usize };
const splits = [_]MatrixSplit{
    .{ .source = "attn_qkv_gate.weight", .first = "attn_qkv.weight", .second = "attn_gate.weight", .cols = g.hidden, .first_rows = g.conv_width, .second_rows = g.value },
    .{ .source = "ssm_beta_alpha.weight", .first = "ssm_beta.weight", .second = "ssm_alpha.weight", .cols = g.hidden, .first_rows = g.gdn_v_heads, .second_rows = g.gdn_v_heads },
    .{ .source = "hc_attn_down_inject.weight", .first = "hc_attn_down.weight", .second = "hc_attn_inject.weight", .cols = g.residual, .first_rows = g.rank, .second_rows = g.streams },
    .{ .source = "hc_ffn_down_inject.weight", .first = "hc_ffn_down.weight", .second = "hc_ffn_inject.weight", .cols = g.residual, .first_rows = g.rank, .second_rows = g.streams },
};
pub const ExpertMode = enum {
    compact,
    q4,
    q8,
    keep,

    pub fn parse(s: []const u8) !ExpertMode {
        if (std.mem.eql(u8, s, "compact") or std.mem.eql(u8, s, "iq3") or std.mem.eql(u8, s, "auto")) return .compact;
        if (std.mem.eql(u8, s, "q4") or std.mem.eql(u8, s, "q4_xe2")) return .q4;
        if (std.mem.eql(u8, s, "q8") or std.mem.eql(u8, s, "q8_xe2")) return .q8;
        if (std.mem.eql(u8, s, "keep") or std.mem.eql(u8, s, "native")) return .keep;
        return error.InvalidExpertMode;
    }

    pub fn label(self: ExpertMode) []const u8 {
        return switch (self) {
            .compact => "compact native IQ3 + Q4_0_XE2 sub-3b (zero bloat)",
            .q4 => "Q4_0_XE2 (MSE-refined)",
            .q8 => "Q8_0_XE2 (high-precision)",
            .keep => "native GGUF codecs (no re-quant)",
        };
    }
};

pub fn targetExpertCodec(mode: ExpertMode, source: gguf.GgmlType, is_mtp: bool) !gguf.GgmlType {
    if (source != .iq1_m and source != .iq1_s and
        source != .iq2_xxs and source != .iq2_xs and source != .iq2_s and
        source != .iq3_s and source != .iq3_xxs and source != .iq4_xs and source != .iq4_nl and
        source != .q4_k and source != .q5_k and source != .q6_k and source != .q8_0 and
        source != .q4_xe2 and source != .q8_xe2 and source != .f16 and source != .bf16)
        return error.InvalidExpertCodec;
    const is_sub3 = source == .iq1_m or source == .iq1_s or
        source == .iq2_xxs or source == .iq2_xs or source == .iq2_s;
    return switch (mode) {
        .compact => if (is_sub3 or (is_mtp and source == .q4_k))
            .q4_xe2
        else if (source == .f16 or source == .bf16)
            .q8_xe2
        else
            source,
        .q4 => .q4_xe2,
        .q8 => .q8_xe2,
        .keep => if (is_sub3)
            return error.InvalidExpertCodec
        else if (source == .f16 or source == .bf16)
            .q8_xe2
        else
            source,
    };
}

const Plan = struct {
    tensors: std.ArrayList(Entry) = .empty,
    codecs: [3][g.layers + g.mtp_layers]u32 = undefined,
    n_layers: usize = g.layers,
    data_bytes: u64 = 0,

    const Entry = struct {
        info: gguf.TensorInfo,
        payload: union(enum) {
            direct: []const u8,
            requant_xe2: struct { data: []const u8, from: gguf.GgmlType, cols: usize, rows: usize },
            requant_q8xe2: struct { data: []const u8, from: gguf.GgmlType, cols: usize, rows: usize },
            columns: struct { data: []const u8, src_row: usize, skip: usize },
            experts: struct { slices: [3][]const u8, source_codec: [3]gguf.GgmlType, layout: ExpertLayout },
        },
    };

    fn add(self: *Plan, alloc: std.mem.Allocator, entry: Entry) !void {
        var e = entry;
        self.data_bytes = std.mem.alignForward(u64, self.data_bytes, alignment);
        e.info.data_offset = self.data_bytes;
        self.data_bytes += e.info.byte_size;
        try self.tensors.append(alloc, e);
    }

    fn from(file: *const gguf.GgufFile, alloc: std.mem.Allocator, expert_mode: ExpertMode) !Plan {
        const has_mtp = file.getTensor("blk.40.nextn.eh_proj.weight") != null and
            file.getTensor("blk.40.ffn_gate_exps.weight") != null;
        var p: Plan = .{ .n_layers = if (has_mtp) g.layers + g.mtp_layers else g.layers };
        for (file.tensor_list.items) |t| {
            if (std.mem.eql(u8, t.name, "per_layer_token_embd.weight")) continue;
            if (!has_mtp and std.mem.startsWith(u8, t.name, "blk.40.")) continue;
            const period = if (std.mem.startsWith(u8, t.name, "blk.")) std.mem.indexOfScalarPos(u8, t.name, 4, '.') else null;
            const suffix = if (period) |dot| t.name[dot + 1 ..] else t.name;
            var expert = false;
            for (stems) |stem| expert = expert or std.mem.eql(u8, suffix, stem);
            if (expert) continue;
            const raw = file.tensorSlice(t);

            if (std.mem.eql(u8, t.name, "blk.40.nextn.eh_proj.weight")) {
                if (t.n_dims != 2 or t.cols() != 2 * g.hidden or t.rows() != g.hidden) return error.InvalidMtpProjection;
                const src_row: usize = @intCast(t.ggml_type.rowBytes(t.cols()));
                if (src_row % 2 != 0 or t.ggml_type.rowBytes(g.hidden) != src_row / 2) return error.InvalidMtpProjection;
                for ([_][]const u8{ "blk.40.nextn.fc_embedding.weight", "blk.40.nextn.fc_hidden.weight" }, 0..) |name, i| {
                    var info = t;
                    info.name = name;
                    info.dims[0] /= 2;
                    info.byte_size /= 2;
                    try p.add(alloc, .{ .info = info, .payload = .{ .columns = .{
                        .data = raw,
                        .src_row = src_row,
                        .skip = i * (src_row / 2),
                    } } });
                }
                continue;
            }
            for (splits) |split| {
                if (period == null or !std.mem.eql(u8, suffix, split.source)) continue;
                if (t.n_dims != 2 or t.cols() != split.cols or t.rows() != split.first_rows + split.second_rows)
                    return error.InvalidFusedTensor;
                const rb = t.ggml_type.rowBytes(t.cols());
                for ([_][]const u8{ split.first, split.second }, [_]usize{ split.first_rows, split.second_rows }, 0..) |name, rows, i| {
                    var info = t;
                    info.name = try std.mem.concat(alloc, u8, &.{ t.name[0 .. period.? + 1], name });
                    info.dims[1] = rows;
                    const first = if (i == 0) 0 else rb * split.first_rows;
                    const part = raw[first..][0 .. rb * rows];
                    if (shouldRequantQ8Xe2(info)) {
                        info.ggml_type = .q8_xe2;
                        info.byte_size = gguf.GgmlType.q8_xe2.rowBytes(info.cols()) * rows;
                        try p.add(alloc, .{ .info = info, .payload = .{ .requant_q8xe2 = .{ .data = part, .from = t.ggml_type, .cols = @intCast(info.cols()), .rows = rows } } });
                    } else if (shouldRequantXe2(info)) {
                        info.ggml_type = .q4_xe2;
                        info.byte_size = gguf.GgmlType.q4_xe2.rowBytes(info.cols()) * rows;
                        try p.add(alloc, .{ .info = info, .payload = .{ .requant_xe2 = .{ .data = part, .from = t.ggml_type, .cols = @intCast(info.cols()), .rows = rows } } });
                    } else {
                        info.byte_size = rb * rows;
                        try p.add(alloc, .{ .info = info, .payload = .{ .direct = part } });
                    }
                }
                break;
            } else {
                if (shouldRequantQ8Xe2(t)) {
                    var info = t;
                    info.ggml_type = .q8_xe2;
                    info.byte_size = gguf.GgmlType.q8_xe2.rowBytes(info.cols()) * info.rows();
                    try p.add(alloc, .{ .info = info, .payload = .{ .requant_q8xe2 = .{ .data = raw, .from = t.ggml_type, .cols = @intCast(info.cols()), .rows = @intCast(info.rows()) } } });
                } else if (shouldRequantXe2(t)) {
                    var info = t;
                    info.ggml_type = .q4_xe2;
                    info.byte_size = gguf.GgmlType.q4_xe2.rowBytes(info.cols()) * info.rows();
                    try p.add(alloc, .{ .info = info, .payload = .{ .requant_xe2 = .{ .data = raw, .from = t.ggml_type, .cols = @intCast(info.cols()), .rows = @intCast(info.rows()) } } });
                } else {
                    try p.add(alloc, .{ .info = t, .payload = .{ .direct = raw } });
                }
            }
        }

        for (0..p.n_layers) |layer| {
            var source: [3]gguf.GgmlType = undefined;
            var target: [3]gguf.GgmlType = undefined;
            var slices: [3][]const u8 = undefined;
            const is_mtp = layer >= g.layers;
            for (stems, 0..) |stem, i| {
                var name: [112]u8 = undefined;
                const t = file.getTensor(try std.fmt.bufPrint(&name, "blk.{d}.{s}", .{ layer, stem })) orelse return error.MissingExperts;
                const shape = expertDims(i);
                if (t.n_dims != 3 or t.cols() != shape[0] or t.rows() != shape[1] or t.experts() != g.experts)
                    return error.InvalidExpertShape;
                source[i] = t.ggml_type;
                target[i] = try targetExpertCodec(expert_mode, source[i], is_mtp);
                p.codecs[i][layer] = @backingInt(target[i]);
                slices[i] = file.tensorSlice(t);
            }
            const layout = ExpertLayout.init(target);
            try p.add(alloc, .{
                .info = .{
                    .name = try std.fmt.allocPrint(alloc, "blk.{d}.expert_slots", .{layer}),
                    .n_dims = 2,
                    .dims = .{ layout.stride, g.experts, 1, 1 },
                    .ggml_type = .i8,
                    .data_offset = 0,
                    .byte_size = layout.stride * g.experts,
                },
                .payload = .{ .experts = .{ .slices = slices, .source_codec = source, .layout = layout } },
            });
        }
        return p;
    }
};

fn writeInt(w: *Io.Writer, comptime T: type, value: T) !void {
    var bytes: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &bytes, value, .little);
    try w.writeAll(&bytes);
}

fn writeStr(w: *Io.Writer, s: []const u8) !void {
    try writeInt(w, u64, s.len);
    try w.writeAll(s);
}

fn keyU32(w: *Io.Writer, key: []const u8, v: u32) !void {
    try writeStr(w, key);
    try writeInt(w, u32, 4);
    try writeInt(w, u32, v);
}

fn keyStr(w: *Io.Writer, key: []const u8, v: []const u8) !void {
    try writeStr(w, key);
    try writeInt(w, u32, 8);
    try writeStr(w, v);
}

fn keyArray(w: *Io.Writer, key: []const u8, v: []const u32) !void {
    try writeStr(w, key);
    try writeInt(w, u32, 9);
    try writeInt(w, u32, 4);
    try writeInt(w, u64, v.len);
    for (v) |item| try writeInt(w, u32, item);
}

fn padding(w: *Io.Writer, size: usize) !void {
    const zeros: [4096]u8 = @splat(0);
    var rem = size;
    while (rem > 0) {
        const n = @min(rem, zeros.len);
        try w.writeAll(zeros[0..n]);
        rem -= n;
    }
}

fn copyMetadata(key: []const u8) bool {
    return !std.mem.startsWith(u8, key, "split.") and !std.mem.eql(u8, key, "general.alignment");
}

fn quantIq4Nl(src: *const [32]f32, dst: *[18]u8) void {
    var peak: f32 = 0.0;
    for (src) |v| if (@abs(v) > @abs(peak)) {
        peak = v;
    };

    var scale = -peak / 127;
    var indices: [32]u8 = undefined;
    for (0..2) |pass| {
        var xy: f32 = 0;
        var xx: f32 = 0;
        for (src, &indices) |v, *index| {
            const q = if (scale == 0) 0 else v / scale;
            var low: usize = 0;
            var high: usize = 15;
            while (low < high) {
                const mid = (low + high) / 2;
                const a: f32 = @floatFromInt(iq.kvaluesIq4nl(mid));
                const b: f32 = @floatFromInt(iq.kvaluesIq4nl(mid + 1));
                if (2 * q > a + b) low = mid + 1 else high = mid;
            }
            index.* = @intCast(low);
            const x: f32 = @floatFromInt(iq.kvaluesIq4nl(low));
            xy += x * v;
            xx += x * x;
        }
        if (pass == 0 and xx != 0) scale = xy / xx;
    }
    std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(scale))), .little);
    for (0..16) |i| dst[i + 2] = indices[i] | (indices[i + 16] << 4);
}

fn shouldRequantXe2(_: gguf.TensorInfo) bool {
    return false;
}

fn shouldRequantQ8Xe2(info: gguf.TensorInfo) bool {
    if (std.mem.eql(u8, info.name, "token_embd.weight")) return false;
    if (info.n_dims != 2 or info.cols() % 256 != 0) return false;
    return info.ggml_type == .q6_k or info.ggml_type == .q5_k or info.ggml_type == .q4_k or info.ggml_type == .q8_0 or info.ggml_type == .iq4_xs or info.ggml_type == .bf16;
}

pub const LoraMatrix = struct {
    target: []const u8,
    a: []f32, // [rank * cols]
    b: []f32, // [rows * rank]
    rank: usize,
    cols: usize,
    rows: usize,
    scale: f32,
};

fn parseLoraSpec(spec: []const u8) struct { path: []const u8, scale: f32 } {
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

fn loadLoraMatrices(io: Io, alloc: std.mem.Allocator, spec: []const u8) ![]LoraMatrix {
    const parsed = parseLoraSpec(spec);
    var lf = try gguf.GgufFile.open(io, alloc, parsed.path);
    defer lf.close();
    const alpha_meta = lf.getF32("adapter.lora.alpha");

    var list: std.ArrayList(LoraMatrix) = .empty;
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
        try list.append(alloc, .{
            .target = try alloc.dupe(u8, base_name),
            .a = a_buf,
            .b = b_buf,
            .rank = rank,
            .cols = cols,
            .rows = rows,
            .scale = parsed.scale * (alpha / @as(f32, @floatFromInt(rank))),
        });
    }
    if (list.items.len == 0) return error.EmptyLoraAdapter;
    return list.items;
}

fn findLora(loras: []const LoraMatrix, name: []const u8) ?*const LoraMatrix {
    for (loras) |*lm| {
        if (std.mem.eql(u8, lm.target, name)) return lm;
    }
    return null;
}

fn addLoraRow(lm: *const LoraMatrix, row: usize, dst: []f32) void {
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

fn writeQ8Xe2Matrix(w: *Io.Writer, src: []const u8, from: gguf.GgmlType, cols: usize, lora: ?*const LoraMatrix) !void {
    const rb: usize = @intCast(from.rowBytes(cols));
    var values: [g.residual]f32 = undefined;
    var out: [g.residual / 32 * 34]u8 = undefined;
    const out_rb = cols / 32 * 34;
    var offset: usize = 0;
    var row: usize = 0;
    while (offset < src.len) : ({
        offset += rb;
        row += 1;
    }) {
        quant.dequantRowScalar(from, src[offset..][0..rb], values[0..cols]);
        if (lora) |lm| addLoraRow(lm, row, values[0..cols]);
        quant.quantQ8Xe2Row(values[0..cols], out[0..out_rb]);
        try w.writeAll(out[0..out_rb]);
    }
}

fn writeXe2Matrix(w: *Io.Writer, src: []const u8, from: gguf.GgmlType, cols: usize) !void {
    const rb: usize = @intCast(from.rowBytes(cols));
    var values: [g.residual]f32 = undefined;
    var out: [g.residual / 32 * 18]u8 = undefined;
    const out_rb = cols / 32 * 18;
    var offset: usize = 0;
    while (offset < src.len) : (offset += rb) {
        quant.dequantRowScalar(from, src[offset..][0..rb], values[0..cols]);
        quant.quantQ4Xe2Row(values[0..cols], out[0..out_rb]);
        try w.writeAll(out[0..out_rb]);
    }
}

fn writeExpertMatrix(w: *Io.Writer, src: []const u8, from: gguf.GgmlType, to: gguf.GgmlType, cols: usize) !void {
    if (from == to) return w.writeAll(src);
    if (to == .q4_xe2) return writeXe2Matrix(w, src, from, cols);
    if (to == .q8_xe2) return writeQ8Xe2Matrix(w, src, from, cols, null);
    const rb: usize = @intCast(from.rowBytes(cols));
    var values: [g.hidden]f32 = undefined;
    var out: [g.hidden / 32 * 18]u8 = undefined;
    var offset: usize = 0;
    while (offset < src.len) : (offset += rb) {
        quant.dequantRowScalar(from, src[offset..][0..rb], values[0..cols]);
        for (0..cols / 32) |b| quantIq4Nl(values[b * 32 ..][0..32], out[b * 18 ..][0..18]);
        try w.writeAll(out[0 .. cols / 32 * 18]);
    }
}

pub fn write(io: Io, alloc: std.mem.Allocator, trunk_path: []const u8, ple_path: []const u8, output_path: []const u8, log: *Io.Writer) !void {
    return writeEx(io, alloc, trunk_path, ple_path, output_path, .compact, null, log);
}

pub fn writeEx(io: Io, alloc: std.mem.Allocator, trunk_path: []const u8, ple_path: []const u8, output_path: []const u8, expert_mode: ExpertMode, lora_spec: ?[]const u8, log: *Io.Writer) !void {
    try quant.requireAvx2();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var trunk = try gguf.GgufFile.open(io, a, trunk_path);
    defer trunk.close();
    try g.validateTrunk(&trunk);
    try validateOraSource(&trunk);

    const loras: []LoraMatrix = if (lora_spec) |ls| try loadLoraMatrices(io, a, ls) else &.{};
    for (loras) |lm| {
        try log.print("Baking LoRA into {s} (rank={d}, shape={d}x{d}, scale={d:.4})\n", .{ lm.target, lm.rank, lm.rows, lm.cols, lm.scale });
    }
    try log.flush();

    var shard = try gguf.GgufFile.open(io, a, ple_path);
    defer shard.close();
    const ple = try Ple.init(&trunk, &shard);
    const plan = try Plan.from(&trunk, a, expert_mode);

    var output = try Io.Dir.cwd().createFileAtomic(io, output_path, .{});
    defer output.deinit(io);
    const buffer = try a.alloc(u8, 1024 * 1024);
    var file_writer = output.file.writer(io, buffer);
    const w = &file_writer.interface;
    var metadata_count: u64 = 7;
    for (trunk.metadata) |entry| {
        if (copyMetadata(entry.key)) metadata_count += 1;
    }
    try w.writeAll("GGUF");
    try writeInt(w, u32, 3);
    try writeInt(w, u64, plan.tensors.items.len);
    try writeInt(w, u64, metadata_count);
    for (trunk.metadata) |entry| {
        if (copyMetadata(entry.key)) try w.writeAll(entry.encoded);
    }
    try keyU32(w, "general.alignment", alignment);
    try keyU32(w, "zeqwen.format", version);
    try keyStr(w, "zeqwen.source", required_model_name);
    try keyU32(w, "zeqwen.ple_offset", @intCast(ple.offset));
    for (codec_keys, plan.codecs) |key, codes| try keyArray(w, key, codes[0..plan.n_layers]);
    for (plan.tensors.items) |entry| {
        const t = entry.info;
        try writeStr(w, t.name);
        try writeInt(w, u32, t.n_dims);
        for (t.dims[0..t.n_dims]) |dim| try writeInt(w, u64, dim);
        try writeInt(w, u32, @backingInt(t.ggml_type));
        try writeInt(w, u64, t.data_offset);
    }
    const header = file_writer.pos + w.end;
    try padding(w, @intCast(std.mem.alignForward(u64, header, alignment) - header));
    var end: u64 = 0;
    var layer: usize = 0;
    for (plan.tensors.items) |entry| {
        const t = entry.info;
        try padding(w, @intCast(t.data_offset - end));
        switch (entry.payload) {
            .direct => |bytes| try w.writeAll(bytes),
            .requant_xe2 => |rq| try writeXe2Matrix(w, rq.data, rq.from, rq.cols),
            .requant_q8xe2 => |rq| try writeQ8Xe2Matrix(w, rq.data, rq.from, rq.cols, findLora(loras, t.name)),
            .columns => |part| {
                for (0..t.rows()) |row| try w.writeAll(part.data[row * part.src_row + part.skip ..][0 .. part.src_row / 2]);
            },
            .experts => |expert| {
                for (0..g.experts) |id| {
                    var written_slot: usize = 0;
                    for (expert.slices, expert.source_codec, expert.layout.codec, expert.layout.size, 0..) |all, from, to, size, i| {
                        const src_size = all.len / g.experts;
                        try writeExpertMatrix(w, all[id * src_size ..][0..src_size], from, to, expertDims(i)[0]);
                        const padded = std.mem.alignForward(usize, size, mat_align);
                        try padding(w, padded - size);
                        written_slot += padded;
                    }
                    try padding(w, expert.layout.stride - written_slot);
                }
                layer += 1;
                if (layer % 5 == 0 or layer == plan.n_layers) {
                    try log.print("Packed expert slots for {d}/{d} blocks (Q8_0_XE2 dense + 4K-aligned {s})\n", .{ layer, plan.n_layers, expert_mode.label() });
                    try log.flush();
                }
            },
        }
        end = t.data_offset + t.byte_size;
    }
    try w.flush();
    try output.file.sync(io);
    try output.link(io);
    try log.print("Wrote {s} ({d} bytes of tensors and alignment)\n", .{ output_path, end });
}

/// Fast in-place LoRA baker: reads un-requantized base matrix from `trunk_path`,
/// merges `scale * (B @ A)` in FP32, re-quantizes to Q8_0_XE2, and overwrites the
/// matching tensor inside an existing packed `.kestrel` file (bit-identical to full `pack --lora`).
pub fn applyLora(io: Io, alloc: std.mem.Allocator, trunk_path: []const u8, packed_path: []const u8, lora_spec: []const u8, log: *Io.Writer) !void {
    try quant.requireAvx2();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    var trunk = try gguf.GgufFile.open(io, a, trunk_path);
    defer trunk.close();
    try g.validateTrunk(&trunk);
    try validateOraSource(&trunk);

    var pkg = try gguf.GgufFile.openHeaderOnly(io, a, packed_path);
    defer pkg.close();
    try validateOraPack(&pkg);

    const loras = try loadLoraMatrices(io, a, lora_spec);

    var out_file = try Io.Dir.cwd().openFile(io, packed_path, .{ .mode = .read_write });
    defer out_file.close(io);

    for (loras) |*lm| {
        const src_t = trunk.getTensor(lm.target) orelse return error.MissingLoraTarget;
        const dst_t = pkg.getTensor(lm.target) orelse return error.MissingLoraTarget;
        if (src_t.n_dims != 2 or dst_t.n_dims != 2 or
            src_t.cols() != lm.cols or src_t.rows() != lm.rows or
            dst_t.cols() != lm.cols or dst_t.rows() != lm.rows or
            dst_t.ggml_type != .q8_xe2)
            return error.InvalidLoraShape;

        const src_raw = trunk.tensorSlice(src_t);
        const src_rb: usize = @intCast(src_t.ggml_type.rowBytes(lm.cols));
        const out_rb: usize = @intCast(gguf.GgmlType.q8_xe2.rowBytes(lm.cols));
        const dst_base_off = pkg.tensorFileOffset(dst_t);

        const chunk_rows: usize = 2048;
        const buf = try a.alloc(u8, chunk_rows * out_rb);
        var values: [g.residual]f32 = undefined;
        var orig_row: [g.residual]f32 = undefined;
        var max_delta: f32 = 0.0;
        var sq_sum: f64 = 0.0;

        var row: usize = 0;
        while (row < lm.rows) {
            const take = @min(chunk_rows, lm.rows - row);
            for (0..take) |i| {
                const r = row + i;
                quant.dequantRowScalar(src_t.ggml_type, src_raw[r * src_rb ..][0..src_rb], values[0..lm.cols]);
                @memcpy(orig_row[0..lm.cols], values[0..lm.cols]);
                addLoraRow(lm, r, values[0..lm.cols]);
                for (0..lm.cols) |c| {
                    const d = values[c] - orig_row[c];
                    const ad = @abs(d);
                    if (ad > max_delta) max_delta = ad;
                    sq_sum += @as(f64, d) * @as(f64, d);
                }
                quant.quantQ8Xe2Row(values[0..lm.cols], buf[i * out_rb ..][0..out_rb]);
            }
            try out_file.writePositionalAll(io, buf[0 .. take * out_rb], dst_base_off + @as(u64, row) * out_rb);
            row += take;
        }
        const rms = @sqrt(sq_sum / @as(f64, @floatFromInt(lm.rows * lm.cols)));
        try log.print("Merged LoRA into {s} (rank={d}, {d}x{d}, scale={d:.4} | max_dW={d:.5}, rms_dW={d:.6})\n", .{
            lm.target, lm.rank, lm.rows, lm.cols, lm.scale, max_delta, rms,
        });
        try log.flush();
    }
    try out_file.sync(io);
}

pub fn inspect(io: Io, alloc: std.mem.Allocator, trunk_path: []const u8, ple_path: []const u8, out: *Io.Writer) !void {
    var trunk = try gguf.GgufFile.open(io, alloc, trunk_path);
    defer trunk.close();
    try g.validateTrunk(&trunk);
    var shard = try gguf.GgufFile.open(io, alloc, ple_path);
    defer shard.close();
    const ple = try Ple.init(&trunk, &shard);
    const is_packed = trunk.getU32("zeqwen.format") != null;
    var dense: u64 = 0;
    var experts: u64 = 0;
    var hist: [128]u32 = @splat(0);
    for (trunk.tensor_list.items) |t| {
        const id = @backingInt(t.ggml_type);
        if (id >= hist.len) return error.UnsupportedQuantType;
        hist[id] += 1;
        if ((t.n_dims == 3 and t.experts() == g.experts) or std.mem.endsWith(u8, t.name, ".expert_slots")) {
            experts += t.byte_size;
        } else dense += t.byte_size;
    }
    if (is_packed) for (0..g.layers) |layer| {
        const layout = try ExpertLayout.load(&trunk, layer);
        var name: [64]u8 = undefined;
        const t = trunk.getTensor(try std.fmt.bufPrint(&name, "blk.{d}.expert_slots", .{layer})) orelse return error.MissingExperts;
        if (t.ggml_type != .i8 or t.n_dims != 2 or t.cols() != layout.stride or t.rows() != g.experts) return error.InvalidExpertShape;
    };
    try out.print("q4_lite {s}, {d} tensors: {d} dense bytes, {d} expert bytes\n", .{
        if (is_packed) "Ora-3.5bpw pack" else "Ora-3.5bpw trunk", trunk.tensor_list.items.len, dense, experts,
    });
    for (hist, 0..) |n, t| {
        if (n != 0) try out.print("  {s}: {d}\n", .{ @tagName(@as(gguf.GgmlType, @fromBackingInt(@intCast(t)))), n });
    }
    try out.print("PLE: {d} rows x {d}, {s}, offset {d}, {d} bytes\n", .{
        ple.info.rows(), ple.info.cols(), @tagName(ple.info.ggml_type), ple.offset, ple.info.byte_size,
    });
}

test "packed slots keep each matrix aligned and preserve codec strides" {
    const layout = ExpertLayout.init(.{ .iq3_xxs, .iq4_xs, .iq3_s });
    try std.testing.expectEqual(@as(usize, 401408), layout.size[0]);
    try std.testing.expectEqual(@as(usize, 557056), layout.size[1]);
    try std.testing.expectEqual(@as(usize, 450560), layout.size[2]);
    for (layout.offset) |offset| try std.testing.expectEqual(@as(usize, 0), offset % 64);
    try std.testing.expectEqual(@as(usize, 0), layout.stride % 64);
}

test "addLoraRow computes scale * (B @ A) accurately across SIMD and scalar paths" {
    var a = [_]f32{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        2, 0, 2, 0, 2, 0, 2, 0, 2, 0,  2,  0,  2,  0,  2,  0,
    };
    var b = [_]f32{ 0.5, -1.0, 2.0, 3.0 };
    const lm: LoraMatrix = .{
        .target = "output.weight",
        .a = &a,
        .b = &b,
        .rank = 2,
        .cols = 16,
        .rows = 2,
        .scale = 0.5,
    };
    var row0: [16]f32 = @splat(10.0);
    addLoraRow(&lm, 0, &row0);
    for (0..16) |c| {
        const want = 10.0 + 0.5 * (0.5 * a[c] - 1.0 * a[16 + c]);
        try std.testing.expectApproxEqAbs(want, row0[c], 1e-6);
    }
    var row1: [16]f32 = @splat(-1.0);
    addLoraRow(&lm, 1, &row1);
    for (0..16) |c| {
        const want = -1.0 + 0.5 * (2.0 * a[c] + 3.0 * a[16 + c]);
        try std.testing.expectApproxEqAbs(want, row1[c], 1e-6);
    }
}

test "PLE fills missing predecessors with the hash EOS and resets at EOS" {
    const p: Ple = .{
        .info = undefined,
        .offset = 192,
        .multipliers = .{ 7, 11, 13 },
        .offsets = @splat(1000),
        .vocab = @splat(1009),
    };
    const a = p.rows(23, &.{});
    const b = p.rows(23, &.{ 99, g.ple_eos });
    const c = p.rows(23, &.{ 99, 45 });
    try std.testing.expectEqualSlices(u32, &a, &b);
    try std.testing.expectEqual(1000 + ((23 * 7) ^ (45 * 11)) % 1009, c[0]);
    try std.testing.expectEqual(1000 + ((23 * 7) ^ (45 * 11) ^ (99 * 13)) % 1009, c[g.ple_heads_per_order]);
}

test "ExpertMode.compact preserves IQ3 and promotes sub-3-bit and MTP Q4_K" {
    try std.testing.expectEqual(ExpertMode.compact, try ExpertMode.parse("compact"));
    try std.testing.expectEqual(ExpertMode.compact, try ExpertMode.parse("iq3"));
    try std.testing.expectEqual(gguf.GgmlType.iq3_s, try targetExpertCodec(.compact, .iq3_s, false));
    try std.testing.expectEqual(gguf.GgmlType.iq3_xxs, try targetExpertCodec(.compact, .iq3_xxs, false));
    try std.testing.expectEqual(gguf.GgmlType.q4_xe2, try targetExpertCodec(.compact, .iq2_s, false));
    try std.testing.expectEqual(gguf.GgmlType.q4_xe2, try targetExpertCodec(.compact, .iq1_m, false));
    try std.testing.expectEqual(gguf.GgmlType.q4_xe2, try targetExpertCodec(.compact, .q4_k, true));
    try std.testing.expectEqual(gguf.GgmlType.q4_k, try targetExpertCodec(.compact, .q4_k, false));
    try std.testing.expectEqual(gguf.GgmlType.q8_xe2, try targetExpertCodec(.compact, .bf16, false));
    try std.testing.expectError(error.InvalidExpertCodec, targetExpertCodec(.keep, .iq2_s, false));
}
