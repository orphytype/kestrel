const std = @import("std");
const g = @import("geometry.zig");
const Engine = @import("engine.zig").Engine;
const generate = @import("generate.zig");
const ui = @import("ui.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const version = "v0.4.0";
pub const default_prompt_tokens: usize = 32768;
pub const default_decode_tokens: usize = 4096;
pub const full_presets = [_]usize{ 16384, 32768, 65536, 131072 };

pub const Preset = enum {
    p16k,
    p32k,
    p64k,
    p128k,
    full,

    pub fn parse(s: []const u8) !Preset {
        if (std.ascii.eqlIgnoreCase(s, "16k") or std.mem.eql(u8, s, "16384")) return .p16k;
        if (std.ascii.eqlIgnoreCase(s, "32k") or std.mem.eql(u8, s, "32768")) return .p32k;
        if (std.ascii.eqlIgnoreCase(s, "64k") or std.mem.eql(u8, s, "65536")) return .p64k;
        if (std.ascii.eqlIgnoreCase(s, "128k") or std.mem.eql(u8, s, "131072")) return .p128k;
        if (std.ascii.eqlIgnoreCase(s, "full") or std.ascii.eqlIgnoreCase(s, "all")) return .full;
        return error.InvalidBenchPreset;
    }

    pub fn promptTokens(self: Preset) usize {
        return switch (self) {
            .p16k => 16384,
            .p32k => 32768,
            .p64k => 65536,
            .p128k => 131072,
            .full => default_prompt_tokens,
        };
    }
};

const MEMORYSTATUSEX = extern struct {
    dwLength: u32 = @sizeOf(MEMORYSTATUSEX),
    dwMemoryLoad: u32 = 0,
    ullTotalPhys: u64 = 0,
    ullAvailPhys: u64 = 0,
    ullTotalPageFile: u64 = 0,
    ullAvailPageFile: u64 = 0,
    ullTotalVirtual: u64 = 0,
    ullAvailVirtual: u64 = 0,
    ullAvailExtendedVirtual: u64 = 0,
};

extern "kernel32" fn GlobalMemoryStatusEx(*MEMORYSTATUSEX) callconv(.winapi) i32;
extern "kernel32" fn GetSystemFirmwareTable(u32, u32, ?[*]u8, u32) callconv(.winapi) u32;

fn totalRamGb() u64 {
    var ms: MEMORYSTATUSEX = .{};
    if (GlobalMemoryStatusEx(&ms) == 0) return 0;
    return (ms.ullTotalPhys + (512 * 1024 * 1024)) / (1024 * 1024 * 1024);
}

fn detectRamSpec(alloc: Allocator, buf: *[48]u8) []const u8 {
    const gb = totalRamGb();
    const rsmb: u32 = 0x52534D42;
    const need = GetSystemFirmwareTable(rsmb, 0, null, 0);
    if (need > 8 and need < 1024 * 1024) {
        if (alloc.alloc(u8, need)) |raw| {
            defer alloc.free(raw);
            if (GetSystemFirmwareTable(rsmb, 0, raw.ptr, need) == need) {
                var mem_type: []const u8 = "";
                var speed_mts: u16 = 0;
                var off: usize = 8;
                while (off + 4 <= raw.len) {
                    const stype = raw[off];
                    const slen = raw[off + 1];
                    if (slen < 4 or off + slen > raw.len) break;
                    if (stype == 17 and slen >= 0x17) {
                        const sz = std.mem.readInt(u16, raw[off + 0x0C ..][0..2], .little);
                        if (sz != 0 and sz != 0xFFFF) {
                            const mt = raw[off + 0x12];
                            const tname: []const u8 = switch (mt) {
                                0x18 => "DDR3",
                                0x1A => "DDR4",
                                0x1E => "LPDDR4",
                                0x22 => "DDR5",
                                0x23 => "LPDDR5",
                                else => "",
                            };
                            if (tname.len > 0) mem_type = tname;
                            const cfg_spd = if (slen >= 0x22) std.mem.readInt(u16, raw[off + 0x20 ..][0..2], .little) else 0;
                            const nom_spd = std.mem.readInt(u16, raw[off + 0x15 ..][0..2], .little);
                            const spd = if (cfg_spd > 0 and cfg_spd != 0xFFFF) cfg_spd else if (nom_spd > 0 and nom_spd != 0xFFFF) nom_spd else 0;
                            if (spd > speed_mts) speed_mts = spd;
                        }
                    }
                    var p = off + slen;
                    while (p + 1 < raw.len and !(raw[p] == 0 and raw[p + 1] == 0)) : (p += 1) {}
                    off = p + 2;
                }
                if (mem_type.len > 0 and speed_mts > 0) {
                    return std.fmt.bufPrint(buf, "{d} GB {s}-{d}", .{ gb, mem_type, speed_mts }) catch "";
                } else if (mem_type.len > 0) {
                    return std.fmt.bufPrint(buf, "{d} GB {s}", .{ gb, mem_type }) catch "";
                }
            }
        } else |_| {}
    }
    return std.fmt.bufPrint(buf, "{d} GB", .{gb}) catch "0 GB";
}

fn cpuBrand(buf: *[48]u8) []const u8 {
    @memset(buf, 0);
    const leaves = [_]u32{ 0x80000002, 0x80000003, 0x80000004 };
    for (leaves, 0..) |leaf, idx| {
        var eax: u32 = undefined;
        var ebx: u32 = undefined;
        var ecx: u32 = undefined;
        var edx: u32 = undefined;
        asm volatile ("cpuid"
            : [eax] "={eax}" (eax),
              [ebx] "={ebx}" (ebx),
              [ecx] "={ecx}" (ecx),
              [edx] "={edx}" (edx),
            : [leaf] "{eax}" (leaf),
              [sub] "{ecx}" (@as(u32, 0)),
        );
        const base = idx * 16;
        @memcpy(buf[base + 0 ..][0..4], std.mem.asBytes(&eax));
        @memcpy(buf[base + 4 ..][0..4], std.mem.asBytes(&ebx));
        @memcpy(buf[base + 8 ..][0..4], std.mem.asBytes(&ecx));
        @memcpy(buf[base + 12 ..][0..4], std.mem.asBytes(&edx));
    }
    const raw = std.mem.sliceTo(buf, 0);
    return std.mem.trim(u8, raw, " \t\r\n");
}

fn buildPromptTokens(alloc: Allocator, engine: *const Engine, target_tokens: usize) ![]u32 {
    const seed_text =
        "The design of modern mixture-of-experts transformers balances memory bandwidth, " ++
        "routing sparsity, and long-context state compression across hybrid recurrent and " ++
        "attention layers. When serving a 35B parameter model on a 12 GB discrete GPU, " ++
        "keeping hot experts resident in VRAM while streaming cold misses from system RAM " ++
        "avoids NVMe thrashing and maintains steady token generation throughput.\n";
    const suffix_text =
        "\n\nNow write a comprehensive, detailed, multi-section technical deep-dive (at least 800 words) " ++
        "explaining how PCIe DMA overlap, associative L1/L2 expert caches, hybrid recurrent-attention layers, " ++
        "and 4-bit SealKV quantization interact during long-context MoE inference:\n";
    const chunk = try engine.tokenizer.encode(alloc, seed_text, false);
    defer alloc.free(chunk);
    const suffix = try engine.tokenizer.encode(alloc, suffix_text, false);
    defer alloc.free(suffix);

    const out = try alloc.alloc(u32, target_tokens);
    const body_len = target_tokens -| suffix.len;
    var pos: usize = 0;
    while (pos < body_len) {
        const take = @min(chunk.len, body_len - pos);
        @memcpy(out[pos .. pos + take], chunk[0..take]);
        pos += take;
    }
    const suf_take = @min(suffix.len, target_tokens - pos);
    @memcpy(out[pos .. pos + suf_take], suffix[0..suf_take]);
    return out;
}

fn saveBenchmarkRow(io: Io, alloc: Allocator, row: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    const existing = cwd.readFileAlloc(io, "BENCHMARKS.md", alloc, .limited(1024 * 1024)) catch null;
    defer if (existing) |e| alloc.free(e);

    if (existing) |text| {
        const sep = "| :--- |";
        if (std.mem.indexOf(u8, text, sep)) |sep_pos| {
            var insert_at = sep_pos;
            while (insert_at < text.len and text[insert_at] != '\n') insert_at += 1;
            if (insert_at < text.len) insert_at += 1;
            while (insert_at < text.len and text[insert_at] == '|') {
                while (insert_at < text.len and text[insert_at] != '\n') insert_at += 1;
                if (insert_at < text.len) insert_at += 1;
            }
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(alloc);
            try buf.appendSlice(alloc, text[0..insert_at]);
            try buf.appendSlice(alloc, row);
            try buf.append(alloc, '\n');
            try buf.appendSlice(alloc, text[insert_at..]);
            try cwd.writeFile(io, .{ .sub_path = "BENCHMARKS.md", .data = buf.items });
            return;
        }
    }

    const fresh = try std.fmt.allocPrint(
        alloc,
        "# Benchmarks\n\n" ++
            "| GPU | CPU | RAM | In-Memory | Prefill | Decode | L1 VRAM Hit | Version |\n" ++
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |\n" ++
            "{s}\n",
        .{row},
    );
    defer alloc.free(fresh);
    try cwd.writeFile(io, .{ .sub_path = "BENCHMARKS.md", .data = fresh });
}

fn formatPromptLabel(buf: *[32]u8, prompt_tokens: usize, gen_tokens: usize) []const u8 {
    if (prompt_tokens >= 1024 and (prompt_tokens % 1024) == 0) {
        return std.fmt.bufPrint(buf, "{d}K+{d}", .{ prompt_tokens / 1024, gen_tokens }) catch "";
    }
    return std.fmt.bufPrint(buf, "{d}+{d}", .{ prompt_tokens, gen_tokens }) catch "";
}

fn benchSampleConfig(engine: *const Engine) generate.SampleConfig {
    var cfg: generate.SampleConfig = .{ .ignore_eos = true };
    if (engine.sampling.temp) |v| {
        cfg.temperature = v;
        if (v <= 0.0 and engine.sampling.think_temp == null) cfg.think_temperature = null;
    }
    if (engine.sampling.think_temp) |v| cfg.think_temperature = if (v < 0.0) null else v;
    if (engine.sampling.top_p) |v| cfg.top_p = v;
    if (engine.sampling.top_k) |v| cfg.top_k = v;
    if (engine.sampling.min_p) |v| cfg.min_p = v;
    if (engine.sampling.presence_penalty) |v| cfg.presence_penalty = v;
    if (engine.sampling.think_budget > 0) cfg.think_budget = engine.sampling.think_budget;
    if (engine.sampling.cjk_guard) |cg| cfg.cjk_guard = cg;
    return cfg;
}

pub fn run(io: Io, engine: *Engine, alloc: Allocator, prompt_tokens: usize, gen_tokens: usize, out: *std.Io.Writer) !void {
    const tiers = [_]usize{prompt_tokens};
    return runTiers(io, engine, alloc, &tiers, gen_tokens, out);
}

pub fn runFull(io: Io, engine: *Engine, alloc: Allocator, gen_tokens: usize, out: *std.Io.Writer) !void {
    return runTiers(io, engine, alloc, &full_presets, gen_tokens, out);
}

pub fn runTiers(io: Io, engine: *Engine, alloc: Allocator, prompt_tiers: []const usize, gen_tokens: usize, out: *std.Io.Writer) !void {
    try engine.preloadExperts();

    const gpu_name = std.mem.sliceTo(&engine.device.driver.props.name, 0);
    const vram_gb = (engine.device.driver.vram_total_bytes + (512 * 1024 * 1024)) / (1024 * 1024 * 1024);
    var cpu_buf: [48]u8 = undefined;
    const cpu_name = cpuBrand(&cpu_buf);
    var ram_buf: [48]u8 = undefined;
    const ram_spec = detectRamSpec(alloc, &ram_buf);

    const total_experts: usize = g.layers * g.experts;
    const l1_slots = engine.expert_slots;
    const l2_slots = if (engine.l2_ready) engine.l2_cache.capacity else 0;
    const in_mem_slots = @min(total_experts, l1_slots + l2_slots);
    const in_mem_pct = 100.0 * @as(f64, @floatFromInt(in_mem_slots)) / @as(f64, @floatFromInt(total_experts));

    var gen_b: [32]u8 = undefined;
    try out.print(
        "\n{s}Benchmark{s}  {s}·{s}  {s}{s}{s}  {s}·{s}  {s}{s}{s}  {s}·{s}  decode {s}{s}{s} tok{s}\n\n",
        .{
            ui.a(ui.bcyn), ui.a(ui.rst),
            ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), cpu_name, ui.a(ui.rst),
            ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), ram_spec, ui.a(ui.rst),
            ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), ui.fmtNum(&gen_b, gen_tokens), ui.a(ui.rst),
            if (prompt_tiers.len > 1) "  (16K / 32K / 64K / 128K)" else "",
        },
    );
    try out.flush();

    const sample_cfg = benchSampleConfig(engine);
    var saved_any = false;
    var rows: std.ArrayList([]u8) = .empty;
    defer {
        for (rows.items) |r| alloc.free(r);
        rows.deinit(alloc);
    }

    for (prompt_tiers, 0..) |prompt_tokens, tier_idx| {
        if (prompt_tokens + gen_tokens > engine.context) {
            try out.print("[bench] skipping {d} prompt + {d} decode (exceeds context window {d}; pass --ctx {d})\n\n", .{
                prompt_tokens, gen_tokens, engine.context, prompt_tokens + gen_tokens,
            });
            try out.flush();
            continue;
        }
        if (tier_idx > 0) try engine.reset();

        var lbl_buf: [32]u8 = undefined;
        const test_label = formatPromptLabel(&lbl_buf, prompt_tokens, gen_tokens);

        const input_main = try buildPromptTokens(alloc, engine, prompt_tokens);
        defer alloc.free(input_main);

        var p_b: [32]u8 = undefined;
        var d_b: [32]u8 = undefined;
        try out.print("{s}▸{s} {s}{s}{s}  {s}({s} prefill + {s} decode){s}\n", .{
            ui.a(ui.bcyn), ui.a(ui.rst), ui.a(ui.bld), test_label, ui.a(ui.rst),
            ui.a(ui.gry), ui.fmtNum(&p_b, prompt_tokens), ui.fmtNum(&d_b, gen_tokens), ui.a(ui.rst),
        });
        try out.flush();
        const BenchProg = struct {
            io: Io,
            engine: *Engine,
            limit: usize,
            count: usize = 0,
            start_ts: Io.Timestamp,
            base_hits: usize,
            base_misses: usize,
            fn onPiece(ctx: *anyopaque, piece: []const u8) anyerror!void {
                if (piece.len == 0) return;
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.count += 1;
                if (self.count == 1) self.start_ts = Io.Clock.awake.now(self.io);
                if (self.count == 1 or (self.count & 15) == 0 or self.count == self.limit) {
                    const dt = generate.seconds(self.io, self.start_ts);
                    const st = self.engine.stats();
                    const dh = st.hits - self.base_hits;
                    const dm = st.misses - self.base_misses;
                    const hr = if (dh + dm > 0) @as(f64, @floatFromInt(dh)) * 100.0 / @as(f64, @floatFromInt(dh + dm)) else 0.0;
                    const tps = if (dt > 0) @as(f64, @floatFromInt(self.count)) / dt else 0.0;
                    ui.updateDecode(self.count, self.limit, tps, hr, dt, false, false);
                }
            }
        };
        const st0 = engine.stats();
        var bprog: BenchProg = .{
            .io = io,
            .engine = engine,
            .limit = gen_tokens,
            .start_ts = Io.Clock.awake.now(io),
            .base_hits = st0.hits,
            .base_misses = st0.misses,
        };
        const res = try generate.runEx(io, engine, alloc, input_main, gen_tokens, sample_cfg, .{
            .ctx = &bprog,
            .on_piece = BenchProg.onPiece,
        });
        ui.clearLine();
        defer res.deinit(alloc);
        if (engine.profile_detail) {
            engine.printDecodeProfile();
            engine.printDecodeGpuDiag(input_main[input_main.len - 1]) catch {};
        }
        const prefill_tps = @as(f64, @floatFromInt(res.input_tokens)) / res.prefill_secs;
        const decode_tps = @as(f64, @floatFromInt(res.generated -| 1)) / res.decode_secs;
        const l1_hit_pct = 100.0 * res.cache_hit_rate;

        const mtp_tag: []const u8 = if (engine.mtp != null) ", --mtp" else "";
        const row = try std.fmt.allocPrint(
            alloc,
            "| {s} ({d} GB) | {s} | {s} | {d:.1}% | {d:.1} tok/s | {d:.1} tok/s | {d:.1}% | {s} ({s}, {s}{s}) |",
            .{ gpu_name, vram_gb, cpu_name, ram_spec, in_mem_pct, prefill_tps, decode_tps, l1_hit_pct, version, engine.kv_mode.name(), test_label, mtp_tag },
        );
        errdefer alloc.free(row);
        try rows.append(alloc, row);

        const saved = blk: {
            saveBenchmarkRow(io, alloc, row) catch break :blk false;
            break :blk true;
        };
        saved_any = saved_any or saved;

        var hit_bar: [256]u8 = undefined;
        const h_bar = ui.renderBar(&hit_bar, 12, l1_hit_pct / 100.0, if (l1_hit_pct >= 70.0) ui.bgrn else ui.bylw, "█", "░");
        var pr_b: [32]u8 = undefined;
        var gn_b: [32]u8 = undefined;
        var al_buf: [32]u8 = undefined;
        const al_str = if (res.spec_al > 0.0) (std.fmt.bufPrint(&al_buf, " · AL {d:.2}", .{res.spec_al}) catch "") else "";
        try out.print(
            "  {s}✓{s} {s}Prefill{s} ({s} tok)  {s}{d:.1} tok/s{s} {s}({d:.2}s){s}\n",
            .{ ui.a(ui.bcyn), ui.a(ui.rst), ui.a(ui.gry), ui.a(ui.rst), ui.fmtNum(&pr_b, res.input_tokens), ui.a(ui.bcyn), prefill_tps, ui.a(ui.rst), ui.a(ui.gry), res.prefill_secs, ui.a(ui.rst) },
        );
        try out.print(
            "  {s}✓{s} {s}Decode {s} ({s} tok)  {s}{d:.1} tok/s{s}{s}{s}{s}  {s}·{s} L1 {s} {d:.1}%\n\n",
            .{ ui.a(ui.bgrn), ui.a(ui.rst), ui.a(ui.gry), ui.a(ui.rst), ui.fmtNum(&gn_b, res.generated), ui.a(ui.bgrn), decode_tps, ui.a(ui.rst), ui.a(ui.bmag), al_str, ui.a(ui.rst), ui.a(ui.gry), ui.a(ui.rst), h_bar, l1_hit_pct },
        );
        try out.flush();
    }

    if (rows.items.len == 0) return;

    if (saved_any) {
        try out.print("{s}✓{s} Saved to {s}BENCHMARKS.md{s}\n\n", .{
            ui.a(ui.bgrn), ui.a(ui.rst), ui.a(ui.wht), ui.a(ui.rst),
        });
    }

    var ctx_b: [32]u8 = undefined;
    var l1_b: [32]u8 = undefined;
    var l2_b: [32]u8 = undefined;
    const mtp_state: []const u8 = if (engine.mtp != null) "on" else "off";

    try out.print("{s}Share your benchmark on GitHub{s}\n", .{ ui.a(ui.bcyn), ui.a(ui.rst) });
    try out.print("  {s}1.{s} Open  {s}https://github.com/orphytype/kestrel/issues/new?template=benchmark.yml{s}\n", .{
        ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), ui.a(ui.rst),
    });
    try out.print("  {s}2.{s} Copy {s}Issue Title{s} below {s}->{s} paste into {s}Title{s}\n", .{
        ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), ui.a(ui.rst), ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), ui.a(ui.rst),
    });
    try out.print("  {s}3.{s} Copy {s}Issue Body{s} below  {s}->{s} paste into {s}Description{s}, then click {s}Create{s}\n\n", .{
        ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), ui.a(ui.rst), ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), ui.a(ui.rst), ui.a(ui.wht), ui.a(ui.rst),
    });

    try out.print("{s}── Issue Title ───────────────────────────────────────────{s}\n", .{ ui.a(ui.cyn), ui.a(ui.rst) });
    try out.print("[Benchmark] {s} ({d} GB) + {s} + {s}\n\n", .{ gpu_name, vram_gb, cpu_name, ram_spec });

    try out.print("{s}── Issue Body ────────────────────────────────────────────{s}\n", .{ ui.a(ui.cyn), ui.a(ui.rst) });
    try out.writeAll("### System\n");
    try out.print("- **GPU:** {s} ({d} GB VRAM)\n", .{ gpu_name, vram_gb });
    try out.print("- **CPU:** {s}\n", .{cpu_name});
    try out.print("- **RAM:** {s} ({d:.1}% resident: {s} L1 + {s} L2)\n", .{
        ram_spec, in_mem_pct, ui.fmtNum(&l1_b, l1_slots), ui.fmtNum(&l2_b, l2_slots),
    });
    try out.print("- **Config:** kestrel {s} (`{s}`, ctx `{s}`, MTP `{s}`)\n\n", .{
        version, engine.kv_mode.name(), ui.fmtNum(&ctx_b, engine.context), mtp_state,
    });
    try out.writeAll(
        "### Results\n" ++
            "| GPU | CPU | RAM | In-Memory | Prefill | Decode | L1 VRAM Hit | Version |\n" ++
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |\n",
    );
    for (rows.items) |r| {
        try out.print("{s}\n", .{r});
    }
    try out.print("{s}──────────────────────────────────────────────────────────{s}\n", .{ ui.a(ui.cyn), ui.a(ui.rst) });
    try out.flush();
}
