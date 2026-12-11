const std = @import("std");
const builtin = @import("builtin");

const windows = if (builtin.os.tag == .windows) struct {
    pub const STD_OUTPUT_HANDLE: u32 = @bitCast(@as(i32, -11));
    pub const STD_ERROR_HANDLE: u32 = @bitCast(@as(i32, -12));
    pub const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    pub extern "kernel32" fn GetStdHandle(nStdHandle: u32) callconv(.winapi) ?*anyopaque;
    pub extern "kernel32" fn GetConsoleMode(hConsoleHandle: *anyopaque, lpMode: *u32) callconv(.winapi) i32;
    pub extern "kernel32" fn SetConsoleMode(hConsoleHandle: *anyopaque, dwMode: u32) callconv(.winapi) i32;
    pub extern "kernel32" fn SetConsoleOutputCP(wCodePageID: u32) callconv(.winapi) i32;
    pub extern "kernel32" fn SetConsoleCP(wCodePageID: u32) callconv(.winapi) i32;
    pub extern "kernel32" fn GetEnvironmentVariableA(lpName: [*:0]const u8, lpBuffer: [*]u8, nSize: u32) callconv(.winapi) u32;
    pub extern "kernel32" fn Sleep(dwMilliseconds: u32) callconv(.winapi) void;
    pub extern "kernel32" fn WriteFile(hFile: *anyopaque, lpBuffer: [*]const u8, nNumberOfBytesToWrite: u32, lpNumberOfBytesWritten: ?*u32, lpOverlapped: ?*anyopaque) callconv(.winapi) i32;
} else struct {};

pub var use_color: bool = true;
pub var live_tty: bool = true;
var line_active: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
var stderr_handle: ?*anyopaque = null;

pub fn init() void {
    if (builtin.os.tag == .windows) {
        _ = windows.SetConsoleOutputCP(65001);
        _ = windows.SetConsoleCP(65001);

        var env_buf: [8]u8 = undefined;
        const no_color = windows.GetEnvironmentVariableA("NO_COLOR", &env_buf, env_buf.len) > 0;

        var err_tty = false;
        if (windows.GetStdHandle(windows.STD_OUTPUT_HANDLE)) |h_out| {
            var mode: u32 = 0;
            if (windows.GetConsoleMode(h_out, &mode) != 0) {
                _ = windows.SetConsoleMode(h_out, mode | windows.ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
        }
        if (windows.GetStdHandle(windows.STD_ERROR_HANDLE)) |h_err| {
            stderr_handle = h_err;
            var mode: u32 = 0;
            if (windows.GetConsoleMode(h_err, &mode) != 0) {
                err_tty = true;
                _ = windows.SetConsoleMode(h_err, mode | windows.ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
        }
        live_tty = err_tty;
        use_color = err_tty and !no_color;
    }
}

pub fn a(code: []const u8) []const u8 {
    return if (use_color) code else "";
}

// Kestrel TrueColor Palette: Obsidian Dark + Soft Coral-Red (#EA6666) + Warm Terracotta (#EA966C)
pub const rst = "\x1b[0m";
pub const bld = "\x1b[1m";
pub const dim = "\x1b[2m";

// Brand & primary accents (Coral-Red family)
pub const cyn = "\x1b[38;2;140;68;70m";     // subtle muted crimson frame/border
pub const bcyn = "\x1b[38;2;234;102;102m";  // #EA6666 soft coral-red (brand / primary)
// Throughput / positive / decode accents (Warm Terracotta & Sand)
pub const grn = "\x1b[38;2;214;132;94m";    // warm terracotta
pub const bgrn = "\x1b[38;2;234;150;108m";  // #EA966C bright warm terracotta (decode / ok)
// Prefill / thinking / warn accents (Soft Coral & Warm Amber)
pub const ylw = "\x1b[38;2;218;112;104m";   // soft warm rose-coral
pub const bylw = "\x1b[38;2;242;176;132m";  // warm peach-sand (think / warn)
// Anthropic / MTP / tool accents (Soft Blush-Rose)
pub const mag = "\x1b[38;2;214;110;122m";   // muted rose
pub const bmag = "\x1b[38;2;248;146;146m";  // #F89292 bright soft rose (MTP / tool / anthropic)
// OpenAI / KV mode accents (Warm Stone-Sand)
pub const blu = "\x1b[38;2;186;158;144m";   // warm stone
pub const bblu = "\x1b[38;2;226;196;176m";  // warm sand (OpenAI / SealKV)
// Errors
pub const red = "\x1b[38;2;204;68;68m";
pub const bred = "\x1b[38;2;238;86;86m";
// Neutrals
pub const wht = "\x1b[38;2;246;242;239m";   // #F6F2EF warm off-white
pub const gry = "\x1b[38;2;118;112;116m";   // #767074 warm ash gray
pub const dgry = "\x1b[38;2;64;59;63m";     // #403B3F subtle dark track

const spinner_frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };

pub fn spin(tick: usize) []const u8 {
    if (!live_tty) return "*";
    return spinner_frames[tick % spinner_frames.len];
}

var live_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
var ticker_started: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
var live_tick: usize = 0;
var live_spin_col: []const u8 = bcyn;
var live_prefix_buf: [128]u8 = undefined;
var live_prefix_len: usize = 0;
var live_suffix_buf: [512]u8 = undefined;
var live_suffix_len: usize = 0;

fn lockLive() void {
    while (live_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlockLive() void {
    live_lock.store(0, .release);
}

fn writeStderrAtomic(bytes: []const u8) void {
    if (bytes.len == 0) return;
    if (builtin.os.tag == .windows) {
        if (stderr_handle) |h| {
            var written: u32 = 0;
            _ = windows.WriteFile(h, bytes.ptr, @intCast(bytes.len), &written, null);
            return;
        }
    }
    std.debug.print("{s}", .{bytes});
}

fn renderLiveLocked() void {
    var frame: [768]u8 = undefined;
    const line = std.fmt.bufPrint(
        &frame,
        "\x1b[?2026h\r{s}{s}{s}{s}{s}\x1b[K\x1b[?2026l",
        .{
            live_prefix_buf[0..live_prefix_len],
            a(live_spin_col),
            spin(live_tick),
            a(rst),
            live_suffix_buf[0..live_suffix_len],
        },
    ) catch return;
    writeStderrAtomic(line);
}

fn spinnerWorker() void {
    while (true) {
        if (builtin.os.tag == .windows) {
            windows.Sleep(80);
        } else {
            return;
        }
        if (!line_active.load(.acquire)) continue;
        lockLive();
        if (line_active.load(.acquire)) {
            live_tick +%= 1;
            renderLiveLocked();
        }
        unlockLive();
    }
}

fn ensureTicker() void {
    if (!live_tty) return;
    if (builtin.os.tag != .windows) return;
    if (!ticker_started.swap(true, .acq_rel)) {
        if (std.Thread.spawn(.{}, spinnerWorker, .{})) |th| {
            th.detach();
        } else |_| {
            ticker_started.store(false, .release);
        }
    }
}

fn setLive(prefix: []const u8, spin_col: []const u8, suffix: []const u8) void {
    if (!live_tty) return;
    ensureTicker();
    lockLive();
    const p_len = @min(prefix.len, live_prefix_buf.len);
    const s_len = @min(suffix.len, live_suffix_buf.len);
    @memcpy(live_prefix_buf[0..p_len], prefix[0..p_len]);
    @memcpy(live_suffix_buf[0..s_len], suffix[0..s_len]);
    live_prefix_len = p_len;
    live_suffix_len = s_len;
    live_spin_col = spin_col;
    line_active.store(true, .release);
    renderLiveLocked();
    unlockLive();
}

pub fn clearLine() void {
    lockLive();
    if (line_active.swap(false, .acq_rel)) {
        if (live_tty) {
            writeStderrAtomic("\x1b[?2026h\r\x1b[2K\x1b[?2026l");
        } else {
            writeStderrAtomic("\n");
        }
    }
    unlockLive();
}

/// Formats an unsigned integer with comma separators (e.g. 196608 -> "196,608").
pub fn fmtNum(buf: *[32]u8, val: usize) []const u8 {
    var raw_buf: [24]u8 = undefined;
    const raw = std.fmt.bufPrint(&raw_buf, "{d}", .{val}) catch return "0";
    var out_len: usize = 0;
    for (raw, 0..) |ch, idx| {
        if (idx > 0 and (raw.len - idx) % 3 == 0) {
            buf[out_len] = ',';
            out_len += 1;
        }
        buf[out_len] = ch;
        out_len += 1;
    }
    return buf[0..out_len];
}

/// Renders a tactile dithered progress bar (`███▓▒░···`) matching the benchmark chart aesthetic.
pub fn renderBar(
    buf: *[256]u8,
    width: usize,
    ratio_in: f64,
    fill_color: []const u8,
    _: []const u8,
    _: []const u8,
) []const u8 {
    const ratio = std.math.clamp(ratio_in, 0.0, 1.0);
    const exact = ratio * @as(f64, @floatFromInt(width));
    const filled: usize = @intFromFloat(@floor(exact));
    const frac = exact - @as(f64, @floatFromInt(filled));
    var pos: usize = 0;

    const put = struct {
        fn append(dst: *[256]u8, p: *usize, slice: []const u8) void {
            const avail = dst.len - p.*;
            const take = @min(avail, slice.len);
            @memcpy(dst[p.* .. p.* + take], slice[0..take]);
            p.* += take;
        }
    }.append;

    if (use_color) put(buf, &pos, fill_color);

    // Solid body with a 1-cell dithered tail when partially filled
    const solid = if (filled >= width) width else if (filled >= 2 and ratio < 0.999) filled - 1 else filled;
    for (0..solid) |_| put(buf, &pos, "█");

    var used = solid;
    if (used < width and filled > solid) {
        put(buf, &pos, "▓");
        used += 1;
    }
    if (used < width and frac > 0.12) {
        if (frac > 0.62) {
            put(buf, &pos, "▓");
        } else if (frac > 0.35) {
            put(buf, &pos, "▒");
        } else {
            put(buf, &pos, "░");
        }
        used += 1;
    } else if (used < width and filled > 0 and ratio < 0.999) {
        put(buf, &pos, "░");
        used += 1;
    }

    if (use_color) put(buf, &pos, dgry);
    while (used < width) : (used += 1) {
        put(buf, &pos, "·");
    }
    if (use_color) put(buf, &pos, rst);
    return buf[0..pos];
}

pub const StartupInfo = struct {
    version: []const u8,
    model_name: []const u8,
    gpu_name: []const u8,
    vram_used_mib: f64,
    vram_total_mib: f64,
    kv_mode: []const u8,
    ctx: usize,
    l1_slots: usize,
    l2_slots: usize,
    total_experts: usize,
    l2_ram_gib: f64,
    ple_mib: usize,
    has_vision: bool,
    has_mtp: bool,
    mtp_k: usize,
    has_dflash: bool,
    dflash_k: usize,
    lora_count: usize,
    load_secs: f64,
};

pub fn printStartupCard(info: StartupInfo) void {
    clearLine();
    var vram_bar: [256]u8 = undefined;
    const vram_ratio = if (info.vram_total_mib > 0) info.vram_used_mib / info.vram_total_mib else 0.0;
    const v_bar = renderBar(&vram_bar, 18, vram_ratio, bcyn, "█", "·");

    const resident = @min(info.total_experts, info.l1_slots + info.l2_slots);
    const res_ratio = if (info.total_experts > 0)
        @as(f64, @floatFromInt(resident)) / @as(f64, @floatFromInt(info.total_experts))
    else
        0.0;
    var mem_bar: [256]u8 = undefined;
    const m_bar = renderBar(&mem_bar, 18, res_ratio, bgrn, "█", "·");

    var ctx_buf: [32]u8 = undefined;
    var l1_buf: [32]u8 = undefined;
    var l2_buf: [32]u8 = undefined;
    const ctx_s = fmtNum(&ctx_buf, info.ctx);
    const l1_s = fmtNum(&l1_buf, info.l1_slots);
    const l2_s = fmtNum(&l2_buf, info.l2_slots);

    const vram_used_gib = info.vram_used_mib / 1024.0;
    const vram_tot_gib = info.vram_total_mib / 1024.0;

    std.debug.print(
        "\n{s}╭─{s} {s}{s}kestrel{s} {s}{s}{s}  {s}·  loaded in {d:.1}s{s}\n",
        .{ a(cyn), a(rst), a(bld), a(wht), a(rst), a(bcyn), info.version, a(rst), a(gry), info.load_secs, a(rst) },
    );
    std.debug.print(
        "{s}│{s}  {s}Model {s}  {s}{s}{s}  {s}·{s}  {s}{s}{s}  {s}·{s}  ctx {s}{s}{s}\n",
        .{ a(cyn), a(rst), a(gry), a(rst), a(wht), info.model_name, a(rst), a(gry), a(rst), a(bblu), info.kv_mode, a(rst), a(gry), a(rst), a(wht), ctx_s, a(rst) },
    );
    std.debug.print(
        "{s}│{s}  {s}GPU   {s}  {s}{s}{s} {s}({d:.1} GiB){s}\n",
        .{ a(cyn), a(rst), a(gry), a(rst), a(wht), info.gpu_name, a(rst), a(gry), vram_tot_gib, a(rst) },
    );
    std.debug.print(
        "{s}│{s}  {s}VRAM  {s}  {s}  {s}{d:.1}{s}/{d:.1} GiB  {s}·{s}  {s}{s}{s} L1\n",
        .{ a(cyn), a(rst), a(gry), a(rst), v_bar, a(wht), vram_used_gib, a(rst), vram_tot_gib, a(gry), a(rst), a(bcyn), l1_s, a(rst) },
    );
    if (info.l2_slots > 0) {
        std.debug.print(
            "{s}│{s}  {s}RAM   {s}  {s}  {s}{d:.0}%{s} resident  {s}·{s}  {s} L2 ({d:.1} GiB)\n",
            .{ a(cyn), a(rst), a(gry), a(rst), m_bar, a(bgrn), res_ratio * 100.0, a(rst), a(gry), a(rst), l2_s, info.l2_ram_gib },
        );
    } else {
        std.debug.print(
            "{s}│{s}  {s}RAM   {s}  {s}  {s}100% GPU-resident{s}\n",
            .{ a(cyn), a(rst), a(gry), a(rst), m_bar, a(bgrn), a(rst) },
        );
    }

    std.debug.print("{s}╰─{s} {s}Active{s}  ", .{ a(cyn), a(rst), a(gry), a(rst) });
    var any_feat = false;
    if (info.has_mtp) {
        std.debug.print("{s}MTP{s}", .{ a(bmag), a(rst) });
        any_feat = true;
    } else if (info.has_dflash) {
        std.debug.print("{s}DFlash2{s}", .{ a(bmag), a(rst) });
        any_feat = true;
    }
    if (info.has_vision) {
        if (any_feat) std.debug.print("  {s}·{s}  ", .{ a(gry), a(rst) });
        std.debug.print("{s}Vision{s}", .{ a(bgrn), a(rst) });
        any_feat = true;
    }
    if (info.lora_count > 0) {
        if (any_feat) std.debug.print("  {s}·{s}  ", .{ a(gry), a(rst) });
        std.debug.print("{s}LoRA ×{d}{s}", .{ a(bylw), info.lora_count, a(rst) });
        any_feat = true;
    }
    if (!any_feat) {
        std.debug.print("{s}standard{s}", .{ a(gry), a(rst) });
    }
    std.debug.print("  {s}·  6-slot KV pool{s}\n", .{ a(gry), a(rst) });
}

pub fn updatePreload(tier: []const u8, done: usize, total: usize, gb_done: f64, gbps: f64, _: usize) void {
    if (!live_tty) return;
    const ratio = if (total > 0) @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(total)) else 0.0;
    var bar_buf: [256]u8 = undefined;
    const bar = renderBar(&bar_buf, 20, ratio, bcyn, "█", "·");
    var suf_buf: [512]u8 = undefined;
    const suf = std.fmt.bufPrint(
        &suf_buf,
        " {s}{s}{s}  {s}  {s}{d:3.0}%{s} {s}·{s} {d:.2} GiB {s}·{s} {s}{d:.2} GiB/s{s}",
        .{ a(wht), tier, a(rst), bar, a(wht), ratio * 100.0, a(rst), a(gry), a(rst), gb_done, a(gry), a(rst), a(bgrn), gbps, a(rst) },
    ) catch return;
    setLive("  ", bcyn, suf);
}

pub fn finishPreload(tier: []const u8, _: usize, _: usize, gb: f64, secs: f64, gbps: f64, note: []const u8) void {
    clearLine();
    std.debug.print(
        "  {s}✓{s} {s}{s}{s}  {d:.2} GiB  {s}·{s}  {d:.1}s  {s}({d:.2} GiB/s){s}{s}\n",
        .{
            a(bgrn), a(rst), a(wht), tier, a(rst),
            gb, a(gry), a(rst), secs, a(bgrn), gbps, a(rst), note,
        },
    );
}

const ActiveReq = struct {
    active: bool = false,
    seq: usize = 0,
    kind: ApiKind = .openai,
    prompt_tok: usize = 0,
    is_side: bool = false,
    pinned: bool = false,
};

var req_seq: usize = 0;
var active_req: ActiveReq = .{};

fn fmtK(buf: *[16]u8, n: usize) []const u8 {
    if (n >= 1000) {
        return std.fmt.bufPrint(buf, "{d:.1}k", .{@as(f64, @floatFromInt(n)) / 1000.0}) catch "?";
    }
    return std.fmt.bufPrint(buf, "{d}", .{n}) catch "?";
}

fn fmtPlusNum(buf: *[32]u8, n: usize) []const u8 {
    var num_b: [32]u8 = undefined;
    const s = fmtNum(&num_b, n);
    return std.fmt.bufPrint(buf, "+{s}", .{s}) catch "+?";
}

pub fn printServerReady(port: u16, ctx: usize) void {
    clearLine();
    var ctx_buf: [32]u8 = undefined;
    std.debug.print(
        "\n  {s}●{s} {s}http://127.0.0.1:{d}{s}  {s}·  ctx {s}{s}\n" ++
            "    {s}OpenAI{s}     {s}/v1/chat/completions{s}\n" ++
            "    {s}Anthropic{s}  {s}/v1/messages{s}\n\n",
        .{
            a(bcyn), a(rst), a(bld), port, a(rst), a(gry), fmtNum(&ctx_buf, ctx), a(rst),
            a(bblu), a(rst), a(gry), a(rst),
            a(bmag), a(rst), a(gry), a(rst),
        },
    );
    std.debug.print(
        "  {s}#    api       ctx  cache         prefill        output                    result{s}\n",
        .{ a(dgry), a(rst) },
    );
}

pub const ApiKind = enum {
    openai,
    anthropic,
    cli,
};

pub fn printRequest(
    kind: ApiKind,
    _: usize,
    prompt_tok: usize,
    _: usize,
    _: usize,
    _: []const u8,
    _: bool,
    is_side: bool,
) void {
    clearLine();
    req_seq += 1;
    active_req = .{
        .active = true,
        .seq = req_seq,
        .kind = kind,
        .prompt_tok = prompt_tok,
        .is_side = is_side,
        .pinned = false,
    };
    if (!live_tty) return;
    var k_buf: [16]u8 = undefined;
    const tag_col = if (is_side) gry else switch (kind) {
        .openai => bblu,
        .anthropic => bmag,
        .cli => bcyn,
    };
    const tag_lbl = if (is_side) "side  " else switch (kind) {
        .openai => "openai",
        .anthropic => "claude",
        .cli => "cli   ",
    };
    var pre_buf: [128]u8 = undefined;
    const pre = std.fmt.bufPrint(&pre_buf, "  {s}#{d:0>2}{s}  ", .{ a(gry), active_req.seq, a(rst) }) catch return;
    var suf_buf: [256]u8 = undefined;
    const suf = std.fmt.bufPrint(
        &suf_buf,
        " {s}{s}{s}  {s}{s:>6}{s}  {s}·  working...{s}",
        .{ a(tag_col), tag_lbl, a(rst), a(wht), fmtK(&k_buf, prompt_tok), a(rst), a(gry), a(rst) },
    ) catch return;
    setLive(pre, bcyn, suf);
}

pub fn printCacheHit(_: usize, _: usize, _: usize) void {
    // Folded into the single aligned request completion row in server mode.
}

pub fn printCacheMiss(_: usize) void {
    // Folded into the single aligned request completion row in server mode.
}

pub const PoolEvent = enum { pinned, saved, restored_pin, restored };

pub fn printPoolEvent(ev: PoolEvent, _: usize, _: usize, _: f64) void {
    if (active_req.active and ev == .pinned) {
        active_req.pinned = true;
    }
}

pub fn updatePrefill(done: usize, total: usize, tps: f64, _: usize) void {
    if (!live_tty) return;
    const ratio = if (total > 0) @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(total)) else 0.0;
    var bar_buf: [256]u8 = undefined;
    const bar = renderBar(&bar_buf, 20, ratio, bcyn, "█", "·");
    var d_buf: [32]u8 = undefined;
    var t_buf: [32]u8 = undefined;
    var pre_buf: [128]u8 = undefined;
    const pre: []const u8 = if (active_req.active)
        (std.fmt.bufPrint(&pre_buf, "  {s}#{d:0>2}{s}  ", .{ a(gry), active_req.seq, a(rst) }) catch "  ")
    else
        "  ";
    var suf_buf: [512]u8 = undefined;
    const suf = std.fmt.bufPrint(
        &suf_buf,
        " {s}prefill{s}  {s}  {s}{d:3.0}%{s}  {s}{s}/{s}{s}  {s}{d:.0} tok/s{s}",
        .{
            a(gry), a(rst), bar,
            a(wht), ratio * 100.0, a(rst),
            a(gry), fmtNum(&d_buf, done), fmtNum(&t_buf, total), a(rst),
            a(bcyn), tps, a(rst),
        },
    ) catch return;
    setLive(pre, bcyn, suf);
}

pub fn updateDecode(
    tok_count: usize,
    limit: usize,
    tps: f64,
    hit_pct: f64,
    elapsed_s: f64,
    in_think: bool,
    in_tool: bool,
) void {
    if (!live_tty) return;
    const badge_col = if (in_tool) bmag else if (in_think) bylw else bgrn;
    const badge_txt = if (in_tool) "TOOL " else if (in_think) "THINK" else "TEXT ";

    var hit_bar_buf: [256]u8 = undefined;
    const hit_bar = renderBar(&hit_bar_buf, 10, hit_pct / 100.0, bgrn, "█", "·");

    var t_buf: [32]u8 = undefined;
    var pre_buf: [128]u8 = undefined;
    const pre: []const u8 = if (active_req.active)
        (std.fmt.bufPrint(&pre_buf, "  {s}#{d:0>2}{s}  ", .{ a(gry), active_req.seq, a(rst) }) catch "  ")
    else
        "  ";
    var suf_buf: [512]u8 = undefined;
    const suf = if (!active_req.active and limit > 0 and limit <= 16384) blk: {
        var l_buf: [32]u8 = undefined;
        break :blk std.fmt.bufPrint(
            &suf_buf,
            " {s}{s}{s}  {s}{s}{s}/{s} {s}·{s} {s}{d:.1} tok/s{s} {s}·{s} L1 {s} {d:.0}% {s}·{s} {d:.1}s",
            .{
                a(badge_col), badge_txt, a(rst),
                a(wht), fmtNum(&t_buf, tok_count), a(rst), fmtNum(&l_buf, limit),
                a(gry), a(rst), a(bgrn), tps, a(rst),
                a(gry), a(rst), hit_bar, hit_pct, a(gry), a(rst), elapsed_s,
            },
        ) catch return;
    } else std.fmt.bufPrint(
        &suf_buf,
        " {s}{s}{s}  {s}{s}{s} tok {s}·{s} {s}{d:.1} tok/s{s} {s}·{s} L1 {s} {d:.0}% {s}·{s} {d:.1}s",
        .{
            a(badge_col), badge_txt, a(rst),
            a(wht), fmtNum(&t_buf, tok_count), a(rst),
            a(gry), a(rst), a(bgrn), tps, a(rst),
            a(gry), a(rst), hit_bar, hit_pct, a(gry), a(rst), elapsed_s,
        },
    ) catch return;
    setLive(pre, badge_col, suf);
}

pub fn printTurnDone(
    prompt_tok: usize,
    reused_tok: usize,
    prefill_s: f64,
    gen_tok: usize,
    decode_s: f64,
    spec_al: f64,
    tools: usize,
    reason: []const u8,
) void {
    clearLine();
    const new_tok = prompt_tok -| reused_tok;
    const decode_tps = if (decode_s > 0) @as(f64, @floatFromInt(gen_tok)) / decode_s else 0.0;

    if (active_req.active) {
        const req = active_req;
        active_req.active = false;

        const tag_col = if (req.is_side) gry else switch (req.kind) {
            .openai => bblu,
            .anthropic => bmag,
            .cli => bcyn,
        };
        const tag_lbl = if (req.is_side) "side  " else switch (req.kind) {
            .openai => "openai",
            .anthropic => "claude",
            .cli => "cli   ",
        };

        var k_buf: [16]u8 = undefined;
        var p_buf: [32]u8 = undefined;
        var g_buf: [32]u8 = undefined;

        std.debug.print("  {s}#{d:0>2}{s}  {s}{s}{s}  {s}{s:>5}{s}  ", .{
            a(gry), req.seq, a(rst),
            a(tag_col), tag_lbl, a(rst),
            a(wht), fmtK(&k_buf, prompt_tok), a(rst),
        });

        if (reused_tok > 0 and prompt_tok > 0) {
            const pct = 100.0 * @as(f64, @floatFromInt(reused_tok)) / @as(f64, @floatFromInt(prompt_tok));
            if (reused_tok >= prompt_tok) {
                std.debug.print("{s}◆  100%{s} ", .{ a(bgrn), a(rst) });
            } else {
                std.debug.print("{s}◆ {d:4.1}%{s} ", .{ a(bgrn), pct, a(rst) });
            }
        } else if (req.pinned) {
            std.debug.print("{s}◈ pin  {s} ", .{ a(bcyn), a(rst) });
        } else {
            std.debug.print("{s}○ cold {s} ", .{ a(gry), a(rst) });
        }

        std.debug.print("{s}·{s} {s}{s:>7}{s} {s}{d:4.1}s{s} {s}→{s} {s}{s:>5}{s} {s}{d:5.1} tok/s{s}", .{
            a(dgry), a(rst),
            a(wht), fmtPlusNum(&p_buf, new_tok), a(rst),
            a(gry), prefill_s, a(rst),
            a(dgry), a(rst),
            a(wht), fmtNum(&g_buf, gen_tok), a(rst),
            a(bgrn), decode_tps, a(rst),
        });

        if (spec_al > 0.0) {
            std.debug.print("  {s}AL {d:4.2}{s}", .{ a(bmag), spec_al, a(rst) });
        } else {
            std.debug.print("         ", .{});
        }

        if (tools > 0) {
            std.debug.print(" {s}·{s} {s}{d} tool{s}{s}\n", .{
                a(dgry), a(rst), a(bmag), tools, if (tools == 1) "" else "s", a(rst),
            });
        } else {
            std.debug.print(" {s}·{s} {s}{s}{s}\n", .{ a(dgry), a(rst), a(gry), reason, a(rst) });
        }
        return;
    }

    var n_buf: [32]u8 = undefined;
    var g_buf: [32]u8 = undefined;
    std.debug.print(
        "  {s}✓{s} {s}prefill{s} {s} ({d:.2}s) {s}·{s} {s}gen{s} {s}{s}{s} in {d:.1}s ({s}{d:.1} tok/s{s}",
        .{
            a(bgrn), a(rst), a(gry), a(rst),
            fmtNum(&n_buf, new_tok), prefill_s,
            a(gry), a(rst), a(gry), a(rst), a(wht), fmtNum(&g_buf, gen_tok), a(rst),
            decode_s, a(bgrn), decode_tps, a(rst),
        },
    );
    if (spec_al > 0.0) {
        std.debug.print(" {s}·{s} {s}AL {d:.2}{s}", .{ a(gry), a(rst), a(bmag), spec_al, a(rst) });
    }
    std.debug.print(")", .{});
    if (tools > 0) {
        std.debug.print(" {s}·{s} {s}{d} tool{s}{s}", .{ a(gry), a(rst), a(bmag), tools, if (tools == 1) "" else "s", a(rst) });
    }
    std.debug.print(" {s}· {s}{s}\n", .{ a(gry), reason, a(rst) });
}

pub fn printAbort() void {
    clearLine();
    if (active_req.active) {
        const req = active_req;
        active_req.active = false;
        var k_buf: [16]u8 = undefined;
        const tag_lbl = if (req.is_side) "side  " else switch (req.kind) {
            .openai => "openai",
            .anthropic => "claude",
            .cli => "cli   ",
        };
        std.debug.print("  {s}#{d:0>2}{s}  {s}{s}{s}  {s}{s:>6}{s}  {s}✕ client disconnected{s}\n", .{
            a(gry), req.seq, a(rst), a(gry), tag_lbl, a(rst), a(gry), fmtK(&k_buf, req.prompt_tok), a(rst), a(bred), a(rst),
        });
        return;
    }
    std.debug.print("  {s}✕ client disconnected{s}\n", .{ a(bred), a(rst) });
}

pub fn printQueued(active: usize) void {
    clearLine();
    std.debug.print("  {s}⋯ queued (active={d}){s}\n", .{ a(bylw), active, a(rst) });
}

pub fn printThinkClosed(loop_period: ?usize, tokens: usize) void {
    clearLine();
    var t_buf: [32]u8 = undefined;
    if (loop_period) |lp| {
        std.debug.print("  {s}⚠ loop-guard{s} {d}-tok thinking cycle at {s} tok — closed </think>\n", .{ a(bylw), a(rst), lp, fmtNum(&t_buf, tokens) });
    } else {
        std.debug.print("  {s}⚠ think-budget{s} closed </think> at {s} tok\n", .{ a(bylw), a(rst), fmtNum(&t_buf, tokens) });
    }
}

pub fn printOutputLoopStopped(loop_period: usize, tokens: usize) void {
    clearLine();
    var t_buf: [32]u8 = undefined;
    std.debug.print("  {s}⚠ loop-guard{s} {d}-tok output cycle at {s} tok — stopped\n", .{ a(bylw), a(rst), loop_period, fmtNum(&t_buf, tokens) });
}

pub fn printWarn(comptime fmt: []const u8, args: anytype) void {
    clearLine();
    std.debug.print("  {s}⚠{s} ", .{ a(bylw), a(rst) });
    std.debug.print(fmt ++ "\n", args);
}

pub fn printErr(comptime fmt: []const u8, args: anytype) void {
    clearLine();
    std.debug.print("  {s}✕{s} ", .{ a(bred), a(rst) });
    std.debug.print(fmt ++ "\n", args);
}

pub fn printHelp(out: *std.Io.Writer, ver: []const u8) !void {
    const H = struct {
        fn cmd(w: *std.Io.Writer, name: []const u8, args: []const u8, desc: []const u8) !void {
            try w.print("  {s}{s}{s} {s}{s}{s}\n      {s}{s}{s}\n", .{
                a(bld), name, a(rst), a(gry), args, a(rst), a(gry), desc, a(rst),
            });
        }
        fn opt(w: *std.Io.Writer, flag: []const u8, desc: []const u8) !void {
            try w.print("  {s}{s:<28}{s}  {s}{s}{s}\n", .{
                a(wht), flag, a(rst), a(gry), desc, a(rst),
            });
        }
    };

    try out.print("\n{s}kestrel{s} {s}{s}{s}  {s}·{s}  Qwen4-35B-A3B engine for Intel Arc GPUs\n\n", .{
        a(bld), a(rst), a(bcyn), ver, a(rst), a(gry), a(rst),
    });

    try out.print("{s}Commands{s}\n", .{ a(bcyn), a(rst) });
    try H.cmd(out, "pull", "[--dir <path>] [--threads <1..32>] [--no-vision] [--pi-lora] [--dflash]", "Download Ora 3.5bpw weights, PLE shard, and vision encoder (default: 8 threads)");
    try H.cmd(out, "serve", "[--mtp] [--port 8080] [options]", "Start OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/SSE server");
    try H.cmd(out, "run", "--prompt <text> [--mtp] [--thinking] [options]", "Stream a single prompt directly in the terminal");
    try H.cmd(out, "bench", "[--16k|--32k|--64k|--128k|--full] [--tokens 4096] [--mtp]", "Run hardware benchmark, append to BENCHMARKS.md, and print a GitHub Issue block");
    try H.cmd(out, "verify", "[--model <pack> --ple <ple>]", "Check GPU vs CPU math parity");
    try H.cmd(out, "pack", "<trunk.gguf> <ple.gguf> <out.kestrel> [--experts compact|q4|q8|keep] [--lora <file>[:scale]]", "Repack Ora 3.5bpw GGUF for Intel Arc + Direct I/O");
    try H.cmd(out, "apply-lora", "<trunk.gguf> <pack.kestrel> <lora.gguf>[:scale]", "Bake a GGUF LoRA into an existing .kestrel pack");
    try H.cmd(out, "download", "<url> <dest> [--threads <1..32>]", "Resumable multi-threaded HTTP downloader");
    try H.cmd(out, "probe", "", "List Intel Level Zero GPUs");
    try H.cmd(out, "syncbench", "--model <pack> --ple <ple>", "Measure per-matrix GPU bandwidth");
    try H.cmd(out, "version", "", "Print kestrel version (--version, -V)");

    try out.print("\n{s}Options{s} {s}(serve / run / bench){s}\n", .{ a(bcyn), a(rst), a(gry), a(rst) });
    try H.opt(out, "--mtp", "Enable embedded MTP (blk.40) speculative decoding");
    try H.opt(out, "--mtp-k <1..7>", "MTP base draft depth (default: 3, adapts up to 6; implies --mtp)");
    try H.opt(out, "--dflash [dir|safetensors]", "Enable DFlash2 speculative decoding (auto-downloads to models\\dflash2)");
    try H.opt(out, "--dflash-k <2..8>", "DFlash2 block width (default: 4; 4-6 for 12 GB, 8 for 24+ GB)");
    try H.opt(out, "--ctx <tokens>", "Context size (auto: 65536 on 8 GB, 131072 on 10 GB, 196608 on 12+ GB)");
    try H.opt(out, "--kv <k4v4|k4v2|k2v2>", "SealKV cache mode (auto: k4v2 on 8 GB, k4v4 on 10+ GB)");
    try H.opt(out, "--mmproj <mmproj-BF16.gguf>", "GPU 768px vision encoder (auto-detected in .\\models\\)");
    try H.opt(out, "--port <port>", "Server port (default: 8080)");
    try H.opt(out, "--gpu <index>", "GPU index from `kestrel probe` (default: auto discrete)");
    try H.opt(out, "--vram-cap-mb <MiB>", "Override WDDM VRAM cap (0 = auto)");
    try H.opt(out, "--l2-ram-gb <GiB>", "Max RAM for L2 expert cache (auto: 16 on 10 GB, 14 on 12+ GB)");
    try H.opt(out, "--lora <path>[:scale]", "Merge a GGUF or PEFT LoRA in VRAM at load time (repeatable)");
    try H.opt(out, "--pi-lora [--pi-lora-scale]", "Enable AtomicChat Pi-LoRA (auto-downloads ~201 KiB)");
    try H.opt(out, "--think-budget <tokens>", "Cap thinking tokens and close cleanly with </think>");
    try H.opt(out, "--cjk-guard <auto|on|off>", "Guard against unintended CJK bleed (default: auto)");
    try H.opt(out, "--temp / --think-temp", "Sampling overrides (defaults: 0.9 in <think>, 0.6 output)");
    try H.opt(out, "--profile", "Print detailed per-op prefill and decode timings");

    try out.print("\n{s}Examples{s}\n", .{ a(bcyn), a(rst) });
    try out.print("  {s}kestrel pull{s}\n", .{ a(wht), a(rst) });
    try out.print("  {s}kestrel serve --mtp{s}\n", .{ a(wht), a(rst) });
    try out.print("  {s}kestrel bench --mtp --full{s}\n\n", .{ a(wht), a(rst) });
}

fn fmtSize(buf: *[32]u8, bytes: u64) []const u8 {
    if (bytes >= 1024 * 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} GiB", .{@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0)}) catch "?";
    }
    if (bytes >= 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.1} MiB", .{@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0)}) catch "?";
    }
    if (bytes >= 1024) {
        return std.fmt.bufPrint(buf, "{d:.0} KiB", .{@as(f64, @floatFromInt(bytes)) / 1024.0}) catch "?";
    }
    return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "?";
}

pub fn printDownloadStart(label: []const u8, dest: []const u8) void {
    clearLine();
    std.debug.print("  {s}↓{s} {s}{s}{s}  {s}→  {s}{s}\n", .{
        a(bcyn), a(rst), a(wht), label, a(rst), a(gry), dest, a(rst),
    });
}

pub fn updateDownload(done: u64, total: u64, speed_mibs: f64, eta_s: u64, _: usize) void {
    if (!live_tty) return;
    const ratio = if (total > 0) @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(total)) else 0.0;
    var bar_buf: [256]u8 = undefined;
    const bar = renderBar(&bar_buf, 22, ratio, bcyn, "█", "·");
    var d_buf: [32]u8 = undefined;
    var t_buf: [32]u8 = undefined;
    var suf_buf: [512]u8 = undefined;
    const suf = std.fmt.bufPrint(
        &suf_buf,
        " {s}  {s}{d:5.1}%{s}  {s}·{s}  {s} / {s}  {s}·{s}  {s}{d:.1} MiB/s{s}  {s}·  {d:0>2}:{d:0>2}{s}",
        .{
            bar,
            a(wht), ratio * 100.0, a(rst),
            a(gry), a(rst), fmtSize(&d_buf, done), fmtSize(&t_buf, total),
            a(gry), a(rst), a(bgrn), speed_mibs, a(rst),
            a(gry), eta_s / 60, eta_s % 60, a(rst),
        },
    ) catch return;
    setLive("  ", bcyn, suf);
}

pub fn finishDownload(total_bytes: u64, avg_mibs: f64, secs: f64) void {
    clearLine();
    var s_buf: [32]u8 = undefined;
    if (avg_mibs > 0.05) {
        std.debug.print("  {s}✓{s} {s}{s}{s}  {s}·{s}  {d:.1}s  {s}({d:.1} MiB/s){s}\n", .{
            a(bgrn), a(rst), a(wht), fmtSize(&s_buf, total_bytes), a(rst),
            a(gry), a(rst), secs, a(bgrn), avg_mibs, a(rst),
        });
    } else if (total_bytes > 0) {
        std.debug.print("  {s}✓{s} {s}{s}{s}  {s}·{s}  {d:.1}s\n", .{
            a(bgrn), a(rst), a(wht), fmtSize(&s_buf, total_bytes), a(rst),
            a(gry), a(rst), secs,
        });
    } else {
        std.debug.print("  {s}✓{s} downloaded  {s}·{s}  {d:.1}s\n", .{
            a(bgrn), a(rst), a(gry), a(rst), secs,
        });
    }
}

pub fn printUpdate(tag: []const u8, url: []const u8) void {
    clearLine();
    std.debug.print("\n  {s}↑{s} {s}update available{s} {s}{s}{s}  {s}·  {s}{s}\n", .{
        a(bcyn), a(rst), a(wht), a(rst), a(bcyn), tag, a(rst), a(gry), url, a(rst),
    });
}
