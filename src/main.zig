const std = @import("std");
const gguf = @import("gguf.zig");
const g = @import("geometry.zig");
const pack = @import("pack.zig");
const gpu = @import("gpu.zig");
const tok = @import("tokenizer.zig");

const Engine = @import("engine.zig").Engine;
const lora_mod = @import("lora.zig");
const sealkv = @import("sealkv.zig");
const chat = @import("chat.zig");
const generate = @import("generate.zig");
const server = @import("server.zig");
const bench_mod = @import("bench.zig");
const update_check = @import("update_check.zig");
const ui = @import("ui.zig");

const default_model = "";
const default_ple = "";

const ora_model_filename = "Qwen4-35B-A3B-Ora-3.5bpw.kestrel";
const ora_ple_filename = "Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf";
const ora_mmproj_filename = "mmproj-Qwen4-35B-A3B-BF16.gguf";
const auto_model_path = "models\\" ++ ora_model_filename;
const auto_ple_path = "models\\" ++ ora_ple_filename;
const auto_mmproj_path = "models\\" ++ ora_mmproj_filename;

extern "kernel32" fn CreateMutexA(lpMutexAttributes: ?*anyopaque, bInitialOwner: i32, lpName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GetLastError() callconv(.winapi) u32;
extern "kernel32" fn CloseHandle(hObject: *anyopaque) callconv(.winapi) i32;
extern "kernel32" fn Sleep(dwMilliseconds: u32) callconv(.winapi) void;
extern "kernel32" fn MoveFileExA(lpExistingFileName: [*:0]const u8, lpNewFileName: [*:0]const u8, dwFlags: u32) callconv(.winapi) i32;
extern "kernel32" fn DeleteFileA(lpFileName: [*:0]const u8) callconv(.winapi) i32;

const ERROR_ALREADY_EXISTS: u32 = 183;

const InstanceLock = struct {
    handle: *anyopaque,

    fn acquire() !InstanceLock {
        const h = CreateMutexA(null, 0, "Local\\kestrel_gpu_engine_lock") orelse return error.MutexCreateFailed;
        if (GetLastError() == ERROR_ALREADY_EXISTS) {
            _ = CloseHandle(h);
            ui.printErr("another kestrel instance is already running. Stop it first (`Stop-Process -Name kestrel`).", .{});
            return error.AlreadyRunning;
        }
        return .{ .handle = h };
    }

    fn release(self: InstanceLock) void {
        _ = CloseHandle(self.handle);
    }
};

const auto_dflash_path = "models\\dflash2";
const dflash_model_url = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors";
const dflash_config_url = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json";
const dflash_model_bytes: u64 = 790_326_352;
const dflash_config_bytes: u64 = 2_072;

const pack_repo_url = "https://huggingface.co/orphytype/Qwen4-35B-A3B-Ora-3.5bpw-kestrel/resolve/main/";

const PullFile = struct {
    name: []const u8,
    url: []const u8,
    expected_bytes: u64,
    label: []const u8,
    /// When expected_bytes is 0 (size not yet pinned), a local file at
    /// least this large is treated as a complete download.
    min_bytes: u64 = 0,
    is_vision: bool = false,
    is_pi_lora: bool = false,
    is_dflash: bool = false,
};

/// Self-contained Ora 3.5bpw pack + IQ4_NL PLE shard + BF16 vision projector (all hosted in orphytype/Qwen4-35B-A3B-Ora-3.5bpw-kestrel).
const pull_files = [_]PullFile{
    .{
        .name = ora_model_filename,
        .url = pack_repo_url ++ ora_model_filename,
        .expected_bytes = 19_084_099_584,
        .min_bytes = 16 << 30,
        .label = "Ora 3.5bpw model pack (17.77 GiB, IQ3_S/IQ3_XXS/Q4_XE2 + MTP)",
    },
    .{
        .name = ora_ple_filename,
        .url = pack_repo_url ++ ora_ple_filename,
        .expected_bytes = 11_520_258_240,
        .label = "Ora 3.5bpw PLE / n-gram table (10.73 GiB, IQ4_NL)",
    },
    .{
        .name = ora_mmproj_filename,
        .url = pack_repo_url ++ ora_mmproj_filename,
        .expected_bytes = 902_822_144,
        .label = "BF16 vision encoder (861 MiB)",
        .is_vision = true,
    },
    .{
        .name = lora_mod.pi_lora_filename,
        .url = lora_mod.pi_lora_url,
        .expected_bytes = lora_mod.pi_lora_expected_bytes,
        .label = "AtomicChat Pi-LoRA (201 KiB, F16)",
        .is_pi_lora = true,
    },
    .{
        .name = "dflash2\\config.json",
        .url = dflash_config_url,
        .expected_bytes = dflash_config_bytes,
        .label = "DFlash2 config (2 KiB)",
        .is_dflash = true,
    },
    .{
        .name = "dflash2\\model.safetensors",
        .url = dflash_model_url,
        .expected_bytes = dflash_model_bytes,
        .label = "DFlash2 draft model (754 MiB, BF16)",
        .is_dflash = true,
    },
};

const default_download_threads: usize = 8;
const download_chunk_bytes: u64 = 32 * 1024 * 1024; // 32 MiB per Range request

fn probeContentLength(io: std.Io, url: []const u8) ?u64 {
    const smp = std.heap.smp_allocator;
    const res = std.process.run(smp, io, .{
        .argv = &.{ "curl.exe", "-fsSIL", "--connect-timeout", "15", "--max-time", "30", url },
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(8192),
    }) catch return null;
    defer smp.free(res.stdout);
    defer smp.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) return null,
        else => return null,
    }
    var found: ?u64 = null;
    var lines = std.mem.splitScalar(u8, res.stdout, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
            const val = std.mem.trim(u8, line["content-length:".len..], " \t\r");
            if (std.fmt.parseInt(u64, val, 10)) |n| {
                if (n > 0) found = n;
            } else |_| {}
        }
    }
    return found;
}

const ParallelDownloadCtx = struct {
    io: std.Io,
    url: []const u8,
    parts_path: []const u8,
    out_file: std.Io.File,
    total_bytes: u64,
    n_chunks: usize,
    bitmap: []u8,
    next_chunk: std.atomic.Value(usize),
    bytes_done: std.atomic.Value(u64),
    workers_done: std.atomic.Value(u32),
    failed: std.atomic.Value(u32),
    file_lock: std.atomic.Value(u32),

    fn acquireLock(self: *ParallelDownloadCtx) void {
        while (self.file_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn releaseLock(self: *ParallelDownloadCtx) void {
        self.file_lock.store(0, .release);
    }
};

fn downloadChunkWorker(ctx: *ParallelDownloadCtx) void {
    defer _ = ctx.workers_done.fetchAdd(1, .acq_rel);
    const smp = std.heap.smp_allocator;
    const cwd = std.Io.Dir.cwd();

    while (true) {
        if (ctx.failed.load(.acquire) != 0) return;
        const c = ctx.next_chunk.fetchAdd(1, .acq_rel);
        if (c >= ctx.n_chunks) return;
        if (ctx.bitmap[c] != 0) continue;

        const start: u64 = @as(u64, c) * download_chunk_bytes;
        const end: u64 = @min(ctx.total_bytes - 1, start + download_chunk_bytes - 1);
        const want: usize = @intCast(end - start + 1);
        var range_buf: [64]u8 = undefined;
        const range_str = std.fmt.bufPrint(&range_buf, "{d}-{d}", .{ start, end }) catch {
            ctx.failed.store(1, .release);
            return;
        };

        var ok = false;
        var attempt: usize = 0;
        while (attempt < 4) : (attempt += 1) {
            if (ctx.failed.load(.acquire) != 0) return;
            const res = std.process.run(smp, ctx.io, .{
                .argv = &.{
                    "curl.exe",
                    "-fsSL",
                    "--connect-timeout",
                    "15",
                    "--speed-limit",
                    "32768",
                    "--speed-time",
                    "20",
                    "--range",
                    range_str,
                    ctx.url,
                },
                .stdout_limit = .limited(@as(usize, @intCast(download_chunk_bytes)) + 65536),
                .stderr_limit = .limited(4096),
            }) catch {
                Sleep(1000);
                continue;
            };
            defer smp.free(res.stdout);
            defer smp.free(res.stderr);

            const exited_ok = switch (res.term) {
                .exited => |code| code == 0,
                else => false,
            };
            if (!exited_ok or res.stdout.len != want) {
                Sleep(1000);
                continue;
            }

            ctx.acquireLock();
            const write_err: ?anyerror = blk: {
                ctx.out_file.writePositionalAll(ctx.io, res.stdout, start) catch |e| break :blk e;
                ctx.bitmap[c] = 1;
                cwd.writeFile(ctx.io, .{ .sub_path = ctx.parts_path, .data = ctx.bitmap }) catch {};
                break :blk null;
            };
            ctx.releaseLock();

            if (write_err != null) {
                ctx.failed.store(1, .release);
                return;
            }
            _ = ctx.bytes_done.fetchAdd(want, .acq_rel);
            ok = true;
            break;
        }
        if (!ok) {
            ctx.failed.store(1, .release);
            return;
        }
    }
}

fn downloadSingleStream(io: std.Io, dest: []const u8, url: []const u8) !void {
    const t0 = std.Io.Clock.awake.now(io);
    var child = try std.process.spawn(io, .{
        .argv = &.{ "curl.exe", "-sS", "-L", "-C", "-", "--fail", "-o", dest, url },
    });
    const term = try child.wait(io);
    switch (term) {
        .exited => |code| {
            if (code != 0) {
                ui.printErr("curl.exe exited with code {d} while downloading {s}", .{ code, dest });
                return error.DownloadFailed;
            }
        },
        else => return error.DownloadFailed,
    }
    const dt = @max(0.01, @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) * 1e-9);
    const sz: u64 = if (std.Io.Dir.cwd().statFile(io, dest, .{})) |st| st.size else |_| 0;
    const mibs = if (sz > 0) @as(f64, @floatFromInt(sz)) / (dt * 1024.0 * 1024.0) else 0.0;
    ui.finishDownload(sz, mibs, dt);
}

fn downloadFileParallel(io: std.Io, dest: []const u8, url: []const u8, expected_bytes: u64, threads_in: usize) !void {
    if (std.fs.path.dirname(dest)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const threads = @max(@as(usize, 1), @min(@as(usize, 32), threads_in));
    const total_bytes: u64 = if (expected_bytes > 0) expected_bytes else (probeContentLength(io, url) orelse 0);
    if (total_bytes > 0) {
        if (std.Io.Dir.cwd().statFile(io, dest, .{})) |st| {
            if (st.size == total_bytes) {
                std.debug.print("  {s}✓{s} already downloaded {s}({d:.2} GiB){s}\n", .{ ui.a(ui.bgrn), ui.a(ui.rst), ui.a(ui.gry), @as(f64, @floatFromInt(st.size)) / (1024.0 * 1024.0 * 1024.0), ui.a(ui.rst) });
                return;
            }
        } else |_| {}
    }
    if (threads <= 1 or total_bytes < download_chunk_bytes * 2) {
        return downloadSingleStream(io, dest, url);
    }

    const smp = std.heap.smp_allocator;
    const cwd = std.Io.Dir.cwd();
    const part_path = try std.fmt.allocPrint(smp, "{s}.part", .{dest});
    defer smp.free(part_path);
    const parts_path = try std.fmt.allocPrint(smp, "{s}.parts", .{dest});
    defer smp.free(parts_path);

    const n_chunks: usize = @intCast((total_bytes + download_chunk_bytes - 1) / download_chunk_bytes);
    const bitmap = try smp.alloc(u8, n_chunks);
    defer smp.free(bitmap);
    @memset(bitmap, 0);

    var initial_done: u64 = 0;
    if (fileExists(io, part_path)) {
        if (cwd.readFileAlloc(io, parts_path, smp, .limited(4 * 1024 * 1024))) |saved| {
            defer smp.free(saved);
            if (saved.len == n_chunks) {
                @memcpy(bitmap, saved);
                for (0..n_chunks) |c| {
                    if (bitmap[c] != 0) {
                        const start: u64 = @as(u64, c) * download_chunk_bytes;
                        const end: u64 = @min(total_bytes - 1, start + download_chunk_bytes - 1);
                        initial_done += end - start + 1;
                    }
                }
            }
        } else |_| {}
    } else {
        try cwd.writeFile(io, .{ .sub_path = part_path, .data = "" });
    }

    var out_file = try cwd.openFile(io, part_path, .{ .mode = .read_write });
    var file_open = true;
    defer if (file_open) out_file.close(io);

    const n_workers: usize = @min(threads, n_chunks);
    var ctx = ParallelDownloadCtx{
        .io = io,
        .url = url,
        .parts_path = parts_path,
        .out_file = out_file,
        .total_bytes = total_bytes,
        .n_chunks = n_chunks,
        .bitmap = bitmap,
        .next_chunk = std.atomic.Value(usize).init(0),
        .bytes_done = std.atomic.Value(u64).init(initial_done),
        .workers_done = std.atomic.Value(u32).init(0),
        .failed = std.atomic.Value(u32).init(0),
        .file_lock = std.atomic.Value(u32).init(0),
    };

    const t0 = std.Io.Clock.awake.now(io);
    var worker_threads: [32]std.Thread = undefined;
    var spawned: usize = 0;
    errdefer {
        ctx.failed.store(1, .release);
        for (worker_threads[0..spawned]) |*th| th.join();
    }
    for (0..n_workers) |wi| {
        worker_threads[wi] = try std.Thread.spawn(.{}, downloadChunkWorker, .{&ctx});
        spawned += 1;
    }

    var dl_tick: usize = 0;
    while (ctx.workers_done.load(.acquire) < n_workers) {
        Sleep(250);
        dl_tick += 1;
        const done = ctx.bytes_done.load(.acquire);
        const dt = @max(0.05, @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) * 1e-9);
        const session_bytes = done -| initial_done;
        const speed_bps = @as(f64, @floatFromInt(session_bytes)) / dt;
        const speed_mibs = speed_bps / (1024.0 * 1024.0);
        const rem_bytes = total_bytes -| done;
        const eta_s: u64 = if (speed_bps > 1024.0) @intFromFloat(@as(f64, @floatFromInt(rem_bytes)) / speed_bps) else 0;
        ui.updateDownload(done, total_bytes, speed_mibs, eta_s, dl_tick);
    }
    for (worker_threads[0..spawned]) |*th| th.join();
    out_file.close(io);
    file_open = false;

    if (ctx.failed.load(.acquire) != 0) {
        ui.printErr("download failed for {s} (partial saved in {s}; re-run to resume)", .{ dest, part_path });
        return error.DownloadFailed;
    }

    const total_dt = @max(0.05, @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) * 1e-9);
    const avg_mibs = @as(f64, @floatFromInt(total_bytes -| initial_done)) / (total_dt * 1024.0 * 1024.0);
    ui.finishDownload(total_bytes, avg_mibs, total_dt);

    const part_z = try smp.alloc(u8, part_path.len + 1);
    defer smp.free(part_z);
    @memcpy(part_z[0..part_path.len], part_path);
    part_z[part_path.len] = 0;

    const dest_z = try smp.alloc(u8, dest.len + 1);
    defer smp.free(dest_z);
    @memcpy(dest_z[0..dest.len], dest);
    dest_z[dest.len] = 0;

    const parts_z = try smp.alloc(u8, parts_path.len + 1);
    defer smp.free(parts_z);
    @memcpy(parts_z[0..parts_path.len], parts_path);
    parts_z[parts_path.len] = 0;

    if (MoveFileExA(@ptrCast(part_z.ptr), @ptrCast(dest_z.ptr), 1) == 0) {
        std.debug.print("error: failed to rename {s} -> {s}\n", .{ part_path, dest });
        return error.DownloadFailed;
    }
    _ = DeleteFileA(@ptrCast(parts_z.ptr));
}

fn downloadFile(io: std.Io, dest: []const u8, url: []const u8, expected_bytes: u64, label: []const u8) !void {
    if (std.fs.path.dirname(dest)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    if (std.Io.Dir.cwd().statFile(io, dest, .{})) |st| {
        if (expected_bytes > 0 and st.size == expected_bytes) return;
    } else |_| {}
    ui.printDownloadStart(label, dest);
    try downloadFileParallel(io, dest, url, expected_bytes, default_download_threads);
}

fn fileExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn pullModels(io: std.Io, alloc: std.mem.Allocator, args: []const [:0]const u8, out: *std.Io.Writer) !void {
    var dir: []const u8 = "models";
    var no_vision = false;
    var want_pi_lora = false;
    var want_dflash = false;
    var threads: usize = default_download_threads;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const k = args[i];
        if (eq(k, "--no-vision")) {
            no_vision = true;
        } else if (eq(k, "--pi-lora")) {
            want_pi_lora = true;
        } else if (eq(k, "--dflash")) {
            want_dflash = true;
        } else if (eq(k, "--dir")) {
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            dir = args[i];
        } else if (eq(k, "--threads") or eq(k, "-j")) {
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            try out.print("Unknown pull option: {s}\nUsage: kestrel pull [--dir <path>] [--threads <1..32>] [--no-vision] [--pi-lora] [--dflash]\n", .{k});
            try out.flush();
            return error.UnknownOption;
        }
    }

    try std.Io.Dir.cwd().createDirPath(io, dir);

    const files = &pull_files;

    var total_files: usize = 0;
    for (files) |f| {
        if (no_vision and f.is_vision) continue;
        if (f.is_pi_lora and !want_pi_lora) continue;
        if (f.is_dflash and !want_dflash) continue;
        total_files += 1;
    }

    try out.print("\n{s}kestrel pull{s}  {s}·{s}  {s}{s}\\{s}  {s}·  {d} files · {d} threads{s}\n\n", .{ ui.a(ui.bcyn), ui.a(ui.rst), ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.wht), dir, ui.a(ui.rst), ui.a(ui.gry), total_files, @max(@as(usize, 1), @min(@as(usize, 32), threads)), ui.a(ui.rst) });
    try out.flush();

    var idx: usize = 0;
    for (files) |f| {
        if (no_vision and f.is_vision) continue;
        if (f.is_pi_lora and !want_pi_lora) continue;
        if (f.is_dflash and !want_dflash) continue;
        idx += 1;
        const dest = try std.fs.path.join(alloc, &.{ dir, f.name });
        defer alloc.free(dest);
        if (std.fs.path.dirname(dest)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }

        if (std.Io.Dir.cwd().statFile(io, dest, .{})) |st| {
            if ((f.expected_bytes > 0 and st.size == f.expected_bytes) or (f.expected_bytes == 0 and f.min_bytes > 0 and st.size >= f.min_bytes)) {
                try out.print("  {s}✓{s} {s}[{d}/{d}]{s} {s}{s}{s}  {s}·  already downloaded ({d:.2} GiB){s}\n", .{
                    ui.a(ui.bgrn), ui.a(ui.rst), ui.a(ui.gry), idx, total_files, ui.a(ui.rst),
                    ui.a(ui.wht), f.name, ui.a(ui.rst), ui.a(ui.gry),
                    @as(f64, @floatFromInt(st.size)) / (1024.0 * 1024.0 * 1024.0), ui.a(ui.rst),
                });
                try out.flush();
                continue;
            }
        } else |_| {}

        try out.print("  {s}↓{s} {s}[{d}/{d}]{s} {s}{s}{s}  {s}·  {s}{s}\n", .{ ui.a(ui.bcyn), ui.a(ui.rst), ui.a(ui.gry), idx, total_files, ui.a(ui.rst), ui.a(ui.wht), f.name, ui.a(ui.rst), ui.a(ui.gry), f.label, ui.a(ui.rst) });
        try out.flush();
        try downloadFileParallel(io, dest, f.url, f.expected_bytes, threads);
        try out.writeAll("\n");
        try out.flush();
    }

    try out.print("\n  {s}✓{s} {s}Ready in {s}\\{s}  {s}·  start with{s} {s}kestrel serve --mtp{s}\n", .{ ui.a(ui.bgrn), ui.a(ui.rst), ui.a(ui.wht), dir, ui.a(ui.rst), ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.bcyn), ui.a(ui.rst) });
    try out.flush();
}

const Options = struct {
    model: []const u8 = default_model,
    ple: []const u8 = default_ple,
    mmproj: ?[]const u8 = null,
    dflash: ?[]const u8 = null,
    dflash_k: usize = 4,
    mtp: bool = false,
    mtp_k: usize = 3,
    loras: [8][]const u8 = undefined,
    n_loras: usize = 0,
    pi_lora: bool = false,
    pi_lora_scale: f32 = 1.0,
    context: ?usize = null,
    experts: usize = g.layers * g.experts,
    new_tokens: ?usize = null,
    prompt_tokens: usize = bench_mod.default_prompt_tokens,
    bench_full: bool = false,
    port: u16 = 8080,
    prompt: ?[]const u8 = null,
    raw: bool = false,
    thinking: bool = false,
    pin: bool = true,
    usm: bool = true,
    gpu_qsa: bool = true,
    think_budget: usize = 0,
    ram_cap_gb: usize = 0,
    l2_ram_gb: ?usize = null,
    vram_cap_mb: usize = 0,
    gpu_index: ?usize = null,
    kv_mode: ?sealkv.Mode = null,
    profile: bool = false,
    batched_decode_opt: ?bool = null,
    top: usize = 10,
    temp: ?f32 = null,
    think_temp: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
    cjk_guard: ?tok.CjkGuard = null,

    fn parse(args: []const [:0]const u8) !Options {
        var opt: Options = .{};
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const k = args[i];
            if (eq(k, "--raw")) {
                opt.raw = true;
            } else if (eq(k, "--thinking")) {
                opt.thinking = true;
            } else if (eq(k, "--no-pin")) {
                opt.pin = false;
            } else if (eq(k, "--usm-moe")) {
                opt.usm = true;
            } else if (eq(k, "--no-usm-moe")) {
                opt.usm = false;
            } else if (eq(k, "--no-gpu-qsa")) {
                opt.gpu_qsa = false;
            } else if (eq(k, "--kvq")) {

            } else if (eq(k, "--profile")) {
                opt.profile = true;
            } else if (eq(k, "--batched-decode")) {
                opt.batched_decode_opt = true;
            } else if (eq(k, "--imm-decode")) {
                opt.batched_decode_opt = false;
            } else if (eq(k, "--no-cjk-guard")) {
                opt.cjk_guard = .off;
            } else if (eq(k, "--pi-lora")) {
                opt.pi_lora = true;
            } else if (eq(k, "--full")) {
                opt.bench_full = true;
            } else if (eq(k, "--16k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 16384;
            } else if (eq(k, "--32k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 32768;
            } else if (eq(k, "--64k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 65536;
            } else if (eq(k, "--128k")) {
                opt.bench_full = false;
                opt.prompt_tokens = 131072;
            } else if (eq(k, "--mtp")) {
                opt.mtp = true;
            } else if (eq(k, "--dflash")) {
                if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "--")) {
                    i += 1;
                    opt.dflash = args[i];
                } else {
                    opt.dflash = "auto";
                }
            } else {
                i += 1;
                if (i == args.len) return error.MissingOptionValue;
                const v = args[i];
                if (eq(k, "--model")) opt.model = v else if (eq(k, "--ple")) opt.ple = v else if (eq(k, "--mmproj")) opt.mmproj = v else if (eq(k, "--lora")) {
                    if (opt.n_loras >= opt.loras.len) return error.TooManyLoras;
                    opt.loras[opt.n_loras] = v;
                    opt.n_loras += 1;
                } else if (eq(k, "--pi-lora-scale")) {
                    opt.pi_lora = true;
                    opt.pi_lora_scale = try std.fmt.parseFloat(f32, v);
                } else if (eq(k, "--dflash-k")) opt.dflash_k = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--mtp-k")) {
                    opt.mtp = true;
                    opt.mtp_k = try std.fmt.parseInt(usize, v, 10);
                } else if (eq(k, "--prompt")) opt.prompt = v else if (eq(k, "--prompt-tokens")) {
                    opt.bench_full = false;
                    opt.prompt_tokens = try std.fmt.parseInt(usize, v, 10);
                } else if (eq(k, "--preset")) {
                    const pr = try bench_mod.Preset.parse(v);
                    if (pr == .full) {
                        opt.bench_full = true;
                    } else {
                        opt.bench_full = false;
                        opt.prompt_tokens = pr.promptTokens();
                    }
                } else if (eq(k, "--ctx")) opt.context = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--tokens")) opt.new_tokens = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--expert-slots")) opt.experts = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--port")) opt.port = try std.fmt.parseInt(u16, v, 10) else if (eq(k, "--think-budget")) opt.think_budget = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--ram-cap")) opt.ram_cap_gb = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--l2-ram-gb")) opt.l2_ram_gb = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--vram-cap-mb")) opt.vram_cap_mb = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--gpu")) opt.gpu_index = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--kv")) opt.kv_mode = try sealkv.Mode.parse(v) else if (eq(k, "--top")) opt.top = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--temp")) opt.temp = try std.fmt.parseFloat(f32, v) else if (eq(k, "--think-temp")) opt.think_temp = try std.fmt.parseFloat(f32, v) else if (eq(k, "--top-p")) opt.top_p = try std.fmt.parseFloat(f32, v) else if (eq(k, "--top-k")) opt.top_k = try std.fmt.parseInt(usize, v, 10) else if (eq(k, "--min-p")) opt.min_p = try std.fmt.parseFloat(f32, v) else if (eq(k, "--presence-penalty")) opt.presence_penalty = try std.fmt.parseFloat(f32, v) else if (eq(k, "--cjk-guard")) opt.cjk_guard = try tok.CjkGuard.parse(v) else return error.UnknownOption;
            }
        }
        return opt;
    }
};

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn infer(init: std.process.Init, command: []const u8, opt_in: Options, out: *std.Io.Writer) !void {
    const io = init.io;
    const alloc = std.heap.smp_allocator;
    var opt = opt_in;
    if (opt.model.len == 0 and opt.ple.len == 0) {
        // Auto-detect Ora 3.5bpw weights only (all legacy ISTA-DASLab / Unsloth files are ignored).
        if (fileExists(io, auto_model_path) and fileExists(io, auto_ple_path)) {
            opt.model = auto_model_path;
            opt.ple = auto_ple_path;
            if (opt.mmproj == null and fileExists(io, auto_mmproj_path)) {
                opt.mmproj = auto_mmproj_path;
            }
        }
    }
    if (opt.model.len == 0 or opt.ple.len == 0) {
        ui.printErr("no model found. Run `kestrel pull` first, or pass --model and --ple.", .{});
        return error.MissingModelPath;
    }
    if ((eq(command, "run") or eq(command, "logits")) and opt.prompt == null) return error.MissingPrompt;
    var lora_specs_buf: [9][]const u8 = undefined;
    var n_lora_specs: usize = 0;
    var pi_spec_owned: ?[]u8 = null;
    defer if (pi_spec_owned) |p| alloc.free(p);
    if (opt.pi_lora) {
        if (!fileExists(io, lora_mod.pi_lora_path)) {
            try downloadFile(io, lora_mod.pi_lora_path, lora_mod.pi_lora_url, lora_mod.pi_lora_expected_bytes, "AtomicChat Pi-LoRA F16 (~201 KiB)");
        }
        if (@abs(opt.pi_lora_scale - 1.0) > 1e-6) {
            pi_spec_owned = try std.fmt.allocPrint(alloc, "{s}:{d:.4}", .{ lora_mod.pi_lora_path, opt.pi_lora_scale });
            lora_specs_buf[n_lora_specs] = pi_spec_owned.?;
        } else {
            lora_specs_buf[n_lora_specs] = lora_mod.pi_lora_path;
        }
        n_lora_specs += 1;
    }
    for (opt.loras[0..opt.n_loras]) |ls| {
        lora_specs_buf[n_lora_specs] = ls;
        n_lora_specs += 1;
    }

    if (opt.dflash) |dfp| {
        if (eq(dfp, "auto")) {
            if (fileExists(io, auto_dflash_path ++ "\\model.safetensors")) {
                opt.dflash = auto_dflash_path;
            } else if (fileExists(io, "..\\dflash2\\model.safetensors")) {
                opt.dflash = "..\\dflash2";
            } else {
                try downloadFile(io, auto_dflash_path ++ "\\config.json", dflash_config_url, dflash_config_bytes, "DFlash2 config");
                try downloadFile(io, auto_dflash_path ++ "\\model.safetensors", dflash_model_url, dflash_model_bytes, "DFlash2 draft BF16 (~754 MiB)");
                opt.dflash = auto_dflash_path;
            }
        }
    }

    const lock = try InstanceLock.acquire();
    defer lock.release();
    const load_begin = std.Io.Clock.awake.now(io);
    const reserve_df: usize = if (opt.dflash != null) 260 else if (opt.mtp) 96 else 0;
    const engine = try Engine.initExLora(io, alloc, opt.model, opt.ple, opt.context, opt.experts, opt.pin, opt.usm, opt.l2_ram_gb, opt.vram_cap_mb, reserve_df, opt.gpu_index, opt.kv_mode, lora_specs_buf[0..n_lora_specs]);
    defer engine.deinit();
    engine.qsa_gpu = opt.gpu_qsa;
    engine.profile_detail = opt.profile;
    if (opt.batched_decode_opt) |bd| engine.prefer_batched_decode = bd;
    engine.sampling = .{
        .think_budget = opt.think_budget,
        .temp = opt.temp,
        .think_temp = opt.think_temp,
        .top_p = opt.top_p,
        .top_k = opt.top_k,
        .min_p = opt.min_p,
        .presence_penalty = opt.presence_penalty,
        .cjk_guard = opt.cjk_guard,
    };
    engine.setRamCapGb(opt.ram_cap_gb);
    if (opt.mmproj) |mp| {
        engine.vision = try @import("vision.zig").Vision.init(io, alloc, mp, &engine.device);
    }
    if (opt.dflash) |dfp| {
        engine.dflash_k = @max(2, @min(opt.dflash_k, 8));
        try engine.loadDflash(dfp);
    } else if (opt.mtp) {
        const ok = try engine.enableMtp(opt.mtp_k);
        if (!ok) {
            ui.printWarn("--mtp requested, but pack has no blk.40 MTP weights; using standard decode", .{});
        }
    }
    ui.printStartupCard(.{
        .version = bench_mod.version,
        .model_name = "Qwen4-35B-A3B-Ora-3.5bpw",
        .gpu_name = std.mem.sliceTo(&engine.device.driver.props.name, 0),
        .vram_used_mib = @as(f64, @floatFromInt(engine.device.vram)) / (1024.0 * 1024.0),
        .vram_total_mib = @as(f64, @floatFromInt(engine.device.driver.vram_total_bytes)) / (1024.0 * 1024.0),
        .kv_mode = engine.kv_mode.name(),
        .ctx = engine.context,
        .l1_slots = engine.expert_slots,
        .l2_slots = if (engine.l2_ready) engine.l2_cache.capacity else 0,
        .total_experts = g.layers * g.experts,
        .l2_ram_gib = if (engine.l2_ready) @as(f64, @floatFromInt(engine.l2_cache.pool_bytes)) / (1024.0 * 1024.0 * 1024.0) else 0.0,
        .ple_mib = engine.ple_cache.data.len / (1024 * 1024),
        .has_vision = engine.vision != null,
        .has_mtp = engine.mtp != null,
        .mtp_k = engine.mtp_k,
        .has_dflash = engine.dflash != null,
        .dflash_k = engine.dflash_k,
        .lora_count = n_lora_specs,
        .load_secs = generate.seconds(io, load_begin),
    });
    if (eq(command, "verify")) {
        const test_text = opt.prompt orelse "The capital of France is Paris. In mathematics, the Pythagorean theorem states that a^2 + b^2 = c^2 for any right triangle.";
        const input = try engine.tokenizer.encode(alloc, test_text, false);
        defer alloc.free(input);

        const cmp = struct {
            fn report(w: *std.Io.Writer, label: []const u8, words: []const []const u8, ref: []const f32, got: []const f32, n_tok: usize) !void {
                var r_top: u32 = 0;
                var g_top: u32 = 0;
                for (ref[1..], 1..) |v, tid| if (v > ref[r_top]) { r_top = @intCast(tid); };
                for (got[1..], 1..) |v, tid| if (v > got[g_top]) { g_top = @intCast(tid); };
                var max_diff: f32 = 0.0;
                var dot: f64 = 0.0;
                var n1: f64 = 0.0;
                var n2: f64 = 0.0;
                for (ref, got) |a, b_val| {
                    const d = @abs(a - b_val);
                    if (d > max_diff) max_diff = d;
                    dot += @as(f64, a) * @as(f64, b_val);
                    n1 += @as(f64, a) * @as(f64, a);
                    n2 += @as(f64, b_val) * @as(f64, b_val);
                }
                const cos = if (n1 > 0 and n2 > 0) dot / (@sqrt(n1) * @sqrt(n2)) else 0.0;
                const ok = cos > 0.999 and r_top == g_top;
                try w.print("  {s}{s}{s} {s}{s:<14}{s}  cos {s}{d:.6}{s}  {s}·  max_diff {d:.4}  ·  {d} tok  ·  top1 {s}{s}\n", .{
                    ui.a(if (ok) ui.bgrn else ui.bred), if (ok) "✓" else "✕", ui.a(ui.rst),
                    ui.a(ui.wht), label, ui.a(ui.rst),
                    ui.a(if (ok) ui.bgrn else ui.bred), cos, ui.a(ui.rst),
                    ui.a(ui.gry), max_diff, n_tok, words[g_top], ui.a(ui.rst),
                });
            }
        };

        try engine.reset();
        engine.setUsmActive(false);
        for (input, 0..) |id, idx| try engine.forward(id, idx + 1 == input.len);
        const ref_logits = try alloc.dupe(f32, engine.logits);
        defer alloc.free(ref_logits);

        try engine.reset();
        engine.setUsmActive(true);
        for (input, 0..) |id, idx| try engine.forward(id, idx + 1 == input.len);
        const hyb_logits = try alloc.dupe(f32, engine.logits);
        defer alloc.free(hyb_logits);
        try cmp.report(out, "gpu vs hybrid", engine.tokenizer.words, ref_logits, hyb_logits, input.len);

        try engine.reset();
        try engine.forwardPrefillBatch(input, true);
        try cmp.report(out, "gpu vs batch ", engine.tokenizer.words, ref_logits, engine.logits, input.len);
        try cmp.report(out, "hyb vs batch ", engine.tokenizer.words, hyb_logits, engine.logits, input.len);

        try engine.reset();
        try engine.forwardPrefillMacro(input, true);
        try cmp.report(out, "gpu vs macro ", engine.tokenizer.words, ref_logits, engine.logits, input.len);
        try cmp.report(out, "hyb vs macro ", engine.tokenizer.words, hyb_logits, engine.logits, input.len);

        if (engine.dflash != null and input.len >= 8) {
            // Test verifyBlock + commitVerify (including Split-K SealKV at >256 ctx and partial rollback!)
            const prefix_len = input.len - 4;
            const tail = input[prefix_len..];
            try engine.reset();
            try engine.forwardPrefillBatch(input[0..prefix_len], false);
            try engine.verifyBlockFullLogits(tail);
            const v_last = engine.verify_logits_host.?[3 * g.vocab ..][0..g.vocab];
            try cmp.report(out, "gpu vs vblk  ", engine.tokenizer.words, ref_logits, v_last, input.len);

            // Long-context (>300 tokens) Split-K SealKV verify + rollback parity test
            var long_toks = try alloc.alloc(u32, 320);
            defer alloc.free(long_toks);
            for (0..long_toks.len) |idx| long_toks[idx] = input[idx % input.len];
            try engine.reset();
            try engine.forwardPrefillBatch(long_toks[0..314], false);
            for (long_toks[314..317], 0..) |tid, k| try engine.forward(tid, k == 2);
            const ref_long = try alloc.dupe(f32, engine.logits);
            defer alloc.free(ref_long);

            // Verify 4 tokens [314..318], commit only 2 [314,315] (forces GDN+PLE rollback + SealKV partial commit), then verify [316]
            try engine.reset();
            try engine.forwardPrefillBatch(long_toks[0..314], false);
            try engine.verifyBlockFullLogits(long_toks[314..318]);
            try engine.commitVerify(2, 4, 314, long_toks[314..318]);
            try engine.verifyBlockFullLogits(long_toks[316..320]);
            const got_long = engine.verify_logits_host.?[0..g.vocab];
            try cmp.report(out, "splitk+rb    ", engine.tokenizer.words, ref_long, got_long, 317);
        }

        const d_gpu = try engine.runSingleDiag(input, false);
        const d_hyb = try engine.runSingleDiag(input, true);
        const cos_fn = struct {
            fn calc(a: []const f32, b: []const f32) f64 {
                var dot: f64 = 0; var n1: f64 = 0; var n2: f64 = 0;
                for (a, b) |x, y| { dot += @as(f64, x) * y; n1 += @as(f64, x) * x; n2 += @as(f64, y) * y; }
                return if (n1 > 0 and n2 > 0) dot / (@sqrt(n1) * @sqrt(n2)) else 0.0;
            }
        }.calc;
        try out.print("  {s}·{s} {s}L0(GDN) hc={d:.6} attn={d:.6} moe={d:.6}  ·  L3(QSA) hc={d:.6} attn={d:.6} moe={d:.6}{s}\n", .{ ui.a(ui.gry), ui.a(ui.rst), ui.a(ui.gry),
            cos_fn(&d_gpu.hc_in[0], &d_hyb.hc_in[0]),
            cos_fn(&d_gpu.attn[0], &d_hyb.attn[0]),
            cos_fn(&d_gpu.moe[0], &d_hyb.moe[0]),
            cos_fn(&d_gpu.hc_in[1], &d_hyb.hc_in[1]),
            cos_fn(&d_gpu.attn[1], &d_hyb.attn[1]),
            cos_fn(&d_gpu.moe[1], &d_hyb.moe[1]),
            ui.a(ui.rst),
        });

        try out.flush();
        return;
    }
    if (eq(command, "serve")) {
        update_check.spawnAsync(io, bench_mod.version);
        try engine.preloadExperts();
        return server.serve(io, alloc, engine, opt.port);
    }
    if (eq(command, "logits")) {
        const input = try engine.tokenizer.encode(alloc, opt.prompt.?, false);
        defer alloc.free(input);
        try engine.reset();
        for (input, 0..) |id, i| try engine.forward(id, i + 1 == input.len);
        var order: [16]u32 = undefined;
        const n = @min(opt.top, order.len);
        for (0..n) |slot| {
            var best: ?u32 = null;
            for (engine.logits, 0..) |value, id| {
                var taken = false;
                for (order[0..slot]) |seen| taken = taken or seen == id;
                if (!taken and (best == null or value > engine.logits[best.?])) best = @intCast(id);
            }
            order[slot] = best.?;
            try out.print("TOP {d} {d:.6} [{s}]\n", .{ order[slot], engine.logits[order[slot]], engine.tokenizer.words[order[slot]] });
        }
        try out.flush();
        return;
    }
    if (eq(command, "bench")) {
        const dec_toks = opt.new_tokens orelse bench_mod.default_decode_tokens;
        if (opt.bench_full) {
            return bench_mod.runFull(io, engine, alloc, dec_toks, out);
        }
        return bench_mod.run(io, engine, alloc, opt.prompt_tokens, dec_toks, out);
    }
    if (engine.all_experts_resident) try engine.preloadExperts();
    const text = opt.prompt orelse return error.MissingPrompt;
    const input = if (opt.raw)
        try engine.tokenizer.encode(alloc, text, false)
    else
        try chat.prompt(alloc, &engine.tokenizer, &.{.{ .role = "user", .content = text }}, opt.thinking);
    defer alloc.free(input);
    var run_cfg: generate.SampleConfig = if (opt.thinking)
        .{ .temperature = 0.6, .think_temperature = 0.9, .top_p = 0.95, .min_p = 0.0, .top_k = 20, .presence_penalty = 0.5, .think_budget = opt.think_budget, .start_in_think = true }
    else
        .{ .temperature = 0.7, .top_p = 0.80, .min_p = 0.0, .top_k = 20, .presence_penalty = 1.5 };
    if (opt.temp) |v| {
        run_cfg.temperature = v;
        if (v <= 0.0 and opt.think_temp == null) run_cfg.think_temperature = null;
    }
    if (opt.think_temp) |v| run_cfg.think_temperature = if (v < 0.0) null else v;
    if (opt.top_p) |v| run_cfg.top_p = v;
    if (opt.top_k) |v| run_cfg.top_k = v;
    if (opt.min_p) |v| run_cfg.min_p = v;
    if (opt.presence_penalty) |v| run_cfg.presence_penalty = v;
    run_cfg.cjk_guard = opt.cjk_guard orelse .auto;
    if (run_cfg.cjk_guard == .auto) run_cfg.ban_cjk = !tok.textRequestsCjk(text);
    const RunStream = struct {
        out: *std.Io.Writer,
        in_think: bool,
        started: bool = false,
        skip_leading_ws: bool = false,

        fn onPiece(ctx: *anyopaque, piece: []const u8) anyerror!void {
            if (piece.len == 0) return;
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.started) {
                self.started = true;
                ui.clearLine();
                try self.out.writeAll("\n");
                if (self.in_think) {
                    try self.out.print("{s}think{s}\n{s}", .{ ui.a(ui.cyn), ui.a(ui.rst), ui.a(ui.gry) });
                }
            }
            if (self.in_think) {
                if (std.mem.indexOf(u8, piece, "</think>")) |pos| {
                    if (pos > 0) try self.out.writeAll(piece[0..pos]);
                    try self.out.print("{s}\n\n", .{ui.a(ui.rst)});
                    self.in_think = false;
                    const after = std.mem.trimStart(u8, piece[pos + "</think>".len ..], " \r\n\t");
                    if (after.len > 0) {
                        try self.out.writeAll(after);
                    } else {
                        self.skip_leading_ws = true;
                    }
                    try self.out.flush();
                    return;
                }
            } else if (self.skip_leading_ws) {
                const trimmed = std.mem.trimStart(u8, piece, " \r\n\t");
                if (trimmed.len == 0) return;
                self.skip_leading_ws = false;
                try self.out.writeAll(trimmed);
                try self.out.flush();
                return;
            }
            try self.out.writeAll(piece);
            try self.out.flush();
        }
    };
    var stream_ctx: RunStream = .{
        .out = out,
        .in_think = opt.thinking and !opt.raw,
    };
    const result = try generate.runEx(io, engine, alloc, input, opt.new_tokens orelse 32, run_cfg, .{
        .ctx = &stream_ctx,
        .on_piece = RunStream.onPiece,
    });
    defer result.deinit(alloc);
    if (stream_ctx.in_think) try out.writeAll(ui.a(ui.rst));
    try out.writeAll("\n\n");
    try out.flush();
    ui.printTurnDone(
        result.input_tokens,
        result.reused_tokens,
        result.prefill_secs,
        result.generated,
        result.decode_secs,
        result.spec_al,
        0,
        result.reason,
    );
}

pub fn main(init: std.process.Init) !void {
    ui.init();
    const io = init.io;
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    var stdout = std.Io.File.stdout().writer(io, &.{});
    const out = &stdout.interface;
    const command = if (args.len > 1) args[1] else "help";
    if (eq(command, "version") or eq(command, "--version") or eq(command, "-V")) {
        try out.print("{s}kestrel{s} {s}{s}{s}\n", .{ ui.a(ui.bld), ui.a(ui.rst), ui.a(ui.bcyn), bench_mod.version, ui.a(ui.rst) });
        try out.flush();
        return;
    } else if (std.mem.eql(u8, command, "probe") and args.len == 2) {
        try gpu.probe(out);
    } else if (std.mem.eql(u8, command, "pull")) {
        try pullModels(io, alloc, args[2..], out);
    } else if (std.mem.eql(u8, command, "download") and args.len >= 4) {
        var dl_threads: usize = default_download_threads;
        var di: usize = 4;
        while (di < args.len) : (di += 1) {
            if ((eq(args[di], "--threads") or eq(args[di], "-j")) and di + 1 < args.len) {
                di += 1;
                dl_threads = try std.fmt.parseInt(usize, args[di], 10);
            } else {
                return error.UnknownOption;
            }
        }
        try out.print("Downloading {s} -> {s} ({d} threads)...\n", .{ args[2], args[3], dl_threads });
        try out.flush();
        try downloadFileParallel(io, args[3], args[2], 0, dl_threads);
    } else if (std.mem.eql(u8, command, "inspect") and args.len == 4) {
        try pack.inspect(io, alloc, args[2], args[3], out);
    } else if (std.mem.eql(u8, command, "pack") and args.len >= 5) {
        var emode: pack.ExpertMode = .compact;
        var lora_spec: ?[]const u8 = null;
        var i: usize = 5;
        while (i < args.len) : (i += 2) {
            if (i + 1 >= args.len) return error.MissingOptionValue;
            if (eq(args[i], "--experts")) {
                emode = try pack.ExpertMode.parse(args[i + 1]);
            } else if (eq(args[i], "--lora")) {
                lora_spec = args[i + 1];
            } else return error.UnknownOption;
        }
        try pack.writeEx(io, alloc, args[2], args[3], args[4], emode, lora_spec, out);
    } else if (std.mem.eql(u8, command, "apply-lora") and args.len == 5) {
        try pack.applyLora(io, alloc, args[2], args[3], args[4], out);
    } else if (std.mem.eql(u8, command, "tokenize") and args.len == 4) {
        var file = try gguf.GgufFile.open(io, alloc, args[2]);
        defer file.close();
        try g.validateTrunk(&file);
        var tokenizer = try tok.Tokenizer.init(alloc, &file);
        defer tokenizer.deinit();
        const ids = try tokenizer.encode(alloc, args[3], false);
        defer alloc.free(ids);
        try out.print("{any}\n", .{ids});
    } else if (std.mem.eql(u8, command, "syncbench")) {
        const opt = try Options.parse(args[2..]);
        if (opt.model.len == 0 or opt.ple.len == 0) {
            std.debug.print("error: syncbench requires --model <model.kestrel> --ple <ple-shard.gguf>\n", .{});
            return error.MissingModelPath;
        }
        const lock = try InstanceLock.acquire();
        defer lock.release();
        const engine = try Engine.init(io, alloc, opt.model, opt.ple, 256, opt.experts, false, false, opt.l2_ram_gb orelse 14, opt.vram_cap_mb, 0);
        defer engine.deinit();
        const begin = std.Io.Clock.awake.now(io);
        for (0..500) |_| {
            try engine.device.driver.fillZero(engine.device.driver.imm_compute, engine.gdn_state, 64);
            try engine.device.driver.syncImm();
        }
        const secs = generate.seconds(io, begin);
        try out.print("syncbench: {d:.3} ms per fill+sync\n", .{secs * 1000 / 500});
        var x: [8192]f32 = @splat(0);
        const y = try alloc.alloc(f32, 248320);
        defer alloc.free(y);
        @memset(y, 0);
        const cases = .{
            .{ "ffn_down", engine.layers[0].ffn.down, 8192, 256 },
            .{ "ffn_up", engine.layers[0].ffn.up, 256, 8192 },
            .{ "gdn_qkv", engine.layers[0].attention.gdn.qkv, 2048, 12288 },
            .{ "gdn_out", engine.layers[0].attention.gdn.output, 4096, 2048 },
            .{ "router", engine.layers[0].router, 2048, 256 },
            .{ "head", engine.output, 2048, 248320 },
        };
        inline for (cases) |c| {
            const m = c[1];
            const codec: gguf.GgmlType = @fromBackingInt(@intCast(m.codec));
            const reps = if (c[3] > 10000) 20 else 200;
            const t0 = std.Io.Clock.awake.now(io);
            for (0..reps) |_| try engine.device.matvec(m.memory, codec, x[0..c[2]], y[0..c[3]]);
            const dt = generate.seconds(io, t0) * 1000 / @as(f64, @floatFromInt(reps));
            try out.print("  {s}: {d:.3} ms, {d:.1} GB/s weights\n", .{ c[0], dt, @as(f64, @floatFromInt(@as(u64, @intCast(codec.rowBytes(c[2]))) * c[3])) / (dt * 1e6) });
        }
        try out.flush();
        return;
    } else if (std.mem.eql(u8, command, "run") or std.mem.eql(u8, command, "serve") or std.mem.eql(u8, command, "bench") or std.mem.eql(u8, command, "logits") or std.mem.eql(u8, command, "verify")) {
        const opt = Options.parse(args[2..]) catch |err| {
            try out.writeAll("Invalid options. Run `kestrel help` to see available flags.\n");
            try out.flush();
            return err;
        };
        try infer(init, command, opt, out);
    } else {
        try ui.printHelp(out, bench_mod.version);
        try out.flush();
        if (!std.mem.eql(u8, command, "help") and !std.mem.eql(u8, command, "--help") and !std.mem.eql(u8, command, "-h"))
            return error.InvalidArguments;
    }
    try out.flush();
}
test "Ora 3.5bpw pack, AtomicChat Pi-LoRA, and MTP option defaults" {
    try std.testing.expectEqualStrings("Qwen4-35B-A3B-Ora-3.5bpw.kestrel", pull_files[0].name);
    try std.testing.expectEqualStrings("Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf", pull_files[1].name);
    try std.testing.expectEqualStrings("mmproj-Qwen4-35B-A3B-BF16.gguf", pull_files[2].name);
    try std.testing.expectEqual(@as(u64, 205_792), lora_mod.pi_lora_expected_bytes);
    const opt_default = Options{};
    try std.testing.expect(!opt_default.mtp);
    try std.testing.expectEqual(@as(usize, 3), opt_default.mtp_k);
}

test "InstanceLock prevents concurrent kestrel GPU engine instances" {
    const first = try InstanceLock.acquire();
    defer first.release();
    try std.testing.expectError(error.AlreadyRunning, InstanceLock.acquire());
}

test {
    _ = @import("geometry.zig");
    _ = @import("kvq.zig");
    _ = @import("sealkv.zig");
    _ = @import("pack.zig");
    _ = @import("lora.zig");
    _ = @import("update_check.zig");
    _ = @import("quant_cpu.zig");
    _ = @import("generate.zig");
    _ = @import("gpu.zig");
    _ = @import("engine.zig");
    _ = @import("tokenizer.zig");
    _ = @import("chat.zig");
    _ = @import("server.zig");
    _ = @import("stream_parser.zig");
    _ = @import("ops.zig");
    _ = @import("sparse.zig");
    _ = @import("qsa.zig");
    _ = @import("expert_cache.zig");
    _ = @import("ui.zig");
}
