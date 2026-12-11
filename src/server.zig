const std = @import("std");
const Engine = @import("engine.zig").Engine;
const chat = @import("chat.zig");
const generate = @import("generate.zig");
const sp = @import("stream_parser.zig");
const tok = @import("tokenizer.zig");
const anthropic = @import("anthropic.zig");
const ui = @import("ui.zig");
const Io = std.Io;
extern "kernel32" fn Sleep(dwMilliseconds: u32) callconv(.winapi) void;

pub const default_model = "Qwen4-35B-A3B-Ora-3.5bpw";
var next_call_seq = std.atomic.Value(u64).init(1);
const json_hdr = &.{
    std.http.Header{ .name = "content-type", .value = "application/json" },
    std.http.Header{ .name = "access-control-allow-origin", .value = "*" },
};

pub const EngineLock = struct {
    state: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    pub fn tryLock(self: *EngineLock) bool {
        return self.state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null;
    }

    pub fn lock(self: *EngineLock) void {
        while (!self.tryLock()) {
            Sleep(2);
        }
    }

    pub fn unlock(self: *EngineLock) void {
        self.state.store(0, .release);
    }
};

pub fn rememberAssistantByContent(engine: *Engine, content: []const u8, output_ids: []const u32, had_thinking: bool) void {
    const trimmed = std.mem.trim(u8, content, " \r\n\t");
    if (trimmed.len < 8 or output_ids.len == 0) return;
    const h = std.hash.Wyhash.hash(0, trimmed);
    var kbuf: [24]u8 = undefined;
    const key = std.fmt.bufPrint(&kbuf, "txt:{x:0>16}", .{h}) catch return;
    engine.rememberAssistantTurn(key, output_ids, had_thinking);
}

pub fn lookupAssistantByContent(engine: *const Engine, content: []const u8) ?@import("engine.zig").AsstCacheEntry {
    const trimmed = std.mem.trim(u8, content, " \r\n\t");
    if (trimmed.len < 8) return null;
    const h = std.hash.Wyhash.hash(0, trimmed);
    var kbuf: [24]u8 = undefined;
    const key = std.fmt.bufPrint(&kbuf, "txt:{x:0>16}", .{h}) catch return null;
    return engine.lookupAssistantTurn(key);
}

var engine_lock: EngineLock = .{};
var active_conns = std.atomic.Value(u32).init(0);

const ConnCtx = struct {
    io: Io,
    alloc: std.mem.Allocator,
    engine: *Engine,
    stream: Io.net.Stream,
};

fn connWorker(ctx: ConnCtx) void {
    _ = active_conns.fetchAdd(1, .monotonic);
    defer _ = active_conns.fetchSub(1, .monotonic);
    defer ctx.stream.close(ctx.io);
    handle(ctx.io, ctx.alloc, ctx.engine, ctx.stream) catch |err| {
        switch (err) {
            error.ClientDisconnected => ui.printAbort(),
            error.WriteFailed, error.HttpConnectionClosing, error.BrokenPipe, error.ConnectionResetByPeer, error.EndOfStream => {},
            else => ui.printErr("connection: {s}", .{@errorName(err)}),
        }
    };
}

pub fn serve(io: Io, alloc: std.mem.Allocator, engine: *Engine, port: u16) !void {
    const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
    var server = try addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    ui.printServerReady(port, engine.context);
    while (true) {
        const stream = server.accept(io) catch |err| {
            ui.printErr("accept: {s}", .{@errorName(err)});
            continue;
        };
        if (std.Thread.spawn(.{}, connWorker, .{ConnCtx{ .io = io, .alloc = alloc, .engine = engine, .stream = stream }})) |th| {
            th.detach();
        } else |_| {
            connWorker(.{ .io = io, .alloc = alloc, .engine = engine, .stream = stream });
        }
    }
}

const ExtractedContent = struct {
    text: []const u8,
    image_counts: []const usize,
};

fn extractContent(a: std.mem.Allocator, engine: *Engine, val: std.json.Value, all_vis: *std.ArrayList(f32)) !ExtractedContent {
    return switch (val) {
        .string => |s| .{ .text = s, .image_counts = &.{} },
        .null => .{ .text = "", .image_counts = &.{} },
        .array => |arr| blk: {
            var out: std.ArrayList(u8) = .empty;
            var counts: std.ArrayList(usize) = .empty;
            var missing_mmproj = false;
            for (arr.items) |item| {
                if (item == .string) {
                    if (out.items.len > 0) try out.append(a, '\n');
                    try out.appendSlice(a, item.string);
                    continue;
                }
                if (item != .object) continue;
                const obj = item.object;
                if (obj.get("type")) |tv| {
                    if (tv == .string) {
                        if (std.mem.eql(u8, tv.string, "text") or std.mem.eql(u8, tv.string, "output_text")) {
                            if (obj.get("text")) |tx| if (tx == .string) {
                                if (out.items.len > 0) try out.append(a, '\n');
                                try out.appendSlice(a, tx.string);
                            };
                        } else if (std.mem.eql(u8, tv.string, "image_url") or std.mem.eql(u8, tv.string, "input_image") or std.mem.eql(u8, tv.string, "image")) {
                            var url_opt: ?[]const u8 = null;
                            if (obj.get("image_url")) |iu| {
                                if (iu == .string) url_opt = iu.string else if (iu == .object) {
                                    if (iu.object.get("url")) |uv| if (uv == .string) {
                                        url_opt = uv.string;
                                    };
                                }
                            } else if (obj.get("url")) |uv| {
                                if (uv == .string) url_opt = uv.string;
                            }
                            if (engine.vision) |vis| {
                                if (url_opt) |url| {
                                    const enc = try vis.encodeDataUri(a, url);
                                    try all_vis.appendSlice(a, enc.embeds);
                                    try counts.append(a, enc.n_tokens);
                                }
                            } else {
                                missing_mmproj = true;
                            }
                        }
                    }
                }
            }
            if (missing_mmproj) {
                if (out.items.len > 0) try out.append(a, '\n');
                try out.appendSlice(a, "[Note: An image was attached, pass --mmproj <mmproj-Qwen4-35B-A3B-BF16.gguf> to enable vision.]");
            }
            break :blk .{ .text = try out.toOwnedSlice(a), .image_counts = try counts.toOwnedSlice(a) };
        },
        else => .{ .text = try std.json.Stringify.valueAlloc(a, val, .{}), .image_counts = &.{} },
    };
}

fn extractReasoning(a: std.mem.Allocator, mo: std.json.ObjectMap) !?[]const u8 {
    const rv = mo.get("reasoning_content") orelse mo.get("reasoning") orelse return null;
    return switch (rv) {
        .string => |s| s,
        .null => null,
        .array => |arr| blk: {
            var out: std.ArrayList(u8) = .empty;
            for (arr.items) |item| {
                if (item == .string) {
                    try out.appendSlice(a, item.string);
                } else if (item == .object) {
                    if (item.object.get("text")) |tx| if (tx == .string) {
                        try out.appendSlice(a, tx.string);
                    };
                }
            }
            break :blk try out.toOwnedSlice(a);
        },
        else => null,
    };
}

const SseStreamer = struct {
    io: Io,
    engine: *Engine,
    base_hits: u64,
    base_misses: u64,
    start_ts: Io.Timestamp,
    alloc: std.mem.Allocator,
    writer: *std.Io.Writer,
    socket_writer: *std.Io.Writer,
    id: []const u8,
    created: i128,
    model: []const u8,
    parser: sp.Parser = undefined,
    sent_role: bool = false,
    tok_count: usize = 0,
    content_acc: std.ArrayList(u8) = .empty,

    fn initParser(self: *SseStreamer, start_in_think: bool, schemas: ?*const sp.ToolSchemaRegistry, call_prefix: []const u8) void {
        self.parser = sp.Parser.init(self.alloc, .{
            .ctx = self,
            .on_reasoning = onReasoning,
            .on_content = onContent,
            .on_tool_start = onToolStart,
            .on_tool_args = onToolArgs,
            .on_tool_end = onToolEnd,
        }, start_in_think, schemas, call_prefix);
    }

    fn writeChunk(self: *SseStreamer, json_payload: []const u8) !void {
        self.writer.print("data: {s}\n\n", .{json_payload}) catch return error.ClientDisconnected;
        self.writer.flush() catch return error.ClientDisconnected;
        self.socket_writer.flush() catch return error.ClientDisconnected;
    }

    fn onReasoning(ctx: *anyopaque, text: []const u8) anyerror!void {
        const self: *SseStreamer = @ptrCast(@alignCast(ctx));
        if (text.len == 0) return;
        const chunk = if (!self.sent_role) blk: {
            self.sent_role = true;
            break :blk try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{ .index = 0, .delta = .{ .role = "assistant", .reasoning_content = text }, .finish_reason = null }},
            }, .{});
        } else try std.json.Stringify.valueAlloc(self.alloc, .{
            .id = self.id,
            .object = "chat.completion.chunk",
            .created = self.created,
            .model = self.model,
            .choices = .{.{ .index = 0, .delta = .{ .reasoning_content = text }, .finish_reason = null }},
        }, .{});
        try self.writeChunk(chunk);
    }

    fn onContent(ctx: *anyopaque, text: []const u8) anyerror!void {
        const self: *SseStreamer = @ptrCast(@alignCast(ctx));
        if (text.len == 0) return;
        try self.content_acc.appendSlice(self.alloc, text);
        const chunk = if (!self.sent_role) blk: {
            self.sent_role = true;
            break :blk try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{ .index = 0, .delta = .{ .role = "assistant", .content = text }, .finish_reason = null }},
            }, .{});
        } else try std.json.Stringify.valueAlloc(self.alloc, .{
            .id = self.id,
            .object = "chat.completion.chunk",
            .created = self.created,
            .model = self.model,
            .choices = .{.{ .index = 0, .delta = .{ .content = text }, .finish_reason = null }},
        }, .{});
        try self.writeChunk(chunk);
    }

    fn onToolStart(ctx: *anyopaque, index: usize, call_id: []const u8, name: []const u8) anyerror!void {
        const self: *SseStreamer = @ptrCast(@alignCast(ctx));
        const chunk = if (!self.sent_role) blk: {
            self.sent_role = true;
            break :blk try std.json.Stringify.valueAlloc(self.alloc, .{
                .id = self.id,
                .object = "chat.completion.chunk",
                .created = self.created,
                .model = self.model,
                .choices = .{.{
                    .index = 0,
                    .delta = .{
                        .role = "assistant",
                        .tool_calls = .{.{
                            .index = index,
                            .id = call_id,
                            .type = "function",
                            .function = .{ .name = name, .arguments = "" },
                        }},
                    },
                    .finish_reason = null,
                }},
            }, .{});
        } else try std.json.Stringify.valueAlloc(self.alloc, .{
            .id = self.id,
            .object = "chat.completion.chunk",
            .created = self.created,
            .model = self.model,
            .choices = .{.{
                .index = 0,
                .delta = .{
                    .tool_calls = .{.{
                        .index = index,
                        .id = call_id,
                        .type = "function",
                        .function = .{ .name = name, .arguments = "" },
                    }},
                },
                .finish_reason = null,
            }},
        }, .{});
        try self.writeChunk(chunk);
    }

    fn onToolArgs(ctx: *anyopaque, index: usize, args_delta: []const u8) anyerror!void {
        const self: *SseStreamer = @ptrCast(@alignCast(ctx));
        if (args_delta.len == 0) return;
        const chunk = try std.json.Stringify.valueAlloc(self.alloc, .{
            .id = self.id,
            .object = "chat.completion.chunk",
            .created = self.created,
            .model = self.model,
            .choices = .{.{
                .index = 0,
                .delta = .{
                    .tool_calls = .{.{
                        .index = index,
                        .function = .{ .arguments = args_delta },
                    }},
                },
                .finish_reason = null,
            }},
        }, .{});
        try self.writeChunk(chunk);
    }

    fn onToolEnd(_: *anyopaque, _: usize) anyerror!void {}

    fn onPiece(ctx: *anyopaque, piece: []const u8) anyerror!void {
        const self: *SseStreamer = @ptrCast(@alignCast(ctx));
        if (piece.len == 0) return;
        self.tok_count += 1;
        try self.parser.feed(piece);
        if (self.tok_count == 1) {
            self.start_ts = Io.Clock.awake.now(self.io);
        }
        if (self.tok_count == 1 or (self.tok_count & 7) == 0) {
            const dt = generate.seconds(self.io, self.start_ts);
            const st = self.engine.stats();
            const dh = st.hits - self.base_hits;
            const dm = st.misses - self.base_misses;
            const hr = if (dh + dm > 0) @as(f64, @floatFromInt(dh)) * 100.0 / @as(f64, @floatFromInt(dh + dm)) else 0.0;
            const tps = if (dt > 0) @as(f64, @floatFromInt(self.tok_count)) / dt else 0.0;
            ui.updateDecode(self.tok_count, 0, tps, hr, dt, self.parser.inThinking(), self.parser.inTool());
            if (self.engine.profile_detail and self.tok_count % 256 == 0) {
                ui.clearLine();
                self.engine.printDecodeProfile();
            }
        }
    }

    fn checkCancel(ctx: *anyopaque) bool {
        const self: *SseStreamer = @ptrCast(@alignCast(ctx));
        self.writer.writeAll(": \n\n") catch return true;
        self.writer.flush() catch return true;
        self.socket_writer.flush() catch return true;
        return false;
    }
};

pub fn jsonFloat(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| if (f >= 0) @intFromFloat(f) else null,
        else => null,
    };
}

pub fn jsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return if (val == .bool) val.bool else null;
}

fn jsonCjkGuard(obj: std.json.ObjectMap, key: []const u8) ?tok.CjkGuard {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| if (b) .on else .off,
        .string => |s| tok.CjkGuard.parse(s) catch null,
        else => null,
    };
}

pub fn shouldBanCjkForMessages(msgs: []const chat.Message) bool {
    for (msgs) |m| {
        if (std.mem.eql(u8, m.role, "user")) {
            if (tok.textRequestsCjk(m.content)) return false;
        } else if (std.mem.eql(u8, m.role, "system")) {
            if (tok.textContainsCjk(m.content)) return false;
        }
    }
    return true;
}

fn stripQuery(target: []const u8) []const u8 {
    return if (std.mem.indexOfScalar(u8, target, '?')) |q| target[0..q] else target;
}

fn handle(io: Io, alloc: std.mem.Allocator, engine: *Engine, stream: Io.net.Stream) !void {
    var recv: [16384]u8 = undefined;
    var send: [16384]u8 = undefined;
    var reader = stream.reader(io, &recv);
    var writer = stream.writer(io, &send);
    var server = std.http.Server.init(&reader.interface, &writer.interface);
    var req = try server.receiveHead();
    const target = stripQuery(req.head.target);

    if (req.head.method == .OPTIONS) {
        return req.respond("", .{
            .status = .no_content,
            .keep_alive = false,
            .extra_headers = &.{
                .{ .name = "access-control-allow-origin", .value = "*" },
                .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
                .{ .name = "access-control-allow-headers", .value = "*" },
            },
        });
    }
    if (req.head.method == .GET and std.mem.eql(u8, target, "/health")) {
        var hbuf: [256]u8 = undefined;
        const hmsg = std.fmt.bufPrint(&hbuf, "{{\"status\":\"ok\",\"kv_mode\":\"{s}\",\"ctx\":{d},\"cached_tokens\":{d},\"pool_slots\":{d},\"pool_cap\":{d},\"mtp\":{}}}", .{
            engine.kv_mode.name(), engine.context, engine.tokens.items.len, engine.poolUsedCount(), engine.ctx_pool.len, engine.mtp != null,
        }) catch "{\"status\":\"ok\"}";
        return req.respond(hmsg, .{ .extra_headers = json_hdr, .keep_alive = false });
    }
    if (req.head.method == .GET and (std.mem.eql(u8, target, "/v1/models") or std.mem.eql(u8, target, "/models"))) {
        var mbuf: [320]u8 = undefined;
        const mmsg = std.fmt.bufPrint(&mbuf, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"kestrel\",\"context_length\":{d},\"max_model_len\":{d}}}]}}", .{
            default_model, engine.context, engine.context,
        }) catch "{\"object\":\"list\",\"data\":[]}";
        return req.respond(mmsg, .{ .extra_headers = json_hdr, .keep_alive = false });
    }
    const is_openai_chat = (req.head.method == .POST and (std.mem.eql(u8, target, "/v1/chat/completions") or std.mem.eql(u8, target, "/chat/completions")));
    const is_anthropic_msg = (req.head.method == .POST and (std.mem.eql(u8, target, "/v1/messages") or std.mem.eql(u8, target, "/messages")));
    const is_anthropic_count = (req.head.method == .POST and (std.mem.eql(u8, target, "/v1/messages/count_tokens") or std.mem.eql(u8, target, "/messages/count_tokens")));
    if (!is_openai_chat and !is_anthropic_msg and !is_anthropic_count) {
        return req.respond("{\"error\":{\"message\":\"Unknown endpoint\"}}", .{ .extra_headers = json_hdr, .keep_alive = false, .status = .not_found });
    }

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var body_buf: [8192]u8 = undefined;
    const r = try req.readerExpectContinue(&body_buf);

    const body = r.allocRemaining(a, .limited(32 * 1024 * 1024)) catch |err| {
        if (err == error.StreamTooLong) return req.respond("{\"error\":{\"message\":\"Request exceeds 32 MiB\"}}", .{ .extra_headers = json_hdr, .keep_alive = false, .status = .payload_too_large });
        return err;
    };

    const parsed_req = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch
        return badRequest(&req, a, "Invalid JSON request body.");
    if (parsed_req.value != .object) return badRequest(&req, a, "Expected JSON object.");
    const root_obj = parsed_req.value.object;

    if (is_anthropic_count) {
        return anthropic.handleCountTokens(&req, a, engine, root_obj);
    }
    if (is_anthropic_msg) {
        return anthropic.handleMessages(io, &req, &writer.interface, a, engine, root_obj, &engine_lock, &active_conns, &next_call_seq);
    }
    const ctk_obj: ?std.json.ObjectMap = if (root_obj.get("chat_template_kwargs")) |ctk| (if (ctk == .object) ctk.object else null) else null;

    const req_model = if (root_obj.get("model")) |mv| (if (mv == .string) mv.string else default_model) else default_model;
    const stream_mode = jsonBool(root_obj, "stream") orelse false;

    var thinking_explicit = false;
    var effort: []const u8 = "high";
    const et_opt = jsonBool(root_obj, "enable_thinking") orelse if (ctk_obj) |c| jsonBool(c, "enable_thinking") else null;
    if (et_opt) |et| {
        effort = if (et) "high" else "off";
        thinking_explicit = true;
    }
    const re_val = root_obj.get("reasoning_effort") orelse if (ctk_obj) |c| c.get("reasoning_effort") else null;
    if (re_val) |re| {
        if (re == .string) {
            const e = re.string;
            if (std.mem.eql(u8, e, "none") or std.mem.eql(u8, e, "minimal") or std.mem.eql(u8, e, "off")) {
                effort = "off";
            } else if (std.mem.eql(u8, e, "low")) {
                effort = "low";
            } else if (std.mem.eql(u8, e, "medium")) {
                effort = "medium";
            } else if (std.mem.eql(u8, e, "high")) {
                effort = "high";
            } else if (std.mem.eql(u8, e, "xhigh") or std.mem.eql(u8, e, "max")) {
                effort = "xhigh";
            } else {
                effort = "high";
            }
            thinking_explicit = true;
        }
    }
    var thinking = !std.mem.eql(u8, effort, "off");
    const preserve_thinking = jsonBool(root_obj, "preserve_thinking") orelse
        (if (ctk_obj) |c| jsonBool(c, "preserve_thinking") else null) orelse true;

    const msgs_val = root_obj.get("messages") orelse return badRequest(&req, a, "Missing messages array.");
    if (msgs_val != .array) return badRequest(&req, a, "messages must be an array.");

    var sbuf: [16384]u8 = undefined;
    const StreamResp = @TypeOf(req.respondStreaming(&sbuf, .{
        .respond_options = .{ .keep_alive = false },
    }) catch unreachable);
    var stream_resp: ?StreamResp = null;
    if (stream_mode) {
        stream_resp = try req.respondStreaming(&sbuf, .{
            .respond_options = .{
                .extra_headers = &.{
                    .{ .name = "content-type", .value = "text/event-stream" },
                    .{ .name = "cache-control", .value = "no-cache" },
                    .{ .name = "access-control-allow-origin", .value = "*" },
                },
                .keep_alive = false,
            },
        });
        const sr = &(stream_resp.?);
        if (!engine_lock.tryLock()) {
            ui.printQueued(active_conns.load(.monotonic));
            var waited_ms: u32 = 0;
            while (!engine_lock.tryLock()) {
                if (waited_ms == 0 or waited_ms >= 2000) {
                    sr.writer.writeAll(": queued\n\n") catch return error.ClientDisconnected;
                    sr.writer.flush() catch return error.ClientDisconnected;
                    writer.interface.flush() catch return error.ClientDisconnected;
                    waited_ms = 0;
                }
                Sleep(2);
                waited_ms += 2;
            }
        }
    } else {
        engine_lock.lock();
    }
    defer engine_lock.unlock();

    var msgs: std.ArrayList(chat.Message) = .empty;
    var all_vis: std.ArrayList(f32) = .empty;
    for (msgs_val.array.items) |mv| {
        if (mv != .object) continue;
        const mo = mv.object;
        const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        const ext = if (mo.get("content")) |cv| try extractContent(a, engine, cv, &all_vis) else ExtractedContent{ .text = "", .image_counts = &.{} };
        const reasoning_c = try extractReasoning(a, mo);
        const tc_id = if (mo.get("tool_call_id")) |idv| (if (idv == .string) idv.string else null) else null;

        var tcs: std.ArrayList(chat.ToolCall) = .empty;
        if (mo.get("tool_calls")) |tcv| {
            if (tcv == .array) {
                for (tcv.array.items) |item| {
                    if (item != .object) continue;
                    const fn_v = item.object.get("function") orelse continue;
                    if (fn_v != .object) continue;
                    const fn_name = if (fn_v.object.get("name")) |nv| (if (nv == .string) nv.string else continue) else continue;
                    const fn_args = if (fn_v.object.get("arguments")) |av| switch (av) {
                        .string => |s| s,
                        else => try std.json.Stringify.valueAlloc(a, av, .{}),
                    } else "{}";
                    const id_s = if (item.object.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                    try tcs.append(a, .{ .id = id_s, .name = fn_name, .arguments = fn_args });
                }
            }
        }
        const owned_tcs = try tcs.toOwnedSlice(a);
        var exact_toks: ?[]const u32 = null;
        var exact_think: bool = true;
        if (std.mem.eql(u8, role, "assistant")) {
            if (owned_tcs.len > 0) {
                if (engine.lookupAssistantTurn(owned_tcs[0].id)) |hit| {
                    exact_toks = hit.tokens;
                    exact_think = hit.had_thinking;
                }
            } else if (reasoning_c == null) {
                if (lookupAssistantByContent(engine, ext.text)) |hit| {
                    exact_toks = hit.tokens;
                    exact_think = hit.had_thinking;
                }
            }
        }
        try msgs.append(a, .{
            .role = role,
            .content = ext.text,
            .reasoning_content = reasoning_c,
            .tool_calls = owned_tcs,
            .tool_call_id = tc_id,
            .image_token_counts = ext.image_counts,
            .exact_tokens = exact_toks,
            .exact_had_thinking = exact_think,
        });
    }

    var tools_str: ?[]const u8 = null;
    var schema_reg = sp.ToolSchemaRegistry.init(a);
    var has_schemas = false;
    if (root_obj.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            tools_str = try std.json.Stringify.valueAlloc(a, tv, .{});
            try schema_reg.loadFromToolsValue(tv);
            has_schemas = true;
        }
    }

    if (!thinking_explicit and tools_str == null and msgs.items.len <= 2) {
        var total_chars: usize = 0;
        for (msgs.items) |m| total_chars += m.content.len;
        if (total_chars < 1200) {
            thinking = false;
            effort = "off";
        }
    }

    var sample_cfg: generate.SampleConfig = if (thinking)
        .{ .temperature = 0.6, .think_temperature = 0.9, .top_p = 0.95, .min_p = 0.0, .top_k = 20, .presence_penalty = 0.5, .think_budget = engine.sampling.think_budget, .start_in_think = true }
    else
        .{ .temperature = 0.7, .top_p = 0.80, .min_p = 0.0, .top_k = 20, .presence_penalty = 1.5 };

    const req_think_temp = jsonFloat(root_obj, "think_temperature") orelse
        jsonFloat(root_obj, "thinking_temperature") orelse
        (if (ctk_obj) |c| jsonFloat(c, "think_temperature") orelse jsonFloat(c, "thinking_temperature") else null);
    if (jsonFloat(root_obj, "temperature")) |v| {
        sample_cfg.temperature = v;
        if (v <= 0.0 and req_think_temp == null) sample_cfg.think_temperature = null;
    }
    if (req_think_temp) |v| sample_cfg.think_temperature = if (v < 0.0) null else v;
    if (jsonFloat(root_obj, "top_p")) |v| sample_cfg.top_p = v;
    if (jsonUsize(root_obj, "top_k")) |v| sample_cfg.top_k = v;
    if (jsonFloat(root_obj, "min_p")) |v| sample_cfg.min_p = v;
    if (jsonFloat(root_obj, "presence_penalty")) |v| sample_cfg.presence_penalty = v;
    const tb_req = jsonUsize(root_obj, "thinking_token_budget") orelse
        (if (ctk_obj) |c| jsonUsize(c, "thinking_token_budget") else null);
    if (tb_req) |v| sample_cfg.think_budget = v;
    const cg_req = jsonCjkGuard(root_obj, "cjk_guard") orelse
        (if (ctk_obj) |c| jsonCjkGuard(c, "cjk_guard") else null);
    if (cg_req) |v| sample_cfg.cjk_guard = v;

    if (engine.sampling.temp) |v| {
        sample_cfg.temperature = v;
        if (v <= 0.0 and engine.sampling.think_temp == null) sample_cfg.think_temperature = null;
    }
    if (engine.sampling.think_temp) |v| sample_cfg.think_temperature = if (v < 0.0) null else v;
    if (engine.sampling.top_p) |v| sample_cfg.top_p = v;
    if (engine.sampling.top_k) |v| sample_cfg.top_k = v;
    if (engine.sampling.min_p) |v| sample_cfg.min_p = v;
    if (engine.sampling.presence_penalty) |v| sample_cfg.presence_penalty = v;
    if (engine.sampling.think_budget > 0) sample_cfg.think_budget = engine.sampling.think_budget;
    if (engine.sampling.cjk_guard) |v| sample_cfg.cjk_guard = v;
    if (jsonUsize(root_obj, "seed")) |v| sample_cfg.seed = @intCast(v);
    var stop_list: std.ArrayList([]const u8) = .empty;
    if (root_obj.get("stop")) |sv| {
        if (sv == .string and sv.string.len > 0) {
            try stop_list.append(a, sv.string);
        } else if (sv == .array) {
            for (sv.array.items) |it| {
                if (it == .string and it.string.len > 0 and stop_list.items.len < 8) {
                    try stop_list.append(a, it.string);
                }
            }
        }
    }
    sample_cfg.stop_seqs = stop_list.items;

    var tool_choice: chat.ToolChoice = .auto;
    if (root_obj.get("tool_choice")) |tcv| {
        if (tcv == .string) {
            if (std.mem.eql(u8, tcv.string, "none")) {
                tool_choice = .none;
            } else if (std.mem.eql(u8, tcv.string, "required")) {
                tool_choice = .required;
            }
        } else if (tcv == .object) {
            if (tcv.object.get("function")) |fv| {
                if (fv == .object) {
                    if (fv.object.get("name")) |nv| if (nv == .string and nv.string.len > 0) {
                        tool_choice = .{ .function = nv.string };
                    };
                }
            }
        }
    }

    var include_usage = true;
    if (root_obj.get("stream_options")) |sov| {
        if (sov == .object) {
            if (jsonBool(sov.object, "include_usage")) |iu| include_usage = iu;
        }
    }

    if (sample_cfg.cjk_guard == .auto) {
        sample_cfg.ban_cjk = shouldBanCjkForMessages(msgs.items);
    }

    const pr = chat.promptWithPrefix(a, &engine.tokenizer, msgs.items, tools_str, .{
        .effort = effort,
        .preserve_thinking = preserve_thinking,
        .tool_choice = tool_choice,
    }) catch |err| {
        if (stream_resp) |*sr| {
            try sr.writer.print("data: {{\"error\":{{\"message\":\"{s}\"}}}}\n\ndata: [DONE]\n\n", .{@errorName(err)});
            return sr.end();
        }
        return badRequest(&req, a, @errorName(err));
    };
    const prompt = pr.tokens;
    sample_cfg.prefix_end = pr.prefix_end;

    const client_max: usize = jsonUsize(root_obj, "max_completion_tokens") orelse jsonUsize(root_obj, "max_tokens") orelse 0;
    const default_max: usize = if (!thinking)
        8192
    else if (std.mem.eql(u8, effort, "xhigh"))
        131072
    else if (std.mem.eql(u8, effort, "low"))
        32768
    else if (std.mem.eql(u8, effort, "medium"))
        49152
    else
        65536;
    const requested_max: usize = if (client_max > 0) client_max else default_max;

    if (prompt.len >= engine.context) {
        if (stream_resp) |*sr| {
            try sr.writer.writeAll("data: {\"error\":{\"message\":\"Prompt exceeds configured context window.\"}}\n\ndata: [DONE]\n\n");
            return sr.end();
        }
        return badRequest(&req, a, "Prompt exceeds configured context window.");
    }
    const max = @min(requested_max, engine.context - prompt.len);

    const is_side_req = (prompt.len < 2048 and tools_str == null and all_vis.items.len == 0 and engine.tokens.items.len >= 2048 and prompt.len * 3 < engine.tokens.items.len);
    var saved_side: ?Engine.SideState = null;
    if (is_side_req) {
        saved_side = try engine.saveSideState(a, prompt.len + @min(max, 512));
    }
    defer if (saved_side) |st| {
        engine.restoreSideState(st) catch {};
        st.deinit(a);
    };

    const vis_hash: u64 = if (all_vis.items.len > 0) std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(all_vis.items)) else 0;
    ui.printRequest(.openai, msgs.items.len, prompt.len, pr.prefix_end, max, effort, tools_str != null, is_side_req);
    engine.in_side_req = is_side_req;
    engine.req_vision_hash = vis_hash;
    engine.vision_embeds = if (all_vis.items.len > 0) all_vis.items else null;
    engine.vision_cursor = 0;
    defer {
        engine.in_side_req = false;
        engine.req_vision_hash = 0;
        engine.vision_embeds = null;
        engine.vision_cursor = 0;
    }

    const created = @divTrunc(Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s);
    const seq = next_call_seq.fetchAdd(1, .monotonic);
    const id = try std.fmt.allocPrint(a, "chatcmpl-{d}", .{Io.Clock.awake.now(io).nanoseconds});
    const call_prefix = try std.fmt.allocPrint(a, "kestrel_{d}", .{seq});
    const schema_ptr: ?*const sp.ToolSchemaRegistry = if (has_schemas) &schema_reg else null;

    if (stream_mode) {
        const response = &(stream_resp.?);
        response.writer.writeAll(": prefill\n\n") catch return error.ClientDisconnected;
        response.writer.flush() catch return error.ClientDisconnected;
        writer.interface.flush() catch return error.ClientDisconnected;

        const st0 = engine.stats();
        var streamer: SseStreamer = .{
            .io = io,
            .engine = engine,
            .base_hits = st0.hits,
            .base_misses = st0.misses,
            .start_ts = Io.Clock.awake.now(io),
            .alloc = a,
            .writer = &response.writer,
            .socket_writer = &writer.interface,
            .id = id,
            .created = created,
            .model = req_model,
        };
        streamer.initParser(thinking, schema_ptr, call_prefix);
        defer streamer.parser.deinit();
        engine.cancel_cb = .{ .ctx = &streamer, .check = SseStreamer.checkCancel };
        defer engine.cancel_cb = null;

        const result = try generate.runEx(io, engine, a, prompt, max, sample_cfg, .{
            .ctx = &streamer,
            .on_piece = SseStreamer.onPiece,
        });
        try streamer.parser.finish();
        if (!is_side_req) {
            if (streamer.parser.first_tool_id) |ftid| {
                engine.rememberAssistantTurn(ftid, result.output_ids, thinking);
            } else {
                rememberAssistantByContent(engine, streamer.content_acc.items, result.output_ids, thinking);
            }
        }
        const finish_reason: []const u8 = if (streamer.parser.emitted_tools > 0) "tool_calls" else result.reason;
        if (engine.profile_detail) {
            ui.clearLine();
            engine.printDecodeProfile();
        }
        ui.printTurnDone(
            result.input_tokens,
            result.reused_tokens,
            result.prefill_secs,
            result.generated,
            result.decode_secs,
            result.spec_al,
            streamer.parser.emitted_tools,
            finish_reason,
        );
        const EmptyObj = struct {};
        const finish = try std.json.Stringify.valueAlloc(a, .{
            .id = id,
            .object = "chat.completion.chunk",
            .created = created,
            .model = req_model,
            .choices = .{.{ .index = 0, .delta = EmptyObj{}, .finish_reason = finish_reason }},
        }, .{});
        try response.writer.print("data: {s}\n\n", .{finish});
        if (include_usage) {
            const EmptyChoices = [_]u32{};
            const usage_chunk = try std.json.Stringify.valueAlloc(a, .{
                .id = id,
                .object = "chat.completion.chunk",
                .created = created,
                .model = req_model,
                .choices = EmptyChoices,
                .usage = .{
                    .prompt_tokens = result.input_tokens,
                    .completion_tokens = result.generated,
                    .total_tokens = result.input_tokens + result.generated,
                    .prompt_tokens_details = .{ .cached_tokens = result.reused_tokens },
                },
            }, .{});
            try response.writer.print("data: {s}\n\n", .{usage_chunk});
        }
        try response.writer.writeAll("data: [DONE]\n\n");
        return response.end();
    }

    const result = generate.runEx(io, engine, a, prompt, max, sample_cfg, null) catch |err| {
        if (err == error.InvalidTokenBudget) return badRequest(&req, a, "The prompt and requested completion exceed the context or the completion limit is zero.");
        const output = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .message = @errorName(err) } }, .{});
        return req.respond(output, .{ .extra_headers = json_hdr, .keep_alive = false, .status = .internal_server_error });
    };

    const parsed_out = try sp.parseBatch(a, result.text, thinking, schema_ptr, call_prefix);
    if (!is_side_req) {
        if (parsed_out.tool_calls.len > 0) {
            engine.rememberAssistantTurn(parsed_out.tool_calls[0].id, result.output_ids, thinking);
        } else {
            rememberAssistantByContent(engine, parsed_out.content, result.output_ids, thinking);
        }
    }
    const finish_reason: []const u8 = if (parsed_out.tool_calls.len > 0) "tool_calls" else result.reason;

    ui.printTurnDone(
        result.input_tokens,
        result.reused_tokens,
        result.prefill_secs,
        result.generated,
        result.decode_secs,
        result.spec_al,
        parsed_out.tool_calls.len,
        finish_reason,
    );

    const ToolCallOut = struct {
        id: []const u8,
        type: []const u8,
        function: struct { name: []const u8, arguments: []const u8 },
    };
    const tc_out = try a.alloc(ToolCallOut, parsed_out.tool_calls.len);
    for (parsed_out.tool_calls, 0..) |tc, i| {
        tc_out[i] = .{ .id = tc.id, .type = "function", .function = .{ .name = tc.name, .arguments = tc.arguments } };
    }
    const output = if (tc_out.len > 0)
        try std.json.Stringify.valueAlloc(a, .{
            .id = id,
            .object = "chat.completion",
            .created = created,
            .model = req_model,
            .choices = .{.{
                .index = 0,
                .message = .{
                    .role = "assistant",
                    .content = if (parsed_out.content.len > 0) parsed_out.content else null,
                    .reasoning_content = if (parsed_out.reasoning.len > 0) parsed_out.reasoning else null,
                    .tool_calls = tc_out,
                },
                .finish_reason = finish_reason,
            }},
            .usage = .{
                .prompt_tokens = result.input_tokens,
                .completion_tokens = result.generated,
                .total_tokens = result.input_tokens + result.generated,
                .prompt_tokens_details = .{ .cached_tokens = result.reused_tokens },
            },
        }, .{})
    else
        try std.json.Stringify.valueAlloc(a, .{
            .id = id,
            .object = "chat.completion",
            .created = created,
            .model = req_model,
            .choices = .{.{
                .index = 0,
                .message = .{
                    .role = "assistant",
                    .content = parsed_out.content,
                    .reasoning_content = if (parsed_out.reasoning.len > 0) parsed_out.reasoning else null,
                },
                .finish_reason = finish_reason,
            }},
            .usage = .{
                .prompt_tokens = result.input_tokens,
                .completion_tokens = result.generated,
                .total_tokens = result.input_tokens + result.generated,
                .prompt_tokens_details = .{ .cached_tokens = result.reused_tokens },
            },
        }, .{});
    return req.respond(output, .{ .extra_headers = json_hdr, .keep_alive = false });
}

fn badRequest(req: *std.http.Server.Request, a: std.mem.Allocator, message: []const u8) !void {
    const output = try std.json.Stringify.valueAlloc(a, .{ .@"error" = .{ .message = message } }, .{});
    return req.respond(output, .{ .extra_headers = json_hdr, .keep_alive = false, .status = .bad_request });
}

test "shouldBanCjkForMessages ignores tool noise and allows explicit CJK user/system prompts" {
    const exa_case = [_]chat.Message{
        .{ .role = "system", .content = "You are a helpful coding assistant." },
        .{ .role = "user", .content = "Answer in Russian, briefly what a kestrel is." },
        .{ .role = "tool", .content = "Wikipedia sidebar: English | Русский | 中文 | 日本語" },
    };
    try std.testing.expect(shouldBanCjkForMessages(&exa_case));

    const zh_req = [_]chat.Message{
        .{ .role = "user", .content = "Translate 'kestrel' into Chinese." },
    };
    try std.testing.expect(!shouldBanCjkForMessages(&zh_req));

    const zh_sys = [_]chat.Message{
        .{ .role = "system", .content = "你是一个有用的助手。" },
        .{ .role = "user", .content = "Hello" },
    };
    try std.testing.expect(!shouldBanCjkForMessages(&zh_sys));
}
