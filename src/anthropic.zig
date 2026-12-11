const std = @import("std");
const Engine = @import("engine.zig").Engine;
const chat = @import("chat.zig");
const generate = @import("generate.zig");
const sp = @import("stream_parser.zig");
const server_mod = @import("server.zig");
const ui = @import("ui.zig");
const Io = std.Io;
extern "kernel32" fn Sleep(dwMilliseconds: u32) callconv(.winapi) void;

const json_hdr = &.{
    std.http.Header{ .name = "content-type", .value = "application/json" },
    std.http.Header{ .name = "access-control-allow-origin", .value = "*" },
};

fn anthropicError(req: *std.http.Server.Request, a: std.mem.Allocator, status: std.http.Status, err_type: []const u8, message: []const u8) !void {
    const out = try std.json.Stringify.valueAlloc(a, .{
        .type = "error",
        .@"error" = .{ .type = err_type, .message = message },
    }, .{});
    return req.respond(out, .{ .extra_headers = json_hdr, .keep_alive = false, .status = status });
}

fn extractSystemText(a: std.mem.Allocator, val: std.json.Value) ![]const u8 {
    return switch (val) {
        .string => |s| s,
        .array => |arr| blk: {
            var out: std.ArrayList(u8) = .empty;
            for (arr.items) |item| {
                if (item == .string) {
                    if (out.items.len > 0) try out.append(a, '\n');
                    try out.appendSlice(a, item.string);
                } else if (item == .object) {
                    if (item.object.get("text")) |tx| if (tx == .string) {
                        if (out.items.len > 0) try out.append(a, '\n');
                        try out.appendSlice(a, tx.string);
                    };
                }
            }
            break :blk try out.toOwnedSlice(a);
        },
        else => "",
    };
}

fn encodeAnthropicImage(a: std.mem.Allocator, engine: *Engine, obj: std.json.ObjectMap, all_vis: *std.ArrayList(f32), counts: *std.ArrayList(usize), missing_mmproj: *bool) !void {
    const src_v = obj.get("source") orelse return;
    if (src_v != .object) return;
    const src = src_v.object;
    const stype = if (src.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
    if (!std.mem.eql(u8, stype, "base64")) return;
    const data = if (src.get("data")) |dv| (if (dv == .string) dv.string else return) else return;
    const mtype = if (src.get("media_type")) |mv| (if (mv == .string) mv.string else "image/png") else "image/png";
    if (engine.vision) |vis| {
        const uri = try std.fmt.allocPrint(a, "data:{s};base64,{s}", .{ mtype, data });
        const enc = try vis.encodeDataUri(a, uri);
        try all_vis.appendSlice(a, enc.embeds);
        try counts.append(a, enc.n_tokens);
    } else {
        missing_mmproj.* = true;
    }
}

const ExtractedToolRes = struct {
    text: []const u8,
    image_counts: []const usize,
};

fn extractToolResultContent(a: std.mem.Allocator, engine: *Engine, val: std.json.Value, all_vis: *std.ArrayList(f32)) !ExtractedToolRes {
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
                } else if (item == .object) {
                    const obj = item.object;
                    const t = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                    if (std.mem.eql(u8, t, "text")) {
                        if (obj.get("text")) |tx| if (tx == .string) {
                            if (out.items.len > 0) try out.append(a, '\n');
                            try out.appendSlice(a, tx.string);
                        };
                    } else if (std.mem.eql(u8, t, "image")) {
                        try encodeAnthropicImage(a, engine, obj, all_vis, &counts, &missing_mmproj);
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

fn parseAnthropicTools(a: std.mem.Allocator, root_obj: std.json.ObjectMap, schema_reg: *sp.ToolSchemaRegistry, has_schemas: *bool) !?[]const u8 {
    const tv = root_obj.get("tools") orelse return null;
    if (tv != .array or tv.array.items.len == 0) return null;

    var buf: std.ArrayList(u8) = .empty;
    try buf.append(a, '[');
    var count: usize = 0;
    for (tv.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;
        const name_v = obj.get("name") orelse continue;
        if (name_v != .string or name_v.string.len == 0) continue;
        const desc_s: []const u8 = if (obj.get("description")) |dv| (if (dv == .string) dv.string else "") else "";
        const params_v = obj.get("input_schema") orelse obj.get("parameters");

        if (count > 0) try buf.append(a, ',');
        const entry_json = if (params_v) |pv|
            try std.json.Stringify.valueAlloc(a, .{
                .type = "function",
                .function = .{
                    .name = name_v.string,
                    .description = desc_s,
                    .parameters = pv,
                },
            }, .{})
        else blk_np: {
            const EmptyObj = struct {};
            break :blk_np try std.json.Stringify.valueAlloc(a, .{
                .type = "function",
                .function = .{
                    .name = name_v.string,
                    .description = desc_s,
                    .parameters = .{ .type = "object", .properties = EmptyObj{} },
                },
            }, .{});
        };
        try buf.appendSlice(a, entry_json);
        count += 1;
    }
    try buf.append(a, ']');
    if (count == 0) return null;
    const tools_str = try buf.toOwnedSlice(a);
    if (std.json.parseFromSlice(std.json.Value, a, tools_str, .{})) |parsed| {
        try schema_reg.loadFromToolsValue(parsed.value);
        has_schemas.* = true;
    } else |_| {}
    return tools_str;
}

fn parseAnthropicToolChoice(root_obj: std.json.ObjectMap) chat.ToolChoice {
    const tc_v = root_obj.get("tool_choice") orelse return .auto;
    if (tc_v == .string) {
        if (std.mem.eql(u8, tc_v.string, "none")) return .none;
        if (std.mem.eql(u8, tc_v.string, "any") or std.mem.eql(u8, tc_v.string, "required")) return .required;
        return .auto;
    }
    if (tc_v == .object) {
        const t = if (tc_v.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
        if (std.mem.eql(u8, t, "none")) return .none;
        if (std.mem.eql(u8, t, "any")) return .required;
        if (std.mem.eql(u8, t, "tool")) {
            if (tc_v.object.get("name")) |nv| if (nv == .string and nv.string.len > 0) {
                return .{ .function = nv.string };
            };
        }
    }
    return .auto;
}

fn parseAnthropicMessages(
    a: std.mem.Allocator,
    engine: *Engine,
    root_obj: std.json.ObjectMap,
    msgs: *std.ArrayList(chat.Message),
    all_vis: *std.ArrayList(f32),
    encode_images: bool,
) !void {
    if (root_obj.get("system")) |sv| {
        const sys_txt = try extractSystemText(a, sv);
        if (sys_txt.len > 0) {
            try msgs.append(a, .{ .role = "system", .content = sys_txt });
        }
    }
    const msgs_val = root_obj.get("messages") orelse return error.MissingMessages;
    if (msgs_val != .array) return error.InvalidMessages;

    for (msgs_val.array.items) |mv| {
        if (mv != .object) continue;
        const mo = mv.object;
        const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        const content_v = mo.get("content") orelse std.json.Value{ .string = "" };

        if (std.mem.eql(u8, role, "assistant")) {
            var text_out: std.ArrayList(u8) = .empty;
            var think_out: std.ArrayList(u8) = .empty;
            var tcs: std.ArrayList(chat.ToolCall) = .empty;
            switch (content_v) {
                .string => |s| try text_out.appendSlice(a, s),
                .array => |arr| {
                    for (arr.items) |item| {
                        if (item != .object) continue;
                        const obj = item.object;
                        const btype = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                        if (std.mem.eql(u8, btype, "thinking")) {
                            if (obj.get("thinking")) |thv| if (thv == .string) {
                                if (think_out.items.len > 0) try think_out.append(a, '\n');
                                try think_out.appendSlice(a, thv.string);
                            };
                        } else if (std.mem.eql(u8, btype, "text")) {
                            if (obj.get("text")) |tx| if (tx == .string) {
                                if (text_out.items.len > 0) try text_out.append(a, '\n');
                                try text_out.appendSlice(a, tx.string);
                            };
                        } else if (std.mem.eql(u8, btype, "tool_use")) {
                            const id_s = if (obj.get("id")) |iv| (if (iv == .string) iv.string else "") else "";
                            const name_s = if (obj.get("name")) |nv| (if (nv == .string) nv.string else continue) else continue;
                            const args_s = if (obj.get("input")) |inv| switch (inv) {
                                .string => |s| s,
                                else => try std.json.Stringify.valueAlloc(a, inv, .{}),
                            } else "{}";
                            try tcs.append(a, .{ .id = id_s, .name = name_s, .arguments = args_s });
                        }
                    }
                },
                else => {},
            }
            const owned_tcs = try tcs.toOwnedSlice(a);
            const content_s = try text_out.toOwnedSlice(a);
            const reasoning_c: ?[]const u8 = if (think_out.items.len > 0) try think_out.toOwnedSlice(a) else null;

            var exact_toks: ?[]const u32 = null;
            var exact_think: bool = true;
            if (owned_tcs.len > 0) {
                if (engine.lookupAssistantTurn(owned_tcs[0].id)) |hit| {
                    exact_toks = hit.tokens;
                    exact_think = hit.had_thinking;
                }
            } else if (reasoning_c == null) {
                if (server_mod.lookupAssistantByContent(engine, content_s)) |hit| {
                    exact_toks = hit.tokens;
                    exact_think = hit.had_thinking;
                }
            }

            try msgs.append(a, .{
                .role = "assistant",
                .content = content_s,
                .reasoning_content = reasoning_c,
                .tool_calls = owned_tcs,
                .exact_tokens = exact_toks,
                .exact_had_thinking = exact_think,
            });
            continue;
        }

        // User message (may contain tool_result blocks, text, and base64 images)
        switch (content_v) {
            .string => |s| try msgs.append(a, .{ .role = role, .content = s }),
            .array => |arr| {
                var user_text: std.ArrayList(u8) = .empty;
                var user_img_counts: std.ArrayList(usize) = .empty;
                var missing_mmproj = false;
                var emitted_tool = false;
                for (arr.items) |item| {
                    if (item == .string) {
                        if (user_text.items.len > 0) try user_text.append(a, '\n');
                        try user_text.appendSlice(a, item.string);
                        continue;
                    }
                    if (item != .object) continue;
                    const obj = item.object;
                    const btype = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                    if (std.mem.eql(u8, btype, "tool_result")) {
                        const tid = if (obj.get("tool_use_id")) |iv| (if (iv == .string) iv.string else null) else null;
                        const is_err = if (obj.get("is_error")) |ev| (ev == .bool and ev.bool) else false;
                        const res: ExtractedToolRes = if (obj.get("content")) |cv|
                            (if (encode_images) try extractToolResultContent(a, engine, cv, all_vis) else .{ .text = try extractSystemText(a, cv), .image_counts = &.{} })
                        else
                            .{ .text = "", .image_counts = &.{} };
                        const final_txt = if (is_err and res.text.len > 0)
                            try std.fmt.allocPrint(a, "[Error] {s}", .{res.text})
                        else
                            res.text;
                        try msgs.append(a, .{
                            .role = "tool",
                            .content = final_txt,
                            .tool_call_id = tid,
                            .image_token_counts = res.image_counts,
                        });
                        emitted_tool = true;
                    } else if (std.mem.eql(u8, btype, "text")) {
                        if (obj.get("text")) |tx| if (tx == .string) {
                            if (user_text.items.len > 0) try user_text.append(a, '\n');
                            try user_text.appendSlice(a, tx.string);
                        };
                    } else if (std.mem.eql(u8, btype, "image") and encode_images) {
                        try encodeAnthropicImage(a, engine, obj, all_vis, &user_img_counts, &missing_mmproj);
                    }
                }
                if (missing_mmproj) {
                    if (user_text.items.len > 0) try user_text.append(a, '\n');
                    try user_text.appendSlice(a, "[Note: An image was attached, pass --mmproj <mmproj-Qwen4-35B-A3B-BF16.gguf> to enable vision.]");
                }
                if (user_text.items.len > 0 or user_img_counts.items.len > 0 or !emitted_tool) {
                    try msgs.append(a, .{
                        .role = role,
                        .content = try user_text.toOwnedSlice(a),
                        .image_token_counts = try user_img_counts.toOwnedSlice(a),
                    });
                }
            },
            else => try msgs.append(a, .{ .role = role, .content = "" }),
        }
    }
}

const AnthropicStreamer = struct {
    const OpenKind = enum { none, thinking, text, tool };

    io: Io,
    engine: *Engine,
    base_hits: u64,
    base_misses: u64,
    start_ts: Io.Timestamp,
    alloc: std.mem.Allocator,
    writer: *std.Io.Writer,
    socket_writer: *std.Io.Writer,
    msg_id: []const u8,
    model: []const u8,
    parser: sp.Parser = undefined,
    open_kind: OpenKind = .none,
    block_idx: usize = 0,
    tok_count: usize = 0,
    content_acc: std.ArrayList(u8) = .empty,

    fn initParser(self: *AnthropicStreamer, start_in_think: bool, schemas: ?*const sp.ToolSchemaRegistry, call_prefix: []const u8) void {
        self.parser = sp.Parser.init(self.alloc, .{
            .ctx = self,
            .on_reasoning = onReasoning,
            .on_content = onContent,
            .on_tool_start = onToolStart,
            .on_tool_args = onToolArgs,
            .on_tool_end = onToolEnd,
        }, start_in_think, schemas, call_prefix);
    }

    fn writeEvent(self: *AnthropicStreamer, event_name: []const u8, json_payload: []const u8) !void {
        self.writer.print("event: {s}\ndata: {s}\n\n", .{ event_name, json_payload }) catch return error.ClientDisconnected;
        self.writer.flush() catch return error.ClientDisconnected;
        self.socket_writer.flush() catch return error.ClientDisconnected;
    }

    fn closeOpenBlock(self: *AnthropicStreamer) !void {
        if (self.open_kind == .none) return;
        const ev = try std.json.Stringify.valueAlloc(self.alloc, .{
            .type = "content_block_stop",
            .index = self.block_idx,
        }, .{});
        try self.writeEvent("content_block_stop", ev);
        self.block_idx += 1;
        self.open_kind = .none;
    }

    fn onReasoning(ctx: *anyopaque, text: []const u8) anyerror!void {
        const self: *AnthropicStreamer = @ptrCast(@alignCast(ctx));
        if (text.len == 0) return;
        if (self.open_kind != .thinking) {
            try self.closeOpenBlock();
            const start_ev = try std.json.Stringify.valueAlloc(self.alloc, .{
                .type = "content_block_start",
                .index = self.block_idx,
                .content_block = .{ .type = "thinking", .thinking = "" },
            }, .{});
            try self.writeEvent("content_block_start", start_ev);
            self.open_kind = .thinking;
        }
        const delta_ev = try std.json.Stringify.valueAlloc(self.alloc, .{
            .type = "content_block_delta",
            .index = self.block_idx,
            .delta = .{ .type = "thinking_delta", .thinking = text },
        }, .{});
        try self.writeEvent("content_block_delta", delta_ev);
    }

    fn onContent(ctx: *anyopaque, text: []const u8) anyerror!void {
        const self: *AnthropicStreamer = @ptrCast(@alignCast(ctx));
        if (text.len == 0) return;
        try self.content_acc.appendSlice(self.alloc, text);
        if (self.open_kind != .text) {
            try self.closeOpenBlock();
            const start_ev = try std.json.Stringify.valueAlloc(self.alloc, .{
                .type = "content_block_start",
                .index = self.block_idx,
                .content_block = .{ .type = "text", .text = "" },
            }, .{});
            try self.writeEvent("content_block_start", start_ev);
            self.open_kind = .text;
        }
        const delta_ev = try std.json.Stringify.valueAlloc(self.alloc, .{
            .type = "content_block_delta",
            .index = self.block_idx,
            .delta = .{ .type = "text_delta", .text = text },
        }, .{});
        try self.writeEvent("content_block_delta", delta_ev);
    }

    fn onToolStart(ctx: *anyopaque, _: usize, call_id: []const u8, name: []const u8) anyerror!void {
        const self: *AnthropicStreamer = @ptrCast(@alignCast(ctx));
        try self.closeOpenBlock();
        const EmptyObj = struct {};
        const start_ev = try std.json.Stringify.valueAlloc(self.alloc, .{
            .type = "content_block_start",
            .index = self.block_idx,
            .content_block = .{ .type = "tool_use", .id = call_id, .name = name, .input = EmptyObj{} },
        }, .{});
        try self.writeEvent("content_block_start", start_ev);
        self.open_kind = .tool;
    }

    fn onToolArgs(ctx: *anyopaque, _: usize, args_delta: []const u8) anyerror!void {
        const self: *AnthropicStreamer = @ptrCast(@alignCast(ctx));
        if (args_delta.len == 0) return;
        const delta_ev = try std.json.Stringify.valueAlloc(self.alloc, .{
            .type = "content_block_delta",
            .index = self.block_idx,
            .delta = .{ .type = "input_json_delta", .partial_json = args_delta },
        }, .{});
        try self.writeEvent("content_block_delta", delta_ev);
    }

    fn onToolEnd(ctx: *anyopaque, _: usize) anyerror!void {
        const self: *AnthropicStreamer = @ptrCast(@alignCast(ctx));
        if (self.open_kind == .tool) {
            try self.closeOpenBlock();
        }
    }

    fn onPiece(ctx: *anyopaque, piece: []const u8) anyerror!void {
        const self: *AnthropicStreamer = @ptrCast(@alignCast(ctx));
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
        }
    }

    fn checkCancel(ctx: *anyopaque) bool {
        const self: *AnthropicStreamer = @ptrCast(@alignCast(ctx));
        self.writer.writeAll("event: ping\ndata: {\"type\":\"ping\"}\n\n") catch return true;
        self.writer.flush() catch return true;
        self.socket_writer.flush() catch return true;
        return false;
    }
};

pub fn handleCountTokens(req: *std.http.Server.Request, a: std.mem.Allocator, engine: *Engine, root_obj: std.json.ObjectMap) !void {
    var msgs: std.ArrayList(chat.Message) = .empty;
    var dummy_vis: std.ArrayList(f32) = .empty;
    parseAnthropicMessages(a, engine, root_obj, &msgs, &dummy_vis, false) catch {
        return anthropicError(req, a, .bad_request, "invalid_request_error", "Missing or invalid messages array.");
    };
    var schema_reg = sp.ToolSchemaRegistry.init(a);
    var has_schemas = false;
    const tools_str = try parseAnthropicTools(a, root_obj, &schema_reg, &has_schemas);
    const tool_choice = parseAnthropicToolChoice(root_obj);

    var effort: []const u8 = "high";
    if (root_obj.get("thinking")) |thv| {
        if (thv == .object) {
            const tt = if (thv.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (std.mem.eql(u8, tt, "disabled")) effort = "off";
        }
    }
    const pr = chat.promptWithPrefix(a, &engine.tokenizer, msgs.items, tools_str, .{
        .effort = effort,
        .preserve_thinking = true,
        .tool_choice = tool_choice,
    }) catch |err| {
        return anthropicError(req, a, .bad_request, "invalid_request_error", @errorName(err));
    };
    const out = try std.json.Stringify.valueAlloc(a, .{ .input_tokens = pr.tokens.len }, .{});
    return req.respond(out, .{ .extra_headers = json_hdr, .keep_alive = false });
}

pub fn handleMessages(
    io: Io,
    req: *std.http.Server.Request,
    socket_writer: *std.Io.Writer,
    a: std.mem.Allocator,
    engine: *Engine,
    root_obj: std.json.ObjectMap,
    engine_lock: *server_mod.EngineLock,
    active_conns: *std.atomic.Value(u32),
    next_call_seq: *std.atomic.Value(u64),
) !void {
    const req_model = if (root_obj.get("model")) |mv| (if (mv == .string) mv.string else server_mod.default_model) else server_mod.default_model;
    const stream_mode = server_mod.jsonBool(root_obj, "stream") orelse false;

    var thinking_explicit = false;
    var effort: []const u8 = "high";
    var req_think_budget: usize = 0;
    if (root_obj.get("thinking")) |thv| {
        if (thv == .object) {
            const tt = if (thv.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (std.mem.eql(u8, tt, "disabled")) {
                effort = "off";
                thinking_explicit = true;
            } else if (std.mem.eql(u8, tt, "enabled") or std.mem.eql(u8, tt, "adaptive")) {
                req_think_budget = server_mod.jsonUsize(thv.object, "budget_tokens") orelse 0;
                effort = if (req_think_budget >= 64000) "xhigh" else if (req_think_budget > 0 and req_think_budget <= 8192) "low" else if (req_think_budget > 8192 and req_think_budget <= 20000) "medium" else "high";
                thinking_explicit = true;
            }
        }
    }
    var thinking = !std.mem.eql(u8, effort, "off");

    if (root_obj.get("messages") == null or root_obj.get("messages").? != .array) {
        return anthropicError(req, a, .bad_request, "invalid_request_error", "Missing messages array.");
    }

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
                    sr.writer.writeAll("event: ping\ndata: {\"type\":\"ping\"}\n\n") catch return error.ClientDisconnected;
                    sr.writer.flush() catch return error.ClientDisconnected;
                    socket_writer.flush() catch return error.ClientDisconnected;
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
    try parseAnthropicMessages(a, engine, root_obj, &msgs, &all_vis, true);

    var schema_reg = sp.ToolSchemaRegistry.init(a);
    var has_schemas = false;
    const tools_str = try parseAnthropicTools(a, root_obj, &schema_reg, &has_schemas);
    const tool_choice = parseAnthropicToolChoice(root_obj);

    if (!thinking_explicit and tools_str == null and msgs.items.len <= 2) {
        var total_chars: usize = 0;
        for (msgs.items) |m| total_chars += m.content.len;
        if (total_chars < 1200) {
            thinking = false;
            effort = "off";
        }
    }

    var sample_cfg: generate.SampleConfig = if (thinking)
        .{ .temperature = 0.6, .think_temperature = 0.9, .top_p = 0.95, .min_p = 0.0, .top_k = 20, .presence_penalty = 0.5, .think_budget = if (req_think_budget > 0) req_think_budget else engine.sampling.think_budget, .start_in_think = true }
    else
        .{ .temperature = 0.7, .top_p = 0.80, .min_p = 0.0, .top_k = 20, .presence_penalty = 1.5 };

    if (server_mod.jsonFloat(root_obj, "temperature")) |v| {
        sample_cfg.temperature = v;
        if (v <= 0.0) sample_cfg.think_temperature = null;
    }
    if (server_mod.jsonFloat(root_obj, "top_p")) |v| sample_cfg.top_p = v;
    if (server_mod.jsonUsize(root_obj, "top_k")) |v| sample_cfg.top_k = v;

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
    if (sample_cfg.cjk_guard == .auto) {
        sample_cfg.ban_cjk = server_mod.shouldBanCjkForMessages(msgs.items);
    }

    // Parse stop_sequences
    var stop_list: std.ArrayList([]const u8) = .empty;
    if (root_obj.get("stop_sequences")) |ssv| {
        if (ssv == .array) {
            for (ssv.array.items) |it| {
                if (it == .string and it.string.len > 0 and stop_list.items.len < 8) {
                    try stop_list.append(a, it.string);
                }
            }
        }
    }
    sample_cfg.stop_seqs = stop_list.items;

    const pr = chat.promptWithPrefix(a, &engine.tokenizer, msgs.items, tools_str, .{
        .effort = effort,
        .preserve_thinking = true,
        .tool_choice = tool_choice,
    }) catch |err| {
        if (stream_resp) |*sr| {
            const ev = try std.json.Stringify.valueAlloc(a, .{
                .type = "error",
                .@"error" = .{ .type = "invalid_request_error", .message = @errorName(err) },
            }, .{});
            try sr.writer.print("event: error\ndata: {s}\n\n", .{ev});
            return sr.end();
        }
        return anthropicError(req, a, .bad_request, "invalid_request_error", @errorName(err));
    };
    const prompt = pr.tokens;
    sample_cfg.prefix_end = pr.prefix_end;

    const client_max: usize = server_mod.jsonUsize(root_obj, "max_tokens") orelse 0;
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
            try sr.writer.writeAll("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Prompt exceeds configured context window.\"}}\n\n");
            return sr.end();
        }
        return anthropicError(req, a, .bad_request, "invalid_request_error", "Prompt exceeds configured context window.");
    }
    const max = @min(requested_max, engine.context - prompt.len);

    const is_side_req = (prompt.len < 2048 and tools_str == null and all_vis.items.len == 0 and
        engine.tokens.items.len >= 2048 and prompt.len * 3 < engine.tokens.items.len);
    var saved_side: ?Engine.SideState = null;
    if (is_side_req) {
        saved_side = try engine.saveSideState(a, prompt.len + @min(max, 512));
    }
    defer if (saved_side) |st| {
        engine.restoreSideState(st) catch {};
        st.deinit(a);
    };

    const vis_hash: u64 = if (all_vis.items.len > 0) std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(all_vis.items)) else 0;
    ui.printRequest(.anthropic, msgs.items.len, prompt.len, pr.prefix_end, max, effort, tools_str != null, is_side_req);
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

    const seq = next_call_seq.fetchAdd(1, .monotonic);
    const msg_id = try std.fmt.allocPrint(a, "msg_{d}", .{Io.Clock.awake.now(io).nanoseconds});
    const call_prefix = try std.fmt.allocPrint(a, "toolu_{d}", .{seq});
    const schema_ptr: ?*const sp.ToolSchemaRegistry = if (has_schemas) &schema_reg else null;

    if (stream_mode) {
        const response = &(stream_resp.?);
        const st0 = engine.stats();
        var streamer: AnthropicStreamer = .{
            .io = io,
            .engine = engine,
            .base_hits = st0.hits,
            .base_misses = st0.misses,
            .start_ts = Io.Clock.awake.now(io),
            .alloc = a,
            .writer = &response.writer,
            .socket_writer = socket_writer,
            .msg_id = msg_id,
            .model = req_model,
        };
        streamer.initParser(thinking, schema_ptr, call_prefix);
        defer streamer.parser.deinit();

        const EmptyArr = [_]u32{};
        const msg_start = try std.json.Stringify.valueAlloc(a, .{
            .type = "message_start",
            .message = .{
                .id = msg_id,
                .type = "message",
                .role = "assistant",
                .content = EmptyArr,
                .model = req_model,
                .stop_reason = null,
                .stop_sequence = null,
                .usage = .{
                    .input_tokens = prompt.len,
                    .cache_creation_input_tokens = 0,
                    .cache_read_input_tokens = 0,
                    .output_tokens = 0,
                },
            },
        }, .{});
        try streamer.writeEvent("message_start", msg_start);

        engine.cancel_cb = .{ .ctx = &streamer, .check = AnthropicStreamer.checkCancel };
        defer engine.cancel_cb = null;

        const result = try generate.runEx(io, engine, a, prompt, max, sample_cfg, .{
            .ctx = &streamer,
            .on_piece = AnthropicStreamer.onPiece,
        });
        try streamer.parser.finish();
        try streamer.closeOpenBlock();

        if (!is_side_req) {
            if (streamer.parser.first_tool_id) |ftid| {
                engine.rememberAssistantTurn(ftid, result.output_ids, thinking);
            } else {
                server_mod.rememberAssistantByContent(engine, streamer.content_acc.items, result.output_ids, thinking);
            }
        }

        const stop_reason: []const u8 = if (streamer.parser.emitted_tools > 0)
            "tool_use"
        else if (result.stop_sequence != null)
            "stop_sequence"
        else if (std.mem.eql(u8, result.reason, "length"))
            "max_tokens"
        else
            "end_turn";

        ui.printTurnDone(
            result.input_tokens,
            result.reused_tokens,
            result.prefill_secs,
            result.generated,
            result.decode_secs,
            result.spec_al,
            streamer.parser.emitted_tools,
            stop_reason,
        );

        const msg_delta = try std.json.Stringify.valueAlloc(a, .{
            .type = "message_delta",
            .delta = .{
                .stop_reason = stop_reason,
                .stop_sequence = result.stop_sequence,
            },
            .usage = .{
                .input_tokens = result.input_tokens -| result.reused_tokens,
                .cache_read_input_tokens = result.reused_tokens,
                .output_tokens = result.generated,
            },
        }, .{});
        try streamer.writeEvent("message_delta", msg_delta);
        try streamer.writeEvent("message_stop", "{\"type\":\"message_stop\"}");
        return response.end();
    }

    const result = generate.runEx(io, engine, a, prompt, max, sample_cfg, null) catch |err| {
        if (err == error.InvalidTokenBudget) {
            return anthropicError(req, a, .bad_request, "invalid_request_error", "The prompt and requested completion exceed the context window.");
        }
        return anthropicError(req, a, .internal_server_error, "api_error", @errorName(err));
    };

    const parsed_out = try sp.parseBatch(a, result.text, thinking, schema_ptr, call_prefix);
    if (!is_side_req) {
        if (parsed_out.tool_calls.len > 0) {
            engine.rememberAssistantTurn(parsed_out.tool_calls[0].id, result.output_ids, thinking);
        } else {
            server_mod.rememberAssistantByContent(engine, parsed_out.content, result.output_ids, thinking);
        }
    }

    const stop_reason: []const u8 = if (parsed_out.tool_calls.len > 0)
        "tool_use"
    else if (result.stop_sequence != null)
        "stop_sequence"
    else if (std.mem.eql(u8, result.reason, "length"))
        "max_tokens"
    else
        "end_turn";

    ui.printTurnDone(
        result.input_tokens,
        result.reused_tokens,
        result.prefill_secs,
        result.generated,
        result.decode_secs,
        result.spec_al,
        parsed_out.tool_calls.len,
        stop_reason,
    );

    // Build heterogeneous content block JSON array
    var blocks: std.ArrayList(u8) = .empty;
    try blocks.append(a, '[');
    var n_blocks: usize = 0;
    if (parsed_out.reasoning.len > 0) {
        const b = try std.json.Stringify.valueAlloc(a, .{ .type = "thinking", .thinking = parsed_out.reasoning }, .{});
        try blocks.appendSlice(a, b);
        n_blocks += 1;
    }
    if (parsed_out.content.len > 0 or parsed_out.tool_calls.len == 0) {
        if (n_blocks > 0) try blocks.append(a, ',');
        const b = try std.json.Stringify.valueAlloc(a, .{ .type = "text", .text = parsed_out.content }, .{});
        try blocks.appendSlice(a, b);
        n_blocks += 1;
    }
    for (parsed_out.tool_calls) |tc| {
        if (n_blocks > 0) try blocks.append(a, ',');
        const id_j = try std.json.Stringify.valueAlloc(a, tc.id, .{});
        const name_j = try std.json.Stringify.valueAlloc(a, tc.name, .{});
        // Validate arguments JSON so input is always a valid JSON object
        const input_raw: []const u8 = if (std.json.parseFromSlice(std.json.Value, a, tc.arguments, .{})) |pv|
            (if (pv.value == .object) tc.arguments else "{}")
        else |_|
            "{}";
        try blocks.appendSlice(a, "{\"type\":\"tool_use\",\"id\":");
        try blocks.appendSlice(a, id_j);
        try blocks.appendSlice(a, ",\"name\":");
        try blocks.appendSlice(a, name_j);
        try blocks.appendSlice(a, ",\"input\":");
        try blocks.appendSlice(a, input_raw);
        try blocks.append(a, '}');
        n_blocks += 1;
    }
    try blocks.append(a, ']');

    const model_j = try std.json.Stringify.valueAlloc(a, req_model, .{});
    const stop_seq_j = try std.json.Stringify.valueAlloc(a, result.stop_sequence, .{});
    const out = try std.fmt.allocPrint(
        a,
        "{{\"id\":\"{s}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":{s},\"content\":{s},\"stop_reason\":\"{s}\",\"stop_sequence\":{s},\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}}}}",
        .{
            msg_id,
            model_j,
            blocks.items,
            stop_reason,
            stop_seq_j,
            result.input_tokens -| result.reused_tokens,
            result.reused_tokens,
            result.generated,
        },
    );
    return req.respond(out, .{ .extra_headers = json_hdr, .keep_alive = false });
}
