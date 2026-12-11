const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments: []const u8,
};

pub const Message = struct {
    role: []const u8,
    content: []const u8 = "",
    reasoning_content: ?[]const u8 = null,
    tool_calls: []const ToolCall = &.{},
    tool_call_id: ?[]const u8 = null,
    image_token_counts: []const usize = &.{},
    exact_tokens: ?[]const u32 = null,
    exact_had_thinking: bool = true,
};

pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    function: []const u8,
};

pub const TemplateOptions = struct {
    effort: []const u8 = "high",
    preserve_thinking: bool = true,
    tool_choice: ToolChoice = .auto,
};

pub const PromptResult = struct {
    tokens: []u32,
    prefix_end: usize,
};

fn push(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, text: []const u8) !void {
    if (text.len == 0) return;
    const ids = try tokenizer.encode(alloc, text, false);
    defer alloc.free(ids);
    try out.appendSlice(alloc, ids);
}

fn marker(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, text: []const u8) !void {
    const id = tokenizer.vocab.get(text) orelse return error.MissingChatMarker;
    try out.append(alloc, id);
}

fn markerOrPush(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, text: []const u8) !void {
    if (tokenizer.vocab.get(text)) |id| {
        try out.append(alloc, id);
    } else {
        try push(alloc, out, tokenizer, text);
    }
}

/// Renders one JSON tool spec line per entry matching Qwen4's official Jinja `render_tools`.
fn pushToolsBlock(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, tools_json: []const u8, tool_choice: ToolChoice) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{}) catch null;
    defer if (parsed) |*p| p.deinit();

    try push(alloc, out, tokenizer,
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" ++
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");

    if (parsed != null and parsed.?.value == .array) {
        for (parsed.?.value.array.items) |tool| {
            if (tool != .object) continue;
            const obj = tool.object;
            const line = if (obj.get("type") != null and obj.get("type").? == .string and
                std.mem.eql(u8, obj.get("type").?.string, "function") and obj.get("function") != null)
                try std.json.Stringify.valueAlloc(alloc, tool, .{})
            else if (obj.get("function")) |fv|
                try std.json.Stringify.valueAlloc(alloc, .{ .type = "function", .function = fv }, .{})
            else
                try std.json.Stringify.valueAlloc(alloc, .{ .type = "function", .function = tool }, .{});
            defer alloc.free(line);
            try push(alloc, out, tokenizer, line);
            try push(alloc, out, tokenizer, "\n");
        }
    } else {
        try push(alloc, out, tokenizer, tools_json);
        try push(alloc, out, tokenizer, "\n");
    }

    try push(alloc, out, tokenizer,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    try markerOrPush(alloc, out, tokenizer, "<tool_call>");
    try push(alloc, out, tokenizer,
        "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    try markerOrPush(alloc, out, tokenizer, "</tool_call>");

    switch (tool_choice) {
        .auto, .none => {},
        .required => try push(alloc, out, tokenizer, "\n\nYou MUST call at least one of the provided functions in your response."),
        .function => |fname| {
            try push(alloc, out, tokenizer, "\n\nYou MUST call the function `");
            try push(alloc, out, tokenizer, fname);
            try push(alloc, out, tokenizer, "` in your response.");
        },
    }
}

fn pushToolCallXml(alloc: std.mem.Allocator, out: *std.ArrayList(u32), tokenizer: *const Tokenizer, tc: ToolCall) !void {
    try markerOrPush(alloc, out, tokenizer, "<tool_call>");
    try push(alloc, out, tokenizer, "\n<function=");
    try push(alloc, out, tokenizer, tc.name);
    try push(alloc, out, tokenizer, ">\n");
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, tc.arguments, .{}) catch null;
    defer if (parsed) |*p| p.deinit();
    if (parsed) |p| {
        if (p.value == .object) {
            var it = p.value.object.iterator();
            while (it.next()) |entry| {
                try push(alloc, out, tokenizer, "<parameter=");
                try push(alloc, out, tokenizer, entry.key_ptr.*);
                try push(alloc, out, tokenizer, ">\n");
                switch (entry.value_ptr.*) {
                    .string => |s| try push(alloc, out, tokenizer, s),
                    else => {
                        const raw = try std.json.Stringify.valueAlloc(alloc, entry.value_ptr.*, .{});
                        defer alloc.free(raw);
                        try push(alloc, out, tokenizer, raw);
                    },
                }
                try push(alloc, out, tokenizer, "\n</parameter>\n");
            }
        }
    }
    try push(alloc, out, tokenizer, "</function>\n");
    try markerOrPush(alloc, out, tokenizer, "</tool_call>");
}

/// Reorders consecutive text-only `tool` messages to match the preceding assistant's `tool_calls`
/// ID order when every `tool_call_id` resolves (exact Qwen4 template semantics).
fn reorderToolMessages(alloc: std.mem.Allocator, messages: []const Message) ![]Message {
    var ordered: std.ArrayList(Message) = .empty;
    errdefer ordered.deinit(alloc);
    try ordered.ensureTotalCapacity(alloc, messages.len);

    const Pending = struct { pos: usize, msg: Message };
    var pending: std.ArrayList(Pending) = .empty;
    defer pending.deinit(alloc);
    var call_ids: []const ToolCall = &.{};
    var unresolved = false;

    for (messages) |m| {
        if (std.mem.eql(u8, m.role, "tool")) {
            if (m.image_token_counts.len > 0) unresolved = true;
            var matched_pos: ?usize = null;
            if (m.tool_call_id) |cid| {
                for (call_ids, 0..) |tc, ci| {
                    if (tc.id.len > 0 and std.mem.eql(u8, tc.id, cid)) {
                        matched_pos = ci;
                        break;
                    }
                }
            }
            if (matched_pos) |p| {
                try pending.append(alloc, .{ .pos = p, .msg = m });
            } else {
                unresolved = true;
                try pending.append(alloc, .{ .pos = pending.items.len, .msg = m });
            }
        } else {
            if (pending.items.len > 0) {
                if (!unresolved and pending.items.len > 1) {
                    std.mem.sort(Pending, pending.items, {}, struct {
                        fn lessThan(_: void, a: Pending, b: Pending) bool {
                            return a.pos < b.pos;
                        }
                    }.lessThan);
                }
                for (pending.items) |it| try ordered.append(alloc, it.msg);
                pending.clearRetainingCapacity();
                unresolved = false;
            }
            if (std.mem.eql(u8, m.role, "assistant")) {
                call_ids = m.tool_calls;
            }
            try ordered.append(alloc, m);
        }
    }
    if (pending.items.len > 0) {
        if (!unresolved and pending.items.len > 1) {
            std.mem.sort(Pending, pending.items, {}, struct {
                fn lessThan(_: void, a: Pending, b: Pending) bool {
                    return a.pos < b.pos;
                }
            }.lessThan);
        }
        for (pending.items) |it| try ordered.append(alloc, it.msg);
    }
    return ordered.toOwnedSlice(alloc);
}

/// Official Qwen4-35B-A3B chat template encoder returning both token IDs and the
/// end offset of the reusable System+Tools prefix (0 if none or < 256 tokens).
pub fn promptWithPrefix(
    alloc: std.mem.Allocator,
    tokenizer: *const Tokenizer,
    raw_messages: []const Message,
    tools_json: ?[]const u8,
    opts: TemplateOptions,
) !PromptResult {
    if (raw_messages.len == 0) return error.EmptyPrompt;
    const thinking = !std.mem.eql(u8, opts.effort, "off");

    const messages = try reorderToolMessages(alloc, raw_messages);
    defer alloc.free(messages);

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(alloc);

    const emit_tools = (opts.tool_choice != .none) and (tools_json != null and tools_json.?.len > 2);

    // 1. Official Qwen4 header system block: Reasoning effort + optional # Tools
    try marker(alloc, &out, tokenizer, "<|im_start|>");
    try push(alloc, &out, tokenizer, "system\nReasoning effort is set to ");
    try push(alloc, &out, tokenizer, opts.effort);
    try push(alloc, &out, tokenizer, ".");
    if (emit_tools) {
        try pushToolsBlock(alloc, &out, tokenizer, tools_json.?, opts.tool_choice);
    }
    try marker(alloc, &out, tokenizer, "<|im_end|>");
    try push(alloc, &out, tokenizer, "\n");

    var in_leading_system = true;
    var prefix_end: usize = if (emit_tools) out.items.len else 0;

    // Track last user turn when preserve_thinking == false
    var last_user: isize = -1;
    if (!opts.preserve_thinking) {
        for (messages, 0..) |m, idx| {
            if (std.mem.eql(u8, m.role, "user")) last_user = @intCast(idx);
        }
    }

    // 2. Render all conversation messages in order
    for (messages, 0..) |m, idx| {
        if (std.mem.eql(u8, m.role, "tool")) {
            in_leading_system = false;
            try marker(alloc, &out, tokenizer, "<|im_start|>");
            try push(alloc, &out, tokenizer, "tool\n");
            for (m.image_token_counts) |n_vis| {
                try marker(alloc, &out, tokenizer, "<|vision_start|>");
                const pad_id = tokenizer.vocab.get("<|image_pad|>") orelse return error.MissingChatMarker;
                for (0..n_vis) |_| try out.append(alloc, pad_id);
                try marker(alloc, &out, tokenizer, "<|vision_end|>");
            }
            try push(alloc, &out, tokenizer, m.content);
            try push(alloc, &out, tokenizer, "\n");
            try marker(alloc, &out, tokenizer, "<|im_end|>");
            try push(alloc, &out, tokenizer, "\n");
            continue;
        }

        const is_sys = std.mem.eql(u8, m.role, "developer") or std.mem.eql(u8, m.role, "system");
        if (!is_sys) in_leading_system = false;

        try marker(alloc, &out, tokenizer, "<|im_start|>");
        if (std.mem.eql(u8, m.role, "assistant")) {
            try push(alloc, &out, tokenizer, "assistant\n");
            if (m.exact_tokens) |etoks| {
                try marker(alloc, &out, tokenizer, "<think>");
                if (!m.exact_had_thinking) {
                    try marker(alloc, &out, tokenizer, "</think>");
                }
                try out.appendSlice(alloc, etoks);
            } else {
                const keep_rc = opts.preserve_thinking or (@as(isize, @intCast(idx)) >= last_user);
                const rc = if (keep_rc) std.mem.trim(u8, m.reasoning_content orelse "", " \r\n\t") else "";
                const body = std.mem.trim(u8, m.content, " \r\n\t");
                try marker(alloc, &out, tokenizer, "<think>");
                if (rc.len > 0) try push(alloc, &out, tokenizer, rc);
                try marker(alloc, &out, tokenizer, "</think>");
                if (body.len > 0) try push(alloc, &out, tokenizer, body);
                for (m.tool_calls) |tc| try pushToolCallXml(alloc, &out, tokenizer, tc);
            }
        } else {
            const role = if (is_sys)
                "system"
            else if (std.mem.eql(u8, m.role, "user"))
                "user"
            else
                return error.UnsupportedRole;
            try push(alloc, &out, tokenizer, role);
            try push(alloc, &out, tokenizer, "\n");
            for (m.image_token_counts) |n_vis| {
                try marker(alloc, &out, tokenizer, "<|vision_start|>");
                const pad_id = tokenizer.vocab.get("<|image_pad|>") orelse return error.MissingChatMarker;
                for (0..n_vis) |_| try out.append(alloc, pad_id);
                try marker(alloc, &out, tokenizer, "<|vision_end|>");
            }
            try push(alloc, &out, tokenizer, m.content);
        }
        try marker(alloc, &out, tokenizer, "<|im_end|>");
        try push(alloc, &out, tokenizer, "\n");

        if (in_leading_system and is_sys and m.image_token_counts.len == 0) {
            prefix_end = out.items.len;
        }
    }

    // 3. Official Qwen4 generation prompt: `<|im_start|>assistant\n<think>` (or `<think></think>` when off)
    try marker(alloc, &out, tokenizer, "<|im_start|>");
    try push(alloc, &out, tokenizer, "assistant\n");
    try marker(alloc, &out, tokenizer, "<think>");
    if (!thinking) {
        try marker(alloc, &out, tokenizer, "</think>");
    }
    const final_prefix = if (prefix_end >= 256 and prefix_end < out.items.len) prefix_end else 0;
    return .{
        .tokens = try out.toOwnedSlice(alloc),
        .prefix_end = final_prefix,
    };
}

/// Official Qwen4-35B-A3B chat template encoder (matching `tokenizer.chat_template` in GGUF).
pub fn promptWithOptions(
    alloc: std.mem.Allocator,
    tokenizer: *const Tokenizer,
    raw_messages: []const Message,
    tools_json: ?[]const u8,
    opts: TemplateOptions,
) ![]u32 {
    const res = try promptWithPrefix(alloc, tokenizer, raw_messages, tools_json, opts);
    return res.tokens;
}

pub fn promptWithToolsEffort(
    alloc: std.mem.Allocator,
    tokenizer: *const Tokenizer,
    messages: []const Message,
    tools_json: ?[]const u8,
    effort: []const u8,
) ![]u32 {
    return promptWithOptions(alloc, tokenizer, messages, tools_json, .{ .effort = effort, .preserve_thinking = true });
}

pub fn promptWithTools(alloc: std.mem.Allocator, tokenizer: *const Tokenizer, messages: []const Message, tools_json: ?[]const u8, thinking: bool) ![]u32 {
    return promptWithToolsEffort(alloc, tokenizer, messages, tools_json, if (thinking) "high" else "off");
}

pub fn prompt(alloc: std.mem.Allocator, tokenizer: *const Tokenizer, messages: []const Message, thinking: bool) ![]u32 {
    return promptWithToolsEffort(alloc, tokenizer, messages, null, if (thinking) "high" else "off");
}

test "reorderToolMessages aligns tool responses to assistant tool_call IDs" {
    const a = std.testing.allocator;
    const tcs = [_]ToolCall{
        .{ .id = "call_1", .name = "read_file", .arguments = "{\"path\":\"a\"}" },
        .{ .id = "call_2", .name = "read_file", .arguments = "{\"path\":\"b\"}" },
    };
    const msgs = [_]Message{
        .{ .role = "user", .content = "hi" },
        .{ .role = "assistant", .tool_calls = &tcs },
        .{ .role = "tool", .tool_call_id = "call_2", .content = "res_b" },
        .{ .role = "tool", .tool_call_id = "call_1", .content = "res_a" },
    };
    const out = try reorderToolMessages(a, &msgs);
    defer a.free(out);
    try std.testing.expectEqualStrings("res_a", out[2].content);
    try std.testing.expectEqualStrings("res_b", out[3].content);
}
