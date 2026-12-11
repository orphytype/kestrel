const std = @import("std");
const Io = std.Io;
const ui = @import("ui.zig");

pub const releases_api_url = "https://api.github.com/repos/orphytype/kestrel/releases/latest";
pub const releases_page_url = "https://github.com/orphytype/kestrel/releases/latest";

pub const SemVer = struct {
    major: u32,
    minor: u32,
    patch: u32,
};

pub fn parseSemVer(raw: []const u8) ?SemVer {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len > 0 and (s[0] == 'v' or s[0] == 'V')) s = s[1..];
    if (std.mem.indexOfAny(u8, s, "-+")) |cut| s = s[0..cut];
    var it = std.mem.splitScalar(u8, s, '.');
    const a = std.fmt.parseInt(u32, it.next() orelse return null, 10) catch return null;
    const b = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch return null;
    const c = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch return null;
    return .{ .major = a, .minor = b, .patch = c };
}

pub fn isNewerVersion(latest_tag: []const u8, current_version: []const u8) bool {
    const latest = parseSemVer(latest_tag) orelse return false;
    const current = parseSemVer(current_version) orelse return false;
    if (latest.major != current.major) return latest.major > current.major;
    if (latest.minor != current.minor) return latest.minor > current.minor;
    return latest.patch > current.patch;
}

/// Spawns a detached background thread that checks GitHub for a newer release
/// without blocking `kestrel serve` startup. Silent on any network/timeout error.
pub fn spawnAsync(io: Io, current_version: []const u8) void {
    const th = std.Thread.spawn(.{}, worker, .{ io, current_version }) catch return;
    th.detach();
}

fn worker(io: Io, current_version: []const u8) void {
    checkOnce(io, current_version) catch {};
}

fn checkOnce(io: Io, current_version: []const u8) !void {
    const alloc = std.heap.smp_allocator;
    const res = try std.process.run(alloc, io, .{
        .argv = &.{
            "curl.exe",
            "-fsSL",
            "--connect-timeout",
            "3",
            "--max-time",
            "5",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: kestrel",
            releases_api_url,
        },
        .stdout_limit = .limited(128 * 1024),
        .stderr_limit = .limited(4096),
    });
    defer alloc.free(res.stdout);
    defer alloc.free(res.stderr);

    switch (res.term) {
        .exited => |code| if (code != 0) return,
        else => return,
    }
    if (res.stdout.len == 0) return;

    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, res.stdout, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const obj = parsed.value.object;

    const tag_val = obj.get("tag_name") orelse return;
    if (tag_val != .string) return;
    const tag = tag_val.string;
    if (!isNewerVersion(tag, current_version)) return;

    const url = if (obj.get("html_url")) |u| (if (u == .string and u.string.len > 0) u.string else releases_page_url) else releases_page_url;
    ui.printUpdate(tag, url);
}

test "update_check semver comparison" {
    try std.testing.expect(isNewerVersion("v0.2.1", "v0.2.0"));
    try std.testing.expect(isNewerVersion("v0.10.0", "v0.2.0"));
    try std.testing.expect(isNewerVersion("v1.0.0", "v0.9.9"));
    try std.testing.expect(isNewerVersion("0.3.0-rc1", "v0.2.0"));
    try std.testing.expect(!isNewerVersion("v0.2.0", "v0.2.0"));
    try std.testing.expect(!isNewerVersion("v0.1.9", "v0.2.0"));
    try std.testing.expect(!isNewerVersion("invalid", "v0.2.0"));
}
