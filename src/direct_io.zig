const std = @import("std");
const ui = @import("ui.zig");
const g = @import("geometry.zig");
const ze = @import("ze_driver.zig");
const Allocator = std.mem.Allocator;

const GENERIC_READ: u32 = 0x80000000;
const FILE_SHARE_READ: u32 = 0x00000001;
const OPEN_EXISTING: u32 = 3;
const FILE_FLAG_OVERLAPPED: u32 = 0x40000000;
const FILE_FLAG_NO_BUFFERING: u32 = 0x20000000;
const FILE_FLAG_RANDOM_ACCESS: u32 = 0x10000000;
const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const INFINITE: u32 = 0xFFFFFFFF;
const ERROR_IO_PENDING: u32 = 997;

const INVALID_HANDLE: ?*anyopaque = @ptrFromInt(std.math.maxInt(usize));

pub const OVERLAPPED = extern struct {
    internal: usize = 0,
    internal_high: usize = 0,
    offset: u32 = 0,
    offset_high: u32 = 0,
    h_event: ?*anyopaque = null,
};

extern "kernel32" fn CreateFileA(
    lpFileName: [*:0]const u8,
    dwDesiredAccess: u32,
    dwShareMode: u32,
    lpSecurityAttributes: ?*anyopaque,
    dwCreationDisposition: u32,
    dwFlagsAndAttributes: u32,
    hTemplateFile: ?*anyopaque,
) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn ReadFile(
    hFile: *anyopaque,
    lpBuffer: [*]u8,
    nNumberOfBytesToRead: u32,
    lpNumberOfBytesRead: ?*u32,
    lpOverlapped: ?*OVERLAPPED,
) callconv(.winapi) i32;
extern "kernel32" fn GetOverlappedResult(
    hFile: *anyopaque,
    lpOverlapped: *OVERLAPPED,
    lpNumberOfBytesTransferred: *u32,
    bWait: i32,
) callconv(.winapi) i32;
extern "kernel32" fn CreateEventA(
    lpEventAttributes: ?*anyopaque,
    bManualReset: i32,
    bInitialState: i32,
    lpName: ?[*:0]const u8,
) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn ResetEvent(hEvent: *anyopaque) callconv(.winapi) i32;
extern "kernel32" fn WaitForMultipleObjects(
    nCount: u32,
    lpHandles: [*]const *anyopaque,
    bWaitAll: i32,
    dwMilliseconds: u32,
) callconv(.winapi) u32;
extern "kernel32" fn CloseHandle(hObject: *anyopaque) callconv(.winapi) i32;
extern "kernel32" fn GetLastError() callconv(.winapi) u32;
extern "kernel32" fn GetFileSizeEx(hFile: *anyopaque, lpFileSize: *i64) callconv(.winapi) i32;
extern "kernel32" fn VirtualAlloc(
    lpAddress: ?*anyopaque,
    dwSize: usize,
    flAllocationType: u32,
    flProtect: u32,
) callconv(.winapi) ?[*]u8;
extern "kernel32" fn VirtualFree(
    lpAddress: *anyopaque,
    dwSize: usize,
    dwFreeType: u32,
) callconv(.winapi) i32;

fn makePathZ(alloc: Allocator, path: []const u8) ![]u8 {
    const buf = try alloc.alloc(u8, path.len + 1);
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return buf;
}

pub const max_qd = 16;

pub const DirectFile = struct {
    h_direct: *anyopaque,
    h_buffered: *anyopaque,
    file_size: u64,
    events: [max_qd]*anyopaque,
    ovs: [max_qd]OVERLAPPED = @splat(.{}),

    pub fn open(alloc: Allocator, path: []const u8) !DirectFile {
        const path_z = try makePathZ(alloc, path);
        defer alloc.free(path_z);

        const hd = CreateFileA(
            @ptrCast(path_z.ptr),
            GENERIC_READ,
            FILE_SHARE_READ,
            null,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            null,
        );
        if (hd == null or hd == INVALID_HANDLE) return error.DirectFileOpenFailed;
        errdefer _ = CloseHandle(hd.?);

        const hb = CreateFileA(
            @ptrCast(path_z.ptr),
            GENERIC_READ,
            FILE_SHARE_READ,
            null,
            OPEN_EXISTING,
            FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
            null,
        );
        if (hb == null or hb == INVALID_HANDLE) return error.DirectFileOpenFailed;
        errdefer _ = CloseHandle(hb.?);

        var sz: i64 = 0;
        if (GetFileSizeEx(hd.?, &sz) == 0 or sz < 0) return error.DirectFileStatFailed;

        var events: [max_qd]*anyopaque = undefined;
        var created: usize = 0;
        errdefer for (0..created) |i| {
            _ = CloseHandle(events[i]);
        };
        for (0..max_qd) |i| {
            events[i] = CreateEventA(null, 1, 0, null) orelse return error.EventCreateFailed;
            created += 1;
        }

        return .{
            .h_direct = hd.?,
            .h_buffered = hb.?,
            .file_size = @intCast(sz),
            .events = events,
        };
    }

    pub fn close(self: *DirectFile) void {
        for (self.events) |ev| _ = CloseHandle(ev);
        _ = CloseHandle(self.h_buffered);
        _ = CloseHandle(self.h_direct);
    }

    pub fn readAt(self: *DirectFile, offset: u64, dst: []u8) !void {
        if (dst.len == 0) return;
        const aligned = (offset % 4096 == 0) and (dst.len % 4096 == 0) and (@intFromPtr(dst.ptr) % 4096 == 0);
        const h = if (aligned) self.h_direct else self.h_buffered;

        var pos: usize = 0;
        while (pos < dst.len) {
            const chunk: usize = @min(dst.len - pos, 64 * 1024 * 1024);
            const off = offset + pos;
            _ = ResetEvent(self.events[0]);
            var ov: OVERLAPPED = .{
                .offset = @truncate(off),
                .offset_high = @truncate(off >> 32),
                .h_event = self.events[0],
            };
            var got: u32 = 0;
            const ok = ReadFile(h, dst.ptr + pos, @intCast(chunk), &got, &ov);
            if (ok == 0) {
                const err = GetLastError();
                if (err != ERROR_IO_PENDING) return error.DirectReadFailed;
                if (GetOverlappedResult(h, &ov, &got, 1) == 0) return error.DirectReadFailed;
            }
            if (got != chunk) return error.UnexpectedEof;
            pos += chunk;
        }
    }

    pub fn readBatchAsync(self: *DirectFile, offsets: []const u64, dsts: []const [*]u8, len: usize) !void {
        const count = offsets.len;
        if (count == 0) return;
        std.debug.assert(count <= max_qd and dsts.len >= count);

        var pending_events: [max_qd]*anyopaque = undefined;
        var pending_indices: [max_qd]usize = undefined;
        var pending_handles: [max_qd]*anyopaque = undefined;
        var n_pending: usize = 0;

        for (0..count) |i| {
            const off = offsets[i];
            const dst = dsts[i];
            const aligned = (off % 4096 == 0) and (len % 4096 == 0) and (@intFromPtr(dst) % 4096 == 0);
            const h = if (aligned) self.h_direct else self.h_buffered;
            _ = ResetEvent(self.events[i]);
            self.ovs[i] = .{
                .offset = @truncate(off),
                .offset_high = @truncate(off >> 32),
                .h_event = self.events[i],
            };
            var got: u32 = 0;
            const ok = ReadFile(h, dst, @intCast(len), &got, &self.ovs[i]);
            if (ok == 0) {
                const err = GetLastError();
                if (err != ERROR_IO_PENDING) return error.DirectReadFailed;
                pending_events[n_pending] = self.events[i];
                pending_indices[n_pending] = i;
                pending_handles[n_pending] = h;
                n_pending += 1;
            } else if (got != len) {
                return error.UnexpectedEof;
            }
        }

        if (n_pending > 0) {
            _ = WaitForMultipleObjects(@intCast(n_pending), &pending_events, 1, INFINITE);
            for (0..n_pending) |pi| {
                const idx = pending_indices[pi];
                var got: u32 = 0;
                if (GetOverlappedResult(pending_handles[pi], &self.ovs[idx], &got, 1) == 0 or got != len) {
                    return error.DirectReadFailed;
                }
            }
        }
    }
};

const missing_u16: u16 = std.math.maxInt(u16);

pub const L2ExpertCache = struct {
    const max_chunks: usize = 64;
    const Chunk = struct {
        ptr: [*]u8,
        pinned: bool,
    };

    alloc: Allocator,
    driver: ?*ze.ZeDriver = null,
    chunks: [max_chunks]Chunk = undefined,
    n_chunks: usize = 0,
    chunk_slots: usize = 1,
    pinned_slots: usize = 0,
    pool_bytes: usize = 0,
    slot_stride: usize = 0,
    capacity: usize = 0,
    map: [g.layers * g.experts]u16 = @splat(missing_u16),
    owner_layer: []u16 = &.{},
    owner_expert: []u16 = &.{},
    stamps: []u64 = &.{},
    free_cursor: usize = 0,
    tick: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    bounce: ?[*]u8 = null,

    pub inline fn slotPtr(self: *const L2ExpertCache, slot: usize) [*]u8 {
        const ci = slot / self.chunk_slots;
        const si = slot % self.chunk_slots;
        return self.chunks[ci].ptr + si * self.slot_stride;
    }

    pub inline fn isSlotPinned(self: *const L2ExpertCache, slot: usize) bool {
        return self.chunks[slot / self.chunk_slots].pinned;
    }

    pub fn init(alloc: Allocator, l2_gb: usize, slot_stride: usize, max_slots: usize, driver: ?*ze.ZeDriver) !L2ExpertCache {
        const aligned_stride = std.mem.alignForward(usize, slot_stride, 4096);
        const total_bytes = l2_gb * 1024 * 1024 * 1024;
        const target_cap = if (l2_gb == 0) 0 else @min(total_bytes / aligned_stride, @min(max_slots, g.layers * g.experts));
        const chunk_slots = @max(@as(usize, 1), (512 * 1024 * 1024) / aligned_stride);

        var self: L2ExpertCache = .{
            .alloc = alloc,
            .driver = driver,
            .chunk_slots = chunk_slots,
            .slot_stride = aligned_stride,
        };

        var cap: usize = 0;
        var allow_pinned = (driver != null);
        while (cap < target_cap and self.n_chunks < max_chunks) {
            const want = @min(chunk_slots, target_cap - cap);
            const bytes = want * aligned_stride;
            if (allow_pinned) {
                if (driver.?.allocHost(bytes, 4096)) |p| {
                    self.chunks[self.n_chunks] = .{ .ptr = p, .pinned = true };
                    self.n_chunks += 1;
                    cap += want;
                    self.pinned_slots += want;
                    self.pool_bytes += bytes;
                    continue;
                } else |_| {
                    allow_pinned = false;
                }
            }
            if (VirtualAlloc(null, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)) |p| {
                self.chunks[self.n_chunks] = .{ .ptr = @ptrCast(p), .pinned = false };
                self.n_chunks += 1;
                cap += want;
                self.pool_bytes += bytes;
            } else {
                break;
            }
        }
        if (cap == 0) {
            const b = VirtualAlloc(null, aligned_stride, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) orelse return error.OutOfMemory;
            self.bounce = @ptrCast(b);
            return self;
        }
        if (cap < target_cap) {
            ui.printWarn("auto-fitted L2 RAM to commit limit: {d} -> {d} slots ({d:.2} GiB)", .{
                target_cap, cap, @as(f64, @floatFromInt(self.pool_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
        errdefer self.deinit();

        const ol = try alloc.alloc(u16, cap);
        errdefer alloc.free(ol);
        @memset(ol, missing_u16);
        const oe = try alloc.alloc(u16, cap);
        errdefer alloc.free(oe);
        @memset(oe, missing_u16);
        const st = try alloc.alloc(u64, cap);
        @memset(st, 0);

        self.capacity = cap;
        self.owner_layer = ol;
        self.owner_expert = oe;
        self.stamps = st;
        return self;
    }

    pub fn deinit(self: *L2ExpertCache) void {
        for (self.chunks[0..self.n_chunks]) |c| {
            if (c.pinned) {
                if (self.driver) |d| d.freeMem(c.ptr);
            } else {
                _ = VirtualFree(c.ptr, 0, MEM_RELEASE);
            }
        }
        self.n_chunks = 0;
        if (self.bounce) |b| _ = VirtualFree(b, 0, MEM_RELEASE);
        if (self.owner_layer.len > 0) self.alloc.free(self.owner_layer);
        if (self.owner_expert.len > 0) self.alloc.free(self.owner_expert);
        if (self.stamps.len > 0) self.alloc.free(self.stamps);
    }

    pub fn peek(self: *L2ExpertCache, layer: usize, expert: usize) ?[*]const u8 {
        if (self.capacity == 0) return null;
        const key = layer * g.experts + expert;
        const slot = self.map[key];
        if (slot == missing_u16) return null;
        self.hits += 1;
        self.tick +%= 1;
        self.stamps[slot] = self.tick;
        return self.slotPtr(slot);
    }

    pub fn peekPinned(self: *L2ExpertCache, layer: usize, expert: usize) ?struct { ptr: [*]const u8, pinned: bool } {
        if (self.capacity == 0) return null;
        const key = layer * g.experts + expert;
        const slot = self.map[key];
        if (slot == missing_u16) return null;
        self.hits += 1;
        self.tick +%= 1;
        self.stamps[slot] = self.tick;
        return .{ .ptr = self.slotPtr(slot), .pinned = self.isSlotPinned(slot) };
    }

    pub fn evictIfPresent(self: *L2ExpertCache, layer: usize, expert: usize) void {
        _ = self.evictAndGetSlot(layer, expert);
    }

    pub fn evictAndGetSlot(self: *L2ExpertCache, layer: usize, expert: usize) ?usize {
        if (self.capacity == 0) return null;
        const key = layer * g.experts + expert;
        const slot = self.map[key];
        if (slot == missing_u16) return null;
        self.map[key] = missing_u16;
        self.owner_layer[slot] = missing_u16;
        self.owner_expert[slot] = missing_u16;
        self.stamps[slot] = 0;
        return @intCast(slot);
    }

    pub fn installEvicted(self: *L2ExpertCache, layer: usize, expert: usize, data: []const u8) void {
        self.installEvictedAt(layer, expert, data, null);
    }

    pub fn installEvictedAt(self: *L2ExpertCache, layer: usize, expert: usize, data: []const u8, hint_slot: ?usize) void {
        if (self.capacity == 0) return;
        const key = layer * g.experts + expert;
        if (self.map[key] != missing_u16) return;
        var found: ?usize = null;
        if (hint_slot) |hs| {
            if (hs < self.capacity and self.owner_layer[hs] == missing_u16) found = hs;
        }
        if (found == null) {
            while (self.free_cursor < self.capacity) {
                const c = self.free_cursor;
                self.free_cursor += 1;
                if (self.owner_layer[c] == missing_u16) {
                    found = c;
                    break;
                }
            }
        }
        const slot = found orelse self.allocSlot();
        @memcpy(self.slotPtr(slot)[0..data.len], data);
        self.owner_layer[slot] = @intCast(layer);
        self.owner_expert[slot] = @intCast(expert);
        self.map[key] = @intCast(slot);
        self.tick +%= 1;
        self.stamps[slot] = self.tick;
    }

    fn allocSlot(self: *L2ExpertCache) usize {
        var best: usize = 0;
        var best_stamp: u64 = std.math.maxInt(u64);
        for (0..self.capacity) |i| {
            if (self.owner_layer[i] == missing_u16) return i;
            if (self.stamps[i] < best_stamp) {
                best_stamp = self.stamps[i];
                best = i;
            }
        }
        const old_l = self.owner_layer[best];
        const old_e = self.owner_expert[best];
        if (old_l != missing_u16) self.map[@as(usize, old_l) * g.experts + @as(usize, old_e)] = missing_u16;
        return best;
    }

    pub fn getOrRead(self: *L2ExpertCache, layer: usize, expert: usize, file_offset: u64, stride: usize, df: *DirectFile) ![]const u8 {
        if (self.peek(layer, expert)) |ptr| return ptr[0..stride];
        self.misses += 1;
        if (self.capacity == 0) {
            const dst = self.bounce.?[0..stride];
            try df.readAt(file_offset, dst);
            return dst;
        }
        const slot = self.allocSlot();
        const dst = self.slotPtr(slot)[0..stride];
        try df.readAt(file_offset, dst);
        self.owner_layer[slot] = @intCast(layer);
        self.owner_expert[slot] = @intCast(expert);
        self.map[layer * g.experts + expert] = @intCast(slot);
        self.tick +%= 1;
        self.stamps[slot] = self.tick;
        return dst;
    }

    pub fn insertIfFree(self: *L2ExpertCache, layer: usize, expert: usize, data: []const u8) void {
        if (self.capacity == 0) return;
        const key = layer * g.experts + expert;
        if (self.map[key] != missing_u16) return;
        var found: ?usize = null;
        while (self.free_cursor < self.capacity) {
            const c = self.free_cursor;
            self.free_cursor += 1;
            if (self.owner_layer[c] == missing_u16) {
                found = c;
                break;
            }
        }
        if (found == null) {
            const start = @as(usize, @truncate(self.tick)) % self.capacity;
            for (0..@min(self.capacity, 64)) |k| {
                const slot = (start + k) % self.capacity;
                if (self.owner_layer[slot] == missing_u16) {
                    found = slot;
                    break;
                }
            }
        }
        if (found) |slot| {
            @memcpy(self.slotPtr(slot)[0..data.len], data);
            self.owner_layer[slot] = @intCast(layer);
            self.owner_expert[slot] = @intCast(expert);
            self.map[key] = @intCast(slot);
            self.tick +%= 1;
            self.stamps[slot] = self.tick;
        }
    }

    pub fn getOrReadBatch(
        self: *L2ExpertCache,
        layer: usize,
        experts: []const usize,
        file_offsets: []const u64,
        stride: usize,
        df: *DirectFile,
        out_slices: [][]const u8,
    ) !void {
        const n = experts.len;
        if (n == 0) return;
        if (self.capacity == 0) {
            for (0..n) |i| out_slices[i] = try self.getOrRead(layer, experts[i], file_offsets[i], stride, df);
            return;
        }
        var miss_idx: [64]usize = undefined;
        var miss_offs: [64]u64 = undefined;
        var miss_dsts: [64][*]u8 = undefined;
        var miss_slots: [64]usize = undefined;
        var n_miss: usize = 0;

        for (0..n) |i| {
            if (self.peek(layer, experts[i])) |ptr| {
                out_slices[i] = ptr[0..stride];
            } else {
                self.misses += 1;
                const slot = self.allocSlot();

                self.owner_layer[slot] = @intCast(layer);
                self.owner_expert[slot] = @intCast(experts[i]);
                self.tick +%= 1;
                self.stamps[slot] = self.tick;
                const dst = self.slotPtr(slot);
                miss_idx[n_miss] = i;
                miss_offs[n_miss] = file_offsets[i];
                miss_dsts[n_miss] = dst;
                miss_slots[n_miss] = slot;
                n_miss += 1;
                if (n_miss == miss_idx.len) {
                    var q_off: usize = 0;
                    while (q_off < n_miss) {
                        const take = @min(max_qd, n_miss - q_off);
                        try df.readBatchAsync(miss_offs[q_off..][0..take], miss_dsts[q_off..][0..take], stride);
                        q_off += take;
                    }
                    for (0..n_miss) |mi| {
                        const ii = miss_idx[mi];
                        self.map[layer * g.experts + experts[ii]] = @intCast(miss_slots[mi]);
                        out_slices[ii] = miss_dsts[mi][0..stride];
                    }
                    n_miss = 0;
                }
            }
        }
        if (n_miss > 0) {
            var q_off: usize = 0;
            while (q_off < n_miss) {
                const take = @min(max_qd, n_miss - q_off);
                try df.readBatchAsync(miss_offs[q_off..][0..take], miss_dsts[q_off..][0..take], stride);
                q_off += take;
            }
            for (0..n_miss) |mi| {
                const i = miss_idx[mi];
                self.map[layer * g.experts + experts[i]] = @intCast(miss_slots[mi]);
                out_slices[i] = miss_dsts[mi][0..stride];
            }
        }
    }
};

const ple_qd = 64;

pub const PleCache = struct {
    alloc: Allocator,
    handle: *anyopaque,
    events: [ple_qd]*anyopaque,
    ovs: [ple_qd]OVERLAPPED = @splat(.{}),
    base_offset: u64,
    row_size: usize,
    n_slots: usize,
    tags: []u32,
    data: []u8,

    pub fn init(alloc: Allocator, path: []const u8, base_offset: u64, row_size: usize, cache_mb: usize) !PleCache {
        const path_z = try makePathZ(alloc, path);
        defer alloc.free(path_z);

        const h = CreateFileA(
            @ptrCast(path_z.ptr),
            GENERIC_READ,
            FILE_SHARE_READ,
            null,
            OPEN_EXISTING,
            FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
            null,
        );
        if (h == null or h == INVALID_HANDLE) return error.PleFileOpenFailed;
        errdefer _ = CloseHandle(h.?);

        var events: [ple_qd]*anyopaque = undefined;
        var created: usize = 0;
        errdefer for (0..created) |i| {
            _ = CloseHandle(events[i]);
        };
        for (0..ple_qd) |i| {
            events[i] = CreateEventA(null, 1, 0, null) orelse return error.EventCreateFailed;
            created += 1;
        }

        const target_bytes = @max(cache_mb, 16) * 1024 * 1024;
        const per_slot = row_size + @sizeOf(u32);
        var n_slots: usize = 1024;
        while (n_slots * 2 * per_slot <= target_bytes) n_slots *= 2;

        const tags = try alloc.alloc(u32, n_slots);
        errdefer alloc.free(tags);
        @memset(tags, std.math.maxInt(u32));
        const data = try alloc.alloc(u8, n_slots * row_size);

        return .{
            .alloc = alloc,
            .handle = h.?,
            .events = events,
            .base_offset = base_offset,
            .row_size = row_size,
            .n_slots = n_slots,
            .tags = tags,
            .data = data,
        };
    }

    pub fn deinit(self: *PleCache) void {
        self.alloc.free(self.data);
        self.alloc.free(self.tags);
        for (self.events) |ev| _ = CloseHandle(ev);
        _ = CloseHandle(self.handle);
    }

    pub fn prefetchBatch(self: *PleCache, row_ids: []const u32) !void {
        if (row_ids.len == 0) return;
        const mask = self.n_slots - 1;
        var pend_ev: [ple_qd]*anyopaque = undefined;
        var pend_idx: [ple_qd]usize = undefined;
        var pend_slot: [ple_qd]usize = undefined;
        var pend_row: [ple_qd]u32 = undefined;
        var n_pend: usize = 0;

        for (row_ids) |rid| {
            const slot = @as(usize, rid) & mask;
            if (self.tags[slot] == rid) continue;

            var collide = (n_pend == ple_qd);
            if (!collide) {
                for (0..n_pend) |pi| {
                    if (pend_slot[pi] == slot) {
                        collide = true;
                        break;
                    }
                }
            }
            if (collide) {
                try self.flushWave(pend_ev[0..n_pend], pend_idx[0..n_pend], pend_slot[0..n_pend], pend_row[0..n_pend]);
                n_pend = 0;
                if (self.tags[slot] == rid) continue;
            }

            const slice = self.data[slot * self.row_size ..][0..self.row_size];
            const off = self.base_offset + @as(u64, rid) * @as(u64, self.row_size);
            const k = n_pend;
            _ = ResetEvent(self.events[k]);
            self.ovs[k] = .{
                .offset = @truncate(off),
                .offset_high = @truncate(off >> 32),
                .h_event = self.events[k],
            };
            var got: u32 = 0;
            const ok = ReadFile(self.handle, slice.ptr, @intCast(self.row_size), &got, &self.ovs[k]);
            if (ok == 0) {
                const err = GetLastError();
                if (err != ERROR_IO_PENDING) return error.PleReadFailed;
                pend_ev[n_pend] = self.events[k];
                pend_idx[n_pend] = k;
                pend_slot[n_pend] = slot;
                pend_row[n_pend] = rid;
                n_pend += 1;
            } else {
                if (got != self.row_size) return error.TruncatedPle;
                self.tags[slot] = rid;
            }
        }
        if (n_pend > 0) {
            try self.flushWave(pend_ev[0..n_pend], pend_idx[0..n_pend], pend_slot[0..n_pend], pend_row[0..n_pend]);
        }
    }

    fn flushWave(self: *PleCache, evs: []const *anyopaque, idxs: []const usize, slots: []const usize, rids: []const u32) !void {
        _ = WaitForMultipleObjects(@intCast(evs.len), evs.ptr, 1, INFINITE);
        for (0..evs.len) |pi| {
            var got: u32 = 0;
            if (GetOverlappedResult(self.handle, &self.ovs[idxs[pi]], &got, 1) == 0 or got != self.row_size)
                return error.PleReadFailed;
            self.tags[slots[pi]] = rids[pi];
        }
    }

    pub fn readRow(self: *PleCache, row_id: u32) ![]const u8 {
        const mask = self.n_slots - 1;
        const slot = @as(usize, row_id) & mask;
        const slice = self.data[slot * self.row_size ..][0..self.row_size];
        if (self.tags[slot] == row_id) return slice;

        const off = self.base_offset + @as(u64, row_id) * @as(u64, self.row_size);
        _ = ResetEvent(self.events[0]);
        var ov: OVERLAPPED = .{
            .offset = @truncate(off),
            .offset_high = @truncate(off >> 32),
            .h_event = self.events[0],
        };
        var got: u32 = 0;
        const ok = ReadFile(self.handle, slice.ptr, @intCast(self.row_size), &got, &ov);
        if (ok == 0) {
            const err = GetLastError();
            if (err != ERROR_IO_PENDING) return error.PleReadFailed;
            if (GetOverlappedResult(self.handle, &ov, &got, 1) == 0) return error.PleReadFailed;
        }
        if (got != self.row_size) return error.TruncatedPle;
        self.tags[slot] = row_id;
        return slice;
    }
};
