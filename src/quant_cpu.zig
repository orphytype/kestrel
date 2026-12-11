const std = @import("std");
const gguf = @import("gguf.zig");
const iq = @import("iq_grids.zig");

pub const F32x8 = @Vector(8, f32);
pub const I8x32 = @Vector(32, i8);
pub const U8x32 = @Vector(32, u8);
pub const I16x16 = @Vector(16, i16);
pub const I32x8 = @Vector(8, i32);

pub const ActQ8_32Cpu = extern struct {
    q: [32]i8,
    d: f32,
    s: f32,
};

const HAS_AVX2 = (@import("builtin").cpu.arch == .x86_64) and
    std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx2);

extern "kernel32" fn IsProcessorFeaturePresent(feature: u32) callconv(.winapi) i32;

pub fn requireAvx2() !void {
    const builtin = @import("builtin");
    if (comptime !HAS_AVX2 or !std.Target.x86.featureSetHas(builtin.cpu.features, .fma))
        return error.BuildRequiresAvx2Fma;
    if (comptime builtin.os.tag == .windows) {

        if (IsProcessorFeaturePresent(40) == 0) {
            std.debug.print("error: this CPU doesn't support AVX2, which kestrel requires.\n", .{});
            return error.UnsupportedCpu;
        }
        const features = asm volatile ("cpuid"
            : [_] "={ecx}" (-> u32),
            : [_] "{eax}" (@as(u32, 1)),
            : .{ .eax = true, .ebx = true, .edx = true });
        if ((features & (1 << 12)) == 0 or (features & (1 << 29)) == 0) {
            std.debug.print("error: this CPU doesn't support FMA and F16C, which kestrel requires.\n", .{});
            return error.UnsupportedCpu;
        }
    }
}

inline fn rintF32x8(v: F32x8) I32x8 {
    if (comptime HAS_AVX2) {
        return asm ("vcvtps2dq %[in], %[out]"
            : [out] "=x" (-> I32x8),
            : [in] "x" (v),
        );
    } else {
        var out: [8]i32 = undefined;
        const arr: [8]f32 = v;
        for (0..8) |i| {

            const r = @round(arr[i]);
            const ri: i32 = @intFromFloat(r);
            out[i] = ri;
        }
        return out;
    }
}

pub fn quantizeX_Q8_32_cpu(x: []const f32, out: []ActQ8_32Cpu) void {
    const nb = x.len / 32;
    const lo_v: I32x8 = @splat(-127);
    const hi_v: I32x8 = @splat(127);
    for (0..nb) |b| {
        const xp = x[b * 32 ..][0..32];
        const v0: F32x8 = xp[0..8].*;
        const v1: F32x8 = xp[8..16].*;
        const v2: F32x8 = xp[16..24].*;
        const v3: F32x8 = xp[24..32].*;
        const m01 = @max(@abs(v0), @abs(v1));
        const m23 = @max(@abs(v2), @abs(v3));
        const amax = @reduce(.Max, @max(m01, m23));
        const d = amax * (1.0 / 127.0);
        const inv: F32x8 = @splat(if (amax > 0.0) 127.0 / amax else 0.0);
        const q0 = std.math.clamp(rintF32x8(v0 * inv), lo_v, hi_v);
        const q1 = std.math.clamp(rintF32x8(v1 * inv), lo_v, hi_v);
        const q2 = std.math.clamp(rintF32x8(v2 * inv), lo_v, hi_v);
        const q3 = std.math.clamp(rintF32x8(v3 * inv), lo_v, hi_v);
        const qsum = @reduce(.Add, (q0 + q1) + (q2 + q3));
        const a0: [8]i32 = q0;
        const a1: [8]i32 = q1;
        const a2: [8]i32 = q2;
        const a3: [8]i32 = q3;
        var qb: [32]i8 = undefined;
        inline for (0..8) |u| {
            qb[u] = @intCast(a0[u]);
            qb[8 + u] = @intCast(a1[u]);
            qb[16 + u] = @intCast(a2[u]);
            qb[24 + u] = @intCast(a3[u]);
        }
        out[b] = .{ .q = qb, .d = d, .s = d * @as(f32, @floatFromInt(qsum)) };
    }
}

pub inline fn dotU8S8x32VecAvx2(u: U8x32, s: I8x32) I32x8 {
    if (comptime HAS_AVX2) {
        const ones: I16x16 = @splat(1);
        const p16 = asm ("vpmaddubsw %[s], %[u], %[res]"
            : [res] "=x" (-> I16x16),
            : [u] "x" (u),
              [s] "x" (s),
        );
        return asm ("vpmaddwd %[ones], %[p16], %[res]"
            : [res] "=x" (-> I32x8),
            : [p16] "x" (p16),
              [ones] "x" (ones),
        );
    } else {
        const ua: [32]u8 = u;
        const sa: [32]i8 = s;
        var out: [8]i32 = @splat(0);
        for (0..8) |k| {
            var acc: i32 = 0;
            for (0..4) |j| acc += @as(i32, ua[k * 4 + j]) * @as(i32, sa[k * 4 + j]);
            out[k] = acc;
        }
        return out;
    }
}

pub inline fn dot2RowsQ4Xe2Avx2(
    row0: []const u8,
    row1: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
) [2]f32 {
    const U8x16 = @Vector(16, u8);
    const lo_mask16: U8x16 = @splat(0x0F);
    const sh4_16: @Vector(16, u3) = @splat(4);
    const shuf_mask = [32]i32{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    };
    const qs0 = row0[0 .. nb32 * 16];
    const sc0 = row0[nb32 * 16 ..];
    const qs1 = row1[0 .. nb32 * 16];
    const sc1 = row1[nb32 * 16 ..];
    var acc0: F32x8 = @splat(0.0);
    var acc1: F32x8 = @splat(0.0);
    var bias0: f32 = 0.0;
    var bias1: f32 = 0.0;
    for (0..nb32) |b| {
        const xp = &xq[b];
        const xq_v: I8x32 = xp.q;
        const xd = xp.d;
        const xs = xp.s;

        const r0: U8x16 = qs0[b * 16 ..][0..16].*;
        const r1: U8x16 = qs1[b * 16 ..][0..16].*;
        const uv0: U8x32 = @shuffle(u8, r0 & lo_mask16, r0 >> sh4_16, shuf_mask);
        const uv1: U8x32 = @shuffle(u8, r1 & lo_mask16, r1 >> sh4_16, shuf_mask);

        const d0 = fp16ToF32(std.mem.readInt(u16, sc0[b * 2 ..][0..2], .little));
        const d1 = fp16ToF32(std.mem.readInt(u16, sc1[b * 2 ..][0..2], .little));

        const f0: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv0, xq_v));
        const f1: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv1, xq_v));
        acc0 = @mulAdd(F32x8, @splat(d0 * xd), f0, acc0);
        acc1 = @mulAdd(F32x8, @splat(d1 * xd), f1, acc1);
        bias0 = @mulAdd(f32, d0, xs, bias0);
        bias1 = @mulAdd(f32, d1, xs, bias1);
    }
    return .{
        @reduce(.Add, acc0) - 8.0 * bias0,
        @reduce(.Add, acc1) - 8.0 * bias1,
    };
}

pub inline fn dot4RowsQ4Xe2Avx2(
    row0: []const u8,
    row1: []const u8,
    row2: []const u8,
    row3: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
) [4]f32 {
    const U8x16 = @Vector(16, u8);
    const lo_mask16: U8x16 = @splat(0x0F);
    const sh4_16: @Vector(16, u3) = @splat(4);
    const shuf_mask = [32]i32{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    };
    const qs0 = row0[0 .. nb32 * 16];
    const sc0 = row0[nb32 * 16 ..];
    const qs1 = row1[0 .. nb32 * 16];
    const sc1 = row1[nb32 * 16 ..];
    const qs2 = row2[0 .. nb32 * 16];
    const sc2 = row2[nb32 * 16 ..];
    const qs3 = row3[0 .. nb32 * 16];
    const sc3 = row3[nb32 * 16 ..];

    var acc0: F32x8 = @splat(0.0);
    var acc1: F32x8 = @splat(0.0);
    var acc2: F32x8 = @splat(0.0);
    var acc3: F32x8 = @splat(0.0);
    var bias0: f32 = 0.0;
    var bias1: f32 = 0.0;
    var bias2: f32 = 0.0;
    var bias3: f32 = 0.0;

    for (0..nb32) |b| {
        const xp = &xq[b];
        const xq_v: I8x32 = xp.q;
        const xd = xp.d;
        const xs = xp.s;

        const r0: U8x16 = qs0[b * 16 ..][0..16].*;
        const r1: U8x16 = qs1[b * 16 ..][0..16].*;
        const r2: U8x16 = qs2[b * 16 ..][0..16].*;
        const r3: U8x16 = qs3[b * 16 ..][0..16].*;

        const uv0: U8x32 = @shuffle(u8, r0 & lo_mask16, r0 >> sh4_16, shuf_mask);
        const uv1: U8x32 = @shuffle(u8, r1 & lo_mask16, r1 >> sh4_16, shuf_mask);
        const uv2: U8x32 = @shuffle(u8, r2 & lo_mask16, r2 >> sh4_16, shuf_mask);
        const uv3: U8x32 = @shuffle(u8, r3 & lo_mask16, r3 >> sh4_16, shuf_mask);

        const d0 = fp16ToF32(std.mem.readInt(u16, sc0[b * 2 ..][0..2], .little));
        const d1 = fp16ToF32(std.mem.readInt(u16, sc1[b * 2 ..][0..2], .little));
        const d2 = fp16ToF32(std.mem.readInt(u16, sc2[b * 2 ..][0..2], .little));
        const d3 = fp16ToF32(std.mem.readInt(u16, sc3[b * 2 ..][0..2], .little));

        const f0: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv0, xq_v));
        const f1: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv1, xq_v));
        const f2: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv2, xq_v));
        const f3: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv3, xq_v));

        acc0 = @mulAdd(F32x8, @splat(d0 * xd), f0, acc0);
        acc1 = @mulAdd(F32x8, @splat(d1 * xd), f1, acc1);
        acc2 = @mulAdd(F32x8, @splat(d2 * xd), f2, acc2);
        acc3 = @mulAdd(F32x8, @splat(d3 * xd), f3, acc3);

        bias0 = @mulAdd(f32, d0, xs, bias0);
        bias1 = @mulAdd(f32, d1, xs, bias1);
        bias2 = @mulAdd(f32, d2, xs, bias2);
        bias3 = @mulAdd(f32, d3, xs, bias3);
    }
    return .{
        @reduce(.Add, acc0) - 8.0 * bias0,
        @reduce(.Add, acc1) - 8.0 * bias1,
        @reduce(.Add, acc2) - 8.0 * bias2,
        @reduce(.Add, acc3) - 8.0 * bias3,
    };
}

/// 4-row unrolled AVX2+F16C Q4_0_XE2 batched dot product for nt in 1..8 tokens:
/// unpacks each 4x32 weight block ONCE and dots against all `nt` quantized tokens.
pub inline fn dot4RowsQ4Xe2BatchAvx2(
    row0: []const u8,
    row1: []const u8,
    row2: []const u8,
    row3: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
    nt: usize,
    out: *[4][8]f32,
) void {
    if (nt == 1) {
        const v = dot4RowsQ4Xe2Avx2(row0, row1, row2, row3, xq, nb32);
        out[0][0] = v[0];
        out[1][0] = v[1];
        out[2][0] = v[2];
        out[3][0] = v[3];
        return;
    }
    const U8x16 = @Vector(16, u8);
    const lo_mask16: U8x16 = @splat(0x0F);
    const sh4_16: @Vector(16, u3) = @splat(4);
    const shuf_mask = [32]i32{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    };
    const qs0 = row0[0 .. nb32 * 16];
    const sc0 = row0[nb32 * 16 ..];
    const qs1 = row1[0 .. nb32 * 16];
    const sc1 = row1[nb32 * 16 ..];
    const qs2 = row2[0 .. nb32 * 16];
    const sc2 = row2[nb32 * 16 ..];
    const qs3 = row3[0 .. nb32 * 16];
    const sc3 = row3[nb32 * 16 ..];

    var acc: [4][8]F32x8 = @splat(@splat(@as(F32x8, @splat(0.0))));
    var bias: [4][8]f32 = @splat(@splat(0.0));

    for (0..nb32) |b| {
        const r0: U8x16 = qs0[b * 16 ..][0..16].*;
        const r1: U8x16 = qs1[b * 16 ..][0..16].*;
        const r2: U8x16 = qs2[b * 16 ..][0..16].*;
        const r3: U8x16 = qs3[b * 16 ..][0..16].*;

        const uv0: U8x32 = @shuffle(u8, r0 & lo_mask16, r0 >> sh4_16, shuf_mask);
        const uv1: U8x32 = @shuffle(u8, r1 & lo_mask16, r1 >> sh4_16, shuf_mask);
        const uv2: U8x32 = @shuffle(u8, r2 & lo_mask16, r2 >> sh4_16, shuf_mask);
        const uv3: U8x32 = @shuffle(u8, r3 & lo_mask16, r3 >> sh4_16, shuf_mask);

        const d0 = fp16ToF32(std.mem.readInt(u16, sc0[b * 2 ..][0..2], .little));
        const d1 = fp16ToF32(std.mem.readInt(u16, sc1[b * 2 ..][0..2], .little));
        const d2 = fp16ToF32(std.mem.readInt(u16, sc2[b * 2 ..][0..2], .little));
        const d3 = fp16ToF32(std.mem.readInt(u16, sc3[b * 2 ..][0..2], .little));

        for (0..nt) |ti| {
            const xp = &xq[ti * nb32 + b];
            const xq_v: I8x32 = xp.q;
            const xd = xp.d;
            const xs = xp.s;
            const f0: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv0, xq_v));
            const f1: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv1, xq_v));
            const f2: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv2, xq_v));
            const f3: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(uv3, xq_v));
            acc[0][ti] = @mulAdd(F32x8, @splat(d0 * xd), f0, acc[0][ti]);
            acc[1][ti] = @mulAdd(F32x8, @splat(d1 * xd), f1, acc[1][ti]);
            acc[2][ti] = @mulAdd(F32x8, @splat(d2 * xd), f2, acc[2][ti]);
            acc[3][ti] = @mulAdd(F32x8, @splat(d3 * xd), f3, acc[3][ti]);
            bias[0][ti] = @mulAdd(f32, d0, xs, bias[0][ti]);
            bias[1][ti] = @mulAdd(f32, d1, xs, bias[1][ti]);
            bias[2][ti] = @mulAdd(f32, d2, xs, bias[2][ti]);
            bias[3][ti] = @mulAdd(f32, d3, xs, bias[3][ti]);
        }
    }
    for (0..nt) |ti| {
        out[0][ti] = @reduce(.Add, acc[0][ti]) - 8.0 * bias[0][ti];
        out[1][ti] = @reduce(.Add, acc[1][ti]) - 8.0 * bias[1][ti];
        out[2][ti] = @reduce(.Add, acc[2][ti]) - 8.0 * bias[2][ti];
        out[3][ti] = @reduce(.Add, acc[3][ti]) - 8.0 * bias[3][ti];
    }
}

pub inline fn dotU8S8x32Avx2(u: U8x32, s: I8x32) i32 {
    if (comptime HAS_AVX2) {
        const ones: I16x16 = @splat(1);
        const p16 = asm ("vpmaddubsw %[s], %[u], %[res]"
            : [res] "=x" (-> I16x16),
            : [u] "x" (u),
              [s] "x" (s),
        );
        const p32 = asm ("vpmaddwd %[ones], %[p16], %[res]"
            : [res] "=x" (-> I32x8),
            : [p16] "x" (p16),
              [ones] "x" (ones),
        );
        return @reduce(.Add, p32);
    } else {
        const ua: [32]u8 = u;
        const sa: [32]i8 = s;
        var sum: i32 = 0;
        for (0..32) |i| sum += @as(i32, ua[i]) * @as(i32, sa[i]);
        return sum;
    }
}

pub inline fn dotS8S8x32Avx2(a: I8x32, b: I8x32) i32 {
    if (comptime HAS_AVX2) {
        const ones: I16x16 = @splat(1);
        const abs_a = asm ("vpabsb %[a], %[res]"
            : [res] "=x" (-> U8x32),
            : [a] "x" (a),
        );
        const sgn_b = asm ("vpsignb %[a], %[b], %[res]"
            : [res] "=x" (-> I8x32),
            : [b] "x" (b),
              [a] "x" (a),
        );
        const p16 = asm ("vpmaddubsw %[sb], %[aa], %[res]"
            : [res] "=x" (-> I16x16),
            : [aa] "x" (abs_a),
              [sb] "x" (sgn_b),
        );
        const p32 = asm ("vpmaddwd %[ones], %[p16], %[res]"
            : [res] "=x" (-> I32x8),
            : [p16] "x" (p16),
              [ones] "x" (ones),
        );
        return @reduce(.Add, p32);
    } else {
        const aa: [32]i8 = a;
        const ba: [32]i8 = b;
        var sum: i32 = 0;
        for (0..32) |i| sum += @as(i32, aa[i]) * @as(i32, ba[i]);
        return sum;
    }
}

const SIGN_U64_LUT: [256]u64 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [256]u64 = undefined;
    for (0..256) |m| {
        var b8: [8]i8 = undefined;
        for (0..8) |b| {
            b8[b] = if (((m >> @intCast(b)) & 1) != 0) -1 else 1;
        }
        t[m] = @bitCast(b8);
    }
    break :blk t;
};

const IQ3S_GRID_U32: [512]u32 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [512]u32 = undefined;
    for (0..512) |i| t[i] = iq.iq3sGrid(i);
    break :blk t;
};

const IQ3XXS_GRID_U32: [256]u32 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [256]u32 = undefined;
    for (0..256) |i| t[i] = iq.iq3xxsGrid(i);
    break :blk t;
};

const KSIGNS_IQ2XS_U8: [128]u8 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [128]u8 = undefined;
    for (0..128) |i| t[i] = iq.ksignsIq2xs(i);
    break :blk t;
};

inline fn makeSignMask32(s0: u8, s1: u8, s2: u8, s3: u8) I8x32 {
    const q4: [4]u64 = .{ SIGN_U64_LUT[s0], SIGN_U64_LUT[s1], SIGN_U64_LUT[s2], SIGN_U64_LUT[s3] };
    return @bitCast(q4);
}

inline fn applySignsVec32(x: I8x32, vm: I8x32) I8x32 {
    if (comptime HAS_AVX2) {
        return asm ("vpsignb %[m], %[x], %[res]"
            : [res] "=x" (-> I8x32),
            : [x] "x" (x),
              [m] "x" (vm),
        );
    } else {
        return x * vm;
    }
}

inline fn applySigns32(x: I8x32, s0: u8, s1: u8, s2: u8, s3: u8) I8x32 {
    return applySignsVec32(x, makeSignMask32(s0, s1, s2, s3));
}

inline fn unpackIq3s32(qs_ib: *const [8]u8, qhb: usize) U8x32 {
    const w8: [8]u32 = .{
        IQ3S_GRID_U32[@as(usize, qs_ib[0]) | ((qhb << 8) & 256)],
        IQ3S_GRID_U32[@as(usize, qs_ib[1]) | ((qhb << 7) & 256)],
        IQ3S_GRID_U32[@as(usize, qs_ib[2]) | ((qhb << 6) & 256)],
        IQ3S_GRID_U32[@as(usize, qs_ib[3]) | ((qhb << 5) & 256)],
        IQ3S_GRID_U32[@as(usize, qs_ib[4]) | ((qhb << 4) & 256)],
        IQ3S_GRID_U32[@as(usize, qs_ib[5]) | ((qhb << 3) & 256)],
        IQ3S_GRID_U32[@as(usize, qs_ib[6]) | ((qhb << 2) & 256)],
        IQ3S_GRID_U32[@as(usize, qs_ib[7]) | ((qhb << 1) & 256)],
    };
    return @bitCast(w8);
}

inline fn unpackIq3xxs32(qs_ib: *const [8]u8) U8x32 {
    const w8: [8]u32 = .{
        IQ3XXS_GRID_U32[qs_ib[0]],
        IQ3XXS_GRID_U32[qs_ib[1]],
        IQ3XXS_GRID_U32[qs_ib[2]],
        IQ3XXS_GRID_U32[qs_ib[3]],
        IQ3XXS_GRID_U32[qs_ib[4]],
        IQ3XXS_GRID_U32[qs_ib[5]],
        IQ3XXS_GRID_U32[qs_ib[6]],
        IQ3XXS_GRID_U32[qs_ib[7]],
    };
    return @bitCast(w8);
}

/// 4-row unrolled AVX2+F16C IQ3_S dot product (m = 1):
/// Loads each quantized activation sub-block once and keeps F32x8 vector accumulators
/// across all super-blocks, eliminating per-sub-block horizontal reductions.
pub inline fn dot4RowsIq3sAvx2(
    row0: []const u8,
    row1: []const u8,
    row2: []const u8,
    row3: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
) [4]f32 {
    const nb256 = nb32 / 8;
    var acc0: F32x8 = @splat(0.0);
    var acc1: F32x8 = @splat(0.0);
    var acc2: F32x8 = @splat(0.0);
    var acc3: F32x8 = @splat(0.0);

    for (0..nb256) |sb| {
        const b0 = row0[sb * 110 ..][0..110];
        const b1 = row1[sb * 110 ..][0..110];
        const b2 = row2[sb * 110 ..][0..110];
        const b3 = row3[sb * 110 ..][0..110];
        const d0 = fp16ToF32(std.mem.readInt(u16, b0[0..2], .little));
        const d1 = fp16ToF32(std.mem.readInt(u16, b1[0..2], .little));
        const d2 = fp16ToF32(std.mem.readInt(u16, b2[0..2], .little));
        const d3 = fp16ToF32(std.mem.readInt(u16, b3[0..2], .little));

        for (0..8) |ib| {
            const xp = &xq[sb * 8 + ib];
            const xq_v: I8x32 = xp.q;
            const xd = xp.d;
            const sc_i = 106 + (ib >> 1);
            const odd = (ib & 1) != 0;
            const sc0: u32 = if (odd) (b0[sc_i] >> 4) else (b0[sc_i] & 15);
            const sc1: u32 = if (odd) (b1[sc_i] >> 4) else (b1[sc_i] & 15);
            const sc2: u32 = if (odd) (b2[sc_i] >> 4) else (b2[sc_i] & 15);
            const sc3: u32 = if (odd) (b3[sc_i] >> 4) else (b3[sc_i] & 15);
            const db0 = d0 * @as(f32, @floatFromInt(1 + 2 * sc0)) * xd;
            const db1 = d1 * @as(f32, @floatFromInt(1 + 2 * sc1)) * xd;
            const db2 = d2 * @as(f32, @floatFromInt(1 + 2 * sc2)) * xd;
            const db3 = d3 * @as(f32, @floatFromInt(1 + 2 * sc3)) * xd;

            const qs_off = 2 + ib * 8;
            const sg_off = 74 + ib * 4;
            const wu0 = unpackIq3s32(b0[qs_off..][0..8], b0[66 + ib]);
            const wu1 = unpackIq3s32(b1[qs_off..][0..8], b1[66 + ib]);
            const wu2 = unpackIq3s32(b2[qs_off..][0..8], b2[66 + ib]);
            const wu3 = unpackIq3s32(b3[qs_off..][0..8], b3[66 + ib]);

            const xs0 = applySigns32(xq_v, b0[sg_off], b0[sg_off + 1], b0[sg_off + 2], b0[sg_off + 3]);
            const xs1 = applySigns32(xq_v, b1[sg_off], b1[sg_off + 1], b1[sg_off + 2], b1[sg_off + 3]);
            const xs2 = applySigns32(xq_v, b2[sg_off], b2[sg_off + 1], b2[sg_off + 2], b2[sg_off + 3]);
            const xs3 = applySigns32(xq_v, b3[sg_off], b3[sg_off + 1], b3[sg_off + 2], b3[sg_off + 3]);

            const f0: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu0, xs0));
            const f1: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu1, xs1));
            const f2: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu2, xs2));
            const f3: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu3, xs3));

            acc0 = @mulAdd(F32x8, @splat(db0), f0, acc0);
            acc1 = @mulAdd(F32x8, @splat(db1), f1, acc1);
            acc2 = @mulAdd(F32x8, @splat(db2), f2, acc2);
            acc3 = @mulAdd(F32x8, @splat(db3), f3, acc3);
        }
    }
    return .{
        @reduce(.Add, acc0),
        @reduce(.Add, acc1),
        @reduce(.Add, acc2),
        @reduce(.Add, acc3),
    };
}

/// 4-row unrolled AVX2+F16C IQ3_S batched dot product for nt in 1..8 tokens:
/// Unpacks weight grids and sign masks once per 4x32 sub-block and reuses them across all `nt` tokens.
pub inline fn dot4RowsIq3sBatchAvx2(
    row0: []const u8,
    row1: []const u8,
    row2: []const u8,
    row3: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
    nt: usize,
    out: *[4][8]f32,
) void {
    if (nt == 1) {
        const v = dot4RowsIq3sAvx2(row0, row1, row2, row3, xq, nb32);
        out[0][0] = v[0];
        out[1][0] = v[1];
        out[2][0] = v[2];
        out[3][0] = v[3];
        return;
    }
    const nb256 = nb32 / 8;
    var acc: [4][8]F32x8 = @splat(@splat(@as(F32x8, @splat(0.0))));

    for (0..nb256) |sb| {
        const b0 = row0[sb * 110 ..][0..110];
        const b1 = row1[sb * 110 ..][0..110];
        const b2 = row2[sb * 110 ..][0..110];
        const b3 = row3[sb * 110 ..][0..110];
        const d0 = fp16ToF32(std.mem.readInt(u16, b0[0..2], .little));
        const d1 = fp16ToF32(std.mem.readInt(u16, b1[0..2], .little));
        const d2 = fp16ToF32(std.mem.readInt(u16, b2[0..2], .little));
        const d3 = fp16ToF32(std.mem.readInt(u16, b3[0..2], .little));

        for (0..8) |ib| {
            const sc_i = 106 + (ib >> 1);
            const odd = (ib & 1) != 0;
            const sc0: u32 = if (odd) (b0[sc_i] >> 4) else (b0[sc_i] & 15);
            const sc1: u32 = if (odd) (b1[sc_i] >> 4) else (b1[sc_i] & 15);
            const sc2: u32 = if (odd) (b2[sc_i] >> 4) else (b2[sc_i] & 15);
            const sc3: u32 = if (odd) (b3[sc_i] >> 4) else (b3[sc_i] & 15);
            const db0 = d0 * @as(f32, @floatFromInt(1 + 2 * sc0));
            const db1 = d1 * @as(f32, @floatFromInt(1 + 2 * sc1));
            const db2 = d2 * @as(f32, @floatFromInt(1 + 2 * sc2));
            const db3 = d3 * @as(f32, @floatFromInt(1 + 2 * sc3));

            const qs_off = 2 + ib * 8;
            const sg_off = 74 + ib * 4;
            const wu0 = unpackIq3s32(b0[qs_off..][0..8], b0[66 + ib]);
            const wu1 = unpackIq3s32(b1[qs_off..][0..8], b1[66 + ib]);
            const wu2 = unpackIq3s32(b2[qs_off..][0..8], b2[66 + ib]);
            const wu3 = unpackIq3s32(b3[qs_off..][0..8], b3[66 + ib]);

            const vm0 = makeSignMask32(b0[sg_off], b0[sg_off + 1], b0[sg_off + 2], b0[sg_off + 3]);
            const vm1 = makeSignMask32(b1[sg_off], b1[sg_off + 1], b1[sg_off + 2], b1[sg_off + 3]);
            const vm2 = makeSignMask32(b2[sg_off], b2[sg_off + 1], b2[sg_off + 2], b2[sg_off + 3]);
            const vm3 = makeSignMask32(b3[sg_off], b3[sg_off + 1], b3[sg_off + 2], b3[sg_off + 3]);

            for (0..nt) |ti| {
                const xp = &xq[ti * nb32 + sb * 8 + ib];
                const xq_v: I8x32 = xp.q;
                const xd = xp.d;
                const f0: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu0, applySignsVec32(xq_v, vm0)));
                const f1: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu1, applySignsVec32(xq_v, vm1)));
                const f2: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu2, applySignsVec32(xq_v, vm2)));
                const f3: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu3, applySignsVec32(xq_v, vm3)));
                acc[0][ti] = @mulAdd(F32x8, @splat(db0 * xd), f0, acc[0][ti]);
                acc[1][ti] = @mulAdd(F32x8, @splat(db1 * xd), f1, acc[1][ti]);
                acc[2][ti] = @mulAdd(F32x8, @splat(db2 * xd), f2, acc[2][ti]);
                acc[3][ti] = @mulAdd(F32x8, @splat(db3 * xd), f3, acc[3][ti]);
            }
        }
    }
    for (0..nt) |ti| {
        out[0][ti] = @reduce(.Add, acc[0][ti]);
        out[1][ti] = @reduce(.Add, acc[1][ti]);
        out[2][ti] = @reduce(.Add, acc[2][ti]);
        out[3][ti] = @reduce(.Add, acc[3][ti]);
    }
}

/// 4-row unrolled AVX2+F16C IQ3_XXS dot product (m = 1).
pub inline fn dot4RowsIq3xxsAvx2(
    row0: []const u8,
    row1: []const u8,
    row2: []const u8,
    row3: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
) [4]f32 {
    const nb256 = nb32 / 8;
    var acc0: F32x8 = @splat(0.0);
    var acc1: F32x8 = @splat(0.0);
    var acc2: F32x8 = @splat(0.0);
    var acc3: F32x8 = @splat(0.0);

    for (0..nb256) |sb| {
        const b0 = row0[sb * 98 ..][0..98];
        const b1 = row1[sb * 98 ..][0..98];
        const b2 = row2[sb * 98 ..][0..98];
        const b3 = row3[sb * 98 ..][0..98];
        const d0 = fp16ToF32(std.mem.readInt(u16, b0[0..2], .little)) * 0.5;
        const d1 = fp16ToF32(std.mem.readInt(u16, b1[0..2], .little)) * 0.5;
        const d2 = fp16ToF32(std.mem.readInt(u16, b2[0..2], .little)) * 0.5;
        const d3 = fp16ToF32(std.mem.readInt(u16, b3[0..2], .little)) * 0.5;

        for (0..8) |ib| {
            const xp = &xq[sb * 8 + ib];
            const xq_v: I8x32 = xp.q;
            const xd = xp.d;
            const aux_off = 66 + ib * 4;
            const a0 = std.mem.readInt(u32, b0[aux_off..][0..4], .little);
            const a1 = std.mem.readInt(u32, b1[aux_off..][0..4], .little);
            const a2 = std.mem.readInt(u32, b2[aux_off..][0..4], .little);
            const a3 = std.mem.readInt(u32, b3[aux_off..][0..4], .little);

            const db0 = d0 * (0.5 + @as(f32, @floatFromInt(a0 >> 28))) * xd;
            const db1 = d1 * (0.5 + @as(f32, @floatFromInt(a1 >> 28))) * xd;
            const db2 = d2 * (0.5 + @as(f32, @floatFromInt(a2 >> 28))) * xd;
            const db3 = d3 * (0.5 + @as(f32, @floatFromInt(a3 >> 28))) * xd;

            const qs_off = 2 + ib * 8;
            const wu0 = unpackIq3xxs32(b0[qs_off..][0..8]);
            const wu1 = unpackIq3xxs32(b1[qs_off..][0..8]);
            const wu2 = unpackIq3xxs32(b2[qs_off..][0..8]);
            const wu3 = unpackIq3xxs32(b3[qs_off..][0..8]);

            const xs0 = applySigns32(xq_v, KSIGNS_IQ2XS_U8[a0 & 127], KSIGNS_IQ2XS_U8[(a0 >> 7) & 127], KSIGNS_IQ2XS_U8[(a0 >> 14) & 127], KSIGNS_IQ2XS_U8[(a0 >> 21) & 127]);
            const xs1 = applySigns32(xq_v, KSIGNS_IQ2XS_U8[a1 & 127], KSIGNS_IQ2XS_U8[(a1 >> 7) & 127], KSIGNS_IQ2XS_U8[(a1 >> 14) & 127], KSIGNS_IQ2XS_U8[(a1 >> 21) & 127]);
            const xs2 = applySigns32(xq_v, KSIGNS_IQ2XS_U8[a2 & 127], KSIGNS_IQ2XS_U8[(a2 >> 7) & 127], KSIGNS_IQ2XS_U8[(a2 >> 14) & 127], KSIGNS_IQ2XS_U8[(a2 >> 21) & 127]);
            const xs3 = applySigns32(xq_v, KSIGNS_IQ2XS_U8[a3 & 127], KSIGNS_IQ2XS_U8[(a3 >> 7) & 127], KSIGNS_IQ2XS_U8[(a3 >> 14) & 127], KSIGNS_IQ2XS_U8[(a3 >> 21) & 127]);

            const f0: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu0, xs0));
            const f1: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu1, xs1));
            const f2: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu2, xs2));
            const f3: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu3, xs3));

            acc0 = @mulAdd(F32x8, @splat(db0), f0, acc0);
            acc1 = @mulAdd(F32x8, @splat(db1), f1, acc1);
            acc2 = @mulAdd(F32x8, @splat(db2), f2, acc2);
            acc3 = @mulAdd(F32x8, @splat(db3), f3, acc3);
        }
    }
    return .{
        @reduce(.Add, acc0),
        @reduce(.Add, acc1),
        @reduce(.Add, acc2),
        @reduce(.Add, acc3),
    };
}

/// 4-row unrolled AVX2+F16C IQ3_XXS batched dot product for nt in 1..8 tokens.
pub inline fn dot4RowsIq3xxsBatchAvx2(
    row0: []const u8,
    row1: []const u8,
    row2: []const u8,
    row3: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
    nt: usize,
    out: *[4][8]f32,
) void {
    if (nt == 1) {
        const v = dot4RowsIq3xxsAvx2(row0, row1, row2, row3, xq, nb32);
        out[0][0] = v[0];
        out[1][0] = v[1];
        out[2][0] = v[2];
        out[3][0] = v[3];
        return;
    }
    const nb256 = nb32 / 8;
    var acc: [4][8]F32x8 = @splat(@splat(@as(F32x8, @splat(0.0))));

    for (0..nb256) |sb| {
        const b0 = row0[sb * 98 ..][0..98];
        const b1 = row1[sb * 98 ..][0..98];
        const b2 = row2[sb * 98 ..][0..98];
        const b3 = row3[sb * 98 ..][0..98];
        const d0 = fp16ToF32(std.mem.readInt(u16, b0[0..2], .little)) * 0.5;
        const d1 = fp16ToF32(std.mem.readInt(u16, b1[0..2], .little)) * 0.5;
        const d2 = fp16ToF32(std.mem.readInt(u16, b2[0..2], .little)) * 0.5;
        const d3 = fp16ToF32(std.mem.readInt(u16, b3[0..2], .little)) * 0.5;

        for (0..8) |ib| {
            const aux_off = 66 + ib * 4;
            const a0 = std.mem.readInt(u32, b0[aux_off..][0..4], .little);
            const a1 = std.mem.readInt(u32, b1[aux_off..][0..4], .little);
            const a2 = std.mem.readInt(u32, b2[aux_off..][0..4], .little);
            const a3 = std.mem.readInt(u32, b3[aux_off..][0..4], .little);

            const db0 = d0 * (0.5 + @as(f32, @floatFromInt(a0 >> 28)));
            const db1 = d1 * (0.5 + @as(f32, @floatFromInt(a1 >> 28)));
            const db2 = d2 * (0.5 + @as(f32, @floatFromInt(a2 >> 28)));
            const db3 = d3 * (0.5 + @as(f32, @floatFromInt(a3 >> 28)));

            const qs_off = 2 + ib * 8;
            const wu0 = unpackIq3xxs32(b0[qs_off..][0..8]);
            const wu1 = unpackIq3xxs32(b1[qs_off..][0..8]);
            const wu2 = unpackIq3xxs32(b2[qs_off..][0..8]);
            const wu3 = unpackIq3xxs32(b3[qs_off..][0..8]);

            const vm0 = makeSignMask32(KSIGNS_IQ2XS_U8[a0 & 127], KSIGNS_IQ2XS_U8[(a0 >> 7) & 127], KSIGNS_IQ2XS_U8[(a0 >> 14) & 127], KSIGNS_IQ2XS_U8[(a0 >> 21) & 127]);
            const vm1 = makeSignMask32(KSIGNS_IQ2XS_U8[a1 & 127], KSIGNS_IQ2XS_U8[(a1 >> 7) & 127], KSIGNS_IQ2XS_U8[(a1 >> 14) & 127], KSIGNS_IQ2XS_U8[(a1 >> 21) & 127]);
            const vm2 = makeSignMask32(KSIGNS_IQ2XS_U8[a2 & 127], KSIGNS_IQ2XS_U8[(a2 >> 7) & 127], KSIGNS_IQ2XS_U8[(a2 >> 14) & 127], KSIGNS_IQ2XS_U8[(a2 >> 21) & 127]);
            const vm3 = makeSignMask32(KSIGNS_IQ2XS_U8[a3 & 127], KSIGNS_IQ2XS_U8[(a3 >> 7) & 127], KSIGNS_IQ2XS_U8[(a3 >> 14) & 127], KSIGNS_IQ2XS_U8[(a3 >> 21) & 127]);

            for (0..nt) |ti| {
                const xp = &xq[ti * nb32 + sb * 8 + ib];
                const xq_v: I8x32 = xp.q;
                const xd = xp.d;
                const f0: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu0, applySignsVec32(xq_v, vm0)));
                const f1: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu1, applySignsVec32(xq_v, vm1)));
                const f2: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu2, applySignsVec32(xq_v, vm2)));
                const f3: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu3, applySignsVec32(xq_v, vm3)));
                acc[0][ti] = @mulAdd(F32x8, @splat(db0 * xd), f0, acc[0][ti]);
                acc[1][ti] = @mulAdd(F32x8, @splat(db1 * xd), f1, acc[1][ti]);
                acc[2][ti] = @mulAdd(F32x8, @splat(db2 * xd), f2, acc[2][ti]);
                acc[3][ti] = @mulAdd(F32x8, @splat(db3 * xd), f3, acc[3][ti]);
            }
        }
    }
    for (0..nt) |ti| {
        out[0][ti] = @reduce(.Add, acc[0][ti]);
        out[1][ti] = @reduce(.Add, acc[1][ti]);
        out[2][ti] = @reduce(.Add, acc[2][ti]);
        out[3][ti] = @reduce(.Add, acc[3][ti]);
    }
}

pub inline fn fp16ToF32(h: u16) f32 {
    const f16_val: f16 = @bitCast(h);
    return @floatCast(f16_val);
}

pub inline fn f32ToFp16(v: f32) u16 {
    const f16_val: f16 = @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    return @bitCast(f16_val);
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn getScaleMinK4(j: usize, q: []const u8) struct { d: u8, m: u8 } {
    if (j < 4) {
        return .{ .d = q[j] & 63, .m = q[j + 4] & 63 };
    } else {
        return .{
            .d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        };
    }
}

pub fn dequantRowScalar(t: gguf.GgmlType, raw: []const u8, dst: []f32) void {
    const k = dst.len;
    switch (t) {
        .f32 => {
            for (0..k) |i| dst[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        },
        .f16 => {
            for (0..k) |i| dst[i] = fp16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        },
        .bf16 => {
            for (0..k) |i| dst[i] = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        },
        .q4_xe2 => {
            const nb = k / 32;
            const qs = raw[0 .. nb * 16];
            const sc = raw[nb * 16 ..];
            for (0..nb) |b| {
                const d = fp16ToF32(std.mem.readInt(u16, sc[b * 2 ..][0..2], .little));
                const blk = qs[b * 16 ..][0..16];
                for (0..16) |j| {
                    const byte = blk[j];
                    dst[b * 32 + j] = d * @as(f32, @floatFromInt(@as(i32, byte & 0x0F) - 8));
                    dst[b * 32 + 16 + j] = d * @as(f32, @floatFromInt(@as(i32, byte >> 4) - 8));
                }
            }
        },
        .q8_0 => {
            const nb = k / 32;
            for (0..nb) |b| {
                const blk = raw[b * 34 ..][0..34];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..32) |j| {
                    const q: i8 = @bitCast(blk[2 + j]);
                    dst[b * 32 + j] = @as(f32, @floatFromInt(q)) * d;
                }
            }
        },
        .q8_xe2 => {
            const nb = k / 32;
            const qs = raw[0 .. nb * 32];
            const sc = raw[nb * 32 ..];
            for (0..nb) |b| {
                const d = fp16ToF32(std.mem.readInt(u16, sc[b * 2 ..][0..2], .little));
                const blk = qs[b * 32 ..][0..32];
                for (0..32) |j| {
                    const q: i8 = @bitCast(blk[j]);
                    dst[b * 32 + j] = @as(f32, @floatFromInt(q)) * d;
                }
            }
        },
        .iq4_nl => {
            const nb = k / 32;
            for (0..nb) |b| {
                const blk = raw[b * 18 ..][0..18];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..16) |j| {
                    const byte = blk[2 + j];
                    dst[b * 32 + j] = d * @as(f32, @floatFromInt(iq.kvaluesIq4nl(byte & 0x0F)));
                    dst[b * 32 + 16 + j] = d * @as(f32, @floatFromInt(iq.kvaluesIq4nl(byte >> 4)));
                }
            }
        },
        .iq4_xs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 136 ..][0..136];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const sh = std.mem.readInt(u16, blk[2..4], .little);
                const sl = blk[4..8];
                const qs = blk[8..136];
                for (0..8) |ib| {
                    const lo: i32 = @intCast((sl[ib / 2] >> @intCast(4 * (ib & 1))) & 0x0F);
                    const hi: i32 = @intCast(((sh >> @intCast(2 * ib)) & 3) << 4);
                    const dl = d * @as(f32, @floatFromInt((lo | hi) - 32));
                    const qsub = qs[ib * 16 ..][0..16];
                    for (0..16) |j| {
                        dst[b * 256 + ib * 32 + j] = dl * @as(f32, @floatFromInt(iq.kvaluesIq4nl(qsub[j] & 0x0F)));
                        dst[b * 256 + ib * 32 + 16 + j] = dl * @as(f32, @floatFromInt(iq.kvaluesIq4nl(qsub[j] >> 4)));
                    }
                }
            }
        },
        .q4_k => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 144 ..][0..144];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const dmin = fp16ToF32(std.mem.readInt(u16, blk[2..4], .little));
                const sc = blk[4..16];
                const qs = blk[16..144];
                var is: usize = 0;
                var j: usize = 0;
                while (j < 256) : (j += 64) {
                    const sm0 = getScaleMinK4(is, sc);
                    const sm1 = getScaleMinK4(is + 1, sc);
                    const d1 = d * @as(f32, @floatFromInt(sm0.d));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const d2 = d * @as(f32, @floatFromInt(sm1.d));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const q = qs[(j / 2)..][0..32];
                    for (0..32) |l| dst[b * 256 + j + l] = d1 * @as(f32, @floatFromInt(q[l] & 0x0F)) - m1;
                    for (0..32) |l| dst[b * 256 + j + 32 + l] = d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2;
                    is += 2;
                }
            }
        },
        .q5_k => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 176 ..][0..176];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const dmin = fp16ToF32(std.mem.readInt(u16, blk[2..4], .little));
                const sc = blk[4..16];
                const qh = blk[16..48];
                const ql = blk[48..176];
                var is: usize = 0;
                var bm1: u8 = 1;
                var bm2: u8 = 2;
                var j: usize = 0;
                while (j < 256) : (j += 64) {
                    const sm0 = getScaleMinK4(is, sc);
                    const sm1 = getScaleMinK4(is + 1, sc);
                    const d1 = d * @as(f32, @floatFromInt(sm0.d));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const d2 = d * @as(f32, @floatFromInt(sm1.d));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const q = ql[(j / 2)..][0..32];
                    for (0..32) |l| {
                        const v1: u8 = (q[l] & 0x0F) + (if ((qh[l] & bm1) != 0) @as(u8, 16) else 0);
                        const v2: u8 = (q[l] >> 4) + (if ((qh[l] & bm2) != 0) @as(u8, 16) else 0);
                        dst[b * 256 + j + l] = d1 * @as(f32, @floatFromInt(v1)) - m1;
                        dst[b * 256 + j + 32 + l] = d2 * @as(f32, @floatFromInt(v2)) - m2;
                    }
                    is += 2;
                    bm1 <<= 2;
                    bm2 <<= 2;
                }
            }
        },
        .q6_k => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 210 ..][0..210];
                const ql_all = blk[0..128];
                const qh_all = blk[128..192];
                const sc_all = blk[192..208];
                const d = fp16ToF32(std.mem.readInt(u16, blk[208..210], .little));
                var n: usize = 0;
                while (n < 256) : (n += 128) {
                    const ql = ql_all[(n / 2)..];
                    const qh = qh_all[(n / 4)..];
                    const sc = sc_all[(n / 16)..];
                    for (0..32) |l| {
                        const is = l / 16;
                        const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const s0: i8 = @bitCast(sc[is + 0]);
                        const s2: i8 = @bitCast(sc[is + 2]);
                        const s4: i8 = @bitCast(sc[is + 4]);
                        const s6: i8 = @bitCast(sc[is + 6]);
                        dst[b * 256 + n + l + 0] = d * @as(f32, @floatFromInt(s0)) * @as(f32, @floatFromInt(q1));
                        dst[b * 256 + n + l + 32] = d * @as(f32, @floatFromInt(s2)) * @as(f32, @floatFromInt(q2));
                        dst[b * 256 + n + l + 64] = d * @as(f32, @floatFromInt(s4)) * @as(f32, @floatFromInt(q3));
                        dst[b * 256 + n + l + 96] = d * @as(f32, @floatFromInt(s6)) * @as(f32, @floatFromInt(q4));
                    }
                }
            }
        },
        .iq2_xxs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 66 ..][0..66];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                for (0..8) |ib| {
                    const aux_idx = qs[ib * 8 ..][0..4];
                    const aux_sig = std.mem.readInt(u32, qs[ib * 8 + 4 ..][0..4], .little);
                    const db = d * (0.5 + @as(f32, @floatFromInt(aux_sig >> 28))) * 0.25;
                    for (0..4) |l| {
                        const gv = iq.iq2xxsGrid(aux_idx[l]);
                        const signs = iq.ksignsIq2xs(@intCast((aux_sig >> @intCast(7 * l)) & 127));
                        for (0..8) |j| {
                            const mag: f32 = @floatFromInt(@as(u8, @truncate(gv >> @intCast(j * 8))));
                            const s: f32 = if ((signs & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = db * mag * s;
                        }
                    }
                }
            }
        },
        .iq2_xs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 74 ..][0..74];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                const scales = blk[66..74];
                for (0..8) |ib| {
                    const db0 = d * (0.5 + @as(f32, @floatFromInt(scales[ib] & 0x0F))) * 0.25;
                    const db1 = d * (0.5 + @as(f32, @floatFromInt(scales[ib] >> 4))) * 0.25;
                    for (0..4) |l| {
                        const q = std.mem.readInt(u16, qs[(ib * 4 + l) * 2 ..][0..2], .little);
                        const gv = iq.iq2xsGrid(q & 511);
                        const signs = iq.ksignsIq2xs(q >> 9);
                        const db = if (l < 2) db0 else db1;
                        for (0..8) |j| {
                            const mag: f32 = @floatFromInt(@as(u8, @truncate(gv >> @intCast(j * 8))));
                            const s: f32 = if ((signs & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = db * mag * s;
                        }
                    }
                }
            }
        },
        .iq2_s => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 82 ..][0..82];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..34];
                const signs = blk[34..66];
                const qh = blk[66..74];
                const scales = blk[74..82];
                for (0..8) |ib| {
                    const db0 = d * (0.5 + @as(f32, @floatFromInt(scales[ib] & 0x0F))) * 0.25;
                    const db1 = d * (0.5 + @as(f32, @floatFromInt(scales[ib] >> 4))) * 0.25;
                    for (0..4) |l| {
                        const dl = if (l < 2) db0 else db1;
                        const idx: usize = @as(usize, qs[ib * 4 + l]) | ((@as(usize, qh[ib]) << @intCast(8 - 2 * l)) & 0x300);
                        const gv = iq.iq2sGrid(idx);
                        const sb = signs[ib * 4 + l];
                        for (0..8) |j| {
                            const mag: f32 = @floatFromInt(@as(u8, @truncate(gv >> @intCast(j * 8))));
                            const s: f32 = if ((sb & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = dl * mag * s;
                        }
                    }
                }
            }
        },
        .iq1_s => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 50 ..][0..50];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..34];
                const qh = blk[34..50];
                for (0..8) |ib| {
                    const qhv = std.mem.readInt(u16, qh[ib * 2 ..][0..2], .little);
                    const dl = d * @as(f32, @floatFromInt(2 * ((qhv >> 12) & 7) + 1));
                    const delta: f32 = if ((qhv & 0x8000) != 0) -iq.iq1s_delta else iq.iq1s_delta;
                    for (0..4) |l| {
                        const idx: usize = @as(usize, qs[ib * 4 + l]) | ((@as(usize, (qhv >> @intCast(3 * l)) & 7)) << 8);
                        const gv = iq.iq1sGrid(idx);
                        for (0..8) |j| {
                            const g_val: i8 = @bitCast(@as(u8, @truncate(gv >> @intCast(j * 8))));
                            dst[b * 256 + ib * 32 + l * 8 + j] = dl * (@as(f32, @floatFromInt(g_val)) + delta);
                        }
                    }
                }
            }
        },
        .iq1_m => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 56 ..][0..56];
                const qs = blk[0..32];
                const qh = blk[32..48];
                var sc: [4]u16 = undefined;
                for (0..4) |si| sc[si] = std.mem.readInt(u16, blk[48 + si * 2 ..][0..2], .little);
                const scale_u16: u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
                const d = fp16ToF32(scale_u16);
                for (0..8) |ib| {
                    const sh0: u4 = @intCast(6 * (ib % 2));
                    const dl1 = d * @as(f32, @floatFromInt(2 * ((sc[ib / 2] >> sh0) & 0x7) + 1));
                    const dl2 = d * @as(f32, @floatFromInt(2 * ((sc[ib / 2] >> (sh0 + 3)) & 0x7) + 1));
                    const qs_sub = qs[ib * 4 ..][0..4];
                    const qh_sub = qh[ib * 2 ..][0..2];
                    const idxs = [4]usize{
                        @as(usize, qs_sub[0]) | ((@as(usize, qh_sub[0]) << 8) & 0x700),
                        @as(usize, qs_sub[1]) | ((@as(usize, qh_sub[0]) << 4) & 0x700),
                        @as(usize, qs_sub[2]) | ((@as(usize, qh_sub[1]) << 8) & 0x700),
                        @as(usize, qs_sub[3]) | ((@as(usize, qh_sub[1]) << 4) & 0x700),
                    };
                    const deltas = [4]f32{
                        if ((qh_sub[0] & 0x08) != 0) -iq.iq1s_delta else iq.iq1s_delta,
                        if ((qh_sub[0] & 0x80) != 0) -iq.iq1s_delta else iq.iq1s_delta,
                        if ((qh_sub[1] & 0x08) != 0) -iq.iq1s_delta else iq.iq1s_delta,
                        if ((qh_sub[1] & 0x80) != 0) -iq.iq1s_delta else iq.iq1s_delta,
                    };
                    for (0..4) |l| {
                        const dl = if (l < 2) dl1 else dl2;
                        const gv = iq.iq1sGrid(idxs[l]);
                        for (0..8) |j| {
                            const g_val: i8 = @bitCast(@as(u8, @truncate(gv >> @intCast(j * 8))));
                            dst[b * 256 + ib * 32 + l * 8 + j] = dl * (@as(f32, @floatFromInt(g_val)) + deltas[l]);
                        }
                    }
                }
            }
        },
        .iq3_xxs => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 98 ..][0..98];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                const sas = blk[66..98];
                for (0..8) |ib| {
                    const aux32 = std.mem.readInt(u32, sas[ib * 4 ..][0..4], .little);
                    const db = d * (0.5 + @as(f32, @floatFromInt(aux32 >> 28))) * 0.5;
                    for (0..4) |l| {
                        const signs = iq.ksignsIq2xs(@intCast((aux32 >> @intCast(7 * l)) & 127));
                        const g1 = iq.iq3xxsGrid(qs[ib * 8 + 2 * l + 0]);
                        const g2 = iq.iq3xxsGrid(qs[ib * 8 + 2 * l + 1]);
                        for (0..4) |j| {
                            const m1: f32 = @floatFromInt(@as(u8, @truncate(g1 >> @intCast(j * 8))));
                            const m2: f32 = @floatFromInt(@as(u8, @truncate(g2 >> @intCast(j * 8))));
                            const s1: f32 = if ((signs & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                            const s2: f32 = if ((signs & iq.kmask_iq2xs[j + 4]) != 0) -1.0 else 1.0;
                            dst[b * 256 + ib * 32 + l * 8 + j] = db * m1 * s1;
                            dst[b * 256 + ib * 32 + l * 8 + 4 + j] = db * m2 * s2;
                        }
                    }
                }
            }
        },
        .iq3_s => {
            const nb = k / 256;
            for (0..nb) |b| {
                const blk = raw[b * 110 ..][0..110];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const qs = blk[2..66];
                const qh = blk[66..74];
                const signs = blk[74..106];
                const scales = blk[106..110];
                var ib: usize = 0;
                while (ib < 8) : (ib += 2) {
                    const db1 = d * @as(f32, @floatFromInt(1 + 2 * (scales[ib / 2] & 0x0F)));
                    const db2 = d * @as(f32, @floatFromInt(1 + 2 * (scales[ib / 2] >> 4)));
                    for (0..4) |l| {
                        const idx1: usize = @as(usize, qs[ib * 8 + 2 * l]) | ((@as(usize, qh[ib]) << @intCast(8 - 2 * l)) & 256);
                        const idx2: usize = @as(usize, qs[ib * 8 + 2 * l + 1]) | ((@as(usize, qh[ib]) << @intCast(7 - 2 * l)) & 256);
                        const g1 = iq.iq3sGrid(idx1);
                        const g2 = iq.iq3sGrid(idx2);
                        const sb = signs[ib * 4 + l];
                        for (0..4) |j| {
                            const m1: f32 = @floatFromInt(@as(u8, @truncate(g1 >> @intCast(j * 8))));
                            const m2: f32 = @floatFromInt(@as(u8, @truncate(g2 >> @intCast(j * 8))));
                            dst[b * 256 + ib * 32 + l * 8 + j] = db1 * m1 * (if ((sb & iq.kmask_iq2xs[j]) != 0) @as(f32, -1.0) else 1.0);
                            dst[b * 256 + ib * 32 + l * 8 + 4 + j] = db1 * m2 * (if ((sb & iq.kmask_iq2xs[j + 4]) != 0) @as(f32, -1.0) else 1.0);
                        }
                    }
                    for (0..4) |l| {
                        const idx1: usize = @as(usize, qs[(ib + 1) * 8 + 2 * l]) | ((@as(usize, qh[ib + 1]) << @intCast(8 - 2 * l)) & 256);
                        const idx2: usize = @as(usize, qs[(ib + 1) * 8 + 2 * l + 1]) | ((@as(usize, qh[ib + 1]) << @intCast(7 - 2 * l)) & 256);
                        const g1 = iq.iq3sGrid(idx1);
                        const g2 = iq.iq3sGrid(idx2);
                        const sb = signs[(ib + 1) * 4 + l];
                        for (0..4) |j| {
                            const m1: f32 = @floatFromInt(@as(u8, @truncate(g1 >> @intCast(j * 8))));
                            const m2: f32 = @floatFromInt(@as(u8, @truncate(g2 >> @intCast(j * 8))));
                            dst[b * 256 + (ib + 1) * 32 + l * 8 + j] = db2 * m1 * (if ((sb & iq.kmask_iq2xs[j]) != 0) @as(f32, -1.0) else 1.0);
                            dst[b * 256 + (ib + 1) * 32 + l * 8 + 4 + j] = db2 * m2 * (if ((sb & iq.kmask_iq2xs[j + 4]) != 0) @as(f32, -1.0) else 1.0);
                        }
                    }
                }
            }
        },
        else => unreachable,
    }
}

pub inline fn dotF32Simd(a: []const f32, b: []const f32) f32 {
    var acc0: F32x8 = @splat(0.0);
    var acc1: F32x8 = @splat(0.0);
    var i: usize = 0;
    const n = a.len;
    while (i + 16 <= n) : (i += 16) {
        const va0: F32x8 = a[i..][0..8].*;
        const vb0: F32x8 = b[i..][0..8].*;
        const va1: F32x8 = a[i + 8 ..][0..8].*;
        const vb1: F32x8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(F32x8, va0, vb0, acc0);
        acc1 = @mulAdd(F32x8, va1, vb1, acc1);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

pub inline fn avx2Lookup16x32(lut16: [16]i8, idx32: I8x32) I8x32 {
    if (comptime @import("builtin").cpu.arch == .x86_64 and std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx2)) {
        var lut32: [32]i8 = undefined;
        @memcpy(lut32[0..16], &lut16);
        @memcpy(lut32[16..32], &lut16);
        const vlut: I8x32 = lut32;
        return asm ("vpshufb %[idx], %[lut], %[res]"
            : [res] "=x" (-> I8x32),
            : [lut] "x" (vlut),
              [idx] "x" (idx32),
        );
    } else {
        var out: [32]i8 = undefined;
        const arr: [32]i8 = idx32;
        for (0..32) |i| out[i] = lut16[@intCast(@as(u8, @bitCast(arr[i])) & 0x0F)];
        return out;
    }
}

pub fn dotRowQ8BatchAvx2(
    t: gguf.GgmlType,
    raw: []const u8,
    xq: []const ActQ8_32Cpu,
    nb32: usize,
    m: usize,
    out: *[12]f32,
) void {
    for (0..m) |ti| out[ti] = 0.0;
    const nb256 = nb32 / 8;

    switch (t) {
        .q4_xe2 => {
            const U8x16 = @Vector(16, u8);
            const lo_mask16: U8x16 = @splat(0x0F);
            const sh4_16: @Vector(16, u3) = @splat(4);
            const shuf_mask = [32]i32{
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
            };
            const qs = raw[0 .. nb32 * 16];
            const sc = raw[nb32 * 16 ..];
            if (m == 1) {
                var acc0: f32 = 0.0;
                var acc1: f32 = 0.0;
                var b: usize = 0;
                while (b + 1 < nb32) : (b += 2) {
                    const r0: U8x16 = qs[b * 16 ..][0..16].*;
                    const r1: U8x16 = qs[(b + 1) * 16 ..][0..16].*;
                    const uv0: U8x32 = @shuffle(u8, r0 & lo_mask16, r0 >> sh4_16, shuf_mask);
                    const uv1: U8x32 = @shuffle(u8, r1 & lo_mask16, r1 >> sh4_16, shuf_mask);
                    const d0 = fp16ToF32(std.mem.readInt(u16, sc[b * 2 ..][0..2], .little));
                    const d1 = fp16ToF32(std.mem.readInt(u16, sc[(b + 1) * 2 ..][0..2], .little));
                    const xp0 = &xq[b];
                    const xp1 = &xq[b + 1];
                    acc0 = @mulAdd(f32, d0, @mulAdd(f32, @as(f32, @floatFromInt(dotU8S8x32Avx2(uv0, xp0.q))), xp0.d, -8.0 * xp0.s), acc0);
                    acc1 = @mulAdd(f32, d1, @mulAdd(f32, @as(f32, @floatFromInt(dotU8S8x32Avx2(uv1, xp1.q))), xp1.d, -8.0 * xp1.s), acc1);
                }
                if (b < nb32) {
                    const r0: U8x16 = qs[b * 16 ..][0..16].*;
                    const uv0: U8x32 = @shuffle(u8, r0 & lo_mask16, r0 >> sh4_16, shuf_mask);
                    const d0 = fp16ToF32(std.mem.readInt(u16, sc[b * 2 ..][0..2], .little));
                    const xp0 = &xq[b];
                    acc0 = @mulAdd(f32, d0, @mulAdd(f32, @as(f32, @floatFromInt(dotU8S8x32Avx2(uv0, xp0.q))), xp0.d, -8.0 * xp0.s), acc0);
                }
                out[0] = acc0 + acc1;
                return;
            }
            for (0..nb32) |b| {
                const d = fp16ToF32(std.mem.readInt(u16, sc[b * 2 ..][0..2], .little));
                const raw16: U8x16 = qs[b * 16 ..][0..16].*;
                const uv: U8x32 = @shuffle(u8, raw16 & lo_mask16, raw16 >> sh4_16, shuf_mask);
                for (0..m) |ti| {
                    const xp = &xq[ti * nb32 + b];
                    out[ti] += d * (@as(f32, @floatFromInt(dotU8S8x32Avx2(uv, xp.q))) * xp.d - 8.0 * xp.s);
                }
            }
        },
        .q8_xe2 => {
            const qs = raw[0 .. nb32 * 32];
            const sc = raw[nb32 * 32 ..];
            for (0..nb32) |b| {
                const d = fp16ToF32(std.mem.readInt(u16, sc[b * 2 ..][0..2], .little));
                const wi: I8x32 = @bitCast(qs[b * 32 ..][0..32].*);
                for (0..m) |ti| {
                    const xp = &xq[ti * nb32 + b];
                    out[ti] += @as(f32, @floatFromInt(dotS8S8x32Avx2(wi, xp.q))) * (d * xp.d);
                }
            }
        },
        .iq3_s => {
            var acc: [12]F32x8 = @splat(@as(F32x8, @splat(0.0)));
            for (0..nb256) |sb| {
                const blk = raw[sb * 110 ..][0..110];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                for (0..8) |ib| {
                    const scb = blk[106 + (ib >> 1)];
                    const sc: u32 = if ((ib & 1) != 0) (scb >> 4) else (scb & 15);
                    const db = d * @as(f32, @floatFromInt(1 + 2 * sc));
                    const wu = unpackIq3s32(blk[2 + ib * 8 ..][0..8], blk[66 + ib]);
                    const sg_off = 74 + ib * 4;
                    const vm = makeSignMask32(blk[sg_off], blk[sg_off + 1], blk[sg_off + 2], blk[sg_off + 3]);
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        const f: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu, applySignsVec32(xp.q, vm)));
                        acc[ti] = @mulAdd(F32x8, @splat(db * xp.d), f, acc[ti]);
                    }
                }
            }
            for (0..m) |ti| out[ti] = @reduce(.Add, acc[ti]);
        },
        .iq3_xxs => {
            var acc: [12]F32x8 = @splat(@as(F32x8, @splat(0.0)));
            for (0..nb256) |sb| {
                const blk = raw[sb * 98 ..][0..98];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little)) * 0.5;
                for (0..8) |ib| {
                    const aux = std.mem.readInt(u32, blk[66 + ib * 4 ..][0..4], .little);
                    const db = d * (0.5 + @as(f32, @floatFromInt(aux >> 28)));
                    const wu = unpackIq3xxs32(blk[2 + ib * 8 ..][0..8]);
                    const vm = makeSignMask32(KSIGNS_IQ2XS_U8[aux & 127], KSIGNS_IQ2XS_U8[(aux >> 7) & 127], KSIGNS_IQ2XS_U8[(aux >> 14) & 127], KSIGNS_IQ2XS_U8[(aux >> 21) & 127]);
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        const f: F32x8 = @floatFromInt(dotU8S8x32VecAvx2(wu, applySignsVec32(xp.q, vm)));
                        acc[ti] = @mulAdd(F32x8, @splat(db * xp.d), f, acc[ti]);
                    }
                }
            }
            for (0..m) |ti| out[ti] = @reduce(.Add, acc[ti]);
        },
        .iq4_nl => {
            const lut: [16]i8 = comptime blk: {
                var arr: [16]i8 = undefined;
                for (0..16) |i| arr[i] = iq.kvaluesIq4nl(i);
                break :blk arr;
            };
            for (0..nb32) |b| {
                const blk = raw[b * 18 ..][0..18];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                var idx_arr: [32]i8 = undefined;
                inline for (0..16) |j| {
                    idx_arr[j] = @intCast(blk[2 + j] & 0x0F);
                    idx_arr[16 + j] = @intCast(blk[2 + j] >> 4);
                }
                const wi = avx2Lookup16x32(lut, idx_arr);
                for (0..m) |ti| {
                    const xp = &xq[ti * nb32 + b];
                    out[ti] += @as(f32, @floatFromInt(dotS8S8x32Avx2(wi, xp.q))) * (d * xp.d);
                }
            }
        },
        .iq4_xs => {
            const lut: [16]i8 = comptime blk: {
                var arr: [16]i8 = undefined;
                for (0..16) |i| arr[i] = iq.kvaluesIq4nl(i);
                break :blk arr;
            };
            for (0..nb256) |sb| {
                const blk = raw[sb * 136 ..][0..136];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const sh = std.mem.readInt(u16, blk[2..4], .little);
                const sl = blk[4..8];
                const qs = blk[8..136];
                for (0..8) |ib| {
                    const lo: i32 = @intCast((sl[ib / 2] >> @intCast(4 * (ib & 1))) & 0x0F);
                    const hi: i32 = @intCast(((sh >> @intCast(2 * ib)) & 3) << 4);
                    const dl = d * @as(f32, @floatFromInt((lo | hi) - 32));
                    const qsub = qs[ib * 16 ..][0..16];
                    var idx_arr: [32]i8 = undefined;
                    inline for (0..16) |j| {
                        idx_arr[j] = @intCast(qsub[j] & 0x0F);
                        idx_arr[16 + j] = @intCast(qsub[j] >> 4);
                    }
                    const wi = avx2Lookup16x32(lut, idx_arr);
                    for (0..m) |ti| {
                        const xp = &xq[ti * nb32 + sb * 8 + ib];
                        out[ti] += @as(f32, @floatFromInt(dotS8S8x32Avx2(wi, xp.q))) * (dl * xp.d);
                    }
                }
            }
        },
        .q4_k => {
            for (0..nb256) |sb| {
                const blk = raw[sb * 144 ..][0..144];
                const d = fp16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const dmin = fp16ToF32(std.mem.readInt(u16, blk[2..4], .little));
                const sc = blk[4..16];
                const qs = blk[16..144];
                var is: usize = 0;
                var j: usize = 0;
                while (j < 256) : (j += 64) {
                    const sm0 = getScaleMinK4(is, sc);
                    const sm1 = getScaleMinK4(is + 1, sc);
                    const d1 = d * @as(f32, @floatFromInt(sm0.d));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const d2 = d * @as(f32, @floatFromInt(sm1.d));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const q = qs[(j / 2)..][0..32];
                    var u0_arr: [32]u8 = undefined;
                    var u1_arr: [32]u8 = undefined;
                    inline for (0..32) |l| {
                        u0_arr[l] = q[l] & 0x0F;
                        u1_arr[l] = q[l] >> 4;
                    }
                    const qv0: U8x32 = u0_arr;
                    const qv1: U8x32 = u1_arr;
                    for (0..m) |ti| {
                        const xp0 = &xq[ti * nb32 + sb * 8 + is];
                        const xp1 = &xq[ti * nb32 + sb * 8 + is + 1];
                        out[ti] += @as(f32, @floatFromInt(dotU8S8x32Avx2(qv0, xp0.q))) * (d1 * xp0.d) - m1 * xp0.s;
                        out[ti] += @as(f32, @floatFromInt(dotU8S8x32Avx2(qv1, xp1.q))) * (d2 * xp1.d) - m2 * xp1.s;
                    }
                    is += 2;
                }
            }
        },
        else => {
            var w_buf: [2048]f32 = undefined;
            const n_elem = nb32 * 32;
            dequantRowScalar(t, raw, w_buf[0..n_elem]);
            for (0..nb32) |b| {
                const wb = w_buf[b * 32 ..][0..32];
                for (0..m) |ti| {
                    const xp = &xq[ti * nb32 + b];
                    var s: f32 = 0.0;
                    for (0..32) |j| s += wb[j] * @as(f32, @floatFromInt(xp.q[j]));
                    out[ti] += s * xp.d;
                }
            }
        },
    }
}

pub fn quantQ4Xe2Row(src: []const f32, dst: []u8) void {
    const nb = src.len / 32;
    const qs = dst[0 .. nb * 16];
    const sc = dst[nb * 16 ..];
    const alphas = [_]f32{ 1.0, 0.94, 0.87, 0.80 };
    for (0..nb) |b| {
        const x = src[b * 32 ..][0..32];
        var max_pos: f32 = 0.0;
        var min_neg: f32 = 0.0;
        for (x) |v| {
            if (v > max_pos) max_pos = v;
            if (v < min_neg) min_neg = v;
        }
        const d_base: f32 = @max(max_pos / 7.0, -min_neg / 8.0);
        if (d_base <= 0.0) {
            std.mem.writeInt(u16, sc[b * 2 ..][0..2], 0, .little);
            @memset(qs[b * 16 ..][0..16], 0x88);
            continue;
        }

        // MSE-optimal scale search: evaluate clipped initial scales + least-squares refinement.
        var best_d: f16 = @floatCast(d_base);
        var best_err: f32 = std.math.inf(f32);
        var best_q: [32]i8 = undefined;

        for (alphas) |alpha| {
            var d_cur: f32 = d_base * alpha;
            for (0..2) |_| {
                const d_cand: f16 = @floatCast(d_cur);
                const d_eval: f32 = @floatCast(d_cand);
                if (d_eval <= 0.0) break;
                const inv: f32 = 1.0 / d_eval;
                var q_tmp: [32]i8 = undefined;
                var err: f32 = 0.0;
                var xq_sum: f32 = 0.0;
                var qq_sum: f32 = 0.0;
                for (0..32) |j| {
                    const qf = std.math.clamp(@round(x[j] * inv), -8.0, 7.0);
                    q_tmp[j] = @intFromFloat(qf);
                    const diff = x[j] - qf * d_eval;
                    err += diff * diff;
                    xq_sum += x[j] * qf;
                    qq_sum += qf * qf;
                }
                if (err < best_err) {
                    best_err = err;
                    best_d = d_cand;
                    best_q = q_tmp;
                }
                if (qq_sum > 0.0 and xq_sum > 0.0) {
                    d_cur = xq_sum / qq_sum;
                } else break;
            }
        }

        std.mem.writeInt(u16, sc[b * 2 ..][0..2], @bitCast(best_d), .little);
        for (0..16) |j| {
            const q0: u8 = @intCast(@as(i32, best_q[j]) + 8);
            const q1: u8 = @intCast(@as(i32, best_q[16 + j]) + 8);
            qs[b * 16 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
}

test "MSE-refined quantQ4Xe2Row beats naive amax/7 quantization on outlier weights" {
    var src: [64]f32 = undefined;
    for (0..64) |i| {
        const s: f32 = if (i % 2 == 0) 1.0 else -1.0;
        src[i] = s * (0.05 + 0.01 * @as(f32, @floatFromInt(i % 19)));
    }
    // Inject realistic heavy-tailed outliers (1 per 32-element block)
    src[3] = 1.35;
    src[41] = -1.50;

    var packed_mse: [36]u8 = undefined;
    quantQ4Xe2Row(&src, &packed_mse);
    var dec_mse: [64]f32 = undefined;
    dequantRowScalar(.q4_xe2, &packed_mse, &dec_mse);

    // Compute MSE of naive amax/7 quantization for comparison
    var mse_refined: f64 = 0;
    var mse_naive: f64 = 0;
    for (0..2) |b| {
        const x = src[b * 32 ..][0..32];
        var amax: f32 = 0;
        for (x) |v| amax = @max(amax, @abs(v));
        const d: f32 = @floatCast(@as(f16, @floatCast(amax / 7.0)));
        const inv = 1.0 / d;
        for (0..32) |j| {
            const qf = std.math.clamp(@round(x[j] * inv), -8.0, 7.0);
            const dn = @as(f64, x[j]) - @as(f64, qf * d);
            const dr = @as(f64, x[j]) - @as(f64, dec_mse[b * 32 + j]);
            mse_naive += dn * dn;
            mse_refined += dr * dr;
        }
    }
    try std.testing.expect(mse_refined < mse_naive * 0.85);
}

pub fn quantQ8Xe2Row(src: []const f32, dst: []u8) void {
    const nb = src.len / 32;
    const qs = dst[0 .. nb * 32];
    const sc = dst[nb * 32 ..];
    for (0..nb) |b| {
        const x = src[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (x) |v| amax = @max(amax, @abs(v));
        const d_f16: f16 = @floatCast(if (amax > 0.0) amax / 127.0 else 0.0);
        const d: f32 = @floatCast(d_f16);
        const inv: f32 = if (d > 0.0) 1.0 / d else 0.0;
        std.mem.writeInt(u16, sc[b * 2 ..][0..2], @bitCast(d_f16), .little);
        for (0..32) |j| {
            const q: i8 = @intFromFloat(std.math.clamp(@round(x[j] * inv), -127.0, 127.0));
            qs[b * 32 + j] = @bitCast(q);
        }
    }
}

test "IQ1 and IQ2 scalar dequantizers decode GGML superblocks accurately" {
    var out: [256]f32 = undefined;
    const one_f16: u16 = @bitCast(@as(f16, 1.0));

    // IQ2_XXS: d=1.0, ib=0 has aux_idx={1,2,3,4}, aux_sig scale=3 (db = 1*(0.5+3)*0.25 = 0.875), sign idx=1 for l=0
    {
        var blk: [66]u8 = @splat(0);
        std.mem.writeInt(u16, blk[0..2], one_f16, .little);
        blk[2] = 1;
        std.mem.writeInt(u32, blk[6..10], (@as(u32, 3) << 28) | 1, .little);
        dequantRowScalar(.iq2_xxs, &blk, &out);
        const gv = iq.iq2xxsGrid(1);
        const signs = iq.ksignsIq2xs(1);
        for (0..8) |j| {
            const mag: f32 = @floatFromInt(@as(u8, @truncate(gv >> @intCast(j * 8))));
            const s: f32 = if ((signs & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
            try std.testing.expectApproxEqAbs(0.875 * mag * s, out[j], 1e-6);
        }
    }

    // IQ2_XS: d=1.0, scales[0]=0x21 (db0=0.375, db1=0.625), qs[0]=(5<<9)|7, qs[2]=(2<<9)|300
    {
        var blk: [74]u8 = @splat(0);
        std.mem.writeInt(u16, blk[0..2], one_f16, .little);
        blk[66] = 0x21;
        std.mem.writeInt(u16, blk[2..4], (5 << 9) | 7, .little);
        std.mem.writeInt(u16, blk[6..8], (2 << 9) | 300, .little);
        dequantRowScalar(.iq2_xs, &blk, &out);
        const gv0 = iq.iq2xsGrid(7);
        const s0 = iq.ksignsIq2xs(5);
        for (0..8) |j| {
            const mag: f32 = @floatFromInt(@as(u8, @truncate(gv0 >> @intCast(j * 8))));
            const s: f32 = if ((s0 & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
            try std.testing.expectApproxEqAbs(0.375 * mag * s, out[j], 1e-6);
        }
        const gv2 = iq.iq2xsGrid(300);
        const s2 = iq.ksignsIq2xs(2);
        for (0..8) |j| {
            const mag: f32 = @floatFromInt(@as(u8, @truncate(gv2 >> @intCast(j * 8))));
            const s: f32 = if ((s2 & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
            try std.testing.expectApproxEqAbs(0.625 * mag * s, out[16 + j], 1e-6);
        }
    }

    // IQ2_S: d=1.0, qs[0]=5, signs[0]=0xAA, qh[0]=0x03 (idx0 = 5 | 0x300 = 773), scales[0]=0x40 (db0=0.125, db1=1.125)
    {
        var blk: [82]u8 = @splat(0);
        std.mem.writeInt(u16, blk[0..2], one_f16, .little);
        blk[2] = 5;
        blk[34] = 0xAA;
        blk[66] = 0x03;
        blk[74] = 0x40;
        dequantRowScalar(.iq2_s, &blk, &out);
        const gv = iq.iq2sGrid(773);
        for (0..8) |j| {
            const mag: f32 = @floatFromInt(@as(u8, @truncate(gv >> @intCast(j * 8))));
            const s: f32 = if ((0xAA & iq.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
            try std.testing.expectApproxEqAbs(0.125 * mag * s, out[j], 1e-6);
        }
    }

    // IQ1_S: d=1.0, qs[0]=11, qh[0]=(1<<15)|(2<<12)|3 (delta=-0.125, dl=5, idx0=11|(3<<8)=779)
    {
        var blk: [50]u8 = @splat(0);
        std.mem.writeInt(u16, blk[0..2], one_f16, .little);
        blk[2] = 11;
        std.mem.writeInt(u16, blk[34..36], 0x8000 | (2 << 12) | 3, .little);
        dequantRowScalar(.iq1_s, &blk, &out);
        const gv = iq.iq1sGrid(779);
        for (0..8) |j| {
            const g_val: i8 = @bitCast(@as(u8, @truncate(gv >> @intCast(j * 8))));
            try std.testing.expectApproxEqAbs(5.0 * (@as(f32, @floatFromInt(g_val)) - 0.125), out[j], 1e-6);
        }
    }

    // IQ1_M: pack d=1.0 (0x3C00) into top nibbles of sc[0..3]: sc[2]|=0xC000, sc[3]|=0x3000; low scales for ib=0: sc[0]|=(2<<0)|(1<<3) -> dl1=5, dl2=3
    {
        var blk: [56]u8 = @splat(0);
        blk[0] = 9; // qs[0]
        blk[2] = 13; // qs[2]
        blk[32] = 0x0B; // qh[0]: low 3 bits=3 -> idx0=9|0x300=777, bit 3 set -> delta0=-0.125
        blk[33] = 0x05; // qh[1]: low 3 bits=5 -> idx2=13|0x500=1293, bit 3 clear -> delta2=+0.125
        const sc0: u16 = ((one_f16 & 0x000F) << 12) | (2 << 0) | (1 << 3);
        const sc1: u16 = ((one_f16 & 0x00F0) << 8);
        const sc2: u16 = ((one_f16 & 0x0F00) << 4);
        const sc3: u16 = (one_f16 & 0xF000);
        std.mem.writeInt(u16, blk[48..50], sc0, .little);
        std.mem.writeInt(u16, blk[50..52], sc1, .little);
        std.mem.writeInt(u16, blk[52..54], sc2, .little);
        std.mem.writeInt(u16, blk[54..56], sc3, .little);
        dequantRowScalar(.iq1_m, &blk, &out);
        const gv0 = iq.iq1sGrid(777);
        for (0..8) |j| {
            const g_val: i8 = @bitCast(@as(u8, @truncate(gv0 >> @intCast(j * 8))));
            try std.testing.expectApproxEqAbs(5.0 * (@as(f32, @floatFromInt(g_val)) - 0.125), out[j], 1e-6);
        }
        const gv2 = iq.iq1sGrid(1293);
        for (0..8) |j| {
            const g_val: i8 = @bitCast(@as(u8, @truncate(gv2 >> @intCast(j * 8))));
            try std.testing.expectApproxEqAbs(3.0 * (@as(f32, @floatFromInt(g_val)) + 0.125), out[16 + j], 1e-6);
        }
    }
}
