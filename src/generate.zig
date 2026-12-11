const std = @import("std");
const Engine = @import("engine.zig").Engine;
const dflash_mod = @import("dflash.zig");
const mtp_mod = @import("mtp.zig");
const g = @import("geometry.zig");
const tokenizer = @import("tokenizer.zig");
const ui = @import("ui.zig");
const Io = std.Io;

pub const CjkGuard = tokenizer.CjkGuard;

pub const SampleConfig = struct {
    temperature: f32 = 1.0,
    think_temperature: ?f32 = null,
    top_p: f32 = 0.95,
    min_p: f32 = 0.02,
    top_k: usize = 20,
    presence_penalty: f32 = 0.15,
    think_budget: usize = 0,
    start_in_think: bool = false,
    seed: u64 = 0,
    cjk_guard: CjkGuard = .auto,
    ban_cjk: ?bool = null,
    ignore_eos: bool = false,
    prefix_end: usize = 0,
    stop_seqs: []const []const u8 = &.{},

    pub fn active(self: SampleConfig, in_think: bool) SampleConfig {
        if (in_think) {
            if (self.think_temperature) |tt| {
                if (tt >= 0.0) {
                    var copy = self;
                    copy.temperature = tt;
                    return copy;
                }
            }
        }
        return self;
    }
};

pub const TokenCallback = struct {
    ctx: *anyopaque,
    on_piece: *const fn (ctx: *anyopaque, piece: []const u8) anyerror!void,
};

pub const Result = struct {
    text: []u8,
    reason: []const u8,
    stop_sequence: ?[]const u8 = null,
    input_tokens: usize,
    reused_tokens: usize = 0,
    generated: usize,
    prefill_secs: f64,
    decode_secs: f64,
    cache_hit_rate: f64,
    spec_al: f64 = 0.0,
    output_ids: []u32,

    pub fn deinit(r: Result, alloc: std.mem.Allocator) void {
        alloc.free(r.text);
        alloc.free(r.output_ids);
    }
};

pub fn seconds(io: Io, begin: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(begin.durationTo(Io.Clock.awake.now(io)).nanoseconds)) * 1e-9;
}

fn appendDecoded(engine: *Engine, alloc: std.mem.Allocator, buf: *std.ArrayList(u8), id: u32) ![]const u8 {
    const start = buf.items.len;
    const s = engine.tokenizer.words[id];
    const show = std.mem.eql(u8, s, "<think>") or std.mem.eql(u8, s, "</think>") or
        std.mem.eql(u8, s, "<tool_call>") or std.mem.eql(u8, s, "</tool_call>");
    try engine.tokenizer.appendPiece(alloc, buf, id, show);
    return buf.items[start..];
}

const StopMatch = struct {
    pos: usize,
    seq: []const u8,
};

fn findStopSeq(buf: []const u8, recent_len: usize, stop_seqs: []const []const u8) ?StopMatch {
    if (stop_seqs.len == 0 or buf.len == 0) return null;
    var max_len: usize = 0;
    for (stop_seqs) |sq| {
        if (sq.len > max_len) max_len = sq.len;
    }
    if (max_len == 0) return null;
    const win_start = buf.len -| (recent_len + max_len);
    var best: ?StopMatch = null;
    for (stop_seqs) |sq| {
        if (sq.len == 0) continue;
        if (std.mem.indexOfPos(u8, buf, win_start, sq)) |pos| {
            if (best == null or pos < best.?.pos) {
                best = .{ .pos = pos, .seq = sq };
            }
        }
    }
    return best;
}

fn recentRunawayPenalty(recent: []const u32, id: u32) f32 {
    if (recent.len < 10) return 0.0;
    var count: usize = 0;
    for (recent) |t| {
        if (t == id) count += 1;
    }
    if (count < 10) return 0.0;
    return 1.5 * @as(f32, @floatFromInt(count - 9));
}

fn sampleLogitsSeenRecent(logits: []const f32, cfg: SampleConfig, rng: *std.Random.DefaultPrng, seen: ?[]const bool, recent: []const u32, ban_mask: ?[]const bool) !u32 {
    if (cfg.temperature <= 0.0) {
        var best: u32 = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (logits, 0..) |v_raw, id| {
            if (!std.math.isFinite(v_raw)) return error.NonFiniteLogits;
            if (ban_mask != null and id < ban_mask.?.len and ban_mask.?[id]) continue;
            const v = v_raw - recentRunawayPenalty(recent, @intCast(id));
            if (v > best_v) {
                best = @intCast(id);
                best_v = v;
            }
        }
        if (!std.math.isFinite(best_v)) return error.NonFiniteLogits;
        return best;
    }
    const Cand = struct { id: u32, v: f32 };
    const k = @min(@max(cfg.top_k, 1), 64);
    var top: [64]Cand = undefined;
    for (0..k) |i| top[i] = .{ .id = 0, .v = -std.math.inf(f32) };
    const non_neg_pen = cfg.presence_penalty >= 0.0;
    for (logits, 0..) |v_raw, id| {
        if (!std.math.isFinite(v_raw)) continue;
        if (non_neg_pen and v_raw <= top[k - 1].v) continue;
        if (ban_mask != null and id < ban_mask.?.len and ban_mask.?[id]) continue;
        var v = if (seen != null and cfg.presence_penalty > 0.0 and seen.?[id]) v_raw - cfg.presence_penalty else v_raw;
        if (recent.len >= 10) v -= recentRunawayPenalty(recent, @intCast(id));
        if (v > top[k - 1].v) {
            var pos: usize = k - 1;
            while (pos > 0 and v > top[pos - 1].v) : (pos -= 1) top[pos] = top[pos - 1];
            top[pos] = .{ .id = @intCast(id), .v = v };
        }
    }
    if (!std.math.isFinite(top[0].v)) return error.NonFiniteLogits;
    const mx = top[0].v;
    const inv_t = 1.0 / cfg.temperature;
    var probs: [64]f32 = undefined;
    var sum: f32 = 0;
    for (0..k) |i| {
        if (!std.math.isFinite(top[i].v)) {
            probs[i] = 0;
            continue;
        }
        probs[i] = @exp((top[i].v - mx) * inv_t);
        sum += probs[i];
    }
    const max_prob = probs[0] / sum;
    const min_p_thresh = max_prob * cfg.min_p;
    var cum: f32 = 0;
    var cut: usize = 0;
    for (0..k) |i| {
        if (!std.math.isFinite(top[i].v)) break;
        const p = probs[i] / sum;
        if (i > 0 and cfg.min_p > 0.0 and p < min_p_thresh) break;
        probs[i] = p;
        cum += p;
        cut = i + 1;
        if (cum >= cfg.top_p) break;
    }
    if (cut == 0) cut = 1;
    var r = rng.random().float(f32) * cum;
    for (0..cut) |i| {
        r -= probs[i];
        if (r <= 0) return top[i].id;
    }
    return top[cut - 1].id;
}

fn sampleLogitsSeen(logits: []const f32, cfg: SampleConfig, rng: *std.Random.DefaultPrng, seen: ?[]const bool, ban_mask: ?[]const bool) !u32 {
    return sampleLogitsSeenRecent(logits, cfg, rng, seen, &.{}, ban_mask);
}

fn sampleLogits(logits: []const f32, cfg: SampleConfig, rng: *std.Random.DefaultPrng) !u32 {
    return sampleLogitsSeen(logits, cfg, rng, null, null);
}

fn topKDist(logits: []const f32, cfg: SampleConfig, seen: ?[]const bool, ban_mask: ?[]const bool, out_ids: *[64]u32, out_p: *[64]f32) usize {
    const k = @min(@max(cfg.top_k, 1), 64);
    var vals: [64]f32 = undefined;
    for (0..k) |j| {
        out_ids[j] = 0;
        vals[j] = -std.math.inf(f32);
    }
    const non_neg_pen = cfg.presence_penalty >= 0.0;
    for (logits, 0..) |v_raw, id| {
        if (!std.math.isFinite(v_raw)) continue;
        if (non_neg_pen and v_raw <= vals[k - 1]) continue;
        if (ban_mask != null and id < ban_mask.?.len and ban_mask.?[id]) continue;
        const v = if (seen != null and cfg.presence_penalty > 0.0 and seen.?[id]) v_raw - cfg.presence_penalty else v_raw;
        if (v > vals[k - 1]) {
            var pos: usize = k - 1;
            while (pos > 0 and v > vals[pos - 1]) : (pos -= 1) {
                vals[pos] = vals[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
            }
            vals[pos] = v;
            out_ids[pos] = @intCast(id);
        }
    }
    if (!std.math.isFinite(vals[0])) return 0;
    const inv_t = 1.0 / @max(cfg.temperature, 1e-5);
    var sum: f32 = 0;
    for (0..k) |j| {
        if (!std.math.isFinite(vals[j])) {
            out_p[j] = 0;
            continue;
        }
        out_p[j] = @exp((vals[j] - vals[0]) * inv_t);
        sum += out_p[j];
    }
    if (sum <= 0) return 0;
    const min_p_thresh = (out_p[0] / sum) * cfg.min_p;
    var cum: f32 = 0;
    var cut: usize = 0;
    for (0..k) |j| {
        if (!std.math.isFinite(vals[j])) break;
        const p = out_p[j] / sum;
        if (j > 0 and cfg.min_p > 0.0 and p < min_p_thresh) break;
        out_p[j] = p;
        cum += p;
        cut = j + 1;
        if (cum >= cfg.top_p) break;
    }
    if (cut == 0) cut = 1;
    for (0..cut) |j| out_p[j] /= cum;
    return cut;
}

fn tokenProbSeen(logits: []const f32, target_id: u32, cfg: SampleConfig, seen: ?[]const bool, ban_mask: ?[]const bool) f32 {
    if (ban_mask != null and target_id < ban_mask.?.len and ban_mask.?[target_id]) return 0.0;
    if (cfg.temperature <= 0.0) {
        var best: u32 = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, id| {
            if (ban_mask != null and id < ban_mask.?.len and ban_mask.?[id]) continue;
            if (v > best_v) {
                best = @intCast(id);
                best_v = v;
            }
        }
        return if (std.math.isFinite(best_v) and best == target_id) 1.0 else 0.0;
    }
    var ids: [64]u32 = undefined;
    var probs: [64]f32 = undefined;
    const cut = topKDist(logits, cfg, seen, ban_mask, &ids, &probs);
    for (0..cut) |j| {
        if (ids[j] == target_id) return probs[j];
    }
    return 0.0;
}

fn sampleResidualSeen(target_logits: []const f32, draft_logits: []const f32, cfg: SampleConfig, seen: ?[]const bool, ban_mask: ?[]const bool, rng: *std.Random.DefaultPrng) !u32 {
    var t_ids: [64]u32 = undefined;
    var t_p: [64]f32 = undefined;
    const t_cut = topKDist(target_logits, cfg, seen, ban_mask, &t_ids, &t_p);
    if (t_cut == 0) return sampleLogitsSeen(target_logits, cfg, rng, seen, ban_mask);

    var d_ids: [64]u32 = undefined;
    var d_p: [64]f32 = undefined;
    const d_cut = topKDist(draft_logits, cfg, seen, ban_mask, &d_ids, &d_p);

    var r_prob: [64]f32 = undefined;
    var r_sum: f32 = 0;
    for (0..t_cut) |j| {
        const tid = t_ids[j];
        var pd: f32 = 0.0;
        for (0..d_cut) |dj| {
            if (d_ids[dj] == tid) {
                pd = d_p[dj];
                break;
            }
        }
        const diff = @max(0.0, t_p[j] - pd);
        r_prob[j] = diff;
        r_sum += diff;
    }
    if (r_sum <= 1e-7) return sampleLogitsSeen(target_logits, cfg, rng, seen, ban_mask);
    var u = rng.random().float(f32) * r_sum;
    for (0..t_cut) |j| {
        u -= r_prob[j];
        if (u <= 0) return t_ids[j];
    }
    return t_ids[t_cut - 1];
}

fn topKDistFromCands(
    c_ids: []const u32,
    c_vals: []const f32,
    cfg: SampleConfig,
    seen: ?[]const bool,
    recent: []const u32,
    ban_mask: ?[]const bool,
    out_ids: *[64]u32,
    out_p: *[64]f32,
) usize {
    const k = @min(@max(cfg.top_k, 1), 64);
    var vals: [64]f32 = undefined;
    for (0..k) |j| {
        out_ids[j] = 0;
        vals[j] = -std.math.inf(f32);
    }
    const non_neg_pen = cfg.presence_penalty >= 0.0;
    for (c_ids, c_vals) |id, v_raw| {
        if (!std.math.isFinite(v_raw)) continue;
        if (non_neg_pen and v_raw <= vals[k - 1]) continue;
        if (ban_mask != null and id < ban_mask.?.len and ban_mask.?[id]) continue;
        var v = if (seen != null and cfg.presence_penalty > 0.0 and id < g.vocab and seen.?[id]) v_raw - cfg.presence_penalty else v_raw;
        if (recent.len >= 10) v -= recentRunawayPenalty(recent, id);
        if (v > vals[k - 1]) {
            var pos: usize = k - 1;
            while (pos > 0 and v > vals[pos - 1]) : (pos -= 1) {
                vals[pos] = vals[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
            }
            vals[pos] = v;
            out_ids[pos] = id;
        }
    }
    if (!std.math.isFinite(vals[0])) return 0;
    if (cfg.temperature <= 0.0) {
        out_p[0] = 1.0;
        return 1;
    }
    const inv_t = 1.0 / @max(cfg.temperature, 1e-5);
    var sum: f32 = 0;
    for (0..k) |j| {
        if (!std.math.isFinite(vals[j])) {
            out_p[j] = 0;
            continue;
        }
        out_p[j] = @exp((vals[j] - vals[0]) * inv_t);
        sum += out_p[j];
    }
    if (sum <= 0) return 0;
    const min_p_thresh = (out_p[0] / sum) * cfg.min_p;
    var cum: f32 = 0;
    var cut: usize = 0;
    for (0..k) |j| {
        if (!std.math.isFinite(vals[j])) break;
        const p = out_p[j] / sum;
        if (j > 0 and cfg.min_p > 0.0 and p < min_p_thresh) break;
        out_p[j] = p;
        cum += p;
        cut = j + 1;
        if (cum >= cfg.top_p) break;
    }
    if (cut == 0) cut = 1;
    for (0..cut) |j| out_p[j] /= cum;
    return cut;
}

fn sampleCands(
    c_ids: []const u32,
    c_vals: []const f32,
    cfg: SampleConfig,
    seen: ?[]const bool,
    recent: []const u32,
    ban_mask: ?[]const bool,
    rng: *std.Random.DefaultPrng,
) !u32 {
    var ids: [64]u32 = undefined;
    var probs: [64]f32 = undefined;
    const cut = topKDistFromCands(c_ids, c_vals, cfg, seen, recent, ban_mask, &ids, &probs);
    if (cut == 0) return error.NonFiniteLogits;
    if (cfg.temperature <= 0.0 or cut == 1) return ids[0];
    var u = rng.random().float(f32);
    for (0..cut) |j| {
        u -= probs[j];
        if (u <= 0.0) return ids[j];
    }
    return ids[cut - 1];
}

fn sampleResidualDflashDist(
    t_ids: []const u32,
    t_p: []const f32,
    cand_ids: *const [dflash_mod.selector_top_k]u32,
    q_row: *const [dflash_mod.selector_top_k]f32,
    rng: *std.Random.DefaultPrng,
) u32 {
    var r_prob: [64]f32 = undefined;
    var r_sum: f32 = 0.0;
    for (t_ids, t_p, 0..) |tid, tp, j| {
        var qd: f32 = 0.0;
        for (0..dflash_mod.selector_top_k) |c| {
            if (cand_ids[c] == tid) {
                qd = q_row[c];
                break;
            }
        }
        const diff = @max(0.0, tp - qd);
        r_prob[j] = diff;
        r_sum += diff;
    }
    if (r_sum <= 1e-7) {
        var u = rng.random().float(f32);
        for (t_ids, t_p) |tid, tp| {
            u -= tp;
            if (u <= 0.0) return tid;
        }
        return t_ids[t_ids.len - 1];
    }
    var u = rng.random().float(f32) * r_sum;
    for (t_ids, 0..) |tid, j| {
        u -= r_prob[j];
        if (u <= 0.0) return tid;
    }
    return t_ids[t_ids.len - 1];
}

fn sampleResidualDflash(
    target_logits: []const f32,
    cand_ids: *const [dflash_mod.selector_top_k]u32,
    q_row: *const [dflash_mod.selector_top_k]f32,
    cfg: SampleConfig,
    seen: ?[]const bool,
    ban_mask: ?[]const bool,
    rng: *std.Random.DefaultPrng,
) !u32 {
    var t_ids: [64]u32 = undefined;
    var t_p: [64]f32 = undefined;
    const t_cut = topKDist(target_logits, cfg, seen, ban_mask, &t_ids, &t_p);
    if (t_cut == 0) return sampleLogitsSeen(target_logits, cfg, rng, seen, ban_mask);
    var r_prob: [64]f32 = undefined;
    var r_sum: f32 = 0.0;
    for (0..t_cut) |j| {
        const tid = t_ids[j];
        var qd: f32 = 0.0;
        for (0..dflash_mod.selector_top_k) |c| {
            if (cand_ids[c] == tid) {
                qd = q_row[c];
                break;
            }
        }
        const diff = @max(0.0, t_p[j] - qd);
        r_prob[j] = diff;
        r_sum += diff;
    }
    if (r_sum <= 1e-7) return sampleLogitsSeen(target_logits, cfg, rng, seen, ban_mask);
    var u = rng.random().float(f32) * r_sum;
    for (0..t_cut) |j| {
        u -= r_prob[j];
        if (u <= 0.0) return t_ids[j];
    }
    return t_ids[t_cut - 1];
}


fn topKDistFromFullLogits(
    logits: []const f32,
    cfg: SampleConfig,
    seen: ?[]const bool,
    recent: []const u32,
    ban_mask: ?[]const bool,
    out_ids: *[64]u32,
    out_p: *[64]f32,
) usize {
    var top_ids: [64]u32 = @splat(0);
    var top_vals: [64]f32 = @splat(-std.math.inf(f32));
    var count: usize = 0;
    _ = recent;
    const pen = cfg.presence_penalty;
    const max_k: usize = if (cfg.top_k > 0 and cfg.top_k < 64) cfg.top_k else 64;
    for (logits, 0..) |raw_v, idx| {
        if (!std.math.isFinite(raw_v)) continue;
        if (ban_mask) |bm| {
            if (idx < bm.len and bm[idx]) continue;
        }
        var v = raw_v;
        if (pen > 0.0) {
            if (seen) |sn| {
                if (idx < sn.len and sn[idx]) v -= pen;
            }
        }
        if (count == max_k and v <= top_vals[max_k - 1]) continue;
        var pos: usize = if (count < max_k) count else max_k - 1;
        if (count < max_k) count += 1;
        while (pos > 0 and v > top_vals[pos - 1]) : (pos -= 1) {
            top_vals[pos] = top_vals[pos - 1];
            top_ids[pos] = top_ids[pos - 1];
        }
        top_vals[pos] = v;
        top_ids[pos] = @intCast(idx);
    }
    if (count == 0) return 0;
    if (cfg.temperature <= 0.0) {
        out_ids[0] = top_ids[0];
        out_p[0] = 1.0;
        return 1;
    }
    const inv_t = 1.0 / cfg.temperature;
    const max_v = top_vals[0];
    var sum: f32 = 0.0;
    for (0..count) |j| {
        const p = @exp((top_vals[j] - max_v) * inv_t);
        out_ids[j] = top_ids[j];
        out_p[j] = p;
        sum += p;
    }
    if (sum <= 0.0) {
        out_p[0] = 1.0;
        return 1;
    }
    const inv_s = 1.0 / sum;
    for (0..count) |j| out_p[j] *= inv_s;

    var cut = count;
    if (cfg.min_p > 0.0) {
        const thresh = cfg.min_p * out_p[0];
        var k: usize = 1;
        while (k < cut and out_p[k] >= thresh) : (k += 1) {}
        cut = k;
    }
    if (cfg.top_p < 1.0) {
        var cum: f32 = 0.0;
        var k: usize = 0;
        while (k < cut) : (k += 1) {
            cum += out_p[k];
            if (cum >= cfg.top_p) {
                k += 1;
                break;
            }
        }
        cut = @max(@as(usize, 1), @min(k, cut));
    }
    var renorm: f32 = 0.0;
    for (0..cut) |j| renorm += out_p[j];
    if (renorm > 0.0) {
        const inv_r = 1.0 / renorm;
        for (0..cut) |j| out_p[j] *= inv_r;
    }
    return cut;
}

fn sampleResidualMtpDist(
    t_ids: []const u32,
    t_p: []const f32,
    q_ids: []const u32,
    q_p: []const f32,
    rng: *std.Random.DefaultPrng,
) u32 {
    var rem: [64]f32 = @splat(0.0);
    var sum: f32 = 0.0;
    for (t_ids, t_p, 0..) |tid, tp, i| {
        var qp: f32 = 0.0;
        for (q_ids, q_p) |qid, qv| {
            if (qid == tid) {
                qp = qv;
                break;
            }
        }
        const diff = @max(@as(f32, 0.0), tp - qp);
        rem[i] = diff;
        sum += diff;
    }
    if (sum > 1e-12) {
        var u = rng.random().float(f32) * sum;
        for (0..t_ids.len) |i| {
            u -= rem[i];
            if (u <= 0.0) return t_ids[i];
        }
        return t_ids[t_ids.len - 1];
    }
    return t_ids[0];
}

pub fn runEx(
    io: Io,
    engine: *Engine,
    alloc: std.mem.Allocator,
    prompt: []const u32,
    limit: usize,
    sample_cfg: SampleConfig,
    cb: ?TokenCallback,
) !Result {
    if (limit == 0 or prompt.len == 0 or prompt.len > engine.context or limit > engine.context - prompt.len)
        return error.InvalidTokenBudget;

    engine.setUsmActive(false);

    var reused: usize = 0;
    const prev_len = engine.tokens.items.len;
    const ckpt_len = if (engine.ckpt_valid) engine.ckpt_tokens.items.len else 0;
    const prev_vis_ok = (prev_len > 0 and prompt.len > prev_len and
        std.mem.eql(u32, prompt[0..prev_len], engine.tokens.items) and
        engine.last_vision_hash == engine.visionPrefixHash(engine.countImagePads(engine.tokens.items)));
    const ckpt_vis_ok = (!prev_vis_ok and ckpt_len > 0 and prompt.len >= ckpt_len and
        std.mem.eql(u32, prompt[0..ckpt_len], engine.ckpt_tokens.items) and
        engine.last_vision_hash == engine.visionPrefixHash(engine.countImagePads(engine.ckpt_tokens.items)));
    if (prev_vis_ok) {
        reused = prev_len;
        engine.vision_cursor = engine.countImagePads(engine.tokens.items);
    } else if (ckpt_vis_ok) {
        try engine.restorePrefillCheckpoint();
        reused = ckpt_len;
        engine.vision_cursor = engine.countImagePads(engine.tokens.items);
    } else if (!engine.in_side_req and (try engine.tryRestoreFromPool(prompt)) != null) {
        reused = engine.tokens.items.len;
        engine.vision_cursor = engine.countImagePads(engine.tokens.items);
    } else {
        if (prompt.len >= 512 and (prev_len > 0 or ckpt_len > 0)) {
            var lcp_p: usize = 0;
            const mp = @min(prompt.len, prev_len);
            while (lcp_p < mp and prompt[lcp_p] == engine.tokens.items[lcp_p]) : (lcp_p += 1) {}
            var lcp_c: usize = 0;
            const mc = @min(prompt.len, ckpt_len);
            while (lcp_c < mc and prompt[lcp_c] == engine.ckpt_tokens.items[lcp_c]) : (lcp_c += 1) {}
            if (engine.profile_detail) {
                std.debug.print("[cache] miss: prompt={d} prev={d} (lcp {d}) ckpt={d} (lcp {d})\n", .{ prompt.len, prev_len, lcp_p, ckpt_len, lcp_c });
            } else {
                ui.printCacheMiss(prompt.len);
            }
        }
        if (!engine.in_side_req) engine.saveCurrentToPool();
        try engine.reset();
        engine.ckpt_valid = false;
        engine.vision_cursor = 0;
    }
    engine.dflash_tap_start = if (prompt.len > dflash_mod.window_size) prompt.len - dflash_mod.window_size else 0;
    const phase = Io.Clock.awake.now(io);
    const suffix = prompt[reused..];
    if (reused > 0) {
        ui.printCacheHit(reused, prompt.len, suffix.len);
    }
    engine.prefill_base_off = 0;
    engine.prefill_total_new = suffix.len;
    engine.prefill_start_ns = phase.nanoseconds;
    defer {
        engine.prefill_base_off = 0;
        engine.prefill_total_new = 0;
        engine.prefill_start_ns = 0;
        ui.clearLine();
    }
    const pin_target: usize = if (!engine.in_side_req and sample_cfg.prefix_end >= 256 and
        reused < sample_cfg.prefix_end and sample_cfg.prefix_end < prompt.len and
        !engine.hasPinnedPrefix(prompt[0..sample_cfg.prefix_end]))
        sample_cfg.prefix_end - reused
    else
        0;
    var pinned_done = (pin_target == 0);
    var off: usize = 0;
    var next_log: usize = 2048;
    var macro_scratch: ?Engine.MacroScratch = null;
    defer if (macro_scratch) |*ms| ms.deinit(engine);
    while (off < suffix.len) {
        if (engine.isCancelled()) {
            if (reused > 0 and engine.ckpt_valid and engine.ckpt_tokens.items.len == reused) {
                engine.restorePrefillCheckpoint() catch { engine.reset() catch {}; engine.ckpt_valid = false; };
            } else if (off > 0) {
                engine.reset() catch {};
                engine.ckpt_valid = false;
            }
            return error.ClientDisconnected;
        }
        const seg_end = if (!pinned_done and off < pin_target) pin_target else suffix.len;
        const rem = seg_end - off;
        const can_macro = (rem > g.prefill_chunk and engine.qsa_gpu and reused + off + @min(rem, g.macro_prefill_max) <= engine.qsa_rows);
        if (can_macro) {
            const take: usize = @min(g.macro_prefill_max, @min(rem, engine.qsa_rows - (reused + off)));
            const is_last = (off + take == suffix.len);
            if (macro_scratch == null) {
                macro_scratch = try Engine.MacroScratch.init(engine, @min(g.macro_prefill_max, suffix.len));
            }
            engine.prefill_base_off = off;
            engine.forwardPrefillMacroWithScratch(suffix[off..][0..take], is_last, &macro_scratch.?) catch |err| {
                if (err == error.ClientDisconnected) {
                    if (reused > 0 and engine.ckpt_valid and engine.ckpt_tokens.items.len == reused) {
                        engine.restorePrefillCheckpoint() catch { engine.reset() catch {}; engine.ckpt_valid = false; };
                    } else {
                        engine.reset() catch {};
                        engine.ckpt_valid = false;
                    }
                }
                return err;
            };
            off += take;
            if (!pinned_done and off == pin_target) {
                engine.savePinnedPrefixToPool();
                pinned_done = true;
            }
            const dt = seconds(io, phase);
            const tps_m = if (dt > 0) @as(f64, @floatFromInt(off)) / dt else 0.0;
            if (engine.profile_detail) {
                ui.clearLine();
                std.debug.print("[prefill] {d}/{d} tokens ({d:.1} tok/s) [MACRO]\n", .{ off, suffix.len, tps_m });
            } else {
                ui.updatePrefill(off, suffix.len, tps_m, off / 1024);
            }
            next_log = off + 2048;
            continue;
        }
        const take: usize = @min(g.prefill_chunk, rem);
        const is_last = (off + take == suffix.len);
        if (take >= 4 and engine.qsa_gpu and reused + off + take <= engine.qsa_rows) {
            try engine.forwardPrefillBatch(suffix[off..][0..take], is_last);
        } else {
            for (suffix[off..][0..take], 0..) |id, j| {
                if ((j & 31) == 31 and engine.isCancelled()) {
                    engine.reset() catch {};
                    engine.ckpt_valid = false;
                    return error.ClientDisconnected;
                }
                try engine.forward(id, is_last and j + 1 == take);
            }
        }
        off += take;
        if (!pinned_done and off == pin_target) {
            engine.savePinnedPrefixToPool();
            pinned_done = true;
        }
        if (suffix.len >= 512 and (off >= next_log or off == suffix.len)) {
            const dt = seconds(io, phase);
            const tps_b = if (dt > 0) @as(f64, @floatFromInt(off)) / dt else 0.0;
            if (engine.profile_detail) {
                ui.clearLine();
                std.debug.print("[prefill] {d}/{d} tokens ({d:.1} tok/s)\n", .{ off, suffix.len, tps_b });
            } else {
                ui.updatePrefill(off, suffix.len, tps_b, off / 256);
            }
            next_log += 1024;
        }
    }
    ui.clearLine();
    const prefill_secs = seconds(io, phase);
    engine.last_vision_hash = engine.visionPrefixHash(engine.countImagePads(prompt));
    if (prompt.len >= 512) engine.savePrefillCheckpoint() catch {};

    engine.setUsmActive(true);
    const cache_before = engine.stats();
    const decode_phase = Io.Clock.awake.now(io);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    var reason: []const u8 = "length";
    var matched_stop: ?[]const u8 = null;
    var spec_al: f64 = 0.0;
    const eot = engine.tokenizer.vocab.get("<|im_end|>");
    var rng = std.Random.DefaultPrng.init(if (sample_cfg.seed != 0) sample_cfg.seed else @truncate(@as(u96, @bitCast(Io.Clock.awake.now(io).nanoseconds))));
    const seen_tok = try alloc.alloc(bool, g.vocab);
    defer alloc.free(seen_tok);
    @memset(seen_tok, false);
    const think_start_id = engine.tokenizer.vocab.get("<think>");
    const think_end_id = engine.tokenizer.vocab.get("</think>");
    var in_think_gen: bool = sample_cfg.start_in_think;
    var think_start_idx: usize = 0;
    var think_tok_count: usize = 0;

    const ban_cjk: bool = switch (sample_cfg.cjk_guard) {
        .on => true,
        .off => false,
        .auto => sample_cfg.ban_cjk orelse blk: {
            var has_cjk_prompt = false;
            for (prompt) |pid| {
                if (pid < engine.tokenizer.cjk_flags.len and engine.tokenizer.cjk_flags[pid]) {
                    has_cjk_prompt = true;
                    break;
                }
            }
            break :blk !has_cjk_prompt;
        },
    };
    var ban_owned: ?[]bool = null;
    defer if (ban_owned) |bo| alloc.free(bo);
    const ban_mask: ?[]const bool = if (sample_cfg.ignore_eos) blk_bm: {
        const bm = try alloc.alloc(bool, g.vocab);
        if (ban_cjk) {
            const n = @min(bm.len, engine.tokenizer.cjk_flags.len);
            @memcpy(bm[0..n], engine.tokenizer.cjk_flags[0..n]);
            if (n < bm.len) @memset(bm[n..], false);
        } else {
            @memset(bm, false);
        }
        if (engine.tokenizer.eos < bm.len) bm[engine.tokenizer.eos] = true;
        if (eot) |eid| if (eid < bm.len) {
            bm[eid] = true;
        };
        ban_owned = bm;
        break :blk_bm bm;
    } else if (ban_cjk) engine.tokenizer.cjk_flags else null;

    var i: usize = 0;
    if (engine.dflash) |df| {
        if (engine.qsa_gpu and engine.tokens.items.len + dflash_mod.block_size <= engine.qsa_rows) {
            engine.setUsmActive(false);
            engine.dflash_tap_start = 0;
            df.total_steps = 0;
            df.total_accepted = 0;

            var anchor = try sampleLogitsSeen(engine.logits, sample_cfg.active(in_think_gen), &rng, seen_tok, ban_mask);
            if (anchor == engine.tokenizer.eos or eot == anchor) {
                reason = "stop";
                i = limit;
            } else {
                const p0 = try appendDecoded(engine, alloc, &buf, anchor);
                if (cb) |callback| try callback.on_piece(callback.ctx, p0);
                try ids.append(alloc, anchor);
                if (anchor < g.vocab) seen_tok[anchor] = true;
                if (think_end_id != null and anchor == think_end_id.?) {
                    in_think_gen = false;
                } else if (think_start_id != null and anchor == think_start_id.?) {
                    in_think_gen = true;
                    think_start_idx = ids.items.len;
                    think_tok_count = 0;
                } else if (in_think_gen) {
                    think_tok_count += 1;
                }
                i += 1;
            }

            var draft_out: dflash_mod.DraftOut = undefined;
            var block_buf: [dflash_mod.block_size]u32 = undefined;
            var step_acc_sum: u64 = 0;
            var step_cnt: u64 = 0;
            var win_draft_ns: u64 = 0;
            var win_verify_ns: u64 = 0;
            var win_rb_ns: u64 = 0;
            const cands_per_row = dflash_mod.topk_chunks * dflash_mod.selector_top_k;
            const verify_ids: [*]const u32 = @ptrCast(@alignCast(engine.verify_topk_ids_pin.?));
            const verify_vals: [*]const f32 = @ptrCast(@alignCast(engine.verify_topk_vals_pin.?));

            while (i < limit) {
                if (engine.isCancelled()) return error.ClientDisconnected;
                const rem = limit - i;
                const pos0 = engine.tokens.items.len;
                const step_cfg = sample_cfg.active(in_think_gen);
                if (rem < 2 or pos0 + dflash_mod.block_size > engine.qsa_rows or pos0 + dflash_mod.block_size > engine.context) {
                    try engine.forward(anchor, true);
                    const recent_slice = if (ids.items.len > 32) ids.items[ids.items.len - 32 ..] else ids.items;
                    const next_id = try sampleLogitsSeenRecent(engine.logits, step_cfg, &rng, seen_tok, recent_slice, ban_mask);
                    if (next_id == engine.tokenizer.eos or eot == next_id) {
                        reason = "stop";
                        break;
                    }
                    const piece = try appendDecoded(engine, alloc, &buf, next_id);
                    if (cb) |callback| try callback.on_piece(callback.ctx, piece);
                    try ids.append(alloc, next_id);
                    if (next_id < g.vocab) seen_tok[next_id] = true;
                    if (think_end_id != null and next_id == think_end_id.?) {
                        in_think_gen = false;
                    } else if (think_start_id != null and next_id == think_start_id.?) {
                        in_think_gen = true;
                        think_start_idx = ids.items.len;
                        think_tok_count = 0;
                    }
                    anchor = next_id;
                    i += 1;
                    continue;
                }

                const m: usize = @min(engine.dflash_k, rem);
                const td0 = Io.Clock.awake.now(io);
                try df.draft(
                    anchor,
                    pos0,
                    m,
                    engine.embedding.ggml_type,
                    engine.embedding_data,
                    engine.output,
                    step_cfg.temperature,
                    step_cfg.top_p,
                    step_cfg.min_p,
                    step_cfg.presence_penalty,
                    seen_tok,
                    ban_mask,
                    &rng,
                    &draft_out,
                );
                const td1 = Io.Clock.awake.now(io);
                win_draft_ns += @intCast(td0.durationTo(td1).nanoseconds);
                block_buf[0] = anchor;
                for (0..m - 1) |t| block_buf[t + 1] = draft_out.tokens[t];

                try engine.verifyBlock(block_buf[0..m]);
                const tv1 = Io.Clock.awake.now(io);
                win_verify_ns += @intCast(td1.durationTo(tv1).nanoseconds);

                const recent_slice = if (ids.items.len > 32) ids.items[ids.items.len - 32 ..] else ids.items;
                var accepted: usize = 0;
                var bonus_token: u32 = 0;
                var hit_stop = false;
                var verify_in_think = in_think_gen;

                for (0..m - 1) |t| {
                    const c_ids = verify_ids[t * cands_per_row ..][0..cands_per_row];
                    const c_vals = verify_vals[t * cands_per_row ..][0..cands_per_row];
                    const d_tok = draft_out.tokens[t];
                    const verify_cfg = sample_cfg.active(verify_in_think);
                    var t_ids: [64]u32 = undefined;
                    var t_p: [64]f32 = undefined;
                    const t_cut = topKDistFromCands(c_ids, c_vals, verify_cfg, seen_tok, recent_slice, ban_mask, &t_ids, &t_p);
                    if (t_cut == 0) return error.NonFiniteLogits;

                    if (verify_cfg.temperature <= 0.0) {
                        const best = t_ids[0];
                        if (best == d_tok) {
                            accepted += 1;
                            if (d_tok == engine.tokenizer.eos or eot == d_tok) {
                                hit_stop = true;
                                break;
                            }
                            if (d_tok < g.vocab) seen_tok[d_tok] = true;
                            if (think_end_id != null and d_tok == think_end_id.?) {
                                verify_in_think = false;
                            } else if (think_start_id != null and d_tok == think_start_id.?) {
                                verify_in_think = true;
                            }
                        } else {
                            bonus_token = best;
                            break;
                        }
                    } else {
                        var p_d: f32 = 0.0;
                        for (0..t_cut) |j| {
                            if (t_ids[j] == d_tok) {
                                p_d = t_p[j];
                                break;
                            }
                        }
                        const q_d = @max(draft_out.q_rows[t][draft_out.chosen_idx[t]], 1e-12);
                        const u = rng.random().float(f32);
                        if (u * q_d < p_d) {
                            accepted += 1;
                            if (d_tok == engine.tokenizer.eos or eot == d_tok) {
                                hit_stop = true;
                                break;
                            }
                            if (d_tok < g.vocab) seen_tok[d_tok] = true;
                            if (think_end_id != null and d_tok == think_end_id.?) {
                                verify_in_think = false;
                            } else if (think_start_id != null and d_tok == think_start_id.?) {
                                verify_in_think = true;
                            }
                        } else {
                            bonus_token = sampleResidualDflashDist(t_ids[0..t_cut], t_p[0..t_cut], &draft_out.cand_ids[t], &draft_out.q_rows[t], &rng);
                            break;
                        }
                    }
                }
                if (!hit_stop and accepted == m - 1) {
                    const c_ids = verify_ids[(m - 1) * cands_per_row ..][0..cands_per_row];
                    const c_vals = verify_vals[(m - 1) * cands_per_row ..][0..cands_per_row];
                    bonus_token = try sampleCands(c_ids, c_vals, sample_cfg.active(verify_in_think), seen_tok, recent_slice, ban_mask, &rng);
                }

                const k_acc = accepted + 1;
                const tr0 = Io.Clock.awake.now(io);
                try engine.commitVerify(k_acc, m, pos0, block_buf[0..m]);
                const tr1 = Io.Clock.awake.now(io);
                win_rb_ns += @intCast(tr0.durationTo(tr1).nanoseconds);

                df.total_steps += 1;
                df.total_accepted += k_acc;
                step_cnt += 1;
                step_acc_sum += k_acc;

                var force_close_think = false;
                var last_piece: []const u8 = "";
                for (0..accepted) |t| {
                    const tok = draft_out.tokens[t];
                    if (tok == engine.tokenizer.eos or eot == tok) {
                        reason = "stop";
                        hit_stop = true;
                        break;
                    }
                    last_piece = try appendDecoded(engine, alloc, &buf, tok);
                    if (!in_think_gen and sample_cfg.stop_seqs.len > 0) {
                        if (findStopSeq(buf.items, last_piece.len, sample_cfg.stop_seqs)) |sm| {
                            buf.items.len = sm.pos;
                            matched_stop = sm.seq;
                            reason = "stop";
                            hit_stop = true;
                            break;
                        }
                    }
                    if (cb) |callback| try callback.on_piece(callback.ctx, last_piece);
                    try ids.append(alloc, tok);
                    if (think_end_id != null and tok == think_end_id.?) {
                        in_think_gen = false;
                    } else if (think_start_id != null and tok == think_start_id.?) {
                        in_think_gen = true;
                        think_start_idx = ids.items.len;
                        think_tok_count = 0;
                    } else if (in_think_gen) {
                        think_tok_count += 1;
                    }
                    i += 1;
                    if (i >= limit) break;
                }
                if (hit_stop or i >= limit) break;

                if (bonus_token == engine.tokenizer.eos or eot == bonus_token) {
                    reason = "stop";
                    break;
                }
                last_piece = try appendDecoded(engine, alloc, &buf, bonus_token);
                if (!in_think_gen and sample_cfg.stop_seqs.len > 0) {
                    if (findStopSeq(buf.items, last_piece.len, sample_cfg.stop_seqs)) |sm| {
                        buf.items.len = sm.pos;
                        matched_stop = sm.seq;
                        reason = "stop";
                        break;
                    }
                }
                if (cb) |callback| try callback.on_piece(callback.ctx, last_piece);
                try ids.append(alloc, bonus_token);
                if (bonus_token < g.vocab) seen_tok[bonus_token] = true;
                if (think_end_id != null and bonus_token == think_end_id.?) {
                    in_think_gen = false;
                } else if (think_start_id != null and bonus_token == think_start_id.?) {
                    in_think_gen = true;
                    think_start_idx = ids.items.len;
                    think_tok_count = 0;
                } else if (in_think_gen) {
                    think_tok_count += 1;
                    const loop_period: ?usize = if (think_tok_count >= 24 and think_end_id != null)
                        detectThinkingLoop(ids.items[think_start_idx..])
                    else
                        null;
                    const budget_hit = (sample_cfg.think_budget > 0 and think_tok_count >= sample_cfg.think_budget and think_end_id != null) and
                        ((last_piece.len > 0 and (last_piece[last_piece.len - 1] == '\n' or last_piece[last_piece.len - 1] == '.')) or think_tok_count >= sample_cfg.think_budget + 128);
                    if (loop_period != null or budget_hit) {
                        force_close_think = true;
                        ui.printThinkClosed(loop_period, think_tok_count);
                    }
                } else if (!sample_cfg.ignore_eos and ids.items.len >= 32) {
                    if (detectOutputLoop(ids.items)) |lp| {
                        ui.printOutputLoopStopped(lp, ids.items.len);
                        reason = "stop";
                        break;
                    }
                }
                i += 1;
                if (force_close_think and i < limit) {
                    try engine.forward(bonus_token, false);
                    const tid_end = think_end_id.?;
                    const end_piece = try appendDecoded(engine, alloc, &buf, tid_end);
                    if (cb) |callback| try callback.on_piece(callback.ctx, end_piece);
                    try ids.append(alloc, tid_end);
                    in_think_gen = false;
                    anchor = tid_end;
                    i += 1;
                } else {
                    anchor = bonus_token;
                }

                if (engine.profile_detail and step_cnt >= 16) {
                    const s_f: f64 = @floatFromInt(step_cnt);
                    const al = @as(f64, @floatFromInt(step_acc_sum)) / s_f;
                    const d_ms = @as(f64, @floatFromInt(win_draft_ns)) / (s_f * 1e6);
                    const v_ms = @as(f64, @floatFromInt(win_verify_ns)) / (s_f * 1e6);
                    const r_ms = @as(f64, @floatFromInt(win_rb_ns)) / (s_f * 1e6);
                    const tot_ms = d_ms + v_ms + r_ms;
                    const st_now = engine.stats();
                    const hr_now = (@import("engine.zig").Stats{ .hits = st_now.hits - cache_before.hits, .misses = st_now.misses - cache_before.misses }).hitRate() * 100.0;
                    std.debug.print("[dflash-prof] AL={d:.2}/{d} ({d:.1} tok/s | hits={d:.1}%) | draft={d:.2}ms verify={d:.2}ms commit+rb={d:.2}ms (step={d:.2}ms)\n", .{
                        al, engine.dflash_k, if (tot_ms > 0) al * 1000.0 / tot_ms else 0, hr_now, d_ms, v_ms, r_ms, tot_ms,
                    });
                    step_cnt = 0;
                    step_acc_sum = 0;
                    win_draft_ns = 0;
                    win_verify_ns = 0;
                    win_rb_ns = 0;
                }
            }
            if (df.total_steps > 0) {
                spec_al = @as(f64, @floatFromInt(df.total_accepted)) / @as(f64, @floatFromInt(df.total_steps));
            }
            i = limit;
        }
    } else if (engine.mtp) |mtp_head| {
        if (engine.qsa_gpu and mtp_head.has_h and engine.tokens.items.len + mtp_mod.max_k + 1 <= engine.qsa_rows) {
            engine.setUsmActive(false);
            mtp_head.total_steps = 0;
            mtp_head.total_accepted = 0;

            var anchor = try sampleLogitsSeen(engine.logits, sample_cfg.active(in_think_gen), &rng, seen_tok, ban_mask);
            if (anchor == engine.tokenizer.eos or eot == anchor) {
                reason = "stop";
                i = limit;
            } else {
                const p0 = try appendDecoded(engine, alloc, &buf, anchor);
                if (cb) |callback| try callback.on_piece(callback.ctx, p0);
                try ids.append(alloc, anchor);
                if (anchor < g.vocab) seen_tok[anchor] = true;
                if (think_end_id != null and anchor == think_end_id.?) {
                    in_think_gen = false;
                } else if (think_start_id != null and anchor == think_start_id.?) {
                    in_think_gen = true;
                    think_start_idx = ids.items.len;
                    think_tok_count = 0;
                } else if (in_think_gen) {
                    think_tok_count += 1;
                }
                i += 1;
            }

            var block_buf: [mtp_mod.max_k + 1]u32 = undefined;
            var draft_toks: [mtp_mod.max_k]u32 = undefined;
            var draft_q_ids: [mtp_mod.max_k][64]u32 = undefined;
            var draft_q_p: [mtp_mod.max_k][64]f32 = undefined;
            var draft_q_len: [mtp_mod.max_k]usize = @splat(0);
            var draft_q_chosen: [mtp_mod.max_k]f32 = @splat(1.0);

            var step_acc_sum: u64 = 0;
            var step_cnt: u64 = 0;
            var win_draft_ns: u64 = 0;
            var win_verify_ns: u64 = 0;
            var win_rb_ns: u64 = 0;
            const cands_per_row = dflash_mod.topk_chunks * dflash_mod.selector_top_k;
            const verify_ids: [*]const u32 = @ptrCast(@alignCast(engine.verify_topk_ids_pin.?));
            const verify_vals: [*]const f32 = @ptrCast(@alignCast(engine.verify_topk_vals_pin.?));

            while (i < limit) {
                if (engine.isCancelled()) return error.ClientDisconnected;
                const rem = limit - i;
                const pos0 = engine.tokens.items.len;
                const step_cfg = sample_cfg.active(in_think_gen);
                if (rem < 2 or pos0 + mtp_mod.max_k + 1 > engine.qsa_rows or pos0 + mtp_mod.max_k + 1 > engine.context or mtp_head.kv_pos + mtp_mod.max_k + 1 > engine.qsa_rows) {
                    try engine.forward(anchor, true);
                    const recent_slice = if (ids.items.len > 32) ids.items[ids.items.len - 32 ..] else ids.items;
                    const next_id = try sampleLogitsSeenRecent(engine.logits, step_cfg, &rng, seen_tok, recent_slice, ban_mask);
                    if (next_id == engine.tokenizer.eos or eot == next_id) {
                        reason = "stop";
                        break;
                    }
                    const piece = try appendDecoded(engine, alloc, &buf, next_id);
                    if (cb) |callback| try callback.on_piece(callback.ctx, piece);
                    try ids.append(alloc, next_id);
                    if (next_id < g.vocab) seen_tok[next_id] = true;
                    if (think_end_id != null and next_id == think_end_id.?) {
                        in_think_gen = false;
                    } else if (think_start_id != null and next_id == think_start_id.?) {
                        in_think_gen = true;
                        think_start_idx = ids.items.len;
                        think_tok_count = 0;
                    }
                    anchor = next_id;
                    i += 1;
                    continue;
                }

                const max_avail: usize = @min(rem - 1, mtp_mod.max_k);
                const base_k: usize = @min(engine.mtp_k, max_avail);
                const max_dyn_k: usize = if (engine.mtp_k >= 3) @min(@max(base_k, @as(usize, 6)), max_avail) else base_k;
                const base_kv_pos = mtp_head.kv_pos;
                const recent_slice = if (ids.items.len > 32) ids.items[ids.items.len - 32 ..] else ids.items;

                const td0 = Io.Clock.awake.now(io);
                var k_draft: usize = 0;
                var cum_conf: f32 = 1.0;
                for (0..max_dyn_k) |s| {
                    const h_in: [*]const u8 = if (s == 0) mtp_head.last_h_dev else mtp_head.cur_h_dev;
                    const tok_in: u32 = if (s == 0) anchor else draft_toks[s - 1];
                    try mtp_head.stepTopK(engine, tok_in, h_in, base_kv_pos + s, mtp_head.cur_h_dev);
                    const q_cut = topKDistFromCands(verify_ids[0..cands_per_row], verify_vals[0..cands_per_row], step_cfg, seen_tok, recent_slice, ban_mask, &draft_q_ids[s], &draft_q_p[s]);
                    if (q_cut == 0) return error.NonFiniteLogits;
                    draft_q_len[s] = q_cut;
                    var step_conf: f32 = 1.0;
                    if (step_cfg.temperature <= 0.0) {
                        draft_toks[s] = draft_q_ids[s][0];
                        draft_q_chosen[s] = 1.0;
                        // Estimate top-1 confidence from top-1 vs top-2 logit margin
                        var b0: f32 = -std.math.inf(f32);
                        var b1: f32 = -std.math.inf(f32);
                        for (verify_vals[0..cands_per_row]) |v_raw| {
                            if (!std.math.isFinite(v_raw)) continue;
                            if (v_raw > b0) {
                                b1 = b0;
                                b0 = v_raw;
                            } else if (v_raw > b1) {
                                b1 = v_raw;
                            }
                        }
                        if (std.math.isFinite(b0) and std.math.isFinite(b1)) {
                            const margin = std.math.clamp(b0 - b1, 0.0, 20.0);
                            step_conf = 1.0 / (1.0 + @exp(-margin));
                        }
                    } else {
                        var u = rng.random().float(f32);
                        var picked: usize = q_cut - 1;
                        for (0..q_cut) |j| {
                            u -= draft_q_p[s][j];
                            if (u <= 0.0) {
                                picked = j;
                                break;
                            }
                        }
                        draft_toks[s] = draft_q_ids[s][picked];
                        draft_q_chosen[s] = @max(draft_q_p[s][picked], 1e-12);
                        step_conf = draft_q_chosen[s];
                    }
                    k_draft = s + 1;
                    cum_conf *= step_conf;
                    // Stop on EOS/EOT draft
                    if (draft_toks[s] == engine.tokenizer.eos or eot == draft_toks[s]) break;
                    // Confidence-gated early stop (saves wasted draft passes on high-entropy steps)
                    // Never cut below base_k (m=4 is free in sealkv_verify_m4_splitk_sg16); extend past base_k only when very confident
                    if (k_draft >= base_k and (step_conf < 0.88 or cum_conf < 0.70)) break;
                }
                const m: usize = k_draft + 1;
                const td1 = Io.Clock.awake.now(io);
                win_draft_ns += @intCast(td0.durationTo(td1).nanoseconds);

                block_buf[0] = anchor;
                for (0..k_draft) |t| block_buf[t + 1] = draft_toks[t];

                try engine.verifyBlock(block_buf[0..m]);
                const tv1 = Io.Clock.awake.now(io);
                win_verify_ns += @intCast(td1.durationTo(tv1).nanoseconds);

                var accepted: usize = 0;
                var bonus_token: u32 = 0;
                var hit_stop = false;
                var verify_in_think = in_think_gen;

                for (0..k_draft) |t| {
                    const c_ids = verify_ids[t * cands_per_row ..][0..cands_per_row];
                    const c_vals = verify_vals[t * cands_per_row ..][0..cands_per_row];
                    const d_tok = draft_toks[t];
                    const verify_cfg = sample_cfg.active(verify_in_think);
                    var t_ids: [64]u32 = undefined;
                    var t_p: [64]f32 = undefined;
                    const t_cut = topKDistFromCands(c_ids, c_vals, verify_cfg, seen_tok, recent_slice, ban_mask, &t_ids, &t_p);
                    if (t_cut == 0) return error.NonFiniteLogits;

                    if (verify_cfg.temperature <= 0.0) {
                        const best = t_ids[0];
                        if (best == d_tok) {
                            accepted += 1;
                            if (d_tok == engine.tokenizer.eos or eot == d_tok) {
                                hit_stop = true;
                                break;
                            }
                            if (d_tok < g.vocab) seen_tok[d_tok] = true;
                            if (think_end_id != null and d_tok == think_end_id.?) {
                                verify_in_think = false;
                            } else if (think_start_id != null and d_tok == think_start_id.?) {
                                verify_in_think = true;
                            }
                        } else {
                            bonus_token = best;
                            break;
                        }
                    } else {
                        var p_d: f32 = 0.0;
                        for (0..t_cut) |j| {
                            if (t_ids[j] == d_tok) {
                                p_d = t_p[j];
                                break;
                            }
                        }
                        const q_d = draft_q_chosen[t];
                        const u = rng.random().float(f32);
                        if (u * q_d < p_d) {
                            accepted += 1;
                            if (d_tok == engine.tokenizer.eos or eot == d_tok) {
                                hit_stop = true;
                                break;
                            }
                            if (d_tok < g.vocab) seen_tok[d_tok] = true;
                            if (think_end_id != null and d_tok == think_end_id.?) {
                                verify_in_think = false;
                            } else if (think_start_id != null and d_tok == think_start_id.?) {
                                verify_in_think = true;
                            }
                        } else {
                            bonus_token = sampleResidualMtpDist(t_ids[0..t_cut], t_p[0..t_cut], draft_q_ids[t][0..draft_q_len[t]], draft_q_p[t][0..draft_q_len[t]], &rng);
                            break;
                        }
                    }
                }
                if (!hit_stop and accepted == k_draft) {
                    const c_ids = verify_ids[k_draft * cands_per_row ..][0..cands_per_row];
                    const c_vals = verify_vals[k_draft * cands_per_row ..][0..cands_per_row];
                    bonus_token = try sampleCands(c_ids, c_vals, sample_cfg.active(verify_in_think), seen_tok, recent_slice, ban_mask, &rng);
                }

                const k_acc = accepted + 1;
                const tr0 = Io.Clock.awake.now(io);
                try engine.commitVerify(k_acc, m, pos0, block_buf[0..m]);
                try mtp_head.commit(engine, base_kv_pos, k_draft, k_acc, draft_toks[k_draft - 1]);
                const tr1 = Io.Clock.awake.now(io);
                win_rb_ns += @intCast(tr0.durationTo(tr1).nanoseconds);

                mtp_head.total_steps += 1;
                mtp_head.total_accepted += k_acc;
                step_cnt += 1;
                step_acc_sum += k_acc;

                var force_close_think = false;
                var last_piece: []const u8 = "";
                for (0..accepted) |t| {
                    const tok = draft_toks[t];
                    if (tok == engine.tokenizer.eos or eot == tok) {
                        reason = "stop";
                        hit_stop = true;
                        break;
                    }
                    last_piece = try appendDecoded(engine, alloc, &buf, tok);
                    if (cb) |callback| try callback.on_piece(callback.ctx, last_piece);
                    try ids.append(alloc, tok);
                    if (think_end_id != null and tok == think_end_id.?) {
                        in_think_gen = false;
                    } else if (think_start_id != null and tok == think_start_id.?) {
                        in_think_gen = true;
                        think_start_idx = ids.items.len;
                        think_tok_count = 0;
                    } else if (in_think_gen) {
                        think_tok_count += 1;
                    }
                    i += 1;
                    if (i >= limit) break;
                }
                if (hit_stop or i >= limit) break;

                if (bonus_token == engine.tokenizer.eos or eot == bonus_token) {
                    reason = "stop";
                    break;
                }
                last_piece = try appendDecoded(engine, alloc, &buf, bonus_token);
                if (cb) |callback| try callback.on_piece(callback.ctx, last_piece);
                try ids.append(alloc, bonus_token);
                if (bonus_token < g.vocab) seen_tok[bonus_token] = true;
                if (think_end_id != null and bonus_token == think_end_id.?) {
                    in_think_gen = false;
                } else if (think_start_id != null and bonus_token == think_start_id.?) {
                    in_think_gen = true;
                    think_start_idx = ids.items.len;
                    think_tok_count = 0;
                } else if (in_think_gen) {
                    think_tok_count += 1;
                    const loop_period: ?usize = if (think_tok_count >= 24 and think_end_id != null)
                        detectThinkingLoop(ids.items[think_start_idx..])
                    else
                        null;
                    const budget_hit = (sample_cfg.think_budget > 0 and think_tok_count >= sample_cfg.think_budget and think_end_id != null) and
                        ((last_piece.len > 0 and (last_piece[last_piece.len - 1] == '\n' or last_piece[last_piece.len - 1] == '.')) or think_tok_count >= sample_cfg.think_budget + 128);
                    if (loop_period != null or budget_hit) {
                        force_close_think = true;
                        ui.printThinkClosed(loop_period, think_tok_count);
                    }
                } else if (!sample_cfg.ignore_eos and ids.items.len >= 32) {
                    if (detectOutputLoop(ids.items)) |lp| {
                        ui.printOutputLoopStopped(lp, ids.items.len);
                        reason = "stop";
                        break;
                    }
                }
                i += 1;
                if (force_close_think and i < limit) {
                    try engine.forward(bonus_token, false);
                    const tid_end = think_end_id.?;
                    const end_piece = try appendDecoded(engine, alloc, &buf, tid_end);
                    if (cb) |callback| try callback.on_piece(callback.ctx, end_piece);
                    try ids.append(alloc, tid_end);
                    in_think_gen = false;
                    anchor = tid_end;
                    i += 1;
                } else {
                    anchor = bonus_token;
                }

                if (engine.profile_detail and step_cnt >= 16) {
                    const s_f: f64 = @floatFromInt(step_cnt);
                    const al = @as(f64, @floatFromInt(step_acc_sum)) / s_f;
                    const d_ms = @as(f64, @floatFromInt(win_draft_ns)) / (s_f * 1e6);
                    const v_ms = @as(f64, @floatFromInt(win_verify_ns)) / (s_f * 1e6);
                    const r_ms = @as(f64, @floatFromInt(win_rb_ns)) / (s_f * 1e6);
                    const tot_ms = d_ms + v_ms + r_ms;
                    const st_now = engine.stats();
                    const hr_now = (@import("engine.zig").Stats{ .hits = st_now.hits - cache_before.hits, .misses = st_now.misses - cache_before.misses }).hitRate() * 100.0;
                    std.debug.print("[mtp-prof] AL={d:.2}/{d} ({d:.1} tok/s | hits={d:.1}%) | draft={d:.2}ms verify={d:.2}ms commit+rb={d:.2}ms (step={d:.2}ms)\n", .{
                        al, k_draft + 1, if (tot_ms > 0) al * 1000.0 / tot_ms else 0, hr_now, d_ms, v_ms, r_ms, tot_ms,
                    });
                    step_cnt = 0;
                    step_acc_sum = 0;
                    win_draft_ns = 0;
                    win_verify_ns = 0;
                    win_rb_ns = 0;
                }
            }
            if (mtp_head.total_steps > 0) {
                spec_al = @as(f64, @floatFromInt(mtp_head.total_accepted)) / @as(f64, @floatFromInt(mtp_head.total_steps));
            }
            i = limit;
        }
    }
    while (i < limit) {
        if ((i & 7) == 7 and engine.isCancelled()) return error.ClientDisconnected;
        const recent_slice = if (ids.items.len > 32) ids.items[ids.items.len - 32 ..] else ids.items;
        const id = try sampleLogitsSeenRecent(engine.logits, sample_cfg.active(in_think_gen), &rng, seen_tok, recent_slice, ban_mask);
        if (id == engine.tokenizer.eos or eot == id) {
            reason = "stop";
            break;
        }
        const piece = try appendDecoded(engine, alloc, &buf, id);
        if (!in_think_gen and sample_cfg.stop_seqs.len > 0) {
            if (findStopSeq(buf.items, piece.len, sample_cfg.stop_seqs)) |sm| {
                buf.items.len = sm.pos;
                matched_stop = sm.seq;
                reason = "stop";
                break;
            }
        }
        if (cb) |callback| try callback.on_piece(callback.ctx, piece);
        try ids.append(alloc, id);
        if (id < g.vocab) seen_tok[id] = true;
        i += 1;
        if (i >= limit) break;

        if (!in_think_gen and think_start_id != null and id == think_start_id.?) {
            in_think_gen = true;
            think_start_idx = ids.items.len;
            think_tok_count = 0;
        } else if (in_think_gen) {
            if (think_end_id != null and id == think_end_id.?) {
                in_think_gen = false;
            } else {
                think_tok_count += 1;
                const loop_period: ?usize = if (think_tok_count >= 24 and think_end_id != null)
                    detectThinkingLoop(ids.items[think_start_idx..])
                else
                    null;
                const budget_hit = (sample_cfg.think_budget > 0 and think_tok_count >= sample_cfg.think_budget and think_end_id != null) and
                    ((piece.len > 0 and (piece[piece.len - 1] == '\n' or piece[piece.len - 1] == '.')) or think_tok_count >= sample_cfg.think_budget + 128);
                if (loop_period != null or budget_hit) {
                    try engine.forward(id, false);
                    const tid_end = think_end_id.?;
                    const end_piece = try appendDecoded(engine, alloc, &buf, tid_end);
                    if (cb) |callback| try callback.on_piece(callback.ctx, end_piece);
                    try ids.append(alloc, tid_end);
                    i += 1;
                    in_think_gen = false;
                    ui.printThinkClosed(loop_period, think_tok_count);
                    if (i >= limit) break;
                    try engine.forward(tid_end, true);
                    continue;
                }
            }
        } else {
            // Output / tool-call degenerate loop guard (prevents runaway single-digit or phrase loops).
            if (!sample_cfg.ignore_eos and ids.items.len >= 32) {
                if (detectOutputLoop(ids.items)) |lp| {
                    ui.printOutputLoopStopped(lp, ids.items.len);
                    reason = "stop";
                    break;
                }
            }
        }

        try engine.forward(id, true);
    }
    const decode_secs = seconds(io, decode_phase);
    const after = engine.stats();

    if (!std.unicode.utf8ValidateSlice(buf.items)) {
        var repaired: std.ArrayList(u8) = .empty;
        errdefer repaired.deinit(alloc);
        var bi: usize = 0;
        while (bi < buf.items.len) {
            const n = std.unicode.utf8ByteSequenceLength(buf.items[bi]) catch 0;
            if (n != 0 and n <= buf.items.len - bi and std.unicode.utf8ValidateSlice(buf.items[bi..][0..n])) {
                try repaired.appendSlice(alloc, buf.items[bi..][0..n]);
                bi += n;
            } else {
                try repaired.appendSlice(alloc, "\xef\xbf\xbd");
                bi += 1;
            }
        }
        buf.deinit(alloc);
        buf = repaired;
    }
    const output_ids = try ids.toOwnedSlice(alloc);
    errdefer alloc.free(output_ids);
    return .{
        .text = try buf.toOwnedSlice(alloc),
        .reason = reason,
        .stop_sequence = matched_stop,
        .input_tokens = prompt.len,
        .reused_tokens = reused,
        .generated = output_ids.len,
        .prefill_secs = prefill_secs,
        .decode_secs = decode_secs,
        .cache_hit_rate = (@import("engine.zig").Stats{
            .hits = after.hits - cache_before.hits,
            .misses = after.misses - cache_before.misses,
        }).hitRate(),
        .spec_al = spec_al,
        .output_ids = output_ids,
    };
}

pub fn run(io: Io, engine: *Engine, alloc: std.mem.Allocator, prompt: []const u32, limit: usize) !Result {
    return runEx(io, engine, alloc, prompt, limit, .{}, null);
}

/// Detects degenerate repetition loops inside `<think>` blocks.
/// Triggers on:
/// - 3 consecutive identical copies of a period L in [8..64] tokens, or
/// - 8 consecutive identical copies of a short period L in [1..7] tokens.
pub fn detectThinkingLoop(tokens: []const u32) ?usize {
    const n = tokens.len;
    if (n < 8) return null;
    var l: usize = 1;
    while (l <= 7) : (l += 1) {
        if (n < l * 8) continue;
        const tail = tokens[n - l .. n];
        var ok = true;
        for (1..8) |rep| {
            const seg = tokens[n - (rep + 1) * l .. n - rep * l];
            if (!std.mem.eql(u32, tail, seg)) {
                ok = false;
                break;
            }
        }
        if (ok) return l;
    }
    l = 8;
    while (l <= 64) : (l += 1) {
        if (n < l * 3) break;
        const c = tokens[n - l .. n];
        const b = tokens[n - 2 * l .. n - l];
        const a = tokens[n - 3 * l .. n - 2 * l];
        if (std.mem.eql(u32, c, b) and std.mem.eql(u32, b, a)) return l;
    }
    return null;
}

/// Detects degenerate repetition loops in final / tool-call output without false positives on
/// legitimate code, SVG coordinates, or tables:
/// - period L = 1:      48 consecutive identical tokens (e.g. `444444...`)
/// - period L in 2..4:  16 consecutive identical copies
/// - period L in 5..12:  8 consecutive identical copies
/// - period L in 13..64: 4 consecutive identical copies
pub fn detectOutputLoop(tokens: []const u32) ?usize {
    const n = tokens.len;
    if (n < 32) return null;
    if (n >= 32) {
        const last = tokens[n - 1];
        var same = true;
        for (tokens[n - 32 .. n - 1]) |t| {
            if (t != last) {
                same = false;
                break;
            }
        }
        if (same) return 1;
    }
    var l: usize = 2;
    while (l <= 64) : (l += 1) {
        const reps: usize = if (l <= 4) 16 else if (l <= 12) 8 else 4;
        if (n < l * reps) continue;
        const tail = tokens[n - l .. n];
        var ok = true;
        for (1..reps) |r| {
            const seg = tokens[n - (r + 1) * l .. n - r * l];
            if (!std.mem.eql(u32, tail, seg)) {
                ok = false;
                break;
            }
        }
        if (ok) return l;
    }
    return null;
}

test "detectThinkingLoop catches repeating thinking cycles without false positives" {
    // 1. Normal non-repeating reasoning trace -> null
    var normal: [64]u32 = undefined;
    for (0..64) |idx| normal[idx] = @intCast(100 + idx);
    try std.testing.expectEqual(@as(?usize, null), detectThinkingLoop(&normal));

    // 2. Two copies of a 12-token phrase (normal self-check) -> null
    var two_reps: [30]u32 = undefined;
    for (0..6) |idx| two_reps[idx] = @intCast(idx + 1);
    for (0..12) |idx| {
        two_reps[6 + idx] = @intCast(500 + idx);
        two_reps[18 + idx] = @intCast(500 + idx);
    }
    try std.testing.expectEqual(@as(?usize, null), detectThinkingLoop(&two_reps));

    // 3. Three consecutive copies of a 16-token cycle -> detected (period 16)
    var loop16: [52]u32 = undefined;
    for (0..4) |idx| loop16[idx] = @intCast(idx + 1);
    for (0..3) |rep| {
        for (0..16) |idx| loop16[4 + rep * 16 + idx] = @intCast(900 + idx);
    }
    try std.testing.expectEqual(@as(?usize, 16), detectThinkingLoop(&loop16));

    // 4. Eight consecutive copies of a 3-token spam loop -> detected (period 3)
    var loop3: [24]u32 = undefined;
    for (0..8) |rep| {
        loop3[rep * 3 + 0] = 42;
        loop3[rep * 3 + 1] = 43;
        loop3[rep * 3 + 2] = 44;
    }
    try std.testing.expectEqual(@as(?usize, 3), detectThinkingLoop(&loop3));
}

test "SampleConfig.active switches temperature between thinking and output phases" {
    const dual: SampleConfig = .{ .temperature = 0.6, .think_temperature = 0.9, .start_in_think = true };
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), dual.active(true).temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), dual.active(false).temperature, 1e-6);

    const disabled: SampleConfig = .{ .temperature = 0.6, .think_temperature = null };
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), disabled.active(true).temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), disabled.active(false).temperature, 1e-6);

    const neg_off: SampleConfig = .{ .temperature = 0.5, .think_temperature = -1.0 };
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), neg_off.active(true).temperature, 1e-6);
}

test "detectOutputLoop catches single-token and phrase output spirals cleanly" {
    var digits: [32]u32 = @splat(19);
    try std.testing.expectEqual(@as(?usize, 1), detectOutputLoop(&digits));

    var ok_short: [24]u32 = @splat(19);
    try std.testing.expectEqual(@as(?usize, null), detectOutputLoop(&ok_short));

    var phrase: [64]u32 = undefined;
    for (0..4) |rep| {
        for (0..16) |j| phrase[rep * 16 + j] = @intCast(500 + j);
    }
    try std.testing.expectEqual(@as(?usize, 16), detectOutputLoop(&phrase));
}

test "ban_mask strictly prevents sampling banned tokens in greedy, stochastic, and topKDist paths" {
    const logits = [_]f32{ 50.0, 1.0, 2.5, 40.0, 2.4 };
    const ban = [_]bool{ true, false, false, true, false };
    var rng = std.Random.DefaultPrng.init(42);

    // Greedy must skip indices 0 (50.0) and 3 (40.0) and pick index 2 (2.5).
    const g_id = try sampleLogitsSeenRecent(&logits, .{ .temperature = 0.0 }, &rng, null, &.{}, &ban);
    try std.testing.expectEqual(@as(u32, 2), g_id);

    // Stochastic sampling across 100 draws must never pick banned tokens 0 or 3.
    const cfg: SampleConfig = .{ .temperature = 1.0, .top_p = 1.0, .min_p = 0.0, .top_k = 20, .presence_penalty = 0.0 };
    for (0..100) |_| {
        const s_id = try sampleLogitsSeenRecent(&logits, cfg, &rng, null, &.{}, &ban);
        try std.testing.expect(!ban[s_id]);
    }

    // tokenProbSeen must report 0.0 probability for banned tokens and exclude them from topKDist.
    try std.testing.expectEqual(@as(f32, 0.0), tokenProbSeen(&logits, 0, cfg, null, &ban));
    try std.testing.expectEqual(@as(f32, 0.0), tokenProbSeen(&logits, 3, cfg, null, &ban));
    try std.testing.expect(tokenProbSeen(&logits, 2, cfg, null, &ban) > 0.0);
}
