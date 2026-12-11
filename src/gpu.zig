const std = @import("std");
const build_options = @import("build_options");
const ze = @import("ze_driver.zig");
const g = @import("geometry.zig");
const gguf = @import("gguf.zig");
const iq = @import("iq_grids.zig");
const ops = @import("ops.zig");
const quant = @import("quant_cpu.zig");
const kvq = @import("kvq.zig");
const sealkv = @import("sealkv.zig");
const sparse = @import("sparse.zig");
fn hkv(h: usize) usize {
    return h / g.q_per_kv;
}
const binary = @embedFile("q4_lite_bin");
const dp4a_bin = @embedFile("dp4a_bin");
const acm_grf256_bin: []const u8 = @embedFile("acm_grf256_bin");

const mat_types = [_]gguf.GgmlType{ .f32, .f16, .q4_xe2, .q8_0, .q8_xe2, .q4_k, .q5_k, .q6_k, .iq3_xxs, .iq4_nl, .iq3_s, .iq4_xs, .bf16 };
const capacity = g.vocab * @sizeOf(f32);
const wg = 128;
pub const Matrix = extern struct {
    memory: [*]const u8,
    codec: u32,
    stride: u32,
};
pub const Expert = extern struct {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    scale: f32,
    padding: u32 = 0,
};
comptime {
    if (@sizeOf(Expert) != 56 or @alignOf(Expert) != 8) @compileError("Expert descriptor ABI");
}
pub const HybridRoutePkt = extern struct {
    n_miss: i32,
    n_gpu: i32,
    pad0: i32,
    pad1: i32,
    miss_ids: [8]i32,
    miss_w: [8]f32,
    all_ids: [8]i32,
};
pub const LayerMoEInfo = extern struct {
    cache_base: u64,
    slot_stride: u32,
    pad0: u32 = 0,
    off: [3]u32,
    codec: [3]u32,
    mat_stride: [3]u32,
    pad1: u32 = 0,
    shared: Expert,
};
comptime {
    if (@sizeOf(HybridRoutePkt) != 112 or @alignOf(HybridRoutePkt) != 4) @compileError("HybridRoutePkt ABI");
    if (@sizeOf(LayerMoEInfo) != 112 or @alignOf(LayerMoEInfo) != 8) @compileError("LayerMoEInfo ABI");
}

pub const MoeTileTask = extern struct {
    expert_id: u32,
    tok_off: u32,
    t_cnt: u32,
    hq_off: u32,
};

pub const Gpu = struct {
    driver: ze.ZeDriver,
    mat: [mat_types.len]ze.ZeKernelHandle = undefined,
    gdn: ze.ZeKernelHandle = undefined,
    scatter: ze.ZeKernelHandle = undefined,
    mat_count: usize = 0,
    fast: [10]ze.ZeKernelHandle = undefined,
    fast_m2: [10]ze.ZeKernelHandle = undefined,
    gemm_m8: [10]ze.ZeKernelHandle = undefined,
    gemm_float_m8: [3]ze.ZeKernelHandle = undefined,
    moe_exact: [2]ze.ZeKernelHandle = undefined,
    quant: ze.ZeKernelHandle = undefined,
    head_k: ze.ZeKernelHandle = undefined,
    hc_norm_k: ze.ZeKernelHandle = undefined,
    hc_prepare_k: ze.ZeKernelHandle = undefined,
    hc_reduce_k: ze.ZeKernelHandle = undefined,
    hc_reduce_q8_k: ze.ZeKernelHandle = undefined,
    hc_norm_q8_k: ze.ZeKernelHandle = undefined,
    hc_scatter_norm_q8_k: ze.ZeKernelHandle = undefined,
    hc_prepare_q8_k: ze.ZeKernelHandle = undefined,
    gdn_conv_k: ze.ZeKernelHandle = undefined,
    gdn_qk_k: ze.ZeKernelHandle = undefined,
    gdn_gates_k: ze.ZeKernelHandle = undefined,
    gdn_post_k: ze.ZeKernelHandle = undefined,
    gdn_conv_qk_gates_k: ze.ZeKernelHandle = undefined,
    gdn_post_q8_k: ze.ZeKernelHandle = undefined,
    act: [*]u8 = undefined,
    act2: [*]u8 = undefined,
    exact: bool = false,
    gdn_ready: bool = false,
    scatter_ready: bool = false,
    moe: [3]ze.ZeKernelHandle = undefined,
    moe_idx: [2]ze.ZeKernelHandle = undefined,
    router_k: ze.ZeKernelHandle = undefined,
    router_hybrid_k: ze.ZeKernelHandle = undefined,
    router_resident_k: ze.ZeKernelHandle = undefined,
    router_verify_mb_k: ze.ZeKernelHandle = undefined,
    moe_gu_hybrid_k: ze.ZeKernelHandle = undefined,
    moe_dn_hybrid_k: ze.ZeKernelHandle = undefined,
    moe_gu_hybrid_xe2_k: ze.ZeKernelHandle = undefined,
    moe_gu_hybrid_xe2_q8_k: ze.ZeKernelHandle = undefined,
    moe_dn_hybrid_xe2_k: ze.ZeKernelHandle = undefined,
    moe_gu_hybrid_iq3s_q8_k: ze.ZeKernelHandle = undefined,
    moe_dn_hybrid_iq3s_k: ze.ZeKernelHandle = undefined,
    moe_gu_hybrid_iq3xxs_q8_k: ze.ZeKernelHandle = undefined,
    moe_dn_hybrid_iq3xxs_k: ze.ZeKernelHandle = undefined,
    moe_merge_scatter_hybrid_k: ze.ZeKernelHandle = undefined,
    qsa_k: ze.ZeKernelHandle = undefined,
    qsa_packets_k: ze.ZeKernelHandle = undefined,
    qsa_exact_rows_k: ze.ZeKernelHandle = undefined,
    qsa_merge_k: ze.ZeKernelHandle = undefined,
    qsa_prep_k: ze.ZeKernelHandle = undefined,
    ple_post_k: ze.ZeKernelHandle = undefined,
    ple_post_b_k: ze.ZeKernelHandle = undefined,
    ple_norm_gate_b_k: ze.ZeKernelHandle = undefined,
    ple_conv_apply_b_k: ze.ZeKernelHandle = undefined,
    ple_hist_upd_b_k: ze.ZeKernelHandle = undefined,
    moe_merge_scatter_k: ze.ZeKernelHandle = undefined,
    moe_merge_scatter_var_k: ze.ZeKernelHandle = undefined,
    moe_gu_m2_k: ze.ZeKernelHandle = undefined,
    moe_dn_m2_k: ze.ZeKernelHandle = undefined,
    moe_merge_m2_k: ze.ZeKernelHandle = undefined,
    linear_q4xe2_b2_k: ze.ZeKernelHandle = undefined,
    f32_to_bf16_k: ze.ZeKernelHandle = undefined,
    bf16_to_f32_k: ze.ZeKernelHandle = undefined,
    splitk4_k: [5]ze.ZeKernelHandle = undefined,
    reduce_splitk4_k: ze.ZeKernelHandle = undefined,
    vec_add_k: ze.ZeKernelHandle = undefined,
    splitk_buf: [*]u8 = undefined,
    hc_norm_q8_b_k: ze.ZeKernelHandle = undefined,
    hc_prepare_q8_b_k: ze.ZeKernelHandle = undefined,
    hc_reduce_b_k: ze.ZeKernelHandle = undefined,
    hc_scatter_b_k: ze.ZeKernelHandle = undefined,
    hc_scatter_norm_q8_b_k: ze.ZeKernelHandle = undefined,
    hc_reduce_q8_b_k: ze.ZeKernelHandle = undefined,
    gdn_conv_b_k: ze.ZeKernelHandle = undefined,
    gdn_qk_b_k: ze.ZeKernelHandle = undefined,
    gdn_gates_b_k: ze.ZeKernelHandle = undefined,
    gdn_state_chunked_k: ze.ZeKernelHandle = undefined,
    gdn_post_b_k: ze.ZeKernelHandle = undefined,
    qsa_prep_b_k: ze.ZeKernelHandle = undefined,
    qsa_causal_b_k: ze.ZeKernelHandle = undefined,
    qsa_splitk_k: ze.ZeKernelHandle = undefined,
    qsa_causal_gqa_k: ze.ZeKernelHandle = undefined,
    sealkv_prep_k: ze.ZeKernelHandle = undefined,
    sealkv_prep_b_k: ze.ZeKernelHandle = undefined,
    sealkv_copy_dense_k: ze.ZeKernelHandle = undefined,
    sealkv_means_k: ze.ZeKernelHandle = undefined,
    sealkv_vit_b4_k: ze.ZeKernelHandle = undefined,
    sealkv_vit_b2_k: ze.ZeKernelHandle = undefined,
    sealkv_decode_k: ze.ZeKernelHandle = undefined,
    sealkv_merge_k: ze.ZeKernelHandle = undefined,
    sealkv_merge_b_k: ze.ZeKernelHandle = undefined,
    sealkv_causal_k: ze.ZeKernelHandle = undefined,
    sealkv_verify_k: ze.ZeKernelHandle = undefined,
    sealkv_verify_m4_k: ?ze.ZeKernelHandle = null,
    sealkv_decode_tile_k: ?ze.ZeKernelHandle = null,
    sealkv_pf_tile_k: ?ze.ZeKernelHandle = null,
    sealkv_pf_dense_k: ?ze.ZeKernelHandle = null,
    sealkv_tile_k: ?[*]u8 = null,
    sealkv_tile_v: ?[*]u8 = null,
    sealkv_lse_mx: ?[*]u8 = null,
    sealkv_lse_sm: ?[*]u8 = null,
    sealkv_cb: [*]u8 = undefined,
    sealkv_rht: [*]u8 = undefined,
    dflash_rmsnorm_k: ze.ZeKernelHandle = undefined,
    dflash_conv_k: ze.ZeKernelHandle = undefined,
    dflash_kv_append_k: ze.ZeKernelHandle = undefined,
    dflash_qk_norm_rope_k: ze.ZeKernelHandle = undefined,
    dflash_attn_sw_k: ze.ZeKernelHandle = undefined,
    dflash_attn_sw_sk_k: ze.ZeKernelHandle = undefined,
    dflash_attn_sw_merge_k: ze.ZeKernelHandle = undefined,
    dflash_silu_mul_k: ze.ZeKernelHandle = undefined,
    dflash_topk16_k: ze.ZeKernelHandle = undefined,
    dflash_copy_tap_k: ze.ZeKernelHandle = undefined,
    hc_down_inj_silu_k: ze.ZeKernelHandle = undefined,
    hc_down_inj_silu_sm_k: ze.ZeKernelHandle = undefined,
    hc_up_fused_k: ze.ZeKernelHandle = undefined,
    hc_up_reduce_k: ze.ZeKernelHandle = undefined,
    hc_up_reduce_sm_k: ze.ZeKernelHandle = undefined,
    multi_proj4_k: ze.ZeKernelHandle = undefined,
    multi_proj4_sm_k: ze.ZeKernelHandle = undefined,
    qsa_sk_out: [*]u8 = undefined,
    qsa_sk_peak: [*]u8 = undefined,
    qsa_sk_mass: [*]u8 = undefined,
    moe_gu_grp_k: ze.ZeKernelHandle = undefined,
    moe_dn_grp_k: ze.ZeKernelHandle = undefined,
    moe_gu_xe2_m16_k: ze.ZeKernelHandle = undefined,
    moe_dn_xe2_m16_k: ze.ZeKernelHandle = undefined,
    moe_gu_iq4xs_k: ze.ZeKernelHandle = undefined,
    moe_dn_iq4xs_k: ze.ZeKernelHandle = undefined,
    moe_gu_iq3s_k: ze.ZeKernelHandle = undefined,
    moe_dn_iq3s_k: ze.ZeKernelHandle = undefined,
    moe_gu_iq3xxs_k: ze.ZeKernelHandle = undefined,
    moe_dn_iq3xxs_k: ze.ZeKernelHandle = undefined,
    vit_ln_k: ze.ZeKernelHandle = undefined,
    vit_bias_add_k: ze.ZeKernelHandle = undefined,
    vit_bias_gelu_k: ze.ZeKernelHandle = undefined,
    vit_bias_res_add_k: ze.ZeKernelHandle = undefined,
    vit_rope2d_k: ze.ZeKernelHandle = undefined,
    vit_attn_h72_k: ze.ZeKernelHandle = undefined,
    gemm_f16_xmx_k: ze.ZeKernelHandle = undefined,
    gemm_f32_xmx_k: ?ze.ZeKernelHandle = null,
    gemm_f32_skinny_k: ze.ZeKernelHandle = undefined,
    gemm_q8xe2_m32_k: ze.ZeKernelHandle = undefined,
    gemm_q8xe2_smallm_k: ze.ZeKernelHandle = undefined,
    gemm_q4xe2_smallm_k: ze.ZeKernelHandle = undefined,
    moe_gu_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_dn_batch_k: ?ze.ZeKernelHandle = null,
    moe_gu_iq3s_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_dn_iq3s_batch_k: ?ze.ZeKernelHandle = null,
    moe_gu_iq3xxs_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_gu_mixed_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_dn_iq3xxs_batch_k: ?ze.ZeKernelHandle = null,
    moe_gu_m8_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_gu_iq3s_m8_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_gu_iq3xxs_m8_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_gu_mixed_m8_batch_q8_k: ?ze.ZeKernelHandle = null,
    moe_dn_m8_batch_k: ?ze.ZeKernelHandle = null,
    moe_dn_iq3s_m8_batch_k: ?ze.ZeKernelHandle = null,
    moe_dn_iq3xxs_m8_batch_k: ?ze.ZeKernelHandle = null,
    mtp_rms_norm_k: ze.ZeKernelHandle = undefined,
    mtp_add_broadcast_k: ze.ZeKernelHandle = undefined,
    moe_count: usize = 0,
    expert_table: [*]u8 = undefined,
    expert_hidden: [*]u8 = undefined,
    expert_out: [*]u8 = undefined,

    buffers: std.ArrayList(Buffer) = .empty,
    alloc: std.mem.Allocator,
    grid: [*]u8 = undefined,
    upload: [*]u8 = undefined,
    result: [*]u8 = undefined,
    host: ?[*]u8 = null,
    vram: usize = 0,
    cap: usize,
    launches: u64 = 0,
    syncs: u64 = 0,
    projects: u64 = 0,

    const Buffer = struct { addr: [*]u8, bytes: usize };

    pub fn init(alloc: std.mem.Allocator, cap: usize) !Gpu {
        return initDevice(alloc, cap, null);
    }

    pub fn initDevice(alloc: std.mem.Allocator, cap: usize, gpu_index: ?usize) !Gpu {
        const driver = try ze.ZeDriver.initDevice(gpu_index);
        const eff_cap: usize = if (cap > 0)
            cap
        else if (driver.vram_total_bytes > 0)
            @intCast(driver.vram_total_bytes)
        else
            g.vram_bytes;
        var self: Gpu = .{ .driver = driver, .alloc = alloc, .cap = eff_cap };
        errdefer self.deinit();
        if (self.driver.props.vendor_id != 0x8086 or self.driver.props.device_type != 1) {
            return error.RequiresIntelArcGpu;
        }
        const module = self.driver.loadNativeModule(binary) catch |err| {
            std.debug.print(
                "error: this build targets '{s}', which doesn't match '{s}' (0x{x:0>4}).\n" ++
                    "Grab the matching release zip: bmg_g21 (B570/B580/Pro B50/B60), bmg_g31 (Pro B65/B70), or acm_g10 (A750/A770).\n",
                .{ build_options.gpu_arch, self.driver.deviceName(), self.driver.props.device_id },
            );
            return err;
        };
        self.driver.mod_light = module;
        inline for (mat_types, 0..) |codec, i| {
            const name = std.fmt.comptimePrint("matvec_{d}", .{@backingInt(codec)});
            self.mat[i] = try self.driver.createKernel(module, name);
            self.mat_count += 1;
        }
        const fast_module = self.driver.loadNativeModule(dp4a_bin) catch |err| {
            std.debug.print(
                "[gpu] Failed to load AOT dp4a/XMX module compiled for '{s}' on '{s}' (device 0x{x:0>4}).\n",
                .{ build_options.gpu_arch, self.driver.deviceName(), self.driver.props.device_id },
            );
            return err;
        };
        self.driver.mod_dp4a = fast_module;
        const grf256_module = self.driver.loadNativeModule(acm_grf256_bin) catch |err| {
            std.debug.print(
                "[gpu] Failed to load AOT grf256 module compiled for '{s}' on '{s}' (device 0x{x:0>4}).\n",
                .{ build_options.gpu_arch, self.driver.deviceName(), self.driver.props.device_id },
            );
            return err;
        };
        self.driver.mod_xmx = grf256_module;
        const xmx_module = if (build_options.is_acm) grf256_module else fast_module;
        const fast_names = [_][*:0]const u8{
            "linear_q4k_m1_sg16",   "linear_q5k_m1_sg16",   "linear_q6k_m1_sg16",  "linear_q8_0_m1_sg16",
            "linear_iq4xs_m1_sg16", "linear_iq4nl_m1_sg16", "linear_iq3s_m1_sg16", "linear_iq3xxs_m1_sg16",
            "linear_q4xe2_m1_sg16", "linear_q8xe2_m1_sg16",
        };
        inline for (fast_names, 0..) |name, i| self.fast[i] = try self.driver.createKernel(fast_module, name);
        const fast_m2_names = [_][*:0]const u8{
            "linear_q4k_m2_sg16",   "linear_q5k_m2_sg16",   "linear_q6k_m2_sg16",  "linear_q8_0_m2_sg16",
            "linear_iq4xs_m2_sg16", "linear_iq4nl_m2_sg16", "linear_iq3s_m2_sg16", "linear_iq3xxs_m2_sg16",
            "linear_q4xe2_m2_sg16", "linear_q8xe2_m2_sg16",
        };
        inline for (fast_m2_names, 0..) |name, i| self.fast_m2[i] = try self.driver.createKernel(fast_module, name);
        const gemm_m8_names = [_][*:0]const u8{
            "gemm_q4k_xmx_sg16",  "gemm_q5k_xmx_sg16",  "gemm_q6k_xmx_sg16", "gemm_q8_0_xmx_sg16",
            "gemm_iq4xs_m8_sg16", "gemm_iq4nl_m8_sg16", "gemm_iq3s_m8_sg16", "gemm_iq3xxs_m8_sg16",
            "gemm_q4xe2_xmx_sg16", "gemm_q8xe2_xmx_sg16",
        };
        inline for (gemm_m8_names, 0..) |name, i| self.gemm_m8[i] = try self.driver.createKernel(fast_module, name);
        const gemm_float_names = [_][*:0]const u8{ "gemm_f32_m8_sg16", "gemm_f16_m8_sg16", "gemm_bf16_m8_sg16" };
        inline for (gemm_float_names, 0..) |name, i| self.gemm_float_m8[i] = try self.driver.createKernel(fast_module, name);
        self.quant = try self.driver.createKernel(fast_module, "quant_x_q8_32_sg16");
        self.head_k = self.fast_m2[2];
        self.hc_norm_k = try self.driver.createKernel(fast_module, "hc_norm");
        self.hc_prepare_k = try self.driver.createKernel(fast_module, "hc_prepare");
        self.hc_reduce_k = try self.driver.createKernel(fast_module, "hc_reduce");
        self.hc_reduce_q8_k = try self.driver.createKernel(fast_module, "hc_reduce_q8");
        self.hc_norm_q8_k = try self.driver.createKernel(fast_module, "hc_norm_q8");
        self.hc_scatter_norm_q8_k = try self.driver.createKernel(fast_module, "hc_scatter_norm_q8");
        self.hc_prepare_q8_k = try self.driver.createKernel(fast_module, "hc_prepare_q8");
        self.gdn_conv_k = try self.driver.createKernel(fast_module, "gdn_conv");
        self.gdn_qk_k = try self.driver.createKernel(fast_module, "gdn_qk_norm");
        self.gdn_gates_k = try self.driver.createKernel(fast_module, "gdn_gates");
        self.gdn_post_k = try self.driver.createKernel(fast_module, "gdn_post");
        self.gdn_conv_qk_gates_k = try self.driver.createKernel(fast_module, "gdn_conv_qk_gates");
        self.gdn_post_q8_k = try self.driver.createKernel(fast_module, "gdn_post_q8");
        self.gdn = try self.driver.createKernel(module, "gdn_state");
        self.gdn_ready = true;
        self.scatter = try self.driver.createKernel(module, "hc_scatter");
        self.scatter_ready = true;
        self.moe_exact[0] = try self.driver.createKernel(module, "experts_gu");
        self.moe_exact[1] = try self.driver.createKernel(module, "experts_dn");
        self.moe[0] = try self.driver.createKernel(fast_module, "moe_gu_dp4a");
        self.moe[1] = try self.driver.createKernel(fast_module, "moe_dn_dp4a");
        self.moe[2] = try self.driver.createKernel(module, "experts_merge");
        self.moe_idx[0] = try self.driver.createKernel(fast_module, "moe_gu_idx_dp4a");
        self.moe_idx[1] = try self.driver.createKernel(fast_module, "moe_dn_idx_dp4a");
        self.router_k = try self.driver.createKernel(fast_module, "router_top8_sg16");
        self.router_hybrid_k = try self.driver.createKernel(fast_module, "router_top8_hybrid_sg16");
        self.router_resident_k = try self.driver.createKernel(fast_module, "router_top8_resident_sg16");
        self.router_verify_mb_k = try self.driver.createKernel(fast_module, "router_top8_verify_mb_sg16");
        self.moe_gu_hybrid_k = try self.driver.createKernel(fast_module, "moe_gu_hybrid_dp4a");
        self.moe_dn_hybrid_k = try self.driver.createKernel(fast_module, "moe_dn_hybrid_dp4a");
        self.moe_gu_hybrid_xe2_k = try self.driver.createKernel(fast_module, "moe_gu_hybrid_xe2_dp4a");
        self.moe_gu_hybrid_xe2_q8_k = try self.driver.createKernel(fast_module, "moe_gu_hybrid_xe2_q8_dp4a");
        self.moe_dn_hybrid_xe2_k = try self.driver.createKernel(fast_module, "moe_dn_hybrid_xe2_dp4a");
        self.moe_gu_hybrid_iq3s_q8_k = try self.driver.createKernel(fast_module, "moe_gu_hybrid_iq3s_q8_dp4a");
        self.moe_dn_hybrid_iq3s_k = try self.driver.createKernel(fast_module, "moe_dn_hybrid_iq3s_dp4a");
        self.moe_gu_hybrid_iq3xxs_q8_k = try self.driver.createKernel(fast_module, "moe_gu_hybrid_iq3xxs_q8_dp4a");
        self.moe_dn_hybrid_iq3xxs_k = try self.driver.createKernel(fast_module, "moe_dn_hybrid_iq3xxs_dp4a");
        self.moe_merge_scatter_hybrid_k = try self.driver.createKernel(fast_module, "moe_merge_scatter_hybrid");
        self.qsa_k = try self.driver.createKernel(fast_module, "qsa_exact_sg16");
        self.qsa_packets_k = try self.driver.createKernel(fast_module, "qsa_packets_sg16");
        self.qsa_exact_rows_k = try self.driver.createKernel(fast_module, "qsa_exact_rows_sg16");
        self.qsa_merge_k = try self.driver.createKernel(fast_module, "qsa_lse_merge_gate_sg16");
        self.qsa_prep_k = try self.driver.createKernel(fast_module, "qsa_prep_append_sg16");
        self.ple_post_k = try self.driver.createKernel(fast_module, "ple_post_sg16");
        self.ple_post_b_k = try self.driver.createKernel(fast_module, "ple_post_batched_sg16");
        self.ple_norm_gate_b_k = try self.driver.createKernel(fast_module, "ple_norm_gate_batched_sg16");
        self.ple_conv_apply_b_k = try self.driver.createKernel(fast_module, "ple_conv_apply_batched");
        self.ple_hist_upd_b_k = try self.driver.createKernel(fast_module, "ple_hist_update_batched");
        self.moe_merge_scatter_k = try self.driver.createKernel(fast_module, "moe_merge_scatter");
        self.moe_merge_scatter_var_k = try self.driver.createKernel(fast_module, "moe_merge_scatter_var");
        self.moe_gu_m2_k = try self.driver.createKernel(fast_module, "moe_gu_m2_dp4a");
        self.moe_dn_m2_k = try self.driver.createKernel(fast_module, "moe_dn_m2_dp4a");
        self.moe_merge_m2_k = try self.driver.createKernel(fast_module, "moe_merge_m2");
        self.linear_q4xe2_b2_k = try self.driver.createKernel(fast_module, "linear_q4xe2_b2_sg16");
        self.f32_to_bf16_k = try self.driver.createKernel(fast_module, "f32_to_bf16_vec");
        self.bf16_to_f32_k = try self.driver.createKernel(fast_module, "bf16_to_f32_vec");
        self.splitk4_k[0] = try self.driver.createKernel(fast_module, "linear_q4k_splitk4_sg16");
        self.splitk4_k[1] = try self.driver.createKernel(fast_module, "linear_q5k_splitk4_sg16");
        self.splitk4_k[2] = try self.driver.createKernel(fast_module, "linear_q8_0_splitk4_sg16");
        self.splitk4_k[3] = try self.driver.createKernel(fast_module, "linear_q4xe2_splitk4_sg16");
        self.splitk4_k[4] = try self.driver.createKernel(fast_module, "linear_q8xe2_splitk4_sg16");
        self.reduce_splitk4_k = try self.driver.createKernel(fast_module, "reduce_splitk4");
        self.vec_add_k = try self.driver.createKernel(fast_module, "vec_add_f32");
        self.hc_norm_q8_b_k = try self.driver.createKernel(fast_module, "hc_norm_q8_batched");
        self.hc_prepare_q8_b_k = try self.driver.createKernel(fast_module, "hc_prepare_q8_batched");
        self.hc_reduce_b_k = try self.driver.createKernel(fast_module, "hc_reduce_batched");
        self.hc_scatter_b_k = try self.driver.createKernel(fast_module, "hc_scatter_batched");
        self.hc_scatter_norm_q8_b_k = try self.driver.createKernel(fast_module, "hc_scatter_norm_q8_batched");
        self.hc_reduce_q8_b_k = try self.driver.createKernel(fast_module, "hc_reduce_q8_batched");
        self.gdn_conv_b_k = try self.driver.createKernel(fast_module, "gdn_conv_batched");
        self.gdn_qk_b_k = try self.driver.createKernel(fast_module, "gdn_qk_norm_batched");
        self.gdn_gates_b_k = try self.driver.createKernel(fast_module, "gdn_gates_batched");
        self.gdn_state_chunked_k = try self.driver.createKernel(fast_module, "gdn_state_chunked");
        self.gdn_post_b_k = try self.driver.createKernel(fast_module, "gdn_post_batched");
        self.qsa_prep_b_k = try self.driver.createKernel(fast_module, "qsa_prep_append_batched_sg16");
        self.qsa_causal_b_k = try self.driver.createKernel(fast_module, "qsa_causal_prefill_sg16");
        self.qsa_splitk_k = try self.driver.createKernel(fast_module, "qsa_exact_splitk_sg16");
        self.qsa_causal_gqa_k = try self.driver.createKernel(fast_module, "qsa_causal_gqa_dp4a_sg16");
        self.sealkv_prep_k = try self.driver.createKernel(fast_module, "sealkv_prep_append_sg16");
        self.sealkv_prep_b_k = try self.driver.createKernel(xmx_module, "sealkv_prep_stage_batched_sg16");
        self.sealkv_copy_dense_k = try self.driver.createKernel(fast_module, "sealkv_copy_stage_to_dense_sg16");
        self.sealkv_means_k = try self.driver.createKernel(fast_module, "sealkv_compute_means_sg16");
        self.sealkv_vit_b4_k = try self.driver.createKernel(fast_module, "sealkv_viterbi_b4_sg16");
        self.sealkv_vit_b2_k = try self.driver.createKernel(fast_module, "sealkv_viterbi_b2_sg16");
        self.sealkv_decode_k = try self.driver.createKernel(xmx_module, "sealkv_decode_splitk_sg16");
        self.sealkv_merge_k = try self.driver.createKernel(fast_module, "sealkv_lse_merge_gate_sg16");
        self.sealkv_merge_b_k = try self.driver.createKernel(fast_module, "sealkv_lse_merge_gate_batched_sg16");
        self.sealkv_causal_k = try self.driver.createKernel(grf256_module, "sealkv_causal_prefill_sg16");
        self.sealkv_verify_k = try self.driver.createKernel(grf256_module, "sealkv_verify_splitk_sg16");
        if (!build_options.is_acm) {
            self.sealkv_verify_m4_k = try self.driver.createKernel(grf256_module, "sealkv_verify_m4_splitk_sg16");
            self.sealkv_decode_tile_k = try self.driver.createKernel(grf256_module, "sealkv_decode_tile_f16_sg16");
            self.sealkv_pf_tile_k = try self.driver.createKernel(grf256_module, "sealkv_prefill_f16_tile_sg16");
            self.sealkv_pf_dense_k = try self.driver.createKernel(grf256_module, "sealkv_prefill_dense_final_sg16");
        }
        self.dflash_rmsnorm_k = try self.driver.createKernel(fast_module, "dflash_rmsnorm_sg16");
        self.dflash_conv_k = try self.driver.createKernel(fast_module, "dflash_grouped_conv_sg16");
        self.dflash_kv_append_k = try self.driver.createKernel(fast_module, "dflash_kv_append_sg16");
        self.dflash_qk_norm_rope_k = try self.driver.createKernel(fast_module, "dflash_qk_norm_rope_sg16");
        self.dflash_attn_sw_k = try self.driver.createKernel(fast_module, "dflash_attn_sw_sg16");
        self.dflash_attn_sw_sk_k = try self.driver.createKernel(fast_module, "dflash_attn_sw_splitk_sg16");
        self.dflash_attn_sw_merge_k = try self.driver.createKernel(fast_module, "dflash_attn_sw_merge_sg16");
        self.dflash_silu_mul_k = try self.driver.createKernel(fast_module, "dflash_silu_mul_sg16");
        self.dflash_topk16_k = try self.driver.createKernel(fast_module, "dflash_topk16_chunks_sg16");
        self.dflash_copy_tap_k = try self.driver.createKernel(fast_module, "dflash_copy_tap_sg16");
        self.hc_down_inj_silu_k = try self.driver.createKernel(fast_module, "hc_down_inject_silu_sg16");
        self.hc_down_inj_silu_sm_k = try self.driver.createKernel(fast_module, "hc_down_inject_silu_smallm_sg16");
        self.hc_up_fused_k = try self.driver.createKernel(fast_module, "hc_up_fused_q8xe2_sg16");
        self.hc_up_reduce_k = try self.driver.createKernel(fast_module, "hc_up_reduce_q8_sg16");
        self.hc_up_reduce_sm_k = try self.driver.createKernel(fast_module, "hc_up_reduce_q8_smallm_sg16");
        self.multi_proj4_k = try self.driver.createKernel(fast_module, "multi_proj4_sg16");
        self.multi_proj4_sm_k = try self.driver.createKernel(fast_module, "multi_proj4_smallm_sg16");
        self.moe_gu_grp_k = try self.driver.createKernel(fast_module, "moe_gu_xmx_all_sg16");
        self.moe_dn_grp_k = try self.driver.createKernel(fast_module, "moe_dn_xmx_all_sg16");
        self.moe_gu_xe2_m16_k = try self.driver.createKernel(fast_module, "moe_gu_q4xe2_xmx_sg16");
        self.moe_dn_xe2_m16_k = try self.driver.createKernel(fast_module, "moe_dn_q4xe2_xmx_sg16");
        self.moe_gu_iq4xs_k = try self.driver.createKernel(fast_module, "moe_gu_iq4xs_xmx_sg16");
        self.moe_dn_iq4xs_k = try self.driver.createKernel(fast_module, "moe_dn_iq4xs_xmx_sg16");
        self.moe_gu_iq3s_k = try self.driver.createKernel(fast_module, "moe_gu_iq3s_xmx_sg16");
        self.moe_dn_iq3s_k = try self.driver.createKernel(fast_module, "moe_dn_iq3s_xmx_sg16");
        self.moe_gu_iq3xxs_k = try self.driver.createKernel(fast_module, "moe_gu_iq3xxs_xmx_sg16");
        self.moe_dn_iq3xxs_k = try self.driver.createKernel(fast_module, "moe_dn_iq3xxs_xmx_sg16");
        self.vit_ln_k = try self.driver.createKernel(fast_module, "vit_layernorm_sg16");
        self.vit_bias_add_k = try self.driver.createKernel(fast_module, "vit_bias_add_f32");
        self.vit_bias_gelu_k = try self.driver.createKernel(fast_module, "vit_bias_gelu_f32");
        self.vit_bias_res_add_k = try self.driver.createKernel(fast_module, "vit_bias_res_add_f32");
        self.vit_rope2d_k = try self.driver.createKernel(fast_module, "vit_rope2d_f32");
        self.vit_attn_h72_k = try self.driver.createKernel(fast_module, "vit_attn_h72_sg16");
        self.gemm_f16_xmx_k = try self.driver.createKernel(fast_module, "gemm_f16_xmx_sg16");
        self.gemm_f32_skinny_k = try self.driver.createKernel(fast_module, "gemm_f32_skinny_sg16");
        self.gemm_q8xe2_m32_k = try self.driver.createKernel(fast_module, "gemm_q8xe2_xmx_m32_sg16");
        self.gemm_q8xe2_smallm_k = try self.driver.createKernel(fast_module, "gemm_q8xe2_smallm_sg16");
        self.gemm_q4xe2_smallm_k = try self.driver.createKernel(fast_module, "gemm_q4xe2_m16_sg16");
        self.gemm_f32_xmx_k = try self.driver.createKernel(fast_module, "gemm_f32_xmx_sg16");
        self.moe_gu_batch_q8_k = try self.driver.createKernel(xmx_module, "moe_gu_q4xe2_batch_q8_sg16");
        self.moe_dn_batch_k = try self.driver.createKernel(fast_module, "moe_dn_q4xe2_batch_sg16");
        self.moe_gu_iq3s_batch_q8_k = try self.driver.createKernel(fast_module, "moe_gu_iq3s_batch_q8_sg16");
        self.moe_dn_iq3s_batch_k = try self.driver.createKernel(fast_module, "moe_dn_iq3s_batch_sg16");
        self.moe_gu_iq3xxs_batch_q8_k = try self.driver.createKernel(fast_module, "moe_gu_iq3xxs_batch_q8_sg16");
        self.moe_gu_mixed_batch_q8_k = try self.driver.createKernel(fast_module, "moe_gu_mixed_batch_q8_sg16");
        self.moe_dn_iq3xxs_batch_k = try self.driver.createKernel(fast_module, "moe_dn_iq3xxs_batch_sg16");
        self.moe_gu_m8_batch_q8_k = try self.driver.createKernel(fast_module, "moe_gu_q4xe2_m8_batch_q8_sg16");
        self.moe_gu_iq3s_m8_batch_q8_k = try self.driver.createKernel(fast_module, "moe_gu_iq3s_m8_batch_q8_sg16");
        self.moe_gu_iq3xxs_m8_batch_q8_k = try self.driver.createKernel(fast_module, "moe_gu_iq3xxs_m8_batch_q8_sg16");
        self.moe_gu_mixed_m8_batch_q8_k = try self.driver.createKernel(fast_module, "moe_gu_mixed_m8_batch_q8_sg16");
        self.moe_dn_m8_batch_k = try self.driver.createKernel(fast_module, "moe_dn_q4xe2_m8_batch_sg16");
        self.moe_dn_iq3s_m8_batch_k = try self.driver.createKernel(fast_module, "moe_dn_iq3s_m8_batch_sg16");
        self.moe_dn_iq3xxs_m8_batch_k = try self.driver.createKernel(fast_module, "moe_dn_iq3xxs_m8_batch_sg16");
        self.mtp_rms_norm_k = try self.driver.createKernel(fast_module, "mtp_rms_norm_sg16");
        self.mtp_add_broadcast_k = try self.driver.createKernel(fast_module, "mtp_add_broadcast_f32");
        // VRAM-only MoE kernels only dereference Device USM pointers in Expert descriptors;
        // passing DEVICE (2) instead of HOST|DEVICE|SHARED (7) avoids WDDM residency tracking of the multi-GiB Host USM L2 cache!
        try self.driver.setIndirectAccess(self.moe_gu_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_dn_batch_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_gu_iq3s_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_dn_iq3s_batch_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_gu_iq3xxs_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_gu_mixed_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_dn_iq3xxs_batch_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_gu_m8_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_gu_iq3s_m8_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_gu_iq3xxs_m8_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_gu_mixed_m8_batch_q8_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_dn_m8_batch_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_dn_iq3s_m8_batch_k.?, 2);
        try self.driver.setIndirectAccess(self.moe_dn_iq3xxs_m8_batch_k.?, 2);

        try self.driver.setIndirectAccess(self.moe_idx[0], 1 | 2 | 4);
        try self.driver.setIndirectAccess(self.moe_idx[1], 1 | 2 | 4);
        try self.driver.setIndirectAccess(self.moe_gu_hybrid_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_hybrid_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_hybrid_xe2_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_hybrid_xe2_q8_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_hybrid_xe2_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_hybrid_iq3s_q8_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_hybrid_iq3s_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_hybrid_iq3xxs_q8_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_hybrid_iq3xxs_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_grp_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_grp_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_xe2_m16_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_xe2_m16_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_iq4xs_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_iq4xs_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_iq3s_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_iq3s_k, 2);
        try self.driver.setIndirectAccess(self.moe_gu_iq3xxs_k, 2);
        try self.driver.setIndirectAccess(self.moe_dn_iq3xxs_k, 2);
        self.moe_count = 3;
        self.expert_table = try self.allocDevice((g.routed + 1) * @sizeOf(Expert));
        self.expert_hidden = try self.allocDevice((g.routed + 1) * g.feed_forward * @sizeOf(f32));
        self.expert_out = try self.allocDevice((g.routed + 1) * g.hidden * @sizeOf(f32));
        self.grid = try self.allocDevice(iq.raw_blob.len);
        try self.driver.copySync(self.grid, iq.raw_blob.ptr, iq.raw_blob.len);
        self.upload = try self.allocDevice(2 * g.conv_width * @sizeOf(f32) + 2 * g.gdn_v_heads * @sizeOf(f32));
        self.result = try self.allocDevice(capacity);
        self.act = try self.allocDevice(16 * 1024);
        self.act2 = try self.allocDevice(8 * 1024);
        self.splitk_buf = try self.allocDevice(4 * 512 * @sizeOf(f32));
        self.qsa_sk_out = try self.allocDevice(256 * g.q_heads * g.head_dim * @sizeOf(f32));
        self.qsa_sk_peak = try self.allocDevice(256 * g.q_heads * @sizeOf(f32));
        self.qsa_sk_mass = try self.allocDevice(256 * g.q_heads * @sizeOf(f32));
        self.sealkv_cb = try self.allocDevice(sealkv.codebook_len * @sizeOf(f32));
        const cb_host = sealkv.buildCodebook();
        try self.driver.copySync(self.sealkv_cb, std.mem.sliceAsBytes(&cb_host).ptr, cb_host.len * @sizeOf(f32));
        self.sealkv_rht = try self.allocDevice(sealkv.D * @sizeOf(f32));
        const rht_host = sealkv.buildRhtSigns();
        try self.driver.copySync(self.sealkv_rht, std.mem.sliceAsBytes(&rht_host).ptr, rht_host.len * @sizeOf(f32));
        self.host = try self.driver.allocHost(capacity, 64);
        return self;
    }

    pub fn deinit(self: *Gpu) void {
        if (self.host) |host| self.driver.freeMem(host);
        for (self.moe[0..self.moe_count]) |k| self.driver.destroyKernel(k);
        for (self.moe_idx) |k| self.driver.destroyKernel(k);
        self.driver.destroyKernel(self.router_k);
        self.driver.destroyKernel(self.router_hybrid_k);
        self.driver.destroyKernel(self.router_resident_k);
        self.driver.destroyKernel(self.router_verify_mb_k);
        self.driver.destroyKernel(self.moe_gu_hybrid_k);
        self.driver.destroyKernel(self.moe_dn_hybrid_k);
        self.driver.destroyKernel(self.moe_gu_hybrid_xe2_k);
        self.driver.destroyKernel(self.moe_gu_hybrid_xe2_q8_k);
        self.driver.destroyKernel(self.moe_dn_hybrid_xe2_k);
        self.driver.destroyKernel(self.moe_gu_hybrid_iq3s_q8_k);
        self.driver.destroyKernel(self.moe_dn_hybrid_iq3s_k);
        self.driver.destroyKernel(self.moe_gu_hybrid_iq3xxs_q8_k);
        self.driver.destroyKernel(self.moe_dn_hybrid_iq3xxs_k);
        self.driver.destroyKernel(self.moe_merge_scatter_hybrid_k);
        self.driver.destroyKernel(self.qsa_k);
        self.driver.destroyKernel(self.qsa_packets_k);
        self.driver.destroyKernel(self.qsa_exact_rows_k);
        self.driver.destroyKernel(self.qsa_merge_k);
        self.driver.destroyKernel(self.qsa_prep_k);
        self.driver.destroyKernel(self.ple_post_k);
        self.driver.destroyKernel(self.ple_post_b_k);
        self.driver.destroyKernel(self.moe_merge_scatter_k);
        self.driver.destroyKernel(self.moe_merge_scatter_var_k);
        self.driver.destroyKernel(self.moe_gu_m2_k);
        self.driver.destroyKernel(self.moe_dn_m2_k);
        self.driver.destroyKernel(self.moe_merge_m2_k);
        self.driver.destroyKernel(self.linear_q4xe2_b2_k);
        self.driver.destroyKernel(self.f32_to_bf16_k);
        self.driver.destroyKernel(self.bf16_to_f32_k);
        for (self.splitk4_k) |k| self.driver.destroyKernel(k);
        self.driver.destroyKernel(self.reduce_splitk4_k);
        self.driver.destroyKernel(self.vec_add_k);
        self.driver.destroyKernel(self.hc_norm_q8_b_k);
        self.driver.destroyKernel(self.hc_prepare_q8_b_k);
        self.driver.destroyKernel(self.hc_reduce_b_k);
        self.driver.destroyKernel(self.hc_scatter_b_k);
        self.driver.destroyKernel(self.hc_scatter_norm_q8_b_k);
        self.driver.destroyKernel(self.hc_reduce_q8_b_k);
        self.driver.destroyKernel(self.gdn_conv_b_k);
        self.driver.destroyKernel(self.gdn_qk_b_k);
        self.driver.destroyKernel(self.gdn_gates_b_k);
        self.driver.destroyKernel(self.gdn_state_chunked_k);
        self.driver.destroyKernel(self.gdn_post_b_k);
        self.driver.destroyKernel(self.qsa_prep_b_k);
        self.driver.destroyKernel(self.qsa_causal_b_k);
        self.driver.destroyKernel(self.qsa_splitk_k);
        self.driver.destroyKernel(self.qsa_causal_gqa_k);
        self.driver.destroyKernel(self.sealkv_prep_k);
        self.driver.destroyKernel(self.sealkv_prep_b_k);
        self.driver.destroyKernel(self.sealkv_copy_dense_k);
        self.driver.destroyKernel(self.sealkv_means_k);
        self.driver.destroyKernel(self.sealkv_vit_b4_k);
        self.driver.destroyKernel(self.sealkv_vit_b2_k);
        self.driver.destroyKernel(self.sealkv_decode_k);
        self.driver.destroyKernel(self.sealkv_merge_k);
        self.driver.destroyKernel(self.sealkv_merge_b_k);
        self.driver.destroyKernel(self.sealkv_causal_k);
        self.driver.destroyKernel(self.sealkv_verify_k);
        if (self.sealkv_verify_m4_k) |k| self.driver.destroyKernel(k);
        if (self.sealkv_decode_tile_k) |k| self.driver.destroyKernel(k);
        if (self.sealkv_pf_tile_k) |k| self.driver.destroyKernel(k);
        if (self.sealkv_pf_dense_k) |k| self.driver.destroyKernel(k);
        self.driver.destroyKernel(self.dflash_rmsnorm_k);
        self.driver.destroyKernel(self.dflash_conv_k);
        self.driver.destroyKernel(self.dflash_kv_append_k);
        self.driver.destroyKernel(self.dflash_qk_norm_rope_k);
        self.driver.destroyKernel(self.dflash_attn_sw_k);
        self.driver.destroyKernel(self.dflash_attn_sw_sk_k);
        self.driver.destroyKernel(self.dflash_attn_sw_merge_k);
        self.driver.destroyKernel(self.dflash_silu_mul_k);
        self.driver.destroyKernel(self.dflash_topk16_k);
        self.driver.destroyKernel(self.dflash_copy_tap_k);
        self.driver.destroyKernel(self.hc_down_inj_silu_k);
        self.driver.destroyKernel(self.hc_up_fused_k);
        self.driver.destroyKernel(self.hc_up_reduce_k);
        self.driver.destroyKernel(self.multi_proj4_k);
        self.driver.destroyKernel(self.moe_gu_grp_k);
        self.driver.destroyKernel(self.moe_dn_grp_k);
        self.driver.destroyKernel(self.moe_gu_xe2_m16_k);
        self.driver.destroyKernel(self.moe_dn_xe2_m16_k);
        self.driver.destroyKernel(self.moe_gu_iq4xs_k);
        self.driver.destroyKernel(self.moe_dn_iq4xs_k);
        self.driver.destroyKernel(self.moe_gu_iq3s_k);
        self.driver.destroyKernel(self.moe_dn_iq3s_k);
        self.driver.destroyKernel(self.moe_gu_iq3xxs_k);
        self.driver.destroyKernel(self.moe_dn_iq3xxs_k);
        self.driver.destroyKernel(self.vit_ln_k);
        self.driver.destroyKernel(self.vit_bias_add_k);
        self.driver.destroyKernel(self.vit_bias_gelu_k);
        self.driver.destroyKernel(self.vit_bias_res_add_k);
        self.driver.destroyKernel(self.vit_rope2d_k);
        self.driver.destroyKernel(self.vit_attn_h72_k);
        self.driver.destroyKernel(self.gemm_f16_xmx_k);
        self.driver.destroyKernel(self.gemm_f32_skinny_k);
        self.driver.destroyKernel(self.gemm_q8xe2_m32_k);
        self.driver.destroyKernel(self.gemm_q8xe2_smallm_k);
        self.driver.destroyKernel(self.gemm_q4xe2_smallm_k);
        if (self.gemm_f32_xmx_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_dn_batch_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_iq3s_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_dn_iq3s_batch_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_iq3xxs_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_mixed_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_dn_iq3xxs_batch_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_m8_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_iq3s_m8_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_iq3xxs_m8_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_gu_mixed_m8_batch_q8_k) |k| self.driver.destroyKernel(k);
        if (self.moe_dn_m8_batch_k) |k| self.driver.destroyKernel(k);
        if (self.moe_dn_iq3s_m8_batch_k) |k| self.driver.destroyKernel(k);
        if (self.moe_dn_iq3xxs_m8_batch_k) |k| self.driver.destroyKernel(k);
        self.driver.destroyKernel(self.mtp_rms_norm_k);
        self.driver.destroyKernel(self.mtp_add_broadcast_k);
        for (self.fast_m2) |k| self.driver.destroyKernel(k);
        for (self.gemm_m8) |k| self.driver.destroyKernel(k);
        for (self.gemm_float_m8) |k| self.driver.destroyKernel(k);
        self.driver.destroyKernel(self.quant);
        self.driver.destroyKernel(self.hc_norm_k);
        self.driver.destroyKernel(self.hc_prepare_k);
        self.driver.destroyKernel(self.hc_reduce_k);
        self.driver.destroyKernel(self.hc_reduce_q8_k);
        self.driver.destroyKernel(self.hc_norm_q8_k);
        self.driver.destroyKernel(self.hc_scatter_norm_q8_k);
        self.driver.destroyKernel(self.hc_prepare_q8_k);
        self.driver.destroyKernel(self.gdn_conv_k);
        self.driver.destroyKernel(self.gdn_qk_k);
        self.driver.destroyKernel(self.gdn_gates_k);
        self.driver.destroyKernel(self.gdn_post_k);
        self.driver.destroyKernel(self.gdn_conv_qk_gates_k);
        self.driver.destroyKernel(self.gdn_post_q8_k);
        for (self.moe_exact) |k| self.driver.destroyKernel(k);
        for (self.fast) |k| self.driver.destroyKernel(k);
        if (self.scatter_ready) self.driver.destroyKernel(self.scatter);
        if (self.gdn_ready) self.driver.destroyKernel(self.gdn);
        for (self.mat[0..self.mat_count]) |k| self.driver.destroyKernel(k);
        for (self.buffers.items) |buf| self.driver.freeMem(buf.addr);
        self.buffers.deinit(self.alloc);
        self.driver.deinit();
    }

    pub fn allocDevice(self: *Gpu, bytes: usize) ![*]u8 {
        const billed = std.mem.alignForward(usize, bytes, 64 * 1024);
        if (billed > self.cap - self.vram) return error.VramCap;
        const ptr = try self.driver.allocDevice(bytes, 64);
        errdefer self.driver.freeMem(ptr);
        try self.buffers.append(self.alloc, .{ .addr = ptr, .bytes = billed });
        self.vram += billed;
        return ptr;
    }

    pub fn zero(self: *Gpu, ptr: [*]u8, bytes: usize) !void {
        try self.driver.fillZero(self.driver.imm_compute, ptr, bytes);
        try self.driver.syncImm();
    }

    fn setArgs(self: *Gpu, k: ze.ZeKernelHandle, args: anytype) !void {
        inline for (args, 0..) |arg, i| try self.driver.setArg(k, i, arg);
    }

    fn run(self: *Gpu, kernel: ze.ZeKernelHandle, groups: usize) !void {
        self.launches += 1;
        try self.driver.launch(self.driver.active_cl, kernel, @intCast(groups), 1, 1, wg, 1, 1);
    }

    fn runLocal(self: *Gpu, kernel: ze.ZeKernelHandle, groups: usize, local: usize) !void {
        self.launches += 1;
        try self.driver.launch(self.driver.active_cl, kernel, @intCast(groups), 1, 1, @intCast(local), 1, 1);
    }

    fn runLocal2D(self: *Gpu, kernel: ze.ZeKernelHandle, gx: usize, gy: usize, local: usize) !void {
        self.launches += 1;
        try self.driver.launch(self.driver.active_cl, kernel, @intCast(gx), @intCast(gy), 1, @intCast(local), 1, 1);
    }

    fn runLocal3D(self: *Gpu, kernel: ze.ZeKernelHandle, gx: usize, gy: usize, gz: usize, local: usize) !void {
        self.launches += 1;
        try self.driver.launch(self.driver.active_cl, kernel, @intCast(gx), @intCast(gy), @intCast(gz), @intCast(local), 1, 1);
    }

    fn fastIndex(codec: gguf.GgmlType) ?usize {
        return switch (codec) {
            .q4_k => 0,
            .q5_k => 1,
            .q6_k => 2,
            .q8_0 => 3,
            .iq4_xs => 4,
            .iq4_nl => 5,
            .iq3_s => 6,
            .iq3_xxs => 7,
            .q4_xe2 => 8,
            .q8_xe2 => 9,
            else => null,
        };
    }

    fn readResult(self: *Gpu, dst: []f32) !void {
        const bytes = std.mem.sliceAsBytes(dst);
        try self.driver.copySync(self.host.?, self.result, bytes.len);
        self.syncs += 1;
        @memcpy(bytes, self.host.?[0..bytes.len]);
    }

    pub const Projection = struct { matrix: Matrix, output: []f32 };
    pub const DeviceProjection = struct { matrix: Matrix, output: [*]u8, rows: usize };

    fn queueMatrix(self: *Gpu, matrix: Matrix, input: [*]const u8, cols: usize, output: [*]u8, rows: usize) !void {
        const codec: gguf.GgmlType = @fromBackingInt(@intCast(matrix.codec));
        if (!self.exact) if (fastIndex(codec)) |i| {

            if (rows <= 512 and cols >= 4096 and (i == 0 or i == 1 or i == 3 or i == 8 or i == 9)) {
                const sk = self.splitk4_k[if (i == 9) 4 else if (i == 8) 3 else if (i == 3) 2 else i];
                try self.setArgs(sk, .{ matrix.memory, self.act, self.splitk_buf, @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
                try self.runLocal2D(sk, std.math.divCeil(usize, rows, 4) catch unreachable, 4, 64);
                try self.setArgs(self.reduce_splitk4_k, .{ self.splitk_buf, output, @as(u32, @intCast(rows)) });
                try self.runLocal(self.reduce_splitk4_k, std.math.divCeil(usize, rows, 64) catch unreachable, 64);
                return;
            }
            if (rows >= 512) {
                const k2 = self.fast_m2[i];
                if (i == 6 or i == 7) {
                    try self.setArgs(k2, .{ matrix.memory, self.act, self.grid, output, @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
                } else {
                    try self.setArgs(k2, .{ matrix.memory, self.act, output, @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
                }
                if (i <= 3 or i == 8 or i == 9) {
                    try self.runLocal(k2, std.math.divCeil(usize, rows, 16) catch unreachable, 128);
                } else {
                    try self.runLocal(k2, std.math.divCeil(usize, rows, 8) catch unreachable, 64);
                }
                return;
            }
            if (i == 6 or i == 7) {
                try self.setArgs(self.fast[i], .{ matrix.memory, self.act, self.grid, output, @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            } else {
                try self.setArgs(self.fast[i], .{ matrix.memory, self.act, output, @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            }
            try self.runLocal(self.fast[i], std.math.divCeil(usize, rows, 4) catch unreachable, 64);
            return;
        };
        const t = std.mem.indexOfScalar(gguf.GgmlType, &mat_types, codec) orelse return error.UnsupportedQuantType;
        const k = self.mat[t];
        try self.setArgs(k, .{ matrix.memory, input, output, self.grid, @as(u32, @intCast(cols)), @as(u32, @intCast(rows)), matrix.stride });
        try self.run(k, std.math.divCeil(usize, rows, wg / 16) catch unreachable);
    }

    pub fn project(self: *Gpu, x: []const f32, projections: []const Projection) !void {
        self.projects += 1;
        std.debug.assert(x.len <= g.conv_width);
        const len = x.len * @sizeOf(f32);
        @memcpy(self.host.?[0..len], std.mem.sliceAsBytes(x));
        try self.driver.copyQueued(self.upload, self.host.?, len);
        if (!self.exact) {
            try self.setArgs(self.quant, .{ self.upload, self.act, @as(u32, 1), @as(u32, @intCast(x.len)) });
            try self.runLocal(self.quant, std.math.divCeil(usize, x.len / 32, 4) catch unreachable, 64);
        }
        var bytes: usize = 0;
        for (projections) |p| {
            const span = p.output.len * @sizeOf(f32);
            std.debug.assert(bytes + span <= capacity);
            try self.queueMatrix(p.matrix, self.upload, x.len, self.result + bytes, p.output.len);
            bytes += span;
        }
        try self.driver.copySync(self.host.?, self.result, bytes);
        self.syncs += 1;
        bytes = 0;
        for (projections) |p| {
            const dest = std.mem.sliceAsBytes(p.output);
            @memcpy(dest, self.host.?[bytes..][0..dest.len]);
            bytes += dest.len;
        }
    }

    pub fn projectDevice(self: *Gpu, x: [*]const u8, cols: usize, projections: []const DeviceProjection) !void {
        self.projects += 1;
        std.debug.assert(cols <= g.conv_width);
        if (!self.exact) {
            try self.setArgs(self.quant, .{ x, self.act, @as(u32, 1), @as(u32, @intCast(cols)) });
            try self.runLocal(self.quant, std.math.divCeil(usize, cols / 32, 4) catch unreachable, 64);
        }
        for (projections) |p| try self.queueMatrix(p.matrix, x, cols, p.output, p.rows);
    }

    pub fn readDevice(self: *Gpu, dst: []f32, src: [*]const u8) !void {
        const bytes = std.mem.sliceAsBytes(dst);
        try self.driver.copySync(self.host.?, src, bytes.len);
        self.syncs += 1;
        @memcpy(bytes, self.host.?[0..bytes.len]);
    }

    pub fn uploadDevice(self: *Gpu, dst: [*]u8, src: []const f32) !void {
        const bytes = std.mem.sliceAsBytes(src);
        @memcpy(self.host.?[0..bytes.len], bytes);
        try self.driver.copyQueued(dst, self.host.?, bytes.len);
    }

    pub fn uploadBytes(self: *Gpu, dst: [*]u8, src: []const u8) !void {
        var off: usize = 0;
        while (off < src.len) {
            const n = @min(capacity, src.len - off);
            @memcpy(self.host.?[0..n], src[off..][0..n]);
            try self.driver.copyQueued(dst + off, self.host.?, n);
            try self.driver.syncImm();
            off += n;
        }
    }

    pub fn readBytes(self: *Gpu, dst: []u8, src: [*]const u8) !void {
        var off: usize = 0;
        while (off < dst.len) {
            const n = @min(capacity, dst.len - off);
            try self.driver.copySync(self.host.?, src + off, n);
            self.syncs += 1;
            @memcpy(dst[off..][0..n], self.host.?[0..n]);
            off += n;
        }
    }

    pub fn quantAct(self: *Gpu, src: [*]const u8, n: usize) !void {
        try self.setArgs(self.quant, .{ src, self.act, @as(u32, 1), @as(u32, @intCast(n)) });
        try self.runLocal(self.quant, std.math.divCeil(usize, n / 32, 4) catch unreachable, 64);
    }

    pub fn projectAct(self: *Gpu, matrix: Matrix, src: [*]const u8, cols: usize, out: [*]u8, rows: usize) !void {
        try self.queueMatrix(matrix, src, cols, out, rows);
    }

    pub fn projectHead(self: *Gpu, matrix: Matrix, cols: usize, rows: usize, out: [*]u8) !void {
        const codec: gguf.GgmlType = @fromBackingInt(@intCast(matrix.codec));
        const k = if (codec == .q8_xe2) self.fast_m2[9] else if (codec == .q4_xe2) self.fast_m2[8] else self.head_k;
        try self.setArgs(k, .{ matrix.memory, self.act, out, @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
        try self.runLocal(k, std.math.divCeil(usize, rows, 16) catch unreachable, 128);
    }

    pub fn hcNorm(self: *Gpu, x: [*]const u8, norm: [*]const u8, out: [*]u8, per_stream: usize) !void {
        try self.setArgs(self.hc_norm_k, .{ x, norm, out, @as(u32, @intCast(per_stream)) });
        try self.runLocal(self.hc_norm_k, g.streams, 256);
    }

    pub fn hcNormQ8(self: *Gpu, x: [*]const u8, norm: [*]const u8, out: [*]u8, per_stream: usize) !void {
        try self.setArgs(self.hc_norm_q8_k, .{ x, norm, out, self.act, @as(u32, @intCast(per_stream)) });
        try self.runLocal(self.hc_norm_q8_k, g.streams, 256);
    }

    pub fn hcScatterNormQ8(self: *Gpu, x: [*]u8, upd: [*]const u8, inj: [*]const u8, norm: [*]const u8, out: [*]u8, per_stream: usize) !void {
        try self.setArgs(self.hc_scatter_norm_q8_k, .{ x, upd, inj, norm, out, self.act, @as(u32, @intCast(per_stream)) });
        try self.runLocal(self.hc_scatter_norm_q8_k, g.streams, 256);
    }

    pub fn hcPrepareQ8(self: *Gpu, low: [*]u8, inject: [*]u8, n: usize, streams: usize) !void {
        try self.setArgs(self.hc_prepare_q8_k, .{ low, inject, self.act, @as(u32, @intCast(n)), @as(u32, @intCast(streams)) });
        try self.runLocal(self.hc_prepare_q8_k, 1, 128);
    }

    pub fn hcPrepare(self: *Gpu, low: [*]u8, inject: [*]u8, n: usize, streams: usize) !void {
        try self.setArgs(self.hc_prepare_k, .{ low, inject, @as(u32, @intCast(n)), @as(u32, @intCast(streams)) });
        try self.runLocal(self.hc_prepare_k, std.math.divCeil(usize, n + streams, 64) catch unreachable, 64);
    }

    pub fn hcReduce(self: *Gpu, norm: [*]const u8, gate: [*]const u8, out: [*]u8, hidden: usize, streams: usize) !void {
        try self.setArgs(self.hc_reduce_k, .{ norm, gate, out, @as(u32, @intCast(hidden)), @as(u32, @intCast(streams)) });
        try self.runLocal(self.hc_reduce_k, std.math.divCeil(usize, hidden, 128) catch unreachable, 128);
    }

    pub fn hcReduceQ8(self: *Gpu, norm: [*]const u8, gate: [*]const u8, out: [*]u8, hidden: usize, streams: usize) !void {
        try self.setArgs(self.hc_reduce_q8_k, .{ norm, gate, out, self.act, @as(u32, @intCast(hidden)), @as(u32, @intCast(streams)) });
        try self.runLocal(self.hc_reduce_q8_k, std.math.divCeil(usize, hidden / 32, 4) catch unreachable, 64);
    }

    pub fn gdnConv(self: *Gpu, qkv: [*]u8, hist: [*]u8, coeff: [*]const u8, pos: usize) !void {
        try self.setArgs(self.gdn_conv_k, .{ qkv, hist, coeff, @as(u32, @intCast(pos)) });
        try self.runLocal(self.gdn_conv_k, g.conv_width / 128, 128);
    }

    pub fn gdnQkNorm(self: *Gpu, qkv: [*]u8) !void {
        try self.setArgs(self.gdn_qk_k, .{qkv});
        try self.runLocal(self.gdn_qk_k, 8, 64);
    }

    pub fn gdnGates(self: *Gpu, a: [*]const u8, dt: [*]const u8, alpha: [*]u8, beta: [*]u8) !void {
        try self.setArgs(self.gdn_gates_k, .{ a, dt, alpha, beta });
        try self.runLocal(self.gdn_gates_k, 1, 32);
    }

    pub fn gdnPost(self: *Gpu, value: [*]u8, gate: [*]const u8, norm: [*]const u8) !void {
        try self.setArgs(self.gdn_post_k, .{ value, gate, norm });
        try self.runLocal(self.gdn_post_k, 8, 64);
    }

    pub fn gdnConvQkGates(self: *Gpu, qkv: [*]u8, hist: [*]u8, coeff: [*]const u8, a: [*]const u8, dt: [*]const u8, alpha: [*]u8, beta: [*]u8, pos: usize) !void {
        try self.setArgs(self.gdn_conv_qk_gates_k, .{ qkv, hist, coeff, a, dt, alpha, beta, @as(u32, @intCast(pos)) });
        try self.runLocal(self.gdn_conv_qk_gates_k, 16, 64);
    }

    pub fn gdnPostQ8(self: *Gpu, value: [*]u8, gate: [*]const u8, norm: [*]const u8) !void {
        try self.setArgs(self.gdn_post_q8_k, .{ value, gate, norm, self.act });
        try self.runLocal(self.gdn_post_q8_k, 8, 64);
    }

    pub fn scatterDevice(self: *Gpu, residual: [*]u8, update: [*]const u8, inject: [*]const u8) !void {
        try self.setArgs(self.scatter, .{ residual, update, inject });
        try self.run(self.scatter, g.residual / wg);
    }

    pub fn deltaDevice(self: *Gpu, state: [*]u8, qkv: [*]const u8, decay: [*]const u8, beta: [*]const u8, out: [*]u8) !void {
        try self.setArgs(self.gdn, .{ state, qkv, decay, beta, out });
        try self.run(self.gdn, g.value / (wg / 16));
    }

    pub fn expertBatchDevice(self: *Gpu, entries: *const [g.routed + 1]Expert, y: [*]u8) !void {
        const descriptors = std.mem.asBytes(entries);
        @memcpy(self.host.?[0..descriptors.len], descriptors);
        try self.driver.copyQueued(self.expert_table, self.host.?, descriptors.len);

        try self.setArgs(self.moe[0], .{ self.expert_table, self.act, self.grid, self.expert_hidden });
        try self.runLocal(self.moe[0], (g.routed + 1) * g.feed_forward / 4, 64);
        try self.setArgs(self.quant, .{ self.expert_hidden, self.act2, @as(u32, g.routed + 1), @as(u32, g.feed_forward) });
        try self.runLocal(self.quant, std.math.divCeil(usize, (g.routed + 1) * g.feed_forward / 32, 4) catch unreachable, 64);
        try self.setArgs(self.moe[1], .{ self.expert_table, self.act2, self.grid, self.expert_out });
        try self.runLocal(self.moe[1], (g.routed + 1) * g.hidden / 4, 64);
        try self.setArgs(self.moe[2], .{ self.expert_out, y });
        try self.run(self.moe[2], g.hidden / wg);
    }

    pub fn routerTop8(self: *Gpu, logits: [*]const u8, shared: [*]const u8, ids: [*]u8, weights: [*]u8) !void {
        try self.setArgs(self.router_k, .{ logits, shared, ids, weights });
        try self.runLocal(self.router_k, 1, 16);
    }

    pub fn routerTop8Hybrid(
        self: *Gpu,
        logits: [*]const u8,
        shared: [*]const u8,
        slot_map: [*]const u8,
        layer_info: [*]const u8,
        out_experts: [*]u8,
        out_pkt: [*]u8,
        host_mb: [*]u8,
        xq_u32_cnt: u32,
        expected_seq: u32,
        signal_event: bool,
    ) !void {
        try self.setArgs(self.router_hybrid_k, .{ logits, shared, slot_map, layer_info, out_experts, out_pkt, self.act, host_mb, xq_u32_cnt, expected_seq });
        if (signal_event) {
            self.launches += 1;
            try self.driver.launchSignal(self.driver.active_cl, self.router_hybrid_k, 1, 1, 1, 16, 1, 1, self.driver.route_event);
        } else {
            try self.runLocal(self.router_hybrid_k, 1, 16);
        }
    }

    pub fn routerTop8Resident(
        self: *Gpu,
        logits: [*]const u8,
        shared: [*]const u8,
        layer_info: [*]const u8,
        out_experts: [*]u8,
        out_pkt: [*]u8,
    ) !void {
        try self.setArgs(self.router_resident_k, .{ logits, shared, layer_info, out_experts, out_pkt });
        try self.runLocal(self.router_resident_k, 1, 16);
    }

    pub const HybridCodec = enum { generic, xe2, iq3_s, iq3_xxs };

    pub inline fn hybridGuCodec(gate_codec: gguf.GgmlType, up_codec: gguf.GgmlType, shared_gate_codec: gguf.GgmlType, shared_up_codec: gguf.GgmlType) HybridCodec {
        const sh_xe2 = (shared_gate_codec == .q4_xe2 or shared_gate_codec == .q8_xe2) and
            (shared_up_codec == .q4_xe2 or shared_up_codec == .q8_xe2);
        if ((gate_codec == .q4_xe2 or gate_codec == .q8_xe2) and
            (up_codec == .q4_xe2 or up_codec == .q8_xe2) and sh_xe2)
        {
            return .xe2;
        }
        const sh_q8 = (shared_gate_codec == .q8_xe2 and shared_up_codec == .q8_xe2);
        if (gate_codec == .iq3_s and up_codec == .iq3_s and sh_q8) return .iq3_s;
        if (gate_codec == .iq3_xxs and up_codec == .iq3_xxs and sh_q8) return .iq3_xxs;
        return .generic;
    }

    pub inline fn hybridDnCodec(dn_codec: gguf.GgmlType, shared_dn_codec: gguf.GgmlType) HybridCodec {
        const sh_xe2 = (shared_dn_codec == .q4_xe2 or shared_dn_codec == .q8_xe2);
        if ((dn_codec == .q4_xe2 or dn_codec == .q8_xe2) and sh_xe2) return .xe2;
        if (dn_codec == .iq3_s and shared_dn_codec == .q8_xe2) return .iq3_s;
        if (dn_codec == .iq3_xxs and shared_dn_codec == .q8_xe2) return .iq3_xxs;
        return .generic;
    }

    pub fn expertBatchHybridGuQuant(self: *Gpu, experts: [*]const u8, pkt: [*]const u8, mode: HybridCodec) !void {
        switch (mode) {
            .xe2 => {
                try self.setArgs(self.moe_gu_hybrid_xe2_q8_k, .{ experts, pkt, self.act, self.act2 });
                try self.runLocal(self.moe_gu_hybrid_xe2_q8_k, (g.routed + 1) * (g.feed_forward / 32), 256);
                return;
            },
            .iq3_s => {
                try self.setArgs(self.moe_gu_hybrid_iq3s_q8_k, .{ experts, pkt, self.act, self.grid, self.act2 });
                try self.runLocal(self.moe_gu_hybrid_iq3s_q8_k, (g.routed + 1) * (g.feed_forward / 32), 256);
                return;
            },
            .iq3_xxs => {
                try self.setArgs(self.moe_gu_hybrid_iq3xxs_q8_k, .{ experts, pkt, self.act, self.grid, self.act2 });
                try self.runLocal(self.moe_gu_hybrid_iq3xxs_q8_k, (g.routed + 1) * (g.feed_forward / 32), 256);
                return;
            },
            .generic => {},
        }
        try self.setArgs(self.moe_gu_hybrid_k, .{ experts, pkt, self.act, self.grid, self.expert_hidden });
        try self.runLocal(self.moe_gu_hybrid_k, (g.routed + 1) * g.feed_forward / 8, 128);
        try self.setArgs(self.quant, .{ self.expert_hidden, self.act2, @as(u32, g.routed + 1), @as(u32, g.feed_forward) });
        try self.runLocal(self.quant, std.math.divCeil(usize, (g.routed + 1) * g.feed_forward / 32, 4) catch unreachable, 64);
    }

    pub fn expertBatchHybridDnMerge(self: *Gpu, experts: [*]const u8, pkt: [*]const u8, residual: [*]u8, inject: [*]const u8, mode: HybridCodec) !void {
        switch (mode) {
            .xe2 => {
                try self.setArgs(self.moe_dn_hybrid_xe2_k, .{ experts, pkt, self.act2, self.expert_out });
                try self.runLocal(self.moe_dn_hybrid_xe2_k, (g.routed + 1) * g.hidden / 8, 128);
            },
            .iq3_s => {
                try self.setArgs(self.moe_dn_hybrid_iq3s_k, .{ experts, pkt, self.act2, self.grid, self.expert_out });
                try self.runLocal(self.moe_dn_hybrid_iq3s_k, (g.routed + 1) * g.hidden / 8, 128);
            },
            .iq3_xxs => {
                try self.setArgs(self.moe_dn_hybrid_iq3xxs_k, .{ experts, pkt, self.act2, self.grid, self.expert_out });
                try self.runLocal(self.moe_dn_hybrid_iq3xxs_k, (g.routed + 1) * g.hidden / 8, 128);
            },
            .generic => {
                try self.setArgs(self.moe_dn_hybrid_k, .{ experts, pkt, self.act2, self.grid, self.expert_out });
                try self.runLocal(self.moe_dn_hybrid_k, (g.routed + 1) * g.hidden / 8, 128);
            },
        }
        try self.setArgs(self.moe_merge_scatter_hybrid_k, .{ self.expert_out, pkt, residual, inject });
        try self.run(self.moe_merge_scatter_hybrid_k, g.hidden / wg);
    }

    pub fn expertBatchHybridScatter(self: *Gpu, experts: [*]const u8, pkt: [*]const u8, residual: [*]u8, inject: [*]const u8, gu_mode: HybridCodec, dn_mode: HybridCodec) !void {
        try self.expertBatchHybridGuQuant(experts, pkt, gu_mode);
        try self.expertBatchHybridDnMerge(experts, pkt, residual, inject, dn_mode);
    }

    pub fn expertBatchIndexed(self: *Gpu, table: [*]const u8, sel_ids: [*]const u8, sel_w: [*]const u8, y: [*]u8) !void {
        try self.setArgs(self.moe_idx[0], .{ table, sel_ids, self.act, self.grid, self.expert_hidden });
        try self.runLocal(self.moe_idx[0], (g.routed + 1) * g.feed_forward / 4, 64);
        try self.setArgs(self.quant, .{ self.expert_hidden, self.act2, @as(u32, g.routed + 1), @as(u32, g.feed_forward) });
        try self.runLocal(self.quant, std.math.divCeil(usize, (g.routed + 1) * g.feed_forward / 32, 4) catch unreachable, 64);
        try self.setArgs(self.moe_idx[1], .{ table, sel_ids, sel_w, self.act2, self.grid, self.expert_out });
        try self.runLocal(self.moe_idx[1], (g.routed + 1) * g.hidden / 4, 64);
        try self.setArgs(self.moe[2], .{ self.expert_out, y });
        try self.run(self.moe[2], g.hidden / wg);
    }

    pub fn f32ToBf16(self: *Gpu, src: [*]const u8, dst: [*]u8, n: usize) !void {
        try self.setArgs(self.f32_to_bf16_k, .{ src, dst, @as(u32, @intCast(n)) });
        try self.runLocal(self.f32_to_bf16_k, std.math.divCeil(usize, n, 256) catch unreachable, 256);
    }

    pub fn bf16ToF32(self: *Gpu, src: [*]const u8, dst: [*]u8, n: usize) !void {
        try self.setArgs(self.bf16_to_f32_k, .{ src, dst, @as(u32, @intCast(n)) });
        try self.runLocal(self.bf16_to_f32_k, std.math.divCeil(usize, n, 256) catch unreachable, 256);
    }

    pub fn expertBatchM2(self: *Gpu, entries: [*]const u8, scales: [*]const u8, n: usize, act_m2: [*]const u8, hidden_m2: [*]u8, act2_m2: [*]u8, partial_m2: [*]u8, out_m2: [*]u8) !void {
        if (n == 0) {
            try self.driver.fillZero(self.driver.imm_compute, out_m2, 2 * g.hidden * @sizeOf(f32));
            return;
        }
        try self.setArgs(self.moe_gu_m2_k, .{ entries, act_m2, scales, self.grid, hidden_m2 });
        try self.runLocal(self.moe_gu_m2_k, n * g.feed_forward / 8, 128);
        try self.setArgs(self.quant, .{ hidden_m2, act2_m2, @as(u32, @intCast(2 * n)), @as(u32, g.feed_forward) });
        try self.runLocal(self.quant, std.math.divCeil(usize, 2 * n * g.feed_forward / 32, 4) catch unreachable, 64);
        try self.setArgs(self.moe_dn_m2_k, .{ entries, act2_m2, scales, self.grid, partial_m2 });
        try self.runLocal(self.moe_dn_m2_k, n * g.hidden / 8, 128);
        try self.setArgs(self.moe_merge_m2_k, .{ partial_m2, @as(u32, @intCast(n)), out_m2 });
        try self.run(self.moe_merge_m2_k, g.hidden / wg);
    }

    pub fn expertBatchVarScatter(self: *Gpu, entries: []const Expert, residual: [*]u8, inject: [*]const u8) !void {
        const n = entries.len;
        if (n == 0) return;
        const bytes = std.mem.sliceAsBytes(entries);
        @memcpy(self.host.?[0..bytes.len], bytes);
        try self.driver.copyQueued(self.expert_table, self.host.?, bytes.len);
        try self.setArgs(self.moe[0], .{ self.expert_table, self.act, self.grid, self.expert_hidden });
        try self.runLocal(self.moe[0], n * g.feed_forward / 8, 128);
        try self.setArgs(self.quant, .{ self.expert_hidden, self.act2, @as(u32, @intCast(n)), @as(u32, g.feed_forward) });
        try self.runLocal(self.quant, std.math.divCeil(usize, n * g.feed_forward / 32, 4) catch unreachable, 64);
        try self.setArgs(self.moe[1], .{ self.expert_table, self.act2, self.grid, self.expert_out });
        try self.runLocal(self.moe[1], n * g.hidden / 8, 128);
        try self.setArgs(self.moe_merge_scatter_var_k, .{ self.expert_out, @as(u32, @intCast(n)), residual, inject });
        try self.run(self.moe_merge_scatter_var_k, g.hidden / wg);
    }

    pub fn expertBatchIndexedScatter(self: *Gpu, table: [*]const u8, sel_ids: [*]const u8, sel_w: [*]const u8, residual: [*]u8, inject: [*]const u8) !void {
        try self.setArgs(self.moe_idx[0], .{ table, sel_ids, self.act, self.grid, self.expert_hidden });
        try self.runLocal(self.moe_idx[0], (g.routed + 1) * g.feed_forward / 4, 64);
        try self.setArgs(self.quant, .{ self.expert_hidden, self.act2, @as(u32, g.routed + 1), @as(u32, g.feed_forward) });
        try self.runLocal(self.quant, std.math.divCeil(usize, (g.routed + 1) * g.feed_forward / 32, 4) catch unreachable, 64);
        try self.setArgs(self.moe_idx[1], .{ table, sel_ids, sel_w, self.act2, self.grid, self.expert_out });
        try self.runLocal(self.moe_idx[1], (g.routed + 1) * g.hidden / 4, 64);
        try self.setArgs(self.moe_merge_scatter_k, .{ self.expert_out, residual, inject });
        try self.run(self.moe_merge_scatter_k, g.hidden / wg);
    }

    pub fn qsaPrepAppend(self: *Gpu, qg_in: [*]const u8, k_in: [*]const u8, v_in: [*]const u8, q_norm: [*]const u8, k_norm: [*]const u8, q_out: [*]u8, gate_out: [*]u8, k_cache: [*]u8, v_cache: [*]u8, pos: usize, rows: usize) !void {
        try self.setArgs(self.qsa_prep_k, .{ qg_in, k_in, v_in, q_norm, k_norm, q_out, gate_out, k_cache, v_cache, @as(u32, @intCast(pos)), @as(u32, @intCast(rows)) });
        try self.runLocal(self.qsa_prep_k, g.q_heads + g.kv_heads, 16);
    }

    pub fn plePostBatched(self: *Gpu, residual: [*]u8, key: [*]u8, value: [*]const u8, norm_k: [*]const u8, norm_q: [*]const u8, norm_c: [*]const u8, conv: [*]const u8, history: [*]u8, pos0: usize, m: usize) !void {
        if (m > 8) {
            try self.setArgs(self.ple_norm_gate_b_k, .{ residual, key, value, norm_k, norm_q, norm_c, @as(u32, @intCast(m)) });
            try self.runLocal2D(self.ple_norm_gate_b_k, g.streams, m, 256);
            try self.setArgs(self.ple_conv_apply_b_k, .{ residual, key, conv, history, @as(u32, @intCast(pos0)), @as(u32, @intCast(m)) });
            try self.runLocal2D(self.ple_conv_apply_b_k, g.residual / 256, m, 256);
            try self.setArgs(self.ple_hist_upd_b_k, .{ key, history, @as(u32, @intCast(pos0)), @as(u32, @intCast(m)) });
            try self.runLocal(self.ple_hist_upd_b_k, g.residual / 256, 256);
            return;
        }
        try self.setArgs(self.ple_post_b_k, .{ residual, key, value, norm_k, norm_q, norm_c, conv, history, @as(u32, @intCast(pos0)), @as(u32, @intCast(m)) });
        try self.runLocal(self.ple_post_b_k, g.streams, 256);
    }

    pub fn plePostDevice(self: *Gpu, residual: [*]u8, key: [*]u8, value: [*]const u8, norm_k: [*]const u8, norm_q: [*]const u8, norm_c: [*]const u8, conv: [*]const u8, history: [*]u8, pos: usize) !void {
        try self.setArgs(self.ple_post_k, .{ residual, key, value, norm_k, norm_q, norm_c, conv, history, @as(u32, @intCast(pos)) });
        try self.runLocal(self.ple_post_k, g.streams, 256);
    }

    pub fn quantActBatched(self: *Gpu, src: [*]const u8, dst_xq: [*]u8, m: usize, k: usize) !void {
        try self.setArgs(self.quant, .{ src, dst_xq, @as(u32, @intCast(m)), @as(u32, @intCast(k)) });
        try self.runLocal(self.quant, std.math.divCeil(usize, m * (k / 32), 4) catch unreachable, 64);
    }

    pub fn gemmBatched(self: *Gpu, matrix: Matrix, x_f32: [*]const u8, xq: [*]const u8, m: usize, cols: usize, out: [*]u8, rows: usize) !void {
        const codec: gguf.GgmlType = @fromBackingInt(@intCast(matrix.codec));
        if (m == 2 and codec == .q4_xe2) {
            try self.setArgs(self.linear_q4xe2_b2_k, .{ matrix.memory, xq, out, @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            try self.runLocal(self.linear_q4xe2_b2_k, std.math.divCeil(usize, rows, 8) catch unreachable, 128);
            return;
        }
        if (m <= 8 and codec == .q8_xe2) {
            try self.setArgs(self.gemm_q8xe2_smallm_k, .{ matrix.memory, xq, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            try self.runLocal(self.gemm_q8xe2_smallm_k, std.math.divCeil(usize, rows, 8) catch unreachable, 128);
            return;
        }
        if (m <= 8 and codec == .q4_xe2) {
            try self.setArgs(self.gemm_q4xe2_smallm_k, .{ matrix.memory, xq, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            try self.runLocal2D(self.gemm_q4xe2_smallm_k, std.math.divCeil(usize, rows, 8) catch unreachable, 1, 128);
            return;
        }
        if (fastIndex(codec)) |i| {
            const k = self.gemm_m8[i];
            if (i == 6 or i == 7) {
                try self.setArgs(k, .{ matrix.memory, xq, self.grid, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            } else {
                try self.setArgs(k, .{ matrix.memory, xq, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            }
            if (i == 9) {
                if (rows < 512) {
                    try self.setArgs(self.gemm_q8xe2_m32_k, .{ matrix.memory, xq, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
                    try self.runLocal2D(self.gemm_q8xe2_m32_k, std.math.divCeil(usize, rows, 128) catch unreachable, std.math.divCeil(usize, m, 32) catch unreachable, 128);
                } else {
                    try self.runLocal2D(k, std.math.divCeil(usize, rows, 128) catch unreachable, std.math.divCeil(usize, m, 64) catch unreachable, 128);
                }
            } else if (i <= 3 or i == 8) {
                try self.runLocal2D(k, std.math.divCeil(usize, rows, 128) catch unreachable, std.math.divCeil(usize, m, 16) catch unreachable, 128);
            } else {
                try self.runLocal2D(k, std.math.divCeil(usize, rows, 4) catch unreachable, std.math.divCeil(usize, m, 8) catch unreachable, 64);
            }
            return;
        }
        if (codec == .f16 and (cols % 16 == 0) and (matrix.stride % 32 == 0)) {
            try self.setArgs(self.gemm_f16_xmx_k, .{ matrix.memory, x_f32, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            try self.runLocal2D(self.gemm_f16_xmx_k, std.math.divCeil(usize, rows, 128) catch unreachable, std.math.divCeil(usize, m, 16) catch unreachable, 128);
            return;
        }
        if (codec == .f32 and rows <= 8 and (cols % 4 == 0) and (matrix.stride % 16 == 0)) {
            try self.setArgs(self.gemm_f32_skinny_k, .{ matrix.memory, x_f32, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
            try self.runLocal(self.gemm_f32_skinny_k, m, 128);
            return;
        }
        if (codec == .f32 and rows >= 16 and (cols % 16 == 0) and (matrix.stride % 64 == 0)) {
            if (self.gemm_f32_xmx_k) |kx| {
                try self.setArgs(kx, .{ matrix.memory, x_f32, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
                try self.runLocal2D(kx, std.math.divCeil(usize, rows, 128) catch unreachable, std.math.divCeil(usize, m, 32) catch unreachable, 128);
                return;
            }
        }
        const fi: usize = switch (codec) {
            .f32 => 0,
            .f16 => 1,
            .bf16 => 2,
            else => return error.UnsupportedQuantType,
        };
        const kf = self.gemm_float_m8[fi];
        try self.setArgs(kf, .{ matrix.memory, x_f32, out, @as(u32, @intCast(m)), @as(u32, @intCast(rows)), @as(u32, @intCast(cols)), @as(u64, matrix.stride) });
        try self.runLocal2D(kf, std.math.divCeil(usize, rows, 8) catch unreachable, std.math.divCeil(usize, m, 16) catch unreachable, 128);
    }

    pub fn hcNormQ8Batched(self: *Gpu, x: [*]const u8, norm: [*]const u8, out: [*]u8, xq: [*]u8, per_stream: usize, m: usize) !void {
        try self.setArgs(self.hc_norm_q8_b_k, .{ x, norm, out, xq, @as(u32, @intCast(per_stream)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.hc_norm_q8_b_k, g.streams, m, 256);
    }

    pub fn hcPrepareQ8Batched(self: *Gpu, low: [*]u8, inject: [*]u8, lq: [*]u8, n: usize, streams: usize, m: usize) !void {
        try self.setArgs(self.hc_prepare_q8_b_k, .{ low, inject, lq, @as(u32, @intCast(n)), @as(u32, @intCast(streams)), @as(u32, @intCast(m)) });
        try self.runLocal(self.hc_prepare_q8_b_k, m, 128);
    }

    pub fn hcReduceBatched(self: *Gpu, norm: [*]const u8, gate: [*]const u8, out: [*]u8, hidden: usize, streams: usize, m: usize) !void {
        try self.setArgs(self.hc_reduce_b_k, .{ norm, gate, out, @as(u32, @intCast(hidden)), @as(u32, @intCast(streams)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.hc_reduce_b_k, std.math.divCeil(usize, hidden, 128) catch unreachable, m, 128);
    }

    pub fn hcScatterBatched(self: *Gpu, residual: [*]u8, update: [*]const u8, inject: [*]const u8, m: usize) !void {
        try self.setArgs(self.hc_scatter_b_k, .{ residual, update, inject, @as(u32, @intCast(m)) });
        try self.runLocal2D(self.hc_scatter_b_k, g.residual / wg, m, wg);
    }

    pub fn hcScatterNormQ8Batched(self: *Gpu, x: [*]u8, upd: [*]const u8, inj: [*]const u8, norm: [*]const u8, out: [*]u8, xq: [*]u8, per_stream: usize, m: usize) !void {
        try self.setArgs(self.hc_scatter_norm_q8_b_k, .{ x, upd, inj, norm, out, xq, @as(u32, @intCast(per_stream)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.hc_scatter_norm_q8_b_k, g.streams, m, 256);
    }

    pub fn hcReduceQ8Batched(self: *Gpu, norm: [*]const u8, gate: [*]const u8, out: [*]u8, xq: [*]u8, hidden: usize, streams: usize, m: usize) !void {
        try self.setArgs(self.hc_reduce_q8_b_k, .{ norm, gate, out, xq, @as(u32, @intCast(hidden)), @as(u32, @intCast(streams)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.hc_reduce_q8_b_k, std.math.divCeil(usize, hidden / 32, 4) catch unreachable, m, 64);
    }

    pub fn gdnConvBatched(self: *Gpu, qkv: [*]u8, hist: [*]u8, coeff: [*]const u8, pos0: usize, m: usize) !void {
        try self.setArgs(self.gdn_conv_b_k, .{ qkv, hist, coeff, @as(u32, @intCast(pos0)), @as(u32, @intCast(m)) });
        try self.runLocal(self.gdn_conv_b_k, g.conv_width / 128, 128);
    }

    pub fn gdnQkNormBatched(self: *Gpu, qkv: [*]u8, m: usize) !void {
        try self.setArgs(self.gdn_qk_b_k, .{ qkv, @as(u32, @intCast(m)) });
        try self.runLocal2D(self.gdn_qk_b_k, 8, m, 64);
    }

    pub fn gdnGatesBatched(self: *Gpu, a: [*]const u8, dt: [*]const u8, alpha: [*]u8, beta: [*]u8, m: usize) !void {
        try self.setArgs(self.gdn_gates_b_k, .{ a, dt, alpha, beta, @as(u32, @intCast(m)) });
        try self.runLocal2D(self.gdn_gates_b_k, 1, m, 32);
    }

    pub fn gdnStateChunked(self: *Gpu, state: [*]u8, qkv: [*]const u8, decay: [*]const u8, beta: [*]const u8, out: [*]u8, m: usize) !void {
        try self.setArgs(self.gdn_state_chunked_k, .{ state, qkv, decay, beta, out, @as(u32, @intCast(m)) });
        try self.runLocal(self.gdn_state_chunked_k, g.value / 16, 256);
    }

    pub fn gdnPostBatched(self: *Gpu, value: [*]u8, gate: [*]const u8, norm: [*]const u8, m: usize) !void {
        try self.setArgs(self.gdn_post_b_k, .{ value, gate, norm, @as(u32, @intCast(m)) });
        try self.runLocal2D(self.gdn_post_b_k, 8, m, 64);
    }

    pub fn qsaPrepAppendBatched(self: *Gpu, qg_in: [*]const u8, k_in: [*]const u8, v_in: [*]const u8, q_norm: [*]const u8, k_norm: [*]const u8, q_out: [*]u8, gate_out: [*]u8, k_cache: [*]u8, v_cache: [*]u8, pos0: usize, rows: usize, m: usize) !void {
        try self.setArgs(self.qsa_prep_b_k, .{ qg_in, k_in, v_in, q_norm, k_norm, q_out, gate_out, k_cache, v_cache, @as(u32, @intCast(pos0)), @as(u32, @intCast(rows)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.qsa_prep_b_k, g.q_heads + g.kv_heads, m, 16);
    }

    pub fn qsaCausalPrefill(self: *Gpu, kbuf: [*]const u8, vbuf: [*]const u8, q: [*]const u8, gate: [*]const u8, out: [*]u8, pos0: usize, rows: usize, m: usize) !void {
        try self.setArgs(self.qsa_causal_gqa_k, .{ kbuf, vbuf, q, gate, out, @as(u32, @intCast(pos0)), @as(u32, g.q_per_kv), @as(u32, @intCast(rows)), @as(u32, g.head_dim), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.qsa_causal_gqa_k, g.kv_heads, std.math.divCeil(usize, m, 4) catch unreachable, 128);
    }

    pub fn routerTop8Batched(self: *Gpu, logits: [*]const u8, shared: [*]const u8, ids: [*]u8, weights: [*]u8, m: usize) !void {
        try self.setArgs(self.router_k, .{ logits, shared, ids, weights });
        try self.runLocal(self.router_k, m, 16);
    }

    pub fn routerTop8VerifyMailbox(
        self: *Gpu,
        logits: [*]const u8,
        shared: [*]const u8,
        act_xq: [*]const u8,
        host_mb: [*]u8,
        host_act: [*]u8,
        xq_u32_cnt: u32,
        expected_seq: u32,
        m: usize,
    ) !void {
        try self.setArgs(self.router_verify_mb_k, .{ logits, shared, act_xq, host_mb, host_act, xq_u32_cnt, expected_seq });
        try self.runLocal(self.router_verify_mb_k, 1, m * 16);
    }

    pub inline fn supportsBatchMoe(gate_codec: gguf.GgmlType, up_codec: gguf.GgmlType, dn_codec: gguf.GgmlType) bool {
        const g_ok = (gate_codec == .q4_xe2 or gate_codec == .iq3_s or gate_codec == .iq3_xxs);
        const u_ok = (up_codec == .q4_xe2 or up_codec == .iq3_s or up_codec == .iq3_xxs);
        const dn_ok = (dn_codec == .q4_xe2 or dn_codec == .iq3_s or dn_codec == .iq3_xxs);
        return g_ok and u_ok and dn_ok;
    }

    pub fn moeBatchSmallM(
        self: *Gpu,
        experts: [*]const u8,
        xq: [*]const u8,
        tok_ids: [*]const u8,
        tok_w: [*]const u8,
        tasks: [*]const u8,
        n_tiles: usize,
        m_tok: usize,
        hq: [*]u8,
        batch_out: [*]u8,
        gate_codec: gguf.GgmlType,
        up_codec: gguf.GgmlType,
        dn_codec: gguf.GgmlType,
    ) !void {
        if (n_tiles == 0) return;
        if (gate_codec == up_codec) {
            switch (gate_codec) {
                .q4_xe2 => {
                    const kgu = self.moe_gu_m8_batch_q8_k.?;
                    try self.setArgs(kgu, .{ experts, xq, tok_ids, tasks, hq });
                    try self.runLocal2D(kgu, g.feed_forward / 32, n_tiles, 256);
                },
                .iq3_s => {
                    const kgu = self.moe_gu_iq3s_m8_batch_q8_k.?;
                    try self.setArgs(kgu, .{ experts, xq, self.grid, tok_ids, tasks, hq });
                    try self.runLocal2D(kgu, g.feed_forward / 32, n_tiles, 256);
                },
                .iq3_xxs => {
                    const kgu = self.moe_gu_iq3xxs_m8_batch_q8_k.?;
                    try self.setArgs(kgu, .{ experts, xq, self.grid, tok_ids, tasks, hq });
                    try self.runLocal2D(kgu, g.feed_forward / 32, n_tiles, 256);
                },
                else => unreachable,
            }
        } else {
            const kgu = self.moe_gu_mixed_m8_batch_q8_k.?;
            try self.setArgs(kgu, .{ experts, xq, self.grid, tok_ids, tasks, hq });
            try self.runLocal2D(kgu, g.feed_forward / 32, n_tiles, 256);
        }
        const nt_u32: u32 = @intCast(n_tiles);
        const m_u32: u32 = @intCast(m_tok);
        switch (dn_codec) {
            .q4_xe2 => {
                const kdn = self.moe_dn_m8_batch_k.?;
                try self.setArgs(kdn, .{ experts, hq, tok_ids, tok_w, tasks, nt_u32, m_u32, batch_out });
                try self.runLocal(kdn, g.hidden / 32, 256);
            },
            .iq3_s => {
                const kdn = self.moe_dn_iq3s_m8_batch_k.?;
                try self.setArgs(kdn, .{ experts, hq, self.grid, tok_ids, tok_w, tasks, nt_u32, m_u32, batch_out });
                try self.runLocal(kdn, g.hidden / 32, 256);
            },
            .iq3_xxs => {
                const kdn = self.moe_dn_iq3xxs_m8_batch_k.?;
                try self.setArgs(kdn, .{ experts, hq, self.grid, tok_ids, tok_w, tasks, nt_u32, m_u32, batch_out });
                try self.runLocal(kdn, g.hidden / 32, 256);
            },
            else => unreachable,
        }
    }

    pub fn moeBatch(
        self: *Gpu,
        experts: [*]const u8,
        xq: [*]const u8,
        tok_ids: [*]const u8,
        tok_w: [*]const u8,
        tasks: [*]const u8,
        n_tiles: usize,
        hq: [*]u8,
        batch_out: [*]u8,
        gate_codec: gguf.GgmlType,
        up_codec: gguf.GgmlType,
        dn_codec: gguf.GgmlType,
    ) !void {
        if (n_tiles == 0) return;
        if (gate_codec == up_codec) {
            switch (gate_codec) {
                .q4_xe2 => {
                    const kgu = self.moe_gu_batch_q8_k.?;
                    try self.setArgs(kgu, .{ experts, xq, tok_ids, tasks, hq });
                    try self.runLocal2D(kgu, g.feed_forward / 128, n_tiles, 128);
                },
                .iq3_s => {
                    const kgu = self.moe_gu_iq3s_batch_q8_k.?;
                    try self.setArgs(kgu, .{ experts, xq, self.grid, tok_ids, tasks, hq });
                    try self.runLocal2D(kgu, g.feed_forward / 128, n_tiles, 128);
                },
                .iq3_xxs => {
                    const kgu = self.moe_gu_iq3xxs_batch_q8_k.?;
                    try self.setArgs(kgu, .{ experts, xq, self.grid, tok_ids, tasks, hq });
                    try self.runLocal2D(kgu, g.feed_forward / 128, n_tiles, 128);
                },
                else => unreachable,
            }
        } else {
            const kgu = self.moe_gu_mixed_batch_q8_k.?;
            try self.setArgs(kgu, .{ experts, xq, self.grid, tok_ids, tasks, hq });
            try self.runLocal2D(kgu, g.feed_forward / 128, n_tiles, 128);
        }
        switch (dn_codec) {
            .q4_xe2 => {
                const kdn = self.moe_dn_batch_k.?;
                try self.setArgs(kdn, .{ experts, hq, tok_ids, tok_w, tasks, batch_out });
                try self.runLocal2D(kdn, g.hidden / 128, n_tiles, 128);
            },
            .iq3_s => {
                const kdn = self.moe_dn_iq3s_batch_k.?;
                try self.setArgs(kdn, .{ experts, hq, self.grid, tok_ids, tok_w, tasks, batch_out });
                try self.runLocal2D(kdn, g.hidden / 128, n_tiles, 128);
            },
            .iq3_xxs => {
                const kdn = self.moe_dn_iq3xxs_batch_k.?;
                try self.setArgs(kdn, .{ experts, hq, self.grid, tok_ids, tok_w, tasks, batch_out });
                try self.runLocal2D(kdn, g.hidden / 128, n_tiles, 128);
            },
            else => unreachable,
        }
    }

    pub fn mtpRmsNorm(self: *Gpu, x: [*]const u8, w: [*]const u8, out: [*]u8, n: usize) !void {
        try self.setArgs(self.mtp_rms_norm_k, .{ x, w, out, @as(i32, @intCast(n)) });
        try self.runLocal(self.mtp_rms_norm_k, 1, 256);
    }

    pub fn mtpAddBroadcast(self: *Gpu, dst: [*]u8, src: [*]const u8, hidden: usize, streams: usize) !void {
        const total = hidden * streams;
        try self.setArgs(self.mtp_add_broadcast_k, .{ dst, src, @as(i32, @intCast(hidden)), @as(i32, @intCast(streams)) });
        try self.runLocal(self.mtp_add_broadcast_k, std.math.divCeil(usize, total, 256) catch unreachable, 256);
    }

    pub fn moeGroupedGu(self: *Gpu, expert_ptr: [*]const u8, xq: [*]const u8, tok_ids: [*]const u8, n_tok: usize, hidden_out: [*]u8, codec: gguf.GgmlType) !void {
        if (codec == .q4_xe2) {
            try self.setArgs(self.moe_gu_xe2_m16_k, .{ expert_ptr, xq, tok_ids, @as(u32, @intCast(n_tok)), hidden_out });
            try self.runLocal2D(self.moe_gu_xe2_m16_k, g.feed_forward / 128, std.math.divCeil(usize, n_tok, 32) catch unreachable, 128);
            return;
        }
        const k = switch (codec) {
            .iq4_xs => self.moe_gu_iq4xs_k,
            .iq3_s => self.moe_gu_iq3s_k,
            .iq3_xxs => self.moe_gu_iq3xxs_k,
            else => self.moe_gu_grp_k,
        };
        try self.setArgs(k, .{ expert_ptr, xq, self.grid, tok_ids, @as(u32, @intCast(n_tok)), hidden_out });
        try self.runLocal2D(k, g.feed_forward / 128, std.math.divCeil(usize, n_tok, 16) catch unreachable, 128);
    }

    pub fn vecAddF32(self: *Gpu, dst: [*]u8, src: [*]const u8, n: usize) !void {
        try self.setArgs(self.vec_add_k, .{ dst, src, @as(u32, @intCast(n)) });
        try self.runLocal(self.vec_add_k, std.math.divCeil(usize, n, 128) catch unreachable, 128);
    }

    pub fn vitLayerNorm(self: *Gpu, x: [*]const u8, w: [*]const u8, b: [*]const u8, out: [*]u8, n_tok: usize, dim: usize) !void {
        try self.setArgs(self.vit_ln_k, .{ x, w, b, out, @as(i32, @intCast(dim)) });
        try self.runLocal(self.vit_ln_k, n_tok, 128);
    }

    pub fn vitBiasAdd(self: *Gpu, y: [*]u8, bias: [*]const u8, m: usize, n: usize) !void {
        try self.setArgs(self.vit_bias_add_k, .{ y, bias, @as(i32, @intCast(m)), @as(i32, @intCast(n)) });
        try self.runLocal(self.vit_bias_add_k, std.math.divCeil(usize, m * n, 256) catch unreachable, 256);
    }

    pub fn vitBiasGelu(self: *Gpu, y: [*]u8, bias: [*]const u8, m: usize, n: usize) !void {
        try self.setArgs(self.vit_bias_gelu_k, .{ y, bias, @as(i32, @intCast(m)), @as(i32, @intCast(n)) });
        try self.runLocal(self.vit_bias_gelu_k, std.math.divCeil(usize, m * n, 256) catch unreachable, 256);
    }

    pub fn vitBiasResAdd(self: *Gpu, hidden: [*]u8, proj: [*]const u8, bias: [*]const u8, m: usize, n: usize) !void {
        try self.setArgs(self.vit_bias_res_add_k, .{ hidden, proj, bias, @as(i32, @intCast(m)), @as(i32, @intCast(n)) });
        try self.runLocal(self.vit_bias_res_add_k, std.math.divCeil(usize, m * n, 256) catch unreachable, 256);
    }

    pub fn vitRope2D(self: *Gpu, qkv: [*]u8, pos_y: [*]const u8, pos_x: [*]const u8, inv_freq: [*]const u8, n_patches: usize, v_dim: usize, n_heads: usize, hdim: usize) !void {
        try self.setArgs(self.vit_rope2d_k, .{ qkv, pos_y, pos_x, inv_freq, @as(i32, @intCast(n_patches)), @as(i32, @intCast(v_dim)), @as(i32, @intCast(n_heads)), @as(i32, @intCast(hdim)) });
        try self.runLocal2D(self.vit_rope2d_k, n_heads * 2, n_patches, 32);
    }

    pub fn vitAttnH72(self: *Gpu, qkv: [*]const u8, out: [*]u8, n_patches: usize, v_dim: usize, n_heads: usize, scale: f32) !void {
        try self.setArgs(self.vit_attn_h72_k, .{ qkv, out, @as(i32, @intCast(n_patches)), @as(i32, @intCast(v_dim)), scale });
        try self.runLocal2D(self.vit_attn_h72_k, n_heads, std.math.divCeil(usize, n_patches, 8) catch unreachable, 128);
    }

    pub fn dflashRmsNorm(self: *Gpu, residual: [*]u8, add: [*]const u8, w: [*]const u8, out: [*]u8, dim: usize, m: usize, do_add: bool) !void {
        try self.setArgs(self.dflash_rmsnorm_k, .{ residual, add, w, out, @as(u32, @intCast(dim)), @as(u32, @intCast(m)), @as(u32, if (do_add) 1 else 0) });
        try self.runLocal(self.dflash_rmsnorm_k, m, 256);
    }

    pub fn dflashGroupedConv(self: *Gpu, x: [*]const u8, proj: [*]const u8, base_k: [*]const u8, out: [*]u8, side: u32, block_size: usize, m: usize) !void {
        try self.setArgs(self.dflash_conv_k, .{ x, proj, base_k, out, side, @as(u32, @intCast(block_size)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.dflash_conv_k, 8, m, 256);
    }

    pub fn dflashKvAppend(self: *Gpu, k_in: [*]const u8, v_in: [*]const u8, k_norm: [*]const u8, k_cache: [*]u8, v_cache: [*]u8, pos0: usize, n_tok: usize) !void {
        try self.setArgs(self.dflash_kv_append_k, .{ k_in, v_in, k_norm, k_cache, v_cache, @as(u32, @intCast(pos0)), @as(u32, @intCast(n_tok)) });
        try self.runLocal2D(self.dflash_kv_append_k, 2, n_tok, 128);
    }

    pub fn dflashQkNormRope(self: *Gpu, q: [*]u8, k: [*]u8, q_norm: [*]const u8, k_norm: [*]const u8, pos0: usize, m: usize) !void {
        try self.setArgs(self.dflash_qk_norm_rope_k, .{ q, k, q_norm, k_norm, @as(u32, @intCast(pos0)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.dflash_qk_norm_rope_k, 18, m, 128);
    }

    pub fn dflashAttnSw(self: *Gpu, q: [*]const u8, blk_k: [*]const u8, blk_v: [*]const u8, k_cache: [*]const u8, v_cache: [*]const u8, out: [*]u8, ctx_len: usize, m: usize) !void {
        if (ctx_len >= 64) {
            const split_k: usize = if (ctx_len >= 512) 16 else 8;
            try self.setArgs(self.dflash_attn_sw_sk_k, .{
                q, blk_k, blk_v, k_cache, v_cache,
                @as(u32, @intCast(ctx_len)), @as(u32, @intCast(m)), @as(u32, @intCast(split_k)),
                self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass,
            });
            try self.runLocal3D(self.dflash_attn_sw_sk_k, 2, split_k, m, 128);
            try self.setArgs(self.dflash_attn_sw_merge_k, .{
                self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass,
                @as(u32, @intCast(split_k)), out,
            });
            try self.runLocal2D(self.dflash_attn_sw_merge_k, 16, m, 16);
            return;
        }
        try self.setArgs(self.dflash_attn_sw_k, .{ q, blk_k, blk_v, k_cache, v_cache, out, @as(u32, @intCast(ctx_len)), @as(u32, @intCast(m)) });
        try self.runLocal2D(self.dflash_attn_sw_k, 16, m, 16);
    }

    pub fn dflashSiluMul(self: *Gpu, gate: [*]const u8, up: [*]const u8, out: [*]u8, n: usize) !void {
        try self.setArgs(self.dflash_silu_mul_k, .{ gate, up, out, @as(u32, @intCast(n)) });
        try self.runLocal(self.dflash_silu_mul_k, std.math.divCeil(usize, n, 256) catch unreachable, 256);
    }

    pub fn dflashTopk16Chunks(self: *Gpu, logits: [*]const u8, out_ids: [*]u8, out_vals: [*]u8, vocab: usize, m: usize, n_chunks: usize) !void {
        try self.setArgs(self.dflash_topk16_k, .{ logits, out_ids, out_vals, @as(u32, @intCast(vocab)), @as(u32, @intCast(m)), @as(u32, @intCast(n_chunks)) });
        try self.runLocal2D(self.dflash_topk16_k, n_chunks, m, 256);
    }

    pub fn dflashCopyTap(self: *Gpu, src: [*]const u8, dst: [*]u8, m: usize, tap_idx: usize) !void {
        try self.setArgs(self.dflash_copy_tap_k, .{ src, dst, @as(u32, @intCast(m)), @as(u32, @intCast(tap_idx)) });
        try self.runLocal2D(self.dflash_copy_tap_k, 8, m, 256);
    }

    pub inline fn isMultiCodec(codec: u32) bool {
        const c: gguf.GgmlType = @fromBackingInt(@intCast(codec));
        return c == .q8_xe2 or c == .f32 or c == .f16 or c == .bf16;
    }

    pub fn hcDownInjectSilu(
        self: *Gpu,
        down: Matrix,
        inj: ?Matrix,
        xf: [*]const u8,
        out_low: [*]u8,
        out_inj: [*]u8,
        n_down: usize,
        n_inj: usize,
        k: usize,
    ) !void {
        const has_inj = (inj != null and n_inj > 0);
        const im = if (has_inj) inj.? else down;
        const ni: usize = if (has_inj) n_inj else 0;
        try self.setArgs(self.hc_down_inj_silu_k, .{
            down.memory, @as(u32, down.codec), @as(u64, down.stride),
            im.memory,   @as(u32, im.codec),   @as(u64, im.stride),
            xf,          self.act,
            out_low,     out_inj,
            @as(i32, @intCast(n_down)), @as(i32, @intCast(ni)), @as(i32, @intCast(k)),
        });
        try self.runLocal(self.hc_down_inj_silu_k, std.math.divCeil(usize, n_down + ni, 8) catch unreachable, 128);
    }

    pub fn hcUpFusedQ8Xe2(self: *Gpu, up: Matrix, low_f32: [*]const u8, out_gates: [*]u8, n: usize, k: usize) !void {
        try self.setArgs(self.hc_up_fused_k, .{
            up.memory, low_f32, out_gates,
            @as(i32, @intCast(n)), @as(i32, @intCast(k)), @as(u64, up.stride),
        });
        try self.runLocal(self.hc_up_fused_k, std.math.divCeil(usize, n, 16) catch unreachable, 128);
    }

    pub fn hcUpReduceQ8Xe2(self: *Gpu, up: Matrix, low_f32: [*]const u8, norm: [*]const u8, out: [*]u8, hidden: usize, k: usize) !void {
        try self.setArgs(self.hc_up_reduce_k, .{
            up.memory, low_f32, norm, out, self.act,
            @as(i32, @intCast(hidden)), @as(i32, @intCast(k)), @as(u64, up.stride),
        });
        try self.runLocal(self.hc_up_reduce_k, hidden / 32, 128);
    }

    pub fn multiProj4(
        self: *Gpu,
        m0: Matrix, y0: [*]u8, n0: usize,
        m1: Matrix, y1: [*]u8, n1: usize,
        m2: ?Matrix, y2: [*]u8, n2: usize,
        m3: ?Matrix, y3: [*]u8, n3: usize,
        xf: [*]const u8,
        k: usize,
    ) !void {
        const w2 = m2 orelse m0;
        const w3 = m3 orelse m0;
        const rows2: usize = if (m2 != null) n2 else 0;
        const rows3: usize = if (m3 != null) n3 else 0;
        const total = n0 + n1 + rows2 + rows3;
        try self.setArgs(self.multi_proj4_k, .{
            m0.memory, @as(u32, m0.codec), @as(u64, m0.stride), y0, @as(i32, @intCast(n0)),
            m1.memory, @as(u32, m1.codec), @as(u64, m1.stride), y1, @as(i32, @intCast(n1)),
            w2.memory, @as(u32, w2.codec), @as(u64, w2.stride), y2, @as(i32, @intCast(rows2)),
            w3.memory, @as(u32, w3.codec), @as(u64, w3.stride), y3, @as(i32, @intCast(rows3)),
            xf, self.act, @as(i32, @intCast(k)),
        });
        try self.runLocal(self.multi_proj4_k, std.math.divCeil(usize, total, 16) catch unreachable, 128);
    }

    pub fn hcDownInjectSiluSmallM(
        self: *Gpu,
        down: Matrix,
        inj: ?Matrix,
        xf: [*]const u8,
        xq: [*]const u8,
        out_low: [*]u8,
        out_inj: [*]u8,
        n_down: usize,
        n_inj: usize,
        k: usize,
        m: usize,
    ) !void {
        const has_inj = (inj != null and n_inj > 0);
        const im = if (has_inj) inj.? else down;
        const ni: usize = if (has_inj) n_inj else 0;
        try self.setArgs(self.hc_down_inj_silu_sm_k, .{
            down.memory, @as(u32, down.codec), @as(u64, down.stride),
            im.memory,   @as(u32, im.codec),   @as(u64, im.stride),
            xf,          xq,
            out_low,     out_inj,
            @as(i32, @intCast(n_down)), @as(i32, @intCast(ni)), @as(i32, @intCast(k)), @as(i32, @intCast(m)),
        });
        try self.runLocal(self.hc_down_inj_silu_sm_k, std.math.divCeil(usize, n_down + ni, 8) catch unreachable, 128);
    }

    pub fn hcUpReduceQ8SmallM(
        self: *Gpu,
        up: Matrix,
        low_f32: [*]const u8,
        norm: [*]const u8,
        out: [*]u8,
        xq: [*]u8,
        hidden: usize,
        k: usize,
        m: usize,
    ) !void {
        try self.setArgs(self.hc_up_reduce_sm_k, .{
            up.memory, low_f32, norm, out, xq,
            @as(i32, @intCast(hidden)), @as(i32, @intCast(k)), @as(i32, @intCast(m)), @as(u64, up.stride),
        });
        try self.runLocal(self.hc_up_reduce_sm_k, hidden / 32, 128);
    }

    pub fn multiProj4SmallM(
        self: *Gpu,
        m0: Matrix, y0: [*]u8, n0: usize,
        m1: Matrix, y1: [*]u8, n1: usize,
        m2: ?Matrix, y2: [*]u8, n2: usize,
        m3: ?Matrix, y3: [*]u8, n3: usize,
        xf: [*]const u8,
        xq: [*]const u8,
        k: usize,
        m: usize,
    ) !void {
        const w2 = m2 orelse m0;
        const w3 = m3 orelse m0;
        const rows2: usize = if (m2 != null) n2 else 0;
        const rows3: usize = if (m3 != null) n3 else 0;
        const total = n0 + n1 + rows2 + rows3;
        try self.setArgs(self.multi_proj4_sm_k, .{
            m0.memory, @as(u32, m0.codec), @as(u64, m0.stride), y0, @as(i32, @intCast(n0)),
            m1.memory, @as(u32, m1.codec), @as(u64, m1.stride), y1, @as(i32, @intCast(n1)),
            w2.memory, @as(u32, w2.codec), @as(u64, w2.stride), y2, @as(i32, @intCast(rows2)),
            w3.memory, @as(u32, w3.codec), @as(u64, w3.stride), y3, @as(i32, @intCast(rows3)),
            xf, xq, @as(i32, @intCast(k)), @as(i32, @intCast(m)),
        });
        try self.runLocal(self.multi_proj4_sm_k, std.math.divCeil(usize, total, 8) catch unreachable, 128);
    }

    pub fn moeGroupedDn(self: *Gpu, expert_ptr: [*]const u8, hq: [*]const u8, tok_ids: [*]const u8, tok_w: [*]const u8, n_tok: usize, batch_out: [*]u8, codec: gguf.GgmlType) !void {
        if (codec == .q4_xe2) {
            try self.setArgs(self.moe_dn_xe2_m16_k, .{ expert_ptr, hq, tok_ids, tok_w, @as(u32, @intCast(n_tok)), batch_out });
            try self.runLocal2D(self.moe_dn_xe2_m16_k, g.hidden / 128, std.math.divCeil(usize, n_tok, 32) catch unreachable, 128);
            return;
        }
        const k = switch (codec) {
            .iq4_xs => self.moe_dn_iq4xs_k,
            .iq3_s => self.moe_dn_iq3s_k,
            .iq3_xxs => self.moe_dn_iq3xxs_k,
            else => self.moe_dn_grp_k,
        };
        try self.setArgs(k, .{ expert_ptr, hq, self.grid, tok_ids, tok_w, @as(u32, @intCast(n_tok)), batch_out });
        try self.runLocal2D(k, g.hidden / 128, std.math.divCeil(usize, n_tok, 16) catch unreachable, 128);
    }

    pub fn qsaExact(self: *Gpu, kbuf: [*]const u8, vbuf: [*]const u8, q: [*]const u8, gate: [*]const u8, out: [*]u8, pos: usize, rows: usize) !void {
        if (pos >= 128) {
            const split_k: usize = if (pos >= 24576) 128 else if (pos >= 8192) 64 else if (pos >= 1024) 32 else 16;
            try self.setArgs(self.qsa_splitk_k, .{ kbuf, vbuf, q, @as(u32, @intCast(pos)), @as(u32, g.q_per_kv), @as(u32, @intCast(rows)), @as(u32, g.head_dim), @as(u32, @intCast(split_k)), self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass });
            try self.runLocal2D(self.qsa_splitk_k, g.kv_heads, split_k, 128);
            try self.qsaMergeGate(self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass, split_k, gate, out);
            return;
        }
        try self.setArgs(self.qsa_k, .{ kbuf, vbuf, q, gate, out, @as(u32, @intCast(pos)), @as(u32, g.q_per_kv), @as(u32, @intCast(rows)), @as(u32, g.head_dim) });
        try self.runLocal(self.qsa_k, g.q_heads, 16);
    }

    pub fn qsaPackets(self: *Gpu, kc: [*]const u8, vc: [*]const u8, tab: [*]const u8, q: [*]const u8, rows: [*]const u8, n_rows: usize, pos: usize, chunk_rows: usize, kc_stride: usize, vc_stride: usize, out: [*]u8, peak: [*]u8, mass: [*]u8) !void {
        try self.setArgs(self.qsa_packets_k, .{ kc, vc, tab, q, rows, @as(u32, @intCast(n_rows)), @as(u32, @intCast(pos)), @as(u32, @intCast(chunk_rows)), @as(u32, g.q_per_kv), @as(u32, g.head_dim), @as(u32, @intCast(kc_stride)), @as(u32, @intCast(vc_stride)), out, peak, mass });
        try self.runLocal(self.qsa_packets_k, g.q_heads, 16);
    }

    pub fn qsaExactRows(self: *Gpu, kbuf: [*]const u8, vbuf: [*]const u8, q: [*]const u8, rows: [*]const u8, n_rows: usize, ring: usize, sink: usize, cap: usize, map: usize, out: [*]u8, peak: [*]u8, mass: [*]u8) !void {
        try self.setArgs(self.qsa_exact_rows_k, .{ kbuf, vbuf, q, rows, @as(u32, @intCast(n_rows)), @as(u32, g.q_per_kv), @as(u32, g.head_dim), @as(u32, @intCast(ring)), @as(u32, @intCast(sink)), @as(u32, @intCast(cap)), @as(u32, @intCast(map)), out, peak, mass });
        try self.runLocal(self.qsa_exact_rows_k, g.q_heads, 16);
    }

    pub fn qsaMergeGate(self: *Gpu, terms_out: [*]const u8, terms_peak: [*]const u8, terms_mass: [*]const u8, n_terms: usize, gate: [*]const u8, out: [*]u8) !void {
        try self.setArgs(self.qsa_merge_k, .{ terms_out, terms_peak, terms_mass, @as(u32, @intCast(n_terms)), gate, out, @as(u32, g.head_dim) });
        try self.runLocal(self.qsa_merge_k, g.q_heads, 16);
    }

    pub fn sealkvPrepAppend(
        self: *Gpu,
        qg_in: [*]const u8,
        k_in: [*]const u8,
        v_in: [*]const u8,
        q_norm: [*]const u8,
        k_norm: [*]const u8,
        q_out: [*]u8,
        gate_out: [*]u8,
        kv: sealkv.LayerDev,
        pos: usize,
    ) !void {
        try self.setArgs(self.sealkv_prep_k, .{
            qg_in, k_in, v_in, q_norm, k_norm, self.sealkv_rht,
            q_out, gate_out, kv.sink_k, kv.sink_v, kv.ring_k, kv.ring_v,
            @as(i32, @intCast(pos)),
        });
        try self.runLocal(self.sealkv_prep_k, g.q_heads + g.kv_heads, 16);
    }

    pub fn sealkvPrepStageBatched(
        self: *Gpu,
        qg_in: [*]const u8,
        k_in: [*]const u8,
        v_in: [*]const u8,
        q_norm: [*]const u8,
        k_norm: [*]const u8,
        q_out: [*]u8,
        gate_out: [*]u8,
        stage_k: [*]u8,
        stage_v: [*]u8,
        pos0: usize,
        m: usize,
    ) !void {
        return self.sealkvPrepStageStrided(qg_in, k_in, v_in, q_norm, k_norm, q_out, gate_out, stage_k, stage_v, pos0, m, m, 0);
    }

    pub fn sealkvPrepStageStrided(
        self: *Gpu,
        qg_in: [*]const u8,
        k_in: [*]const u8,
        v_in: [*]const u8,
        q_norm: [*]const u8,
        k_norm: [*]const u8,
        q_out: [*]u8,
        gate_out: [*]u8,
        stage_k: [*]u8,
        stage_v: [*]u8,
        pos0: usize,
        m: usize,
        stage_stride: usize,
        stage_off: usize,
    ) !void {
        try self.setArgs(self.sealkv_prep_b_k, .{
            qg_in, k_in, v_in, q_norm, k_norm, self.sealkv_rht,
            q_out, gate_out, stage_k, stage_v,
            @as(i32, @intCast(pos0)), @as(i32, @intCast(m)),
            @as(i32, @intCast(stage_stride)), @as(i32, @intCast(stage_off)),
        });
        try self.runLocal2D(self.sealkv_prep_b_k, g.q_heads + g.kv_heads, m, 16);
    }

    pub fn sealkvCopyStageToDense(
        self: *Gpu,
        stage_k: [*]const u8,
        stage_v: [*]const u8,
        kv: sealkv.LayerDev,
        pos0: usize,
        m: usize,
        stage_stride: usize,
        new_M: usize,
    ) !void {
        try self.setArgs(self.sealkv_copy_dense_k, .{
            stage_k, stage_v, kv.sink_k, kv.sink_v, kv.ring_k, kv.ring_v,
            @as(i32, @intCast(pos0)), @as(i32, @intCast(m)),
            @as(i32, @intCast(stage_stride)), @as(i32, @intCast(new_M)),
        });
        try self.runLocal2D(self.sealkv_copy_dense_k, g.kv_heads, m, 16);
    }

    pub fn sealkvSealRange(
        self: *Gpu,
        kv: sealkv.LayerDev,
        lay: sealkv.LayerLayout,
        stage_k: [*]const u8,
        stage_v: [*]const u8,
        old_M: usize,
        new_M: usize,
        stage_pos0: usize,
        stage_stride: usize,
    ) !void {
        if (new_M <= old_M) return;
        const blk0: usize = (old_M - sealkv.sink_rows) / sealkv.block_rows;
        const n_blocks: usize = (new_M - old_M) / sealkv.block_rows;
        const n_rows: usize = n_blocks * sealkv.block_rows;

        // 1. Compute INT4 BMS block-mean records for K and V
        try self.setArgs(self.sealkv_means_k, .{
            kv.ring_k, stage_k, kv.k_mean_u, kv.k_mean_s,
            @as(i32, @intCast(blk0)), @as(i32, @intCast(n_blocks)), @as(i32, @intCast(lay.max_blocks)),
            @as(i32, @intCast(stage_pos0)), @as(i32, @intCast(stage_stride)),
        });
        try self.runLocal2D(self.sealkv_means_k, n_blocks, g.kv_heads, 16);

        try self.setArgs(self.sealkv_means_k, .{
            kv.ring_v, stage_v, kv.v_mean_u, kv.v_mean_s,
            @as(i32, @intCast(blk0)), @as(i32, @intCast(n_blocks)), @as(i32, @intCast(lay.max_blocks)),
            @as(i32, @intCast(stage_pos0)), @as(i32, @intCast(stage_stride)),
        });
        try self.runLocal2D(self.sealkv_means_k, n_blocks, g.kv_heads, 16);

        // 2. Tail-biting CPTC L=10 Viterbi encode for K and V
        const k_kern = if (lay.mode.bitsK() == 4) self.sealkv_vit_b4_k else self.sealkv_vit_b2_k;
        try self.setArgs(k_kern, .{
            kv.ring_k, stage_k, kv.k_mean_u, kv.k_mean_s, self.sealkv_cb,
            kv.k_codes, kv.k_scales,
            @as(i32, @intCast(blk0)), @as(i32, @intCast(n_rows)),
            @as(i32, @intCast(lay.max_sealed_rows)), @as(i32, @intCast(lay.max_blocks)),
            @as(i32, @intCast(stage_pos0)), @as(i32, @intCast(stage_stride)),
        });
        try self.runLocal2D(k_kern, n_rows, g.kv_heads, 64);

        const v_kern = if (lay.mode.bitsV() == 4) self.sealkv_vit_b4_k else self.sealkv_vit_b2_k;
        try self.setArgs(v_kern, .{
            kv.ring_v, stage_v, kv.v_mean_u, kv.v_mean_s, self.sealkv_cb,
            kv.v_codes, kv.v_scales,
            @as(i32, @intCast(blk0)), @as(i32, @intCast(n_rows)),
            @as(i32, @intCast(lay.max_sealed_rows)), @as(i32, @intCast(lay.max_blocks)),
            @as(i32, @intCast(stage_pos0)), @as(i32, @intCast(stage_stride)),
        });
        try self.runLocal2D(v_kern, n_rows, g.kv_heads, 64);
    }

    pub fn sealkvDecode(
        self: *Gpu,
        kv: sealkv.LayerDev,
        lay: sealkv.LayerLayout,
        q: [*]const u8,
        gate: [*]const u8,
        out: [*]u8,
        pos: usize,
    ) !void {
        const split_k: usize = if (pos >= 65536) 256 else if (pos >= 12288) 128 else if (pos >= 4096) 64 else if (pos >= 1024) 32 else if (pos >= 128) 16 else 1;
        const sealed_end = sealkv.sealedEnd(pos + 1);
        try self.setArgs(self.sealkv_decode_k, .{
            kv.sink_k, kv.sink_v, kv.ring_k, kv.ring_v,
            kv.k_codes, kv.v_codes, kv.k_scales, kv.v_scales,
            kv.k_mean_u, kv.k_mean_s, kv.v_mean_u, kv.v_mean_s,
            self.sealkv_cb, q,
            @as(i32, @intCast(pos)), @as(i32, @intCast(sealed_end)),
            @as(i32, @intCast(lay.max_sealed_rows)), @as(i32, @intCast(lay.max_blocks)),
            @as(i32, @intCast(lay.mode.bitsK())), @as(i32, @intCast(lay.mode.bitsV())),
            @as(i32, @intCast(split_k)),
            self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass,
        });
        try self.runLocal2D(self.sealkv_decode_k, g.kv_heads, split_k, 128);
        try self.setArgs(self.sealkv_merge_k, .{
            self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass,
            @as(i32, @intCast(split_k)), self.sealkv_rht, gate, out, self.act,
        });
        try self.runLocal(self.sealkv_merge_k, g.q_heads, 16);
    }

    pub fn sealkvCausalPrefill(
        self: *Gpu,
        kv: sealkv.LayerDev,
        lay: sealkv.LayerLayout,
        stage_k: [*]const u8,
        stage_v: [*]const u8,
        q: [*]const u8,
        gate: [*]const u8,
        out: [*]u8,
        pos0: usize,
        old_M: usize,
        m: usize,
    ) !void {
        return self.sealkvCausalPrefillStrided(kv, lay, stage_k, stage_v, q, gate, out, pos0, old_M, m, m, 0);
    }

    pub fn sealkvCausalPrefillStrided(
        self: *Gpu,
        kv: sealkv.LayerDev,
        lay: sealkv.LayerLayout,
        stage_k: [*]const u8,
        stage_v: [*]const u8,
        q: [*]const u8,
        gate: [*]const u8,
        out: [*]u8,
        stage_pos0: usize,
        old_M: usize,
        m: usize,
        stage_stride: usize,
        stage_q_off: usize,
    ) !void {
        const q_tile: usize = if (build_options.is_acm) 8 else 16;
        const n_qt: usize = std.math.divCeil(usize, m, q_tile) catch unreachable;
        // Xe2 Tiled L2-Resident FP16 Pre-Decode FlashAttention (100% lossless!):
        // Amortizes CPTC decode 64x across all Q-tiles in a chunk using a 4 MiB L2-resident FP16 tile.
        if (!build_options.is_acm and m >= 64 and m <= g.prefill_chunk and old_M > 128 + 256) {
            if (self.sealkv_decode_tile_k != null and self.sealkv_pf_tile_k != null and self.sealkv_pf_dense_k != null) {
                const tile_cap: usize = 4096;
                if (self.sealkv_tile_k == null) {
                    const tile_bytes: usize = g.kv_heads * tile_cap * g.head_dim * @sizeOf(u16);
                    const lse_bytes: usize = g.prefill_chunk * g.q_heads * @sizeOf(f32);
                    self.sealkv_tile_k = try self.allocDevice(tile_bytes);
                    self.sealkv_tile_v = try self.allocDevice(tile_bytes);
                    self.sealkv_lse_mx = try self.allocDevice(lse_bytes);
                    self.sealkv_lse_sm = try self.allocDevice(lse_bytes);
                }
                const tk = self.sealkv_tile_k.?;
                const tv = self.sealkv_tile_v.?;
                const lmx = self.sealkv_lse_mx.?;
                const lsm = self.sealkv_lse_sm.?;
                const n_sealed: usize = old_M - 128;
                var sr0: usize = 0;
                while (sr0 < n_sealed) : (sr0 += tile_cap) {
                    const t_rows: usize = @min(tile_cap, n_sealed - sr0);
                    const n_blks: usize = std.math.divCeil(usize, t_rows, 16) catch unreachable;
                    try self.setArgs(self.sealkv_decode_tile_k.?, .{
                        kv.k_codes, kv.v_codes, kv.k_scales, kv.v_scales,
                        kv.k_mean_u, kv.k_mean_s, kv.v_mean_u, kv.v_mean_s,
                        self.sealkv_cb,
                        @as(i32, @intCast(sr0)), @as(i32, @intCast(t_rows)),
                        @as(i32, @intCast(lay.max_sealed_rows)), @as(i32, @intCast(lay.max_blocks)),
                        @as(i32, @intCast(lay.mode.bitsK())), @as(i32, @intCast(lay.mode.bitsV())),
                        @as(i32, @intCast(tile_cap)),
                        tk, tv,
                    });
                    try self.runLocal2D(self.sealkv_decode_tile_k.?, g.kv_heads, n_blks, 256);
                    try self.setArgs(self.sealkv_pf_tile_k.?, .{
                        tk, tv, q,
                        @as(i32, @intCast(t_rows)), @as(i32, @intCast(tile_cap)),
                        @as(i32, @intCast(m)), @as(i32, if (sr0 == 0) 1 else 0),
                        out, lmx, lsm,
                    });
                    try self.runLocal2D(self.sealkv_pf_tile_k.?, g.kv_heads, n_qt, 256);
                }
                try self.setArgs(self.sealkv_pf_dense_k.?, .{
                    kv.sink_k, kv.sink_v, kv.ring_k, kv.ring_v,
                    stage_k, stage_v, self.sealkv_rht,
                    q, gate, out, lmx, lsm,
                    @as(i32, @intCast(stage_pos0)), @as(i32, @intCast(old_M)),
                    @as(i32, @intCast(m)), @as(i32, @intCast(stage_stride)), @as(i32, @intCast(stage_q_off)),
                });
                try self.runLocal2D(self.sealkv_pf_dense_k.?, g.kv_heads, n_qt, 256);
                return;
            }
        }
        try self.setArgs(self.sealkv_causal_k, .{
            kv.sink_k, kv.sink_v, kv.ring_k, kv.ring_v,
            kv.k_codes, kv.v_codes, kv.k_scales, kv.v_scales,
            kv.k_mean_u, kv.k_mean_s, kv.v_mean_u, kv.v_mean_s,
            stage_k, stage_v, self.sealkv_cb, self.sealkv_rht,
            q, gate, out,
            @as(i32, @intCast(stage_pos0)), @as(i32, @intCast(old_M)),
            @as(i32, @intCast(lay.max_sealed_rows)), @as(i32, @intCast(lay.max_blocks)),
            @as(i32, @intCast(lay.mode.bitsK())), @as(i32, @intCast(lay.mode.bitsV())),
            @as(i32, @intCast(m)), @as(i32, @intCast(stage_stride)), @as(i32, @intCast(stage_q_off)),
        });
        try self.runLocal2D(self.sealkv_causal_k, g.kv_heads, n_qt, 256);
    }

    pub fn sealkvVerifySplitK(
        self: *Gpu,
        kv: sealkv.LayerDev,
        lay: sealkv.LayerLayout,
        stage_k: [*]const u8,
        stage_v: [*]const u8,
        q: [*]const u8,
        gate: [*]const u8,
        out: [*]u8,
        xq_out: [*]u8,
        stage_pos0: usize,
        old_M: usize,
        m: usize,
    ) !void {
        // qsa_sk_out holds 256 slots: split_k * m <= 256
        const max_sk: usize = 256 / @max(m, 1);
        const total = stage_pos0 + m;
        const target_sk: usize = if (total >= 16384) 64 else if (total >= 2048) 32 else if (total >= 256) 16 else 4;
        const split_k: usize = @max(@as(usize, 1), @min(max_sk, target_sk));
        const vk = if (m <= 4) (self.sealkv_verify_m4_k orelse self.sealkv_verify_k) else self.sealkv_verify_k;
        try self.setArgs(vk, .{
            kv.sink_k, kv.sink_v, kv.ring_k, kv.ring_v,
            kv.k_codes, kv.v_codes, kv.k_scales, kv.v_scales,
            kv.k_mean_u, kv.k_mean_s, kv.v_mean_u, kv.v_mean_s,
            stage_k, stage_v, self.sealkv_cb,
            q,
            @as(i32, @intCast(stage_pos0)), @as(i32, @intCast(old_M)),
            @as(i32, @intCast(lay.max_sealed_rows)), @as(i32, @intCast(lay.max_blocks)),
            @as(i32, @intCast(lay.mode.bitsK())), @as(i32, @intCast(lay.mode.bitsV())),
            @as(i32, @intCast(m)), @as(i32, @intCast(m)), @as(i32, @intCast(split_k)),
            self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass,
        });
        try self.runLocal2D(vk, g.kv_heads, split_k, 256);
        try self.setArgs(self.sealkv_merge_b_k, .{
            self.qsa_sk_out, self.qsa_sk_peak, self.qsa_sk_mass,
            @as(i32, @intCast(split_k)), self.sealkv_rht, gate, out, xq_out,
        });
        try self.runLocal2D(self.sealkv_merge_b_k, g.q_heads, m, 16);
    }

    pub fn matvec(self: *Gpu, weights: [*]const u8, codec: gguf.GgmlType, x: []const f32, y: []f32) !void {
        const matrix: Matrix = .{ .memory = weights, .codec = @backingInt(codec), .stride = @intCast(codec.rowBytes(x.len)) };
        try self.project(x, &.{.{ .matrix = matrix, .output = y }});
    }

    pub fn delta(self: *Gpu, state: [*]u8, qkv: *const [g.conv_width]f32, decay: *const [g.gdn_v_heads]f32, beta: *const [g.gdn_v_heads]f32, y: *[g.value]f32) !void {
        const floats: [*]f32 = @ptrCast(@alignCast(self.host.?));
        @memcpy(floats[0..g.conv_width], qkv);
        @memcpy(floats[g.conv_width..][0..g.gdn_v_heads], decay);
        @memcpy(floats[g.conv_width + g.gdn_v_heads ..][0..g.gdn_v_heads], beta);
        const dp = self.upload + g.conv_width * @sizeOf(f32);
        const bp = dp + g.gdn_v_heads * @sizeOf(f32);
        try self.driver.copyQueued(self.upload, self.host.?, (g.conv_width + 2 * g.gdn_v_heads) * @sizeOf(f32));
        try self.setArgs(self.gdn, .{ state, self.upload, dp, bp, self.result });
        try self.run(self.gdn, g.value / (wg / 16));
        try self.readResult(y);
    }

    pub fn expertBatch(self: *Gpu, entries: *const [g.routed + 1]Expert, x: *const [g.hidden]f32, y: *[g.hidden]f32) !void {
        const input = std.mem.asBytes(x);
        const descriptors = std.mem.asBytes(entries);
        @memcpy(self.host.?[0..input.len], input);
        @memcpy(self.host.?[input.len..][0..descriptors.len], descriptors);
        try self.driver.copyQueued(self.upload, self.host.?, input.len);
        try self.driver.copyQueued(self.expert_table, self.host.? + input.len, descriptors.len);
        if (self.exact) {
            try self.setArgs(self.moe_exact[0], .{ self.expert_table, self.upload, self.grid, self.expert_hidden });
            try self.run(self.moe_exact[0], (g.routed + 1) * g.feed_forward / (wg / 16));
            try self.setArgs(self.moe_exact[1], .{ self.expert_table, self.expert_hidden, self.grid, self.expert_out });
            try self.run(self.moe_exact[1], (g.routed + 1) * g.hidden / (wg / 16));
            try self.setArgs(self.moe[2], .{ self.expert_out, self.result });
            try self.run(self.moe[2], g.hidden / wg);
            try self.readResult(y);
            return;
        }
        try self.setArgs(self.quant, .{ self.upload, self.act, @as(u32, 1), @as(u32, g.hidden) });
        try self.runLocal(self.quant, std.math.divCeil(usize, g.hidden / 32, 4) catch unreachable, 64);
        try self.setArgs(self.moe[0], .{ self.expert_table, self.act, self.grid, self.expert_hidden });
        try self.runLocal(self.moe[0], (g.routed + 1) * g.feed_forward / 4, 64);
        try self.setArgs(self.quant, .{ self.expert_hidden, self.act2, @as(u32, g.routed + 1), @as(u32, g.feed_forward) });
        try self.runLocal(self.quant, std.math.divCeil(usize, (g.routed + 1) * g.feed_forward / 32, 4) catch unreachable, 64);
        try self.setArgs(self.moe[1], .{ self.expert_table, self.act2, self.grid, self.expert_out });
        try self.runLocal(self.moe[1], (g.routed + 1) * g.hidden / 4, 64);
        try self.setArgs(self.moe[2], .{ self.expert_out, self.result });
        try self.run(self.moe[2], g.hidden / wg);
        try self.readResult(y);
    }
};

pub fn probe(out: *std.Io.Writer) !void {
    try out.print("kestrel AOT target: {s}\nIntel Level Zero GPUs:\n", .{build_options.gpu_arch});
    try ze.ZeDriver.listDevices(out);
    var gpu = try Gpu.init(std.heap.page_allocator, 0);
    defer gpu.deinit();
    const weight = try gpu.allocDevice(2 * @sizeOf(f32));
    const a = [_]f32{ 2, 3 };
    try gpu.driver.copySync(weight, &a, @sizeOf(@TypeOf(a)));
    var y: [1]f32 = undefined;
    try gpu.matvec(weight, .f32, &.{ 5, 7 }, &y);
    if (y[0] != 31) return error.GpuProbeMismatch;
    try out.print("Selected: {s}, {d} MiB VRAM, {d} XVE/EU; native kernel check OK ({d})\n", .{
        gpu.driver.deviceName(), gpu.driver.vram_total_bytes / (1024 * 1024), gpu.driver.totalEus(), y[0],
    });
}

/// Best-device VRAM in bytes via a lightweight Level Zero enumeration
/// (see ZeDriver.probeBestVramBytes); used for model-variant selection.
pub fn bestVramBytes() !u64 {
    return ze.ZeDriver.probeBestVramBytes();
}

test "SG16 matrix-vector agrees with CPU weights for every checkpoint codec" {
    const alloc = std.testing.allocator;
    var gpu = try Gpu.init(alloc, g.vram_bytes);
    defer gpu.deinit();
    gpu.exact = true;
    var max_diff: f32 = 0;
    var rng = std.Random.DefaultPrng.init(596);
    var x: [256]f32 = undefined;
    for (&x) |*v| v.* = rng.random().float(f32) - 0.5;
    const weight = try gpu.allocDevice(1024);
    for (mat_types) |codec| {
        var bytes: [1024]u8 = @splat(0);
        const count: usize = @intCast(codec.rowBytes(x.len));
        const block = codec.blockBytes();
        const raw = bytes[0..count];
        rng.random().bytes(raw);

        if (codec == .f32) {
            for (0..256) |i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(x[255 - i]), .little);
        } else if (codec == .f16 or codec == .bf16) {
            for (0..256) |i| {
                const f: u32 = @bitCast(x[255 - i]);
                const v: u16 = if (codec == .bf16) @truncate(f >> 16) else @bitCast(@as(f16, @floatCast(x[255 - i])));
                std.mem.writeInt(u16, raw[i * 2 ..][0..2], v, .little);
            }
        } else if (codec == .q4_xe2 or codec == .q8_xe2) {
            const sc_off: usize = if (codec == .q4_xe2) x.len / 2 else x.len;
            for (0..x.len / 32) |bi| raw[sc_off + bi * 2 ..][0..2].* = .{ 0, 0x10 };
        } else {
            var i: usize = 0;
            while (i < raw.len) : (i += block) {
                const d: usize = if (codec == .q6_k) 208 else 0;
                raw[i + d ..][0..2].* = .{ 0, 0x10 };
                if (codec == .q4_k or codec == .q5_k) raw[i + 2 ..][0..2].* = .{ 0, 0x08 };
            }
        }
        try gpu.driver.copySync(weight, raw.ptr, raw.len);
        var got: [1]f32 = undefined;
        var v: [256]f32 = undefined;
        quant.dequantRowScalar(codec, raw, &v);
        try gpu.matvec(weight, codec, &x, &got);
        const want = quant.dotF32Simd(&v, &x);
        const diff = @abs(want - got[0]);
        max_diff = @max(diff, max_diff);
        try std.testing.expectApproxEqAbs(want, got[0], @max(0.00005, @abs(want) * 0.00002));
    }
    std.debug.print("  Xe2 matrix-vector max_diff {e}\n", .{max_diff});
}

test "SG16 gated delta recurrence carries the same state as CPU across a prefill window" {
    const alloc = std.testing.allocator;
    var gpu = try Gpu.init(alloc, g.vram_bytes);
    defer gpu.deinit();
    gpu.exact = true;
    const reference = try alloc.alloc(f32, g.value * g.state_dim);
    defer alloc.free(reference);
    @memset(reference, 0);
    const state = try gpu.allocDevice(reference.len * @sizeOf(f32));
    try gpu.zero(state, reference.len * @sizeOf(f32));
    var qkv: [g.conv_width]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(338);
    const decay: [g.gdn_v_heads]f32 = @splat(0.95);
    const beta: [g.gdn_v_heads]f32 = @splat(0.50);
    var want: [g.value]f32 = undefined;
    var got: [g.value]f32 = undefined;
    for (0..5) |_| {
        for (&qkv) |*v| v.* = (rng.random().float(f32) - 0.5) * 0.1;
        ops.deltaCpu(reference, &qkv, &decay, &beta, &want);
        try gpu.delta(state, &qkv, &decay, &beta, &got);
        for (want, got) |w, v| try std.testing.expectApproxEqAbs(w, v, 2e-7);
    }
}

test "grouped SG16 MoE agrees with weighted shared and routed IQ4_NL outputs" {
    const alloc = std.testing.allocator;
    var gpu = try Gpu.init(alloc, g.vram_bytes);
    defer gpu.deinit();
    gpu.exact = true;
    const gu_rb = 18 * (g.hidden / 32);
    const dn_rb = 18 * (g.feed_forward / 32);
    const matrix_bytes = gu_rb * g.feed_forward;
    const bytes = try alloc.alloc(u8, 3 * matrix_bytes);
    defer alloc.free(bytes);
    var random = std.Random.DefaultPrng.init(0x739e);
    random.random().bytes(bytes);
    for (0..bytes.len / 18) |b| bytes[b * 18 ..][0..2].* = .{ 0, 0x14 };
    const dev = try gpu.allocDevice(bytes.len);
    try gpu.driver.copySync(dev, bytes.ptr, bytes.len);
    const e: Expert = .{
        .gate = .{ .memory = dev, .codec = 20, .stride = gu_rb },
        .up = .{ .memory = dev + matrix_bytes, .codec = 20, .stride = gu_rb },
        .down = .{ .memory = dev + 2 * matrix_bytes, .codec = 20, .stride = dn_rb },
        .scale = 0.125,
    };
    var experts: [g.routed + 1]Expert = @splat(e);
    experts[g.routed].scale = 0.375;
    var x: [g.hidden]f32 = undefined;
    for (&x) |*v| v.* = random.random().float(f32) - 0.5;
    var act: [g.feed_forward]f32 = undefined;
    var w: [g.hidden]f32 = undefined;
    for (&act, 0..) |*a, r| {
        quant.dequantRowScalar(.iq4_nl, bytes[r * gu_rb ..][0..gu_rb], &w);
        const gate = quant.dotF32Simd(&w, &x);
        quant.dequantRowScalar(.iq4_nl, bytes[matrix_bytes + r * gu_rb ..][0..gu_rb], &w);
        a.* = ops.silu(gate) * quant.dotF32Simd(&w, &x);
    }
    var y: [g.hidden]f32 = undefined;
    try gpu.expertBatch(&experts, &x, &y);
    var peak: f32 = 0;
    for (y, 0..) |actual, r| {
        const d = bytes[2 * matrix_bytes + r * dn_rb ..][0..dn_rb];
        quant.dequantRowScalar(.iq4_nl, d, w[0..g.feed_forward]);
        const want = quant.dotF32Simd(w[0..g.feed_forward], &act) * 1.375;
        peak = @max(peak, @abs(actual - want));
        try std.testing.expectApproxEqAbs(want, actual, 0.00005);
    }
    std.debug.print("  Xe2 grouped MoE max_diff {e}\n", .{peak});
}

test "GPU exact-row QSA attention matches the CPU reference" {
    const alloc = std.testing.allocator;
    var gpu = try Gpu.init(alloc, g.vram_bytes);
    defer gpu.deinit();
    const rows = 64;
    const pos = 63;
    var rng = std.Random.DefaultPrng.init(0x9a1);
    const row_bytes = @sizeOf(kvq.Q8Row);
    const kraw = try alloc.alloc(u8, rows * g.kv_heads * row_bytes);
    defer alloc.free(kraw);
    const vraw = try alloc.alloc(u8, rows * g.kv_heads * row_bytes);
    defer alloc.free(vraw);
    var kf: [g.kv_heads][rows][g.head_dim]f32 = undefined;
    var vf: [g.kv_heads][rows][g.head_dim]f32 = undefined;
    for (0..g.kv_heads) |kh| {
        for (0..rows) |r| {
            var tmp: [g.head_dim]f32 = undefined;
            for (&tmp) |*x| x.* = rng.random().float(f32) - 0.5;
            kvq.quantQ8(&tmp, @ptrCast(@alignCast(kraw[(kh * rows + r) * row_bytes ..].ptr)));
            kvq.dequantQ8(@ptrCast(@alignCast(kraw[(kh * rows + r) * row_bytes ..].ptr)), &kf[kh][r]);
            for (&tmp) |*x| x.* = rng.random().float(f32) - 0.5;
            kvq.quantQ8(&tmp, @ptrCast(@alignCast(vraw[(kh * rows + r) * row_bytes ..].ptr)));
            kvq.dequantQ8(@ptrCast(@alignCast(vraw[(kh * rows + r) * row_bytes ..].ptr)), &vf[kh][r]);
        }
    }
    const kbuf = try gpu.allocDevice(kraw.len);
    const vbuf = try gpu.allocDevice(vraw.len);
    try gpu.driver.copySync(kbuf, kraw.ptr, kraw.len);
    try gpu.driver.copySync(vbuf, vraw.ptr, vraw.len);
    var q: [g.q_heads][g.head_dim]f32 = undefined;
    var gate: [g.q_heads][g.head_dim]f32 = undefined;
    for (0..g.q_heads) |h| {
        for (0..g.head_dim) |d| {
            q[h][d] = rng.random().float(f32) - 0.5;
            gate[h][d] = (rng.random().float(f32) - 0.5) * 4;
        }
    }
    const qd = try gpu.allocDevice(@sizeOf(@TypeOf(q)));
    const gd = try gpu.allocDevice(@sizeOf(@TypeOf(gate)));
    const out = try gpu.allocDevice(@sizeOf(@TypeOf(q)));
    try gpu.driver.copySync(qd, &q, @sizeOf(@TypeOf(q)));
    try gpu.driver.copySync(gd, &gate, @sizeOf(@TypeOf(gate)));
    try gpu.qsaExact(kbuf, vbuf, qd, gd, out, pos, rows);
    var got: [g.q_heads][g.head_dim]f32 = undefined;
    try gpu.readDevice(std.mem.bytesAsSlice(f32, std.mem.asBytes(&got)), out);
    var peak: f32 = 0;
    for (0..g.q_heads) |h| {
        const kh = h / g.q_per_kv;
        var scores: [rows]f32 = undefined;
        var m: f32 = -std.math.inf(f32);
        for (0..rows) |r| {
            var dot: f32 = 0;
            for (0..g.head_dim) |d| dot += q[h][d] * kf[kh][r][d];
            scores[r] = dot / 16;
            m = @max(m, scores[r]);
        }
        var want: [g.head_dim]f32 = @splat(0);
        var sum: f32 = 0;
        for (0..rows) |r| {
            const w = @exp(scores[r] - m);
            sum += w;
            for (0..g.head_dim) |d| want[d] += w * vf[kh][r][d];
        }
        for (0..g.head_dim) |d| {
            const y = want[d] / sum / (1 + @exp(-gate[h][d]));
            peak = @max(peak, @abs(y - got[h][d]));
        }
    }
    std.debug.print("  GPU QSA max_diff {e}\n", .{peak});
    try std.testing.expect(peak < 1e-3);
}

test "router_top8_resident_sg16 produces exact top-8 routing and 1:1 expert addresses" {
    const alloc = std.testing.allocator;
    var gpu = try Gpu.init(alloc, g.vram_bytes);
    defer gpu.deinit();

    var logits: [g.experts]f32 = @splat(-10.0);
    const chosen = [_]usize{ 3, 17, 42, 88, 129, 190, 211, 255 };
    for (chosen, 0..) |id, i| logits[id] = 5.0 - @as(f32, @floatFromInt(i)) * 0.25;
    const shared_logit: f32 = 0.75;

    const logits_dev = try gpu.allocDevice(g.experts * @sizeOf(f32));
    const shared_dev = try gpu.allocDevice(@sizeOf(f32));
    const info_dev = try gpu.allocDevice(@sizeOf(LayerMoEInfo));
    const out_exp_dev = try gpu.allocDevice((g.routed + 1) * @sizeOf(Expert));
    const out_pkt_dev = try gpu.allocDevice(@sizeOf(HybridRoutePkt));

    const fake_base: u64 = 0x1000_0000;
    const fake_stride: u32 = 4096;
    const info: LayerMoEInfo = .{
        .cache_base = fake_base,
        .slot_stride = fake_stride,
        .off = .{ 0, 1024, 2048 },
        .codec = .{ 2, 2, 2 },
        .mat_stride = .{ 128, 128, 64 },
        .shared = .{
            .gate = .{ .memory = @ptrFromInt(0x2000_0000), .codec = 2, .stride = 128 },
            .up = .{ .memory = @ptrFromInt(0x2000_1000), .codec = 2, .stride = 128 },
            .down = .{ .memory = @ptrFromInt(0x2000_2000), .codec = 2, .stride = 64 },
            .scale = 0,
        },
    };
    try gpu.driver.copySync(logits_dev, &logits, g.experts * @sizeOf(f32));
    try gpu.driver.copySync(shared_dev, &shared_logit, @sizeOf(f32));
    try gpu.driver.copySync(info_dev, &info, @sizeOf(LayerMoEInfo));

    try gpu.routerTop8Resident(logits_dev, shared_dev, info_dev, out_exp_dev, out_pkt_dev);
    try gpu.driver.syncImm();

    var pkt: HybridRoutePkt = undefined;
    var exps: [g.routed + 1]Expert = undefined;
    try gpu.readBytes(std.mem.asBytes(&pkt), out_pkt_dev);
    try gpu.readBytes(std.mem.sliceAsBytes(&exps), out_exp_dev);

    try std.testing.expectEqual(@as(i32, 0), pkt.n_miss);
    try std.testing.expectEqual(@as(i32, 9), pkt.n_gpu);
    try std.testing.expectApproxEqAbs(ops.sigmoid(shared_logit), exps[0].scale, 1e-6);

    const ref_routes = ops.route(&logits);
    for (0..g.routed) |k| {
        const want_addr = fake_base + @as(u64, ref_routes[k].id) * fake_stride;
        try std.testing.expectEqual(want_addr, @intFromPtr(exps[k + 1].gate.memory));
        try std.testing.expectEqual(want_addr + 1024, @intFromPtr(exps[k + 1].up.memory));
        try std.testing.expectEqual(want_addr + 2048, @intFromPtr(exps[k + 1].down.memory));
        try std.testing.expectApproxEqAbs(ref_routes[k].weight, exps[k + 1].scale, 1e-6);
    }
}

test "GPU vision kernels (LayerNorm, RoPE2D, AttnH72, BiasGelu) match CPU reference" {
    const alloc = std.testing.allocator;
    var gpu = try Gpu.init(alloc, g.vram_bytes);
    defer gpu.deinit();

    const n_patches: usize = 20;
    const v_heads: usize = 16;
    const hdim: usize = 72;
    const v_dim: usize = v_heads * hdim;
    const half_d: usize = hdim / 2;
    const quarter_d: usize = half_d / 2;

    var prng = std.Random.DefaultPrng.init(0x51a7_2026);
    const rng = prng.random();

    const x = try alloc.alloc(f32, n_patches * v_dim);
    defer alloc.free(x);
    const w = try alloc.alloc(f32, v_dim);
    defer alloc.free(w);
    const b = try alloc.alloc(f32, v_dim);
    defer alloc.free(b);
    for (x) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
    for (w) |*v| v.* = 0.5 + rng.float(f32);
    for (b) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;

    const d_x = try gpu.allocDevice(x.len * @sizeOf(f32));
    const d_w = try gpu.allocDevice(w.len * @sizeOf(f32));
    const d_b = try gpu.allocDevice(b.len * @sizeOf(f32));
    const d_out = try gpu.allocDevice(x.len * @sizeOf(f32));
    try gpu.driver.copySync(d_x, x.ptr, x.len * @sizeOf(f32));
    try gpu.driver.copySync(d_w, w.ptr, w.len * @sizeOf(f32));
    try gpu.driver.copySync(d_b, b.ptr, b.len * @sizeOf(f32));

    try gpu.vitLayerNorm(d_x, d_w, d_b, d_out, n_patches, v_dim);
    try gpu.driver.syncImm();

    const got_ln = try alloc.alloc(f32, x.len);
    defer alloc.free(got_ln);
    try gpu.readDevice(got_ln, d_out);

    var max_ln_err: f32 = 0;
    for (0..n_patches) |t| {
        const row = x[t * v_dim ..][0..v_dim];
        var mean: f32 = 0;
        for (row) |v| mean += v;
        mean /= @as(f32, @floatFromInt(v_dim));
        var vs: f32 = 0;
        for (row) |v| {
            const d = v - mean;
            vs += d * d;
        }
        const inv = 1.0 / @sqrt(vs / @as(f32, @floatFromInt(v_dim)) + 1e-6);
        for (0..v_dim) |i| {
            const ref = (row[i] - mean) * inv * w[i] + b[i];
            max_ln_err = @max(max_ln_err, @abs(ref - got_ln[t * v_dim + i]));
        }
    }
    try std.testing.expect(max_ln_err < 1e-4);

    // Test RoPE2D + FlashAttention H72
    const qkv = try alloc.alloc(f32, n_patches * 3 * v_dim);
    defer alloc.free(qkv);
    for (qkv) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;

    var pos_y: [n_patches]u16 = undefined;
    var pos_x: [n_patches]u16 = undefined;
    for (0..n_patches) |t| {
        pos_y[t] = @intCast(t / 5);
        pos_x[t] = @intCast(t % 5);
    }
    var inv_freq: [quarter_d]f32 = undefined;
    for (0..quarter_d) |i| {
        inv_freq[i] = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(half_d)));
    }

    const d_qkv = try gpu.allocDevice(qkv.len * @sizeOf(f32));
    const d_py = try gpu.allocDevice(pos_y.len * @sizeOf(u16));
    const d_px = try gpu.allocDevice(pos_x.len * @sizeOf(u16));
    const d_if = try gpu.allocDevice(inv_freq.len * @sizeOf(f32));
    try gpu.driver.copySync(d_qkv, qkv.ptr, qkv.len * @sizeOf(f32));
    try gpu.driver.copySync(d_py, &pos_y, pos_y.len * @sizeOf(u16));
    try gpu.driver.copySync(d_px, &pos_x, pos_x.len * @sizeOf(u16));
    try gpu.driver.copySync(d_if, &inv_freq, inv_freq.len * @sizeOf(f32));

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hdim)));
    try gpu.vitRope2D(d_qkv, d_py, d_px, d_if, n_patches, v_dim, v_heads, hdim);
    try gpu.vitAttnH72(d_qkv, d_out, n_patches, v_dim, v_heads, scale);
    try gpu.driver.syncImm();

    const got_attn = try alloc.alloc(f32, n_patches * v_dim);
    defer alloc.free(got_attn);
    try gpu.readDevice(got_attn, d_out);

    // CPU reference RoPE2D + Attention
    for (0..n_patches) |t| {
        const fy: f32 = @floatFromInt(pos_y[t]);
        const fx: f32 = @floatFromInt(pos_x[t]);
        for (0..v_heads) |h| {
            for ([_]usize{ 0, v_dim }) |qk_off| {
                const vec = qkv[t * 3 * v_dim + qk_off + h * hdim ..][0..hdim];
                for (0..quarter_d) |i| {
                    const ay = fy * inv_freq[i];
                    const cy = @cos(ay);
                    const sy = @sin(ay);
                    const a0 = vec[i];
                    const b0 = vec[i + half_d];
                    vec[i] = a0 * cy - b0 * sy;
                    vec[i + half_d] = b0 * cy + a0 * sy;

                    const ax = fx * inv_freq[i];
                    const cx = @cos(ax);
                    const sx = @sin(ax);
                    const a1 = vec[quarter_d + i];
                    const b1 = vec[quarter_d + i + half_d];
                    vec[quarter_d + i] = a1 * cx - b1 * sx;
                    vec[quarter_d + i + half_d] = b1 * cx + a1 * sx;
                }
            }
        }
    }
    var max_attn_err: f32 = 0;
    var scores: [n_patches]f32 = undefined;
    for (0..v_heads) |h| {
        for (0..n_patches) |tq| {
            const q = qkv[tq * 3 * v_dim + h * hdim ..][0..hdim];
            var mx: f32 = -std.math.inf(f32);
            for (0..n_patches) |tk| {
                const k = qkv[tk * 3 * v_dim + v_dim + h * hdim ..][0..hdim];
                var s: f32 = 0;
                for (q, k) |qv, kv| s += qv * kv;
                s *= scale;
                scores[tk] = s;
                mx = @max(mx, s);
            }
            var sum: f32 = 0;
            for (0..n_patches) |tk| {
                scores[tk] = @exp(scores[tk] - mx);
                sum += scores[tk];
            }
            const inv_s = 1.0 / sum;
            var ref_out: [hdim]f32 = @splat(0);
            for (0..n_patches) |tk| {
                const sw = scores[tk] * inv_s;
                const v = qkv[tk * 3 * v_dim + 2 * v_dim + h * hdim ..][0..hdim];
                for (&ref_out, v) |*ro, vv| ro.* += sw * vv;
            }
            const got_h = got_attn[tq * v_dim + h * hdim ..][0..hdim];
            for (ref_out, got_h) |rv, gv| max_attn_err = @max(max_attn_err, @abs(rv - gv));
        }
    }
    try std.testing.expect(max_attn_err < 1e-4);

    // Test Bias + GELU
    try gpu.vitBiasGelu(d_out, d_b, n_patches, v_dim);
    try gpu.driver.syncImm();
    const got_gelu = try alloc.alloc(f32, n_patches * v_dim);
    defer alloc.free(got_gelu);
    try gpu.readDevice(got_gelu, d_out);
    var max_gelu_err: f32 = 0;
    for (0..n_patches) |t| {
        for (0..v_dim) |i| {
            const v = got_attn[t * v_dim + i] + b[i];
            const c = 0.7978845608028654 * (v + 0.044715 * v * v * v);
            const ref = 0.5 * v * (1.0 + std.math.tanh(c));
            max_gelu_err = @max(max_gelu_err, @abs(ref - got_gelu[t * v_dim + i]));
        }
    }
    try std.testing.expect(max_gelu_err < 1e-4);
}

test "GPU SealKV (K4V2/K2V2/K4V4) seals past boundary and matches FP32 attention" {
    const alloc = std.testing.allocator;
    var gpu = try Gpu.init(alloc, g.vram_bytes);
    defer gpu.deinit();

    const N: usize = 512; // 128 sink + 128 sealed CPTC (8 blocks) + 256 ring
    var rng = std.Random.DefaultPrng.init(0x5EA1_2026);
    const rnd = rng.random();

    const qg_all = try alloc.alloc(f32, N * g.q_heads * 2 * g.head_dim);
    defer alloc.free(qg_all);
    const k_all = try alloc.alloc(f32, N * g.kv_heads * g.head_dim);
    defer alloc.free(k_all);
    const v_all = try alloc.alloc(f32, N * g.kv_heads * g.head_dim);
    defer alloc.free(v_all);
    var q_norm: [g.head_dim]f32 = undefined;
    var k_norm: [g.head_dim]f32 = undefined;
    for (0..g.head_dim) |d| {
        q_norm[d] = 0.8 + 0.4 * rnd.float(f32);
        k_norm[d] = 0.8 + 0.4 * rnd.float(f32);
    }

    // Channel bias shared across tokens (exercises BMS)
    var k_bias: [g.kv_heads][g.head_dim]f32 = undefined;
    var v_bias: [g.kv_heads][g.head_dim]f32 = undefined;
    for (0..g.kv_heads) |kh| {
        for (0..g.head_dim) |d| {
            k_bias[kh][d] = rnd.floatNorm(f32) * 1.5;
            v_bias[kh][d] = rnd.floatNorm(f32) * 0.8;
        }
    }
    for (0..N) |t| {
        for (0..g.q_heads * 2 * g.head_dim) |i| qg_all[t * g.q_heads * 2 * g.head_dim + i] = rnd.floatNorm(f32) * 0.5;
        for (0..g.kv_heads) |kh| {
            for (0..g.head_dim) |d| {
                k_all[(t * g.kv_heads + kh) * g.head_dim + d] = k_bias[kh][d] + rnd.floatNorm(f32) * 0.6;
                v_all[(t * g.kv_heads + kh) * g.head_dim + d] = v_bias[kh][d] + rnd.floatNorm(f32) * 0.4;
            }
        }
    }

    // Exact FP32 reference for the final token pos = N - 1
    var k_ref = try alloc.alloc([g.kv_heads][g.head_dim]f32, N);
    defer alloc.free(k_ref);
    var v_ref = try alloc.alloc([g.kv_heads][g.head_dim]f32, N);
    defer alloc.free(v_ref);
    for (0..N) |t| {
        for (0..g.kv_heads) |kh| {
            @memcpy(&k_ref[t][kh], k_all[(t * g.kv_heads + kh) * g.head_dim ..][0..g.head_dim]);
            ops.rmsInPlace(&k_ref[t][kh], &k_norm);
            ops.rope(&k_ref[t][kh], t);
            @memcpy(&v_ref[t][kh], v_all[(t * g.kv_heads + kh) * g.head_dim ..][0..g.head_dim]);
        }
    }
    var ref_last: [g.q_heads][g.head_dim]f32 = undefined;
    for (0..g.q_heads) |h| {
        const kh = h / g.q_per_kv;
        var qh: [g.head_dim]f32 = undefined;
        const base = ((N - 1) * g.q_heads + h) * 2 * g.head_dim;
        ops.rms(qg_all[base..][0..g.head_dim], &q_norm, &qh);
        ops.rope(&qh, N - 1);
        const gh = qg_all[base + g.head_dim ..][0..g.head_dim];
        var scores: [N]f32 = undefined;
        var mx: f32 = -std.math.inf(f32);
        for (0..N) |r| {
            var dot: f32 = 0;
            for (0..g.head_dim) |d| dot += qh[d] * k_ref[r][kh][d];
            scores[r] = dot / 16.0;
            mx = @max(mx, scores[r]);
        }
        var acc: [g.head_dim]f32 = @splat(0);
        var sm: f32 = 0;
        for (0..N) |r| {
            const w = @exp(scores[r] - mx);
            sm += w;
            for (0..g.head_dim) |d| acc[d] += w * v_ref[r][kh][d];
        }
        for (0..g.head_dim) |d| ref_last[h][d] = (acc[d] / sm) / (1.0 + @exp(-gh[d]));
    }

    const qn_dev = try gpu.allocDevice(g.head_dim * @sizeOf(f32));
    const kn_dev = try gpu.allocDevice(g.head_dim * @sizeOf(f32));
    try gpu.driver.copySync(qn_dev, &q_norm, g.head_dim * @sizeOf(f32));
    try gpu.driver.copySync(kn_dev, &k_norm, g.head_dim * @sizeOf(f32));

    const qg_dev = try gpu.allocDevice(N * g.q_heads * 2 * g.head_dim * @sizeOf(f32));
    const k_dev = try gpu.allocDevice(N * g.kv_heads * g.head_dim * @sizeOf(f32));
    const v_dev = try gpu.allocDevice(N * g.kv_heads * g.head_dim * @sizeOf(f32));
    try gpu.driver.copySync(qg_dev, qg_all.ptr, qg_all.len * @sizeOf(f32));
    try gpu.driver.copySync(k_dev, k_all.ptr, k_all.len * @sizeOf(f32));
    try gpu.driver.copySync(v_dev, v_all.ptr, v_all.len * @sizeOf(f32));

    const q_out_dev = try gpu.allocDevice(N * g.q_heads * g.head_dim * @sizeOf(f32));
    const gate_out_dev = try gpu.allocDevice(N * g.q_heads * g.head_dim * @sizeOf(f32));
    const stage_k_dev = try gpu.allocDevice(N * g.kv_heads * g.head_dim * @sizeOf(f16));
    const stage_v_dev = try gpu.allocDevice(N * g.kv_heads * g.head_dim * @sizeOf(f16));
    const attn_out_dev = try gpu.allocDevice(N * g.q_heads * g.head_dim * @sizeOf(f32));

    for ([_]sealkv.Mode{ .k4v4, .k4v2, .k2v2 }) |mode| {
        const lay = sealkv.LayerLayout.init(mode, N);
        const kv: sealkv.LayerDev = .{
            .sink_k = try gpu.allocDevice(lay.sinkBytes()),
            .sink_v = try gpu.allocDevice(lay.sinkBytes()),
            .ring_k = try gpu.allocDevice(lay.ringBytes()),
            .ring_v = try gpu.allocDevice(lay.ringBytes()),
            .k_codes = try gpu.allocDevice(lay.kCodesBytes()),
            .v_codes = try gpu.allocDevice(lay.vCodesBytes()),
            .k_scales = try gpu.allocDevice(lay.scalesBytes()),
            .v_scales = try gpu.allocDevice(lay.scalesBytes()),
            .k_mean_u = try gpu.allocDevice(lay.meanUBytes()),
            .v_mean_u = try gpu.allocDevice(lay.meanUBytes()),
            .k_mean_s = try gpu.allocDevice(lay.meanSBytes()),
            .v_mean_s = try gpu.allocDevice(lay.meanSBytes()),
        };

        // Prefill in two chunks: [0..448) (seals 4 blocks = 64 rows), then [448..512) (seals 4 more blocks = 128 sealed rows!)
        const split: usize = 448;
        const m0 = sealkv.sealedEnd(0);
        const m1 = sealkv.sealedEnd(split);
        try gpu.sealkvPrepStageBatched(qg_dev, k_dev, v_dev, qn_dev, kn_dev, q_out_dev, gate_out_dev, stage_k_dev, stage_v_dev, 0, split);
        try gpu.sealkvCausalPrefill(kv, lay, stage_k_dev, stage_v_dev, q_out_dev, gate_out_dev, attn_out_dev, 0, m0, split);
        try gpu.sealkvSealRange(kv, lay, stage_k_dev, stage_v_dev, m0, m1, 0, split);
        try gpu.sealkvCopyStageToDense(stage_k_dev, stage_v_dev, kv, 0, split, split, m1);

        const rem = N - split;
        const m2 = sealkv.sealedEnd(N);
        const qg_off = split * g.q_heads * 2 * g.head_dim * @sizeOf(f32);
        const kv_off = split * g.kv_heads * g.head_dim * @sizeOf(f32);
        try gpu.sealkvPrepStageBatched(qg_dev + qg_off, k_dev + kv_off, v_dev + kv_off, qn_dev, kn_dev, q_out_dev, gate_out_dev, stage_k_dev, stage_v_dev, split, rem);
        try gpu.sealkvCausalPrefill(kv, lay, stage_k_dev, stage_v_dev, q_out_dev, gate_out_dev, attn_out_dev, split, m1, rem);
        try gpu.sealkvSealRange(kv, lay, stage_k_dev, stage_v_dev, m1, m2, split, rem);
        try gpu.sealkvCopyStageToDense(stage_k_dev, stage_v_dev, kv, split, rem, rem, m2);

        // Read prefill output for final token (rem - 1)
        var got_pf: [g.q_heads][g.head_dim]f32 = undefined;
        const last_pf_off = (rem - 1) * g.q_heads * g.head_dim * @sizeOf(f32);
        try gpu.readDevice(std.mem.bytesAsSlice(f32, std.mem.asBytes(&got_pf)), attn_out_dev + last_pf_off);

        // Now run single-token sealkvDecode for the exact same final token pos = N - 1!
        const last_q_off = (rem - 1) * g.q_heads * g.head_dim * @sizeOf(f32);
        try gpu.sealkvDecode(kv, lay, q_out_dev + last_q_off, gate_out_dev + last_q_off, attn_out_dev, N - 1);
        var got_dec: [g.q_heads][g.head_dim]f32 = undefined;
        try gpu.readDevice(std.mem.bytesAsSlice(f32, std.mem.asBytes(&got_dec)), attn_out_dev);

        // Also verify sealkvVerifySplitK on a speculative 4-token block at pos0 = N (spanning sink + sealed + ring + stage!)
        const verify_t: usize = 4;
        const verify_pos0: usize = N - verify_t;
        const verify_m = sealkv.sealedEnd(verify_pos0);
        // Re-populate kv cleanly up to verify_pos0 = 508, then compare sealkvCausalPrefill vs sealkvVerifySplitK on [508..512)!
        const v_m0 = sealkv.sealedEnd(0);
        const v_m1 = sealkv.sealedEnd(split);
        try gpu.sealkvPrepStageBatched(qg_dev, k_dev, v_dev, qn_dev, kn_dev, q_out_dev, gate_out_dev, stage_k_dev, stage_v_dev, 0, split);
        try gpu.sealkvSealRange(kv, lay, stage_k_dev, stage_v_dev, v_m0, v_m1, 0, split);
        try gpu.sealkvCopyStageToDense(stage_k_dev, stage_v_dev, kv, 0, split, split, v_m1);
        const mid_rem = verify_pos0 - split;
        try gpu.sealkvPrepStageBatched(qg_dev + qg_off, k_dev + kv_off, v_dev + kv_off, qn_dev, kn_dev, q_out_dev, gate_out_dev, stage_k_dev, stage_v_dev, split, mid_rem);
        try gpu.sealkvSealRange(kv, lay, stage_k_dev, stage_v_dev, v_m1, verify_m, split, mid_rem);
        try gpu.sealkvCopyStageToDense(stage_k_dev, stage_v_dev, kv, split, mid_rem, mid_rem, verify_m);

        const v_qg_off = verify_pos0 * g.q_heads * 2 * g.head_dim * @sizeOf(f32);
        const v_kv_off = verify_pos0 * g.kv_heads * g.head_dim * @sizeOf(f32);
        try gpu.sealkvPrepStageBatched(qg_dev + v_qg_off, k_dev + v_kv_off, v_dev + v_kv_off, qn_dev, kn_dev, q_out_dev, gate_out_dev, stage_k_dev, stage_v_dev, verify_pos0, verify_t);
        try gpu.sealkvCausalPrefill(kv, lay, stage_k_dev, stage_v_dev, q_out_dev, gate_out_dev, attn_out_dev, verify_pos0, verify_m, verify_t);
        var got_v_pf: [verify_t][g.q_heads][g.head_dim]f32 = undefined;
        try gpu.readDevice(std.mem.bytesAsSlice(f32, std.mem.asBytes(&got_v_pf)), attn_out_dev);
        const v_act_dev = try gpu.allocDevice(verify_t * (g.q_heads * g.head_dim / 32) * 40);
        try gpu.sealkvVerifySplitK(kv, lay, stage_k_dev, stage_v_dev, q_out_dev, gate_out_dev, attn_out_dev, v_act_dev, verify_pos0, verify_m, verify_t);
        var got_v_sk: [verify_t][g.q_heads][g.head_dim]f32 = undefined;
        try gpu.readDevice(std.mem.bytesAsSlice(f32, std.mem.asBytes(&got_v_sk)), attn_out_dev);

        var dot_v: f64 = 0;
        var n_vp: f64 = 0;
        var n_vs: f64 = 0;
        var max_v_diff: f32 = 0;
        for (0..verify_t) |ti| {
            for (0..g.q_heads) |h| {
                for (0..g.head_dim) |d| {
                    const a = @as(f64, got_v_pf[ti][h][d]);
                    const b_val = @as(f64, got_v_sk[ti][h][d]);
                    dot_v += a * b_val;
                    n_vp += a * a;
                    n_vs += b_val * b_val;
                    max_v_diff = @max(max_v_diff, @abs(got_v_pf[ti][h][d] - got_v_sk[ti][h][d]));
                }
            }
        }
        const cos_v_sk = dot_v / (@sqrt(n_vp) * @sqrt(n_vs));

        var dot_ref: f64 = 0;
        var n_ref: f64 = 0;
        var n_dec: f64 = 0;
        var dot_pf: f64 = 0;
        var n_pf: f64 = 0;
        for (0..g.q_heads) |h| {
            for (0..g.head_dim) |d| {
                const r = @as(f64, ref_last[h][d]);
                const dc = @as(f64, got_dec[h][d]);
                const pf = @as(f64, got_pf[h][d]);
                dot_ref += r * dc;
                n_ref += r * r;
                n_dec += dc * dc;
                dot_pf += pf * dc;
                n_pf += pf * pf;
            }
        }
        const cos_ref = dot_ref / (@sqrt(n_ref) * @sqrt(n_dec));
        const cos_pf_dec = dot_pf / (@sqrt(n_pf) * @sqrt(n_dec));
        std.debug.print("  GPU {s} (N={d}, sealed={d}): cos_vs_fp32={d:.6} | cos_pf_vs_dec={d:.6} | cos_vsplitk={d:.6} (max_diff={e:.2})\n", .{
            mode.name(), N, m2 - sealkv.sink_rows, cos_ref, cos_pf_dec, cos_v_sk, max_v_diff,
        });
        const min_cos: f64 = if (mode == .k2v2) 0.992 else 0.997;
        try std.testing.expect(cos_ref > min_cos);
        try std.testing.expect(cos_pf_dec > 0.995);
        try std.testing.expect(cos_v_sk > 0.9999);
    }
}
