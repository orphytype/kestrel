const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{ .default_target = .{
        .cpu_arch = .x86_64,
        .cpu_model = .baseline,
        .cpu_features_add = std.Target.x86.featureSet(&.{ .avx2, .fma, .f16c }),
    } });
    const optimize = b.standardOptimizeOption(.{});
    const ocloc = b.option([]const u8, "ocloc", "Path to Intel ocloc") orelse "ocloc";
    const gpu_arch = b.option([]const u8, "arch", "Intel Arc target (bmg_g21, bmg_g31, acm_g10)") orelse "bmg_g21";
    const ocloc_device = if (std.mem.eql(u8, gpu_arch, "bmg_g31") or std.mem.eql(u8, gpu_arch, "bmg-g31")) "20.2.0" else gpu_arch;
    const is_acm = std.mem.startsWith(u8, gpu_arch, "acm") or std.mem.startsWith(u8, gpu_arch, "dg2");
    // On Alchemist (acm_g10), keep dp4a.cl at 128-GRF (8 threads/EU = 2x occupancy for memory-bound decode GEMV/MoE)
    // and compile only the handful of high-register XMX/SealKV kernels in acm_grf256.cl with 256-GRF (0 register spills).
    const dp4a_opts = if (is_acm)
        "-cl-std=CL3.0 -cl-mad-enable -Ikernels -DKESTREL_ARCH_ACM=1"
    else
        "-cl-std=CL3.0 -cl-mad-enable -Ikernels";

    const compile = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
    compile.addFileArg(b.path("kernels/q4_lite.cl"));
    compile.addArgs(&.{ "-device", ocloc_device, "-out_dir" });
    const binary = compile.addOutputDirectoryArg("q4_lite_out");
    compile.addArgs(&.{ "-output", "q4_lite", "-output_no_suffix", "-options", "-cl-std=CL3.0 -cl-mad-enable" });
    const compile_dp4a = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
    compile_dp4a.addFileArg(b.path("kernels/dp4a.cl"));
    const dp4a_includes = [_][]const u8{
        "kernels/common.cl",
        "kernels/decode_ops.cl",
        "kernels/prefill_ops.cl",
        "kernels/xmx_q4.cl",
        "kernels/qsa_flash.cl",
        "kernels/xmx_dense_moe.cl",
        "kernels/hybrid_route.cl",
        "kernels/dflash.cl",
        "kernels/decode_fused.cl",
        "kernels/vision.cl",
        "kernels/sealkv.cl",
    };
    for (dp4a_includes) |inc| compile_dp4a.addFileInput(b.path(inc));
    compile_dp4a.addArgs(&.{ "-device", ocloc_device, "-out_dir" });
    const dp4a_binary = compile_dp4a.addOutputDirectoryArg("dp4a_out");
    compile_dp4a.addArgs(&.{ "-output", "dp4a", "-output_no_suffix", "-options", dp4a_opts });

    const grf256_bin_path: std.Build.LazyPath = blk: {
        const compile_256 = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
        if (is_acm) {
            compile_256.addFileArg(b.path("kernels/acm_grf256.cl"));
            const grf256_includes = [_][]const u8{
                "kernels/common.cl",
                "kernels/sealkv.cl",
                "kernels/xmx_q4.cl",
            };
            for (grf256_includes) |inc| compile_256.addFileInput(b.path(inc));
            compile_256.addArgs(&.{ "-device", ocloc_device, "-out_dir" });
            const out_256 = compile_256.addOutputDirectoryArg("acm_grf256_out");
            compile_256.addArgs(&.{
                "-output", "acm_grf256", "-output_no_suffix", "-options",
                "-cl-std=CL3.0 -cl-mad-enable -Ikernels -DKESTREL_ARCH_ACM=1 -cl-intel-256-GRF-per-thread",
            });
            break :blk out_256.path(b, "acm_grf256.bin");
        } else {
            compile_256.addFileArg(b.path("kernels/xe2_grf256.cl"));
            const xe2_includes = [_][]const u8{
                "kernels/common.cl",
                "kernels/sealkv.cl",
            };
            for (xe2_includes) |inc| compile_256.addFileInput(b.path(inc));
            compile_256.addArgs(&.{ "-device", ocloc_device, "-out_dir" });
            const out_256 = compile_256.addOutputDirectoryArg("xe2_grf256_out");
            compile_256.addArgs(&.{
                "-output", "xe2_grf256", "-output_no_suffix", "-options",
                "-cl-std=CL3.0 -cl-mad-enable -Ikernels -cl-intel-256-GRF-per-thread",
            });
            break :blk out_256.path(b, "xe2_grf256.bin");
        }
    };

    const build_opts = b.addOptions();
    build_opts.addOption([]const u8, "gpu_arch", gpu_arch);
    build_opts.addOption(bool, "is_acm", is_acm);

    const mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addOptions("build_options", build_opts);
    mod.addAnonymousImport("iq_grids_hex", .{ .root_source_file = b.path("assets/iq_grids.hex") });
    mod.addAnonymousImport("q4_lite_bin", .{ .root_source_file = binary.path(b, "q4_lite.bin") });
    mod.addAnonymousImport("dp4a_bin", .{ .root_source_file = dp4a_binary.path(b, "dp4a.bin") });
    mod.addAnonymousImport("acm_grf256_bin", .{ .root_source_file = grf256_bin_path });

    const exe = b.addExecutable(.{ .name = "kestrel", .root_module = mod });
    exe.stack_size = 24 * 1024 * 1024;
    b.installArtifact(exe);
    const test_exe = b.addTest(.{ .root_module = mod });
    test_exe.stack_size = 24 * 1024 * 1024;
    const test_cmd = b.addRunArtifact(test_exe);
    b.step("test", "Run CPU and Intel Arc parity tests").dependOn(&test_cmd.step);
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    b.step("run", "Run kestrel").dependOn(&run.step);
}
