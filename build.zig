const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const vk_headers = b.dependency("vulkan_headers", .{ .target = target, .optimize = optimize });
    const vk = b.dependency("vulkan", .{
        .registry = vk_headers.path("registry/vk.xml"),
        .video = vk_headers.path("registry/video.xml"),
    });
    const media = b.dependency("media", .{ .target = target, .optimize = optimize });

    const mod = b.addModule("media_hwaccel", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "vulkan", .module = vk.module("vulkan-zig") },
            .{ .name = "media", .module = media.module("media") },
        },
    });

    const exe = b.addExecutable(.{
        .name = "media_hwaccel",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "media_hwaccel", .module = mod },
            },
        }),
    });

    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");

    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const mod_tests = b.addTest(.{ .root_module = mod });
    const run_mod_tests = b.addRunArtifact(mod_tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
}
