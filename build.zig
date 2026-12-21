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

    const vulkan_mod = b.addModule("vulkan", .{
        .root_source_file = b.path("src/vulkan/vulkan.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "vulkan", .module = vk.module("vulkan-zig") },
            .{ .name = "media", .module = media.module("media") },
        },
    });

    const mod = b.addModule("media_hwaccel", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "vulkan", .module = vulkan_mod },
        },
    });

    {
        const mod_tests = b.addTest(.{ .root_module = mod });
        const run_mod_tests = b.addRunArtifact(mod_tests);

        const vulkan_tests = b.addTest(.{ .root_module = vulkan_mod });
        const run_vulkan_tests = b.addRunArtifact(vulkan_tests);

        const test_step = b.step("test", "Run tests");
        test_step.dependOn(&run_mod_tests.step);
        test_step.dependOn(&run_vulkan_tests.step);
    }

    {
        const examples = [_]struct { name: []const u8, file: []const u8, description: []const u8 }{
            .{
                .name = "vulkan_h264_decode",
                .file = "examples/vulkan/h264_decode.zig",
                .description = "Decode an H.264 file with Vulkan Video and dump the frames",
            },
        };

        for (examples) |ex| {
            const example_exe = b.addExecutable(.{
                .name = ex.name,
                .root_module = b.createModule(.{
                    .root_source_file = b.path(ex.file),
                    .target = target,
                    .optimize = optimize,
                    .imports = &.{
                        .{ .name = "vulkan", .module = vk.module("vulkan-zig") },
                        .{ .name = "media_hwaccel", .module = mod },
                        .{ .name = "media", .module = media.module("media") },
                    },
                    .link_libc = target.result.os.tag == .linux,
                }),
            });

            b.installArtifact(example_exe);

            const ex_run_cmd = b.addRunArtifact(example_exe);
            ex_run_cmd.addPassthruArgs();

            const ex_run_step = b.step(ex.name, ex.description);
            ex_run_step.dependOn(&ex_run_cmd.step);
        }
    }
}
