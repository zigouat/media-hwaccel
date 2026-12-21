const std = @import("std");
const vk = @import("vulkan");
const vulkan_video = @import("media_hwaccel").vulkan;
const h264 = @import("media").codecs.h264;

const FrameDumper = @import("common/frame_dumper.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;

    var device: vulkan_video.Device = undefined;
    try device.create(.{ .codecs = .{ .h264_decode = true } });
    defer device.destroy();

    var file = try std.Io.Dir.cwd().openFile(io, "file.h264", .{ .mode = .read_only });
    defer file.close(io);

    var buffer: [4096]u8 = undefined;
    var reader = file.reader(io, &buffer);
    var h264_reader = try h264.Reader.init(init.gpa, &reader.interface);
    defer h264_reader.deinit();

    var decoder = try vulkan_video.h264.Decoder.init(init.gpa, &device);
    defer decoder.deinit();

    var dumper: FrameDumper = undefined;
    try dumper.init(io, &device, "frames");
    defer dumper.deinit(io);

    var au_buffer = try init.gpa.alloc(u8, 1024 * 1024);
    defer init.gpa.free(au_buffer);

    var pts: i64 = 0;
    outer: while (true) : (pts += 1) {
        const au = blk: {
            while (true) break :blk h264_reader.next(au_buffer) catch |err| switch (err) {
                error.BufferTooSmall => {
                    au_buffer = try init.gpa.realloc(au_buffer, au_buffer.len * 2);
                    continue;
                },
                else => return err,
            } orelse break :outer;
        };

        var it = try decoder.decode(au, pts);
        while (try it.next()) |frame| {
            try dumper.dump(io, frame);
            frame.release();
        }
    }

    var it = decoder.flush();
    while (try it.next()) |frame| {
        try dumper.dump(io, frame);
        frame.release();
    }
}

fn findGpu(allocator: std.mem.Allocator, instance: vk.InstanceProxy) !vk.PhysicalDevice {
    var count: u32 = 0;

    _ = try instance.enumeratePhysicalDevices(&count, null);
    const pdevs = try allocator.alloc(vk.PhysicalDevice, count);
    defer allocator.free(pdevs);

    if (try instance.enumeratePhysicalDevices(&count, pdevs.ptr) != .success) {
        return error.EnumeratePhysicalDevicesFailed;
    }

    for (pdevs) |pdev| {
        const props = instance.getPhysicalDeviceProperties(pdev);
        if (props.device_type == .discrete_gpu or props.device_type == .integrated_gpu) return pdev;
    }

    return error.NoDiscreteGpu;
}
