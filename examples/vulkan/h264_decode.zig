const std = @import("std");
const vulkan_video = @import("media_hwaccel").vulkan;
const h264 = @import("media").codecs.h264;

const FrameDumper = @import("common/frame_dumper.zig");

const RunCommand = struct {
    input_file: []const u8 = "",
    output_dir: []const u8 = "output",
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;

    var args_it = try init.minimal.args.iterateAllocator(init.gpa);
    defer args_it.deinit();

    const program_name = args_it.next() orelse return error.InvalidArguments;
    const run_cmd = parseArgs(&args_it) catch {
        std.debug.print("Usage: {s} run --input-file <file.h264> [--output-dir <dir> (default: output)]\n", .{program_name});
        return error.InvalidArguments;
    };

    var device: vulkan_video.Device = undefined;
    try device.create(.{ .codecs = .{ .h264_decode = true } });
    defer device.destroy();

    var file = try std.Io.Dir.cwd().openFile(io, run_cmd.input_file, .{ .mode = .read_only });
    defer file.close(io);

    var buffer: [4096]u8 = undefined;
    var reader = file.reader(io, &buffer);
    var h264_reader = try h264.Reader.init(init.gpa, &reader.interface);
    defer h264_reader.deinit();

    var decoder = try vulkan_video.h264.Decoder.init(init.gpa, .{
        .device = &device,
        .frame_usage = .{ .transfer_src = true },
    });
    defer decoder.deinit();

    var dumper: FrameDumper = undefined;
    try dumper.init(io, &device, run_cmd.output_dir);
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
        while (try it.next()) |next_frame| {
            var frame = next_frame;
            defer frame.unref();
            try dumper.dump(io, &frame);
        }
    }

    var it = decoder.flush();
    while (try it.next()) |next_frame| {
        var frame = next_frame;
        defer frame.unref();
        try dumper.dump(io, &frame);
    }
}

fn parseArgs(args_it: *std.process.Args.Iterator) !RunCommand {
    const cmd = args_it.next() orelse return error.InvalidArguments;
    if (!std.mem.eql(u8, cmd, "run")) return error.InvalidArguments;

    var run_cmd: RunCommand = .{};

    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--output-dir")) {
            const dir_arg = args_it.next() orelse return error.InvalidArguments;
            run_cmd.output_dir = dir_arg;
        } else if (std.mem.eql(u8, arg, "--input-file") or std.mem.eql(u8, arg, "-i")) {
            const file_arg = args_it.next() orelse return error.InvalidArguments;
            run_cmd.input_file = file_arg;
        } else return error.InvalidArguments;
    }

    if (run_cmd.input_file.len == 0) return error.InvalidArguments;
    return run_cmd;
}
