const std = @import("std");
const vk = @import("vulkan");
const media_hwaccel = @import("media_hwaccel");

const FrameDumper = @This();
const Io = std.Io;
const utils = media_hwaccel.vulkan.utils;
const Device = media_hwaccel.vulkan.Device;
const Frame = media_hwaccel.vulkan.Frame;

device: *const Device,
dir: ?Io.Dir,
counter: u32,
pool: vk.CommandPool,
cmd: vk.CommandBuffer,
fence: vk.Fence,
buffer: vk.Buffer,
memory: vk.DeviceMemory,
mapped: [*]const u8,
capacity: u64,

pub fn init(frame_dumper: *FrameDumper, io: Io, device: *const Device, path: ?[]const u8) !void {
    const vdev = device.dev_proxy;
    frame_dumper.device = device;
    frame_dumper.buffer = .null;
    frame_dumper.memory = .null;
    frame_dumper.capacity = 0;

    frame_dumper.counter = 0;
    frame_dumper.dir = if (path) |p| try Io.Dir.cwd().createDirPathOpen(io, p, .{}) else null;
    errdefer if (frame_dumper.dir) |dir| dir.close(io);

    frame_dumper.pool = try vdev.createCommandPool(&.{
        .queue_family_index = device.transfer_queue_family,
        .flags = .{ .reset_command_buffer = true },
    }, null);
    errdefer vdev.destroyCommandPool(frame_dumper.pool, null);

    var cmds: [1]vk.CommandBuffer = undefined;
    try vdev.allocateCommandBuffers(&.{ .command_pool = frame_dumper.pool, .level = .primary, .command_buffer_count = 1 }, &cmds);
    frame_dumper.cmd = cmds[0];
    frame_dumper.fence = try vdev.createFence(&.{}, null);
}

pub fn deinit(frame_dumper: *FrameDumper, io: Io) void {
    const vdev = frame_dumper.device.dev_proxy;
    frame_dumper.releaseBuffer();
    vdev.destroyFence(frame_dumper.fence, null);
    vdev.destroyCommandPool(frame_dumper.pool, null);
    if (frame_dumper.dir) |dir| dir.close(io);
}

pub fn dump(frame_dumper: *FrameDumper, io: Io, frame: *Frame) !void {
    const dir = frame_dumper.dir orelse return error.NoOutputDirectory;
    const data = try frame_dumper.readback(frame);

    var name_buf: [32]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_buf, "frame_{d:0>6}.nv12", .{frame_dumper.counter});
    try dir.writeFile(io, .{ .sub_path = name, .data = data });
    frame_dumper.counter += 1;
}

pub fn readback(frame_dumper: *FrameDumper, frame: *Frame) ![]const u8 {
    const vdev = frame_dumper.device.dev_proxy;

    const visible_rect = frame.visible_rect;
    const w = visible_rect.extent.width;
    const h = visible_rect.extent.height;
    const format_desc = frame.format.descriptor();
    const uv_rect = utils.chromaRect(format_desc, visible_rect);
    const luma_size: u64 = w * h * format_desc.bytesPerSample();
    const u_size: u64 = uv_rect.extent.width * uv_rect.extent.height * format_desc.bytesPerSample();
    const size = frame.getSize();
    const regions = [3]vk.BufferImageCopy2{
        planeRegion(.{ .plane_0 = true }, 0, visible_rect),
        planeRegion(.{ .plane_1 = true }, luma_size, uv_rect),
        planeRegion(.{ .plane_2 = true }, luma_size + u_size, uv_rect),
    };
    try frame_dumper.ensureCapacity(size);

    const cmd = frame_dumper.cmd;
    try vdev.beginCommandBuffer(cmd, &.{ .flags = .{ .one_time_submit = true } });

    vdev.cmdPipelineBarrier2(cmd, &.{
        .image_memory_barrier_count = 1,
        .p_image_memory_barriers = &.{.{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{},
            .dst_stage_mask = .{ .copy = true },
            .dst_access_mask = .{ .transfer_read = true },
            .old_layout = frame.layout,
            .new_layout = .transfer_src_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = frame.image,
            .subresource_range = .{ .aspect_mask = .{ .color = true }, .base_mip_level = 0, .level_count = 1, .base_array_layer = 0, .layer_count = 1 },
        }},
    });

    vdev.cmdCopyImageToBuffer2(cmd, &.{
        .src_image = frame.image,
        .src_image_layout = .transfer_src_optimal,
        .dst_buffer = frame_dumper.buffer,
        .region_count = format_desc.planeCount(),
        .p_regions = &regions,
    });

    vdev.cmdPipelineBarrier2(cmd, &.{
        .buffer_memory_barrier_count = 1,
        .p_buffer_memory_barriers = &.{.{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{ .transfer_write = true },
            .dst_stage_mask = .{ .host = true },
            .dst_access_mask = .{ .host_read = true },
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .buffer = frame_dumper.buffer,
            .offset = 0,
            .size = vk.WHOLE_SIZE,
        }},
    });

    try vdev.endCommandBuffer(cmd);

    try vdev.queueSubmit2(frame_dumper.device.transfer_queue, &.{.{
        .wait_semaphore_info_count = 1,
        .p_wait_semaphore_infos = &.{frame.semaphoreWaitInfo(.{ .copy = true })},
        .command_buffer_info_count = 1,
        .p_command_buffer_infos = &.{.{ .command_buffer = cmd, .device_mask = 0 }},
        .signal_semaphore_info_count = 1,
        .p_signal_semaphore_infos = &.{frame.semaphoreSignalInfo(.{ .copy = true })},
    }}, frame_dumper.fence);
    frame.markSubmitted(.transfer_src_optimal);

    _ = try vdev.waitForFences(&.{frame_dumper.fence}, .true, std.math.maxInt(u64));
    try vdev.resetFences(&.{frame_dumper.fence});

    return frame_dumper.mapped[0..size];
}

fn ensureCapacity(frame_dumper: *FrameDumper, size: u64) !void {
    if (size <= frame_dumper.capacity) return;
    frame_dumper.releaseBuffer();

    const device = frame_dumper.device;
    const vdev = device.dev_proxy;
    frame_dumper.buffer = try vdev.createBuffer(&.{
        .size = size,
        .usage = .{ .transfer_dst = true },
        .sharing_mode = .exclusive,
    }, null);
    errdefer frame_dumper.releaseBuffer();

    const reqs = vdev.getBufferMemoryRequirements(frame_dumper.buffer);
    const mem_type = findMemoryType(&device.mem_props, reqs.memory_type_bits, .{ .host_visible = true, .host_coherent = true, .host_cached = true }) orelse
        findMemoryType(&device.mem_props, reqs.memory_type_bits, .{ .host_visible = true, .host_coherent = true }) orelse
        return error.NoHostVisibleMemory;

    frame_dumper.memory = try vdev.allocateMemory(&.{ .allocation_size = reqs.size, .memory_type_index = mem_type }, null);
    try vdev.bindBufferMemory(frame_dumper.buffer, frame_dumper.memory, 0);
    const mapped = try vdev.mapMemory(frame_dumper.memory, 0, vk.WHOLE_SIZE, .{});
    frame_dumper.mapped = @ptrCast(mapped.?);
    frame_dumper.capacity = size;
}

fn releaseBuffer(frame_dumper: *FrameDumper) void {
    const vdev = frame_dumper.device.dev_proxy;
    if (frame_dumper.memory != .null) vdev.freeMemory(frame_dumper.memory, null);
    if (frame_dumper.buffer != .null) vdev.destroyBuffer(frame_dumper.buffer, null);
    frame_dumper.memory = .null;
    frame_dumper.buffer = .null;
    frame_dumper.capacity = 0;
}

fn planeRegion(aspect: vk.ImageAspectFlags, offset: u64, rect: vk.Rect2D) vk.BufferImageCopy2 {
    return .{
        .buffer_offset = offset,
        .buffer_row_length = 0,
        .buffer_image_height = 0,
        .image_subresource = .{ .aspect_mask = aspect, .mip_level = 0, .base_array_layer = 0, .layer_count = 1 },
        .image_offset = .{ .x = rect.offset.x, .y = rect.offset.y, .z = 0 },
        .image_extent = .{ .width = rect.extent.width, .height = rect.extent.height, .depth = 1 },
    };
}

fn findMemoryType(props: *const vk.PhysicalDeviceMemoryProperties, type_bits: u32, flags: vk.MemoryPropertyFlags) ?u32 {
    for (props.memory_types[0..props.memory_type_count], 0..) |mem_type, i| {
        const allowed = type_bits & (@as(u32, 1) << @intCast(i)) != 0;
        if (allowed and mem_type.property_flags.toInt() & flags.toInt() == flags.toInt()) return @intCast(i);
    }
    return null;
}
