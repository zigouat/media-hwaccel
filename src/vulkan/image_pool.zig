const std = @import("std");
const vk = @import("vulkan");
const utils = @import("utils.zig");
const Device = @import("device.zig");
const Frame = @import("frame.zig");

const ImagePool = @This();

const max_entries = 32;

device: *const Device,
entries: [max_entries]Entry,
mask: u32,
retired_mask: u32,
format: vk.VideoFormatPropertiesKHR,
extent: vk.Extent2D,
visible_rect: vk.Rect2D,
profile: vk.VideoProfileInfoKHR,
usage: vk.ImageUsageFlags,
queue_families: [16]u32,
queue_count: u8,

pub const InitConfig = struct {
    device: *const Device,
    usage: vk.ImageUsageFlags,
    queue_families: []const u32,
    image: ImageConfig,
};

pub const ImageConfig = struct {
    format: vk.VideoFormatPropertiesKHR,
    extent: vk.Extent2D,
    visible_rect: vk.Rect2D,
    profile: vk.VideoProfileInfoKHR,
};

pub const unset: ImagePool = .{
    .device = undefined,
    .entries = @splat(.unset),
    .mask = std.math.maxInt(u32),
    .retired_mask = 0,
    .format = undefined,
    .extent = undefined,
    .visible_rect = undefined,
    .profile = undefined,
    .usage = undefined,
    .queue_families = @splat(0),
    .queue_count = 0,
};

pub const Entry = struct {
    frame: Frame,
    mem: vk.DeviceMemory,
    view: vk.ImageView,

    const unset: Entry = .{ .frame = .unset, .mem = .null, .view = .null };

    fn deinit(entry: *Entry, vdev: vk.DeviceProxy) void {
        if (entry.view != .null) vdev.destroyImageView(entry.view, null);
        entry.frame.deinit(vdev);
        if (entry.mem != .null) vdev.freeMemory(entry.mem, null);
        entry.* = .unset;
    }
};

pub fn init(config: InitConfig) ImagePool {
    std.debug.assert(config.queue_families.len <= 16);

    var pool: ImagePool = .{
        .device = config.device,
        .entries = @splat(.unset),
        .mask = 0,
        .retired_mask = 0,
        .format = config.image.format,
        .extent = config.image.extent,
        .visible_rect = config.image.visible_rect,
        .profile = config.image.profile,
        .usage = config.usage,
        .queue_families = @splat(0),
        .queue_count = @intCast(config.queue_families.len),
    };

    @memcpy(pool.queue_families[0..config.queue_families.len], config.queue_families);
    return pool;
}

pub fn reset(pool: *ImagePool, image: ImageConfig) void {
    var free = ~(pool.mask | pool.retired_mask);
    while (free != 0) : (free &= free - 1) {
        const index = @ctz(free);
        const entry = &pool.entries[index];
        waitForFrame(pool.device.dev_proxy, &entry.frame);
        entry.deinit(pool.device.dev_proxy);
    }

    pool.retired_mask |= pool.mask;
    pool.mask = 0;
    pool.format = image.format;
    pool.extent = image.extent;
    pool.visible_rect = image.visible_rect;
    pool.profile = image.profile;
}

pub fn deinit(pool: *ImagePool) void {
    for (&pool.entries) |*entry| {
        if (entry.mem == .null) continue;
        waitForFrame(pool.device.dev_proxy, &entry.frame);
        entry.deinit(pool.device.dev_proxy);
    }

    pool.mask = 0;
    pool.retired_mask = 0;
    pool.entries = @splat(.unset);
}

pub fn acquire(pool: *ImagePool) !*Frame {
    const idx = @ctz(~(pool.mask | pool.retired_mask));
    if (idx >= pool.entries.len) return error.NoFreeImage;
    const entry = &pool.entries[idx];
    if (entry.frame.image == .null) try pool.createEntry(entry, @intCast(idx));
    entry.frame.pool = pool;
    entry.frame.index = idx;

    pool.mask |= @as(u32, 1) << @intCast(idx);
    return &entry.frame;
}

pub fn release(pool: *ImagePool, index: u32) void {
    const bit = @as(u32, 1) << @intCast(index);
    std.debug.assert((pool.mask | pool.retired_mask) & bit != 0);
    if (pool.retired_mask & bit != 0) {
        const entry = &pool.entries[index];
        waitForFrame(pool.device.dev_proxy, &entry.frame);
        entry.deinit(pool.device.dev_proxy);
        pool.retired_mask &= ~bit;
    } else pool.mask &= ~bit;
}

pub fn getImageView(pool: *const ImagePool, frame: *const Frame) vk.ImageView {
    return pool.entries[frame.index].view;
}

pub fn isUnset(pool: *const ImagePool) bool {
    return pool.queue_count == 0;
}

fn createEntry(pool: *ImagePool, entry: *Entry, index: u32) !void {
    const vdev = pool.device.dev_proxy;

    var frame: Frame = try .init(vdev, .{
        .pool = pool,
        .index = index,
        .extent = pool.extent,
        .visible_rect = pool.visible_rect,
        .format = &pool.format,
        .profile = &pool.profile,
        .queue_families = pool.queue_families[0..pool.queue_count],
        .usage = pool.usage,
    });
    errdefer frame.deinit(vdev);

    const mem_reqs = vdev.getImageMemoryRequirements(frame.image);
    const mem_preferences = &.{(vk.MemoryPropertyFlags{ .device_local = true }).toInt()};
    const mem_index = utils.getMemoryIndex(&pool.device.mem_props, mem_reqs, mem_preferences) orelse
        return error.NoDeviceLocalMemory;

    const mem = try vdev.allocateMemory(&.{
        .allocation_size = mem_reqs.size,
        .memory_type_index = mem_index,
    }, null);
    errdefer vdev.freeMemory(mem, null);
    try vdev.bindImageMemory(frame.image, mem, 0);

    const view = try vdev.createImageView(&.{
        .view_type = .@"2d",
        .components = pool.format.component_mapping,
        .subresource_range = Frame.subresource_range,
        .image = frame.image,
        .format = pool.format.format,
    }, null);

    entry.* = .{ .frame = frame, .mem = mem, .view = view };
}

fn waitForFrame(dev_proxy: vk.DeviceProxy, frame: *Frame) void {
    if (frame.sem == .null) return;
    _ = dev_proxy.waitSemaphores(&.{
        .semaphore_count = 1,
        .p_semaphores = &.{frame.sem},
        .p_values = &.{frame.sem_value},
    }, std.math.maxInt(u64)) catch {};
}

const testing = @import("std").testing;

fn testImagePool() ImagePool {
    var pool = ImagePool{
        .device = undefined,
        .entries = @splat(.unset),
        .format = undefined,
        .extent = undefined,
        .visible_rect = undefined,
        .profile = undefined,
        .queue_count = 0,
        .queue_families = @splat(0),
        .mask = 0,
        .retired_mask = 0,
        .usage = .{},
    };

    // Mark all entries as allocated to simulate a full pool
    for (&pool.entries) |*entry| entry.frame.image = @fromBackingInt(100);
    return pool;
}

test "ImagePool.acquire: acquire a frame from the pool" {
    var pool = testImagePool();
    const frame = try pool.acquire();
    try testing.expectEqual(0, frame.index);
    try testing.expectEqual(1, pool.mask);

    const frame2 = try pool.acquire();
    try testing.expectEqual(3, pool.mask);

    _ = try pool.acquire();
    try testing.expectEqual(7, pool.mask); // 0b111

    frame2.release();
    try testing.expectEqual(5, pool.mask); // 0b101
}

test "ImagePool.acquire: returns error.NoFreeImage when pool is full" {
    var pool = testImagePool();
    for (0..pool.entries.len) |_| _ = try pool.acquire();
    try testing.expectEqual(pool.entries.len, @popCount(pool.mask));
    try testing.expectError(error.NoFreeImage, pool.acquire());
}
