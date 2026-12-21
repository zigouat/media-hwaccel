const vk = @import("vulkan");
const utils = @import("utils.zig");

const Buffer = @This();

buffer: vk.Buffer,
memory: vk.DeviceMemory,
mapped: []u8,
coherent: bool,

pub const unset: Buffer = .{ .buffer = .null, .memory = .null, .mapped = &[_]u8{}, .coherent = false };

pub const InitConfig = struct {
    usage: vk.BufferUsageFlags,
    size: u64,
    memory_properties: *const vk.PhysicalDeviceMemoryProperties,
    memory_preferences: []const u32,
    next: ?*const anyopaque = null,
};

pub fn init(vdev: vk.DeviceProxy, config: InitConfig) !Buffer {
    const buffer = try vdev.createBuffer(&.{
        .usage = config.usage,
        .p_next = config.next,
        .size = config.size,
        .sharing_mode = .exclusive,
    }, null);
    errdefer vdev.destroyBuffer(buffer, null);

    const memories = config.memory_properties;
    const mem_reqs = vdev.getBufferMemoryRequirements(buffer);
    const index = utils.getMemoryIndex(memories, mem_reqs, config.memory_preferences) orelse return error.NoHostVisibleMemory;

    const memory = try vdev.allocateMemory(&.{
        .allocation_size = mem_reqs.size,
        .memory_type_index = index,
    }, null);
    errdefer vdev.freeMemory(memory, null);

    try vdev.bindBufferMemory(buffer, memory, 0);
    const mapped_memory = try vdev.mapMemory(memory, 0, mem_reqs.size, .{}) orelse
        return error.MapMemoryFailed;

    return .{
        .buffer = buffer,
        .memory = memory,
        .mapped = @as([*]u8, @ptrCast(mapped_memory))[0..mem_reqs.size],
        .coherent = memories.memory_types[index].property_flags.host_coherent,
    };
}

pub fn deinit(buffer: *Buffer, vdev: vk.DeviceProxy) void {
    if (buffer.mapped.len != 0) vdev.unmapMemory(buffer.memory);
    if (buffer.memory != .null) vdev.freeMemory(buffer.memory, null);
    if (buffer.buffer != .null) vdev.destroyBuffer(buffer.buffer, null);
    buffer.* = Buffer.unset;
}
