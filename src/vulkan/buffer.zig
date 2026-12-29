const std = @import("std");
const vk = @import("media").vk;
const utils = @import("utils.zig");

const Buffer = @This();

buffer: vk.Buffer,
memory: vk.DeviceMemory,
mapped: []u8,
coherent: bool,
non_coherent_atom_size: u64,

pub const unset: Buffer = .{ .buffer = .null, .memory = .null, .mapped = &[_]u8{}, .coherent = false, .non_coherent_atom_size = 1 };

pub const InitConfig = struct {
    usage: vk.BufferUsageFlags,
    size: u64,
    memory_properties: *const vk.PhysicalDeviceMemoryProperties,
    memory_preferences: []const u32,
    non_coherent_atom_size: u64,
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
        .non_coherent_atom_size = config.non_coherent_atom_size,
    };
}

pub fn deinit(buffer: *Buffer, vdev: vk.DeviceProxy) void {
    if (buffer.mapped.len != 0) vdev.unmapMemory(buffer.memory);
    if (buffer.memory != .null) vdev.freeMemory(buffer.memory, null);
    if (buffer.buffer != .null) vdev.destroyBuffer(buffer.buffer, null);
    buffer.* = Buffer.unset;
}

/// Makes host writes to `mapped[offset..][0..size]` visible to the device.
///
/// Call it after writing and before the submit that reads them. Does nothing on coherent memory.
pub fn flush(buffer: *const Buffer, vdev: vk.DeviceProxy, offset: u64, size: u64) !void {
    if (buffer.coherent) return;
    try vdev.flushMappedMemoryRanges(&.{buffer.atomRange(offset, size)});
}

/// Makes device writes to `mapped[offset..][0..size]` visible to the host.
///
/// Call it once the device writes are done (their fence or semaphore waited on) and before reading.
/// Does nothing on coherent memory.
pub fn invalidate(buffer: *const Buffer, vdev: vk.DeviceProxy, offset: u64, size: u64) !void {
    if (buffer.coherent) return;
    try vdev.invalidateMappedMemoryRanges(&.{buffer.atomRange(offset, size)});
}

// Vulkan wants non-coherent ranges aligned to the atom size, or ending at the end of the allocation.
fn atomRange(buffer: *const Buffer, offset: u64, size: u64) vk.MappedMemoryRange {
    const start = std.mem.alignBackward(u64, offset, buffer.non_coherent_atom_size);
    const end = @min(std.mem.alignForward(u64, offset + size, buffer.non_coherent_atom_size), buffer.mapped.len);
    return .{ .memory = buffer.memory, .offset = start, .size = end - start };
}
