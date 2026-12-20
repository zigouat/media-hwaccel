pub const vulkan = struct {
    pub const Device = @import("vulkan/device.zig");
    pub const Frame = @import("vulkan/frame.zig");

    pub const h264 = struct {
        pub const Decoder = @import("vulkan/h264/decoder.zig");
    };
};
