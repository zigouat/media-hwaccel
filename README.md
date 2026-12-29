# Hardware Video Codecs

Hardware accelerated video encoding/decoding in Zig.

> [!WARNING]
> This project is a work in progress. APIs are not finalized.

## Installation

Requires Zig 0.17.1

Add the package to your `build.zig.zon`:

```sh
zig fetch --save git+https://github.com/zigouat/media-hwaccel
```

Then import the module in your `build.zig`:

```zig
const media_hwaccel = b.dependency("media_hwaccel", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("media_hwaccel", media_hwaccel.module("media_hwaccel"));
```

## Backends

### Vulkan

| Codec | Decode | Encode |
| ----- | ------ | ------ |
| H.264 | ✅     | ❌     |


```zig
const hw = @import("media_hwaccel").vulkan;

var decoder: hw.h264.Decoder = try .init(allocator, &device);
defer decoder.deinit();

// `access_unit` is one Annex B access unit.
var frames = try decoder.decode(access_unit, pts);
while (try frames.next()) |next_frame| {
    var frame = next_frame; // a `media.VideoFrame`
    defer frame.unref();
    const data = frame.getVulkanData();
    // data.image is ready once data.sem reaches data.sem_value
}
```
