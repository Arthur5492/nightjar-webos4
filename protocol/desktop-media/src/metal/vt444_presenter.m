// Metal biplanar 4:4:4 presenter for direct VideoToolbox pictures: converts a native
// 4:4:4 biplanar CVPixelBuffer (`444v`/`444f` 8-bit, `x444`/`xf44` 10-bit) through
// CVMetalTextureCache into BGRA IOSurface ring slots that SDL's Metal renderer then
// textures, like MetalFX's conversion (`src/stream/metalfx.m`) without its scaler.
// Both planes are sampled at the same normalized position, so plane 1 at full
// resolution (4:4:4) needs no kernel change over half-resolution chroma: the plane
// extent comes from `CVPixelBufferGetWidthOfPlane`. SDR only — the caller refuses
// HDR pictures before this runs. One context per Metal device, kept for the process
// (the conversion pipeline is the same for every size), presenting on SDL's shared
// command queue when it is offered (async, same-queue FIFO before SDL's draw) and on
// a private waited queue otherwise.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurfaceRef.h>
#include <stdatomic.h>

#define NJ_RING 4

@interface NJVt444Presenter : NSObject {
@public
    CVPixelBufferRef ring[NJ_RING];
    __strong id<MTLTexture> targets[NJ_RING];
    __strong id<MTLCommandBuffer> inFlight[NJ_RING];
    BOOL sharedQueue;
    int next;
    int outWidth;
    int outHeight;
    unsigned int frames;
    _Atomic bool gpuError;
}
@property id<MTLDevice> device;
@property id<MTLCommandQueue> queue;
@property id<MTLComputePipelineState> convert;
@property CVMetalTextureCacheRef cache;
@end

@implementation NJVt444Presenter
- (void)dealloc {
    for (int i = 0; i < NJ_RING; i++) {
        if (inFlight[i]) {
            [inFlight[i] waitUntilCompleted];
            inFlight[i] = nil;
        }
        if (ring[i]) CFRelease(ring[i]);
    }
    if (_cache) CFRelease(_cache);
}
@end

// Parameters are the conversion constants `vt444_kernel_parameters` computes (luma and
// chroma offset/scale, then the matrix coefficients); 10-bit samples sit in the high
// ten bits of the 16-bit plane textures, as P010's do.
static id<MTLComputePipelineState> nj_vt444_pipeline(id<MTLDevice> device) {
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void vt444_yuv(texture2d<float, access::sample> y [[texture(0)]], texture2d<float, access::sample> cbcr [[texture(1)]], texture2d<float, access::write> rgb [[texture(2)]], constant float4 *p [[buffer(0)]], uint2 xy [[thread_position_in_grid]]) {"
    "if (xy.x >= rgb.get_width() || xy.y >= rgb.get_height()) return;"
    "constexpr sampler sm(coord::normalized, address::clamp_to_edge, filter::linear);"
    "float2 pos=(float2(xy)+0.5)/float2(y.get_width(),y.get_height());"
    "float l=(y.sample(sm,pos).r-p[0].x)*p[0].y; float2 c=(cbcr.sample(sm,pos).rg-p[0].z)*p[0].w;"
    "rgb.write(float4(clamp(float3(l+p[1].x*c.y,l+p[1].y*c.x+p[1].z*c.y,l+p[1].w*c.x),0.0,1.0),1),xy);}";
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    if (!library) { NSLog(@"Nightjar VT444 presenter: %@", error); return nil; }
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"vt444_yuv"] error:&error];
    if (!pipeline) { NSLog(@"Nightjar VT444 presenter: %@", error); return nil; }
    return pipeline;
}

// The context of `device`, made on first use (and its queue replaced, behind its
// in-flight commands, when SDL offers its shared queue later). Nil when the device
// has no conversion pipeline or texture cache.
static NJVt444Presenter *nj_vt444_context_for(id<MTLDevice> device, id<MTLCommandQueue> sharedQueue) {
    static NSMutableDictionary<NSNumber *, NJVt444Presenter *> *contexts;
    static NSLock *lock;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        contexts = [NSMutableDictionary new];
        lock = [NSLock new];
    });
    if (!device) return nil;
    NSNumber *key = @(device.registryID);
    [lock lock];
    NJVt444Presenter *ctx = contexts[key];
    if (!ctx) {
        ctx = [NJVt444Presenter new];
        ctx.device = device;
        ctx.queue = sharedQueue ?: [device newCommandQueue];
        ctx->sharedQueue = sharedQueue != nil;
        atomic_init(&ctx->gpuError, false);
        ctx.convert = nj_vt444_pipeline(device);
        CVMetalTextureCacheRef cache = NULL;
        if (ctx.convert && CVMetalTextureCacheCreate(NULL, NULL, device, NULL, &cache) == kCVReturnSuccess) {
            ctx.cache = cache;
        } else {
            ctx = nil;
        }
        if (ctx) contexts[key] = ctx;
    } else if (sharedQueue && ctx.queue != sharedQueue) {
        for (int i = 0; i < NJ_RING; i++) {
            if (ctx->inFlight[i]) {
                [ctx->inFlight[i] waitUntilCompleted];
                ctx->inFlight[i] = nil;
            }
        }
        ctx.queue = sharedQueue;
        ctx->sharedQueue = YES;
    }
    [lock unlock];
    return ctx;
}

// One BGRA IOSurface output image and its Metal texture, for the kernel to write and
// SDL's Metal renderer to sample.
static bool nj_vt444_output(NJVt444Presenter *s, int slot, int width, int height) {
    CVPixelBufferRef b = NULL;
    NSDictionary *attributes = @{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}, (id)kCVPixelBufferMetalCompatibilityKey:@YES};
    if (CVPixelBufferCreate(NULL, width, height, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)attributes, &b) != kCVReturnSuccess) return false;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:width height:height mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [s.device newTextureWithDescriptor:d iosurface:CVPixelBufferGetIOSurface(b) plane:0];
    if (!t) { CFRelease(b); return false; }
    s->ring[slot] = b;
    s->targets[slot] = t;
    return true;
}

// Converts `pixel_buffer` (a native 4:4:4 biplanar buffer) into the next ring slot and
// returns 0 with the slot's buffer in `out_slot_buffer` (owned by the ring until the
// slot is reused; the caller must not release it), or -1 when the picture is not a
// supported 4:4:4 buffer or the conversion cannot be made.
int nj_vt444_draw(void *metal_layer, void *shared_queue, void *pixel_buffer, const float *parameters, void **out_slot_buffer) {
    if (!pixel_buffer || !parameters || !out_slot_buffer) return -1;
    @autoreleasepool {
        CVPixelBufferRef buffer = (__bridge CVPixelBufferRef)pixel_buffer;
        if (CVPixelBufferGetPlaneCount(buffer) != 2) return -1;
        bool ten = false;
        switch (CVPixelBufferGetPixelFormatType(buffer)) {
            case 0x34343466u: // '444f'
            case 0x34343476u: // '444v'
                break;
            case 0x78663434u: // 'xf44'
            case 0x78343434u: // 'x444'
                ten = true;
                break;
            default:
                return -1;
        }
        id<MTLDevice> device = metal_layer ? ((__bridge CAMetalLayer *)metal_layer).device : nil;
        if (!device) device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = shared_queue ? (__bridge id<MTLCommandQueue>)shared_queue : nil;
        NJVt444Presenter *s = nj_vt444_context_for(device, queue);
        if (!s || !s.cache || !s.convert || !s.queue) return -1;
        if (atomic_load(&s->gpuError)) return -1;
        int width = (int)CVPixelBufferGetWidthOfPlane(buffer, 0);
        int height = (int)CVPixelBufferGetHeightOfPlane(buffer, 0);
        if (width <= 0 || height <= 0) return -1;
        // A new size retires the ring behind its queued conversions.
        if ((s->outWidth != 0 || s->outHeight != 0) && (s->outWidth != width || s->outHeight != height)) {
            for (int i = 0; i < NJ_RING; i++) {
                if (s->inFlight[i]) {
                    [s->inFlight[i] waitUntilCompleted];
                    s->inFlight[i] = nil;
                }
                if (s->ring[i]) {
                    CFRelease(s->ring[i]);
                    s->ring[i] = NULL;
                }
                s->targets[i] = nil;
            }
            CVMetalTextureCacheFlush(s.cache, 0);
        }
        s->outWidth = width;
        s->outHeight = height;
        CVMetalTextureRef planes[2] = {NULL, NULL};
        int slot = s->next;
        int result = -1;
        if (s->inFlight[slot]) {
            [s->inFlight[slot] waitUntilCompleted];
            s->inFlight[slot] = nil;
        }
        for (int i = 0; i < 2; i++) {
            MTLPixelFormat f = i ? (ten ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm)
                : (ten ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm);
            if (CVMetalTextureCacheCreateTextureFromImage(
                    NULL, s.cache, buffer, NULL, f,
                    CVPixelBufferGetWidthOfPlane(buffer, i),
                    CVPixelBufferGetHeightOfPlane(buffer, i), i, &planes[i]) != kCVReturnSuccess) {
                goto cleanup;
            }
        }
        if (!s->ring[slot] && !nj_vt444_output(s, slot, width, height)) {
            goto cleanup;
        }
        {
            id<MTLCommandBuffer> command = [s.queue commandBuffer];
            if (!command) {
                goto cleanup;
            }
            id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
            if (!e) {
                goto cleanup;
            }
            [e setComputePipelineState:s.convert];
            [e setTexture:CVMetalTextureGetTexture(planes[0]) atIndex:0];
            [e setTexture:CVMetalTextureGetTexture(planes[1]) atIndex:1];
            [e setTexture:s->targets[slot] atIndex:2];
            [e setBytes:parameters length:8 * sizeof(float) atIndex:0];
            [e dispatchThreads:MTLSizeMake(width, height, 1)
                 threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
            if (s->sharedQueue) {
                // Same-queue FIFO orders this before SDL's draw of the slot; the input
                // buffer and plane textures are retained until the GPU is done with them.
                CFRetain(buffer);
                CVMetalTextureRef p0 = planes[0];
                CVMetalTextureRef p1 = planes[1];
                planes[0] = NULL;
                planes[1] = NULL;
                __weak NJVt444Presenter *weakSelf = s;
                [command addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    CFRelease(p0);
                    CFRelease(p1);
                    CFRelease(buffer);
                    if (cb.status == MTLCommandBufferStatusError) {
                        NSLog(@"Nightjar VT444 presenter: %@", cb.error);
                        NJVt444Presenter *strongSelf = weakSelf;
                        if (strongSelf) {
                            atomic_store(&strongSelf->gpuError, true);
                        }
                    }
                }];
                s->inFlight[slot] = command;
                [command commit];
                s->next = (slot + 1) % NJ_RING;
                result = 0;
            } else {
                [command commit];
                [command waitUntilCompleted];
                if (command.status == MTLCommandBufferStatusError) {
                    NSLog(@"Nightjar VT444 presenter: %@", command.error);
                    atomic_store(&s->gpuError, true);
                } else {
                    s->next = (slot + 1) % NJ_RING;
                    result = 0;
                }
            }
        }
        if (result == 0) {
            *out_slot_buffer = s->ring[slot];
        }
    cleanup:
        for (int i = 0; i < 2; i++) if (planes[i]) CFRelease(planes[i]);
        if (++s->frames >= 60) {
            s->frames = 0;
            CVMetalTextureCacheFlush(s.cache, 0);
        }
        return result;
    }
}

// Read-only plane access for the `"gpu"` renderer's plane-shader presenter: locks the
// buffer and returns both plane bases and row bytes (plane 0 luma, plane 1 interleaved
// CbCr, both full size), balanced by `nj_vt444_unlock`. The presenter copies the rows
// synchronously into its transfer buffer while locked. Returns 0 on success, -1 when
// the buffer is not two-plane or cannot be locked.
int nj_vt444_lock_planes(void *pixel_buffer, void **plane0, void **plane1, int *row_bytes0, int *row_bytes1) {
    if (!pixel_buffer || !plane0 || !plane1 || !row_bytes0 || !row_bytes1) return -1;
    CVPixelBufferRef buffer = (__bridge CVPixelBufferRef)pixel_buffer;
    if (CVPixelBufferGetPlaneCount(buffer) != 2) return -1;
    if (CVPixelBufferLockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return -1;
    *plane0 = CVPixelBufferGetBaseAddressOfPlane(buffer, 0);
    *plane1 = CVPixelBufferGetBaseAddressOfPlane(buffer, 1);
    *row_bytes0 = (int)CVPixelBufferGetBytesPerRowOfPlane(buffer, 0);
    *row_bytes1 = (int)CVPixelBufferGetBytesPerRowOfPlane(buffer, 1);
    if (!*plane0 || !*plane1) {
        CVPixelBufferUnlockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
        return -1;
    }
    return 0;
}

void nj_vt444_unlock(void *pixel_buffer) {
    if (pixel_buffer) {
        CVPixelBufferUnlockBaseAddress((__bridge CVPixelBufferRef)pixel_buffer, kCVPixelBufferLock_ReadOnly);
    }
}
