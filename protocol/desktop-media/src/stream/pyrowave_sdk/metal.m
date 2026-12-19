// The native PyroWave SDK records into a Metal command buffer we supply. Use
// SDL's queue so the draw submitted after the decode sees its writes in order.
#import <Metal/Metal.h>
#include <errno.h>
#include <pyrowave_metal.h>

@interface NJPyroWave : NSObject {
@public
    pyrowave_device device;
    pyrowave_decoder decoder;
    id<MTLCommandQueue> queue;
    dispatch_semaphore_t available;
}
@property(atomic) BOOL failed;
@end

@implementation NJPyroWave
- (void)dealloc {
    if (decoder) pyrowave_decoder_destroy(decoder);
    if (device) pyrowave_device_destroy(device);
}
@end

// A null queue probes the default device before the renderer exists.
int nj_pyrowave_create(void *commandQueue, int width, int height, bool full, void **result) {
    @autoreleasepool {
        NJPyroWave *p = [NJPyroWave new];
        p->queue = (__bridge id<MTLCommandQueue>)commandQueue;
        id<MTLDevice> gpu = p->queue ? p->queue.device : MTLCreateSystemDefaultDevice();
        if (!gpu) return PYROWAVE_ERROR_UNSUPPORTED_DEVICE;
        pyrowave_device_create_info info = { .mtl_device = (__bridge void *)gpu };
        int error = pyrowave_device_create(&info, &p->device);
        if (error) return error;
        pyrowave_decoder_create_info picture = { p->device, width, height,
            full ? PYROWAVE_CHROMA_SUBSAMPLING_444 : PYROWAVE_CHROMA_SUBSAMPLING_420 };
        error = pyrowave_decoder_create(&picture, &p->decoder);
        if (error) return error;
        // Stop short of the SDK's unbounded wait on reuse of its fourth upload slot.
        p->available = dispatch_semaphore_create(3);
        *result = (__bridge_retained void *)p;
        return 0;
    }
}

void nj_pyrowave_destroy(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}

void nj_pyrowave_clear(void *handle) {
    pyrowave_decoder_clear(((__bridge NJPyroWave *)handle)->decoder);
}

int nj_pyrowave_push(void *handle, const void *data, size_t size) {
    return pyrowave_decoder_push_packet(((__bridge NJPyroWave *)handle)->decoder, data, size);
}

bool nj_pyrowave_ready(void *handle, bool partial) {
    return pyrowave_decoder_decode_is_ready(((__bridge NJPyroWave *)handle)->decoder, partial);
}

int nj_pyrowave_decode(void *handle, void *const textures[3]) {
    @autoreleasepool {
        NJPyroWave *p = (__bridge NJPyroWave *)handle;
        pyrowave_gpu_buffers planes = { .planes = { textures[0], textures[1], textures[2] } };
        if (dispatch_semaphore_wait(p->available, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC))) {
            return ETIMEDOUT;
        }
        id<MTLCommandBuffer> cmd = [p->queue commandBuffer];
        if (!cmd || p.failed) {
            dispatch_semaphore_signal(p->available);
            return PYROWAVE_ERROR_GENERIC;
        }
        int error = pyrowave_decoder_decode_gpu_buffer(p->decoder, (__bridge void *)cmd, &planes);
        if (error) {
            dispatch_semaphore_signal(p->available);
            return error;
        }
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                NSLog(@"Nightjar PyroWave decode failed: %@", done.error);
                p.failed = YES;
            }
            dispatch_semaphore_signal(p->available);
        }];
        [cmd commit];
        return 0;
    }
}
