//! Per-surface DMA-BUF Vulkan imports for `VaapiMap`, kept while the decoder's VA-API pool lasts.
//! Each surface's layers (two planes for 4:2:0 NV12/P010, or one interleaved plane for 4:4:4
//! VUYA/VUYX/XV30) are imported once on first use and reused across subsequent frames of that
//! surface without re-exporting DMA-BUFs or recreating Vulkan images.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use super::*;
use crate::dmabuf::{self, Descriptor, FramesRef, SurfaceCache, CACHE_LIMIT};

/// Monotonic pool generation assigned to each VA-API surface pool in `SurfaceImports`.
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

unsafe extern "C" {
    /// libavutil/hwcontext_vulkan.h: an AVVkFrame with its internal part (the lock FFmpeg's
    /// default `lock_frame` takes), freed with `av_free`.
    fn av_vk_frame_alloc() -> *mut VkFrame;
    fn av_free(pointer: *mut c_void);
    fn av_buffer_ref(reference: *const AVBufferRef) -> *mut AVBufferRef;
    /// libavutil/buffer.h (the size a `size_t` since FFmpeg 5); not in the bindings.
    fn av_buffer_create(
        data: *mut u8,
        size: usize,
        free: Option<unsafe extern "C" fn(*mut c_void, *mut u8)>,
        opaque: *mut c_void,
        flags: c_int,
    ) -> *mut AVBufferRef;
}

/// The renderer's device as the imports use it: its own functions, as `Planes` loads them.
struct ImportDevice {
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    memory_fd: ash::khr::external_memory_fd::Device,
    /// The property flags of each of the device's memory types.
    memory_types: Vec<vk::MemoryPropertyFlags>,
    /// The renderer's queue, its family and the lock SDL holds around it: the copy queue the
    /// map-time transition (FFmpeg's shape, `import_map_transition`) is submitted on, under
    /// the lock as every other queue use of this device.
    queue: vk::Queue,
    family: u32,
    /// The SDL queue mutex as a `*mut c_void` (as `SharedDevice::queue_lock` stores it).
    /// A raw pointer is neither `Send` nor `Sync` whatever it points at, so storing it
    /// this way does not by itself let this device live in an `Arc`: the `unsafe impl`s
    /// below declare it both, for the reasons given there.
    lock: *mut c_void,
}

// SAFETY: `ImportDevice` is built once by `of` and only ever used through `&self` — no
// method mutates it, so sharing it cannot race a writer. Field by field: `instance`,
// `physical_device`, `device` and `memory_fd` are ash handle/function-table wrappers
// (already `Send`+`Sync`, as `SharedDevice`'s identical fields are), and every call on them
// acts on a distinct object the caller supplies; `queue` is submitted on only under `lock`,
// SDL's queue mutex (`transition_imported`, as every other queue use of this device), and
// the mutex is only touched through SDL's own lock functions, which are built for
// cross-thread use; `memory_types` is written once at construction and read afterwards;
// `family` is a plain integer. That leaves `lock: *mut c_void` — the one field that is
// neither `Send` nor `Sync` (raw pointers never are) — which is never dereferenced in Rust:
// it is only cast back to `*mut SDL_Mutex` to lock and unlock around that submit.
unsafe impl Send for ImportDevice {}
unsafe impl Sync for ImportDevice {}

impl ImportDevice {
    /// # Safety
    /// `gpu` is the renderer's live SDL GPU device, made with `MAP_EXTENSIONS`
    /// (`map_device_context` checked them).
    unsafe fn of(gpu: *mut SDL_GPUDevice) -> Result<Self, String> {
        // SAFETY: Caller guarantees `gpu` is a live SDL GPU device with Vulkan sharing properties.
        unsafe {
            let sdl = SdlVulkan::of_device(gpu)?;
            let instance = ash::Instance::load(
                &ash::StaticFn {
                    get_instance_proc_addr: zero_copy::get_instance_proc_addr()?,
                },
                sdl.instance,
            );
            let device = ash::Device::load(instance.fp_v1_0(), sdl.device);
            let memory_fd = ash::khr::external_memory_fd::Device::new(&instance, &device);
            let memory = instance.get_physical_device_memory_properties(sdl.physical_device);
            let memory_types = memory.memory_types[..memory.memory_type_count as usize]
                .iter()
                .map(|kind| kind.property_flags)
                .collect();
            Ok(Self {
                instance,
                physical_device: sdl.physical_device,
                device,
                memory_fd,
                memory_types,
                queue: sdl.queue,
                family: sdl.family,
                lock: sdl.lock.cast(),
            })
        }
    }

    /// Whether the driver imports a DMA-BUF of `modifier` as a `format` image with `usage` (the
    /// copy reads it as TRANSFER_SRC; sampling needs SAMPLED), as hwcontext_vulkan asks before
    /// its own import; creating one it does not would be undefined.
    unsafe fn check_importable(&self, format: vk::Format, modifier: u64, usage: vk::ImageUsageFlags) -> Result<(), String> {
        let mut drm = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .push_next(&mut external)
            .push_next(&mut drm);
        let mut external_properties = vk::ExternalImageFormatProperties::default();
        let mut properties = vk::ImageFormatProperties2::default().push_next(&mut external_properties);
        // SAFETY: `self.instance` and `self.physical_device` are valid Vulkan handles.
        unsafe {
            self.instance
                .get_physical_device_image_format_properties2(self.physical_device, &info, &mut properties)
        }
        .map_err(|e| format!("the driver does not import Vulkan format {} DMA-BUFs of modifier {modifier:#x} ({e})", format.as_raw()))?;
        if !external_properties
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        {
            return Err(format!("the driver cannot import Vulkan format {} DMA-BUFs of modifier {modifier:#x}", format.as_raw()));
        }
        Ok(())
    }

    /// `modifier`'s memory-plane count and tiling features for `format`, from the driver's
    /// modifier list for the format; none when it lists no such modifier (`modifier_layer_import`).
    fn modifier_properties(&self, format: vk::Format, modifier: u64) -> Option<vk::DrmFormatModifierPropertiesEXT> {
        // SAFETY: `self.instance` and `self.physical_device` are valid Vulkan handles.
        unsafe {
            let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
            let mut properties = vk::FormatProperties2::default().push_next(&mut list);
            self.instance.get_physical_device_format_properties2(self.physical_device, format, &mut properties);
            let count = list.drm_format_modifier_count as usize;
            if count == 0 {
                return None;
            }
            let mut modifiers = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
            let mut list = vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut modifiers);
            let mut properties = vk::FormatProperties2::default().push_next(&mut list);
            self.instance.get_physical_device_format_properties2(self.physical_device, format, &mut properties);
            modifiers.into_iter().find(|properties| properties.drm_format_modifier == modifier)
        }
    }

    /// What the driver lists for `modifier` in `format` (`modifier_properties`), as plain
    /// values: unlisted when it lists no such modifier.
    fn modifier_info(&self, format: vk::Format, modifier: u64) -> dmabuf::ModifierProperties {
        match self.modifier_properties(format, modifier) {
            Some(properties) => dmabuf::ModifierProperties {
                plane_count: Some(properties.drm_format_modifier_plane_count),
                transfer_src: properties.drm_format_modifier_tiling_features.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
                sampled_image: properties.drm_format_modifier_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            },
            None => dmabuf::ModifierProperties::UNLISTED,
        }
    }

    /// How a layer in `format` may be imported (`dmabuf::modifier_layer_import`): the
    /// import modifier (`ExplicitImport::modifier` — the descriptor's, or linear for a
    /// layer separate from a non-linear multi-layer descriptor) matched exactly against
    /// the driver's list for the format, so a split layer whose linear modifier the
    /// driver does not list is refused here instead of becoming a misplaced image.
    fn modifier_plan(
        &self,
        format: vk::Format,
        descriptor_modifier: u64,
        import_modifier: u64,
        separate_layers: bool,
        want_sampled: bool,
    ) -> Result<dmabuf::LayerImport, String> {
        let import_properties = self.modifier_info(format, import_modifier);
        dmabuf::modifier_layer_import(descriptor_modifier, import_modifier, separate_layers, import_properties, want_sampled)
    }

    /// Waits up to `COPY_WAIT` for each of `frame`'s semaphores to reach its value, the last
    /// copy's signal: then the GPU no longer reads its images.
    unsafe fn wait(&self, frame: &FrameNow) -> bool {
        let mut semaphores = [vk::Semaphore::null(); 4];
        let mut values = [0u64; 4];
        let mut count = 0usize;
        for index in 0..frame.sem.len().min(4) {
            if frame.sem[index] != vk::Semaphore::null() {
                semaphores[count] = frame.sem[index];
                values[count] = frame.sem_value[index];
                count += 1;
            }
        }
        // SAFETY: Caller guarantees `frame` holds valid timeline semaphores for `self.device`.
        count == 0
            || unsafe {
                self.device.wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&semaphores[..count])
                        .values(&values[..count]),
                    COPY_WAIT.as_nanos() as u64,
                )
            }
            .is_ok()
    }

    /// Executes the map-time transition FFmpeg's DRM mapping executes on a freshly imported
    /// image (`sample_state::import_map_transition`): one submit on the renderer's queue,
    /// under SDL's queue lock, waited for on a fence — so the transition to GENERAL has
    /// actually happened, and been honoured for the imported memory, before any copy or
    /// sampler reads the picture (FFmpeg submits it on its compute queue at map and tracks
    /// GENERAL thereafter; contents read black on ANV when no such executed transition
    /// precedes the first reading barrier).
    ///
    /// # Safety
    /// `images` are live images of `self.device`, freshly created in UNDEFINED and bound to
    /// their imported memory, not yet read or sampled.
    unsafe fn transition_imported(&self, images: &[vk::Image]) -> Result<(), String> {
        // SAFETY: Caller guarantees `images` are fresh imports of this device.
        unsafe {
            let pool = self
                .device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(self.family),
                    None,
                )
                .map_err(|e| format!("a command pool for the import's map-time transition cannot be created ({e})"))?;
            let run = |device: &ash::Device| -> Result<(), String> {
                let commands = device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                    )
                    .map_err(|e| format!("a command buffer for the import's map-time transition cannot be allocated ({e})"))?[0];
                let fence = device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| format!("a fence for the import's map-time transition cannot be created ({e})"))?;
                let barriers: Vec<vk::ImageMemoryBarrier2<'static>> =
                    images.iter().map(|&image| super::sample_state::import_map_transition(image)).collect();
                let recorded = (|| -> Result<(), String> {
                    device
                        .begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                        .map_err(|e| format!("the import's map-time transition cannot be recorded ({e})"))?;
                    device.cmd_pipeline_barrier2(commands, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
                    device
                        .end_command_buffer(commands)
                        .map_err(|e| format!("the import's map-time transition cannot be recorded ({e})"))?;
                    let buffers = [commands];
                    let submit = vk::SubmitInfo::default().command_buffers(&buffers);
                    // SAFETY: `self.lock` is the renderer's SDL queue mutex for this
                    // device (`SdlVulkan::lock` at construction), taken only around
                    // the submit as every other queue use of this device.
                    let lock = self.lock.cast::<SDL_Mutex>();
                    SDL_LockMutex(lock);
                    let submitted = device.queue_submit(self.queue, &[submit], fence);
                    SDL_UnlockMutex(lock);
                    submitted.map_err(|e| format!("the import's map-time transition cannot be submitted ({e})"))?;
                    device
                        .wait_for_fences(&[fence], true, COPY_WAIT.as_nanos() as u64)
                        .map_err(|e| format!("the import's map-time transition did not finish ({e})"))
                })();
                // A failed wait may leave the submit still pending: its fence (and below,
                // the pool holding its command buffer) then stays allocated.
                if recorded.is_ok() {
                    device.destroy_fence(fence, None);
                } else {
                    // Destroying it while the submit may still be pending would be
                    // undefined; wrap it so the fence stays allocated instead.
                    let _stays_allocated = std::mem::ManuallyDrop::new(fence);
                }
                recorded
            };
            let result = run(&self.device);
            if result.is_ok() {
                self.device.destroy_command_pool(pool, None);
            } else {
                // As the fence above: the pool holding the pending command buffer
                // stays allocated rather than being destroyed.
                let _stays_allocated = std::mem::ManuallyDrop::new(pool);
            }
            result
        }
    }
}

/// One surface's import: an image per layer, each with its imported memory (a `dup` of the
/// layer's DMA-BUF) and a timeline semaphore, in an AVVkFrame FFmpeg's frame lock works on.
/// Mapped frames of the surface share it (`Lent`); it goes when the cache and the last of them
/// let go, which is when no copy reads it (`Drop`).
struct CachedImport {
    vulkan: Arc<ImportDevice>,
    frame: *mut VkFrame,
    /// The images were made to be sampled too (`SAMPLED`), as the driver takes the layers'
    /// formats and modifiers with that usage; else they are only copied from.
    sampled: bool,
    /// The picture's size, for the layers' extents.
    size: (u32, u32),
    /// Generation of the VA-API surface pool this import belongs to, so `Planes` evicts stale
    /// wrapped textures across pool reopens at the same resolution.
    pool_id: u64,
    /// Active `Lent` mapped frames currently holding this `AVVkFrame` across threads.
    /// `SurfaceImports::map` reuses a cached import only when `lent == 0` (avoiding a data race
    /// if FFmpeg emits a duplicate frame of the same `VASurfaceID`, e.g. AV1 `show_existing_frame`).
    lent: AtomicUsize,
}

// SAFETY: The frame is used by one picture at a time: a surface comes back from the decoder,
// and its import is handed out again, only once every frame mapped from it was freed (each one
// holds the surface, `Lent`); FFmpeg's reference counts order those uses across threads.
unsafe impl Send for CachedImport {}
unsafe impl Sync for CachedImport {}

impl CachedImport {
    /// Imports `descriptor`, an exported two-plane 4:2:0 (`import_layers`) or single-layer 4:4:4
    /// (`import_interleaved_layer`) surface of a `width` x `height` picture: one image per
    /// layer with the layer's offset and pitch, its memory imported from a `dup` of the
    /// object's descriptor (once per image, also where both layers share one object),
    /// dedicated where the driver prefers it, bound at 0 (the offset is in the layout).
    /// A single-layer surface is created in its object's DRM format modifier, as
    /// hwcontext_vulkan's `vulkan_map_from_drm_frame_desc` (FFmpeg 7.1) creates each
    /// layer; a layer separate from a non-linear multi-layer descriptor is instead
    /// created linear-explicit (`dmabuf::explicit_import`/`modifier_layer_import`):
    /// with the descriptor's whole-picture (two-memory-plane NV12) modifier ANV/iHD
    /// misplaces the GR88 layer's data (samples at even byte positions, complements
    /// at the odd ones, in the mapped-VAAPI diagnostic), while it honors the supplied
    /// explicit layouts of a linear-modifier dmabuf image exactly. Like that mapping, a
    /// real UNDEFINED -> GENERAL transition is then submitted and waited for on the
    /// renderer's queue before the import is lent (`ImportDevice::transition_imported`),
    /// and the images are stored in GENERAL from then on: on ANV a first barrier that
    /// merely claims GENERAL, or truthfully transitions out of UNDEFINED to the reading
    /// layout, discards the surface VA-API wrote (the mapped picture reads black).
    ///
    /// # Safety
    /// `descriptor`'s descriptors are open.
    #[allow(clippy::too_many_arguments)]
    unsafe fn new(
        vulkan: &Arc<ImportDevice>,
        descriptor: &Descriptor,
        width: u32,
        height: u32,
        ten_bit: bool,
        interleaved: bool,
        sample: bool,
        pool_id: u64,
    ) -> Result<Self, String> {
        // SAFETY: Caller guarantees `descriptor`'s file descriptors are open and `vulkan` is live.
        unsafe {
            let (formats, layer_count) = if interleaved {
                ([import_interleaved_layer(descriptor, ten_bit)?, vk::Format::UNDEFINED], 1usize)
            } else {
                (import_layers(descriptor, ten_bit)?, 2usize)
            };
            // Sampled in place only for 4:2:0 when the driver takes every layer with that usage
            // and lists its import modifier for the format with the sampled tiling feature
            // (`modifier_plan`, which never samples an Intel-tiled surface in place and never
            // samples a linear-explicit split layer): a surface it does not (and all
            // interleaved 4:4:4 surfaces) is copied from.
            let sampled = !interleaved
                && sample
                && formats[..layer_count].iter().enumerate().all(|(index, &format)| {
                    let Ok(plan) = dmabuf::explicit_import(descriptor, index) else {
                        return false;
                    };
                    let modifier = plan.modifier();
                    vulkan
                        .check_importable(format, modifier, vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED)
                        .is_ok()
                        && vulkan
                            .modifier_plan(format, plan.descriptor_modifier, modifier, descriptor.num_layers > 1, true)
                            .is_ok_and(|import| import == dmabuf::LayerImport::Sample)
                });
            let usage = if sampled {
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED
            } else {
                vk::ImageUsageFlags::TRANSFER_SRC
            };
            let frame = av_vk_frame_alloc();
            if frame.is_null() {
                return Err("FFmpeg cannot allocate a Vulkan frame".into());
            }
            // From here on, `Drop` destroys what was made if a later step fails.
            let import = Self {
                vulkan: vulkan.clone(),
                frame,
                sampled,
                size: (width, height),
                pool_id,
                lent: AtomicUsize::new(0),
            };
            let device = &vulkan.device;
            let mut vkf = frame_fields(frame);
            *vkf.tiling = vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
            for (index, &format) in formats[..layer_count].iter().enumerate() {
                // The one explicit plan for this layer (`dmabuf::explicit_import`): the one
                // modifier for the image, never a list the driver chooses among — the layer's
                // object's own, or linear for a layer separate from a non-linear multi-layer
                // descriptor (see `CachedImport::new`) — with its plane 0 offset and pitch.
                let plan = dmabuf::explicit_import(descriptor, index).map_err(|why| format!("layer {index}: {why}"))?;
                let (object, descriptor_modifier, modifier) = (plan.object_index, plan.descriptor_modifier, plan.modifier());
                let layout = vk::SubresourceLayout {
                    offset: plan.offset,
                    size: 0,
                    row_pitch: plan.pitch,
                    array_pitch: 0,
                    depth_pitch: 0,
                };
                // Exact-match that single import modifier against the driver's modifier list
                // (the linear modifier, for a split layer): unlisted, auxiliary-plane or
                // non-transferable modifiers are refused here (visible in the log, then FFmpeg
                // maps the picture) instead of becoming an image that reads as garbage.
                vulkan
                    .modifier_plan(format, descriptor_modifier, modifier, descriptor.num_layers > 1, false)
                    .map_err(|why| format!("layer {index}: {why}"))?;
                vulkan.check_importable(format, modifier, vk::ImageUsageFlags::TRANSFER_SRC)?;
                let (w, h) = layer_extent(index, width, height);
                // Shown by the mapped-VAAPI test (`stream::vulkan_tests_unix`): the descriptor
                // values this image is created from (and the modifier it is actually created
                // with, `layer_modifier`, against the descriptor's own), against FFmpeg's
                // `vulkan_map_from_drm_frame_desc`, which receives the same numbers.
                #[cfg(test)]
                eprintln!(
                    "nightjar-diag: VAAPI import layer {index}: descriptor num_objects={} num_layers={} layer.object_index[0]={} offset={} pitch={} object.fd={} object.size={} layer_modifier={modifier:#x} descriptor_modifier={descriptor_modifier:#x} objects0_modifier={:#x} vk_format={} extent={w}x{h} layout_offset={} row_pitch={} sampled={sampled} usage={:#x}",
                    descriptor.num_objects,
                    descriptor.num_layers,
                    descriptor.layers[index].object_index[0],
                    descriptor.layers[index].offset[0],
                    descriptor.layers[index].pitch[0],
                    descriptor.objects[object].fd,
                    descriptor.objects[object].size,
                    descriptor.objects[0].drm_format_modifier,
                    format.as_raw(),
                    layout.offset,
                    layout.row_pitch,
                    usage.as_raw(),
                );
                let layouts = [layout];
                let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
                    .drm_format_modifier(modifier)
                    .plane_layouts(&layouts);
                // The one memory plane the layout describes, as FFmpeg sets it (ash's
                // `plane_layouts` already counts the slice; this states it from the plan).
                explicit.drm_format_modifier_plane_count = plan.plane_count;
                let mut external = vk::ExternalMemoryImageCreateInfo::default()
                    .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
                let info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push_next(&mut external)
                    .push_next(&mut explicit);
                let image = device
                    .create_image(&info, None)
                    .map_err(|e| format!("layer {index} (Vulkan format {}, modifier {modifier:#x}) cannot be imported as an image ({e})", format.as_raw()))?;
                vkf.img[index] = image;

                let fd = libc::dup(descriptor.objects[object].fd);
                if fd < 0 {
                    return Err(format!("layer {index}'s DMA-BUF cannot be duplicated ({})", std::io::Error::last_os_error()));
                }
                let mut fd_properties = vk::MemoryFdPropertiesKHR::default();
                if let Err(e) = vulkan.memory_fd.get_memory_fd_properties(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, fd, &mut fd_properties) {
                    libc::close(fd);
                    return Err(format!("the driver does not import layer {index}'s DMA-BUF ({e})"));
                }
                let mut dedicated = vk::MemoryDedicatedRequirements::default();
                let mut needs = vk::MemoryRequirements2::default().push_next(&mut dedicated);
                device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut needs);
                let requirements = needs.memory_requirements;
                let Some(kind) = import_memory_type(fd_properties.memory_type_bits, requirements.memory_type_bits, &vulkan.memory_types) else {
                    libc::close(fd);
                    return Err(format!(
                        "no memory type takes layer {index}'s DMA-BUF (types {:#x}) and its image (types {:#x})",
                        fd_properties.memory_type_bits, requirements.memory_type_bits
                    ));
                };
                let mut fd_import = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                    .fd(fd);
                let mut dedicated_to = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let allocate = vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(kind)
                    .push_next(&mut fd_import);
                let allocate = if dedicated.prefers_dedicated_allocation != vk::FALSE || dedicated.requires_dedicated_allocation != vk::FALSE {
                    allocate.push_next(&mut dedicated_to)
                } else {
                    allocate
                };
                // A successful import owns the descriptor; a failed one leaves it ours.
                let memory = device.allocate_memory(&allocate, None).map_err(|e| {
                    libc::close(fd);
                    format!("layer {index}'s DMA-BUF cannot be imported ({} bytes, memory type {kind}: {e})", requirements.size)
                })?;
                vkf.mem[index] = memory;
                vkf.size[index] = requirements.size as usize;
                *vkf.flags |= vulkan.memory_types[kind as usize];
                device
                    .bind_image_memory(image, memory, 0)
                    .map_err(|e| format!("layer {index}'s imported memory cannot be bound ({e})"))?;
                #[cfg(test)]
                eprintln!(
                    "nightjar-diag: VAAPI import layer {index}: allocation_size={} memory_type={kind} types={:#x} fd_type_bits={:#x} image_type_bits={:#x} dedicated_prefers={} dedicated_requires={}",
                    requirements.size,
                    vulkan.memory_types[kind as usize].as_raw(),
                    fd_properties.memory_type_bits,
                    requirements.memory_type_bits,
                    dedicated.prefers_dedicated_allocation != vk::FALSE,
                    dedicated.requires_dedicated_allocation != vk::FALSE,
                );

                let mut timeline = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                vkf.sem[index] = device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut timeline), None)
                    .map_err(|e| format!("a timeline semaphore cannot be created ({e})"))?;
                vkf.sem_value[index] = 0;
                // Owned by VA-API, its contents those of the surface: the copy acquires it.
                // UNDEFINED for now, the creation layout, until the map-time transition
                // below has executed.
                vkf.layout[index] = super::sample_state::fresh_import_layout();
                vkf.access.set(index, vk::AccessFlags::empty());
                vkf.queue_family[index] = vk::QUEUE_FAMILY_EXTERNAL;
            }
            // FFmpeg's map-time shape: execute the UNDEFINED -> GENERAL transition on the
            // renderer's queue and fence-wait it before the import is lent, and only then
            // store GENERAL (with the transition's destination access) — the layout every
            // later acquire, the presenter's copy and the in-place sampler alike, truthfully
            // starts from. An executed transition is what ANV honours for this memory; a
            // claimed one discards the surface.
            let images: Vec<vk::Image> = vkf.img[..layer_count].to_vec();
            vulkan.transition_imported(&images)?;
            for index in 0..layer_count {
                vkf.layout[index] = super::sample_state::layout_after_import_map(vkf.layout[index], true);
                vkf.access.set(index, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            }
            Ok(import)
        }
    }
}

impl Drop for CachedImport {
    fn drop(&mut self) {
        registry().lock().unwrap_or_else(|e| e.into_inner()).remove(&(self.frame as usize));
        // SAFETY: Objects this import made on the renderer's device, which outlives the decoder
        // and the presenter's pictures; the frame is no picture's any more.
        unsafe {
            let frame = frame_now(self.frame);
            if !self.vulkan.wait(&frame) {
                note("a kept VAAPI import's last copy did not finish; its Vulkan images stay allocated");
                return;
            }
            let device = &self.vulkan.device;
            for index in 0..frame.img.len() {
                if frame.img[index] != vk::Image::null() {
                    device.destroy_image(frame.img[index], None);
                }
                if frame.mem[index] != vk::DeviceMemory::null() {
                    device.free_memory(frame.mem[index], None);
                }
                if frame.sem[index] != vk::Semaphore::null() {
                    device.destroy_semaphore(frame.sem[index], None);
                }
            }
            free_frame(self.frame);
        }
    }
}

/// Frees an AVVkFrame of `av_vk_frame_alloc` as hwcontext_vulkan's `vulkan_free_internal`
/// does: its internal part begins with the `pthread_mutex_t` the default frame lock takes
/// (libavutil 59 to 61; the semaphore of 61's DRM export and the CUDA fields after it are never
/// set on these frames), which is destroyed, then both are freed.
///
/// # Safety
/// `frame` is an unused frame of `av_vk_frame_alloc`.
unsafe fn free_frame(frame: *mut VkFrame) {
    // SAFETY: Caller guarantees `frame` is an unused frame allocated by `av_vk_frame_alloc`.
    unsafe {
        let internal = frame_now(frame).internal;
        if !internal.is_null() {
            libc::pthread_mutex_destroy(internal.cast());
            av_free(internal);
        }
        av_free(frame.cast());
    }
}

/// The kept imports by their AVVkFrame's address (`AVFrame::data[0]` of a frame mapped from one),
/// weakly: a mapped frame holds its import (`Lent`), so a frame that is in use finds it here.
fn registry() -> &'static std::sync::Mutex<std::collections::HashMap<usize, std::sync::Weak<CachedImport>>> {
    static REGISTRY: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, std::sync::Weak<CachedImport>>>> = std::sync::OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

/// A kept import the presenter holds on to while it has textures wrapping its images: they go
/// (on the decoder's thread, when the last holder lets go) only after the presenter let go.
#[derive(Clone)]
pub struct ImportRef(Arc<CachedImport>);

// SAFETY: As `CachedImport`.
unsafe impl Send for ImportRef {}

impl ImportRef {
    /// The images are SAMPLED too.
    pub fn sampled(&self) -> bool {
        self.0.sampled
    }

    /// The luma and chroma images.
    pub fn images(&self) -> [vk::Image; 2] {
        // SAFETY: The frame lives as long as the import.
        unsafe {
            let frame = frame_now(self.0.frame);
            [frame.img[0], frame.img[1]]
        }
    }

    /// The picture's size.
    pub fn size(&self) -> (u32, u32) {
        self.0.size
    }

    /// What names the import: its frame's address.
    pub fn key(&self) -> usize {
        self.0.frame as usize
    }

    /// The VA-API surface pool generation this import belongs to.
    pub fn pool_id(&self) -> u64 {
        self.0.pool_id
    }
}

/// The kept import `frame`, a Vulkan frame mapped from VAAPI, shows (none for any other frame).
///
/// # Safety
/// `frame` is a live AVFrame.
pub unsafe fn import_of(frame: *const AVFrame) -> Option<ImportRef> {
    // SAFETY: Caller guarantees `frame` is a live AVFrame.
    let key = unsafe { (*frame).data[0] as usize };
    registry().lock().unwrap_or_else(|e| e.into_inner()).get(&key)?.upgrade().map(ImportRef)
}

/// What a mapped frame of a kept import holds (its `buf[0]`'s opaque): its VAAPI picture, so the
/// surface is the presenter's until the frame is freed, and the import.
struct Lent {
    source: *mut AVFrame,
    import: Arc<CachedImport>,
}

impl Drop for Lent {
    fn drop(&mut self) {
        // SAFETY: The import's frame and our own reference to the picture.
        unsafe {
            // `Planes` keeps a picture until its copy is done, so this does not wait; a picture
            // freed earlier (its reference could not be kept) waits for the copy, as FFmpeg's
            // own unmap does, before VA-API may decode into the surface again.
            if !self.import.vulkan.wait(&frame_now(self.import.frame)) {
                note("a mapped VAAPI picture's copy did not finish; its surface goes back to the decoder anyway");
            }
            // Release after `frame_now` and semaphore wait finish so `SurfaceImports::map` never
            // mutates `import.frame` concurrently with this drop.
            self.import.lent.fetch_sub(1, Ordering::Release);
            av_frame_free(&mut self.source);
        }
    }
}

unsafe extern "C" fn give_back(opaque: *mut c_void, _data: *mut u8) {
    // SAFETY: `opaque` was created with `Box::into_raw(Box::new(Lent { .. }))` in `lend`.
    unsafe { drop(Box::from_raw(opaque.cast::<Lent>())) };
}

/// The imports of the surfaces of the pool pictures come from now (`SurfaceCache`), and the
/// renderer's device they are made on.
pub struct SurfaceImports {
    vulkan: Arc<ImportDevice>,
    cache: SurfaceCache<Arc<CachedImport>>,
    /// Monotonic generation ID of the current surface pool.
    pool_id: u64,
    /// The frames context whose surfaces the cache holds imports of, kept alive with it so
    /// no other pool takes its address (the cache's key).
    _pool: FramesRef,
    /// `dmabuf::export`'s, which only the OpenGL import sets.
    decline: Arc<AtomicBool>,
    /// New imports are made to be sampled where the driver takes them so (`SAMPLE_ENVIRONMENT`).
    sample: bool,
}

impl SurfaceImports {
    /// The imports for VAAPI pictures on the renderer `gpu`, unless `NIGHTJAR_DMABUF_CACHE=0`
    /// or its device cannot be loaded; which path the pictures take goes to the log.
    ///
    /// # Safety
    /// As `ImportDevice::of`.
    pub(super) unsafe fn start(gpu: *mut SDL_GPUDevice) -> Option<Self> {
        if !dmabuf::caching() {
            note(&format!("VAAPI pictures are imported into Vulkan anew for every picture: {}=0", dmabuf::CACHE_ENVIRONMENT));
            return None;
        }
        // SAFETY: Caller guarantees `gpu` is a live SDL GPU device with Vulkan sharing properties.
        match unsafe { ImportDevice::of(gpu) } {
            Ok(vulkan) => {
                note("VAAPI pictures are imported into Vulkan once per decoder surface, kept while the pool lasts");
                Some(Self {
                    vulkan: Arc::new(vulkan),
                    cache: SurfaceCache::new(CACHE_LIMIT),
                    pool_id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
                    _pool: FramesRef::none(),
                    decline: Arc::new(AtomicBool::new(false)),
                    sample: sample_switched_on(std::env::var_os(SAMPLE_ENVIRONMENT).as_deref()),
                })
            }
            Err(why) => {
                note(&format!("VAAPI pictures are imported into Vulkan anew for every picture: {why}"));
                None
            }
        }
    }

    /// Maps the two-plane 4:2:0 or single-layer 4:4:4 VAAPI picture `source` into `target`, an
    /// empty frame, as a frame of `frames` (`VaapiMap`'s, marked `MAPPED`) whose images are the
    /// surface's kept import, made now if the surface has none. True when it was kept. On an
    /// error `target` is empty again.
    ///
    /// # Safety
    /// `source` is a live VAAPI frame, `target` an empty one, `frames` a live Vulkan frames
    /// context on the renderer's device.
    pub(super) unsafe fn map(
        &mut self,
        source: *const AVFrame,
        target: *mut AVFrame,
        frames: *mut AVBufferRef,
        ten_bit: bool,
        interleaved: bool,
    ) -> Result<bool, String> {
        // SAFETY: Caller guarantees `source`, `target`, and `frames` are live FFmpeg objects as documented.
        unsafe {
            // Syncs the surface: the decode is done before any copy reads it.
            let export = dmabuf::export(source, &self.decline)?;
            let generation = export.generation();
            // Another pool or size: its surfaces are other buffers. The old imports go once no
            // mapped frame uses them.
            let (changed, gone) = self.cache.retarget(generation);
            drop(gone);
            if changed {
                self._pool = FramesRef::of(export.frames());
                self.pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
            }
            let (import, cached) = match self.cache.get(export.surface()) {
                Some(import) if can_reuse_cached_import(import.lent.load(Ordering::Acquire)) => {
                    (import.clone(), true)
                }
                Some(_) => {
                    // Duplicate live reference to the same VA-API surface (e.g. AV1
                    // `show_existing_frame`): allocate an uncached copy-only import instead of
                    // mutating the still-lent `AVVkFrame` across threads.
                    let import = Arc::new(CachedImport::new(
                        &self.vulkan,
                        export.descriptor()?,
                        generation.width,
                        generation.height,
                        ten_bit,
                        interleaved,
                        false,
                        self.pool_id,
                    )?);
                    (import, false)
                }
                None => {
                    let import = Arc::new(CachedImport::new(
                        &self.vulkan,
                        export.descriptor()?,
                        generation.width,
                        generation.height,
                        ten_bit,
                        interleaved,
                        self.sample,
                        self.pool_id,
                    )?);
                    registry().lock().unwrap_or_else(|e| e.into_inner()).insert(import.frame as usize, Arc::downgrade(&import));
                    drop(self.cache.insert(export.surface(), import.clone()));
                    (import, false)
                }
            };
            // The exported descriptors close here; the imports hold their own.
            drop(export);
            // A cache hit (verified `lent == 0` with Acquire ordering) is readied for reuse;
            // a newly created import already executed its map-time transition inside
            // `CachedImport::new` and is stored in GENERAL, so its first acquire claims
            // the layout the image is actually in, as they all do.
            if cached {
                ready_for_reuse(&mut frame_fields(import.frame));
            }
            lend(target, source, frames, import)?;
            Ok(cached)
        }
    }
}

/// Makes `target` a Vulkan frame of `frames` showing `import`'s images, holding `source` and
/// the import until it is freed (`Lent`).
///
/// # Safety
/// As `SurfaceImports::map`.
unsafe fn lend(target: *mut AVFrame, source: *const AVFrame, frames: *mut AVBufferRef, import: Arc<CachedImport>) -> Result<(), String> {
    // SAFETY: Caller guarantees `target`, `source`, and `frames` are valid per `SurfaceImports::map`.
    unsafe {
        let held = av_frame_clone(source);
        if held.is_null() {
            return Err("the VAAPI picture cannot be referenced (out of memory)".into());
        }
        let vkf = import.frame;
        import.lent.fetch_add(1, Ordering::AcqRel);
        let opaque = Box::into_raw(Box::new(Lent { source: held, import }));
        let buffer = av_buffer_create(vkf.cast(), StructLayout::linked().frame_size(), Some(give_back), opaque.cast(), 0);
        if buffer.is_null() {
            drop(Box::from_raw(opaque));
            return Err("FFmpeg cannot allocate the mapped picture's buffer".into());
        }
        (*target).buf[0] = buffer;
        (*target).data[0] = vkf.cast();
        (*target).format = AV_PIX_FMT_VULKAN;
        (*target).width = (*source).width;
        (*target).height = (*source).height;
        (*target).hw_frames_ctx = av_buffer_ref(frames);
        if (*target).hw_frames_ctx.is_null() {
            av_frame_unref(target);
            return Err("FFmpeg cannot reference the Vulkan frames context".into());
        }
        Ok(())
    }
}

/// Test-only: copies plane `plane` (0, luma, or 1, chroma, of a two-plane 4:2:0 import) of
/// `import`'s image straight to a tightly packed host buffer (the plane's own extent, samples
/// a row interleaved as the layer holds them, 1 or 2 bytes a sample), bypassing the presenter's
/// plane copy and draw, so `stream::vulkan_tests_unix` can tell a wrong import layout from wrong
/// pixels downstream of it. A mapped import holds one image per layer, so plane 1 is `img[1]`
/// copied with the COLOR aspect at its layer extent, as the presenter's separate-plane copy
/// path copies it (`Planes::record_and_submit`). The image is acquired and released back to
/// VA-API as the presenter's copy acquires and releases it (`sample_state::acquire`/`release`),
/// and the frame's stored layout is left at the release's GENERAL, across the fence wait. The
/// AVVkFrame semaphores are not touched: the surface was synced on export and this runs on the
/// test's thread.
#[cfg(test)]
pub(crate) unsafe fn diagnostic_plane0(import: &ImportRef, gpu: *mut SDL_GPUDevice, ten_bit: bool, plane: usize) -> Result<Vec<u8>, String> {
    // SAFETY: Caller guarantees `gpu` is the renderer's live SDL GPU device and `import`'s
    // picture is not being copied or sampled concurrently (the mapped test's own thread).
    unsafe {
        let sdl = SdlVulkan::of_device(gpu)?;
        let instance = ash::Instance::load(
            &ash::StaticFn {
                get_instance_proc_addr: zero_copy::get_instance_proc_addr()?,
            },
            sdl.instance,
        );
        let device = ash::Device::load(instance.fp_v1_0(), sdl.device);
        if plane > 1 {
            return Err(format!("the diagnostic plane {plane} does not exist"));
        }
        let (width, height) = import.size();
        // The layer's own extent (`layer_extent`/`Planes::plane_size`): luma at the picture
        // size, chroma at half of it, rounded up, with both chroma components interleaved.
        let (extent_width, extent_height) = if plane == 0 {
            (width, height)
        } else {
            (width.div_ceil(2), height.div_ceil(2))
        };
        let components = if plane == 0 { 1 } else { 2 };
        let row_bytes = extent_width as usize * components * if ten_bit { 2 } else { 1 };
        let size = row_bytes * extent_height as usize;
        let now = frame_now(import.0.frame);
        let image = now.img[plane];
        if image == vk::Image::null() {
            return Err(format!("the import has no plane-{plane} image"));
        }
        let external = now.queue_family[plane] == vk::QUEUE_FAMILY_EXTERNAL;
        let (src_queue, dst_queue) = if external {
            (vk::QUEUE_FAMILY_EXTERNAL, sdl.family)
        } else {
            (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
        };
        let after_layout = if external { vk::ImageLayout::GENERAL } else { vk::ImageLayout::TRANSFER_SRC_OPTIMAL };
        let pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(sdl.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .map_err(|e| format!("a diagnostic command pool cannot be created ({e})"))?;
        let commands = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )
            .map_err(|e| format!("a diagnostic command buffer cannot be allocated ({e})"))?[0];
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
            .map_err(|e| format!("a diagnostic fence cannot be created ({e})"))?;
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default().size(size as u64).usage(vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("a diagnostic staging buffer cannot be created ({e})"))?;
        let requirements = device.get_buffer_memory_requirements(buffer);
        let memory_types = instance.get_physical_device_memory_properties(sdl.physical_device);
        let usable = |index: &usize| requirements.memory_type_bits & (1 << index) != 0;
        let kind = (0..memory_types.memory_type_count as usize)
            .filter(usable)
            .find(|&index| {
                memory_types.memory_types[index]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
            })
            .ok_or("no host-visible coherent memory type holds the diagnostic staging buffer")?;
        let memory = device
            .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(kind as u32), None)
            .map_err(|e| format!("diagnostic staging memory cannot be allocated ({e})"))?;
        device.bind_buffer_memory(buffer, memory, 0).map_err(|e| format!("diagnostic staging memory cannot be bound ({e})"))?;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        device.wait_for_fences(&[fence], true, COPY_WAIT.as_nanos() as u64).map_err(|e| format!("waiting for the diagnostic fence failed ({e})"))?;
        device.reset_fences(&[fence]).map_err(|e| format!("the diagnostic fence cannot be reset ({e})"))?;
        device.reset_command_buffer(commands, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("the diagnostic command buffer cannot be reset ({e})"))?;
        device
            .begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
            .map_err(|e| format!("the diagnostic command buffer cannot be begun ({e})"))?;
        device.cmd_pipeline_barrier2(
            commands,
            &vk::DependencyInfo::default().image_memory_barriers(&[vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(now.access[plane])
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(now.layout[plane])
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(src_queue)
                .dst_queue_family_index(dst_queue)
                .image(image)
                .subresource_range(range)]),
        );
        device.cmd_copy_image_to_buffer(
            commands,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            buffer,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: extent_width, height: extent_height, depth: 1 })],
        );
        device.cmd_pipeline_barrier2(
            commands,
            &vk::DependencyInfo::default().image_memory_barriers(&[vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(after_layout)
                .src_queue_family_index(dst_queue)
                .dst_queue_family_index(src_queue)
                .image(image)
                .subresource_range(range)]),
        );
        device.end_command_buffer(commands).map_err(|e| format!("the diagnostic command buffer cannot be ended ({e})"))?;
        let buffers = [commands];
        let submit = vk::SubmitInfo::default().command_buffers(&buffers);
        SDL_LockMutex(sdl.lock);
        let submitted = device.queue_submit(sdl.queue, &[submit], fence);
        SDL_UnlockMutex(sdl.lock);
        submitted.map_err(|e| format!("the diagnostic copy cannot be submitted ({e})"))?;
        device.wait_for_fences(&[fence], true, COPY_WAIT.as_nanos() as u64).map_err(|e| format!("the diagnostic copy did not finish ({e})"))?;
        frame_fields(import.0.frame).layout[plane] = after_layout;
        let mapped = device.map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty()).map_err(|e| format!("diagnostic staging memory cannot be mapped ({e})"))?;
        let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), size).to_vec();
        device.unmap_memory(memory);
        device.free_memory(memory, None);
        device.destroy_buffer(buffer, None);
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn import_device_stays_send_and_sync_for_its_arc() {
        // `SurfaceImports` and every `CachedImport` hold the device in an `Arc`, shared
        // across threads: it must stay `Send`+`Sync` (clippy's `arc_with_non_send_sync`
        // fires on the `Arc::new` in `SurfaceImports::start` otherwise).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::ImportDevice>();
        assert_send_sync::<std::sync::Arc<super::ImportDevice>>();
    }
}
