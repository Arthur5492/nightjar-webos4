//! VAAPI pictures without a CPU copy (Linux): the decoder thread exports each decoded surface as
//! DMA-BUFs, one layer per plane (`vaExportSurfaceHandle`), and the presenter makes an EGL image of
//! each layer and binds it to the GL texture of that plane in SDL's NV12 texture, which SDL then
//! draws as any other. Ported from moonlight-qt as Moonlight V+ ships it
//! (`EglImageFactory::exportVAImages`, `VAAPIRenderer::exportEGLImages`); SDL's testffmpeg binds the
//! images to SDL's own textures the same way. Either side failing falls back, logged once, to the
//! CPU mapping (`media::Frame::map_to_memory`).
#![cfg_attr(not(target_os = "linux"), allow(dead_code, reason = "DMA-BUF presentation is Linux-specific"))]

/// `VADRMPRIMESurfaceDescriptor` (va/va_drmcommon.h).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Descriptor {
    pub fourcc: u32,
    pub width: u32,
    pub height: u32,
    pub num_objects: u32,
    pub objects: [Object; 4],
    pub num_layers: u32,
    pub layers: [Layer; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Object {
    pub fd: i32,
    pub size: u32,
    pub drm_format_modifier: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Layer {
    pub drm_format: u32,
    pub num_planes: u32,
    pub object_index: [u32; 4],
    pub offset: [u32; 4],
    pub pitch: [u32; 4],
}

const fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*code)
}

/// The one-plane layers SDL's NV12 texture holds: luma in R8, chroma in GR88 (red U, green V).
pub const DRM_FORMAT_R8: u32 = fourcc(b"R8  ");
pub const DRM_FORMAT_GR88: u32 = fourcc(b"GR88");
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;
/// `DRM_FORMAT_MOD_LINEAR` (`fourcc_mod_code(NONE, 0)`): row-major memory, no tiling.
pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;

const EGL_NONE: i32 = 0x3038;
const EGL_WIDTH: i32 = 0x3057;
const EGL_HEIGHT: i32 = 0x3056;
const EGL_TRUE: i32 = 1;
const EGL_IMAGE_PRESERVED_KHR: i32 = 0x30D2;
const EGL_LINUX_DRM_FOURCC_EXT: i32 = 0x3271;
const EGL_DMA_BUF_PLANE0_FD_EXT: i32 = 0x3272;
const EGL_DMA_BUF_PLANE0_OFFSET_EXT: i32 = 0x3273;
const EGL_DMA_BUF_PLANE0_PITCH_EXT: i32 = 0x3274;
const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: i32 = 0x3443;
const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: i32 = 0x3444;

/// Checks that `descriptor` is an NV12 picture exported as separate layers: R8 luma, then GR88
/// chroma, one plane each, in objects it lists.
pub fn check_nv12_layers(descriptor: &Descriptor) -> Result<(), String> {
    if descriptor.num_layers != 2 || descriptor.num_objects == 0 || descriptor.num_objects > 4 {
        return Err(format!("the export has {} layers in {} objects, not NV12's two planes", descriptor.num_layers, descriptor.num_objects));
    }
    for (index, (layer, wanted)) in descriptor.layers.iter().zip([DRM_FORMAT_R8, DRM_FORMAT_GR88]).enumerate() {
        if layer.drm_format != wanted || layer.num_planes != 1 {
            return Err(format!(
                "layer {index} is {} with {} planes, not {}",
                fourcc_name(layer.drm_format),
                layer.num_planes,
                fourcc_name(wanted)
            ));
        }
        if layer.object_index[0] >= descriptor.num_objects {
            return Err(format!("layer {index} names object {} of {}", layer.object_index[0], descriptor.num_objects));
        }
    }
    Ok(())
}

/// Stack-allocated `eglCreateImageKHR` attribute list (at most 18 key/value ints plus `EGL_NONE`).
#[derive(Clone, Copy, Debug)]
pub struct LayerAttributes { values: [i32; 21], len: usize }
impl std::ops::Deref for LayerAttributes {
    type Target = [i32];
    fn deref(&self) -> &[i32] { &self.values[..self.len] }
}

/// The `eglCreateImageKHR` attributes of layer `index` of an NV12 picture of `width` x `height`:
/// chroma is half size, rounded up as SDL sizes its chroma texture. The modifier goes along when
/// EGL takes modifiers and the driver named one (a tiled surface read as linear is garbage).
pub fn layer_attributes(descriptor: &Descriptor, index: usize, width: u32, height: u32, modifiers: bool) -> LayerAttributes {
    let layer = &descriptor.layers[index];
    let object = &descriptor.objects[layer.object_index[0] as usize];
    let (w, h) = if index == 0 { (width, height) } else { (width.div_ceil(2), height.div_ceil(2)) };
    let mut values = [
        EGL_LINUX_DRM_FOURCC_EXT, layer.drm_format as i32, EGL_WIDTH, w as i32, EGL_HEIGHT, h as i32,
        EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_DMA_BUF_PLANE0_FD_EXT, object.fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT, layer.offset[0] as i32, EGL_DMA_BUF_PLANE0_PITCH_EXT, layer.pitch[0] as i32,
        EGL_NONE, 0, 0, 0, 0, 0, 0,
    ];
    let mut len = 14;
    if modifiers && object.drm_format_modifier != DRM_FORMAT_MOD_INVALID {
        values[14..18].copy_from_slice(&[
            EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT, (object.drm_format_modifier & 0xffff_ffff) as u32 as i32,
            EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT, (object.drm_format_modifier >> 32) as u32 as i32,
        ]);
        len = 18;
    }
    values[len] = EGL_NONE;
    LayerAttributes { values, len: len + 1 }
}

/// How one exported layer may enter Vulkan (`vulkan_video::imports`): copied into the
/// presenter's planes, or sampled where the decoder wrote it. A layer split from a
/// multi-layer descriptor whose modifier is non-linear (or multi-plane for the whole
/// picture) is instead imported as its own [`DRM_FORMAT_MOD_LINEAR`] explicit-layout
/// image and copied (`LinearExplicit`): see [`modifier_layer_import`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerImport {
    Copy,
    Sample,
    LinearExplicit,
}

/// What the driver lists for one DRM modifier in one Vulkan format
/// (`VkDrmFormatModifierPropertiesEXT`): its memory-plane count and tiling features,
/// or [`ModifierProperties::UNLISTED`] when it lists no such modifier for the format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModifierProperties {
    pub plane_count: Option<u32>,
    pub transfer_src: bool,
    pub sampled_image: bool,
}

impl ModifierProperties {
    /// The driver lists no such modifier for the format.
    pub const UNLISTED: Self = Self { plane_count: None, transfer_src: false, sampled_image: false };
}

/// Whether a layer exported in `descriptor_modifier` may be imported as a Vulkan
/// explicit-modifier image in `import_modifier` ([`ExplicitImport::modifier`]), and
/// whether in place: `import_properties` is what the driver lists for
/// `import_modifier` in the layer's Vulkan format (`ModifierProperties`: plane
/// count, `transfer_src` and `sampled_image` tiling features).
///
/// A descriptor describing several layers (`separate_layers`, e.g. NV12's R8 and GR88)
/// names one modifier for the whole picture — for Intel Y-tiling a two-memory-plane
/// modifier of the multiplane NV12 format — while each layer becomes its own image.
/// Creating that image with the descriptor modifier (FFmpeg 7.1's
/// `vulkan_map_from_drm_frame_desc`, per layer) makes ANV/iHD misplace the GR88
/// layer's data: its samples land at even byte positions, their complements at the
/// odd ones (the mapped-VAAPI diagnostic). Such a split layer therefore takes
/// [`LayerImport::LinearExplicit`]: `DRM_FORMAT_MOD_LINEAR` with the layer's own
/// explicit offset/pitch, which ANV honors exactly, refused visibly when the driver
/// does not list the linear modifier (or cannot transfer from it) for the format.
/// The descriptor modifier's own listing is then irrelevant — it is not used to
/// create the image — and the layer is copied, never sampled in place. A linear
/// descriptor, and a single-layer descriptor (whose image is the whole surface, so
/// its modifier describes that image), keep the descriptor modifier: a modifier
/// with more memory planes (an auxiliary/CCS plane) cannot be described from a
/// one-plane layout and is refused (the caller falls back visibly), and sampling
/// in place is taken only where verified: an Intel-tiled surface (vendor 1, any
/// non-linear token: Y-tile, Tile4) is copied instead, because the mapped-VAAPI
/// picture test on ANV/iHD reads black and sampled-in-place is the one presenter
/// route FFmpeg's own mapped frames never take (they are copied).
pub fn modifier_layer_import(
    descriptor_modifier: u64,
    import_modifier: u64,
    separate_layers: bool,
    import_properties: ModifierProperties,
    want_sampled: bool,
) -> Result<LayerImport, String> {
    if descriptor_modifier == DRM_FORMAT_MOD_INVALID {
        return Err("the driver named no DRM format modifier for the layer".into());
    }
    if separate_layers && descriptor_modifier != DRM_FORMAT_MOD_LINEAR {
        if import_modifier != DRM_FORMAT_MOD_LINEAR {
            return Err(format!("a separate layer of a modifier {descriptor_modifier:#x} picture is imported linear-explicit, not as modifier {import_modifier:#x}"));
        }
        return match import_properties.plane_count {
            None => Err(format!(
                "the driver does not list the linear modifier for the layer's Vulkan format, which a separate layer of descriptor modifier {descriptor_modifier:#x} needs"
            )),
            Some(1) => {
                if import_properties.transfer_src {
                    Ok(LayerImport::LinearExplicit)
                } else {
                    Err("the driver does not transfer from linear-modifier images".into())
                }
            }
            Some(planes) => Err(format!("the linear modifier has {planes} memory planes, but a separate layer carries one plane's layout")),
        };
    }
    if import_modifier != descriptor_modifier {
        return Err(format!("import modifier {import_modifier:#x} does not match descriptor modifier {descriptor_modifier:#x}"));
    }
    match import_properties.plane_count {
        None => Err(format!("the driver does not list modifier {descriptor_modifier:#x} for the layer's Vulkan format")),
        Some(1) => {
            if !import_properties.transfer_src {
                return Err(format!("the driver does not transfer from modifier {descriptor_modifier:#x} images"));
            }
            let intel_tiled = descriptor_modifier != DRM_FORMAT_MOD_LINEAR && descriptor_modifier >> 56 == 1;
            Ok(if want_sampled && import_properties.sampled_image && !intel_tiled {
                LayerImport::Sample
            } else {
                LayerImport::Copy
            })
        }
        Some(planes) => Err(format!("modifier {descriptor_modifier:#x} has {planes} memory planes, but a separate-layer descriptor carries one plane's layout")),
    }
}

/// One layer's explicit Vulkan import plan (`vulkan_video::imports`): one image with one
/// memory plane at the descriptor's offset and pitch for the layer's plane 0
/// (`va_drmcommon.h`'s `layers[].pitch[plane]`, the values FFmpeg's VAAPI-to-DRM export
/// copies verbatim), created with the one modifier in `modifiers` — never a list the
/// driver chooses among (`VkImageDrmFormatModifierListCreateInfoEXT` is not used). For a
/// descriptor with several layers and a non-linear modifier (kept in
/// `descriptor_modifier`) that modifier is [`DRM_FORMAT_MOD_LINEAR`]: the descriptor's
/// modifier describes the whole multi-layer picture, not a separate per-layer image
/// (FFmpeg 7.1's `vulkan_map_from_drm_frame_desc` nevertheless creates each layer with
/// `desc->objects[0].format_modifier`, which ANV/iHD misplaces for the GR88 layer —
/// see `modifier_layer_import`). A single-layer descriptor keeps its object's
/// modifier, as that image is the whole surface. The caller still exact-matches
/// `modifiers[0]` (the linear modifier, for a split layer) against the driver's
/// modifier properties for the format (`modifier_layer_import`); refusing here is for
/// a descriptor that cannot describe one plane: a multi-plane layer, a layer naming
/// no listed object, or no modifier named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExplicitImport {
    pub object_index: usize,
    /// The one modifier the image is created with: the layer's object's, or
    /// [`DRM_FORMAT_MOD_LINEAR`] for a separate layer of a non-linear multi-layer
    /// descriptor.
    pub modifiers: [u64; 1],
    /// The layer's object's own DRM format modifier, as named by the descriptor.
    pub descriptor_modifier: u64,
    /// Memory planes the explicit layout describes: a separate layer's one plane.
    pub plane_count: u32,
    pub offset: u64,
    pub pitch: u64,
}

impl ExplicitImport {
    pub fn modifier(&self) -> u64 {
        self.modifiers[0]
    }
}

/// `descriptor`'s layer `index` as an [`ExplicitImport`], or why it has no one-plane layout.
pub fn explicit_import(descriptor: &Descriptor, index: usize) -> Result<ExplicitImport, String> {
    if index >= descriptor.layers.len() || index >= descriptor.num_layers as usize {
        return Err(format!("layer {index} is not one of the export's {} layers", descriptor.num_layers));
    }
    let layer = &descriptor.layers[index];
    if layer.num_planes != 1 {
        return Err(format!("layer {index} has {} planes, not the one plane a separate-layer descriptor carries", layer.num_planes));
    }
    let object_index = layer.object_index[0] as usize;
    if object_index >= descriptor.objects.len() || object_index >= descriptor.num_objects as usize {
        return Err(format!("layer {index} names object {object_index} of {}", descriptor.num_objects));
    }
    let modifier = descriptor.objects[object_index].drm_format_modifier;
    if modifier == DRM_FORMAT_MOD_INVALID {
        return Err("the driver named no DRM format modifier for the layer".into());
    }
    // One of several layers, under the picture's one non-linear modifier: a separate
    // per-layer image takes the linear modifier with this layer's explicit layout
    // (`modifier_layer_import`'s `LinearExplicit`), not the whole picture's modifier.
    let import_modifier = if descriptor.num_layers > 1 && modifier != DRM_FORMAT_MOD_LINEAR {
        DRM_FORMAT_MOD_LINEAR
    } else {
        modifier
    };
    Ok(ExplicitImport {
        object_index,
        modifiers: [import_modifier],
        descriptor_modifier: modifier,
        plane_count: 1,
        offset: u64::from(layer.offset[0]),
        pitch: u64::from(layer.pitch[0]),
    })
}

#[cfg(test)]
mod modifier_import_tests {
    use super::*;

    /// `I915_FORMAT_MOD_Y_TILED` (`fourcc_mod_code(INTEL, 2)`).
    const INTEL_Y_TILED: u64 = (1 << 56) | 2;
    /// An AMD-vendor tiled modifier (vendor 2).
    const AMD_TILED: u64 = (2 << 56) | 0x8020;

    fn listed(plane_count: u32, transfer_src: bool, sampled_image: bool) -> ModifierProperties {
        ModifierProperties { plane_count: Some(plane_count), transfer_src, sampled_image }
    }

    #[test]
    fn modifier_layer_import_refuses_what_a_separate_layer_cannot_describe() {
        assert!(
            modifier_layer_import(DRM_FORMAT_MOD_INVALID, DRM_FORMAT_MOD_INVALID, false, listed(1, true, true), true).is_err(),
            "no modifier named"
        );
        assert!(
            modifier_layer_import(INTEL_Y_TILED, INTEL_Y_TILED, false, ModifierProperties::UNLISTED, true).is_err(),
            "descriptor modifier not listed for the format (single-layer import)"
        );
        assert!(
            modifier_layer_import(INTEL_Y_TILED, INTEL_Y_TILED, false, listed(2, true, true), false).is_err(),
            "auxiliary plane with no layout in the descriptor (single-layer import)"
        );
        assert!(
            modifier_layer_import(DRM_FORMAT_MOD_LINEAR, DRM_FORMAT_MOD_LINEAR, true, listed(1, false, true), false).is_err(),
            "no transfer out of the image"
        );
        assert!(
            modifier_layer_import(INTEL_Y_TILED, DRM_FORMAT_MOD_LINEAR, true, ModifierProperties::UNLISTED, false).is_err(),
            "the linear modifier a split layer needs is not listed for the format"
        );
        assert!(
            modifier_layer_import(INTEL_Y_TILED, DRM_FORMAT_MOD_LINEAR, true, listed(1, false, true), false).is_err(),
            "no transfer out of a linear-modifier image"
        );
        assert!(
            modifier_layer_import(INTEL_Y_TILED, DRM_FORMAT_MOD_LINEAR, true, listed(2, true, true), false).is_err(),
            "a linear modifier with several memory planes cannot describe one separate layer"
        );
        assert!(
            modifier_layer_import(INTEL_Y_TILED, DRM_FORMAT_MOD_LINEAR, false, listed(1, true, true), false).is_err(),
            "linear-explicit is only for a layer split from a multi-layer descriptor"
        );
    }

    /// `Descriptor` is handed to libva's `vaExportSurfaceHandle` as a
    /// `VADRMPRIMESurfaceDescriptor` (va_drmcommon.h): the field order below is that struct's,
    /// so a swapped `offset`/`pitch` (or a wrong layer stride) would silently read garbage
    /// plane layouts where they are consumed (`layer_attributes`, `layer_layout`).
    #[test]
    fn descriptor_layout_is_va_drmcommon_s() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(Object, fd), 0);
        assert_eq!(offset_of!(Object, size), 4);
        assert_eq!(offset_of!(Object, drm_format_modifier), 8);
        assert_eq!(std::mem::size_of::<Object>(), 16);
        assert_eq!(offset_of!(Layer, drm_format), 0);
        assert_eq!(offset_of!(Layer, num_planes), 4);
        assert_eq!(offset_of!(Layer, object_index), 8);
        assert_eq!(offset_of!(Layer, offset), 24);
        assert_eq!(offset_of!(Layer, pitch), 40);
        assert_eq!(std::mem::size_of::<Layer>(), 56);
        assert_eq!(offset_of!(Descriptor, fourcc), 0);
        assert_eq!(offset_of!(Descriptor, width), 4);
        assert_eq!(offset_of!(Descriptor, height), 8);
        assert_eq!(offset_of!(Descriptor, num_objects), 12);
        assert_eq!(offset_of!(Descriptor, objects), 16);
        assert_eq!(offset_of!(Descriptor, num_layers), 80);
        assert_eq!(offset_of!(Descriptor, layers), 84);
    }

    #[test]
    fn modifier_layer_import_samples_only_where_verified() {
        // A single-layer (or linear) descriptor imports in its own modifier.
        let own = |modifier: u64, properties: ModifierProperties, want_sampled: bool| {
            modifier_layer_import(modifier, modifier, false, properties, want_sampled).unwrap()
        };
        assert_eq!(own(DRM_FORMAT_MOD_LINEAR, listed(1, true, true), true), LayerImport::Sample, "linear, sampled, wanted");
        assert_eq!(own(INTEL_Y_TILED, listed(1, true, true), true), LayerImport::Copy, "Intel-tiled on ANV/iHD: copied, never sampled in place");
        assert_eq!(own(AMD_TILED, listed(1, true, true), true), LayerImport::Sample, "AMD-tiled: sampled as before");
        assert_eq!(own(DRM_FORMAT_MOD_LINEAR, listed(1, true, false), true), LayerImport::Copy, "the driver does not sample it");
        assert_eq!(own(DRM_FORMAT_MOD_LINEAR, listed(1, true, true), false), LayerImport::Copy, "the caller does not want sampling");
    }

    #[test]
    fn modifier_layer_import_splits_nonlinear_descriptors_onto_linear_explicit() {
        // The NUC shape: separate R8/GR88 layers under Intel Y-tiled, a two-memory-plane
        // modifier of the multiplane NV12 format. Each separate image is imported with
        // the linear modifier and the layer's explicit layout, copied (never sampled
        // in place, as Intel-tiled routing already was) whenever the driver lists
        // linear for the layer's format with transfer out of it.
        for want_sampled in [true, false] {
            assert_eq!(
                modifier_layer_import(INTEL_Y_TILED, DRM_FORMAT_MOD_LINEAR, true, listed(1, true, true), want_sampled).unwrap(),
                LayerImport::LinearExplicit,
                "split Intel-tiled layer: linear-explicit, copied"
            );
            assert_eq!(
                modifier_layer_import(AMD_TILED, DRM_FORMAT_MOD_LINEAR, true, listed(1, true, true), want_sampled).unwrap(),
                LayerImport::LinearExplicit,
                "split AMD-tiled layer: linear-explicit, copied"
            );
        }
        // A linear descriptor split into layers stays a plain linear import.
        assert_eq!(
            modifier_layer_import(DRM_FORMAT_MOD_LINEAR, DRM_FORMAT_MOD_LINEAR, true, listed(1, true, true), true).unwrap(),
            LayerImport::Sample,
            "split linear layer: sampled where verified"
        );
    }

    /// The NUC iHD export (128x128 NV12, one object): luma at offset 0, chroma at 16384, both
    /// pitches 128 (bytes a row: 128 R8 samples, 64 GR88 samples), the object's modifier
    /// `fourcc_mod_code(INTEL, 2)` (Y-tiling), the token the driver named.
    fn nuc_descriptor() -> Descriptor {
        let mut descriptor = Descriptor {
            fourcc: fourcc(b"NV12"),
            width: 128,
            height: 128,
            num_objects: 1,
            num_layers: 2,
            ..Default::default()
        };
        descriptor.objects[0] = Object { fd: 7, size: 24576, drm_format_modifier: 0x0100_0000_0000_0002 };
        descriptor.layers[0] = Layer {
            drm_format: DRM_FORMAT_R8,
            num_planes: 1,
            object_index: [0, 0, 0, 0],
            offset: [0, 0, 0, 0],
            pitch: [128, 0, 0, 0],
        };
        descriptor.layers[1] = Layer {
            drm_format: DRM_FORMAT_GR88,
            num_planes: 1,
            object_index: [0, 0, 0, 0],
            offset: [16384, 0, 0, 0],
            pitch: [128, 0, 0, 0],
        };
        descriptor
    }

    #[test]
    fn explicit_import_is_linear_explicit_for_the_split_nuc_descriptor_at_the_layers_layouts() {
        let descriptor = nuc_descriptor();
        let chroma = explicit_import(&descriptor, 1).unwrap();
        assert_eq!(chroma.modifiers, [DRM_FORMAT_MOD_LINEAR], "a separate layer of a non-linear multi-layer descriptor: linear, no driver list");
        assert_eq!(chroma.modifier(), DRM_FORMAT_MOD_LINEAR);
        assert_eq!(chroma.descriptor_modifier, 0x0100_0000_0000_0002, "the descriptor's Intel Y-tiled modifier, kept for routing/diagnostics");
        assert_eq!(chroma.plane_count, 1);
        assert_eq!((chroma.object_index, chroma.offset, chroma.pitch), (0, 16384, 128));
        let luma = explicit_import(&descriptor, 0).unwrap();
        assert_eq!(luma.modifiers, chroma.modifiers, "one object: both separate layers are linear-explicit");
        assert_eq!(luma.descriptor_modifier, chroma.descriptor_modifier);
        assert_eq!((luma.offset, luma.pitch), (0, 128));
    }

    #[test]
    fn explicit_import_keeps_the_descriptors_modifier_when_it_describes_the_image() {
        // A single-layer descriptor (4:4:4 interleaved): its image is the whole
        // surface, so the descriptor's modifier describes it and is kept.
        let mut descriptor = nuc_descriptor();
        descriptor.num_layers = 1;
        let plan = explicit_import(&descriptor, 0).unwrap();
        assert_eq!(plan.modifiers, [0x0100_0000_0000_0002], "single layer: the descriptor's modifier");
        assert_eq!(plan.descriptor_modifier, plan.modifier());

        // A multi-layer linear descriptor is already linear.
        let mut descriptor = nuc_descriptor();
        descriptor.objects[0].drm_format_modifier = DRM_FORMAT_MOD_LINEAR;
        let plan = explicit_import(&descriptor, 1).unwrap();
        assert_eq!(plan.modifiers, [DRM_FORMAT_MOD_LINEAR]);
        assert_eq!(plan.descriptor_modifier, DRM_FORMAT_MOD_LINEAR);
        assert_eq!((plan.offset, plan.pitch), (16384, 128));
    }

    #[test]
    fn explicit_import_refuses_what_a_separate_layer_cannot_describe() {
        let mut descriptor = nuc_descriptor();
        descriptor.layers[1].num_planes = 2;
        assert!(explicit_import(&descriptor, 1).is_err(), "two planes have layouts this plan does not carry");

        let mut descriptor = nuc_descriptor();
        descriptor.layers[1].object_index[0] = 1;
        assert!(explicit_import(&descriptor, 1).is_err(), "layer names an object the export does not list");

        let mut descriptor = nuc_descriptor();
        descriptor.objects[0].drm_format_modifier = DRM_FORMAT_MOD_INVALID;
        assert!(explicit_import(&descriptor, 1).is_err(), "no modifier named");

        assert!(explicit_import(&nuc_descriptor(), 2).is_err(), "no such layer");
    }
}

fn fourcc_name(code: u32) -> String {
    let bytes = code.to_le_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        String::from_utf8_lossy(&bytes).trim_end().to_owned()
    } else {
        format!("{code:#010x}")
    }
}

/// The SDL renderers whose NV12 textures take imported planes: only the OpenGL one, which picks
/// the red-green chroma shader (`SDL_RENDER_OPENGL_NV12_RG_SHADER`) once, when it makes the
/// texture. OpenGL ES reads that hint at every draw, so its imported chroma would be sampled as
/// luminance-alpha (alpha of GR88 is 1: a colour cast with no error).
pub fn imports_into(renderer_name: &str) -> bool {
    renderer_name == "opengl"
}

/// Zero-copy is on unless `NIGHTJAR_DMABUF=0` asks for the CPU mapping (A/B measurements).
pub fn enabled_by_environment(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|value| value != "0")
}

/// Set to 0, every VAAPI picture is exported (`vaExportSurfaceHandle`) and imported anew, as
/// before, instead of once per decoder surface: the way out should a driver mishandle imports
/// that outlive a picture. It covers the OpenGL import (`Importer`) and Vulkan's
/// (`vulkan_video::VaapiMap`).
pub const CACHE_ENVIRONMENT: &str = "NIGHTJAR_DMABUF_CACHE";

/// What `CACHE_ENVIRONMENT` asks for: imports kept per surface, unless 0.
pub fn cache_switched_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|value| value != "0")
}

/// `cache_switched_on` of the environment, read once.
pub fn caching() -> bool {
    static CACHING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHING.get_or_init(|| cache_switched_on(std::env::var_os(CACHE_ENVIRONMENT).as_deref()))
}

/// Which pool's surfaces a cache holds imports of: the frames context (its address, kept alive by
/// a reference the cache holds, so no other context can take it) and the picture size the
/// imports were made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generation {
    pub frames: usize,
    pub width: u32,
    pub height: u32,
}

/// Imports of a decoder's surfaces (`T`: EGL images, or Vulkan images and their memory), one per
/// surface id, for the surfaces of one frames context. They stay as long as the pool does, so a
/// surface the decoder hands out again is not exported or imported again; a new pool (a decoder
/// reset, another size) drops them all.
pub struct SurfaceCache<T> {
    generation: Option<Generation>,
    entries: Vec<(u32, T)>,
    limit: usize,
}

/// More entries than a pool has surfaces (FFmpeg's VAAPI pools are a few tens): the oldest go.
pub const CACHE_LIMIT: usize = 64;

impl<T> SurfaceCache<T> {
    pub fn new(limit: usize) -> Self {
        Self { generation: None, entries: Vec::new(), limit: limit.max(1) }
    }

    /// Makes the cache one of `generation`'s surfaces; the entries of another one come back, for
    /// the caller to destroy, with whether the generation changed (the caller swaps its frames
    /// context reference then).
    pub fn retarget(&mut self, generation: Generation) -> (bool, Vec<T>) {
        if self.generation == Some(generation) {
            return (false, Vec::new());
        }
        self.generation = Some(generation);
        (true, self.drain())
    }

    pub fn get(&self, surface: u32) -> Option<&T> {
        self.entries.iter().find(|(id, _)| *id == surface).map(|(_, entry)| entry)
    }

    /// Keeps `entry` for `surface`; what that surface held before and, over the limit, the oldest
    /// entries come back, for the caller to destroy.
    pub fn insert(&mut self, surface: u32, entry: T) -> Vec<T> {
        let mut gone: Vec<T> = Vec::new();
        if let Some(at) = self.entries.iter().position(|(id, _)| *id == surface) {
            gone.push(self.entries.remove(at).1);
        }
        while self.entries.len() >= self.limit {
            gone.push(self.entries.remove(0).1);
        }
        self.entries.push((surface, entry));
        gone
    }

    /// Everything, for the caller to destroy; the generation stays.
    pub fn drain(&mut self) -> Vec<T> {
        self.entries.drain(..).map(|(_, entry)| entry).collect()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// The minor of DRM render node `name`, a device path or a sysfs entry (`/dev/dri/renderD129`,
/// `renderD129`); none for any other node.
pub fn render_node_minor(name: &str) -> Option<u32> {
    name.rsplit('/').next()?.strip_prefix("renderD")?.parse().ok()
}

/// Where VAAPI opens for the OpenGL renderer, and the log line that says so. FFmpeg's default
/// device is the first render node (`nodes`, those in /dev/dri), on a hybrid PC often the
/// integrated GPU, whose tiled pictures the other GPU's EGL refuses to import, so every picture
/// would go through memory. VAAPI opens on `display`, the render node of the GPU the renderer's
/// EGL display runs on, when that is another one than the default; otherwise on the default
/// device (none), as it always has: when it is the display's GPU (every single-GPU PC), or when
/// the display's node is unknown (`display`'s error) or not among `nodes`.
pub fn display_vaapi_node(display: Result<u32, String>, nodes: &[u32]) -> (Option<u32>, String) {
    let path = |minor: u32| format!("/dev/dri/renderD{minor}");
    match display {
        Err(why) => (None, format!("VAAPI opens on the default device: the OpenGL renderer's GPU is unknown ({why})")),
        Ok(minor) if !nodes.contains(&minor) => {
            let listed: Vec<_> = nodes.iter().map(|&node| path(node)).collect();
            (None, format!("VAAPI opens on the default device: the OpenGL renderer's GPU, {}, is not among the render nodes here ({})", path(minor), listed.join(", ")))
        }
        Ok(minor) if nodes.iter().min() == Some(&minor) => {
            (None, format!("VAAPI opens on the default device {}, the OpenGL renderer's GPU", path(minor)))
        }
        Ok(minor) => (
            Some(minor),
            format!(
                "VAAPI opens on {}, the OpenGL renderer's GPU, instead of the default device {} (another GPU), so its pictures import without a copy",
                path(minor),
                nodes.iter().min().map_or_else(String::new, |&default| path(default))
            ),
        ),
    }
}

// Linux and macOS (unix): DMA-BUF export/EGL import on Linux, VideoToolbox slot stub on macOS.
#[cfg(unix)]
mod linux;
// Linux and macOS (unix): re-export platform DMA-BUF export and importer types.
#[cfg(unix)]
pub use linux::*;

#[cfg(test)]
mod tests;
