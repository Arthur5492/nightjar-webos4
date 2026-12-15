//! GPU wavelet reconstruction shader pipeline and probe for PyroWave frames.

use std::ptr;
use std::time::Instant;
use sdl3_sys::everything::*;
use super::stage_times::Stages;
use super::upscale::Pass;

/// The presenter's stages of a PyroWave picture (`Reconstruction::draw_timed`).
pub const UPLOAD_AND_PASSES: [&str; 2] = ["upload", "passes"];
pub const UPLOAD: usize = 0;
pub const PASSES: usize = 1;

pub fn probe(renderer: *mut SDL_Renderer, ten_bit: bool) -> Result<(), String> {
    let data: &[u8] = if ten_bit { include_bytes!("../../tests/fixtures/pyrowave-420-10.bin") }
        else { include_bytes!("../../tests/fixtures/pyrowave-420-8.bin") };
    let mut decoder = super::pyrowave::Decoder::new(132, 98, false)?;
    decoder.coefficients(data)?;
    let frame = decoder.coefficient_frame()?;
    unsafe {
        let target = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA64_FLOAT, SDL_TEXTUREACCESS_TARGET, 132, 98);
        if target.is_null() { return Err(crate::sdl::error()); }
        let gpu = Reconstruction::new(renderer, target, [132, 98, 160, 128, 0, 0, 5 | (u32::from(ten_bit) << 4), 1.0f32.to_bits()]);
        let mut ok = gpu.as_ref().is_some_and(|gpu| gpu.draw(renderer, target, &frame));
        let previous = SDL_GetRenderTarget(renderer);
        if ok && SDL_SetRenderTarget(renderer, target) {
            let readback = SDL_RenderReadPixels(renderer, ptr::null());
            ok = !readback.is_null();
            if ok { SDL_DestroySurface(readback); }
        } else { ok = false; }
        SDL_SetRenderTarget(renderer, previous);
        drop(gpu);
        SDL_DestroyTexture(target);
        if ok { Ok(()) } else { Err(format!("Wavelet shaders unavailable: {}", crate::sdl::error())) }
    }
}

pub struct Reconstruction {
    #[cfg(windows)]
    native: Option<super::d3d11::Filter>,
    passes: Vec<Pass>,
    textures: [*mut SDL_Texture; 2],
    parameters: [u32; 8],
    /// Tests: upload the frame to both textures, as before the single upload.
    #[cfg(test)]
    upload_both: bool,
}

impl Reconstruction {
    pub fn new(renderer: *mut SDL_Renderer, target: *mut SDL_Texture, parameters: [u32; 8]) -> Option<Self> {
        let mut result = Self {
            #[cfg(windows)]
            native: None,
            passes: Vec::new(),
            textures: [ptr::null_mut(); 2],
            parameters,
            #[cfg(test)]
            upload_both: false,
        };
        unsafe {
            for texture in &mut result.textures {
                *texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA64_FLOAT, SDL_TEXTUREACCESS_TARGET, parameters[2] as i32, parameters[3] as i32);
                if texture.is_null() { return None; }
                SDL_SetTextureBlendMode(*texture, SDL_BLENDMODE_NONE);
                SDL_SetTextureScaleMode(*texture, SDL_SCALEMODE_LINEAR);
            }
            let pairs = [(result.textures[0], result.textures[1]), (result.textures[1], result.textures[0]), (result.textures[0], target)];
            #[cfg(windows)]
            {
                let d3d = |t: *mut SDL_Texture| SDL_GetPointerProperty(SDL_GetTextureProperties(t), SDL_PROP_TEXTURE_D3D11_TEXTURE_POINTER, ptr::null_mut());
                let raw = [d3d(result.textures[0]), d3d(result.textures[1]), d3d(target)];
                if raw.iter().all(|p| !p.is_null()) {
                    let built = (|| -> windows::core::Result<super::d3d11::Filter> {
                        let mut filter = super::d3d11::Filter::compiled(raw[2], super::shader::Shader::Wavelet.filter_hlsl())?;
                        filter.bind(&[raw[0]], raw[1])?;
                        filter.bind(&[raw[1]], raw[0])?;
                        filter.bind(&[raw[0]], raw[2])?;
                        Ok(filter)
                    })();
                    result.native = built.map_err(|e| eprintln!("nightjar: GPU wavelet filter: {e}")).ok();
                    return result.native.is_some().then_some(result);
                }
            }
            for (input, output) in pairs {
                result.passes.push(Pass::new(renderer, input, output, super::shader::Shader::Wavelet)?);
            }
        }
        Some(result)
    }

    pub fn draw(&self, renderer: *mut SDL_Renderer, target: *mut SDL_Texture, frame: &crate::media::Frame) -> bool {
        self.draw_timed(renderer, target, frame, &mut Stages::new(UPLOAD_AND_PASSES))
    }

    /// Draws the frame and adds the CPU time of the upload and of submitting the passes to
    /// `stages` (the GPU runs on after the submit returns).
    pub fn draw_timed(&self, renderer: *mut SDL_Renderer, target: *mut SDL_Texture, frame: &crate::media::Frame, stages: &mut Stages<2>) -> bool {
        let info = frame.info();
        let mut parameters = self.parameters;
        unsafe {
            // Only the first texture needs the frame: the vertical pass of each level writes the
            // second one's active rectangle before the horizontal pass reads it, and the final
            // pass reads the first. Each pass writes only its active rectangle, which keeps the
            // untouched frequency bands in place instead of copying the whole picture ten times.
            let step = Instant::now();
            #[cfg(test)]
            let uploads = if self.upload_both { 2 } else { 1 };
            #[cfg(not(test))]
            let uploads = 1;
            for texture in &self.textures[..uploads] {
                if !SDL_UpdateTexture(*texture, ptr::null(), info.data[0].cast(), info.linesize[0]) { return false; }
            }
            let step = stages.lap(UPLOAD, step);
            if !SDL_FlushRenderer(renderer) { return false; }
            #[cfg(windows)]
            if let Some(native) = &self.native {
                let mut steps = [(0usize, [0u32; 8], None); 11];
                let mut i = 0;
                for level in (0..5).rev() {
                    parameters[4] = level;
                    for pass in 0..2 {
                        parameters[5] = pass as u32;
                        steps[i] = (pass, parameters, Some((parameters[2] >> level, parameters[3] >> level)));
                        i += 1;
                    }
                }
                parameters[5] = 2;
                steps[10] = (2, parameters, None);
                let ok = native.draw_batch(&steps);
                stages.add(PASSES, step);
                return ok;
            }
            for level in (0..5).rev() {
                parameters[4] = level;
                for pass in 0..2 {
                    parameters[5] = pass as u32;
                    if !self.passes[pass].draw_flushed(renderer, self.textures[pass], self.textures[1 - pass], &parameters,
                        Some((parameters[2] >> level, parameters[3] >> level))) { return false; }
                }
            }
            parameters[5] = 2;
            let ok = self.passes[2].draw_flushed(renderer, self.textures[0], target, &parameters, None);
            stages.add(PASSES, step);
            ok
        }
    }
}

impl Drop for Reconstruction {
    fn drop(&mut self) {
        #[cfg(windows)]
        { self.native = None; }
        self.passes.clear();
        for texture in self.textures { if !texture.is_null() { unsafe { SDL_DestroyTexture(texture) }; } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The SHA-256 of `bytes` as lowercase hex.
    fn sha256(bytes: &[u8]) -> String {
        use sha2::Digest;
        sha2::Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// The Linux presenter's `pyrowave-planes.spv` is built by hand from `pyrowave.hlsl` and the
    /// `frame_warp.hlsl` it includes (docs/pyrowave-decode.md): a shader change without the
    /// module regenerated fails here, as does a module replaced without its stamp. The stamp
    /// holds the three hashes.
    #[test]
    fn the_planes_module_was_built_from_the_shader_as_it_is() {
        let stamp = include_str!("../pyrowave-planes.spv.sha256");
        let recorded = |name: &str| {
            stamp.lines().filter(|line| !line.starts_with('#')).find_map(|line| line.strip_prefix(name)?.strip_prefix(' ')).map(str::trim).unwrap_or_else(|| panic!("the stamp names no {name}"))
        };
        for (name, shader) in [("pyrowave.hlsl", include_str!("../pyrowave.hlsl")), ("frame_warp.hlsl", include_str!("../frame_warp.hlsl"))] {
            // LF line endings, whatever the checkout did to them.
            assert_eq!(
                sha256(shader.replace("\r\n", "\n").as_bytes()),
                recorded(name),
                "{name} changed: regenerate pyrowave-planes.spv with the glslangValidator command in docs/pyrowave-decode.md and update pyrowave-planes.spv.sha256"
            );
        }
        assert_eq!(
            sha256(include_bytes!("../pyrowave-planes.spv")),
            recorded("pyrowave-planes.spv"),
            "pyrowave-planes.spv changed without its stamp: put its SHA-256 in pyrowave-planes.spv.sha256"
        );
    }

    #[test]
    #[ignore = "manual 1080p GPU latency measurement"]
    fn gpu_wavelet_1080p_latency() {
        if crate::sdl::skip_without_display() { return; }
        unsafe {
            assert!(SDL_Init(SDL_INIT_VIDEO));
            #[cfg(windows)]
            {
                SDL_SetHint(SDL_HINT_RENDER_DRIVER, c"direct3d11".as_ptr());
                SDL_SetHint(SDL_HINT_RENDER_DIRECT3D_THREADSAFE, c"1".as_ptr());
            }
            let window = SDL_CreateWindow(c"Wavelet latency".as_ptr(), 1920, 1080, SDL_WINDOW_HIDDEN);
            let renderer = crate::sdl::create_renderer(window, true);
            assert!(!renderer.is_null());
            let target = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA64_FLOAT, SDL_TEXTUREACCESS_TARGET, 1920, 1080);
            for full in [false, true] {
                let mut decoder = super::super::pyrowave::Decoder::new(1920, 1080, full).unwrap();
                let mut bytes = vec![1, 0, 0, 0, 8, 0, 0, 0];
                bytes.extend_from_slice(&(0x8000_0000u32 | 1919 | (1079 << 14)).to_le_bytes());
                bytes.extend_from_slice(&(u32::from(full) << 26).to_le_bytes());
                let gpu = Reconstruction::new(renderer, target, [1920, 1080, 1920, 1088, 0, 0, 5 | (u32::from(full) << 5), 1.0f32.to_bits()]).unwrap();
                let start = std::time::Instant::now();
                let mut stages = [0.0f64; 3];
                for _ in 0..30 {
                    let step = std::time::Instant::now();
                    decoder.coefficients(&bytes).unwrap();
                    let frame = decoder.coefficient_frame().unwrap();
                    stages[0] += step.elapsed().as_secs_f64();
                    let step = std::time::Instant::now();
                    assert!(gpu.draw(renderer, target, &frame));
                    stages[1] += step.elapsed().as_secs_f64();
                    let step = std::time::Instant::now();
                    assert!(SDL_SetRenderTarget(renderer, target));
                    let pixels = SDL_RenderReadPixels(renderer, &SDL_Rect { x: 0, y: 0, w: 1, h: 1 });
                    assert!(!pixels.is_null());
                    SDL_DestroySurface(pixels);
                    SDL_SetRenderTarget(renderer, ptr::null_mut());
                    stages[2] += step.elapsed().as_secs_f64();
                }
                eprintln!("1080p 444={full}: {:.2} ms/frame (empty entropy, allocation + upload + wavelets + synchronous one-pixel readback)", start.elapsed().as_secs_f64() * 1000.0 / 30.0);
                eprintln!("CPU coefficients / submit / sync readback ms: {:?}", stages.map(|seconds| seconds * 1000.0 / 30.0));
            }
            SDL_DestroyTexture(target); SDL_DestroyRenderer(renderer); SDL_DestroyWindow(window); SDL_Quit();
        }
    }

    /// Reads a render target back as tightly packed RGBA32F bytes.
    unsafe fn read_back(renderer: *mut SDL_Renderer, texture: *mut SDL_Texture) -> Vec<u8> {
        // SAFETY: caller guarantees `renderer` and `texture` are live on this thread.
        unsafe {
            assert!(SDL_SetRenderTarget(renderer, texture));
            let readback = SDL_RenderReadPixels(renderer, ptr::null());
            assert!(!readback.is_null(), "{}", crate::sdl::error());
            let pixels = SDL_ConvertSurface(readback, SDL_PIXELFORMAT_RGBA128_FLOAT);
            SDL_DestroySurface(readback);
            assert!(!pixels.is_null());
            let row = (*pixels).w as usize * 16;
            let mut bytes = Vec::new();
            for y in 0..(*pixels).h as usize {
                bytes.extend_from_slice(std::slice::from_raw_parts(((*pixels).pixels as *const u8).add(y * (*pixels).pitch as usize), row));
            }
            SDL_DestroySurface(pixels);
            SDL_SetRenderTarget(renderer, ptr::null_mut());
            bytes
        }
    }

    #[test]
    #[ignore = "requires a D3D11 or Vulkan display"]
    fn single_upload_draws_the_same_pixels_as_uploading_both_textures() {
        if crate::sdl::skip_without_display() { return; }
        unsafe {
            assert!(SDL_Init(SDL_INIT_VIDEO), "{}", crate::sdl::error());
            #[cfg(windows)]
            {
                SDL_SetHint(SDL_HINT_RENDER_DRIVER, c"direct3d11".as_ptr());
                SDL_SetHint(SDL_HINT_RENDER_DIRECT3D_THREADSAFE, c"1".as_ptr());
            }
            let window = SDL_CreateWindow(c"Wavelet upload".as_ptr(), 132, 98, SDL_WINDOW_HIDDEN);
            let renderer = crate::sdl::create_renderer(window, true);
            assert!(!renderer.is_null(), "{}", crate::sdl::error());
            let cases: [(&[u8], bool, bool); 4] = [
                (include_bytes!("../../tests/fixtures/pyrowave-420-8.bin"), false, false),
                (include_bytes!("../../tests/fixtures/pyrowave-444-8.bin"), true, false),
                (include_bytes!("../../tests/fixtures/pyrowave-420-10.bin"), false, true),
                (include_bytes!("../../tests/fixtures/pyrowave-444-10.bin"), true, true),
            ];
            for (data, full, ten) in cases {
                let (width, height) = if full { (131, 97) } else { (132, 98) };
                let mut decoder = super::super::pyrowave::Decoder::new(width, height, full).unwrap();
                decoder.coefficients(data).unwrap();
                let frame = decoder.coefficient_frame().unwrap();
                let target = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA64_FLOAT, SDL_TEXTUREACCESS_TARGET, width as i32, height as i32);
                let mut gpu = Reconstruction::new(renderer, target, [width as u32, height as u32, 160, 128, 0, 0, 5 | (u32::from(ten) << 4) | (u32::from(full) << 5), 1.0f32.to_bits()]).unwrap();
                // Draw twice per mode so a stale second texture from the previous frame would show;
                // the single-upload draws start from a second texture full of NaNs.
                let mut pictures = Vec::new();
                for both in [true, false, true, false] {
                    gpu.upload_both = both;
                    if !both {
                        // Poison the second texture: a pass that read outside the area the
                        // vertical pass wrote would carry the NaNs into the picture.
                        let nan = vec![0x7E00u16; gpu.parameters[2] as usize * gpu.parameters[3] as usize * 4];
                        assert!(SDL_UpdateTexture(gpu.textures[1], ptr::null(), nan.as_ptr().cast(), gpu.parameters[2] as i32 * 8), "{}", crate::sdl::error());
                    }
                    assert!(gpu.draw(renderer, target, &frame), "{}", crate::sdl::error());
                    pictures.push((read_back(renderer, target), read_back(renderer, gpu.textures[0])));
                }
                assert!(pictures[0].0 == pictures[1].0 && pictures[0].0 == pictures[3].0, "444={full} ten={ten}: target differs with a single upload");
                assert!(pictures[0].1 == pictures[1].1 && pictures[0].1 == pictures[3].1, "444={full} ten={ten}: first texture differs with a single upload");
                drop(gpu);
                SDL_DestroyTexture(target);
            }
            SDL_DestroyRenderer(renderer); SDL_DestroyWindow(window); SDL_Quit();
        }
    }

    #[test]
    #[ignore = "requires a D3D11 or Vulkan display"]
    fn gpu_wavelets_match_reference_planes() {
        if crate::sdl::skip_without_display() { return; }
        unsafe {
            assert!(SDL_Init(SDL_INIT_VIDEO), "{}", crate::sdl::error());
            #[cfg(windows)]
            {
                SDL_SetHint(SDL_HINT_RENDER_DRIVER, c"direct3d11".as_ptr());
                SDL_SetHint(SDL_HINT_RENDER_DIRECT3D_THREADSAFE, c"1".as_ptr());
            }
            let window = SDL_CreateWindow(c"Wavelet conformance".as_ptr(), 132, 98, SDL_WINDOW_HIDDEN);
            let renderer = crate::sdl::create_renderer(window, true);
            assert!(!renderer.is_null(), "{}", crate::sdl::error());
            let cases: [(&[u8], bool, bool); 4] = [
                (include_bytes!("../../tests/fixtures/pyrowave-420-8.bin"), false, false),
                (include_bytes!("../../tests/fixtures/pyrowave-444-8.bin"), true, false),
                (include_bytes!("../../tests/fixtures/pyrowave-420-10.bin"), false, true),
                (include_bytes!("../../tests/fixtures/pyrowave-444-10.bin"), true, true),
            ];
            for (data, full, ten) in cases {
                let (width, height) = if full { (131, 97) } else { (132, 98) };
                let mut decoder = super::super::pyrowave::Decoder::new(width, height, full).unwrap();
                decoder.coefficients(data).unwrap();
                let frame = decoder.coefficient_frame().unwrap();
                decoder.decode(data).unwrap();
                let target = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA64_FLOAT, SDL_TEXTUREACCESS_TARGET, width as i32, height as i32);
                let gpu = Reconstruction::new(renderer, target, [width as u32, height as u32, 160, 128, 0, 0, 5 | (u32::from(ten) << 4) | (u32::from(full) << 5), 1.0f32.to_bits()]).unwrap_or_else(|| panic!("wavelet shaders: {}", crate::sdl::error()));
                assert!(gpu.draw(renderer, target, &frame), "{}", crate::sdl::error());
                assert!(SDL_GetRenderTarget(renderer).is_null());
                assert!(SDL_SetRenderTarget(renderer, gpu.textures[0]));
                let readback = SDL_RenderReadPixels(renderer, ptr::null());
                assert!(!readback.is_null(), "{}", crate::sdl::error());
                let pixels = SDL_ConvertSurface(readback, SDL_PIXELFORMAT_RGBA128_FLOAT);
                SDL_DestroySurface(readback);
                assert!(!pixels.is_null());
                let mut maximum_error = 0.0f32;
                let mut squared_error = 0.0f64;
                let mut samples = 0;
                for plane in 0..3 {
                    let shift = usize::from(plane != 0 && !full);
                    for y in 0..height >> shift {
                        let row = std::slice::from_raw_parts(((*pixels).pixels as *const u8).add(y * (*pixels).pitch as usize).cast::<f32>(), 160 * 4);
                        for x in 0..width >> shift {
                            let expected = decoder.sample(plane, x << shift, y << shift);
                            let actual = (row[x * 4 + plane] + 0.5).clamp(0.0, 1.0);
                            maximum_error = maximum_error.max((actual - expected).abs());
                            squared_error += f64::from(actual - expected).powi(2);
                            samples += 1;
                        }
                    }
                }
                let rms = (squared_error / f64::from(samples)).sqrt();
                eprintln!("444={full}, ten={ten}: max={maximum_error}, rms={rms}");
                assert!(maximum_error < 1.0 / 255.0 && rms < 0.001, "GPU wavelet error exceeds one 8-bit code value");
                SDL_DestroySurface(pixels);
                SDL_SetRenderTarget(renderer, ptr::null_mut());
                drop(gpu);
                SDL_DestroyTexture(target);
            }
            SDL_DestroyRenderer(renderer); SDL_DestroyWindow(window); SDL_Quit();
        }
    }
}
