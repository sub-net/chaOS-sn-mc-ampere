//! Qwen4-VL (`Qwen3VLVisionModel`) image preprocessing & Ring-0 weight packing for `host-proxy`.
//!
//! All 27 ViT layers + 2×2 spatial PatchMerger execute natively on Blackwell Tensor Cores
//! inside the Ring-0 `chaOS-sn-mc-blackwell` unikernel. `host-proxy` only:
//! 1. Packs the 333 raw BF16 vision tensors from `model-00006-of-00011.safetensors` at startup
//!    and streams them once over `ivshmem` into GB202 GDDR7 (then drops the host buffer).
//! 2. Decodes, `smart_resize`s, normalizes, and patchifies incoming request images into
//!    `[N_patches, 1536]` BF16 patches on HTTP worker threads before GPU ViT execution.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};
use inference::glimmer::gl_vis;
use inference::ipc::EngineKind;
use inference::nemochonk::nc_vis;
use inference::qwen4::format::f32_to_bf16;
use inference::qwen4::kernels::vis;
use serde_json::Value;

use crate::tokenizer::base64_decode;

pub const VIT_PATCH: usize = 16;
pub const VIT_MERGE: usize = 2;
pub const DEFAULT_VISION_MIN_PIXELS: usize = 65_536; // 256 * 256 -> 64 vision tokens
pub const DEFAULT_VISION_MAX_PIXELS: usize = 1_048_576; // 1024 * 1024 -> 1024 vision tokens (4096 patches)

/// Multi-engine vision preprocessing and weight-packing dispatch.
/// Supports Qwen4-VL (`Qwen3VLVisionModel`), Mistral 5 NemoChonk Pixtral-1540,
/// and Meta Muse Glimmer 1.5 (`muse_glimmer_vision`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionBackend {
    Qwen4Vl,
    Pixtral1540,
    Glimmer,
}

impl VisionBackend {
    #[inline]
    pub fn from_engine(kind: EngineKind) -> Option<Self> {
        match kind {
            EngineKind::Qwen4 => Some(Self::Qwen4Vl),
            EngineKind::NemoChonk => Some(Self::Pixtral1540),
            EngineKind::Glimmer => Some(Self::Glimmer),
        }
    }

    #[inline]
    pub const fn uses_mrope(self) -> bool {
        match self {
            Self::Qwen4Vl => true,
            Self::Pixtral1540 | Self::Glimmer => false,
        }
    }

    pub fn preprocess_image_url(
        self,
        url: &str,
        max_pixels: usize,
    ) -> Result<PreprocessedImage, String> {
        match self {
            Self::Qwen4Vl => preprocess_image_url(url, max_pixels),
            Self::Pixtral1540 => preprocess_pixtral_image_url(url, max_pixels),
            Self::Glimmer => preprocess_glimmer_image_url(url, max_pixels),
        }
    }

    pub fn pack_weights_bf16(self, path: &Path, out_hidden: usize) -> Result<Vec<u8>, String> {
        match self {
            Self::Qwen4Vl => pack_vision_weights_bf16(path, out_hidden),
            Self::Pixtral1540 => pack_pixtral_weights_bf16(path),
            Self::Glimmer => pack_glimmer_vision_weights(path),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub grid_h: u32,
    pub grid_w: u32,
    pub num_tokens: usize,
    pub patches_bf16: Vec<u8>,
}

struct SafetensorsFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, (String, u64, u64)>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("read safetensors header len: {e}"))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("read safetensors header: {e}"))?;
        let hdr_val: Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format!("parse safetensors JSON header: {e}"))?;
        let obj = hdr_val
            .as_object()
            .ok_or_else(|| "safetensors header is not a JSON object".to_string())?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let offs = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("missing data_offsets for {k}"))?;
            let start = offs
                .first()
                .and_then(|x| x.as_u64())
                .ok_or_else(|| format!("bad start offset for {k}"))?;
            let end = offs
                .get(1)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| format!("bad end offset for {k}"))?;
            tensors.insert(k.clone(), (dtype, start, end));
        }
        Ok(Self {
            file,
            data_start: 8 + hdr_len as u64,
            tensors,
        })
    }

    fn load_bf16_raw_into(
        &mut self,
        name: &str,
        expected_elems: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let (dtype, start, end) = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing vision tensor {name}"))?;
        let byte_len = (end - start) as usize;
        if dtype != "BF16" || byte_len != expected_elems * 2 {
            return Err(format!(
                "tensor {name} dtype={dtype} bytes={byte_len} != expected BF16 {} bytes",
                expected_elems * 2
            ));
        }
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .map_err(|e| format!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut dst[..byte_len])
            .map_err(|e| format!("read {name}: {e}"))?;
        Ok(())
    }

    fn load_bf16_as_f32_into(
        &mut self,
        name: &str,
        expected_elems: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let mut raw = vec![0u8; expected_elems * 2];
        self.load_bf16_raw_into(name, expected_elems, &mut raw)?;
        for i in 0..expected_elems {
            let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            let f = f32::from_bits((bits as u32) << 16);
            dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        Ok(())
    }

    fn load_typed_raw_into(
        &mut self,
        name: &str,
        expected_dtype: &str,
        expected_bytes: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let (dtype, start, end) = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing vision tensor {name}"))?;
        let byte_len = (end - start) as usize;
        if dtype != expected_dtype || byte_len != expected_bytes {
            return Err(format!(
                "tensor {name} dtype={dtype} bytes={byte_len} != expected {expected_dtype} {expected_bytes} bytes"
            ));
        }
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .map_err(|e| format!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut dst[..byte_len])
            .map_err(|e| format!("read {name}: {e}"))?;
        Ok(())
    }
}

fn resolve_glimmer_safetensors_path(path: &Path) -> Result<PathBuf, String> {
    const KEY: &str = "model.vision_tower.patch_embedder.patch_embedding.weight";
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let idx_path = path.join("model.safetensors.index.json");
        if idx_path.is_file()
            && let Ok(txt) = std::fs::read_to_string(&idx_path)
            && let Ok(val) = serde_json::from_str::<Value>(&txt)
            && let Some(shard) = val
                .get("weight_map")
                .and_then(|wm| wm.get(KEY))
                .and_then(|s| s.as_str())
        {
            return Ok(path.join(shard));
        }
        if let Ok(rd) = std::fs::read_dir(path) {
            let mut shards: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
                .collect();
            shards.sort();
            for sp in shards {
                if let Ok(st) = SafetensorsFile::open(&sp)
                    && st.tensors.contains_key(KEY)
                {
                    return Ok(sp);
                }
            }
        }
    }
    Err(format!(
        "cannot locate Muse-Glimmer vision safetensors ({KEY}) from {}",
        path.display()
    ))
}

/// Pack all 1,159 Muse-Glimmer 1.5 vision tensors (`vision_tower` + `vision_adapter` +
/// `vision_projection`) from `model-00005-of-00005.safetensors` into the 256-byte-aligned
/// native MXFP8 / W4A16_NVFP4 / BF16 GDDR7 layout defined by `inference::glimmer::gl_vis`.
pub fn pack_glimmer_vision_weights(path: &Path) -> Result<Vec<u8>, String> {
    let t0 = Instant::now();
    let shard_path = resolve_glimmer_safetensors_path(path)?;
    let mut st = SafetensorsFile::open(&shard_path)?;
    let mut buf = vec![0u8; gl_vis::WEIGHTS_TOTAL_BYTES as usize];

    // Pad patch_embedding [1536, 1176] -> [1536, 1216] BF16 for k_gl_vis_bf16_gemm
    let mut patch_raw = vec![0u8; gl_vis::HIDDEN * gl_vis::PATCH_DIM * 2];
    st.load_bf16_raw_into(
        "model.vision_tower.patch_embedder.patch_embedding.weight",
        gl_vis::HIDDEN * gl_vis::PATCH_DIM,
        &mut patch_raw,
    )?;
    for r in 0..gl_vis::HIDDEN {
        let src_o = r * gl_vis::PATCH_DIM * 2;
        let dst_o = (gl_vis::W_PATCH_W as usize) + r * gl_vis::PATCH_DIM_PAD * 2;
        buf[dst_o..dst_o + gl_vis::PATCH_DIM * 2]
            .copy_from_slice(&patch_raw[src_o..src_o + gl_vis::PATCH_DIM * 2]);
    }
    drop(patch_raw);

    st.load_bf16_as_f32_into(
        "model.vision_tower.patch_embedder.position_embedding_table.weight",
        gl_vis::POS_TABLE_LEN * gl_vis::HIDDEN,
        &mut buf[gl_vis::W_POS_TABLE as usize
            ..gl_vis::W_POS_TABLE as usize + gl_vis::POS_TABLE_LEN * gl_vis::HIDDEN * 4],
    )?;
    st.load_bf16_as_f32_into(
        "model.vision_tower.ln_pre.weight",
        gl_vis::HIDDEN,
        &mut buf[gl_vis::W_LN_PRE_W as usize..gl_vis::W_LN_PRE_W as usize + gl_vis::HIDDEN * 4],
    )?;
    st.load_bf16_as_f32_into(
        "model.vision_tower.ln_pre.bias",
        gl_vis::HIDDEN,
        &mut buf[gl_vis::W_LN_PRE_B as usize..gl_vis::W_LN_PRE_B as usize + gl_vis::HIDDEN * 4],
    )?;

    let hh_fp8 = gl_vis::HIDDEN * gl_vis::HIDDEN;
    let hh_sc = gl_vis::HIDDEN * (gl_vis::HIDDEN / 32);
    let h_f32 = gl_vis::HIDDEN * 4;
    let fc1_d = gl_vis::INTER * (gl_vis::HIDDEN / 2);
    let fc1_sc = gl_vis::INTER * (gl_vis::HIDDEN / 16);
    let fc1_b = gl_vis::INTER * 4;
    let fc2_d = gl_vis::HIDDEN * gl_vis::INTER;
    let fc2_sc = gl_vis::HIDDEN * (gl_vis::INTER / 32);

    for i in 0..gl_vis::DEPTH {
        let p = format!("model.vision_tower.layers.{i}");
        let bb = (gl_vis::W_BLOCKS_BASE + (i as u64) * gl_vis::BLK_STRIDE) as usize;
        st.load_bf16_as_f32_into(
            &format!("{p}.norm1.weight"),
            gl_vis::HIDDEN,
            &mut buf[bb + gl_vis::BLK_NORM1_W as usize..bb + gl_vis::BLK_NORM1_W as usize + h_f32],
        )?;
        st.load_bf16_as_f32_into(
            &format!("{p}.norm1.bias"),
            gl_vis::HIDDEN,
            &mut buf[bb + gl_vis::BLK_NORM1_B as usize..bb + gl_vis::BLK_NORM1_B as usize + h_f32],
        )?;

        // Fuse q_proj, k_proj, v_proj into contiguous [4608, 1536] MXFP8 + scales + FP32 bias
        let qkv_d = bb + gl_vis::BLK_QKV_DATA as usize;
        let qkv_s = bb + gl_vis::BLK_QKV_SC as usize;
        let qkv_b = bb + gl_vis::BLK_QKV_BIAS as usize;
        for (idx, sub) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            st.load_typed_raw_into(
                &format!("{p}.attn.{sub}.weight"),
                "F8_E4M3",
                hh_fp8,
                &mut buf[qkv_d + idx * hh_fp8..qkv_d + (idx + 1) * hh_fp8],
            )?;
            st.load_typed_raw_into(
                &format!("{p}.attn.{sub}.weight_scale_inv"),
                "U8",
                hh_sc,
                &mut buf[qkv_s + idx * hh_sc..qkv_s + (idx + 1) * hh_sc],
            )?;
            st.load_bf16_as_f32_into(
                &format!("{p}.attn.{sub}.bias"),
                gl_vis::HIDDEN,
                &mut buf[qkv_b + idx * h_f32..qkv_b + (idx + 1) * h_f32],
            )?;
        }

        let pr_d = bb + gl_vis::BLK_PROJ_DATA as usize;
        let pr_s = bb + gl_vis::BLK_PROJ_SC as usize;
        let pr_b = bb + gl_vis::BLK_PROJ_BIAS as usize;
        st.load_typed_raw_into(&format!("{p}.attn.proj.weight"), "F8_E4M3", hh_fp8, &mut buf[pr_d..pr_d + hh_fp8])?;
        st.load_typed_raw_into(&format!("{p}.attn.proj.weight_scale_inv"), "U8", hh_sc, &mut buf[pr_s..pr_s + hh_sc])?;
        st.load_bf16_as_f32_into(&format!("{p}.attn.proj.bias"), gl_vis::HIDDEN, &mut buf[pr_b..pr_b + h_f32])?;

        st.load_bf16_as_f32_into(
            &format!("{p}.norm2.weight"),
            gl_vis::HIDDEN,
            &mut buf[bb + gl_vis::BLK_NORM2_W as usize..bb + gl_vis::BLK_NORM2_W as usize + h_f32],
        )?;
        st.load_bf16_as_f32_into(
            &format!("{p}.norm2.bias"),
            gl_vis::HIDDEN,
            &mut buf[bb + gl_vis::BLK_NORM2_B as usize..bb + gl_vis::BLK_NORM2_B as usize + h_f32],
        )?;

        let f1_d = bb + gl_vis::BLK_FC1_DATA as usize;
        let f1_s = bb + gl_vis::BLK_FC1_SC as usize;
        let f1_b = bb + gl_vis::BLK_FC1_BIAS as usize;
        let s2_o = (gl_vis::W_FC1_S2 as usize) + i * 4;
        st.load_typed_raw_into(&format!("{p}.mlp.fc1.weight"), "U8", fc1_d, &mut buf[f1_d..f1_d + fc1_d])?;
        st.load_typed_raw_into(&format!("{p}.mlp.fc1.weight_scale"), "F8_E4M3", fc1_sc, &mut buf[f1_s..f1_s + fc1_sc])?;
        st.load_typed_raw_into(&format!("{p}.mlp.fc1.weight_scale_2"), "F32", 4, &mut buf[s2_o..s2_o + 4])?;
        st.load_bf16_as_f32_into(&format!("{p}.mlp.fc1.bias"), gl_vis::INTER, &mut buf[f1_b..f1_b + fc1_b])?;

        let f2_d = bb + gl_vis::BLK_FC2_DATA as usize;
        let f2_s = bb + gl_vis::BLK_FC2_SC as usize;
        let f2_b = bb + gl_vis::BLK_FC2_BIAS as usize;
        st.load_typed_raw_into(&format!("{p}.mlp.fc2.weight"), "F8_E4M3", fc2_d, &mut buf[f2_d..f2_d + fc2_d])?;
        st.load_typed_raw_into(&format!("{p}.mlp.fc2.weight_scale_inv"), "U8", fc2_sc, &mut buf[f2_s..f2_s + fc2_sc])?;
        st.load_bf16_as_f32_into(&format!("{p}.mlp.fc2.bias"), gl_vis::HIDDEN, &mut buf[f2_b..f2_b + h_f32])?;
    }

    st.load_bf16_as_f32_into(
        "model.vision_tower.ln_post.weight",
        gl_vis::HIDDEN,
        &mut buf[gl_vis::W_LN_POST_W as usize..gl_vis::W_LN_POST_W as usize + h_f32],
    )?;
    st.load_bf16_as_f32_into(
        "model.vision_tower.ln_post.bias",
        gl_vis::HIDDEN,
        &mut buf[gl_vis::W_LN_POST_B as usize..gl_vis::W_LN_POST_B as usize + h_f32],
    )?;
    st.load_bf16_raw_into(
        "model.vision_adapter.fc1.weight",
        gl_vis::ADAPTER_HIDDEN * gl_vis::MERGER_IN,
        &mut buf[gl_vis::W_ADAPTER_FC1 as usize
            ..gl_vis::W_ADAPTER_FC1 as usize + gl_vis::ADAPTER_HIDDEN * gl_vis::MERGER_IN * 2],
    )?;
    st.load_bf16_raw_into(
        "model.vision_adapter.fc2.weight",
        gl_vis::ADAPTER_HIDDEN * gl_vis::ADAPTER_HIDDEN,
        &mut buf[gl_vis::W_ADAPTER_FC2 as usize
            ..gl_vis::W_ADAPTER_FC2 as usize + gl_vis::ADAPTER_HIDDEN * gl_vis::ADAPTER_HIDDEN * 2],
    )?;
    st.load_bf16_raw_into(
        "model.vision_projection.weight",
        gl_vis::OUT_HIDDEN * gl_vis::ADAPTER_HIDDEN,
        &mut buf[gl_vis::W_VISION_PROJ as usize
            ..gl_vis::W_VISION_PROJ as usize + gl_vis::OUT_HIDDEN * gl_vis::ADAPTER_HIDDEN * 2],
    )?;

    eprintln!(
        "[vis]  packed {:.1} MiB Muse-Glimmer 50L ViT weights from {} in {:.2}s",
        (buf.len() as f64) / (1024.0 * 1024.0),
        shard_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(buf)
}

/// Exact `smart_resize` matching `transformers.models.muse_glimmer.image_processing_muse_glimmer`.
pub fn glimmer_smart_resize(
    height: usize,
    width: usize,
    patch_factor: usize,
    max_tokens: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("image has zero dimension".into());
    }
    let mut ideal_h = (height as f64) / (patch_factor as f64);
    let mut ideal_w = (width as f64) / (patch_factor as f64);
    let ratio = if ideal_h > 0.0 { ideal_w / ideal_h } else { 1.0 };
    if ideal_h * ideal_w > (max_tokens as f64) {
        ideal_h = ((max_tokens as f64) / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    let hs = [ideal_h.floor() as usize, ideal_h.ceil() as usize];
    let ws = [ideal_w.floor() as usize, ideal_w.ceil() as usize];
    let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(4);
    for &ph in &hs {
        for &pw in &ws {
            if ph >= 1 && pw >= 1 && ph.saturating_mul(pw) <= max_tokens && !candidates.contains(&(ph, pw)) {
                candidates.push((ph, pw));
            }
        }
    }
    if candidates.is_empty() {
        let ph = (ideal_h.round() as usize).max(1);
        let pw = (ideal_w.round() as usize).max(1).min(max_tokens / ph);
        candidates.push((ph, pw.max(1)));
    }
    let orig_ar = (height as f64) / (width as f64);
    let (best_h, best_w) = candidates
        .into_iter()
        .min_by(|a, b| {
            let da = ((a.0 as f64) / (a.1 as f64) - orig_ar).abs();
            let db = ((b.0 as f64) / (b.1 as f64) - orig_ar).abs();
            da.total_cmp(&db)
        })
        .unwrap();
    Ok((best_h * patch_factor, best_w * patch_factor))
}

pub fn preprocess_glimmer_image_url(url: &str, max_pixels: usize) -> Result<PreprocessedImage, String> {
    let bytes = decode_image_url_bytes(url)?;
    preprocess_glimmer_image_bytes(&bytes, max_pixels)
}

pub fn preprocess_glimmer_image_bytes(
    bytes: &[u8],
    max_pixels: usize,
) -> Result<PreprocessedImage, String> {
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("guess image format failed: {e}"))?
        .into_decoder()
        .map_err(|e| format!("decode image header failed: {e}"))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("decode image failed: {e}"))?;
    dyn_img.apply_orientation(orientation);

    let rgb_src: RgbImage = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut out = RgbImage::new(w, h);
        for (dst, src) in out.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
            let a = src[3] as u32;
            let inv_a = 255 - a;
            dst[0] = ((src[0] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[1] = ((src[1] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[2] = ((src[2] as u32 * a + 255 * inv_a + 127) / 255) as u8;
        }
        out
    } else {
        dyn_img.to_rgb8()
    };

    let factor = gl_vis::PATCH_SIZE * gl_vis::SPATIAL_MERGE; // 28
    let max_tokens = (max_pixels / (factor * factor)).clamp(1, gl_vis::MAX_MERGED);
    let orig_w = rgb_src.width() as usize;
    let orig_h = rgb_src.height() as usize;
    let (rh, rw) = glimmer_smart_resize(orig_h, orig_w, factor, max_tokens)?;
    let rgb = if orig_h == rh && orig_w == rw {
        rgb_src
    } else {
        image::imageops::resize(&rgb_src, rw as u32, rh as u32, FilterType::Lanczos3)
    };
    let raw_rgb = rgb.as_raw();

    let grid_h = rh / gl_vis::PATCH_SIZE;
    let grid_w = rw / gl_vis::PATCH_SIZE;
    let n_patches = grid_h * grid_w;
    if n_patches > gl_vis::MAX_PATCHES {
        return Err(format!(
            "image patch count {n_patches} exceeds Ring-0 Glimmer ViT cap {}",
            gl_vis::MAX_PATCHES
        ));
    }

    // Exact MuseGlimmerImageProcessor.patchify layout: (t=2, c=3, ph=14, pw=14) = 1176 elems,
    // zero-padded to PATCH_DIM_PAD=1216 per patch. For a single image, t=0 and t=1 are identical.
    let single_frame_elems = 3 * gl_vis::PATCH_SIZE * gl_vis::PATCH_SIZE; // 588
    let ch_elems = gl_vis::PATCH_SIZE * gl_vis::PATCH_SIZE; // 196
    let mut patches_bf16 = vec![0u8; n_patches * gl_vis::PATCH_DIM_PAD * 2];
    for row in 0..grid_h {
        let y0 = row * gl_vis::PATCH_SIZE;
        for col in 0..grid_w {
            let x0 = col * gl_vis::PATCH_SIZE;
            let p_idx = row * grid_w + col;
            let dst = &mut patches_bf16
                [p_idx * gl_vis::PATCH_DIM_PAD * 2..(p_idx + 1) * gl_vis::PATCH_DIM_PAD * 2];
            for py in 0..gl_vis::PATCH_SIZE {
                let y = y0 + py;
                for px in 0..gl_vis::PATCH_SIZE {
                    let x = x0 + px;
                    let rgb_off = (y * rw + x) * 3;
                    let pxy = py * gl_vis::PATCH_SIZE + px;
                    for c in 0..3 {
                        let v = (raw_rgb[rgb_off + c] as f32) * (2.0 / 255.0) - 1.0;
                        let b = f32_to_bf16(v).to_le_bytes();
                        let e0 = c * ch_elems + pxy;
                        let e1 = single_frame_elems + e0;
                        dst[e0 * 2] = b[0];
                        dst[e0 * 2 + 1] = b[1];
                        dst[e1 * 2] = b[0];
                        dst[e1 * 2 + 1] = b[1];
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        grid_h: grid_h as u32,
        grid_w: grid_w as u32,
        num_tokens: n_patches / (gl_vis::SPATIAL_MERGE * gl_vis::SPATIAL_MERGE),
        patches_bf16,
    })
}

fn resolve_pixtral_safetensors_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let idx_path = path.join("model.safetensors.index.json");
        if idx_path.is_file()
            && let Ok(txt) = std::fs::read_to_string(&idx_path)
            && let Ok(val) = serde_json::from_str::<Value>(&txt)
            && let Some(shard) = val
                .get("weight_map")
                .and_then(|wm| wm.get("vision_encoder.patch_conv.weight"))
                .and_then(|s| s.as_str())
        {
            return Ok(path.join(shard));
        }
        if let Ok(rd) = std::fs::read_dir(path) {
            let mut shards: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
                .collect();
            shards.sort();
            for sp in shards {
                if let Ok(st) = SafetensorsFile::open(&sp)
                    && st.tensors.contains_key("vision_encoder.patch_conv.weight")
                {
                    return Ok(sp);
                }
            }
        }
    }
    Err(format!(
        "cannot locate Pixtral vision safetensors (vision_encoder.patch_conv.weight) from {}",
        path.display()
    ))
}

/// Pack all 276 Pixtral-1540 vision tensors from `consolidated-00003-of-00004.safetensors`
/// into the 256-byte-aligned GDDR7 layout defined by `inference::nemochonk::nc_vis`.
pub fn pack_pixtral_weights_bf16(path: &Path) -> Result<Vec<u8>, String> {
    let t0 = Instant::now();
    let shard_path = resolve_pixtral_safetensors_path(path)?;
    let mut st = SafetensorsFile::open(&shard_path)?;
    let mut buf = vec![0u8; nc_vis::WEIGHTS_TOTAL_BYTES as usize];

    // Pad patch_conv [2048, 3, 14, 14] (= [2048, 588]) -> [2048, 640] BF16 for k_nc_bf16_gemm
    let mut patch_raw = vec![0u8; nc_vis::HIDDEN * nc_vis::PATCH_DIM * 2];
    st.load_bf16_raw_into(
        "vision_encoder.patch_conv.weight",
        nc_vis::HIDDEN * nc_vis::PATCH_DIM,
        &mut patch_raw,
    )?;
    for r in 0..nc_vis::HIDDEN {
        let src_o = r * nc_vis::PATCH_DIM * 2;
        let dst_o = (nc_vis::W_PATCH_W as usize) + r * nc_vis::PATCH_DIM_PAD * 2;
        buf[dst_o..dst_o + nc_vis::PATCH_DIM * 2]
            .copy_from_slice(&patch_raw[src_o..src_o + nc_vis::PATCH_DIM * 2]);
    }
    drop(patch_raw);

    st.load_bf16_as_f32_into(
        "vision_encoder.ln_pre.weight",
        nc_vis::HIDDEN,
        &mut buf[nc_vis::W_LN_PRE as usize..nc_vis::W_LN_PRE as usize + nc_vis::HIDDEN * 4],
    )?;

    let hh_bytes = nc_vis::HIDDEN * nc_vis::HIDDEN * 2;
    let ih_bytes = nc_vis::INTER * nc_vis::HIDDEN * 2;
    for i in 0..nc_vis::DEPTH {
        let p = format!("vision_encoder.transformer.layers.{i}");
        let bb = (nc_vis::W_BLOCKS_BASE + (i as u64) * nc_vis::BLK_STRIDE) as usize;
        st.load_bf16_as_f32_into(
            &format!("{p}.attention_norm.weight"),
            nc_vis::HIDDEN,
            &mut buf[bb + nc_vis::BLK_ATTN_NORM as usize..bb + nc_vis::BLK_ATTN_NORM as usize + nc_vis::HIDDEN * 4],
        )?;
        let qkv_o = bb + nc_vis::BLK_QKV_W as usize;
        st.load_bf16_raw_into(
            &format!("{p}.attention.wq.weight"),
            nc_vis::HIDDEN * nc_vis::HIDDEN,
            &mut buf[qkv_o..qkv_o + hh_bytes],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.attention.wk.weight"),
            nc_vis::HIDDEN * nc_vis::HIDDEN,
            &mut buf[qkv_o + hh_bytes..qkv_o + 2 * hh_bytes],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.attention.wv.weight"),
            nc_vis::HIDDEN * nc_vis::HIDDEN,
            &mut buf[qkv_o + 2 * hh_bytes..qkv_o + 3 * hh_bytes],
        )?;
        let wo_o = bb + nc_vis::BLK_WO_W as usize;
        st.load_bf16_raw_into(
            &format!("{p}.attention.wo.weight"),
            nc_vis::HIDDEN * nc_vis::HIDDEN,
            &mut buf[wo_o..wo_o + hh_bytes],
        )?;
        st.load_bf16_as_f32_into(
            &format!("{p}.ffn_norm.weight"),
            nc_vis::HIDDEN,
            &mut buf[bb + nc_vis::BLK_FFN_NORM as usize..bb + nc_vis::BLK_FFN_NORM as usize + nc_vis::HIDDEN * 4],
        )?;
        let w13_o = bb + nc_vis::BLK_W13_W as usize;
        st.load_bf16_raw_into(
            &format!("{p}.feed_forward.w1.weight"),
            nc_vis::INTER * nc_vis::HIDDEN,
            &mut buf[w13_o..w13_o + ih_bytes],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.feed_forward.w3.weight"),
            nc_vis::INTER * nc_vis::HIDDEN,
            &mut buf[w13_o + ih_bytes..w13_o + 2 * ih_bytes],
        )?;
        let w2_o = bb + nc_vis::BLK_W2_W as usize;
        st.load_bf16_raw_into(
            &format!("{p}.feed_forward.w2.weight"),
            nc_vis::HIDDEN * nc_vis::INTER,
            &mut buf[w2_o..w2_o + ih_bytes],
        )?;
    }

    st.load_bf16_as_f32_into(
        "pre_mm_projector_norm.weight",
        nc_vis::HIDDEN,
        &mut buf[nc_vis::W_PRE_PROJ_NORM as usize..nc_vis::W_PRE_PROJ_NORM as usize + nc_vis::HIDDEN * 4],
    )?;
    st.load_bf16_raw_into(
        "patch_merger.merging_layer.weight",
        nc_vis::HIDDEN * nc_vis::MERGER_IN,
        &mut buf[nc_vis::W_MERGER_W as usize..nc_vis::W_MERGER_W as usize + nc_vis::HIDDEN * nc_vis::MERGER_IN * 2],
    )?;
    st.load_bf16_raw_into(
        "vision_language_adapter.w_in.weight",
        nc_vis::OUT_HIDDEN * nc_vis::HIDDEN,
        &mut buf[nc_vis::W_ADAPTER_IN as usize..nc_vis::W_ADAPTER_IN as usize + nc_vis::OUT_HIDDEN * nc_vis::HIDDEN * 2],
    )?;
    st.load_bf16_raw_into(
        "vision_language_adapter.w_out.weight",
        nc_vis::OUT_HIDDEN * nc_vis::OUT_HIDDEN,
        &mut buf[nc_vis::W_ADAPTER_OUT as usize..nc_vis::W_ADAPTER_OUT as usize + nc_vis::OUT_HIDDEN * nc_vis::OUT_HIDDEN * 2],
    )?;

    eprintln!(
        "[vis]  packed {:.1} MiB Pixtral-1540 ViT weights from {} in {:.2}s",
        (buf.len() as f64) / (1024.0 * 1024.0),
        shard_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(buf)
}

pub fn preprocess_pixtral_image_url(url: &str, max_pixels: usize) -> Result<PreprocessedImage, String> {
    let bytes = decode_image_url_bytes(url)?;
    preprocess_pixtral_image_bytes(&bytes, max_pixels)
}

pub fn preprocess_pixtral_image_bytes(
    bytes: &[u8],
    max_pixels: usize,
) -> Result<PreprocessedImage, String> {
    const PIX_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
    const PIX_INV_STD: [f32; 3] = [1.0 / 0.26862954, 1.0 / 0.26130258, 1.0 / 0.27577711];

    let cap_pixels = max_pixels.min(nc_vis::MAX_PATCHES * nc_vis::PATCH_SIZE * nc_vis::PATCH_SIZE);
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("guess image format failed: {e}"))?
        .into_decoder()
        .map_err(|e| format!("decode image header failed: {e}"))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("decode image failed: {e}"))?;
    dyn_img.apply_orientation(orientation);

    let rgb_src: RgbImage = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut out = RgbImage::new(w, h);
        for (dst, src) in out.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
            let a = src[3] as u32;
            let inv_a = 255 - a;
            dst[0] = ((src[0] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[1] = ((src[1] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[2] = ((src[2] as u32 * a + 255 * inv_a + 127) / 255) as u8;
        }
        out
    } else {
        dyn_img.to_rgb8()
    };

    let orig_w = rgb_src.width() as usize;
    let orig_h = rgb_src.height() as usize;
    let factor = nc_vis::PATCH_SIZE * nc_vis::SPATIAL_MERGE; // 28
    let (rh, rw) = smart_resize(
        orig_h,
        orig_w,
        factor,
        DEFAULT_VISION_MIN_PIXELS.min(cap_pixels),
        cap_pixels,
    )?;
    let rgb = if orig_h == rh && orig_w == rw {
        rgb_src
    } else {
        image::imageops::resize(&rgb_src, rw as u32, rh as u32, FilterType::CatmullRom)
    };
    let raw_rgb = rgb.as_raw();

    let grid_h = rh / nc_vis::PATCH_SIZE;
    let grid_w = rw / nc_vis::PATCH_SIZE;
    let n_patches = grid_h * grid_w;
    if n_patches > nc_vis::MAX_PATCHES {
        return Err(format!(
            "image patch count {n_patches} exceeds Ring-0 Pixtral ViT cap {}",
            nc_vis::MAX_PATCHES
        ));
    }

    let mut patches_bf16 = vec![0u8; n_patches * nc_vis::PATCH_DIM_PAD * 2];
    for row in 0..grid_h {
        let y0 = row * nc_vis::PATCH_SIZE;
        for col in 0..grid_w {
            let x0 = col * nc_vis::PATCH_SIZE;
            let p_idx = row * grid_w + col;
            let dst = &mut patches_bf16
                [p_idx * nc_vis::PATCH_DIM_PAD * 2..(p_idx + 1) * nc_vis::PATCH_DIM_PAD * 2];
            for py in 0..nc_vis::PATCH_SIZE {
                let y = y0 + py;
                for px in 0..nc_vis::PATCH_SIZE {
                    let x = x0 + px;
                    let rgb_off = (y * rw + x) * 3;
                    let pxy = py * nc_vis::PATCH_SIZE + px;
                    for c in 0..3 {
                        let v = ((raw_rgb[rgb_off + c] as f32) * (1.0 / 255.0) - PIX_MEAN[c])
                            * PIX_INV_STD[c];
                        let b = f32_to_bf16(v).to_le_bytes();
                        let elem = c * (nc_vis::PATCH_SIZE * nc_vis::PATCH_SIZE) + pxy;
                        dst[elem * 2] = b[0];
                        dst[elem * 2 + 1] = b[1];
                    }
                }
            }
        }
    }

    Ok(PreprocessedImage {
        grid_h: grid_h as u32,
        grid_w: grid_w as u32,
        num_tokens: n_patches / (nc_vis::SPATIAL_MERGE * nc_vis::SPATIAL_MERGE),
        patches_bf16,
    })
}

/// Pack all 333 BF16 vision tensors from the model's visual safetensors shard into the
/// exact 256-byte-aligned GDDR7 layout defined by `inference::kernels::vis`.
pub fn pack_vision_weights_bf16(path: &Path, out_hidden: usize) -> Result<Vec<u8>, String> {
    let t0 = Instant::now();
    let shard_path = resolve_vision_safetensors_path(path)?;
    let mut st = SafetensorsFile::open(&shard_path)?;
    let mut buf = vec![0u8; vis::weights_total_bytes(out_hidden) as usize];

    let mut put = |name: &str, off: u64, elems: usize| -> Result<(), String> {
        let o = off as usize;
        st.load_bf16_raw_into(name, elems, &mut buf[o..o + elems * 2])
    };

    put(
        "model.visual.patch_embed.proj.weight",
        vis::W_PATCH_W,
        vis::HIDDEN * vis::PATCH_DIM,
    )?;
    put(
        "model.visual.patch_embed.proj.bias",
        vis::W_PATCH_B,
        vis::HIDDEN,
    )?;
    put(
        "model.visual.pos_embed.weight",
        vis::W_POS_EMBED,
        vis::POS_COUNT * vis::HIDDEN,
    )?;

    for i in 0..vis::DEPTH {
        let p = format!("model.visual.blocks.{i}");
        let bb = vis::W_BLOCKS_BASE + (i as u64) * vis::BLK_STRIDE;
        put(&format!("{p}.norm1.weight"), bb + vis::BLK_NORM1_W, vis::HIDDEN)?;
        put(&format!("{p}.norm1.bias"), bb + vis::BLK_NORM1_B, vis::HIDDEN)?;
        put(
            &format!("{p}.attn.qkv.weight"),
            bb + vis::BLK_QKV_W,
            vis::HIDDEN * 3 * vis::HIDDEN,
        )?;
        put(
            &format!("{p}.attn.qkv.bias"),
            bb + vis::BLK_QKV_B,
            vis::HIDDEN * 3,
        )?;
        put(
            &format!("{p}.attn.proj.weight"),
            bb + vis::BLK_PROJ_W,
            vis::HIDDEN * vis::HIDDEN,
        )?;
        put(
            &format!("{p}.attn.proj.bias"),
            bb + vis::BLK_PROJ_B,
            vis::HIDDEN,
        )?;
        put(&format!("{p}.norm2.weight"), bb + vis::BLK_NORM2_W, vis::HIDDEN)?;
        put(&format!("{p}.norm2.bias"), bb + vis::BLK_NORM2_B, vis::HIDDEN)?;
        put(
            &format!("{p}.mlp.linear_fc1.weight"),
            bb + vis::BLK_FC1_W,
            vis::INTER * vis::HIDDEN,
        )?;
        put(
            &format!("{p}.mlp.linear_fc1.bias"),
            bb + vis::BLK_FC1_B,
            vis::INTER,
        )?;
        put(
            &format!("{p}.mlp.linear_fc2.weight"),
            bb + vis::BLK_FC2_W,
            vis::HIDDEN * vis::INTER,
        )?;
        put(
            &format!("{p}.mlp.linear_fc2.bias"),
            bb + vis::BLK_FC2_B,
            vis::HIDDEN,
        )?;
    }

    put(
        "model.visual.merger.norm.weight",
        vis::W_MERGER_NORM_W,
        vis::HIDDEN,
    )?;
    put(
        "model.visual.merger.norm.bias",
        vis::W_MERGER_NORM_B,
        vis::HIDDEN,
    )?;
    put(
        "model.visual.merger.linear_fc1.weight",
        vis::W_MERGER_FC1_W,
        vis::MERGER_DIM * vis::MERGER_DIM,
    )?;
    put(
        "model.visual.merger.linear_fc1.bias",
        vis::W_MERGER_FC1_B,
        vis::MERGER_DIM,
    )?;
    put(
        "model.visual.merger.linear_fc2.weight",
        vis::W_MERGER_FC2_W,
        out_hidden * vis::MERGER_DIM,
    )?;
    put(
        "model.visual.merger.linear_fc2.bias",
        vis::w_merger_fc2_b(out_hidden),
        out_hidden,
    )?;

    eprintln!(
        "[vis]  packed {:.1} MiB BF16 ViT weights from {} in {:.2}s",
        (buf.len() as f64) / (1024.0 * 1024.0),
        shard_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(buf)
}

/// Decode, `smart_resize`, normalize, and patchify an image URL into BF16 patches ready
/// for Ring-0 Blackwell Tensor Core ViT execution (`grid_h * grid_w <= 4096`).
pub fn preprocess_image_url(url: &str, max_pixels: usize) -> Result<PreprocessedImage, String> {
    let bytes = decode_image_url_bytes(url)?;
    preprocess_image_bytes(&bytes, max_pixels)
}

pub fn preprocess_image_bytes(bytes: &[u8], max_pixels: usize) -> Result<PreprocessedImage, String> {
    let cap_pixels = max_pixels.min((vis::MAX_PATCHES as usize) * VIT_PATCH * VIT_PATCH);
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("guess image format failed: {e}"))?
        .into_decoder()
        .map_err(|e| format!("decode image header failed: {e}"))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("decode image failed: {e}"))?;
    dyn_img.apply_orientation(orientation);

    // Alpha-composite transparent images onto white so dark text/diagrams on transparent
    // backgrounds don't collapse into black-on-black when converting to RGB.
    let rgb_src: RgbImage = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut out = RgbImage::new(w, h);
        for (dst, src) in out.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
            let a = src[3] as u32;
            let inv_a = 255 - a;
            dst[0] = ((src[0] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[1] = ((src[1] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[2] = ((src[2] as u32 * a + 255 * inv_a + 127) / 255) as u8;
        }
        out
    } else {
        dyn_img.to_rgb8()
    };

    let orig_w = rgb_src.width() as usize;
    let orig_h = rgb_src.height() as usize;
    let (rh, rw) = smart_resize(
        orig_h,
        orig_w,
        VIT_PATCH * VIT_MERGE,
        DEFAULT_VISION_MIN_PIXELS.min(cap_pixels),
        cap_pixels,
    )?;
    let rgb = if orig_h == rh && orig_w == rw {
        rgb_src
    } else {
        image::imageops::resize(&rgb_src, rw as u32, rh as u32, FilterType::CatmullRom)
    };
    let raw_rgb = rgb.as_raw();

    let grid_h = rh / VIT_PATCH;
    let grid_w = rw / VIT_PATCH;
    let n_patches = grid_h * grid_w;
    if n_patches > vis::MAX_PATCHES as usize {
        return Err(format!(
            "image patch count {n_patches} exceeds Ring-0 ViT cap {}",
            vis::MAX_PATCHES
        ));
    }
    let blocks_h = grid_h / VIT_MERGE;
    let blocks_w = grid_w / VIT_MERGE;

    let mut patches_bf16 = vec![0u8; n_patches * vis::PATCH_DIM * 2];
    let mut p_idx = 0usize;
    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..VIT_MERGE {
                for mw in 0..VIT_MERGE {
                    let row = bh * VIT_MERGE + mh;
                    let col = bw * VIT_MERGE + mw;
                    let dst = &mut patches_bf16
                        [p_idx * vis::PATCH_DIM * 2..(p_idx + 1) * vis::PATCH_DIM * 2];
                    let y0 = row * VIT_PATCH;
                    let x0 = col * VIT_PATCH;
                    for py in 0..VIT_PATCH {
                        let y = y0 + py;
                        for px in 0..VIT_PATCH {
                            let x = x0 + px;
                            let rgb_off = (y * rw + x) * 3;
                            let r = f32_to_bf16((raw_rgb[rgb_off] as f32) * (2.0 / 255.0) - 1.0)
                                .to_le_bytes();
                            let g = f32_to_bf16((raw_rgb[rgb_off + 1] as f32) * (2.0 / 255.0) - 1.0)
                                .to_le_bytes();
                            let b = f32_to_bf16((raw_rgb[rgb_off + 2] as f32) * (2.0 / 255.0) - 1.0)
                                .to_le_bytes();
                            let pxy = py * VIT_PATCH + px;
                            let put_bf16 = |dst: &mut [u8], elem: usize, v: [u8; 2]| {
                                dst[elem * 2] = v[0];
                                dst[elem * 2 + 1] = v[1];
                            };
                            put_bf16(dst, pxy, r);
                            put_bf16(dst, 256 + pxy, r);
                            put_bf16(dst, 512 + pxy, g);
                            put_bf16(dst, 768 + pxy, g);
                            put_bf16(dst, 1024 + pxy, b);
                            put_bf16(dst, 1280 + pxy, b);
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        grid_h: grid_h as u32,
        grid_w: grid_w as u32,
        num_tokens: n_patches / (VIT_MERGE * VIT_MERGE),
        patches_bf16,
    })
}

fn resolve_vision_safetensors_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let idx_path = path.join("model.safetensors.index.json");
        if idx_path.is_file() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
            let val: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
            if let Some(shard) = val
                .get("weight_map")
                .and_then(|wm| wm.get("model.visual.patch_embed.proj.weight"))
                .and_then(|s| s.as_str())
            {
                return Ok(path.join(shard));
            }
        }
        let single = path.join("model.safetensors");
        if single.is_file() {
            return Ok(single);
        }
    }
    Err(format!(
        "cannot locate vision safetensors from {}",
        path.display()
    ))
}

/// `smart_resize` matching `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("image has zero dimension".into());
    }
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > 200.0 {
        return Err(format!("image aspect ratio {aspect:.1} exceeds 200"));
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64) / f).round().max(1.0) as usize * factor;
    let mut w_bar = ((width as f64) / f).round().max(1.0) as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64) / beta / f).floor() as usize * factor).max(factor);
        w_bar = (((width as f64) / beta / f).floor() as usize * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / ((height * width) as f64)).sqrt();
        h_bar = (((height as f64) * beta / f).ceil() as usize * factor).max(factor);
        w_bar = (((width as f64) * beta / f).ceil() as usize * factor).max(factor);
        while h_bar * w_bar > max_pixels && (h_bar > factor || w_bar > factor) {
            if h_bar >= w_bar && h_bar > factor {
                h_bar -= factor;
            } else if w_bar > factor {
                w_bar -= factor;
            } else {
                break;
            }
        }
    }
    Ok((h_bar, w_bar))
}

/// Decode an OpenAI `image_url` string (`data:image/...;base64,...` or raw base64) into image bytes.
pub fn decode_image_url_bytes(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        let rest = &trimmed[5..];
        let Some((meta, data)) = rest.split_once(',') else {
            return Err("malformed data: URI (missing comma)".into());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err("only base64 data: image URIs are supported".into());
        }
        return base64_decode(data);
    }
    if trimmed.len() >= 7
        && (trimmed[..7].eq_ignore_ascii_case("http://")
            || (trimmed.len() >= 8 && trimmed[..8].eq_ignore_ascii_case("https://")))
    {
        return Err(
            "remote HTTP image URLs are not fetched directly by host-proxy; pass data:image/...;base64,..."
                .into(),
        );
    }
    base64_decode(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageFormat;

    #[test]
    fn glimmer_smart_resize_and_patchify_layout() {
        assert_eq!(glimmer_smart_resize(224, 224, 28, 1024).unwrap(), (224, 224));
        let (rh, rw) = glimmer_smart_resize(1080, 1920, 28, 1024).unwrap();
        assert_eq!(rh % 28, 0);
        assert_eq!(rw % 28, 0);
        assert!((rh / 28) * (rw / 28) <= 1024);
        assert!(rw > rh);

        // Asymmetric 28x56 RGB image: top-left (0,0) = pure red (255,0,0), bottom-right (27,55) = pure blue (0,0,255)
        let mut img = RgbImage::new(56, 28);
        for y in 0..28 {
            for x in 0..56 {
                img.put_pixel(x, y, image::Rgb([0, 255, 0]));
            }
        }
        img.put_pixel(0, 0, image::Rgb([255, 0, 0]));
        img.put_pixel(55, 27, image::Rgb([0, 0, 255]));
        let mut png = Vec::new();
        DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();

        let prep = preprocess_glimmer_image_bytes(&png, DEFAULT_VISION_MAX_PIXELS).unwrap();
        assert_eq!((prep.grid_h, prep.grid_w, prep.num_tokens), (2, 4, 2));
        assert_eq!(prep.patches_bf16.len(), 8 * gl_vis::PATCH_DIM_PAD * 2);

        let read_bf16 = |patch: usize, elem: usize| -> f32 {
            let off = (patch * gl_vis::PATCH_DIM_PAD + elem) * 2;
            let bits = u16::from_le_bytes([prep.patches_bf16[off], prep.patches_bf16[off + 1]]);
            f32::from_bits((bits as u32) << 16)
        };
        // Patch 0, pixel (0,0): R=+1, G=-1, B=-1 in BOTH t=0 (0..588) and t=1 (588..1176)
        assert_eq!(read_bf16(0, 0), 1.0);
        assert_eq!(read_bf16(0, 196), -1.0);
        assert_eq!(read_bf16(0, 392), -1.0);
        assert_eq!(read_bf16(0, 588), 1.0);
        assert_eq!(read_bf16(0, 588 + 196), -1.0);
        assert_eq!(read_bf16(0, 588 + 392), -1.0);
        // Zero padding beyond 1176
        assert_eq!(read_bf16(0, 1176), 0.0);
        assert_eq!(read_bf16(0, 1215), 0.0);
        // Patch 7 (row=1, col=3), pixel (13,13): R=-1, G=-1, B=+1
        let last_px = 13 * 14 + 13;
        assert_eq!(read_bf16(7, last_px), -1.0);
        assert_eq!(read_bf16(7, 392 + last_px), 1.0);
        assert_eq!(read_bf16(7, 588 + 392 + last_px), 1.0);
    }
}
