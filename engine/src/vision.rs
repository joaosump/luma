//! Image input for V4.1's vision tower, as DeepSeek's reference `image_processor.py` prepares it.
//!
//! An image becomes an `n_vit_h x n_vit_w` grid of 14x14 patches for the ViT, and an `n_llm_h x n_llm_w` token grid
//! after the aligner's 3x3 merge, which the language model sees as
//!
//! ```text
//! [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
//! ```
//!
//! Every position of that span carries the image token id; the token type tells them apart. IMAGE slots take the
//! aligner rows in reading order, the delimiters take learned embeddings.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader};
use sha2::{Digest, Sha256};

pub const PATCH: usize = 14;
pub const DOWNSAMPLE: usize = 3;
pub const MAX_TOKENS: usize = 1024;
pub const MIN_PIXELS: usize = 544 * 544;
/// `<｜image｜>`: the prompt placeholder, and the id every position of an image span carries
pub const IMAGE_TOKEN_ID: u32 = 129264;

pub const IMAGE_START: i8 = 0;
pub const IMAGE: i8 = 1;
pub const IMAGE_NEW_LINE: i8 = 2;
pub const IMAGE_END: i8 = 3;

/// An image's pixels for the ViT.
#[derive(Debug, Clone)]
pub enum Pixels {
    /// [n_vit_h * n_vit_w][3 * 14 * 14], channel-major within a patch, values in [-1, 1]
    Patches(Vec<f32>),
    /// an image seen before: its patches are made when they are asked for
    Source(Source),
}

/// One image and where its span sits in the prompt.
#[derive(Debug, Clone)]
pub struct ImageInput {
    /// first prompt position of the span
    pub start: usize,
    pub pixels: Pixels,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    /// one per span position: IMAGE_START / IMAGE / IMAGE_NEW_LINE / IMAGE_END
    pub types: Vec<i8>,
    /// content hash of the decoded image (prefix-cache key)
    pub hash: u64,
}

impl ImageInput {
    pub fn len(&self) -> usize {
        self.types.len()
    }
    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
    }

    /// The patches (`Pixels::Patches`), decoded now unless the image came with them.
    pub fn patches(&self) -> Result<Cow<'_, [f32]>> {
        match &self.pixels {
            Pixels::Patches(p) => Ok(Cow::Borrowed(p)),
            Pixels::Source(s) => match s.load(self.start)?.pixels {
                Pixels::Patches(p) => Ok(Cow::Owned(p)),
                Pixels::Source(_) => unreachable!("load makes patches"),
            },
        }
    }
}

pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

fn llm_grid(best_h: usize, best_w: usize) -> (usize, usize) {
    ((best_h / PATCH).div_ceil(DOWNSAMPLE), (best_w / PATCH).div_ceil(DOWNSAMPLE))
}

fn solve_resize_ratio(height: f64, width: f64) -> (usize, usize) {
    let r = height / width;
    let max_w = ((MAX_TOKENS - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let max_h = max_w * r;
    let cell = PATCH * DOWNSAMPLE;
    if max_w < 1.0 {
        return ((MAX_TOKENS - 2) / 2 * cell, cell);
    }
    if max_h < 1.0 {
        return (cell, (MAX_TOKENS - 3) * cell);
    }
    let beta = (max_w.floor() * cell as f64 / width).min(max_h.floor() * cell as f64 / height);
    (((height * beta) / PATCH as f64).floor() as usize * PATCH, ((width * beta) / PATCH as f64).floor() as usize * PATCH)
}

/// (n_llm_h, n_llm_w, best_height, best_width) for an image of this size: `plan_image_grid` in the reference
pub fn plan_grid(width: usize, height: usize) -> (usize, usize, usize, usize) {
    let (mut w, mut h) = (width as f64, height as f64);
    if w * h > 0.0 && w * h < MIN_PIXELS as f64 {
        let ratio = (MIN_PIXELS as f64 / (w * h)).sqrt();
        w = (w * ratio).trunc();
        h = (h * ratio).trunc();
    }
    let (mut best_w, mut best_h) = ((w / PATCH as f64).ceil() as usize * PATCH, (h / PATCH as f64).ceil() as usize * PATCH);
    let (mut lh, mut lw) = llm_grid(best_h, best_w);
    if num_image_tokens(lh, lw) > MAX_TOKENS {
        (best_h, best_w) = solve_resize_ratio(h, w);
        (lh, lw) = llm_grid(best_h, best_w);
        assert!(num_image_tokens(lh, lw) <= MAX_TOKENS);
    }
    (lh, lw, best_h, best_w)
}

pub fn token_types(n_llm_h: usize, n_llm_w: usize) -> Vec<i8> {
    let mut t = Vec::with_capacity(num_image_tokens(n_llm_h, n_llm_w));
    t.push(IMAGE_START);
    for _ in 0..n_llm_h {
        t.extend(std::iter::repeat_n(IMAGE, n_llm_w));
        t.push(IMAGE_NEW_LINE);
    }
    t.push(IMAGE_END);
    t
}

// ---- Pillow's BICUBIC resize (libImaging/Resample.c), bit for bit: the ViT turns a 0.3% pixel difference on
// text into ~25% at its output, so an approximate resampler is not good enough.

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// (bounds [xmin, xcount] per output pixel, fixed-point coefficients [out][ksize], ksize)
fn coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let (mut bounds, mut kk) = (Vec::with_capacity(out_size), vec![0i32; out_size * ksize]);
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for x in 0..xmax {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for x in 0..ksize {
            let v = if x < xmax && ww != 0.0 { k[x] / ww } else if x < xmax { k[x] } else { 0.0 };
            let f = v * (1u32 << PRECISION_BITS) as f64;
            kk[xx * ksize + x] = if v < 0.0 { (-0.5 + f) as i32 } else { (0.5 + f) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    (bounds, kk, ksize)
}

fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `Image.resize((w, h), BICUBIC)` on an RGB image: horizontal pass, then vertical, 8-bit between them
pub fn pil_resize(img: &image::RgbImage, w: usize, h: usize) -> image::RgbImage {
    let (w0, h0) = (img.width() as usize, img.height() as usize);
    let src = img.as_raw();
    let mut tmp = src.clone();
    let mut tw = w0;
    if w != w0 {
        let (b, kk, ks) = coeffs(w0, w);
        let mut out = vec![0u8; w * h0 * 3];
        for y in 0..h0 {
            for xx in 0..w {
                let (xmin, xn) = b[xx];
                let k = &kk[xx * ks..];
                for c in 0..3 {
                    let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                    for x in 0..xn {
                        ss = ss.wrapping_add(src[(y * w0 + xmin + x) * 3 + c] as i32 * k[x]);
                    }
                    out[(y * w + xx) * 3 + c] = clip8(ss);
                }
            }
        }
        tmp = out;
        tw = w;
    }
    if h != h0 {
        let (b, kk, ks) = coeffs(h0, h);
        let mut out = vec![0u8; tw * h * 3];
        for yy in 0..h {
            let (ymin, yn) = b[yy];
            let k = &kk[yy * ks..];
            for x in 0..tw {
                for c in 0..3 {
                    let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                    for y in 0..yn {
                        ss = ss.wrapping_add(tmp[((ymin + y) * tw + x) * 3 + c] as i32 * k[y]);
                    }
                    out[(yy * tw + x) * 3 + c] = clip8(ss);
                }
            }
        }
        tmp = out;
    }
    image::RgbImage::from_raw(w as u32, h as u32, tmp).expect("resize buffer")
}

/// Encoded bytes of a data URL (base64 or percent-encoded body).
pub fn data_url_bytes(url: &str) -> Result<Vec<u8>> {
    let (header, payload) = url.split_once(',').context("data URL without a comma")?;
    if header.to_ascii_lowercase().contains(";base64") {
        let clean: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        let b64 = base64::engine::GeneralPurpose::new(
            &base64::alphabet::STANDARD,
            base64::engine::GeneralPurposeConfig::new().with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
        );
        return b64.decode(clean).context("data URL: bad base64");
    }
    let b = payload.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(v) = hex {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    Ok(out)
}

/// Decode, pad and patchify one image (the reference's `load_image`), for a span starting at `start`.
pub fn load(bytes: &[u8], start: usize) -> Result<ImageInput> {
    let reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .context("image: unsupported or corrupt data (PNG, JPEG, GIF, WebP)")?;
    let mut dec = reader.into_decoder().context("image: unsupported or corrupt data (PNG, JPEG, GIF, WebP)")?;
    let orient = dec.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(dec).context("image: unsupported or corrupt data (PNG, JPEG, GIF, WebP)")?;
    dyn_img.apply_orientation(orient);
    let img = dyn_img.to_rgb8();
    let (w0, h0) = (img.width() as usize, img.height() as usize);
    if w0 == 0 || h0 == 0 {
        bail!("image: empty ({w0}x{h0})");
    }
    let (n_llm_h, n_llm_w, best_h, best_w) = plan_grid(w0, h0);
    // ImageOps.pad: fit inside (best_w, best_h) keeping the aspect ratio (Python rounding), bicubic, center on gray
    let (im_r, dst_r) = (w0 as f64 / h0 as f64, best_w as f64 / best_h as f64);
    let (mut rw, mut rh) = (best_w, best_h);
    if im_r != dst_r {
        if im_r > dst_r {
            rh = (h0 as f64 / w0 as f64 * best_w as f64).round_ties_even() as usize;
        } else {
            rw = (w0 as f64 / h0 as f64 * best_h as f64).round_ties_even() as usize;
        }
    }
    let (rw, rh) = (rw.max(1), rh.max(1));
    let resized = if (rw, rh) == (w0, h0) { img } else { pil_resize(&img, rw, rh) };
    let mut canvas = image::RgbImage::from_pixel(best_w as u32, best_h as u32, image::Rgb([127, 127, 127]));
    let (x0, y0) = if rw != best_w {
        (((best_w - rw) as f64 * 0.5).round_ties_even() as i64, 0)
    } else {
        (0, ((best_h - rh) as f64 * 0.5).round_ties_even() as i64)
    };
    image::imageops::replace(&mut canvas, &resized, x0, y0);
    let (n_vit_h, n_vit_w) = (best_h / PATCH, best_w / PATCH);
    let mut patches = vec![0f32; n_vit_h * n_vit_w * 3 * PATCH * PATCH];
    for py in 0..n_vit_h {
        for px in 0..n_vit_w {
            let base = (py * n_vit_w + px) * 3 * PATCH * PATCH;
            for y in 0..PATCH {
                for x in 0..PATCH {
                    let p = canvas.get_pixel((px * PATCH + x) as u32, (py * PATCH + y) as u32);
                    for c in 0..3 {
                        patches[base + c * PATCH * PATCH + y * PATCH + x] = (p[c] as f32 / 255.0 - 0.5) / 0.5;
                    }
                }
            }
        }
    }
    // FNV-1a over the canvas: identical images share a cache key, different ones don't
    let hash = canvas.as_raw().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    Ok(ImageInput { start, pixels: Pixels::Patches(patches), n_vit_h, n_vit_w, n_llm_h, n_llm_w, types: token_types(n_llm_h, n_llm_w), hash })
}

/// An image as a request brings it.
#[derive(Debug, Clone)]
pub enum Source {
    DataUrl(String),
    Bytes(Vec<u8>),
}

impl Source {
    fn load(&self, start: usize) -> Result<ImageInput> {
        match self {
            Source::DataUrl(u) => load(&data_url_bytes(u)?, start),
            Source::Bytes(b) => load(b, start),
        }
    }

    fn key(&self) -> [u8; 32] {
        let (kind, b) = match self {
            Source::DataUrl(u) => (0u8, u.as_bytes()),
            Source::Bytes(b) => (1, &b[..]),
        };
        Sha256::new().chain_update([kind]).chain_update(b).finalize().into()
    }
}

/// what a prompt needs of an image whose pixels it does not: the ViT grid and the content hash
#[derive(Clone, Copy)]
struct Known {
    n_vit_h: usize,
    n_vit_w: usize,
    hash: u64,
}

/// images remembered: about 100 bytes each
const KNOWN: usize = 1024;

/// The images seen lately, by the SHA-256 of what the request sent for them. A conversation sends all its images again
/// with every turn, and nearly all of them are in the KV cache by then: those are not decoded again.
#[derive(Default)]
pub struct Images {
    /// with the time of the last use, counted in uses
    known: Mutex<(HashMap<[u8; 32], (Known, u64)>, u64)>,
}

impl Images {
    fn get(&self, key: &[u8; 32]) -> Option<Known> {
        let (known, now) = &mut *self.known.lock().unwrap();
        *now += 1;
        let (k, used) = known.get_mut(key)?;
        *used = *now;
        Some(*k)
    }

    fn put(&self, key: [u8; 32], k: Known) {
        let (known, now) = &mut *self.known.lock().unwrap();
        *now += 1;
        if known.len() >= KNOWN && !known.contains_key(&key) {
            let oldest = *known.iter().min_by_key(|(_, (_, used))| *used).unwrap().0;
            known.remove(&oldest);
        }
        known.insert(key, (k, *now));
    }

    /// One image for a span starting at `start`; one not seen lately comes with its patches.
    fn input(&self, src: Source, start: usize) -> Result<ImageInput> {
        let key = src.key();
        if let Some(Known { n_vit_h, n_vit_w, hash }) = self.get(&key) {
            let (n_llm_h, n_llm_w) = llm_grid(n_vit_h * PATCH, n_vit_w * PATCH);
            return Ok(ImageInput { start, pixels: Pixels::Source(src), n_vit_h, n_vit_w, n_llm_h, n_llm_w, types: token_types(n_llm_h, n_llm_w), hash });
        }
        let im = src.load(start)?;
        self.put(key, Known { n_vit_h: im.n_vit_h, n_vit_w: im.n_vit_w, hash: im.hash });
        Ok(im)
    }

    /// Expand each placeholder in `ids` into its image span. Returns the expanded ids, one [`ImageInput`] per image
    /// (with `start` set), in order.
    pub fn expand(&self, ids: &[u32], images: Vec<Source>) -> Result<(Vec<u32>, Vec<ImageInput>)> {
        let n_ph = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
        if n_ph != images.len() {
            bail!("prompt has {n_ph} image placeholders for {} images", images.len());
        }
        let (mut out, mut inputs) = (Vec::with_capacity(ids.len()), Vec::with_capacity(images.len()));
        let mut it = images.into_iter();
        for &t in ids {
            if t != IMAGE_TOKEN_ID {
                out.push(t);
                continue;
            }
            let im = self.input(it.next().unwrap(), out.len())?;
            out.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, im.len()));
            inputs.push(im);
        }
        Ok((out, inputs))
    }
}

/// The prompt as a cache key: every image position carries the same token id, so those positions are
/// keyed by the image's content hash (and their offset in the span) instead. The live-prefix match and the parked
/// conversations both compare keys, so a different image never reuses a cached prefix.
pub fn cache_key(prompt: &[u32], images: &[ImageInput]) -> Vec<u32> {
    let mut key = prompt.to_vec();
    for im in images {
        for (i, k) in key[im.start..im.start + im.len()].iter_mut().enumerate() {
            *k = 0xf000_0000 | ((im.hash as u32 ^ (im.hash >> 32) as u32 ^ i as u32) & 0x0fff_ffff);
        }
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_matches_reference() {
        // values from the reference plan_image_grid (fp8-1017/inference/image_processor.py)
        assert_eq!(plan_grid(640, 480), (12, 16, 490, 644));
        assert_eq!(plan_grid(100, 100), (13, 13, 546, 546));
        assert_eq!(plan_grid(4000, 3000), (27, 36, 1134, 1512));
        assert_eq!(plan_grid(4000, 100), (3, 96, 112, 4004));
        assert_eq!(plan_grid(100, 4000), (96, 3, 4004, 112));
        assert_eq!(plan_grid(1920, 1080), (23, 41, 966, 1708));
        assert_eq!(plan_grid(544, 544), (13, 13, 546, 546));
        assert_eq!(plan_grid(1, 1), (13, 13, 546, 546));
        assert_eq!(num_image_tokens(14, 18), 14 * 19 + 2);
    }

    #[test]
    fn data_urls() {
        assert_eq!(data_url_bytes("data:image/png;base64,aGk=").unwrap(), b"hi");
        assert_eq!(data_url_bytes("data:image/png;BASE64,aGk=").unwrap(), b"hi");
        assert_eq!(data_url_bytes("data:image/png;Base64, aG\nk ").unwrap(), b"hi");
        assert_eq!(data_url_bytes("data:image/png;base64,aGk").unwrap(), b"hi");
        assert_eq!(data_url_bytes("data:text/plain,a%20b").unwrap(), b"a b");
    }

    #[test]
    fn exif_orientation_applied_before_resize() {
        // Encode a 64x32 landscape image whose top half is bright red and bottom half is bright blue.
        let mut raw = image::RgbImage::new(64, 32);
        for y in 0..32 {
            for x in 0..64 {
                raw.put_pixel(x, y, if y < 16 { image::Rgb([240, 10, 10]) } else { image::Rgb([10, 10, 240]) });
            }
        }
        let mut plain_jpeg = std::io::Cursor::new(vec![]);
        raw.write_to(&mut plain_jpeg, image::ImageFormat::Jpeg).unwrap();
        let plain_bytes = plain_jpeg.into_inner();
        assert_eq!(&plain_bytes[..2], &[0xff, 0xd8]);

        // Inject a minimal big-endian EXIF APP1 segment with Orientation = 6 (90° CW) right after SOI.
        let mut exif_payload: Vec<u8> = Vec::new();
        exif_payload.extend_from_slice(b"Exif\0\0");
        exif_payload.extend_from_slice(b"MM\x00\x2a"); // big-endian TIFF header
        exif_payload.extend_from_slice(&8u32.to_be_bytes()); // offset to IFD0
        exif_payload.extend_from_slice(&1u16.to_be_bytes()); // 1 directory entry
        exif_payload.extend_from_slice(&0x0112u16.to_be_bytes()); // Orientation tag
        exif_payload.extend_from_slice(&3u16.to_be_bytes()); // SHORT
        exif_payload.extend_from_slice(&1u32.to_be_bytes()); // count = 1
        exif_payload.extend_from_slice(&6u16.to_be_bytes()); // value = 6 (Rotate90 CW)
        exif_payload.extend_from_slice(&0u16.to_be_bytes()); // padding
        exif_payload.extend_from_slice(&0u32.to_be_bytes()); // next IFD offset = 0

        let app1_len = (exif_payload.len() + 2) as u16;
        let mut exif_jpeg = Vec::with_capacity(plain_bytes.len() + exif_payload.len() + 4);
        exif_jpeg.extend_from_slice(&plain_bytes[..2]);
        exif_jpeg.extend_from_slice(&[0xff, 0xe1]);
        exif_jpeg.extend_from_slice(&app1_len.to_be_bytes());
        exif_jpeg.extend_from_slice(&exif_payload);
        exif_jpeg.extend_from_slice(&plain_bytes[2..]);

        let landscape = load(&plain_bytes, 0).unwrap();
        let rotated = load(&exif_jpeg, 0).unwrap();
        // 64x32 -> landscape grid (n_vit_w > n_vit_h); after 90° CW rotation -> 32x64 portrait grid (n_vit_h > n_vit_w)
        assert!(landscape.n_vit_w > landscape.n_vit_h);
        assert_eq!((rotated.n_vit_h, rotated.n_vit_w), (landscape.n_vit_w, landscape.n_vit_h));
        assert_eq!((rotated.n_llm_h, rotated.n_llm_w), (landscape.n_llm_w, landscape.n_llm_h));
        assert_ne!(rotated.hash, landscape.hash);

        // Compare directly against manually rotating the decoded plain JPEG by 90° CW.
        let mut manual = image::load_from_memory(&plain_bytes).unwrap();
        manual.apply_orientation(Orientation::Rotate90);
        let mut manual_png = std::io::Cursor::new(vec![]);
        manual.write_to(&mut manual_png, image::ImageFormat::Png).unwrap();
        let expected = load(manual_png.get_ref(), 0).unwrap();
        assert_eq!(rotated.patches().unwrap(), expected.patches().unwrap());
        assert_eq!(rotated.hash, expected.hash);
    }

    #[test]
    fn cache_key_depends_on_image_content() {
        let png = |v: u8| {
            let mut b = std::io::Cursor::new(vec![]);
            image::RgbImage::from_pixel(32, 24, image::Rgb([v, v, v])).write_to(&mut b, image::ImageFormat::Png).unwrap();
            b.into_inner()
        };
        let ids = [1, IMAGE_TOKEN_ID, 2];
        let expand = |v| Images::default().expand(&ids, vec![Source::Bytes(png(v))]).unwrap();
        let (pa, ia) = expand(10);
        let (pb, ib) = expand(200);
        assert_eq!(pa, pb);
        assert_eq!(ia[0].start, 1);
        assert_eq!(pa.len(), 2 + ia[0].len());
        let (ka, kb) = (cache_key(&pa, &ia), cache_key(&pb, &ib));
        assert_eq!(ka[0], 1);
        assert_eq!(ka.last(), Some(&2));
        assert_ne!(ka[1..pa.len() - 1], kb[1..pb.len() - 1]);
        assert_eq!(ka, cache_key(&pa, &expand(10).1));
    }

    #[test]
    fn remembered_images_are_bounded_and_the_latest() {
        let im = Images::default();
        let key = |i: usize| Source::Bytes(i.to_le_bytes().to_vec()).key();
        (0..KNOWN).for_each(|i| im.put(key(i), Known { n_vit_h: i, n_vit_w: 1, hash: 0 }));
        assert_eq!(im.get(&key(0)).unwrap().n_vit_h, 0);
        im.put(key(KNOWN), Known { n_vit_h: KNOWN, n_vit_w: 1, hash: 0 });
        assert_eq!(im.known.lock().unwrap().0.len(), KNOWN);
        assert!(im.get(&key(1)).is_none());
        assert!([0, 2, KNOWN].iter().all(|&i| im.get(&key(i)).unwrap().n_vit_h == i));
    }
}
