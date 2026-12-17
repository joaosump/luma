//! [qwen4exp] Image input: what a request's images are to the engine, and their rotary positions.
//!
//! The encoder (Strata's `strata-vision`, run by the server) turns an image into nx * ny rows of the model's width, row i
//! at (x, y) = (i % nx, i / nx). The prompt holds one `<|image_pad|>` cell per row, in a run after `<|vision_start|>`;
//! the engine feeds those rows in place of the pad token's embedding (the PLE hash keeps reading the pad's id,
//! `qwen4exp.ple.image_token_id`), only through the batched prefill.
//!
//! Positions are llama.cpp mtmd's for interleaved M-RoPE (`rope.dimension_sections` 11 / 11 / 10 / 0: rotary pair i
//! takes stream i % 3, time t, height h, width w): text counts up by one with t = h = w; an image's cells share
//! t = p and take h = p + y, w = p + x; the text after it continues at p + max(nx, ny). So past the prompt a cell's
//! rotary position is cell + delta.

use anyhow::{Result, bail, ensure};
use std::sync::Arc;

/// `<|image_pad|>`, also `qwen4exp.ple.image_token_id`
pub const IMAGE_PAD: u32 = 248056;

/// One image of a request: its run of `<|image_pad|>` cells in the prompt and the encoder's rows for them.
#[derive(Debug, Clone)]
pub struct QwenImage {
    /// the first prompt cell of its `<|image_pad|>` run (nx * ny cells)
    pub start: usize,
    pub nx: usize,
    pub ny: usize,
    /// identity in the prefix cache: a hash of the image's bytes as encoded (the same bytes, the same rows)
    pub key: u64,
    /// [nx * ny][width] f32, row i at (x, y) = (i % nx, i / nx)
    pub rows: Arc<Vec<f32>>,
}

impl QwenImage {
    pub fn len(&self) -> usize {
        self.nx * self.ny
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// what the prefix cache compares: the image's cells and its identity
    pub fn identity(&self) -> (usize, u64) {
        let g = (self.nx as u64) << 32 | self.ny as u64;
        (self.start, self.key ^ g.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }
}

/// A request's image layout: the rotary positions of its prompt cells and what follows them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImagePlan {
    /// per prompt cell (t, h, w), [n][3]
    pub mrope: Vec<i32>,
    /// past the prompt a cell's rotary position is cell + delta (<= 0: the positions images did not use)
    pub delta: i64,
}

impl ImagePlan {
    /// the (t, h, w) of `cell` (any cell: past the prompt, cell + delta on every stream)
    pub fn pos(&self, cell: usize) -> [i32; 3] {
        let n = self.mrope.len() / 3;
        if cell < n {
            [self.mrope[cell * 3], self.mrope[cell * 3 + 1], self.mrope[cell * 3 + 2]]
        } else {
            let p = (cell as i64 + self.delta) as i32;
            [p, p, p]
        }
    }
}

/// The layout of `images` over the prompt `ids` (Strata's `build_images`): each image must sit on a run of exactly
/// nx * ny `<|image_pad|>` cells starting at its `start`, in order, and the prompt cannot end in an image.
pub fn plan(ids: &[u32], images: &[QwenImage], width: usize) -> Result<ImagePlan> {
    let n = ids.len();
    let mut mrope = vec![0i32; n * 3];
    let (mut p, mut i, mut k) = (0i64, 0usize, 0usize);
    while i < n {
        if ids[i] != IMAGE_PAD {
            mrope[i * 3..i * 3 + 3].fill(p as i32);
            p += 1;
            i += 1;
            continue;
        }
        let Some(im) = images.get(k) else { bail!("the prompt has more images than the request sent (an image pad at token {i})") };
        k += 1;
        ensure!(im.start == i, "image {k} starts at token {} but its pads at {i}", im.start);
        ensure!(im.nx > 0 && im.ny > 0, "image {k}: an empty {}x{} grid", im.nx, im.ny);
        ensure!(im.rows.len() == im.len() * width, "image {k}: {} values for {} rows of width {width}", im.rows.len(), im.len());
        let m = im.len();
        ensure!(i + m <= n && ids[i..i + m].iter().all(|&t| t == IMAGE_PAD), "image {k} has {m} rows but fewer image pads");
        for j in 0..m {
            let (y, x) = ((j / im.nx) as i64, (j % im.nx) as i64);
            mrope[(i + j) * 3..(i + j) * 3 + 3].copy_from_slice(&[p as i32, (p + y) as i32, (p + x) as i32]);
        }
        i += m;
        p += im.nx.max(im.ny) as i64;
    }
    ensure!(k == images.len(), "the request sent {} images, the prompt has {k}", images.len());
    ensure!(n == 0 || ids[n - 1] != IMAGE_PAD, "the prompt cannot end in an image");
    Ok(ImagePlan { mrope, delta: p - n as i64 })
}

/// The image row of prompt cell `cell`, if it is an image cell (`images` in prompt order, as `plan` checked them).
pub fn row_at(images: &[QwenImage], cell: usize, width: usize) -> Option<&[f32]> {
    let im = images.iter().find(|im| cell >= im.start && cell < im.start + im.len())?;
    let j = cell - im.start;
    Some(&im.rows[j * width..(j + 1) * width])
}

/// whether any of `images` has a cell in [a, b)
pub fn any_in(images: &[QwenImage], a: usize, b: usize) -> bool {
    images.iter().any(|im| im.start < b && im.start + im.len() > a)
}

/// The prompt as the prefix cache compares it (snapshots, the live sequence, what each cache cell holds): every image
/// cell's id replaced by a value of its image's identity and its place in the image, at or above 2^31 where no token id
/// is, so two different images on the same run of pads never match. `images` as `plan` checked them.
pub fn keyed(ids: &[u32], images: &[QwenImage]) -> Vec<u32> {
    let mut k = ids.to_vec();
    for im in images {
        let (_, id) = im.identity();
        for j in 0..im.len() {
            let h = (id ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            k[im.start + j] = 0x8000_0000 | (h >> 33) as u32;
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(start: usize, nx: usize, ny: usize, key: u64) -> QwenImage {
        QwenImage { start, nx, ny, key, rows: Arc::new(vec![0.5; nx * ny * 4]) }
    }

    #[test]
    fn positions_follow_mtmd() {
        // 2 text, a 3 x 2 image (6 cells), 2 text
        let mut ids = vec![1, 2];
        ids.extend([IMAGE_PAD; 6]);
        ids.extend([3, 4]);
        let p = plan(&ids, &[img(2, 3, 2, 7)], 4).unwrap();
        assert_eq!(p.pos(0), [0, 0, 0]);
        assert_eq!(p.pos(1), [1, 1, 1]);
        // cell 2 + j: t = 2, h = 2 + j / 3, w = 2 + j % 3
        assert_eq!(p.pos(2), [2, 2, 2]);
        assert_eq!(p.pos(4), [2, 2, 4]);
        assert_eq!(p.pos(5), [2, 3, 2]);
        assert_eq!(p.pos(7), [2, 3, 4]);
        // text continues at 2 + max(3, 2) = 5
        assert_eq!(p.pos(8), [5, 5, 5]);
        assert_eq!(p.pos(9), [6, 6, 6]);
        // past the prompt (10 cells): cell + delta, delta = 7 - 10
        assert_eq!(p.delta, -3);
        assert_eq!(p.pos(10), [7, 7, 7]);
    }

    #[test]
    fn text_is_the_identity() {
        let p = plan(&[5, 6, 7], &[], 4).unwrap();
        assert_eq!(p.mrope, vec![0, 0, 0, 1, 1, 1, 2, 2, 2]);
        assert_eq!(p.delta, 0);
    }

    #[test]
    fn mismatches_are_refused() {
        let mut ids = vec![1];
        ids.extend([IMAGE_PAD; 4]);
        ids.push(2);
        assert!(plan(&ids, &[], 4).is_err(), "pads without an image");
        assert!(plan(&ids, &[img(1, 3, 2, 0)], 4).is_err(), "more rows than pads");
        assert!(plan(&ids, &[img(2, 2, 2, 0)], 4).is_err(), "the wrong start");
        assert!(plan(&ids, &[img(1, 2, 2, 0), img(9, 1, 1, 0)], 4).is_err(), "an image the prompt does not have");
        assert!(plan(&ids[..5], &[img(1, 2, 2, 0)], 4).is_err(), "a prompt ending in an image");
        let mut short = img(1, 2, 2, 0);
        short.rows = Arc::new(vec![0.0; 3]);
        assert!(plan(&ids, &[short], 4).is_err(), "rows of the wrong width");
        assert!(plan(&ids, &[img(1, 2, 2, 0)], 4).is_ok());
    }

    #[test]
    fn keys_tell_images_apart() {
        let mut ids = vec![1, 2, 3, 4];
        ids.extend([IMAGE_PAD; 4]);
        ids.push(9);
        let (a, b) = (img(4, 2, 2, 1), img(4, 2, 2, 2));
        let (ka, kb) = (keyed(&ids, &[a.clone()]), keyed(&ids, &[b]));
        // the text is kept, the image cells differ between the images and from every token id
        assert_eq!(ka[..4], ids[..4]);
        assert_eq!(ka[8], 9);
        assert!(ka[4..8].iter().zip(&kb[4..8]).all(|(x, y)| x != y && *x >= 0x8000_0000 && *y >= 0x8000_0000));
        // the same image keys the same; its cells differ from each other
        assert_eq!(ka, keyed(&ids, &[a.clone()]));
        assert!(ka[4] != ka[5] && ka[5] != ka[6]);
        assert!(any_in(&[a.clone()], 0, 5) && !any_in(&[a.clone()], 0, 4) && !any_in(&[a], 8, 9));
    }
}
