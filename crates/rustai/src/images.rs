//! Image input for vision-language models: decode PNG/JPEG/WebP/GIF/BMP from `data:` URLs or bytes
//! into RGB8, downscaling very large images (vision-token count, and so CPU time, grows with size).

use anyhow::{Context, Result, bail};
use base64::Engine as _;

use crate::engine::Image;

/// Longest side kept; larger images are scaled down (aspect ratio preserved).
pub const MAX_SIDE: u32 = 1280;
/// Largest accepted encoded image.
pub const MAX_BYTES: usize = 20 * 1024 * 1024;

/// Decode an OpenAI-style `image_url`. Only `data:image/...;base64,...` URLs are accepted: the
/// server never fetches remote URLs on a client's behalf.
pub fn from_data_url(url: &str) -> Result<Image> {
    let Some(rest) = url.strip_prefix("data:") else {
        bail!(
            "only base64 data: URLs are supported for images (the server does not download remote URLs)"
        );
    };
    let Some((meta, data)) = rest.split_once(',') else {
        bail!("malformed data: URL")
    };
    if !meta.ends_with(";base64") {
        bail!("image data: URL must be base64-encoded");
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.trim())
        .context("invalid base64 in image data: URL")?;
    from_bytes(&bytes)
}

pub fn from_bytes(bytes: &[u8]) -> Result<Image> {
    if bytes.len() > MAX_BYTES {
        bail!("image is larger than {} MB", MAX_BYTES / 1024 / 1024);
    }
    let img = image::load_from_memory(bytes)
        .context("unsupported or corrupt image (use PNG, JPEG, WebP, GIF or BMP)")?;
    let img = if img.width().max(img.height()) > MAX_SIDE {
        img.resize(MAX_SIDE, MAX_SIDE, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let rgb = img.to_rgb8();
    Ok(Image {
        width: rgb.width(),
        height: rgb.height(),
        rgb: rgb.into_raw(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([10, 20, 30]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn decodes_data_url() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(png(4, 3));
        let img = from_data_url(&format!("data:image/png;base64,{b64}")).unwrap();
        assert_eq!((img.width, img.height, img.rgb.len()), (4, 3, 36));
        assert_eq!(&img.rgb[..3], &[10, 20, 30]);
    }

    #[test]
    fn downscales_large() {
        let img = from_bytes(&png(2560, 1000)).unwrap();
        assert_eq!(img.width, MAX_SIDE);
        assert_eq!(img.height, 500);
    }

    #[test]
    fn rejects_remote_and_garbage() {
        assert!(from_data_url("https://example.com/a.png").is_err());
        assert!(from_data_url("data:image/png;base64,!!!").is_err());
        assert!(from_bytes(b"not an image").is_err());
    }
}
