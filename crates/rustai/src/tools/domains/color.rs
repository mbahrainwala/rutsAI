//! Colour conversion, WCAG contrast, palettes, blending and accessible pairs (ColorTool).

use anyhow::{Result, anyhow, bail};

use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

type Rgb = [f64; 3];

const NAMED: &[(&str, u32)] = &[
    ("black", 0x000000),
    ("white", 0xFFFFFF),
    ("red", 0xFF0000),
    ("lime", 0x00FF00),
    ("green", 0x008000),
    ("blue", 0x0000FF),
    ("yellow", 0xFFFF00),
    ("cyan", 0x00FFFF),
    ("aqua", 0x00FFFF),
    ("magenta", 0xFF00FF),
    ("fuchsia", 0xFF00FF),
    ("silver", 0xC0C0C0),
    ("gray", 0x808080),
    ("grey", 0x808080),
    ("maroon", 0x800000),
    ("olive", 0x808000),
    ("purple", 0x800080),
    ("teal", 0x008080),
    ("navy", 0x000080),
    ("orange", 0xFFA500),
    ("pink", 0xFFC0CB),
    ("brown", 0xA52A2A),
    ("gold", 0xFFD700),
    ("indigo", 0x4B0082),
    ("violet", 0xEE82EE),
    ("coral", 0xFF7F50),
    ("salmon", 0xFA8072),
    ("tomato", 0xFF6347),
    ("crimson", 0xDC143C),
    ("turquoise", 0x40E0D0),
    ("skyblue", 0x87CEEB),
    ("steelblue", 0x4682B4),
    ("royalblue", 0x4169E1),
    ("forestgreen", 0x228B22),
    ("khaki", 0xF0E68C),
    ("beige", 0xF5F5DC),
    ("ivory", 0xFFFFF0),
    ("lavender", 0xE6E6FA),
    ("chocolate", 0xD2691E),
    ("tan", 0xD2B48C),
    ("slategray", 0x708090),
    ("darkgray", 0xA9A9A9),
    ("lightgray", 0xD3D3D3),
    ("rebeccapurple", 0x663399),
];

fn nums(inner: &str) -> Vec<f64> {
    inner
        .split([',', ' ', '/'])
        .filter(|x| !x.trim().is_empty())
        .filter_map(|x| {
            x.trim()
                .trim_end_matches(['%', '°'])
                .trim_end_matches("deg")
                .parse()
                .ok()
        })
        .collect()
}

/// hex (#RGB, #RRGGBB, #RRGGBBAA), rgb(), hsl(), hsv(), cmyk() or a CSS name → 0–255 RGB.
pub fn parse_color(s: &str) -> Result<Rgb> {
    let t = s.trim().to_lowercase().replace(' ', "");
    if let Some((_, v)) = NAMED.iter().find(|(n, _)| *n == t) {
        return Ok([(v >> 16) as f64, ((v >> 8) & 255) as f64, (v & 255) as f64]);
    }
    let inner = |p: &str| {
        t.strip_prefix(p)
            .and_then(|r| r.trim_start_matches('a').strip_prefix('('))
            .and_then(|r| r.strip_suffix(')'))
            .map(nums)
    };
    if let Some(v) = inner("rgb") {
        if v.len() < 3 {
            bail!("rgb() needs 3 values");
        }
        return Ok([v[0], v[1], v[2]].map(|x| x.clamp(0.0, 255.0)));
    }
    if let Some(v) = inner("hsl") {
        if v.len() < 3 {
            bail!("hsl() needs 3 values");
        }
        return Ok(hsl_to_rgb([v[0], v[1], v[2]]));
    }
    if let Some(v) = inner("hsv").or_else(|| inner("hsb")) {
        if v.len() < 3 {
            bail!("hsv() needs 3 values");
        }
        return Ok(hsv_to_rgb([v[0], v[1], v[2]]));
    }
    if let Some(v) = inner("cmyk") {
        if v.len() < 4 {
            bail!("cmyk() needs 4 values");
        }
        let k = 1.0 - v[3] / 100.0;
        return Ok([v[0], v[1], v[2]].map(|c| 255.0 * (1.0 - c / 100.0) * k));
    }
    let h = t.trim_start_matches('#').trim_start_matches("0x");
    let h = match h.len() {
        3 | 4 => h.chars().take(3).flat_map(|c| [c, c]).collect::<String>(),
        6 | 8 => h[..6].to_string(),
        _ => bail!(
            "could not read colour '{s}' (use #RRGGBB, rgb(), hsl(), hsv(), cmyk() or a CSS name)"
        ),
    };
    let v = u32::from_str_radix(&h, 16).map_err(|_| anyhow!("'{s}' is not valid hex"))?;
    Ok([(v >> 16) as f64, ((v >> 8) & 255) as f64, (v & 255) as f64])
}

pub fn hex(c: Rgb) -> String {
    let [r, g, b] = c.map(|x| x.round().clamp(0.0, 255.0) as u8);
    format!("#{r:02X}{g:02X}{b:02X}")
}

pub fn rgb_to_hsl(c: Rgb) -> [f64; 3] {
    let [r, g, b] = c.map(|x| x / 255.0);
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    let l = (mx + mn) / 2.0;
    if mx == mn {
        return [0.0, 0.0, l * 100.0];
    }
    let d = mx - mn;
    let s = if l > 0.5 {
        d / (2.0 - mx - mn)
    } else {
        d / (mx + mn)
    };
    let h = if mx == r {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    [h * 60.0, s * 100.0, l * 100.0]
}

pub fn hsl_to_rgb([h, s, l]: [f64; 3]) -> Rgb {
    let (s, l) = (s.clamp(0.0, 100.0) / 100.0, l.clamp(0.0, 100.0) / 100.0);
    let h = h.rem_euclid(360.0);
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r, g, b) = sector(h, c, x);
    [(r + m) * 255.0, (g + m) * 255.0, (b + m) * 255.0]
}

fn hsv_to_rgb([h, s, v]: [f64; 3]) -> Rgb {
    let (s, v) = (s.clamp(0.0, 100.0) / 100.0, v.clamp(0.0, 100.0) / 100.0);
    let h = h.rem_euclid(360.0);
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = sector(h, c, x);
    [(r + m) * 255.0, (g + m) * 255.0, (b + m) * 255.0]
}

fn sector(h: f64, c: f64, x: f64) -> (f64, f64, f64) {
    match (h / 60.0) as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    }
}

fn rgb_to_hsv(c: Rgb) -> [f64; 3] {
    let [r, g, b] = c.map(|x| x / 255.0);
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    let h = rgb_to_hsl(c)[0];
    [
        h,
        if mx == 0.0 {
            0.0
        } else {
            (mx - mn) / mx * 100.0
        },
        mx * 100.0,
    ]
}

fn cmyk(c: Rgb) -> [f64; 4] {
    let [r, g, b] = c.map(|x| x / 255.0);
    let k = 1.0 - r.max(g).max(b);
    if k >= 1.0 {
        return [0.0, 0.0, 0.0, 100.0];
    }
    [
        (1.0 - r - k) / (1.0 - k) * 100.0,
        (1.0 - g - k) / (1.0 - k) * 100.0,
        (1.0 - b - k) / (1.0 - k) * 100.0,
        k * 100.0,
    ]
}

pub fn luminance(c: Rgb) -> f64 {
    let f = |v: f64| {
        let v = v / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
}

pub fn contrast(a: Rgb, b: Rgb) -> f64 {
    let (x, y) = (luminance(a), luminance(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

fn nearest_name(c: Rgb) -> &'static str {
    NAMED
        .iter()
        .min_by(|a, b| {
            let d = |v: u32| {
                let o = [(v >> 16) as f64, ((v >> 8) & 255) as f64, (v & 255) as f64];
                (0..3).map(|i| (o[i] - c[i]).powi(2)).sum::<f64>()
            };
            d(a.1).total_cmp(&d(b.1))
        })
        .unwrap()
        .0
}

fn describe(c: Rgb) -> String {
    let [h, s, l] = rgb_to_hsl(c);
    let [_, sv, v] = rgb_to_hsv(c);
    let k = cmyk(c);
    format!(
        "HEX:  {}\nRGB:  rgb({:.0}, {:.0}, {:.0})\nHSL:  hsl({h:.0}, {s:.0}%, {l:.0}%)\nHSV:  hsv({h:.0}, {sv:.0}%, {v:.0}%)\nCMYK: cmyk({:.0}%, {:.0}%, {:.0}%, {:.0}%)\nLuminance: {:.4}  (nearest named colour: {})",
        hex(c),
        c[0].round(),
        c[1].round(),
        c[2].round(),
        k[0],
        k[1],
        k[2],
        k[3],
        luminance(c),
        nearest_name(c)
    )
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "color_convert",
            group: "color",
            description: "Convert a colour between hex, rgb, hsl, hsv and cmyk (also accepts CSS names); shows luminance and nearest named colour.",
            keywords: "color colour convert hex rgb hsl hsv cmyk css",
            params: vec![
                req(
                    "color",
                    Ty::Str,
                    "#FF5733, rgb(255,87,51), hsl(11,100%,60%), 'teal'…",
                ),
                opt(
                    "to_format",
                    Ty::Str,
                    "all (default), hex, rgb, hsl, hsv, cmyk",
                ),
            ],
            access: Access::Pure,
            run: convert,
        },
        Tool {
            name: "color_contrast",
            group: "color",
            description: "WCAG 2.x contrast ratio between text and background colours, with AA/AAA pass/fail for normal and large text.",
            keywords: "color contrast ratio wcag accessibility aa aaa readable text background",
            params: vec![
                req("foreground", Ty::Str, "text colour"),
                req("background", Ty::Str, "background colour"),
            ],
            access: Access::Pure,
            run: contrast_tool,
        },
        Tool {
            name: "color_palette",
            group: "color",
            description: "Generate a palette from a base colour: complementary, analogous, triadic, tetradic, split_complementary, monochromatic, shades or tints.",
            keywords: "color palette scheme complementary analogous triadic monochromatic shades tints design",
            params: vec![
                req("base_color", Ty::Str, "base colour"),
                req("scheme", Ty::Str, "scheme").one_of(&[
                    "complementary",
                    "analogous",
                    "triadic",
                    "tetradic",
                    "split_complementary",
                    "monochromatic",
                    "shades",
                    "tints",
                ]),
            ],
            access: Access::Pure,
            run: palette,
        },
        Tool {
            name: "color_blend",
            group: "color",
            description: "Blend two colours at a ratio (0 = first, 1 = second) and show a gradient between them.",
            keywords: "color blend mix gradient interpolate",
            params: vec![
                req("color1", Ty::Str, "first colour"),
                req("color2", Ty::Str, "second colour"),
                opt("ratio", Ty::Num, "0–1 (default 0.5)"),
                opt("steps", Ty::Int, "gradient steps (default 5)"),
            ],
            access: Access::Pure,
            run: blend,
        },
        Tool {
            name: "color_accessibility",
            group: "color",
            description: "Accessible text colours and shades for a brand colour (WCAG AA 4.5:1).",
            keywords: "color accessibility accessible brand text colour wcag shades",
            params: vec![req("brand_color", Ty::Str, "brand colour")],
            access: Access::Pure,
            run: accessibility,
        },
    ]
}

fn convert(_: &Ctx, a: &Args) -> Result<String> {
    let c = parse_color(&a.str("color")?)?;
    let to = a
        .opt_str("to_format")
        .unwrap_or_else(|| "all".into())
        .to_lowercase();
    let full = describe(c);
    let line = |p: &str| {
        full.lines()
            .find(|l| l.to_lowercase().starts_with(p))
            .unwrap_or("")
            .to_string()
    };
    Ok(heading("Colour Conversion")
        + &match to.as_str() {
            "hex" | "rgb" | "hsl" | "hsv" | "cmyk" => line(&to),
            _ => full,
        })
}

fn grade(r: f64) -> String {
    let p = |ok: bool| if ok { "PASS" } else { "fail" };
    format!(
        "AA  normal text (4.5:1): {}\nAA  large text  (3:1):   {}\nAAA normal text (7:1):   {}\nAAA large text  (4.5:1): {}\nUI components   (3:1):   {}",
        p(r >= 4.5),
        p(r >= 3.0),
        p(r >= 7.0),
        p(r >= 4.5),
        p(r >= 3.0)
    )
}

fn contrast_tool(_: &Ctx, a: &Args) -> Result<String> {
    let f = parse_color(&a.str("foreground")?)?;
    let b = parse_color(&a.str("background")?)?;
    let r = contrast(f, b);
    Ok(format!(
        "{}Foreground: {}\nBackground: {}\nContrast ratio: {r:.2}:1\n\n{}",
        heading("WCAG Contrast"),
        hex(f),
        hex(b),
        grade(r)
    ))
}

fn palette(_: &Ctx, a: &Args) -> Result<String> {
    let base = parse_color(&a.str("base_color")?)?;
    let [h, s, l] = rgb_to_hsl(base);
    let scheme = a.str("scheme")?.trim().to_lowercase();
    let rot = |d: f64| hsl_to_rgb([h + d, s, l]);
    let cols: Vec<(String, Rgb)> = match scheme.as_str() {
        "complementary" => vec![
            ("base".into(), base),
            ("complement +180°".into(), rot(180.0)),
        ],
        "analogous" => [-60.0, -30.0, 0.0, 30.0, 60.0]
            .iter()
            .map(|d| (format!("{d:+.0}°"), rot(*d)))
            .collect(),
        "triadic" => [0.0, 120.0, 240.0]
            .iter()
            .map(|d| (format!("{d:+.0}°"), rot(*d)))
            .collect(),
        "tetradic" | "square" => [0.0, 90.0, 180.0, 270.0]
            .iter()
            .map(|d| (format!("{d:+.0}°"), rot(*d)))
            .collect(),
        "split_complementary" => [0.0, 150.0, 210.0]
            .iter()
            .map(|d| (format!("{d:+.0}°"), rot(*d)))
            .collect(),
        "monochromatic" => [15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
            .iter()
            .map(|nl| (format!("L {nl:.0}%"), hsl_to_rgb([h, s, *nl])))
            .collect(),
        "shades" => (0..6)
            .map(|i| {
                (
                    format!("{}% black", i * 15),
                    mix(base, [0.0; 3], i as f64 * 0.15),
                )
            })
            .collect(),
        "tints" => (0..6)
            .map(|i| {
                (
                    format!("{}% white", i * 15),
                    mix(base, [255.0; 3], i as f64 * 0.15),
                )
            })
            .collect(),
        _ => bail!("unknown scheme '{scheme}'"),
    };
    let mut s = heading(&format!("{} Palette", scheme.replace('_', " ")))
        + &format!("Base: {}\n\n", hex(base));
    for (label, c) in cols {
        let [hh, ss, ll] = rgb_to_hsl(c);
        s += &format!(
            "{}  hsl({hh:.0}, {ss:.0}%, {ll:.0}%)  {label}  (text: {})\n",
            hex(c),
            if luminance(c) > 0.179 {
                "black"
            } else {
                "white"
            }
        );
    }
    Ok(s.trim_end().to_string())
}

/// Linear-RGB (gamma-correct) interpolation.
fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    let lin = |v: f64| (v / 255.0).powf(2.2);
    let srgb = |v: f64| v.max(0.0).powf(1.0 / 2.2) * 255.0;
    [0, 1, 2].map(|i| srgb(lin(a[i]) * (1.0 - t) + lin(b[i]) * t))
}

fn blend(_: &Ctx, a: &Args) -> Result<String> {
    let c1 = parse_color(&a.str("color1")?)?;
    let c2 = parse_color(&a.str("color2")?)?;
    let t = a.opt_f64("ratio")?.unwrap_or(0.5);
    if !(0.0..=1.0).contains(&t) {
        bail!("ratio must be 0–1");
    }
    let steps = a.opt_i64("steps")?.unwrap_or(5).clamp(2, 20);
    let m = mix(c1, c2, t);
    let mut s = heading("Colour Blend")
        + &format!(
            "{} + {} at {:.0}% → {}\n(gamma-correct; simple sRGB average would be {})\n\nGradient:\n",
            hex(c1),
            hex(c2),
            t * 100.0,
            hex(m),
            hex([0, 1, 2].map(|i| c1[i] * (1.0 - t) + c2[i] * t))
        );
    for i in 0..steps {
        let f = i as f64 / (steps - 1) as f64;
        s += &format!("  {:>3.0}%  {}\n", f * 100.0, hex(mix(c1, c2, f)));
    }
    Ok(s.trim_end().to_string())
}

fn accessibility(_: &Ctx, a: &Args) -> Result<String> {
    let c = parse_color(&a.str("brand_color")?)?;
    let [h, s, l] = rgb_to_hsl(c);
    let (white, black) = ([255.0; 3], [0.0; 3]);
    // Darkest/lightest same-hue text colour that still reaches 4.5:1.
    let find_text = |dark: bool| -> Option<Rgb> {
        let ls: Vec<f64> = if dark {
            (0..=100)
                .rev()
                .map(|x| x as f64)
                .filter(|x| *x < l)
                .collect()
        } else {
            (0..=100).map(|x| x as f64).filter(|x| *x > l).collect()
        };
        ls.into_iter()
            .map(|nl| hsl_to_rgb([h, s, nl]))
            .find(|t| contrast(*t, c) >= 4.5)
    };
    let mut out = heading("Accessible Colours") + &describe(c) + "\n\n";
    out += &format!(
        "White text on it: {:.2}:1 {}\nBlack text on it: {:.2}:1 {}\n\n",
        contrast(white, c),
        if contrast(white, c) >= 4.5 {
            "AA"
        } else {
            "fails AA"
        },
        contrast(black, c),
        if contrast(black, c) >= 4.5 {
            "AA"
        } else {
            "fails AA"
        }
    );
    out += "Same-hue text colours on this background (≥ 4.5:1):\n";
    for (label, t) in [("dark", find_text(true)), ("light", find_text(false))] {
        match t {
            Some(t) => out += &format!("  {label}: {} ({:.2}:1)\n", hex(t), contrast(t, c)),
            None => out += &format!("  {label}: none possible\n"),
        }
    }
    // Shades of the brand colour usable as backgrounds for white / black text.
    let for_white = (0..=100)
        .rev()
        .map(|x| x as f64)
        .map(|nl| hsl_to_rgb([h, s, nl]))
        .find(|x| contrast(white, *x) >= 4.5);
    let for_black = (0..=100)
        .map(|x| x as f64)
        .map(|nl| hsl_to_rgb([h, s, nl]))
        .find(|x| contrast(black, *x) >= 4.5);
    out += "\nClosest brand shade that works as a background:\n";
    if let Some(x) = for_white {
        out += &format!(
            "  with white text: {} ({:.2}:1)\n",
            hex(x),
            contrast(white, x)
        );
    }
    if let Some(x) = for_black {
        out += &format!(
            "  with black text: {} ({:.2}:1)\n",
            hex(x),
            contrast(black, x)
        );
    }
    let best = if contrast(white, c) >= contrast(black, c) {
        "white"
    } else {
        "black"
    };
    out += &format!("\nRecommendation: use {best} text on {}.", hex(c));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn colours() {
        assert_eq!(hex(parse_color("rgb(255, 87, 51)").unwrap()), "#FF5733");
        assert_eq!(hex(parse_color("hsl(120, 100%, 25%)").unwrap()), "#008000");
        assert_eq!(hex(parse_color("#abc").unwrap()), "#AABBCC");
        assert_eq!(hex(parse_color("cmyk(0,100,100,0)").unwrap()), "#FF0000");
        assert!((contrast([255.0; 3], [0.0; 3]) - 21.0).abs() < 1e-9);
        let r = contrast_tool(
            &Ctx::test(),
            &Args::of(json!({"foreground": "#767676", "background": "white"})),
        )
        .unwrap();
        assert!(
            r.contains("4.54:1") && r.contains("AA  normal text (4.5:1): PASS"),
            "{r}"
        );
        let p = palette(
            &Ctx::test(),
            &Args::of(json!({"base_color": "#FF0000", "scheme": "triadic"})),
        )
        .unwrap();
        assert!(p.contains("#00FF00") && p.contains("#0000FF"), "{p}");
        assert!(
            accessibility(&Ctx::test(), &Args::of(json!({"brand_color": "#3366CC"})))
                .unwrap()
                .contains("white text")
        );
    }
}
