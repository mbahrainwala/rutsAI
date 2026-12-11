//! Number bases, IEEE 754, two's complement, bitwise ops, character codes, encodings, hashes,
//! UUIDs and passwords (NumberBaseTool + EncodingTool).

use anyhow::{Result, anyhow, bail};
use base64::Engine;

use super::util::{clip, heading};
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "number_base_convert",
            group: "numbers",
            description: "Convert an integer between bases 2–36 (binary, octal, decimal, hex…). Prefixes 0x/0b/0o are detected; shows all common bases.",
            keywords: "binary hex hexadecimal octal decimal base convert radix number system",
            params: vec![
                req("number", Ty::Str, "e.g. 255, 0xFF, 0b1010, -42"),
                opt(
                    "fromBase",
                    Ty::Int,
                    "source base (default 10, or from the prefix)",
                ),
                opt(
                    "toBase",
                    Ty::Int,
                    "target base (default: show 2, 8, 10, 16)",
                ),
            ],
            access: Access::Pure,
            run: base_convert,
        },
        Tool {
            name: "number_ieee754",
            group: "numbers",
            description: "IEEE 754 bit layout of a number (single 32-bit or double 64-bit): sign, exponent, mantissa, hex, exact stored value.",
            keywords: "ieee 754 floating point float double bits sign exponent mantissa representation precision",
            params: vec![
                req("number", Ty::Num, "the value"),
                opt("precision", Ty::Str, "single or double (default double)")
                    .one_of(&["single", "double"]),
            ],
            access: Access::Pure,
            run: ieee754,
        },
        Tool {
            name: "number_twos_complement",
            group: "numbers",
            description: "Two's complement representation of an integer at 8/16/32/64 bits, with range check and hex.",
            keywords: "two's complement twos complement signed integer negative binary bits overflow",
            params: vec![
                req("number", Ty::Int, "the integer"),
                opt("bits", Ty::Int, "8, 16, 32 or 64 (default 8)"),
            ],
            access: Access::Pure,
            run: twos_complement,
        },
        Tool {
            name: "number_bitwise",
            group: "numbers",
            description: "Bitwise operations: and, or, xor, not_a, not_b, left_shift, right_shift (shows binary and hex).",
            keywords: "bitwise and or xor not shift left right mask bits",
            params: vec![
                req("a", Ty::Int, "first operand"),
                opt("b", Ty::Int, "second operand"),
                req("operation", Ty::Str, "operation").one_of(&[
                    "and",
                    "or",
                    "xor",
                    "not_a",
                    "not_b",
                    "left_shift",
                    "right_shift",
                ]),
                opt("shiftAmount", Ty::Int, "bits to shift (default 1)"),
            ],
            access: Access::Pure,
            run: bitwise,
        },
        Tool {
            name: "number_ascii_table",
            group: "numbers",
            description: "Character codes: char_to_code (text → code points, UTF-8 bytes), code_to_char (65, 0x41, U+1F600 → char), range (e.g. 65-90 or 'printable').",
            keywords: "ascii unicode character code point utf-8 char code table emoji",
            params: vec![
                req("input", Ty::Str, "character(s), code or range"),
                req("mode", Ty::Str, "mode").one_of(&["char_to_code", "code_to_char", "range"]),
            ],
            access: Access::Pure,
            run: ascii,
        },
        Tool {
            name: "encode_decode",
            group: "encoding",
            description: "Encode or decode text: base64, base64url, url (percent), html entities, hex, rot13.",
            keywords: "encode decode base64 url encoding percent html entities hex rot13 escape",
            params: vec![
                req("input", Ty::Str, "text"),
                req("format", Ty::Str, "format").one_of(&[
                    "base64",
                    "base64url",
                    "url",
                    "html",
                    "hex",
                    "rot13",
                ]),
                req("direction", Ty::Str, "encode or decode").one_of(&["encode", "decode"]),
            ],
            access: Access::Pure,
            run: encode_decode,
        },
        Tool {
            name: "hash_text",
            group: "encoding",
            description: "Hash text with md5, sha1, sha256, sha384 or sha512 (hex and base64).",
            keywords: "hash md5 sha1 sha256 sha512 checksum digest",
            params: vec![
                req("input", Ty::Str, "text to hash"),
                opt("algorithm", Ty::Str, "algorithm (default sha256)")
                    .one_of(&["md5", "sha1", "sha256", "sha384", "sha512", "all"]),
            ],
            access: Access::Pure,
            run: hash,
        },
        Tool {
            name: "generate_uuid",
            group: "encoding",
            description: "Generate random UUIDs (v4); formats: standard, compact (no dashes), base64, first 8 chars.",
            keywords: "uuid guid unique id generate random identifier",
            params: vec![
                opt("count", Ty::Int, "how many (1–50, default 1)"),
                opt("format", Ty::Str, "format")
                    .one_of(&["standard", "compact", "base64", "short", "upper"]),
            ],
            access: Access::Pure,
            run: uuid_gen,
        },
        Tool {
            name: "generate_password",
            group: "encoding",
            description: "Generate secure random passwords with at least one character from each chosen set, plus entropy.",
            keywords: "password generate random secure strong passphrase",
            params: vec![
                opt("length", Ty::Int, "8–128 (default 16)"),
                opt(
                    "charSets",
                    Ty::Str,
                    "flags: u upper, l lower, d digits, s symbols (default ulds)",
                ),
                opt("count", Ty::Int, "how many (1–10, default 3)"),
            ],
            access: Access::Pure,
            run: password,
        },
    ]
}

fn digits(mut v: u128, base: u32) -> String {
    if v == 0 {
        return "0".into();
    }
    let mut out = Vec::new();
    while v > 0 {
        out.push(
            std::char::from_digit((v % base as u128) as u32, base)
                .unwrap()
                .to_ascii_uppercase(),
        );
        v /= base as u128;
    }
    out.iter().rev().collect()
}

fn group(s: &str, n: usize, sep: char) -> String {
    let pad = (n - s.len() % n) % n;
    let padded = format!("{}{s}", "0".repeat(pad));
    padded
        .as_bytes()
        .chunks(n)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect::<Vec<_>>()
        .join(&sep.to_string())
}

fn base_convert(_: &Ctx, a: &Args) -> Result<String> {
    let raw = a.str("number")?;
    let mut t = raw.trim().replace(['_', ' ', ','], "");
    let neg = t.starts_with('-');
    if neg {
        t.remove(0);
    }
    let lower = t.to_lowercase();
    let (prefix_base, body) = if let Some(r) = lower.strip_prefix("0x") {
        (Some(16), r.to_string())
    } else if let Some(r) = lower.strip_prefix("0b") {
        (Some(2), r.to_string())
    } else if let Some(r) = lower.strip_prefix("0o") {
        (Some(8), r.to_string())
    } else {
        (None, lower.trim_end_matches('h').to_string())
    };
    let from = a
        .opt_i64("fromBase")?
        .map(|b| b as u32)
        .or(prefix_base)
        .unwrap_or(10);
    if !(2..=36).contains(&from) {
        bail!("bases must be 2–36");
    }
    let body = if prefix_base.is_some() && Some(from) != prefix_base {
        lower.clone()
    } else {
        body
    };
    let v = u128::from_str_radix(&body, from)
        .map_err(|_| anyhow!("'{raw}' is not a valid base-{from} integer"))?;
    let sign = if neg { "-" } else { "" };
    let mut s = heading("Number Base Conversion")
        + &format!("Input: {} (base {from})\nDecimal: {sign}{v}\n", raw.trim());
    if let Some(to) = a.opt_i64("toBase")? {
        if !(2..=36).contains(&to) {
            bail!("bases must be 2–36");
        }
        s += &format!("Result: {sign}{} (base {to})\n", digits(v, to as u32));
    }
    s += &format!(
        "\nBinary:  {sign}0b{}\nOctal:   {sign}0o{}\nDecimal: {sign}{v}\nHex:     {sign}0x{}\nBase 36: {sign}{}",
        group(&digits(v, 2), 4, '_'),
        digits(v, 8),
        digits(v, 16),
        digits(v, 36)
    );
    if neg && v <= i64::MAX as u128 + 1 {
        let n = -(v as i128);
        s += &format!("\n\nTwo's complement (64-bit): 0x{:016X}", n as i64 as u64);
    }
    Ok(s)
}

fn ieee754(_: &Ctx, a: &Args) -> Result<String> {
    let x = a.f64("number")?;
    let single = a
        .opt_str("precision")
        .is_some_and(|p| p.trim().eq_ignore_ascii_case("single") || p.trim() == "32");
    let (bits, total, ebits, bias) = if single {
        ((x as f32).to_bits() as u64, 32, 8, 127)
    } else {
        (x.to_bits(), 64, 11, 1023)
    };
    let mbits = total - 1 - ebits;
    let sign = bits >> (total - 1);
    let exp = (bits >> mbits) & ((1 << ebits) - 1);
    let man = bits & ((1u64 << mbits) - 1);
    let bin = format!("{bits:0width$b}", width = total as usize);
    let kind = if exp == 0 && man == 0 {
        "zero"
    } else if exp == 0 {
        "subnormal"
    } else if exp == (1 << ebits) - 1 {
        if man == 0 { "infinity" } else { "NaN" }
    } else {
        "normal"
    };
    let stored = if single { (x as f32) as f64 } else { x };
    Ok(format!(
        "{}Value: {x}\nPrecision: {} ({total}-bit)\n\nBits: {} {} {}\nHex:  0x{bits:0hw$X}\n\nSign:     {sign} ({})\nExponent: {exp} (biased; actual {})\nMantissa: 0x{man:X}\nClass:    {kind}\n\nStored value exactly: {stored:.17e}\nRounding error: {:.3e}",
        heading("IEEE 754"),
        if single { "single" } else { "double" },
        &bin[..1],
        &bin[1..1 + ebits as usize],
        &bin[1 + ebits as usize..],
        if sign == 1 { "negative" } else { "positive" },
        if kind == "normal" {
            (exp as i64 - bias).to_string()
        } else {
            "n/a".into()
        },
        stored - x,
        hw = (total / 4) as usize
    ))
}

fn twos_complement(_: &Ctx, a: &Args) -> Result<String> {
    let n = a.i64("number")?;
    let bits = a.opt_i64("bits")?.unwrap_or(8);
    if ![8, 16, 32, 64].contains(&bits) {
        bail!("bits must be 8, 16, 32 or 64");
    }
    let (min, max) = if bits == 64 {
        (i64::MIN as i128, i64::MAX as i128)
    } else {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    };
    if (n as i128) < min || (n as i128) > max {
        bail!("{n} does not fit in {bits} bits (range {min} to {max})");
    }
    let mask: u64 = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let v = (n as u64) & mask;
    let b = format!("{v:0w$b}", w = bits as usize);
    Ok(format!(
        "{}Number: {n}\nWidth: {bits} bits (range {min} to {max})\n\nBinary: {}\nHex:    0x{v:0hw$X}\nAs unsigned: {v}{}",
        heading("Two's Complement"),
        group(&b, 4, ' '),
        if n < 0 {
            format!(
                "\n\nHow: |{n}| = {}, invert the bits, add 1.",
                n.unsigned_abs()
            )
        } else {
            String::new()
        },
        hw = (bits / 4) as usize
    ))
}

fn bitwise(_: &Ctx, a: &Args) -> Result<String> {
    let x = a.i64("a")?;
    let y = a.opt_i64("b")?.unwrap_or(0);
    let sh = a.opt_i64("shiftAmount")?.unwrap_or(1);
    if !(0..64).contains(&sh) {
        bail!("shift must be 0–63");
    }
    let op = a.str("operation")?.trim().to_lowercase();
    let (sym, r) = match op.as_str() {
        "and" => ("a & b", x & y),
        "or" => ("a | b", x | y),
        "xor" => ("a ^ b", x ^ y),
        "not_a" | "not" => ("~a", !x),
        "not_b" => ("~b", !y),
        "left_shift" | "shl" => ("a << n", x.wrapping_shl(sh as u32)),
        "right_shift" | "shr" => ("a >> n (arithmetic)", x >> sh),
        _ => bail!("unknown operation; use and, or, xor, not_a, not_b, left_shift, right_shift"),
    };
    let w = [x, y, r]
        .iter()
        .map(|v| {
            if *v < 0 {
                64
            } else {
                (64 - v.leading_zeros()).max(1)
            }
        })
        .max()
        .unwrap()
        .div_ceil(8) as usize
        * 8;
    let bin = |v: i64| {
        let s = format!("{:064b}", v as u64);
        group(&s[64 - w..], 4, ' ')
    };
    Ok(format!(
        "{}{sym}\n\n  a = {:>12}  {}\n  b = {:>12}  {}\n  r = {:>12}  {}\n\nResult: {r} (0x{:X})",
        heading("Bitwise Operation"),
        x,
        bin(x),
        y,
        bin(y),
        r,
        bin(r),
        r
    ))
}

fn char_info(c: char) -> String {
    let mut buf = [0u8; 4];
    let utf8 = c
        .encode_utf8(&mut buf)
        .bytes()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ");
    let shown = if c.is_control() {
        format!("{:?}", c)
    } else {
        c.to_string()
    };
    format!(
        "{shown:<6} U+{:04X}  dec {:<7} UTF-8 {utf8}",
        c as u32, c as u32
    )
}

fn ascii(_: &Ctx, a: &Args) -> Result<String> {
    let input = a.str("input")?;
    let mode = a.str("mode")?.trim().to_lowercase();
    let mut s = heading("Character Codes");
    match mode.as_str() {
        "char_to_code" => {
            for c in input.chars().take(200) {
                s += &char_info(c);
                s.push('\n');
            }
        }
        "code_to_char" => {
            for code in input.split([',', ' ']).filter(|x| !x.is_empty()) {
                let t = code.trim().to_lowercase();
                let n = if let Some(h) = t
                    .strip_prefix("0x")
                    .or_else(|| t.strip_prefix("u+"))
                    .or_else(|| t.strip_prefix("\\u"))
                {
                    u32::from_str_radix(h, 16)
                } else {
                    t.parse()
                }
                .map_err(|_| anyhow!("'{code}' is not a code"))?;
                let c = char::from_u32(n)
                    .ok_or_else(|| anyhow!("{n} is not a valid Unicode scalar value"))?;
                s += &char_info(c);
                s.push('\n');
            }
        }
        "range" => {
            let t = input.trim().to_lowercase();
            let (lo, hi) = if t == "printable" || t == "ascii" {
                (32, 126)
            } else if t == "control" {
                (0, 31)
            } else {
                let (x, y) = t
                    .split_once('-')
                    .ok_or_else(|| anyhow!("range like 65-90 or 'printable'"))?;
                let p = |v: &str| {
                    if let Some(h) = v.trim().strip_prefix("0x") {
                        u32::from_str_radix(h, 16)
                    } else {
                        v.trim().parse()
                    }
                };
                (
                    p(x).map_err(|_| anyhow!("bad range"))?,
                    p(y).map_err(|_| anyhow!("bad range"))?,
                )
            };
            if hi < lo || hi - lo > 512 {
                bail!("range must be ascending and at most 512 codes");
            }
            for n in lo..=hi {
                if let Some(c) = char::from_u32(n) {
                    s += &char_info(c);
                    s.push('\n');
                }
            }
        }
        _ => bail!("mode must be char_to_code, code_to_char or range"),
    }
    Ok(s.trim_end().to_string())
}

pub fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Decode named and numeric HTML entities in one pass (so "&amp;lt;" → "&lt;").
pub fn html_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest[1..]
            .find(|c: char| c == ';' || c == '&' || c.is_whitespace())
            .map(|j| j + 1);
        if let Some(j) = end.filter(|j| rest.as_bytes().get(*j) == Some(&b';') && *j <= 12) {
            let ent = &rest[1..j];
            let decoded = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                "copy" => Some('©'),
                "reg" => Some('®'),
                "trade" => Some('™'),
                "hellip" => Some('…'),
                "mdash" => Some('—'),
                "ndash" => Some('–'),
                "lsquo" => Some('‘'),
                "rsquo" => Some('’'),
                "ldquo" => Some('“'),
                "rdquo" => Some('”'),
                "euro" => Some('€'),
                "pound" => Some('£'),
                "deg" => Some('°'),
                _ => ent
                    .strip_prefix("#x")
                    .or_else(|| ent.strip_prefix("#X"))
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                    .or_else(|| ent.strip_prefix('#').and_then(|d| d.parse().ok()))
                    .and_then(char::from_u32),
            };
            if let Some(c) = decoded {
                out.push(c);
                rest = &rest[j + 1..];
                continue;
            }
        }
        out.push('&');
        rest = &rest[1..];
    }
    out.push_str(rest);
    out
}

fn encode_decode(_: &Ctx, a: &Args) -> Result<String> {
    let input = a.str("input")?;
    let fmt = a.str("format")?.trim().to_lowercase();
    let enc = match a.str("direction")?.trim().to_lowercase().as_str() {
        "encode" => true,
        "decode" => false,
        _ => bail!("direction must be encode or decode"),
    };
    let b64 = base64::engine::general_purpose::STANDARD;
    let b64u = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    let utf8 =
        |b: Vec<u8>| String::from_utf8(b).map_err(|_| anyhow!("decoded bytes are not UTF-8 text"));
    let out = match (fmt.as_str(), enc) {
        ("base64", true) => b64.encode(input.as_bytes()),
        ("base64", false) => {
            let clean: String = input.chars().filter(|c| !c.is_whitespace()).collect();
            utf8(
                b64.decode(clean.trim_end_matches('='))
                    .or_else(|_| {
                        base64::engine::general_purpose::STANDARD_NO_PAD
                            .decode(clean.trim_end_matches('='))
                    })
                    .or_else(|_| b64u.decode(clean.trim_end_matches('=')))
                    .map_err(|e| anyhow!("invalid base64: {e}"))?,
            )?
        }
        ("base64url", true) => b64u.encode(input.as_bytes()),
        ("base64url", false) => utf8(
            b64u.decode(input.trim().trim_end_matches('='))
                .map_err(|e| anyhow!("invalid base64url: {e}"))?,
        )?,
        ("url", true) => url::form_urlencoded::byte_serialize(input.as_bytes())
            .collect::<String>()
            .replace('+', "%20"),
        ("url", false) => {
            url::form_urlencoded::parse(format!("x={}", input.replace('+', "%2B")).as_bytes())
                .next()
                .map(|(_, v)| v.into_owned())
                .unwrap_or_default()
        }
        ("html", true) => html_escape(&input),
        ("html", false) => html_unescape(&input),
        ("hex", true) => input.bytes().map(|b| format!("{b:02x}")).collect(),
        ("hex", false) => {
            let h: String = input.chars().filter(|c| c.is_ascii_hexdigit()).collect();
            let h = h.strip_prefix("0x").unwrap_or(&h);
            if !h.len().is_multiple_of(2) {
                bail!("hex input must have an even number of digits");
            }
            utf8(
                (0..h.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
                    .collect(),
            )?
        }
        ("rot13", _) => input
            .chars()
            .map(|c| match c {
                'a'..='z' => (((c as u8 - b'a' + 13) % 26) + b'a') as char,
                'A'..='Z' => (((c as u8 - b'A' + 13) % 26) + b'A') as char,
                _ => c,
            })
            .collect(),
        _ => bail!("format must be base64, base64url, url, html, hex or rot13"),
    };
    Ok(format!(
        "{}Input:  {}\nOutput: {out}",
        heading(&format!(
            "{} {}",
            fmt.to_uppercase(),
            if enc { "Encode" } else { "Decode" }
        )),
        clip(&input, 300)
    ))
}

pub fn hex_digest(algo: &str, data: &[u8]) -> Result<Vec<u8>> {
    use sha2::Digest;
    Ok(match algo {
        "md5" => md5::Md5::digest(data).to_vec(),
        "sha1" | "sha-1" => sha1::Sha1::digest(data).to_vec(),
        "sha256" | "sha-256" => sha2::Sha256::digest(data).to_vec(),
        "sha384" | "sha-384" => sha2::Sha384::digest(data).to_vec(),
        "sha512" | "sha-512" => sha2::Sha512::digest(data).to_vec(),
        _ => bail!("algorithm must be md5, sha1, sha256, sha384 or sha512"),
    })
}

fn hash(_: &Ctx, a: &Args) -> Result<String> {
    let input = a.str("input")?;
    let algo = a
        .opt_str("algorithm")
        .unwrap_or_else(|| "sha256".into())
        .trim()
        .to_lowercase();
    let algos: Vec<&str> = if algo == "all" {
        vec!["md5", "sha1", "sha256", "sha384", "sha512"]
    } else {
        vec![algo.as_str()]
    };
    let mut s = heading("Hash")
        + &format!(
            "Input: {} ({} bytes, UTF-8)\n\n",
            clip(&input, 200),
            input.len()
        );
    for al in algos {
        let d = hex_digest(al, input.as_bytes())?;
        s += &format!(
            "{}: {}\n",
            al.to_uppercase(),
            d.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        if al != "md5" && al != "sha1" {
            continue;
        }
        s += "  (not collision-resistant; don't use for security)\n";
    }
    Ok(s.trim_end().to_string())
}

fn uuid_gen(_: &Ctx, a: &Args) -> Result<String> {
    let n = a.opt_i64("count")?.unwrap_or(1).clamp(1, 50);
    let fmt = a
        .opt_str("format")
        .unwrap_or_else(|| "standard".into())
        .to_lowercase();
    let mut s = heading("UUID v4");
    for _ in 0..n {
        let u = uuid::Uuid::new_v4();
        let v = match fmt.as_str() {
            "compact" => u.simple().to_string(),
            "base64" => base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(u.as_bytes()),
            "short" => u.simple().to_string()[..8].to_string(),
            "upper" => u.to_string().to_uppercase(),
            _ => u.to_string(),
        };
        s += &v;
        s.push('\n');
    }
    Ok(s.trim_end().to_string())
}

fn password(_: &Ctx, a: &Args) -> Result<String> {
    let len = a.opt_i64("length")?.unwrap_or(16).clamp(8, 128) as usize;
    let count = a.opt_i64("count")?.unwrap_or(3).clamp(1, 10);
    let flags = a
        .opt_str("charSets")
        .unwrap_or_else(|| "ulds".into())
        .to_lowercase();
    let mut sets: Vec<&[u8]> = Vec::new();
    if flags.contains('u') {
        sets.push(b"ABCDEFGHJKLMNPQRSTUVWXYZ");
    }
    if flags.contains('l') {
        sets.push(b"abcdefghijkmnopqrstuvwxyz");
    }
    if flags.contains('d') {
        sets.push(b"23456789");
    }
    if flags.contains('s') {
        sets.push(b"!@#$%^&*()-_=+[]{};:,.<>?");
    }
    if sets.is_empty() {
        bail!("charSets needs at least one of u, l, d, s");
    }
    let pool: Vec<u8> = sets.concat();
    let mut s = heading("Passwords")
        + &format!("Length {len}, sets '{flags}' (look-alike characters 0/O, 1/l/I removed)\n\n");
    for _ in 0..count {
        // One from each set, the rest from the pool, then a Fisher–Yates shuffle.
        let mut pw: Vec<u8> = sets
            .iter()
            .map(|set| set[rand::random_range(0..set.len())])
            .collect();
        while pw.len() < len {
            pw.push(pool[rand::random_range(0..pool.len())]);
        }
        for i in (1..pw.len()).rev() {
            pw.swap(i, rand::random_range(0..=i));
        }
        s += &String::from_utf8(pw).unwrap();
        s.push('\n');
    }
    s += &format!(
        "\nEntropy ≈ {:.0} bits each",
        len as f64 * (pool.len() as f64).log2()
    );
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn encodings() {
        let b = run(base_convert, json!({"number": "0xFF"}));
        assert!(
            b.contains("Decimal: 255") && b.contains("0b1111_1111"),
            "{b}"
        );
        assert!(
            run(
                base_convert,
                json!({"number": "zz", "fromBase": 36, "toBase": 10})
            )
            .contains("Result: 1295")
        );
        assert!(run(twos_complement, json!({"number": -5, "bits": 8})).contains("1111 1011"));
        assert!(run(ieee754, json!({"number": 0.1})).contains("0x3FB999999999999A"));
        assert_eq!(
            html_unescape("&amp;lt;b&amp;gt; &#169; &#x41; &copy; AT&T"),
            "&lt;b&gt; © A © AT&T"
        );
        assert!(
            run(
                encode_decode,
                json!({"input": "hello world", "format": "base64", "direction": "encode"})
            )
            .contains("aGVsbG8gd29ybGQ=")
        );
        assert!(
            run(
                encode_decode,
                json!({"input": "a%20b%2Bc", "format": "url", "direction": "decode"})
            )
            .contains("Output: a b+c")
        );
        assert!(
            run(hash, json!({"input": "abc"}))
                .contains("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert!(
            run(hash, json!({"input": "abc", "algorithm": "md5"}))
                .contains("900150983cd24fb0d6963f7d28e17f72")
        );
        let p = run(
            password,
            json!({"length": 12, "count": 1, "charSets": "ud"}),
        );
        let pw = p.lines().nth(4).unwrap();
        assert_eq!(pw.len(), 12);
        assert!(
            pw.chars().any(|c| c.is_ascii_uppercase()) && pw.chars().any(|c| c.is_ascii_digit()),
            "{p}"
        );
    }
}
