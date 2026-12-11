//! Unit conversion with exact factors across 15 categories (UnitConverterTool, expanded).

use std::f64::consts::PI;

use anyhow::{Result, anyhow, bail};

use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, req};

/// (category, factor to the base unit, aliases). Aliases are lowercase; the first is the display name.
const UNITS: &[(&str, f64, &[&str])] = &[
    // length — metre
    ("length", 1e-9, &["nm", "nanometer", "nanometre"]),
    ("length", 1e-10, &["Å", "angstrom", "å"]),
    (
        "length",
        1e-6,
        &["µm", "um", "μm", "micron", "micrometer", "micrometre"],
    ),
    ("length", 1e-3, &["mm", "millimeter", "millimetre"]),
    ("length", 1e-2, &["cm", "centimeter", "centimetre"]),
    ("length", 0.1, &["dm", "decimeter", "decimetre"]),
    ("length", 1.0, &["m", "meter", "metre"]),
    ("length", 1e3, &["km", "kilometer", "kilometre"]),
    ("length", 0.0254, &["in", "inch", "inches", "\"", "″"]),
    ("length", 0.3048, &["ft", "foot", "feet", "'", "′"]),
    ("length", 0.9144, &["yd", "yard"]),
    ("length", 1609.344, &["mi", "mile"]),
    (
        "length",
        1852.0,
        &["nmi", "nautical mile", "nautical miles"],
    ),
    ("length", 2.54e-5, &["mil", "thou"]),
    ("length", 201.168, &["furlong"]),
    ("length", 0.1016, &["hand"]),
    ("length", 149_597_870_700.0, &["au", "astronomical unit"]),
    (
        "length",
        9.460_730_472_580_8e15,
        &["ly", "light year", "light-year", "lightyear"],
    ),
    ("length", 3.085_677_581_491_367e16, &["pc", "parsec"]),
    // mass — kilogram
    ("mass", 1e-9, &["µg", "ug", "mcg", "microgram"]),
    ("mass", 1e-6, &["mg", "milligram"]),
    ("mass", 1e-3, &["g", "gram", "gramme"]),
    ("mass", 1.0, &["kg", "kilogram", "kilo", "kilos"]),
    ("mass", 1000.0, &["t", "tonne", "metric ton", "metric tons"]),
    ("mass", 0.453_592_37, &["lb", "lbs", "pound"]),
    ("mass", 0.028_349_523_125, &["oz", "ounce"]),
    ("mass", 0.031_103_476_8, &["ozt", "troy ounce", "troy oz"]),
    ("mass", 6.350_293_18, &["st", "stone"]),
    ("mass", 907.184_74, &["ton", "short ton", "us ton"]),
    (
        "mass",
        1_016.046_908_8,
        &["long ton", "uk ton", "imperial ton"],
    ),
    ("mass", 0.0002, &["ct", "carat"]),
    ("mass", 6.479_891e-5, &["gr", "grain"]),
    // volume — litre
    (
        "volume",
        1e-3,
        &["ml", "milliliter", "millilitre", "cc", "cm3", "cm³"],
    ),
    ("volume", 1e-2, &["cl", "centiliter", "centilitre"]),
    ("volume", 0.1, &["dl", "deciliter", "decilitre"]),
    ("volume", 1.0, &["l", "liter", "litre", "dm3"]),
    (
        "volume",
        1000.0,
        &["m3", "m³", "cubic meter", "cubic metre", "kl"],
    ),
    (
        "volume",
        3.785_411_784,
        &["gal", "gallon", "us gallon", "us gal"],
    ),
    (
        "volume",
        4.546_09,
        &["imp gal", "imperial gallon", "uk gallon"],
    ),
    ("volume", 0.946_352_946, &["qt", "quart"]),
    ("volume", 0.473_176_473, &["pt", "pint", "us pint"]),
    (
        "volume",
        0.568_261_25,
        &["imp pint", "uk pint", "imperial pint"],
    ),
    ("volume", 0.236_588_236_5, &["cup", "us cup"]),
    (
        "volume",
        0.029_573_529_562_5,
        &["fl oz", "floz", "fluid ounce", "us fl oz"],
    ),
    ("volume", 0.028_413_062_5, &["imp fl oz", "uk fl oz"]),
    ("volume", 0.014_786_764_781_25, &["tbsp", "tablespoon"]),
    ("volume", 0.004_928_921_593_75, &["tsp", "teaspoon"]),
    (
        "volume",
        28.316_846_592,
        &["ft3", "ft³", "cubic foot", "cubic feet", "cu ft"],
    ),
    (
        "volume",
        0.016_387_064,
        &["in3", "in³", "cubic inch", "cu in"],
    ),
    ("volume", 158.987_294_928, &["bbl", "barrel", "oil barrel"]),
    // speed — m/s
    ("speed", 1.0, &["m/s", "mps", "meters per second"]),
    (
        "speed",
        1.0 / 3.6,
        &["km/h", "kph", "kmh", "kmph", "kilometers per hour"],
    ),
    ("speed", 0.447_04, &["mph", "mi/h", "miles per hour"]),
    ("speed", 1852.0 / 3600.0, &["knot", "kn", "kt", "kts"]),
    ("speed", 0.3048, &["ft/s", "fps", "feet per second"]),
    ("speed", 299_792_458.0, &["c", "speed of light"]),
    // area — m²
    ("area", 1e-6, &["mm2", "mm²", "sq mm"]),
    ("area", 1e-4, &["cm2", "cm²", "sq cm"]),
    (
        "area",
        1.0,
        &["m2", "m²", "sq m", "square meter", "square metre", "sqm"],
    ),
    ("area", 100.0, &["are"]),
    ("area", 1e4, &["ha", "hectare"]),
    (
        "area",
        1e6,
        &[
            "km2",
            "km²",
            "sq km",
            "square kilometer",
            "square kilometre",
        ],
    ),
    ("area", 6.4516e-4, &["in2", "in²", "sq in", "square inch"]),
    (
        "area",
        0.092_903_04,
        &["ft2", "ft²", "sq ft", "square foot", "square feet", "sqft"],
    ),
    (
        "area",
        0.836_127_36,
        &["yd2", "yd²", "sq yd", "square yard"],
    ),
    ("area", 4_046.856_422_4, &["acre", "ac"]),
    (
        "area",
        2_589_988.110_336,
        &["mi2", "mi²", "sq mi", "square mile"],
    ),
    // time — second
    ("time", 1e-9, &["ns", "nanosecond"]),
    ("time", 1e-6, &["µs", "us", "microsecond"]),
    ("time", 1e-3, &["ms", "millisecond"]),
    ("time", 1.0, &["s", "sec", "second"]),
    ("time", 60.0, &["min", "minute"]),
    ("time", 3600.0, &["h", "hr", "hour"]),
    ("time", 86_400.0, &["d", "day"]),
    ("time", 604_800.0, &["wk", "week"]),
    ("time", 1_209_600.0, &["fortnight"]),
    ("time", 2_629_746.0, &["month", "mo"]),
    ("time", 31_556_952.0, &["yr", "year", "y"]),
    ("time", 315_569_520.0, &["decade"]),
    ("time", 3_155_695_200.0, &["century", "centuries"]),
    // data — byte
    ("data", 0.125, &["bit", "b (bit)"]),
    ("data", 1.0, &["byte", "b", "octet"]),
    ("data", 125.0, &["kbit", "kilobit", "kb (bit)"]),
    ("data", 125e3, &["mbit", "megabit"]),
    ("data", 125e6, &["gbit", "gigabit"]),
    ("data", 1e3, &["kb", "kilobyte"]),
    ("data", 1e6, &["mb", "megabyte"]),
    ("data", 1e9, &["gb", "gigabyte"]),
    ("data", 1e12, &["tb", "terabyte"]),
    ("data", 1e15, &["pb", "petabyte"]),
    ("data", 1024.0, &["kib", "kibibyte"]),
    ("data", 1_048_576.0, &["mib", "mebibyte"]),
    ("data", 1_073_741_824.0, &["gib", "gibibyte"]),
    ("data", 1_099_511_627_776.0, &["tib", "tebibyte"]),
    ("data", 1_125_899_906_842_624.0, &["pib", "pebibyte"]),
    // data rate — bytes/s
    ("data rate", 0.125, &["bps", "bit/s"]),
    ("data rate", 125.0, &["kbps", "kbit/s"]),
    ("data rate", 125e3, &["mbps", "mbit/s"]),
    ("data rate", 125e6, &["gbps", "gbit/s"]),
    ("data rate", 1.0, &["b/s", "byte/s"]),
    ("data rate", 1e3, &["kb/s", "kbyte/s"]),
    ("data rate", 1e6, &["mb/s", "mbyte/s"]),
    ("data rate", 1e9, &["gb/s", "gbyte/s"]),
    // pressure — pascal
    ("pressure", 1.0, &["pa", "pascal"]),
    (
        "pressure",
        100.0,
        &["hpa", "hectopascal", "mbar", "millibar"],
    ),
    ("pressure", 1e3, &["kpa", "kilopascal"]),
    ("pressure", 1e6, &["mpa", "megapascal"]),
    ("pressure", 1e5, &["bar"]),
    ("pressure", 101_325.0, &["atm", "atmosphere"]),
    ("pressure", 6_894.757_293_168, &["psi", "lb/in2", "lbf/in2"]),
    ("pressure", 101_325.0 / 760.0, &["torr"]),
    ("pressure", 133.322_387_415, &["mmhg", "mm hg"]),
    ("pressure", 3386.389, &["inhg", "in hg"]),
    // energy — joule
    ("energy", 1.0, &["j", "joule"]),
    ("energy", 1e3, &["kj", "kilojoule"]),
    ("energy", 1e6, &["mj", "megajoule"]),
    ("energy", 4.184, &["cal", "calorie", "gram calorie"]),
    (
        "energy",
        4184.0,
        &["kcal", "kilocalorie", "food calorie", "food calories"],
    ),
    ("energy", 3600.0, &["wh", "watt hour", "watt-hour"]),
    ("energy", 3.6e6, &["kwh", "kilowatt hour", "kilowatt-hour"]),
    ("energy", 3.6e9, &["mwh", "megawatt hour"]),
    (
        "energy",
        1.602_176_634e-19,
        &["ev", "electronvolt", "electron volt"],
    ),
    ("energy", 1_055.055_852_62, &["btu"]),
    ("energy", 1.055_055_852_62e8, &["therm"]),
    (
        "energy",
        1.355_817_948_331_400_4,
        &["ft-lbf", "ft lbf", "foot-pound", "foot pound"],
    ),
    ("energy", 1e-7, &["erg"]),
    ("energy", 4.184e9, &["ton tnt", "tons of tnt", "tnt"]),
    // power — watt
    ("power", 1.0, &["w", "watt"]),
    ("power", 1e3, &["kw", "kilowatt"]),
    ("power", 1e6, &["mw", "megawatt"]),
    ("power", 1e9, &["gw", "gigawatt"]),
    ("power", 745.699_871_582_270_2, &["hp", "horsepower", "bhp"]),
    ("power", 735.498_75, &["ps", "metric horsepower", "cv"]),
    ("power", 0.293_071_070_172_222, &["btu/h", "btu/hr", "btuh"]),
    // force — newton
    ("force", 1.0, &["n", "newton"]),
    ("force", 1e3, &["kn", "kilonewton"]),
    (
        "force",
        4.448_221_615_260_5,
        &["lbf", "pound-force", "pound force"],
    ),
    ("force", 9.806_65, &["kgf", "kilogram-force", "kp"]),
    ("force", 1e-5, &["dyn", "dyne"]),
    // angle — radian
    ("angle", 1.0, &["rad", "radian"]),
    ("angle", PI / 180.0, &["deg", "degree", "°"]),
    ("angle", PI / 200.0, &["grad", "gon", "gradian"]),
    ("angle", PI / 10_800.0, &["arcmin", "arcminute"]),
    ("angle", PI / 648_000.0, &["arcsec", "arcsecond"]),
    ("angle", 2.0 * PI, &["turn", "rev", "revolution"]),
    // frequency — hertz
    ("frequency", 1.0, &["hz", "hertz"]),
    ("frequency", 1e3, &["khz", "kilohertz"]),
    ("frequency", 1e6, &["mhz", "megahertz"]),
    ("frequency", 1e9, &["ghz", "gigahertz"]),
    ("frequency", 1.0 / 60.0, &["rpm"]),
];

fn find(u: &str) -> Option<(&'static str, f64, &'static str)> {
    let raw = u.trim();
    // Case matters for bits vs bytes: "Mb"/"Gb" are bits, "MB"/"GB" bytes.
    if raw.len() == 2
        && raw.ends_with('b')
        && raw.starts_with(['K', 'k', 'M', 'G', 'T'])
        && raw != "kb"
    {
        let name = format!("{}bit", raw[..1].to_lowercase());
        return find(&name);
    }
    let l = raw.to_lowercase();
    let l = l.trim();
    let candidates = [
        l.to_string(),
        l.trim_end_matches('s').to_string(),
        l.trim_end_matches("es").to_string(),
        l.replace(" per ", "/"),
        l.replace("square ", "sq "),
        l.replace("sq ", "square "),
        l.replace("cu ", "cubic "),
    ];
    for c in candidates.iter() {
        if c.is_empty() {
            continue;
        }
        for (cat, f, names) in UNITS {
            if names.iter().any(|n| n == c) {
                return Some((cat, *f, names[0]));
            }
        }
    }
    None
}

fn temp_unit(u: &str) -> Option<char> {
    match u
        .trim()
        .to_lowercase()
        .trim_start_matches('°')
        .trim_start_matches("deg")
        .trim()
    {
        "c" | "celsius" | "centigrade" => Some('C'),
        "f" | "fahrenheit" => Some('F'),
        "k" | "kelvin" | "kelvins" => Some('K'),
        "r" | "rankine" => Some('R'),
        _ => None,
    }
}

/// (kind, factor): mpg-style (distance per volume) vs l/100km (volume per distance).
fn fuel_unit(u: &str) -> Option<(bool, f64, &'static str)> {
    // Stored as km per litre for "distance per volume".
    match u.trim().to_lowercase().replace(' ', "").as_str() {
        "mpg" | "mpg(us)" | "usmpg" | "milespergallon" => {
            Some((true, 1.609_344 / 3.785_411_784, "mpg (US)"))
        }
        "mpg(uk)" | "ukmpg" | "mpgimp" | "impmpg" => Some((true, 1.609_344 / 4.546_09, "mpg (UK)")),
        "km/l" | "kmpl" | "kml" => Some((true, 1.0, "km/L")),
        "l/100km" | "l/100" | "litresper100km" | "litersper100km" => {
            Some((false, 100.0, "L/100 km"))
        }
        _ => None,
    }
}

fn show(x: f64) -> String {
    if x != 0.0 && (x.abs() >= 1e15 || x.abs() < 1e-6) {
        format!("{x:.6e}")
    } else {
        fmt_sig(x, 10)
    }
}

pub fn convert(value: f64, from: &str, to: &str) -> Result<(f64, String, String)> {
    if let (Some(a), Some(b)) = (temp_unit(from), temp_unit(to)) {
        let k = match a {
            'C' => value + 273.15,
            'F' => (value - 32.0) * 5.0 / 9.0 + 273.15,
            'R' => value * 5.0 / 9.0,
            _ => value,
        };
        if k < -1e-9 {
            bail!("{value} °{a} is below absolute zero");
        }
        let r = match b {
            'C' => k - 273.15,
            'F' => (k - 273.15) * 9.0 / 5.0 + 32.0,
            'R' => k * 9.0 / 5.0,
            _ => k,
        };
        let label = |c: char| {
            if c == 'K' {
                "K".to_string()
            } else {
                format!("°{c}")
            }
        };
        return Ok((r, label(a), label(b)));
    }
    if let (Some((da, fa, na)), Some((db, fb, nb))) = (fuel_unit(from), fuel_unit(to)) {
        if value <= 0.0 {
            bail!("fuel economy must be positive");
        }
        let kmpl = if da { value * fa } else { fa / value };
        let r = if db { kmpl / fb } else { fb / kmpl };
        return Ok((r, na.into(), nb.into()));
    }
    let (ca, fa, na) = find(from).ok_or_else(|| anyhow!("unknown unit '{from}'"))?;
    let (cb, fb, nb) = find(to).ok_or_else(|| anyhow!("unknown unit '{to}'"))?;
    if ca != cb {
        bail!("cannot convert {ca} ({na}) to {cb} ({nb})");
    }
    Ok((value * fa / fb, na.into(), nb.into()))
}

pub fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "convert_units",
        group: "units",
        description: "Convert between units: length, mass/weight, volume, temperature (C/F/K/R), speed, area, time, data (KB=1000, KiB=1024; Mb=bits), data rate, \
                      pressure, energy, power, force, angle, frequency, fuel economy (mpg ↔ L/100km).",
        keywords: "convert units conversion km miles kg pounds lbs celsius fahrenheit liters gallons feet meters inches cm mph psi bar joules calories kwh hp gb mb acres",
        params: vec![
            req("value", Ty::Num, "number to convert"),
            req("fromUnit", Ty::Str, "e.g. km, lb, °F, gallon, psi"),
            req("toUnit", Ty::Str, "e.g. miles, kg, °C, litre, bar"),
        ],
        access: Access::Pure,
        run: convert_tool,
    }]
}

fn convert_tool(_: &Ctx, a: &Args) -> Result<String> {
    let v = a.f64("value")?;
    let from = a.str("fromUnit")?;
    let to = a.str("toUnit")?;
    let (r, na, nb) = convert(v, &from, &to)?;
    let mut s = heading("Unit Conversion") + &format!("{} {na} = {} {nb}", show(v), show(r));
    let decimal = ["kb", "mb", "gb", "tb", "pb"];
    match find(&from).map(|x| x.0) {
        Some("time")
            if [na.as_str(), nb.as_str()]
                .iter()
                .any(|u| *u == "month" || *u == "yr") =>
        {
            s += "\n(months and years are Gregorian averages: 30.436875 and 365.2425 days)";
        }
        Some("data") if decimal.contains(&na.as_str()) || decimal.contains(&nb.as_str()) => {
            s += "\n(KB/MB/GB are decimal, 1 GB = 10⁹ bytes; use KiB/MiB/GiB for 1024-based sizes)";
        }
        _ => {}
    }
    if r != 0.0 && v != 0.0 {
        s += &format!("\n1 {na} = {} {nb}", show(r / v));
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(v: f64, a: &str, b: &str) -> f64 {
        convert(v, a, b).unwrap().0
    }

    #[test]
    fn conversions() {
        assert!((c(1.0, "mile", "km") - 1.609_344).abs() < 1e-12);
        assert!((c(100.0, "°F", "celsius") - 37.777_777_8).abs() < 1e-6);
        assert!((c(0.0, "C", "K") - 273.15).abs() < 1e-9);
        assert!((c(10.0, "pounds", "kg") - 4.535_923_7).abs() < 1e-9);
        assert!((c(1.0, "GiB", "MB") - 1_073.741_824).abs() < 1e-9);
        assert!((c(100.0, "Mb", "MB") - 12.5).abs() < 1e-9);
        assert!((c(30.0, "psi", "bar") - 2.068_427).abs() < 1e-6);
        assert!((c(1.0, "kWh", "kcal") - 860.420_65).abs() < 1e-4);
        assert!((c(30.0, "mpg", "L/100km") - 7.840_486).abs() < 1e-5);
        assert!((c(5.0, "square feet", "m2") - 0.464_515_2).abs() < 1e-9);
        assert!((c(3.0, "tablespoons", "teaspoons") - 9.0).abs() < 1e-9);
        assert!(convert(1.0, "kg", "m").is_err());
        assert!(convert(-500.0, "C", "K").is_err());
    }
}
