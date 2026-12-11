//! Astronomy: planets, stars, orbital mechanics, celestial coordinates, moon phase (AstronomyTool).

use std::f64::consts::PI;

use anyhow::{Result, anyhow, bail};
use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime, Utc};

use super::util::{grouped, heading};
use crate::tools::{Access, Args, Ctx, Tool, Ty, args::KeyValues, fmt_sig, opt, req, sci as sci_d};

const G: f64 = 6.674_30e-11;
const SIGMA: f64 = 5.670_374_419e-8;
const L_SUN: f64 = 3.828e26;
const R_SUN: f64 = 6.957e8;
const PC_LY: f64 = 3.261_56;
const SYNODIC: f64 = 29.530_588_861;
/// Mean new moon of 2000-01-06 18:14 UTC as a Julian date.
const NEW_MOON_JD: f64 = 2_451_550.259_7;

fn sci(x: f64) -> String {
    if x == 0.0 { "0".into() } else { sci_d(x, 4) }
}

struct Planet {
    name: &'static str,
    mass: f64,
    earth_masses: f64,
    radius_km: f64,
    au: f64,
    period_years: f64,
    rotation_hours: f64,
    moons: u32,
    gravity: f64,
    temperature: &'static str,
    atmosphere: &'static str,
    class: &'static str,
}

const PLANETS: &[Planet] = &[
    Planet {
        name: "Mercury",
        mass: 3.301e23,
        earth_masses: 0.0553,
        radius_km: 2439.7,
        au: 0.387,
        period_years: 0.2408,
        rotation_hours: 1407.6,
        moons: 0,
        gravity: 3.7,
        temperature: "-173 to 427 °C",
        atmosphere: "Virtually none (trace O₂, Na, H₂, He, K)",
        class: "Terrestrial",
    },
    Planet {
        name: "Venus",
        mass: 4.867e24,
        earth_masses: 0.815,
        radius_km: 6051.8,
        au: 0.723,
        period_years: 0.6152,
        rotation_hours: -5832.5,
        moons: 0,
        gravity: 8.87,
        temperature: "462 °C (average)",
        atmosphere: "96.5% CO₂, 3.5% N₂ (thick, dense)",
        class: "Terrestrial",
    },
    Planet {
        name: "Earth",
        mass: 5.972e24,
        earth_masses: 1.0,
        radius_km: 6371.0,
        au: 1.0,
        period_years: 1.0,
        rotation_hours: 23.93,
        moons: 1,
        gravity: 9.81,
        temperature: "-89 to 57 °C",
        atmosphere: "78% N₂, 21% O₂, 0.9% Ar, 0.04% CO₂",
        class: "Terrestrial",
    },
    Planet {
        name: "Mars",
        mass: 6.417e23,
        earth_masses: 0.107,
        radius_km: 3389.5,
        au: 1.524,
        period_years: 1.881,
        rotation_hours: 24.62,
        moons: 2,
        gravity: 3.72,
        temperature: "-140 to 20 °C",
        atmosphere: "95.3% CO₂, 2.7% N₂, 1.6% Ar",
        class: "Terrestrial",
    },
    Planet {
        name: "Jupiter",
        mass: 1.898e27,
        earth_masses: 317.8,
        radius_km: 69911.0,
        au: 5.203,
        period_years: 11.86,
        rotation_hours: 9.93,
        moons: 97,
        gravity: 24.79,
        temperature: "-108 °C (cloud tops)",
        atmosphere: "89.8% H₂, 10.2% He (traces CH₄, NH₃, H₂O)",
        class: "Gas giant",
    },
    Planet {
        name: "Saturn",
        mass: 5.683e26,
        earth_masses: 95.16,
        radius_km: 58232.0,
        au: 9.537,
        period_years: 29.46,
        rotation_hours: 10.66,
        moons: 274,
        gravity: 10.44,
        temperature: "-139 °C (cloud tops)",
        atmosphere: "96.3% H₂, 3.25% He (traces CH₄, NH₃)",
        class: "Gas giant",
    },
    Planet {
        name: "Uranus",
        mass: 8.681e25,
        earth_masses: 14.54,
        radius_km: 25362.0,
        au: 19.19,
        period_years: 84.01,
        rotation_hours: -17.24,
        moons: 28,
        gravity: 8.87,
        temperature: "-197 °C (cloud tops)",
        atmosphere: "82.5% H₂, 15.2% He, 2.3% CH₄",
        class: "Ice giant",
    },
    Planet {
        name: "Neptune",
        mass: 1.024e26,
        earth_masses: 17.15,
        radius_km: 24622.0,
        au: 30.07,
        period_years: 164.8,
        rotation_hours: 16.11,
        moons: 16,
        gravity: 11.15,
        temperature: "-201 °C (cloud tops)",
        atmosphere: "80% H₂, 19% He, 1.5% CH₄",
        class: "Ice giant",
    },
    Planet {
        name: "Pluto",
        mass: 1.303e22,
        earth_masses: 0.00218,
        radius_km: 1188.3,
        au: 39.48,
        period_years: 247.9,
        rotation_hours: -153.29,
        moons: 5,
        gravity: 0.62,
        temperature: "-233 to -223 °C",
        atmosphere: "Thin N₂, CH₄, CO (~1 Pa)",
        class: "Dwarf planet",
    },
];

/// class, temperature K, colour, luminosity L☉, mass M☉, examples
const SPECTRAL: &[(&str, &str, &str, &str, &str, &str)] = &[
    (
        "O",
        "30,000 – 50,000+",
        "Blue",
        ">30,000",
        "16 – 150+",
        "10 Lacertae, Zeta Ophiuchi",
    ),
    (
        "B",
        "10,000 – 30,000",
        "Blue-white",
        "25 – 30,000",
        "2.1 – 16",
        "Rigel, Spica, Regulus",
    ),
    (
        "A",
        "7,500 – 10,000",
        "White",
        "5 – 25",
        "1.4 – 2.1",
        "Sirius, Vega, Altair",
    ),
    (
        "F",
        "6,000 – 7,500",
        "Yellow-white",
        "1.5 – 5",
        "1.04 – 1.4",
        "Canopus, Procyon, Polaris",
    ),
    (
        "G",
        "5,200 – 6,000",
        "Yellow",
        "0.6 – 1.5",
        "0.8 – 1.04",
        "Sun, Alpha Centauri A, Capella",
    ),
    (
        "K",
        "3,700 – 5,200",
        "Orange",
        "0.08 – 0.6",
        "0.45 – 0.8",
        "Arcturus, Aldebaran, Alpha Centauri B",
    ),
    (
        "M",
        "2,400 – 3,700",
        "Red",
        "<0.08 (main sequence)",
        "0.08 – 0.45",
        "Betelgeuse, Proxima Centauri, Barnard's Star",
    ),
];

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "astronomy_planet_info",
            group: "astronomy",
            description: "Solar-system planet data (8 planets + Pluto): mass, radius, distance from Sun, orbital/rotation period, moons, gravity, temperature, atmosphere.",
            keywords: "planet solar system mercury venus earth mars jupiter saturn uranus neptune pluto moons gravity orbit distance sun",
            params: vec![req(
                "planet",
                Ty::Str,
                "planet name, or 'all' for a comparison table",
            )],
            access: Access::Pure,
            run: planet_info,
        },
        Tool {
            name: "astronomy_star_properties",
            group: "astronomy",
            description: "Stellar calculations: luminosity (radius_solar=, temperature_k=), absolute_magnitude (apparent_magnitude=, distance_parsec=), \
                          apparent_magnitude (absolute_magnitude=, distance_parsec=), distance (parallax_arcsec=), spectral_class (type=O..M or all).",
            keywords: "star stellar luminosity magnitude absolute apparent parallax parsec light-year spectral class temperature",
            params: vec![
                req("calculation", Ty::Str, "which calculation").one_of(&[
                    "luminosity",
                    "absolute_magnitude",
                    "apparent_magnitude",
                    "distance",
                    "spectral_class",
                ]),
                opt(
                    "params",
                    Ty::Str,
                    "key=value pairs, e.g. 'radius_solar=1.2, temperature_k=6000'",
                ),
            ],
            access: Access::Pure,
            run: star,
        },
        Tool {
            name: "astronomy_orbital_mechanics",
            group: "astronomy",
            description: "Orbits: orbital_velocity / escape_velocity (mass_kg=, radius_m=), orbital_period (semi_major_axis_m=, central_mass_kg=), \
                          hohmann_transfer (r1_m=, r2_m=, central_mass_kg=), gravitational_force (m1_kg=, m2_kg=, distance_m=). Body names like mass=earth work.",
            keywords: "orbit orbital velocity escape velocity period kepler hohmann transfer delta-v satellite gravitational force",
            params: vec![
                req("calculation", Ty::Str, "which calculation").one_of(&[
                    "orbital_velocity",
                    "escape_velocity",
                    "orbital_period",
                    "hohmann_transfer",
                    "gravitational_force",
                ]),
                req("params", Ty::Str, "key=value pairs in SI units"),
            ],
            access: Access::Pure,
            run: orbital,
        },
        Tool {
            name: "astronomy_celestial_coordinates",
            group: "astronomy",
            description: "Celestial coordinates: ra_format (ra=), dec_format (dec=), equatorial_to_horizontal (ra_hours, dec_deg, latitude_deg and lst_hours — \
                          or longitude_deg [+ datetime UTC] to compute LST), horizontal_to_equatorial (alt_deg, az_deg, latitude_deg, lst_hours or longitude_deg), \
                          angular_separation (ra1_deg, dec1_deg, ra2_deg, dec2_deg), sidereal_time (longitude_deg[, datetime]).",
            keywords: "celestial coordinates right ascension declination altitude azimuth hour angle sidereal time angular separation equatorial horizontal sky",
            params: vec![
                req("conversion", Ty::Str, "which conversion").one_of(&[
                    "ra_format",
                    "dec_format",
                    "equatorial_to_horizontal",
                    "horizontal_to_equatorial",
                    "angular_separation",
                    "sidereal_time",
                ]),
                req("params", Ty::Str, "key=value pairs"),
            ],
            access: Access::Pure,
            run: coordinates,
        },
        Tool {
            name: "astronomy_moon_phase",
            group: "astronomy",
            description: "Moon phase for a date (default today): phase name, illumination, age in the lunar cycle, next new and full moon.",
            keywords: "moon phase lunar full moon new moon illumination crescent gibbous quarter lunation",
            params: vec![opt("date", Ty::Str, "YYYY-MM-DD (default today)")],
            access: Access::Pure,
            run: moon_phase,
        },
    ]
}

fn planet_info(_: &Ctx, a: &Args) -> Result<String> {
    let q = a.str("planet")?.trim().to_lowercase();
    if q == "all" || q == "planets" {
        let mut s = heading("Solar System")
            + &format!(
                "{:<8} {:>10} {:>9} {:>8} {:>9} {:>6} {:>7}\n",
                "Planet", "Mass (M⊕)", "Radius km", "AU", "Year (y)", "Moons", "g m/s²"
            );
        for p in PLANETS {
            s += &format!(
                "{:<8} {:>10} {:>9} {:>8} {:>9} {:>6} {:>7}\n",
                p.name, p.earth_masses, p.radius_km, p.au, p.period_years, p.moons, p.gravity
            );
        }
        return Ok(s.trim_end().to_string());
    }
    let p = PLANETS
        .iter()
        .find(|p| p.name.to_lowercase() == q)
        .ok_or_else(|| {
            anyhow!("unknown planet '{q}'; available: Mercury … Neptune, Pluto, or 'all'")
        })?;
    Ok(format!(
        "{}  Mass:              {} kg ({} Earth masses)\n  Radius:            {} km\n  Distance from Sun: {} AU ({} km)\n  Orbital period:    {} years\n  \
         Rotation period:   {} hours{}\n  Known moons:       {} (as of 2025)\n  Surface gravity:   {} m/s²\n  Temperature:       {}\n  Atmosphere:        {}",
        heading(&format!("{} — {}", p.name, p.class)),
        sci(p.mass),
        p.earth_masses,
        grouped(p.radius_km, if p.radius_km.fract() == 0.0 { 0 } else { 1 }),
        p.au,
        sci(p.au * 1.495_978_707e8),
        p.period_years,
        p.rotation_hours,
        if p.rotation_hours < 0.0 {
            " (retrograde)"
        } else {
            ""
        },
        p.moons,
        p.gravity,
        p.temperature,
        p.atmosphere
    ))
}

fn star(_: &Ctx, a: &Args) -> Result<String> {
    let calc = a.str("calculation")?.trim().to_lowercase();
    let raw = a.opt_str("params").unwrap_or_default();
    let kv = KeyValues::parse(&raw);
    Ok(match calc.as_str() {
        "luminosity" => {
            let r = kv.need_any(&["radius_solar", "radius", "r"])?;
            let t = kv.need_any(&["temperature_k", "temperature", "t", "teff"])?;
            let rm = r * R_SUN;
            let l = 4.0 * PI * rm * rm * SIGMA * t.powi(4);
            let ls = l / L_SUN;
            format!(
                "{}Formula: L = 4πR²σT⁴\n\nInputs:\n  Radius:      {r} R☉ ({} m)\n  Temperature: {} K\n\nResults:\n  Luminosity:  {} W\n  Luminosity:  {} L☉",
                heading("Stellar Luminosity"),
                sci(rm),
                grouped(t, 0),
                sci(l),
                fmt_sig(ls, 6)
            )
        }
        "absolute_magnitude" | "apparent_magnitude" => {
            let d = kv.need_any(&["distance_parsec", "distance_pc", "distance", "d"])?;
            if d <= 0.0 {
                bail!("distance must be positive");
            }
            let dm = 5.0 * (d / 10.0).log10();
            if calc == "absolute_magnitude" {
                let m = kv.need_any(&["apparent_magnitude", "m"])?;
                format!(
                    "{}Formula: M = m − 5·log₁₀(d/10)\n\nInputs:\n  m = {m}\n  d = {d} pc ({:.2} ly)\n\nResult:\n  M = {:.4}",
                    heading("Absolute Magnitude"),
                    d * PC_LY,
                    m - dm
                )
            } else {
                let m = kv.need_any(&["absolute_magnitude", "M"])?;
                format!(
                    "{}Formula: m = M + 5·log₁₀(d/10)\n\nInputs:\n  M = {m}\n  d = {d} pc ({:.2} ly)\n\nResult:\n  m = {:.4}",
                    heading("Apparent Magnitude"),
                    d * PC_LY,
                    m + dm
                )
            }
        }
        "distance" => {
            let mut p = kv.need_any(&["parallax_arcsec", "parallax", "p"])?;
            let mas = kv.get("parallax_mas");
            if let Some(m) = mas {
                p = m / 1000.0;
            }
            if p <= 0.0 {
                bail!("parallax must be positive");
            }
            let pc = 1.0 / p;
            format!(
                "{}Formula: d = 1/p\n\nInput:\n  Parallax: {p} arcsec\n\nResults:\n  {:.4} parsecs\n  {:.4} light-years\n  {} AU",
                heading("Stellar Distance from Parallax"),
                pc,
                pc * PC_LY,
                sci(pc * 206_264.806)
            )
        }
        "spectral_class" => {
            let t = kv
                .text_any(&["type", "class"])
                .unwrap_or(raw.trim())
                .trim()
                .to_uppercase();
            let t = if t.is_empty() { "ALL".to_string() } else { t };
            if t == "ALL" {
                let mut s = heading("Stellar Spectral Classes")
                    + &format!(
                        "{:<6} {:<18} {:<13} {:<22} {:<12}\n",
                        "Class", "Temperature (K)", "Colour", "Luminosity (L☉)", "Mass (M☉)"
                    );
                for (c, temp, col, l, m, _) in SPECTRAL {
                    s += &format!("{c:<6} {temp:<18} {col:<13} {l:<22} {m:<12}\n");
                }
                s += "\nExamples:\n";
                for (c, .., ex) in SPECTRAL {
                    s += &format!("  {c}: {ex}\n");
                }
                s.trim_end().to_string()
            } else {
                let first = t.chars().next().map(|c| c.to_string()).unwrap_or_default();
                let (c, temp, col, l, m, ex) =
                    SPECTRAL.iter().find(|x| x.0 == first).ok_or_else(|| {
                        anyhow!("unknown spectral class '{t}'; use O, B, A, F, G, K, M or all")
                    })?;
                format!(
                    "{}Temperature: {temp} K\nColour:      {col}\nLuminosity:  {l} L☉\nMass:        {m} M☉\nExamples:    {ex}",
                    heading(&format!("Spectral Class {c}"))
                )
            }
        }
        _ => bail!(
            "unknown calculation; use luminosity, absolute_magnitude, apparent_magnitude, distance, spectral_class"
        ),
    })
}

/// A mass given as a number or a body name.
fn body_mass(kv: &KeyValues, keys: &[&str]) -> Result<f64> {
    if let Some(x) = kv.any(keys) {
        return Ok(x);
    }
    let name = kv
        .text_any(keys)
        .ok_or_else(|| anyhow!("missing value '{}'", keys[0]))?
        .trim()
        .to_lowercase();
    if name == "sun" {
        return Ok(1.988_92e30);
    }
    if name == "moon" {
        return Ok(7.342e22);
    }
    PLANETS
        .iter()
        .find(|p| p.name.to_lowercase() == name)
        .map(|p| p.mass)
        .ok_or_else(|| anyhow!("'{}' is not a number or a known body", name))
}

fn kmps(v: f64) -> String {
    format!("{v:.2} m/s ({:.4} km/s)", v / 1000.0)
}

fn orbital(_: &Ctx, a: &Args) -> Result<String> {
    let calc = a.str("calculation")?.trim().to_lowercase();
    let kv = KeyValues::parse(&a.str("params")?);
    Ok(match calc.as_str() {
        "orbital_velocity" | "escape_velocity" => {
            let m = body_mass(&kv, &["mass_kg", "mass", "central_mass_kg", "M"])?;
            let r = kv.need_any(&["radius_m", "radius", "r"])?;
            if r <= 0.0 {
                bail!("radius must be positive");
            }
            let (title, f, k) = if calc == "orbital_velocity" {
                ("Orbital Velocity", "v = √(GM/r)", 1.0)
            } else {
                ("Escape Velocity", "v = √(2GM/r)", 2.0)
            };
            format!(
                "{}Formula: {f}\n\nInputs:\n  M = {} kg\n  r = {} m\n\nResult:\n  v = {}",
                heading(title),
                sci(m),
                sci(r),
                kmps((k * G * m / r).sqrt())
            )
        }
        "orbital_period" => {
            let sma = kv.need_any(&["semi_major_axis_m", "semi_major_axis", "a"])?;
            let m = body_mass(&kv, &["central_mass_kg", "mass_kg", "mass", "M"])?;
            if sma <= 0.0 || m <= 0.0 {
                bail!("semi-major axis and mass must be positive");
            }
            let t = 2.0 * PI * (sma.powi(3) / (G * m)).sqrt();
            format!(
                "{}Formula: T = 2π√(a³/GM)\n\nInputs:\n  a = {} m\n  M = {} kg\n\nResults:\n  T = {} s\n    = {:.4} hours\n    = {:.6} days\n    = {:.6} years",
                heading("Orbital Period (Kepler's 3rd law)"),
                sci(sma),
                sci(m),
                sci(t),
                t / 3600.0,
                t / 86400.0,
                t / (86400.0 * 365.25)
            )
        }
        "hohmann_transfer" => {
            let r1 = kv.need_any(&["r1_m", "r1"])?;
            let r2 = kv.need_any(&["r2_m", "r2"])?;
            let m = body_mass(&kv, &["central_mass_kg", "mass_kg", "mass", "M"])?;
            if r1 <= 0.0 || r2 <= 0.0 || m <= 0.0 {
                bail!("all values must be positive");
            }
            let mu = G * m;
            let at = (r1 + r2) / 2.0;
            let (v1c, v1t) = ((mu / r1).sqrt(), (mu * (2.0 / r1 - 1.0 / at)).sqrt());
            let (v2c, v2t) = ((mu / r2).sqrt(), (mu * (2.0 / r2 - 1.0 / at)).sqrt());
            let (d1, d2) = ((v1t - v1c).abs(), (v2c - v2t).abs());
            let tt = PI * (at.powi(3) / mu).sqrt();
            format!(
                "{}Inputs:\n  r1 = {} m, r2 = {} m, M = {} kg\n\nTransfer orbit semi-major axis: {} m\n\nDeparture burn (at r1):\n  circular {}\n  transfer {}\n  Δv1 = {}\n\n\
                 Arrival burn (at r2):\n  transfer {}\n  circular {}\n  Δv2 = {}\n\nTotal Δv: {}\nTransfer time: {} s ({:.2} days)",
                heading("Hohmann Transfer"),
                sci(r1),
                sci(r2),
                sci(m),
                sci(at),
                kmps(v1c),
                kmps(v1t),
                kmps(d1),
                kmps(v2t),
                kmps(v2c),
                kmps(d2),
                kmps(d1 + d2),
                sci(tt),
                tt / 86400.0
            )
        }
        "gravitational_force" => {
            let m1 = body_mass(&kv, &["m1_kg", "m1"])?;
            let m2 = body_mass(&kv, &["m2_kg", "m2"])?;
            let d = kv.need_any(&["distance_m", "distance", "r"])?;
            if d <= 0.0 {
                bail!("distance must be positive");
            }
            format!(
                "{}Formula: F = Gm₁m₂/r²\n\nInputs:\n  m1 = {} kg\n  m2 = {} kg\n  r  = {} m\n\nResult:\n  F = {} N",
                heading("Gravitational Force"),
                sci(m1),
                sci(m2),
                sci(d),
                sci(G * m1 * m2 / (d * d))
            )
        }
        _ => bail!(
            "unknown calculation; use orbital_velocity, escape_velocity, orbital_period, hohmann_transfer, gravitational_force"
        ),
    })
}

fn sexagesimal(s: &str) -> Result<f64> {
    let t = s.trim();
    let neg = t.starts_with('-');
    let parts: Vec<f64> = t
        .trim_start_matches(['-', '+'])
        .split([':', ' ', 'h', 'm', 's', '°', '\'', '"', 'd'])
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<f64>()
                .map_err(|_| anyhow!("'{s}' is not a valid angle"))
        })
        .collect::<Result<_>>()?;
    if parts.is_empty() {
        bail!("'{s}' is not a valid angle");
    }
    let v = parts[0] + parts.get(1).unwrap_or(&0.0) / 60.0 + parts.get(2).unwrap_or(&0.0) / 3600.0;
    Ok(if neg { -v } else { v })
}

fn split_sexagesimal(x: f64) -> (u32, u32, f64) {
    let a = x.abs();
    let mut d = a.trunc() as u32;
    let mut m = ((a - d as f64) * 60.0).trunc() as u32;
    let mut s = ((a - d as f64) * 60.0 - m as f64) * 60.0;
    if s >= 59.995 {
        s = 0.0;
        m += 1;
    }
    if m >= 60 {
        m = 0;
        d += 1;
    }
    (d, m, s)
}

fn parse_when(kv: &KeyValues) -> Result<DateTime<Utc>> {
    match kv.text_any(&["datetime", "time", "date", "utc"]) {
        None => Ok(Utc::now()),
        Some(t) => {
            let t = t.trim();
            if let Ok(d) = DateTime::parse_from_rfc3339(t) {
                return Ok(d.with_timezone(&Utc));
            }
            for f in [
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M",
                "%Y-%m-%d %H:%M",
            ] {
                if let Ok(d) = NaiveDateTime::parse_from_str(t, f) {
                    return Ok(d.and_utc());
                }
            }
            NaiveDate::parse_from_str(t, "%Y-%m-%d")
                .map(|d| d.and_hms_opt(0, 0, 0).unwrap().and_utc())
                .map_err(|_| anyhow!("datetime '{t}' should look like 2025-06-15T22:30:00Z (UTC)"))
        }
    }
}

fn julian(t: DateTime<Utc>) -> f64 {
    t.timestamp() as f64 / 86400.0 + 2_440_587.5 + t.timestamp_subsec_nanos() as f64 / 8.64e13
}

/// Local sidereal time in hours.
fn lst(jd: f64, lon_deg: f64) -> f64 {
    let gmst = 18.697_374_558 + 24.065_709_824_419_08 * (jd - 2_451_545.0);
    (gmst + lon_deg / 15.0).rem_euclid(24.0)
}

/// LST from lst_hours=, or from longitude_deg= (+ datetime=), with a note on where it came from.
fn lst_from(kv: &KeyValues) -> Result<(f64, String)> {
    if let Some(l) = kv.any(&["lst_hours", "lst"]) {
        return Ok((l, String::new()));
    }
    let lon = kv.any(&["longitude_deg", "longitude", "lon"]).ok_or_else(|| anyhow!("give lst_hours=…, or longitude_deg=… (east positive) with an optional datetime=… UTC"))?;
    let t = parse_when(kv)?;
    let l = lst(julian(t), lon);
    Ok((
        l,
        format!(
            "  LST computed for {} at longitude {lon}°: {l:.4} h\n",
            t.format("%Y-%m-%d %H:%M:%S UTC")
        ),
    ))
}

fn coordinates(_: &Ctx, a: &Args) -> Result<String> {
    let conv = a.str("conversion")?.trim().to_lowercase();
    let raw = a.str("params")?;
    let kv = KeyValues::parse(&raw);
    Ok(match conv.as_str() {
        "ra_format" => {
            let ra = kv.text("ra").unwrap_or(raw.trim()).trim();
            let mut s = heading("Right Ascension Conversion");
            if ra.contains([':', 'h', ' ']) {
                let h = sexagesimal(ra)?;
                s += &format!(
                    "Input: {ra} (h:m:s)\n\n  Decimal hours:   {h:.6} h\n  Decimal degrees: {:.6}°",
                    h * 15.0
                );
            } else {
                let deg: f64 = ra
                    .parse()
                    .map_err(|_| anyhow!("ra '{ra}' is not a number or h:m:s"))?;
                let h = deg.rem_euclid(360.0) / 15.0;
                let (hh, mm, ss) = split_sexagesimal(h);
                s += &format!(
                    "Input: {deg}°\n\n  Decimal hours: {h:.6} h\n  HMS: {hh}h {mm}m {ss:.2}s  ({hh}:{mm:02}:{ss:05.2})"
                );
            }
            s
        }
        "dec_format" => {
            let dec = kv.text("dec").unwrap_or(raw.trim()).trim();
            let mut s = heading("Declination Conversion");
            if dec.contains([':', '°', ' ', '\'']) {
                s += &format!(
                    "Input: {dec} (d:m:s)\n\n  Decimal degrees: {:.6}°",
                    sexagesimal(dec)?
                );
            } else {
                let deg: f64 = dec
                    .parse()
                    .map_err(|_| anyhow!("dec '{dec}' is not a number or d:m:s"))?;
                let (d, m, sec) = split_sexagesimal(deg);
                let sign = if deg < 0.0 { "-" } else { "+" };
                s += &format!(
                    "Input: {deg}°\n\n  DMS: {sign}{d}° {m}' {sec:.2}\"  ({sign}{d}:{m:02}:{sec:05.2})"
                );
            }
            s
        }
        "equatorial_to_horizontal" => {
            let ra = match kv.text("ra_hours").or(kv.text("ra")) {
                Some(t) => sexagesimal(t)?,
                None => kv.need_any(&["ra_deg"])? / 15.0,
            };
            let dec = sexagesimal(
                kv.text_any(&["dec_deg", "dec"])
                    .ok_or_else(|| anyhow!("missing dec_deg"))?,
            )?;
            let lat = kv.need_any(&["latitude_deg", "latitude", "lat"])?;
            let (lst_h, note) = lst_from(&kv)?;
            let ha = (lst_h - ra) * 15.0;
            let (har, decr, latr) = (ha.to_radians(), dec.to_radians(), lat.to_radians());
            let sin_alt = decr.sin() * latr.sin() + decr.cos() * latr.cos() * har.cos();
            let alt = sin_alt.asin();
            let cos_az =
                ((decr.sin() - alt.sin() * latr.sin()) / (alt.cos() * latr.cos())).clamp(-1.0, 1.0);
            let mut az = cos_az.acos().to_degrees();
            if har.sin() > 0.0 {
                az = 360.0 - az;
            }
            let alt = alt.to_degrees();
            format!(
                "{}Inputs:\n  RA {ra:.4} h, Dec {dec:.4}°, latitude {lat:.4}°, LST {lst_h:.4} h\n{note}\n  Hour angle: {:.4}°\n\nResults:\n  Altitude: {alt:.4}°\n  Azimuth:  {az:.4}° (from north, through east){}",
                heading("Equatorial → Horizontal"),
                ha.rem_euclid(360.0),
                if alt < 0.0 {
                    "\n\n  The object is below the horizon."
                } else {
                    ""
                }
            )
        }
        "horizontal_to_equatorial" => {
            let alt = kv.need_any(&["alt_deg", "altitude", "alt"])?;
            let az = kv.need_any(&["az_deg", "azimuth", "az"])?;
            let lat = kv.need_any(&["latitude_deg", "latitude", "lat"])?;
            let (lst_h, note) = lst_from(&kv)?;
            let (altr, azr, latr) = (alt.to_radians(), az.to_radians(), lat.to_radians());
            let decr = (altr.sin() * latr.sin() + altr.cos() * latr.cos() * azr.cos()).asin();
            let cos_ha = ((altr.sin() - decr.sin() * latr.sin()) / (decr.cos() * latr.cos()))
                .clamp(-1.0, 1.0);
            let mut ha = cos_ha.acos().to_degrees();
            if azr.sin() > 0.0 {
                ha = 360.0 - ha;
            }
            let ra = (lst_h - ha / 15.0).rem_euclid(24.0);
            format!(
                "{}Inputs:\n  Alt {alt:.4}°, Az {az:.4}°, latitude {lat:.4}°, LST {lst_h:.4} h\n{note}\nResults:\n  Right ascension: {ra:.4} h ({:.4}°)\n  Declination:     {:.4}°",
                heading("Horizontal → Equatorial"),
                ra * 15.0,
                decr.to_degrees()
            )
        }
        "angular_separation" => {
            let r1 = kv.need_any(&["ra1_deg", "ra1"])?.to_radians();
            let d1 = kv.need_any(&["dec1_deg", "dec1"])?.to_radians();
            let r2 = kv.need_any(&["ra2_deg", "ra2"])?.to_radians();
            let d2 = kv.need_any(&["dec2_deg", "dec2"])?.to_radians();
            let dr = r2 - r1;
            let n1 = d2.cos() * dr.sin();
            let n2 = d1.cos() * d2.sin() - d1.sin() * d2.cos() * dr.cos();
            let den = d1.sin() * d2.sin() + d1.cos() * d2.cos() * dr.cos();
            let sep = (n1.hypot(n2)).atan2(den).to_degrees();
            format!(
                "{}Separation: {sep:.6}°\n          = {:.4} arcmin\n          = {:.2} arcsec",
                heading("Angular Separation (Vincenty)"),
                sep * 60.0,
                sep * 3600.0
            )
        }
        "sidereal_time" | "lst" => {
            let lon = kv
                .any(&["longitude_deg", "longitude", "lon"])
                .unwrap_or(0.0);
            let t = parse_when(&kv)?;
            let jd = julian(t);
            let gmst = lst(jd, 0.0);
            let l = lst(jd, lon);
            let (h, m, s) = split_sexagesimal(l);
            let (gh, gm, gs) = split_sexagesimal(gmst);
            format!(
                "{}Time: {}\nJulian date: {jd:.5}\nGMST: {gmst:.6} h ({gh}h {gm}m {gs:.1}s)\nLST at {lon}°: {l:.6} h ({h}h {m}m {s:.1}s)",
                heading("Sidereal Time"),
                t.format("%Y-%m-%d %H:%M:%S UTC")
            )
        }
        _ => bail!(
            "unknown conversion; use ra_format, dec_format, equatorial_to_horizontal, horizontal_to_equatorial, angular_separation, sidereal_time"
        ),
    })
}

fn phase_name(f: f64) -> &'static str {
    match f {
        f if f < 0.0338 => "New Moon",
        f if f < 0.2162 => "Waxing Crescent",
        f if f < 0.2838 => "First Quarter",
        f if f < 0.4662 => "Waxing Gibbous",
        f if f < 0.5338 => "Full Moon",
        f if f < 0.7162 => "Waning Gibbous",
        f if f < 0.7838 => "Last Quarter",
        f if f < 0.9662 => "Waning Crescent",
        _ => "New Moon",
    }
}

fn moon_phase(_: &Ctx, a: &Args) -> Result<String> {
    let date = match a
        .opt_str("date")
        .filter(|d| !d.trim().is_empty() && !d.eq_ignore_ascii_case("today"))
    {
        Some(d) => NaiveDate::parse_from_str(d.trim(), "%Y-%m-%d")
            .map_err(|_| anyhow!("date should be YYYY-MM-DD"))?,
        None => Utc::now().date_naive(),
    };
    // Evaluate at noon UTC.
    let jd = julian(date.and_hms_opt(12, 0, 0).unwrap().and_utc());
    let age = (jd - NEW_MOON_JD).rem_euclid(SYNODIC);
    let f = age / SYNODIC;
    let illum = (1.0 - (f * 2.0 * PI).cos()) / 2.0 * 100.0;
    let to_new = SYNODIC - age;
    let to_full = (SYNODIC / 2.0 - age).rem_euclid(SYNODIC);
    let day = |d: f64| {
        (date + Duration::days(d.round() as i64))
            .format("%Y-%m-%d")
            .to_string()
    };
    Ok(format!(
        "{}Date: {date}\n\n  Phase:         {}\n  Illumination:  {illum:.1}%\n  Age:           {age:.1} of {SYNODIC:.2} days\n  Next new moon:  {} (in ~{:.0} days)\n  Next full moon: {} (in ~{:.0} days)\n\n\
         (Mean-cycle estimate; actual times can differ by up to ~half a day.)",
        heading("Moon Phase"),
        phase_name(f),
        day(to_new),
        to_new,
        day(to_full),
        to_full
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn astronomy() {
        assert!(run(planet_info, json!({"planet": "Saturn"})).contains("274"));
        let l = run(
            star,
            json!({"calculation": "luminosity", "params": "radius_solar=1, temperature_k=5772"}),
        );
        assert!(l.contains("0.99999"), "{l}");
        assert!(
            run(
                star,
                json!({"calculation": "distance", "params": "parallax_arcsec=0.7687"})
            )
            .contains("4.24")
        );
        let e = run(
            orbital,
            json!({"calculation": "escape_velocity", "params": "mass=earth, radius_m=6.371e6"}),
        );
        assert!(e.contains("11.18"), "{e}");
        assert!(
            run(
                coordinates,
                json!({"conversion": "ra_format", "params": "ra=12:30:00"})
            )
            .contains("187.500000")
        );
        // Full moon on 2024-04-23 (23:49 UTC), new moon 2024-04-08.
        assert!(run(moon_phase, json!({"date": "2024-04-24"})).contains("Full Moon"));
        assert!(run(moon_phase, json!({"date": "2024-04-08"})).contains("New Moon"));
        // GMST at J2000.0 is 18.697 h.
        assert!(
            run(
                coordinates,
                json!({"conversion": "sidereal_time", "params": "datetime=2000-01-01T12:00:00Z"})
            )
            .contains("GMST: 18.6973")
        );
    }
}
