//! Physics: constants, kinematics, projectiles, forces/energy, waves/optics, electricity,
//! thermodynamics (PhysicsTool).

use anyhow::{Result, bail};

use super::util::{formula_result as result, heading, nums_min as check, vals};
use crate::tools::{Access, Args, Ctx, Tool, Ty, args::KeyValues, fmt_sig, opt, req, sci as sci_d};

pub const C: f64 = 299_792_458.0;
pub const G: f64 = 6.674_30e-11;
pub const H: f64 = 6.626_070_15e-34;
pub const K_B: f64 = 1.380_649e-23;
pub const N_A: f64 = 6.022_140_76e23;
pub const E_CHARGE: f64 = 1.602_176_634e-19;
pub const EPSILON_0: f64 = 8.854_187_812_8e-12;
pub const MU_0: f64 = 1.256_637_062_12e-6;
pub const M_ELECTRON: f64 = 9.109_383_701_5e-31;
pub const M_PROTON: f64 = 1.672_621_923_69e-27;
pub const SIGMA: f64 = 5.670_374_419e-8;
pub const R_GAS: f64 = 8.314_462_618;
pub const G_EARTH: f64 = 9.806_65;
pub const K_E: f64 = 8.987_551_792_3e9;

fn fmt(x: f64) -> String {
    if x.is_infinite() {
        return if x > 0.0 { "∞".into() } else { "-∞".into() };
    }
    fmt_sig(x, 12)
}

fn sci(x: f64) -> String {
    sci_d(x, 6)
}

fn arr(v: &[f64]) -> String {
    format!(
        "[{}]",
        v.iter().map(|x| fmt(*x)).collect::<Vec<_>>().join(", ")
    )
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "physics_constants",
            group: "physics",
            description: "Fundamental physical constants (c, G, g, h, ħ, e, ε₀, μ₀, k_B, R, σ, Nₐ, electron/proton mass). Query 'all', a symbol or a category.",
            keywords: "physical constant speed of light planck boltzmann avogadro gravitational electron mass charge permittivity",
            params: vec![req(
                "query",
                Ty::Str,
                "'all', a symbol (c, G, g, h, e, k, R) or mechanics | electromagnetism | quantum | thermodynamics",
            )],
            access: Access::Pure,
            run: constants,
        },
        Tool {
            name: "physics_kinematics",
            group: "physics",
            description: "1D motion with constant acceleration (SUVAT): give any 3 of s, u, v, a, t and get the other 2.",
            keywords: "kinematics suvat displacement velocity acceleration time motion falling braking distance",
            params: vec![
                opt("s", Ty::Num, "displacement (m)"),
                opt("u", Ty::Num, "initial velocity (m/s)"),
                opt("v", Ty::Num, "final velocity (m/s)"),
                opt("a", Ty::Num, "acceleration (m/s²)"),
                opt("t", Ty::Num, "time (s)"),
            ],
            access: Access::Pure,
            run: kinematics,
        },
        Tool {
            name: "physics_projectile",
            group: "physics",
            description: "Projectile launched from flat ground (no air resistance): range, max height, flight time, velocity components.",
            keywords: "projectile launch angle range trajectory ballistic thrown ball cannon how far how high",
            params: vec![
                req("speed", Ty::Num, "launch speed (m/s)"),
                req("angleDeg", Ty::Num, "launch angle above horizontal (0–90°)"),
                opt(
                    "g",
                    Ty::Num,
                    "gravity m/s² (default 9.80665; Moon 1.62, Mars 3.72)",
                ),
            ],
            access: Access::Pure,
            run: projectile,
        },
        Tool {
            name: "physics_forces",
            group: "physics",
            description: "Forces and energy: newton (m,a), gravity (M,m,r), weight (m[,g]), friction (μ,N), centripetal (m,v,r), spring (k,x), \
                          work (F,d,deg), kinetic_energy (m,v), potential_energy (m,h[,g]), momentum (m,v), impulse (F,t), power (W,t — or F=..,v=..).",
            keywords: "force newton mass acceleration gravity weight friction centripetal spring hooke work energy kinetic potential momentum impulse power",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "newton",
                    "gravity",
                    "weight",
                    "friction",
                    "centripetal",
                    "spring",
                    "work",
                    "kinetic_energy",
                    "potential_energy",
                    "momentum",
                    "impulse",
                    "power",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed (SI units)",
                ),
            ],
            access: Access::Pure,
            run: forces,
        },
        Tool {
            name: "physics_waves",
            group: "physics",
            description: "Waves and optics: wave_speed (f,λ), photon_energy (frequency Hz or wavelength m), de_broglie (m,v), \
                          doppler (f, wave speed, observer speed, source speed), snells_law (n1,n2,θ1), thin_lens (f, object distance).",
            keywords: "wave frequency wavelength photon energy de broglie doppler snell refraction lens focal optics light sound",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "wave_speed",
                    "photon_energy",
                    "de_broglie",
                    "doppler",
                    "snells_law",
                    "thin_lens",
                ]),
                req("values", Ty::Str, "comma-separated values (SI units)"),
            ],
            access: Access::Pure,
            run: waves,
        },
        Tool {
            name: "physics_electricity",
            group: "physics",
            description: "Electricity: ohm (two of V=,I=,R=), power (I,V), resistors_series/parallel (list), capacitance (Q,V), capacitors_series/parallel (list), \
                          coulomb (Q1,Q2,r), electric_field (Q,r), rc_circuit (R,C), rl_circuit (L,R), energy_capacitor (C,V).",
            keywords: "electricity ohm voltage current resistance resistor capacitor capacitance circuit coulomb electric field charge rc rl watt",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "ohm",
                    "power",
                    "resistors_series",
                    "resistors_parallel",
                    "capacitance",
                    "capacitors_series",
                    "capacitors_parallel",
                    "coulomb",
                    "electric_field",
                    "rc_circuit",
                    "rl_circuit",
                    "energy_capacitor",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values (SI units); for ohm e.g. 'V=12, R=4'",
                ),
            ],
            access: Access::Pure,
            run: electricity,
        },
        Tool {
            name: "physics_thermodynamics",
            group: "physics",
            description: "Thermodynamics: ideal_gas (three of P=,V=,n=,T= in SI), heat_transfer (m,c,ΔT), thermal_expansion (α,L,ΔT), carnot (Tc,Th), \
                          stefan_boltzmann (ε,A,T), entropy (Q,T), latent_heat (m,L).",
            keywords: "thermodynamics heat temperature ideal gas pressure volume moles specific heat expansion carnot efficiency entropy radiation latent",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "ideal_gas",
                    "heat_transfer",
                    "thermal_expansion",
                    "carnot",
                    "stefan_boltzmann",
                    "entropy",
                    "latent_heat",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values (SI units, temperatures in K)",
                ),
            ],
            access: Access::Pure,
            run: thermo,
        },
    ]
}

fn constants(_: &Ctx, a: &Args) -> Result<String> {
    let raw = a.str("query")?;
    let q = raw.trim().to_lowercase();
    let exact = raw.trim();
    let all = matches!(q.as_str(), "all" | "constant" | "constants");
    let mut s = heading("Physical Constants") + "\n";
    let mut hit = false;
    let has = |w: &[&str]| w.iter().any(|x| q.contains(x));
    if all
        || has(&["mechanic", "gravit", "speed", "light", "relativity"])
        || matches!(exact, "g" | "c" | "G")
    {
        hit = true;
        s += &format!(
            "MECHANICS & RELATIVITY\n  c   = {} m/s          Speed of light in vacuum\n  G   = {} N⋅m²/kg²    Gravitational constant\n  g   = {G_EARTH} m/s²                Standard gravity (Earth)\n\n",
            sci(C),
            sci(G)
        );
    }
    if all
        || has(&[
            "electro", "charge", "permit", "coulomb", "epsilon", "permeab",
        ])
        || exact == "e"
    {
        hit = true;
        s += &format!(
            "ELECTROMAGNETISM\n  e   = {} C           Elementary charge\n  ε₀  = {} F/m         Vacuum permittivity\n  μ₀  = {} H/m         Vacuum permeability\n  k_e = {} N⋅m²/C²    Coulomb's constant\n\n",
            sci(E_CHARGE),
            sci(EPSILON_0),
            sci(MU_0),
            sci(K_E)
        );
    }
    if all
        || has(&[
            "quantum", "planck", "electron", "proton", "avogadro", "hbar", "reduced", "atomic",
        ])
        || exact == "h"
    {
        hit = true;
        s += &format!(
            "QUANTUM & ATOMIC\n  h   = {} J⋅s          Planck constant\n  ℏ   = {} J⋅s          Reduced Planck (h/2π)\n  mₑ  = {} kg          Electron mass\n  mₚ  = {} kg          Proton mass\n  Nₐ  = {} mol⁻¹       Avogadro's number\n\n",
            sci(H),
            sci(H / (2.0 * std::f64::consts::PI)),
            sci(M_ELECTRON),
            sci(M_PROTON),
            sci(N_A)
        );
    }
    if all
        || has(&["thermo", "boltzmann", "stefan", "gas"])
        || matches!(q.as_str(), "k" | "r" | "kb" | "k_b")
    {
        hit = true;
        s += &format!(
            "THERMODYNAMICS\n  k_B = {} J/K          Boltzmann constant\n  R   = {R_GAS} J/(mol⋅K)       Ideal gas constant\n  σ   = {} W/(m²⋅K⁴)   Stefan–Boltzmann constant\n\n",
            sci(K_B),
            sci(SIGMA)
        );
    }
    if !hit {
        s += &format!(
            "No constants matched '{raw}'.\nTry: 'all', 'g', 'G', 'c', 'h', 'mechanics', 'electromagnetism', 'quantum', 'thermodynamics'"
        );
    }
    Ok(s.trim_end().to_string())
}

fn kinematics(_: &Ctx, a: &Args) -> Result<String> {
    let (mut s, mut u, mut v, mut ac, mut t) = (
        a.opt_f64("s")?,
        a.opt_f64("u")?,
        a.opt_f64("v")?,
        a.opt_f64("a")?,
        a.opt_f64("t")?,
    );
    let known = [s, u, v, ac, t].iter().filter(|x| x.is_some()).count();
    if known < 3 {
        bail!("need at least 3 of s, u, v, a, t");
    }
    let mut out = heading("Kinematics (SUVAT) Solution") + "\nGIVEN:\n";
    for (n, x, unit) in [
        ("s", s, "m"),
        ("u", u, "m/s"),
        ("v", v, "m/s"),
        ("a", ac, "m/s²"),
        ("t", t, "s"),
    ] {
        if let Some(x) = x {
            out += &format!("  {n} = {} {unit}\n", fmt(x));
        }
    }
    // Repeatedly apply the four equations until nothing changes.
    for _ in 0..4 {
        if v.is_none()
            && let (Some(u), Some(a), Some(t)) = (u, ac, t)
        {
            v = Some(u + a * t);
        }
        if u.is_none()
            && let (Some(v), Some(a), Some(t)) = (v, ac, t)
        {
            u = Some(v - a * t);
        }
        if ac.is_none()
            && let (Some(u), Some(v), Some(t)) = (u, v, t)
            && t != 0.0
        {
            ac = Some((v - u) / t);
        }
        if t.is_none()
            && let (Some(u), Some(v), Some(a)) = (u, v, ac)
            && a != 0.0
        {
            t = Some((v - u) / a);
        }
        if s.is_none()
            && let (Some(u), Some(t), Some(a)) = (u, t, ac)
        {
            s = Some(u * t + 0.5 * a * t * t);
        }
        if u.is_none()
            && let (Some(s), Some(t), Some(a)) = (s, t, ac)
            && t != 0.0
        {
            u = Some((s - 0.5 * a * t * t) / t);
        }
        if v.is_none()
            && let (Some(u), Some(a), Some(s)) = (u, ac, s)
        {
            let v2 = u * u + 2.0 * a * s;
            v = Some(if v2 >= 0.0 { v2.sqrt() } else { -(-v2).sqrt() });
        }
        if s.is_none()
            && let (Some(u), Some(v), Some(a)) = (u, v, ac)
            && a != 0.0
        {
            s = Some((v * v - u * u) / (2.0 * a));
        }
        if t.is_none()
            && let (Some(u), Some(v), Some(s)) = (u, v, s)
            && u + v != 0.0
        {
            t = Some(2.0 * s / (u + v));
        }
        if s.is_none()
            && let (Some(u), Some(v), Some(t)) = (u, v, t)
        {
            s = Some(0.5 * (u + v) * t);
        }
        if ac.is_none()
            && let (Some(u), Some(v), Some(s)) = (u, v, s)
            && s != 0.0
        {
            ac = Some((v * v - u * u) / (2.0 * s));
        }
        if t.is_none()
            && let (Some(u), Some(a), Some(s)) = (u, ac, s)
            && a != 0.0
        {
            let d = u * u + 2.0 * a * s;
            if d >= 0.0 {
                t = Some((-u + d.sqrt()) / a);
            }
        }
    }
    let show = |x: Option<f64>, unit: &str| {
        x.map(|x| format!("{} {unit}", fmt(x)))
            .unwrap_or_else(|| "unknown".into())
    };
    out += &format!(
        "\nSOLVED:\n  s = {}\n  u = {}\n  v = {}\n  a = {}\n  t = {}\n\nEQUATIONS USED:\n  v = u + at\n  s = ut + ½at²\n  v² = u² + 2as\n  s = ½(u + v)t",
        show(s, "m"),
        show(u, "m/s"),
        show(v, "m/s"),
        show(ac, "m/s²"),
        show(t, "s")
    );
    Ok(out)
}

fn projectile(_: &Ctx, a: &Args) -> Result<String> {
    let speed = a.f64("speed")?;
    let ang = a.f64("angleDeg")?;
    if speed < 0.0 {
        bail!("speed must be non-negative");
    }
    if !(0.0..=90.0).contains(&ang) {
        bail!("angle must be between 0° and 90°");
    }
    let g = a.opt_f64("g")?.filter(|g| *g > 0.0).unwrap_or(G_EARTH);
    let th = ang.to_radians();
    let (vx, vy) = (speed * th.cos(), speed * th.sin());
    let tof = 2.0 * vy / g;
    Ok(format!(
        "{}\nGIVEN:\n  v₀ = {} m/s\n  θ  = {}°\n  g  = {} m/s²\n\nVELOCITY COMPONENTS:\n  vx = v₀·cos(θ) = {} m/s  (horizontal)\n  vy = v₀·sin(θ) = {} m/s  (vertical at launch)\n\n\
         RESULTS:\n  Horizontal range  R = v₀²·sin(2θ)/g = {} m\n  Maximum height    H = vy²/(2g)       = {} m\n  Time of flight    T = 2vy/g          = {} s\n  Time to apex        = vy/g            = {} s",
        heading("2D Projectile Motion"),
        fmt(speed),
        fmt(ang),
        fmt(g),
        fmt(vx),
        fmt(vy),
        fmt(vx * tof),
        fmt(vy * vy / (2.0 * g)),
        fmt(tof),
        fmt(vy / g)
    ))
}

fn forces(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let raw = a.str("values")?;
    let v = vals(&raw)?;
    Ok(match f.as_str() {
        "newton" | "newtons_second_law" => {
            check(&v, 2, "mass, acceleration")?;
            result(
                "Newton's Second Law",
                "F = ma",
                &format!("m = {} kg, a = {} m/s²", fmt(v[0]), fmt(v[1])),
                &format!("F = {} × {} = {} N", fmt(v[0]), fmt(v[1]), fmt(v[0] * v[1])),
            )
        }
        "gravity" | "gravitation" => {
            check(&v, 3, "M, m, r")?;
            result(
                "Newton's Law of Gravitation",
                "F = GMm/r²",
                &format!(
                    "M = {} kg, m = {} kg, r = {} m",
                    sci(v[0]),
                    sci(v[1]),
                    fmt(v[2])
                ),
                &format!("F = {} N", sci(G * v[0] * v[1] / (v[2] * v[2]))),
            )
        }
        "weight" => {
            check(&v, 1, "mass")?;
            let g = v.get(1).copied().unwrap_or(G_EARTH);
            result(
                "Weight",
                "W = mg",
                &format!("m = {} kg, g = {} m/s²", fmt(v[0]), fmt(g)),
                &format!("W = {} × {} = {} N", fmt(v[0]), fmt(g), fmt(v[0] * g)),
            )
        }
        "friction" => {
            check(&v, 2, "μ, N")?;
            result(
                "Friction Force",
                "f = μN",
                &format!("μ = {}, N = {} N", fmt(v[0]), fmt(v[1])),
                &format!("f = {} × {} = {} N", fmt(v[0]), fmt(v[1]), fmt(v[0] * v[1])),
            )
        }
        "centripetal" => {
            check(&v, 3, "mass, velocity, radius")?;
            result(
                "Centripetal Force",
                "F = mv²/r",
                &format!(
                    "m = {} kg, v = {} m/s, r = {} m",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!(
                    "F = {} N\nCentripetal acceleration a = v²/r = {} m/s²",
                    fmt(v[0] * v[1] * v[1] / v[2]),
                    fmt(v[1] * v[1] / v[2])
                ),
            )
        }
        "spring" | "hooke" => {
            check(&v, 2, "k, x")?;
            result(
                "Hooke's Law (Spring)",
                "F = -kx",
                &format!("k = {} N/m, x = {} m", fmt(v[0]), fmt(v[1])),
                &format!(
                    "F = {} N\nSpring PE = ½kx² = {} J",
                    fmt(-v[0] * v[1]),
                    fmt(0.5 * v[0] * v[1] * v[1])
                ),
            )
        }
        "work" => {
            check(&v, 2, "force, distance[, angle]")?;
            let ang = v.get(2).copied().unwrap_or(0.0);
            let w = v[0] * v[1] * ang.to_radians().cos();
            result(
                "Work",
                "W = Fd cos(θ)",
                &format!(
                    "F = {} N, d = {} m, θ = {}°",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(ang)
                ),
                &format!("W = {} J", fmt(w)),
            )
        }
        "kinetic_energy" | "ke" => {
            check(&v, 2, "mass, velocity")?;
            result(
                "Kinetic Energy",
                "KE = ½mv²",
                &format!("m = {} kg, v = {} m/s", fmt(v[0]), fmt(v[1])),
                &format!("KE = {} J", fmt(0.5 * v[0] * v[1] * v[1])),
            )
        }
        "potential_energy" | "pe" => {
            check(&v, 2, "mass, height")?;
            let g = v.get(2).copied().unwrap_or(G_EARTH);
            result(
                "Gravitational Potential Energy",
                "PE = mgh",
                &format!(
                    "m = {} kg, h = {} m, g = {} m/s²",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(g)
                ),
                &format!("PE = {} J", fmt(v[0] * g * v[1])),
            )
        }
        "momentum" => {
            check(&v, 2, "mass, velocity")?;
            result(
                "Momentum",
                "p = mv",
                &format!("m = {} kg, v = {} m/s", fmt(v[0]), fmt(v[1])),
                &format!("p = {} kg⋅m/s", fmt(v[0] * v[1])),
            )
        }
        "impulse" => {
            check(&v, 2, "force, time")?;
            result(
                "Impulse",
                "J = FΔt",
                &format!("F = {} N, Δt = {} s", fmt(v[0]), fmt(v[1])),
                &format!("J = {} N⋅s", fmt(v[0] * v[1])),
            )
        }
        "power" => {
            let kv = KeyValues::parse(&raw);
            if let (Some(force), Some(vel)) =
                (kv.any(&["F", "force"]), kv.any(&["v", "velocity", "speed"]))
            {
                result(
                    "Power",
                    "P = Fv",
                    &format!("F = {} N, v = {} m/s", fmt(force), fmt(vel)),
                    &format!("P = {} W", fmt(force * vel)),
                )
            } else {
                check(&v, 2, "work (J), time (s) — or F=…, v=…")?;
                result(
                    "Power",
                    "P = W/t",
                    &format!("W = {} J, t = {} s", fmt(v[0]), fmt(v[1])),
                    &format!("P = {} W", fmt(v[0] / v[1])),
                )
            }
        }
        _ => bail!(
            "unknown formula; use newton, gravity, weight, friction, centripetal, spring, work, kinetic_energy, potential_energy, momentum, impulse, power"
        ),
    })
}

fn waves(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let v = vals(&a.str("values")?)?;
    Ok(match f.as_str() {
        "wave_speed" => {
            check(&v, 2, "frequency (Hz), wavelength (m)")?;
            result(
                "Wave Speed",
                "v = fλ",
                &format!("f = {} Hz, λ = {} m", fmt(v[0]), fmt(v[1])),
                &format!(
                    "v = {} m/s\nPeriod T = 1/f = {} s",
                    fmt(v[0] * v[1]),
                    sci(1.0 / v[0])
                ),
            )
        }
        "photon_energy" => {
            check(&v, 1, "frequency (Hz) or wavelength (m)")?;
            let (freq, wl) = if v[0] > 1e6 {
                (v[0], C / v[0])
            } else {
                (C / v[0], v[0])
            };
            let e = H * freq;
            result(
                "Photon Energy",
                "E = hf = hc/λ",
                &format!("Input: {}", sci(v[0])),
                &format!(
                    "E = {} J = {} eV\nf = {} Hz\nλ = {} m",
                    sci(e),
                    fmt(e / E_CHARGE),
                    sci(freq),
                    sci(wl)
                ),
            )
        }
        "de_broglie" => {
            check(&v, 2, "mass (kg), velocity (m/s)")?;
            result(
                "de Broglie Wavelength",
                "λ = h/(mv)",
                &format!("m = {} kg, v = {} m/s", sci(v[0]), fmt(v[1])),
                &format!("λ = {} m", sci(H / (v[0] * v[1]))),
            )
        }
        "doppler" => {
            check(
                &v,
                4,
                "source frequency, wave speed, observer speed, source speed",
            )?;
            let approach = v[0] * (v[1] + v[2]) / (v[1] - v[3]);
            let recede = v[0] * (v[1] - v[2]) / (v[1] + v[3]);
            result(
                "Doppler Effect",
                "f' = f(v ± v_o)/(v ∓ v_s)",
                &format!(
                    "f₀ = {} Hz, v = {} m/s, v_o = {} m/s, v_s = {} m/s",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2]),
                    fmt(v[3])
                ),
                &format!(
                    "Approaching: f' = {} Hz\nReceding: f' = {} Hz",
                    fmt(approach),
                    fmt(recede)
                ),
            )
        }
        "snells_law" | "snell" => {
            check(&v, 3, "n1, n2, angle1 (degrees)")?;
            let s2 = v[0] * v[2].to_radians().sin() / v[1];
            let given = format!(
                "n₁ = {}, n₂ = {}, θ₁ = {}°",
                fmt(v[0]),
                fmt(v[1]),
                fmt(v[2])
            );
            if s2.abs() > 1.0 {
                result(
                    "Snell's Law — Total Internal Reflection",
                    "n₁sinθ₁ = n₂sinθ₂",
                    &given,
                    &format!(
                        "Total internal reflection occurs (sinθ₂ > 1)\nCritical angle = {}°",
                        fmt((v[1] / v[0]).asin().to_degrees())
                    ),
                )
            } else {
                result(
                    "Snell's Law",
                    "n₁sinθ₁ = n₂sinθ₂",
                    &given,
                    &format!("θ₂ = {}°", fmt(s2.asin().to_degrees())),
                )
            }
        }
        "thin_lens" | "lens" => {
            check(&v, 2, "focal length (m), object distance (m)")?;
            let di = 1.0 / (1.0 / v[0] - 1.0 / v[1]);
            let m = -di / v[1];
            let kind = format!(
                "{}, {}, {}",
                if di > 0.0 { "Real" } else { "Virtual" },
                if m.abs() > 1.0 { "Enlarged" } else { "Reduced" },
                if m > 0.0 { "Upright" } else { "Inverted" }
            );
            result(
                "Thin Lens Equation",
                "1/f = 1/dₒ + 1/dᵢ",
                &format!("f = {} m, dₒ = {} m", fmt(v[0]), fmt(v[1])),
                &format!(
                    "Image distance dᵢ = {} m\nMagnification M = {}\nImage: {kind}",
                    fmt(di),
                    fmt(m)
                ),
            )
        }
        _ => bail!(
            "unknown formula; use wave_speed, photon_energy, de_broglie, doppler, snells_law, thin_lens"
        ),
    })
}

fn electricity(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let raw = a.str("values")?;
    let v = vals(&raw)?;
    Ok(match f.as_str() {
        "ohm" | "ohms_law" => {
            let kv = KeyValues::parse(&raw);
            let (vv, i, r) = (
                kv.any(&["V", "voltage"]),
                kv.any(&["I", "current"]),
                kv.any(&["R", "resistance"]),
            );
            let answer = match (vv, i, r) {
                (Some(vv), Some(i), _) => {
                    format!("R = V/I = {} Ω\nP = VI = {} W", fmt(vv / i), fmt(vv * i))
                }
                (Some(vv), _, Some(r)) => format!(
                    "I = V/R = {} A\nP = V²/R = {} W",
                    fmt(vv / r),
                    fmt(vv * vv / r)
                ),
                (_, Some(i), Some(r)) => {
                    format!("V = IR = {} V\nP = I²R = {} W", fmt(i * r), fmt(i * i * r))
                }
                _ => {
                    check(&v, 2, "two of V=, I=, R=")?;
                    format!(
                        "If V={0}, I={1}: R = {2} Ω\nIf V={0}, R={1}: I = {2} A\nIf I={0}, R={1}: V = {3} V\n(Label the values, e.g. 'V=12, R=4', for a single answer.)",
                        fmt(v[0]),
                        fmt(v[1]),
                        fmt(v[0] / v[1]),
                        fmt(v[0] * v[1])
                    )
                }
            };
            result("Ohm's Law", "V = IR", raw.trim(), &answer)
        }
        "power" => {
            check(&v, 2, "current (A), voltage (V)")?;
            result(
                "Electrical Power",
                "P = IV",
                &format!("I = {} A, V = {} V", fmt(v[0]), fmt(v[1])),
                &format!("P = {} W", fmt(v[0] * v[1])),
            )
        }
        "resistors_series" => result(
            "Resistors in Series",
            "R_total = R₁ + R₂ + ...",
            &format!("Resistors: {} Ω", arr(&v)),
            &format!("R_total = {} Ω", fmt(v.iter().sum())),
        ),
        "resistors_parallel" => result(
            "Resistors in Parallel",
            "1/R_total = 1/R₁ + 1/R₂ + ...",
            &format!("Resistors: {} Ω", arr(&v)),
            &format!(
                "R_total = {} Ω",
                fmt(1.0 / v.iter().map(|r| 1.0 / r).sum::<f64>())
            ),
        ),
        "coulomb" => {
            check(&v, 3, "Q1 (C), Q2 (C), r (m)")?;
            let force = K_E * v[0] * v[1] / (v[2] * v[2]);
            result(
                "Coulomb's Law",
                "F = kQ₁Q₂/r²",
                &format!(
                    "Q₁ = {} C, Q₂ = {} C, r = {} m",
                    sci(v[0]),
                    sci(v[1]),
                    fmt(v[2])
                ),
                &format!(
                    "F = {} N ({})",
                    sci(force),
                    if force > 0.0 {
                        "repulsive"
                    } else {
                        "attractive"
                    }
                ),
            )
        }
        "electric_field" => {
            check(&v, 2, "charge (C), distance (m)")?;
            result(
                "Electric Field",
                "E = kQ/r²",
                &format!("Q = {} C, r = {} m", sci(v[0]), fmt(v[1])),
                &format!("E = {} N/C", sci(K_E * v[0] / (v[1] * v[1]))),
            )
        }
        "capacitance" => {
            check(&v, 2, "charge (C), voltage (V)")?;
            result(
                "Capacitance",
                "C = Q/V",
                &format!("Q = {} C, V = {} V", sci(v[0]), fmt(v[1])),
                &format!("C = {} F", sci(v[0] / v[1])),
            )
        }
        "capacitors_series" => result(
            "Capacitors in Series",
            "1/C_total = 1/C₁ + 1/C₂ + ...",
            &format!("Capacitors: {} F", arr(&v)),
            &format!(
                "C_total = {} F",
                sci(1.0 / v.iter().map(|c| 1.0 / c).sum::<f64>())
            ),
        ),
        "capacitors_parallel" => result(
            "Capacitors in Parallel",
            "C_total = C₁ + C₂ + ...",
            &format!("Capacitors: {} F", arr(&v)),
            &format!("C_total = {} F", sci(v.iter().sum())),
        ),
        "rc_circuit" => {
            check(&v, 2, "R (Ω), C (F)")?;
            let tau = v[0] * v[1];
            result(
                "RC Circuit Time Constant",
                "τ = RC",
                &format!("R = {} Ω, C = {} F", fmt(v[0]), sci(v[1])),
                &format!(
                    "τ = {} s\n63.2% charge at t=τ, 99.3% at t=5τ ({} s)",
                    sci(tau),
                    sci(5.0 * tau)
                ),
            )
        }
        "rl_circuit" => {
            check(&v, 2, "L (H), R (Ω)")?;
            result(
                "RL Circuit Time Constant",
                "τ = L/R",
                &format!("L = {} H, R = {} Ω", fmt(v[0]), fmt(v[1])),
                &format!("τ = {} s", sci(v[0] / v[1])),
            )
        }
        "energy_capacitor" => {
            check(&v, 2, "C (F), V (volts)")?;
            result(
                "Energy Stored in Capacitor",
                "U = ½CV²",
                &format!("C = {} F, V = {} V", sci(v[0]), fmt(v[1])),
                &format!("U = {} J", sci(0.5 * v[0] * v[1] * v[1])),
            )
        }
        _ => bail!(
            "unknown formula; use ohm, power, resistors_series, resistors_parallel, coulomb, electric_field, capacitance, capacitors_series, capacitors_parallel, rc_circuit, rl_circuit, energy_capacitor"
        ),
    })
}

fn thermo(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let raw = a.str("values")?;
    let v = vals(&raw)?;
    Ok(match f.as_str() {
        "ideal_gas" => {
            let kv = KeyValues::parse(&raw);
            let (p, vol, n, t) = (
                kv.any(&["P", "pressure"]),
                kv.any(&["V", "volume"]),
                kv.any(&["n", "moles"]),
                kv.any(&["T", "temperature"]),
            );
            let answer = match (p, vol, n, t) {
                (Some(p), Some(vol), _, Some(t)) if n.is_none() => {
                    format!("n = PV/(RT) = {} mol", fmt(p * vol / (R_GAS * t)))
                }
                (Some(p), Some(vol), Some(n), None) => {
                    format!("T = PV/(nR) = {} K", fmt(p * vol / (n * R_GAS)))
                }
                (Some(p), None, Some(n), Some(t)) => {
                    format!("V = nRT/P = {} m³", sci(n * R_GAS * t / p))
                }
                (None, Some(vol), Some(n), Some(t)) => {
                    format!("P = nRT/V = {} Pa", sci(n * R_GAS * t / vol))
                }
                _ => {
                    check(
                        &v,
                        3,
                        "P (Pa), V (m³), T (K) — or label three of P=, V=, n=, T=",
                    )?;
                    format!(
                        "n = PV/(RT) = {} mol  (values read as P, V, T)",
                        fmt(v[0] * v[1] / (R_GAS * v[2]))
                    )
                }
            };
            result(
                "Ideal Gas Law",
                "PV = nRT",
                &format!("{}; R = {R_GAS} J/(mol⋅K)", raw.trim()),
                &answer,
            )
        }
        "heat_transfer" | "specific_heat" => {
            check(&v, 3, "mass (kg), specific heat (J/kg⋅K), ΔT (K)")?;
            result(
                "Heat Transfer",
                "Q = mcΔT",
                &format!(
                    "m = {} kg, c = {} J/(kg⋅K), ΔT = {} K",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!("Q = {} J", fmt(v[0] * v[1] * v[2])),
            )
        }
        "thermal_expansion" => {
            check(&v, 3, "α (1/K), L₀ (m), ΔT (K)")?;
            let dl = v[0] * v[1] * v[2];
            result(
                "Linear Thermal Expansion",
                "ΔL = αL₀ΔT",
                &format!(
                    "α = {} /K, L₀ = {} m, ΔT = {} K",
                    sci(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!("ΔL = {} m\nNew length = {} m", sci(dl), fmt(v[1] + dl)),
            )
        }
        "carnot" => {
            check(&v, 2, "T_cold (K), T_hot (K)")?;
            let (tc, th) = (v[0].min(v[1]), v[0].max(v[1]));
            result(
                "Carnot Efficiency",
                "η = 1 - Tc/Th",
                &format!("T_cold = {} K, T_hot = {} K", fmt(tc), fmt(th)),
                &format!("η = {}%", fmt((1.0 - tc / th) * 100.0)),
            )
        }
        "stefan_boltzmann" => {
            check(&v, 3, "emissivity (0–1), area (m²), temperature (K)")?;
            result(
                "Stefan–Boltzmann Radiation",
                "P = σεAT⁴",
                &format!(
                    "ε = {}, A = {} m², T = {} K",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!("P = {} W", sci(SIGMA * v[0] * v[1] * v[2].powi(4))),
            )
        }
        "entropy" => {
            check(&v, 2, "heat (J), temperature (K)")?;
            result(
                "Entropy Change",
                "ΔS = Q/T",
                &format!("Q = {} J, T = {} K", fmt(v[0]), fmt(v[1])),
                &format!("ΔS = {} J/K", fmt(v[0] / v[1])),
            )
        }
        "latent_heat" => {
            check(&v, 2, "mass (kg), latent heat (J/kg)")?;
            result(
                "Latent Heat",
                "Q = mL",
                &format!("m = {} kg, L = {} J/kg", fmt(v[0]), fmt(v[1])),
                &format!("Q = {} J", fmt(v[0] * v[1])),
            )
        }
        _ => bail!(
            "unknown formula; use ideal_gas, heat_transfer, thermal_expansion, carnot, stefan_boltzmann, entropy, latent_heat"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn physics() {
        assert!(run(constants, json!({"query": "G"})).contains("6.674300e-11"));
        let k = run(kinematics, json!({"u": 0, "a": 9.8, "t": 2}));
        assert!(
            k.contains("s = 19.6 m") && k.contains("v = 19.6 m/s"),
            "{k}"
        );
        assert!(
            run(projectile, json!({"speed": 20, "angleDeg": 45, "g": 10}))
                .contains("R = v₀²·sin(2θ)/g = 40 m")
        );
        assert!(
            run(
                forces,
                json!({"formula": "kinetic_energy", "values": "m=2, v=3"})
            )
            .contains("KE = 9 J")
        );
        assert!(run(forces, json!({"formula": "power", "values": "100, 4"})).contains("P = 25 W"));
        assert!(
            run(
                electricity,
                json!({"formula": "ohm", "values": "V=12, R=4"})
            )
            .contains("I = V/R = 3 A")
        );
        assert!(
            run(
                electricity,
                json!({"formula": "resistors_parallel", "values": "10, 10"})
            )
            .contains("R_total = 5 Ω")
        );
        assert!(
            run(
                thermo,
                json!({"formula": "ideal_gas", "values": "P=101325, V=0.0224, n=1"})
            )
            .contains("T = PV/(nR) = 272.9")
        );
        assert!(
            run(thermo, json!({"formula": "carnot", "values": "300, 600"})).contains("η = 50%")
        );
        assert!(
            run(waves, json!({"formula": "thin_lens", "values": "0.1, 0.3"}))
                .contains("dᵢ = 0.15 m")
        );
    }
}
