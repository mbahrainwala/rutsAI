//! Aerospace & fluid dynamics: oblique/normal shocks, Prandtl-Meyer, rockets, flight performance,
//! aerodynamic heating, turbomachinery, Bernoulli, Reynolds, Mach, isentropic flow, lift/drag,
//! pipe flow, continuity, ISA atmosphere (AerospaceTool + FluidDynamicsTool).

use std::f64::consts::PI;

use anyhow::{Result, bail};

use super::util::{heading, nums_min as check, vals};
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, opt, req, sci as sci_d};

const G0: f64 = 9.806_65;
const GAMMA: f64 = 1.4;
const CP_AIR: f64 = 1004.5;
const SIGMA: f64 = 5.670_374_419e-8;
const PR_AIR: f64 = 0.72;
const R_AIR: f64 = 287.058;
const RHO_SL: f64 = 1.225;
const P_SL: f64 = 101_325.0;
const T_SL: f64 = 288.15;
const MU_SL: f64 = 1.789e-5;

fn fmt(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "∞".into() } else { "-∞".into() };
    }
    fmt_sig(x, 10)
}
fn sci(x: f64) -> String {
    sci_d(x, 4)
}

fn gamma(a: &Args) -> Result<f64> {
    let g = a.opt_f64("gamma")?.unwrap_or(GAMMA);
    if g <= 1.0 {
        bail!("γ must be > 1");
    }
    Ok(g)
}

// ── Compressible-flow helpers ───────────────────────────────────────────────

fn theta_from_beta(m1: f64, beta: f64, g: f64) -> f64 {
    let num = m1 * m1 * beta.sin().powi(2) - 1.0;
    let den = m1 * m1 * (g + (2.0 * beta).cos()) + 2.0;
    if den == 0.0 || num <= 0.0 {
        return 0.0;
    }
    (2.0 / beta.tan() * num / den).atan()
}

/// Golden-section search for the β that maximises θ.
fn beta_at_max_theta(m1: f64, g: f64) -> f64 {
    let (mut lo, mut hi) = ((1.0 / m1).asin(), PI / 2.0);
    let r = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..200 {
        let a = hi - r * (hi - lo);
        let b = lo + r * (hi - lo);
        if theta_from_beta(m1, a, g) < theta_from_beta(m1, b, g) {
            lo = a;
        } else {
            hi = b;
        }
    }
    (lo + hi) / 2.0
}

fn weak_beta(m1: f64, theta: f64, g: f64) -> f64 {
    let (mut lo, mut hi) = ((1.0 / m1).asin(), beta_at_max_theta(m1, g));
    for _ in 0..100 {
        let mid = (lo + hi) / 2.0;
        if theta_from_beta(m1, mid, g) < theta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

fn prandtl_meyer(m: f64, g: f64) -> f64 {
    if m < 1.0 {
        return 0.0;
    }
    let (a, b) = (g - 1.0, g + 1.0);
    (b / a).sqrt() * ((a / b * (m * m - 1.0)).sqrt()).atan() - (m * m - 1.0).sqrt().atan()
}

fn mach_from_pm(nu: f64, g: f64) -> f64 {
    let (mut lo, mut hi) = (1.0, 1000.0);
    for _ in 0..200 {
        let mid = (lo + hi) / 2.0;
        if prandtl_meyer(mid, g) < nu {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

/// Normal-shock ratios for upstream normal Mach `mn1`: (Mn2, P2/P1, ρ2/ρ1, T2/T1, P02/P01).
fn normal_shock_ratios(mn1: f64, g: f64) -> (f64, f64, f64, f64, f64) {
    let (a, b) = (g - 1.0, g + 1.0);
    let m2 = mn1 * mn1;
    let mn2 = ((a * m2 + 2.0) / (2.0 * g * m2 - a)).sqrt();
    let p = (2.0 * g * m2 - a) / b;
    let rho = b * m2 / (a * m2 + 2.0);
    let p0 = (b * m2 / (a * m2 + 2.0)).powf(g / a) * (b / (2.0 * g * m2 - a)).powf(1.0 / a);
    (mn2, p, rho, p / rho, p0)
}

fn area_ratio(m: f64, g: f64) -> f64 {
    if m == 0.0 {
        return f64::INFINITY;
    }
    (1.0 / m)
        * ((2.0 / (g + 1.0)) * (1.0 + (g - 1.0) / 2.0 * m * m)).powf((g + 1.0) / (2.0 * (g - 1.0)))
}

/// US Standard Atmosphere 1976 to 86 km: (T K, P Pa) at geometric altitude h (m).
pub fn isa(h: f64) -> (f64, f64) {
    const LAYERS: [(f64, f64, f64); 8] = [
        (0.0, 288.15, -0.0065),
        (11_000.0, 216.65, 0.0),
        (20_000.0, 216.65, 0.001),
        (32_000.0, 228.65, 0.0028),
        (47_000.0, 270.65, 0.0),
        (51_000.0, 270.65, -0.0028),
        (71_000.0, 214.65, -0.002),
        (84_852.0, 186.946, 0.0),
    ];
    const GMR: f64 = 0.034_163_195; // g0·M/R* in K/m
    let hp = 6_356_766.0 * h / (6_356_766.0 + h); // geopotential altitude
    let mut p = P_SL;
    for i in 0..7 {
        let (hb, tb, l) = LAYERS[i];
        let top = LAYERS[i + 1].0;
        let dh = hp.min(top) - hb;
        let p_next = if l == 0.0 {
            p * (-GMR * dh / tb).exp()
        } else {
            p * (tb / (tb + l * dh)).powf(GMR / l)
        };
        if hp <= top || i == 6 {
            return (tb + l * dh, p_next);
        }
        p = p_next;
    }
    unreachable!()
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "aero_oblique_shock",
            group: "aerospace",
            description: "Oblique shock (weak, attached solution) for supersonic flow over a wedge/ramp: give M1 and the deflection angle θ OR the shock angle β; \
                          returns the other angle, M2, pressure/temperature/density ratios and stagnation-pressure loss.",
            keywords: "oblique shock wedge ramp deflection angle shock angle theta beta mach supersonic inlet",
            params: vec![
                req("M1", Ty::Num, "upstream Mach (> 1)"),
                opt(
                    "deflectionAngleDeg",
                    Ty::Num,
                    "flow deflection θ in degrees",
                ),
                opt("shockAngleDeg", Ty::Num, "shock angle β in degrees"),
                opt("P1", Ty::Num, "upstream static pressure Pa"),
                opt("T1", Ty::Num, "upstream static temperature K"),
                opt("gamma", Ty::Num, "ratio of specific heats (default 1.4)"),
            ],
            access: Access::Pure,
            run: oblique_shock,
        },
        Tool {
            name: "aero_prandtl_meyer",
            group: "aerospace",
            description: "Prandtl-Meyer expansion around a convex corner: from M1 ≥ 1 and turning angle, gives M2, ν(M), Mach angles and isentropic ratios.",
            keywords: "prandtl meyer expansion fan corner supersonic turning angle mach",
            params: vec![
                req("M1", Ty::Num, "upstream Mach (≥ 1)"),
                req("turningAngleDeg", Ty::Num, "expansion angle in degrees"),
                opt("gamma", Ty::Num, "ratio of specific heats (default 1.4)"),
            ],
            access: Access::Pure,
            run: pm_expansion,
        },
        Tool {
            name: "aero_rocket_propulsion",
            group: "aerospace",
            description: "Rockets: tsiolkovsky (Isp s, m0, mf → Δv), tsiolkovsky_mass (Isp, Δv m/s, m0 → propellant), thrust (ṁ, Ve, Ae, Pe, Pa), isp (F, ṁ), \
                          exit_velocity (γ, R J/kg·K, Tc, Pc, Pe), mass_flow (F, Isp), expansion_ratio (Me[, γ]).",
            keywords: "rocket tsiolkovsky delta-v specific impulse isp thrust nozzle exhaust velocity propellant mass ratio",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "tsiolkovsky",
                    "tsiolkovsky_mass",
                    "thrust",
                    "isp",
                    "exit_velocity",
                    "mass_flow",
                    "expansion_ratio",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed (SI)",
                ),
            ],
            access: Access::Pure,
            run: rocket,
        },
        Tool {
            name: "aero_flight_performance",
            group: "aerospace",
            description: "Aircraft performance: breguet_range (V m/s, Isp s, L/D, m0, mf), breguet_endurance (Isp, L/D, m0, mf), stall_speed (W N, ρ, S m², CLmax), \
                          rate_of_climb (T N, D N, V m/s, W N), turn_bank (V, bank°), turn_load (V, n).",
            keywords: "aircraft flight performance breguet range endurance stall speed rate of climb turn radius bank angle load factor",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "breguet_range",
                    "breguet_endurance",
                    "stall_speed",
                    "rate_of_climb",
                    "turn_bank",
                    "turn_load",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed (SI)",
                ),
            ],
            access: Access::Pure,
            run: flight,
        },
        Tool {
            name: "aero_heating",
            group: "aerospace",
            description: "Aerodynamic / re-entry heating: stagnation and recovery temperatures, stagnation-point heat flux (Chapman, needs noseRadius) and radiation-equilibrium wall temperature.",
            keywords: "aerodynamic heating reentry stagnation temperature heat flux nose radius hypersonic thermal protection",
            params: vec![
                req("mach", Ty::Num, "flight Mach"),
                req("velocity", Ty::Num, "flight speed m/s"),
                req("staticTemp", Ty::Num, "freestream temperature K"),
                req("density", Ty::Num, "freestream density kg/m³"),
                opt("noseRadius", Ty::Num, "nose radius m"),
                opt("wallTemp", Ty::Num, "wall temperature K (default 300)"),
                opt("emissivity", Ty::Num, "surface emissivity (default 0.85)"),
                opt("gamma", Ty::Num, "ratio of specific heats (default 1.4)"),
            ],
            access: Access::Pure,
            run: heating,
        },
        Tool {
            name: "aero_turbomachinery",
            group: "aerospace",
            description: "Turbomachinery (air, γ 1.4): compressor (T01 K, P01 Pa, PR, η[, ṁ]), turbine (T03, P03, PR = Pin/Pout, η[, ṁ]), euler (U, Cw1, Cw2, Ca m/s).",
            keywords: "compressor turbine stage pressure ratio isentropic efficiency euler velocity triangle blade jet engine",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "compressor",
                    "turbine",
                    "euler",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed",
                ),
            ],
            access: Access::Pure,
            run: turbo,
        },
        Tool {
            name: "fluid_bernoulli",
            group: "fluids",
            description: "Bernoulli equation (steady incompressible flow): state 1 (p1, v1, h1) and either p2 or v2 at state 2 → the other, plus dynamic/stagnation pressure.",
            keywords: "bernoulli pressure velocity height streamline venturi pitot dynamic pressure stagnation",
            params: vec![
                req("density", Ty::Num, "kg/m³ (air 1.225, water 1000)"),
                req("p1", Ty::Num, "pressure at 1 (Pa)"),
                req("v1", Ty::Num, "velocity at 1 (m/s)"),
                opt("h1", Ty::Num, "height at 1 (m, default 0)"),
                opt("p2", Ty::Num, "pressure at 2 (Pa)"),
                opt("v2", Ty::Num, "velocity at 2 (m/s)"),
                opt("h2", Ty::Num, "height at 2 (m, default h1)"),
            ],
            access: Access::Pure,
            run: bernoulli,
        },
        Tool {
            name: "fluid_reynolds",
            group: "fluids",
            description: "Reynolds number and flow regime (pipe and flat plate), Blasius boundary-layer thickness and skin friction. Viscosity defaults to air at sea level.",
            keywords: "reynolds number laminar turbulent flow regime viscosity boundary layer skin friction",
            params: vec![
                req("velocity", Ty::Num, "m/s"),
                req("length", Ty::Num, "characteristic length m"),
                opt("density", Ty::Num, "kg/m³ (with dynamicViscosity)"),
                opt("dynamicViscosity", Ty::Num, "Pa·s"),
                opt("kinematicViscosity", Ty::Num, "m²/s (water 1.004e-6)"),
            ],
            access: Access::Pure,
            run: reynolds,
        },
        Tool {
            name: "fluid_mach",
            group: "fluids",
            description: "Mach number from speed and temperature (default ISA sea level), regime, stagnation and sonic conditions.",
            keywords: "mach number speed of sound subsonic supersonic hypersonic transonic stagnation temperature pressure",
            params: vec![
                req("velocity", Ty::Num, "m/s"),
                opt("temperature", Ty::Num, "static K (default 288.15)"),
                opt("pressure", Ty::Num, "static Pa (default 101325)"),
                opt("gamma", Ty::Num, "default 1.4"),
            ],
            access: Access::Pure,
            run: mach,
        },
        Tool {
            name: "fluid_isentropic",
            group: "fluids",
            description: "Isentropic nozzle relations: static T, P, ρ, A/A*, velocity and mass-flow parameter from Mach and stagnation conditions.",
            keywords: "isentropic flow nozzle area ratio throat de laval stagnation static mach",
            params: vec![
                req("M", Ty::Num, "local Mach"),
                req("T0", Ty::Num, "stagnation temperature K"),
                req("P0", Ty::Num, "stagnation pressure Pa"),
                opt("rho0", Ty::Num, "stagnation density kg/m³"),
                opt("gamma", Ty::Num, "default 1.4"),
            ],
            access: Access::Pure,
            run: isentropic,
        },
        Tool {
            name: "fluid_normal_shock",
            group: "fluids",
            description: "Normal shock (Rankine–Hugoniot): from M1 > 1 gives M2, pressure/temperature/density ratios and stagnation-pressure loss.",
            keywords: "normal shock rankine hugoniot supersonic mach pressure ratio",
            params: vec![
                req("M1", Ty::Num, "upstream Mach (> 1)"),
                opt("P1", Ty::Num, "upstream static pressure Pa"),
                opt("T1", Ty::Num, "upstream static temperature K"),
                opt("gamma", Ty::Num, "default 1.4"),
            ],
            access: Access::Pure,
            run: normal_shock,
        },
        Tool {
            name: "fluid_aerodynamics",
            group: "fluids",
            description: "Lift and drag from CL/CD: L = ½ρv²S·CL, D = ½ρv²S·CD, L/D, and load factor if mass is given.",
            keywords: "lift drag coefficient wing area airfoil aerodynamics glide ratio load factor",
            params: vec![
                req("velocity", Ty::Num, "m/s"),
                req("density", Ty::Num, "kg/m³"),
                req("area", Ty::Num, "reference area m²"),
                req("CL", Ty::Num, "lift coefficient"),
                req("CD", Ty::Num, "drag coefficient"),
                opt("mass", Ty::Num, "aircraft mass kg"),
            ],
            access: Access::Pure,
            run: aerodynamics,
        },
        Tool {
            name: "fluid_pipe_flow",
            group: "fluids",
            description: "Pipe flow (Darcy-Weisbach with Colebrook friction factor): head loss and pressure drop from diameter, length, velocity or flow rate, roughness, minor losses.",
            keywords: "pipe flow pressure drop head loss darcy weisbach friction factor colebrook roughness flow rate duct",
            params: vec![
                req("diameter", Ty::Num, "inner diameter m"),
                req("length", Ty::Num, "m"),
                opt("velocity", Ty::Num, "m/s (or give volumeFlowRate)"),
                opt("volumeFlowRate", Ty::Num, "m³/s"),
                req("density", Ty::Num, "kg/m³"),
                opt(
                    "kinematicViscosity",
                    Ty::Num,
                    "m²/s (default air; water 1.004e-6)",
                ),
                opt("roughness", Ty::Num, "absolute roughness m (steel 4.6e-5)"),
                opt("minorLossK", Ty::Num, "sum of minor loss coefficients"),
            ],
            access: Access::Pure,
            run: pipe,
        },
        Tool {
            name: "fluid_continuity",
            group: "fluids",
            description: "Continuity (A1v1 = A2v2, or ρ1A1v1 = ρ2A2v2): give section 1 and either A2 or v2 to solve the other.",
            keywords: "continuity equation mass flow area velocity nozzle conservation",
            params: vec![
                req("A1", Ty::Num, "m²"),
                req("v1", Ty::Num, "m/s"),
                opt("rho1", Ty::Num, "kg/m³ (compressible)"),
                opt("A2", Ty::Num, "m²"),
                opt("v2", Ty::Num, "m/s"),
                opt("rho2", Ty::Num, "kg/m³"),
            ],
            access: Access::Pure,
            run: continuity,
        },
        Tool {
            name: "fluid_isa_atmosphere",
            group: "fluids",
            description: "International Standard Atmosphere (US 1976, 0–86 km): temperature, pressure, density, speed of sound, viscosity at an altitude.",
            keywords: "standard atmosphere isa altitude air density pressure temperature cruise speed of sound",
            params: vec![
                req("altitude", Ty::Num, "geometric altitude m"),
                opt("isaOffset", Ty::Num, "ISA temperature deviation K"),
            ],
            access: Access::Pure,
            run: isa_tool,
        },
    ]
}

fn oblique_shock(_: &Ctx, a: &Args) -> Result<String> {
    let m1 = a.f64("M1")?;
    if m1 <= 1.0 {
        bail!("M1 must be > 1 (got {})", fmt(m1));
    }
    let g = gamma(a)?;
    let mu = (1.0 / m1).asin().to_degrees();
    let (theta, beta) = match (
        a.opt_f64("deflectionAngleDeg")?,
        a.opt_f64("shockAngleDeg")?,
    ) {
        (_, Some(b)) => {
            if b <= mu || b > 90.0 {
                bail!(
                    "shock angle β = {}° must be between the Mach angle {}° and 90°",
                    fmt(b),
                    fmt(mu)
                );
            }
            (theta_from_beta(m1, b.to_radians(), g).to_degrees(), b)
        }
        (Some(t), None) => {
            if t <= 0.0 {
                bail!("deflection angle must be positive");
            }
            let tmax = theta_from_beta(m1, beta_at_max_theta(m1, g), g).to_degrees();
            if t >= tmax {
                bail!(
                    "θ = {t:.2}° exceeds the maximum attached-shock deflection {tmax:.2}° for M1 = {m1:.2}: the shock detaches (bow shock)"
                );
            }
            (t, weak_beta(m1, t.to_radians(), g).to_degrees())
        }
        _ => bail!("give deflectionAngleDeg (θ) or shockAngleDeg (β)"),
    };
    let mn1 = m1 * beta.to_radians().sin();
    let (mn2, p, rho, t, p0) = normal_shock_ratios(mn1, g);
    let m2 = mn2 / (beta - theta).to_radians().sin();
    let mut s = heading("Oblique Shock Wave");
    s += &format!(
        "GEOMETRY:\n  M₁ = {}\n  μ  = {}°  (Mach angle)\n  θ  = {}°  (deflection)\n  β  = {}°  (shock angle)\n  γ  = {}\n  Mn₁ = M₁·sin β = {}\n\nDOWNSTREAM:\n  M₂      = {}{}\n  Mn₂     = {}\n  P₂/P₁   = {}",
        fmt(m1),
        fmt(mu),
        fmt(theta),
        fmt(beta),
        fmt(g),
        fmt(mn1),
        fmt(m2),
        if m2 < 1.0 { "  (subsonic)" } else { "" },
        fmt(mn2),
        fmt(p)
    );
    if let Some(p1) = a.opt_f64("P1")? {
        s += &format!("  → P₂ = {} Pa", fmt(p1 * p));
    }
    s += &format!("\n  T₂/T₁   = {}", fmt(t));
    if let Some(t1) = a.opt_f64("T1")? {
        s += &format!("  → T₂ = {} K", fmt(t1 * t));
    }
    s += &format!(
        "\n  ρ₂/ρ₁   = {}\n  P₀₂/P₀₁ = {}  ({}% stagnation pressure lost)\n\nθ-β-M: tan θ = 2cot β·(M₁²sin²β−1)/(M₁²(γ+cos2β)+2)",
        fmt(rho),
        fmt(p0),
        fmt((1.0 - p0) * 100.0)
    );
    Ok(s)
}

fn pm_expansion(_: &Ctx, a: &Args) -> Result<String> {
    let m1 = a.f64("M1")?;
    let turn = a.f64("turningAngleDeg")?;
    if m1 < 1.0 {
        bail!("M1 must be ≥ 1");
    }
    if turn <= 0.0 {
        bail!("turning angle must be positive");
    }
    let g = gamma(a)?;
    let nu_max = PI / 2.0 * (((g + 1.0) / (g - 1.0)).sqrt() - 1.0);
    let nu1 = prandtl_meyer(m1, g);
    let nu2 = nu1 + turn.to_radians();
    if nu2 >= nu_max {
        bail!(
            "turning {turn:.2}° gives ν₂ = {:.2}°, beyond ν_max = {:.2}° — the flow would expand to vacuum",
            nu2.to_degrees(),
            nu_max.to_degrees()
        );
    }
    let m2 = mach_from_pm(nu2, g);
    let (f1, f2) = (
        1.0 + (g - 1.0) / 2.0 * m1 * m1,
        1.0 + (g - 1.0) / 2.0 * m2 * m2,
    );
    Ok(format!(
        "{}GIVEN: M₁ = {}, Δν = {}°, γ = {}\n\n  ν(M₁) = {}°\n  ν(M₂) = {}°\n  ν_max = {}°\n\nDOWNSTREAM:\n  M₂ = {}\n  μ₁ = {}°, μ₂ = {}°\n\nISENTROPIC RATIOS:\n  T₂/T₁ = {}\n  P₂/P₁ = {}\n  ρ₂/ρ₁ = {}\n\nStagnation pressure is preserved (no entropy rise).",
        heading("Prandtl-Meyer Expansion"),
        fmt(m1),
        fmt(turn),
        fmt(g),
        fmt(nu1.to_degrees()),
        fmt(nu2.to_degrees()),
        fmt(nu_max.to_degrees()),
        fmt(m2),
        fmt((1.0 / m1).asin().to_degrees()),
        fmt((1.0 / m2).asin().to_degrees()),
        fmt(f1 / f2),
        fmt((f1 / f2).powf(g / (g - 1.0))),
        fmt((f1 / f2).powf(1.0 / (g - 1.0)))
    ))
}

fn rocket(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let v = vals(&a.str("values")?)?;
    Ok(match f.as_str() {
        "tsiolkovsky" => {
            check(&v, 3, "Isp (s), m0 (kg), mf (kg)")?;
            let (isp, m0, mf) = (v[0], v[1], v[2]);
            if mf >= m0 || mf <= 0.0 {
                bail!("need 0 < mf < m0");
            }
            let ve = isp * G0;
            let dv = ve * (m0 / mf).ln();
            format!(
                "{}Formula: Δv = Isp·g₀·ln(m₀/mf)\n\n  Isp = {} s, m₀ = {} kg, mf = {} kg\n  Ve = {} m/s, mass ratio = {}, propellant fraction = {}%\n\nRESULT:\n  Δv = {} m/s = {} km/s\n\nReference Δv: LEO ≈ 9.4 km/s, GTO ≈ 12 km/s, TLI ≈ 12.5–13 km/s",
                heading("Tsiolkovsky Rocket Equation"),
                fmt(isp),
                fmt(m0),
                fmt(mf),
                fmt(ve),
                fmt(m0 / mf),
                fmt((m0 - mf) / m0 * 100.0),
                fmt(dv),
                fmt(dv / 1000.0)
            )
        }
        "tsiolkovsky_mass" => {
            check(&v, 3, "Isp (s), Δv (m/s), m0 (kg)")?;
            let (isp, dv, m0) = (v[0], v[1], v[2]);
            let mf = m0 / (dv / (isp * G0)).exp();
            format!(
                "{}Formula: mf = m₀·exp(−Δv/(Isp·g₀))\n\n  Isp = {} s, Δv = {} m/s, m₀ = {} kg\n\nRESULT:\n  mf (final mass) = {} kg\n  propellant = {} kg ({}%)\n  mass ratio = {}",
                heading("Propellant Required"),
                fmt(isp),
                fmt(dv),
                fmt(m0),
                fmt(mf),
                fmt(m0 - mf),
                fmt((m0 - mf) / m0 * 100.0),
                fmt(m0 / mf)
            )
        }
        "thrust" => {
            check(&v, 5, "ṁ (kg/s), Ve (m/s), Ae (m²), Pe (Pa), Pa (Pa)")?;
            let (md, ve, ae, pe, pa) = (v[0], v[1], v[2], v[3], v[4]);
            let (fm, fp) = (md * ve, (pe - pa) * ae);
            format!(
                "{}Formula: F = ṁ·Ve + (Pe−Pa)·Ae\n\n  Momentum thrust = {} N\n  Pressure thrust = {} N\n  Total thrust    = {} N ({} kN)\n  Isp = F/(ṁ·g₀)  = {} s",
                heading("Rocket Thrust"),
                fmt(fm),
                fmt(fp),
                fmt(fm + fp),
                fmt((fm + fp) / 1000.0),
                fmt((fm + fp) / (md * G0))
            )
        }
        "isp" => {
            check(&v, 2, "thrust (N), ṁ (kg/s)")?;
            let isp = v[0] / (v[1] * G0);
            format!(
                "{}Formula: Isp = F/(ṁ·g₀)\n\n  Isp = {} s\n  Ve  = {} m/s\n\nReference: solid 250–300 s, RP-1/LOX 310–360 s, CH₄/LOX 330–380 s, H₂/LOX ~450 s, ion 1,000–10,000 s",
                heading("Specific Impulse"),
                fmt(isp),
                fmt(isp * G0)
            )
        }
        "exit_velocity" => {
            check(&v, 5, "γ, R (J/kg·K), Tc (K), Pc (Pa), Pe (Pa)")?;
            let (g, r, tc, pc, pe) = (v[0], v[1], v[2], v[3], v[4]);
            if pe >= pc {
                bail!("exit pressure must be below chamber pressure");
            }
            let x = (pe / pc).powf((g - 1.0) / g);
            let ve = (2.0 * g / (g - 1.0) * r * tc * (1.0 - x)).sqrt();
            let me = ((1.0 / x - 1.0) * 2.0 / (g - 1.0)).sqrt();
            format!(
                "{}Formula: Ve = √(2γ/(γ−1)·R·Tc·(1−(Pe/Pc)^((γ−1)/γ)))\n\n  Ve = {} m/s\n  Me = {}\n  Te = {} K\n  Isp ≈ {} s (pressure-matched)\n  Ae/At = {}",
                heading("Nozzle Exit Velocity"),
                fmt(ve),
                fmt(me),
                fmt(tc * x),
                fmt(ve / G0),
                fmt(area_ratio(me, g))
            )
        }
        "mass_flow" => {
            check(&v, 2, "thrust (N), Isp (s)")?;
            format!(
                "{}Formula: ṁ = F/(Isp·g₀)\n\n  ṁ = {} kg/s",
                heading("Propellant Mass Flow"),
                fmt(v[0] / (v[1] * G0))
            )
        }
        "expansion_ratio" => {
            check(&v, 1, "exit Mach[, γ]")?;
            let g = v.get(1).copied().unwrap_or(GAMMA);
            if v[0] < 1.0 {
                bail!("exit Mach must be ≥ 1");
            }
            format!(
                "{}  Me = {}, γ = {}\n  Ae/At = {}",
                heading("Nozzle Expansion Ratio"),
                fmt(v[0]),
                fmt(g),
                fmt(area_ratio(v[0], g))
            )
        }
        _ => bail!(
            "unknown formula; use tsiolkovsky, tsiolkovsky_mass, thrust, isp, exit_velocity, mass_flow, expansion_ratio"
        ),
    })
}

fn turn_result(v: f64, phi: f64, n: f64) -> String {
    let k = (n * n - 1.0).sqrt();
    let (omega, r) = (G0 * k / v, v * v / (G0 * k));
    format!(
        "{}  V = {} m/s ({} km/h)\n  Bank angle φ  = {}°\n  Load factor n = {} g\n\nRESULT:\n  Turn rate   = {} °/s\n  Turn radius = {} m\n  Time for 360° = {} s",
        heading("Level Turn"),
        fmt(v),
        fmt(v * 3.6),
        fmt(phi),
        fmt(n),
        fmt(omega.to_degrees()),
        fmt(r),
        fmt(2.0 * PI / omega)
    )
}

fn flight(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let v = vals(&a.str("values")?)?;
    Ok(match f.as_str() {
        "breguet_range" => {
            check(&v, 5, "V (m/s), Isp (s), L/D, m0, mf")?;
            if v[4] >= v[3] {
                bail!("final mass must be below initial mass");
            }
            let r = v[0] * v[1] * v[2] * (v[3] / v[4]).ln();
            format!(
                "{}Formula: R = V·Isp·(L/D)·ln(m₀/mf)\n\n  R = {} km = {} NM",
                heading("Breguet Range (jet)"),
                fmt(r / 1000.0),
                fmt(r / 1852.0)
            )
        }
        "breguet_endurance" => {
            check(&v, 4, "Isp (s), L/D, m0, mf")?;
            if v[3] >= v[2] {
                bail!("final mass must be below initial mass");
            }
            let e = v[0] * v[1] * (v[2] / v[3]).ln();
            format!(
                "{}Formula: E = Isp·(L/D)·ln(m₀/mf)\n\n  E = {} s = {} hours",
                heading("Breguet Endurance"),
                fmt(e),
                fmt(e / 3600.0)
            )
        }
        "stall_speed" => {
            check(&v, 4, "W (N), ρ, S (m²), CLmax")?;
            let vs = (2.0 * v[0] / (v[1] * v[2] * v[3])).sqrt();
            format!(
                "{}Formula: Vs = √(2W/(ρ·S·CLmax))\n\n  Vs = {} m/s = {} km/h = {} kt",
                heading("Stall Speed"),
                fmt(vs),
                fmt(vs * 3.6),
                fmt(vs / 0.514_444)
            )
        }
        "rate_of_climb" => {
            check(&v, 4, "T (N), D (N), V (m/s), W (N)")?;
            let ex = v[0] - v[1];
            let roc = ex * v[2] / v[3];
            format!(
                "{}Formula: ROC = (T−D)·V/W\n\n  Excess thrust = {} N, excess power = {} kW\n  ROC = {} m/s = {} ft/min\n  Climb angle = {}°{}",
                heading("Rate of Climb"),
                fmt(ex),
                fmt(ex * v[2] / 1000.0),
                fmt(roc),
                fmt(roc * 196.85),
                fmt((ex / v[3]).clamp(-1.0, 1.0).asin().to_degrees()),
                if roc < 0.0 {
                    "\n  (negative: descending)"
                } else {
                    ""
                }
            )
        }
        "turn_bank" => {
            check(&v, 2, "V (m/s), bank angle (°)")?;
            if !(0.0..90.0).contains(&v[1]) || v[1] == 0.0 {
                bail!("bank angle must be in (0°, 90°)");
            }
            turn_result(v[0], v[1], 1.0 / v[1].to_radians().cos())
        }
        "turn_load" => {
            check(&v, 2, "V (m/s), load factor n")?;
            if v[1] <= 1.0 {
                bail!("load factor must be > 1 for a turn");
            }
            turn_result(v[0], (1.0 / v[1]).acos().to_degrees(), v[1])
        }
        _ => bail!(
            "unknown formula; use breguet_range, breguet_endurance, stall_speed, rate_of_climb, turn_bank, turn_load"
        ),
    })
}

fn heating(_: &Ctx, a: &Args) -> Result<String> {
    let (m, vel, t, rho) = (
        a.f64("mach")?,
        a.f64("velocity")?,
        a.f64("staticTemp")?,
        a.f64("density")?,
    );
    if m < 0.0 {
        bail!("Mach must be non-negative");
    }
    let g = gamma(a)?;
    let tw = a.opt_f64("wallTemp")?.unwrap_or(300.0);
    let eps = a.opt_f64("emissivity")?.unwrap_or(0.85);
    let k = (g - 1.0) / 2.0 * m * m;
    let t0 = t * (1.0 + k);
    let (rl, rt) = (PR_AIR.sqrt(), PR_AIR.cbrt());
    let mut s = heading("Aerodynamic Heating")
        + &format!(
            "FREESTREAM: M = {}, V = {} m/s, T = {} K, ρ = {} kg/m³\n\nTEMPERATURES:\n  T₀ (stagnation)       = {} K\n  Tr laminar  (r={})  = {} K\n  Tr turbulent (r={}) = {} K\n  Tw (wall, assumed)    = {} K\n",
            fmt(m),
            fmt(vel),
            fmt(t),
            fmt(rho),
            fmt(t0),
            fmt_sig(rl, 3),
            fmt(t * (1.0 + rl * k)),
            fmt_sig(rt, 3),
            fmt(t * (1.0 + rt * k)),
            fmt(tw)
        );
    if let Some(rn) = a.opt_f64("noseRadius")? {
        if rn <= 0.0 {
            bail!("noseRadius must be positive");
        }
        let hf = (1.0 - tw / t0).max(0.0);
        let q = 1.83e-4 * (rho / rn).sqrt() * vel.powi(3) * hf;
        let tr = (q / (eps * SIGMA)).powf(0.25);
        s += &format!(
            "\nSTAGNATION-POINT HEAT FLUX (Chapman):\n  q = 1.83e-4·√(ρ/rN)·V³·(1−Tw/T₀) = {} W/m² ({} MW/m²)\n\nRADIATION EQUILIBRIUM (ε = {}):\n  Tw_rad = (q/εσ)^¼ = {} K ({} °C)\n",
            sci(q),
            fmt(q / 1e6),
            fmt(eps),
            fmt(tr),
            fmt(tr - 273.15)
        );
    }
    s += "\nChapman's correlation is empirical (±30%); use Fay-Riddell or CFD for design.";
    Ok(s)
}

fn turbo(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let v = vals(&a.str("values")?)?;
    let g = GAMMA;
    let e = (g - 1.0) / g;
    Ok(match f.as_str() {
        "compressor" | "turbine" => {
            check(&v, 4, "T0 (K), P0 (Pa), PR (> 1), η (0–1)[, ṁ]")?;
            let (t_in, p_in, pr, eta) = (v[0], v[1], v[2], v[3]);
            if pr <= 1.0 {
                bail!("pressure ratio must be > 1");
            }
            if eta <= 0.0 || eta > 1.0 {
                bail!("efficiency must be in (0, 1]");
            }
            let (title, t_ideal, t_out, p_out) = if f == "compressor" {
                let ts = t_in * pr.powf(e);
                ("Compressor Stage", ts, t_in + (ts - t_in) / eta, p_in * pr)
            } else {
                let ts = t_in / pr.powf(e);
                ("Turbine Stage", ts, t_in - eta * (t_in - ts), p_in / pr)
            };
            let w = CP_AIR * (t_out - t_in).abs();
            let mut s = format!(
                "{}  T_in = {} K, P_in = {} Pa, PR = {}, η = {}%\n\nRESULT:\n  T_out ideal  = {} K\n  T_out actual = {} K\n  P_out        = {} Pa\n  ΔT₀ = {} K\n  Specific work = {} kJ/kg",
                heading(title),
                fmt(t_in),
                fmt(p_in),
                fmt(pr),
                fmt(eta * 100.0),
                fmt(t_ideal),
                fmt(t_out),
                fmt(p_out),
                fmt((t_out - t_in).abs()),
                fmt(w / 1000.0)
            );
            if let Some(md) = v.get(4) {
                s += &format!(
                    "\n  Power = {} MW (ṁ = {} kg/s)",
                    fmt(md * w / 1e6),
                    fmt(*md)
                );
            }
            s
        }
        "euler" => {
            check(&v, 4, "U, Cw1, Cw2, Ca (m/s)")?;
            let (u, c1, c2, ca) = (v[0], v[1], v[2], v[3]);
            if u <= 0.0 || ca <= 0.0 {
                bail!("U and Ca must be positive");
            }
            let w = u * (c2 - c1);
            let deg = |y: f64| fmt(y.atan2(ca).to_degrees());
            format!(
                "{}Formula: W = U·(Cw₂ − Cw₁)  [{}]\n\n  W = {} kJ/kg\n  Stage loading ψ = {}\n  Flow coefficient φ = {}\n\nANGLES (from axial):\n  α₁ = {}°, α₂ = {}°\n  β₁ = {}°, β₂ = {}°",
                heading("Euler Turbomachinery Equation"),
                if w >= 0.0 {
                    "compressor: work in"
                } else {
                    "turbine: work out"
                },
                fmt(w / 1000.0),
                fmt((c2 - c1) / u),
                fmt(ca / u),
                deg(c1),
                deg(c2),
                deg(u - c1),
                deg(u - c2)
            )
        }
        _ => bail!("unknown formula; use compressor, turbine, euler"),
    })
}

fn bernoulli(_: &Ctx, a: &Args) -> Result<String> {
    let (rho, p1, v1) = (a.f64("density")?, a.f64("p1")?, a.f64("v1")?);
    let h1 = a.opt_f64("h1")?.unwrap_or(0.0);
    let h2 = a.opt_f64("h2")?.unwrap_or(h1);
    let k = p1 + 0.5 * rho * v1 * v1 + rho * G0 * h1;
    let q1 = 0.5 * rho * v1 * v1;
    let mut s = heading("Bernoulli's Equation")
        + &format!(
            "Formula: P + ½ρv² + ρgh = const\n\nSTATE 1:\n  P₁ = {} Pa, v₁ = {} m/s, h₁ = {} m\n  q₁ = {} Pa (dynamic), P₀ = {} Pa (stagnation)\n\nSTATE 2 (h₂ = {} m):\n",
            fmt(p1),
            fmt(v1),
            fmt(h1),
            fmt(q1),
            fmt(p1 + q1),
            fmt(h2)
        );
    match (a.opt_f64("p2")?, a.opt_f64("v2")?) {
        (None, Some(v2)) => {
            let p2 = k - 0.5 * rho * v2 * v2 - rho * G0 * h2;
            s += &format!(
                "  v₂ = {} m/s (given)\n  P₂ = {} Pa (solved)\n  ΔP = P₁ − P₂ = {} Pa",
                fmt(v2),
                fmt(p2),
                fmt(p1 - p2)
            );
        }
        (Some(p2), None) => {
            let v2sq = 2.0 * (k - p2 - rho * G0 * h2) / rho;
            if v2sq < 0.0 {
                bail!("P₂ is too high: v₂² would be negative");
            }
            s += &format!(
                "  P₂ = {} Pa (given)\n  v₂ = {} m/s (solved)\n  ΔP = {} Pa",
                fmt(p2),
                fmt(v2sq.sqrt()),
                fmt(p1 - p2)
            );
        }
        (Some(p2), Some(v2)) => {
            let lhs = p2 + 0.5 * rho * v2 * v2 + rho * G0 * h2;
            s += &format!(
                "  Check: state 2 total = {} Pa vs state 1 = {} Pa (difference {} Pa)",
                fmt(lhs),
                fmt(k),
                fmt((lhs - k).abs())
            );
        }
        (None, None) => bail!("give p2 or v2 to solve for the other"),
    }
    Ok(s)
}

fn reynolds(_: &Ctx, a: &Args) -> Result<String> {
    let (v, l) = (a.f64("velocity")?, a.f64("length")?);
    let nu = match (a.opt_f64("density")?, a.opt_f64("dynamicViscosity")?) {
        (Some(rho), Some(mu)) => mu / rho,
        _ => a.opt_f64("kinematicViscosity")?.unwrap_or(MU_SL / RHO_SL),
    };
    let re = v * l / nu;
    let pipe = if re < 2300.0 {
        "LAMINAR (Re < 2300)"
    } else if re < 4000.0 {
        "TRANSITIONAL (2300–4000)"
    } else {
        "TURBULENT (Re > 4000)"
    };
    let ext = if re < 5e5 {
        "laminar boundary layer (Re < 5×10⁵)"
    } else {
        "turbulent boundary layer (Re > 5×10⁵)"
    };
    Ok(format!(
        "{}Formula: Re = vL/ν\n\n  v = {} m/s, L = {} m, ν = {} m²/s\n\n  Re = {}\n\n  Pipe flow:   {pipe}\n  Flat plate:  {ext}\n\nBOUNDARY LAYER (flat plate):\n  δ (laminar, Blasius) = 5L/√Re = {} mm\n  Cf laminar   = 1.328/√Re = {}\n  Cf turbulent ≈ 0.074/Re^0.2 = {}",
        heading("Reynolds Number"),
        fmt(v),
        fmt(l),
        sci(nu),
        fmt_sig(re, 6),
        fmt(5.0 * l / re.sqrt() * 1000.0),
        sci(1.328 / re.sqrt()),
        sci(0.074 / re.powf(0.2))
    ))
}

fn mach(_: &Ctx, a: &Args) -> Result<String> {
    let v = a.f64("velocity")?;
    let t = a.opt_f64("temperature")?.unwrap_or(T_SL);
    let p = a.opt_f64("pressure")?.unwrap_or(P_SL);
    let g = gamma(a)?;
    let snd = (g * R_AIR * t).sqrt();
    let m = v / snd;
    let regime = match m {
        m if m < 0.3 => "Incompressible (M < 0.3)",
        m if m < 0.8 => "Subsonic (0.3–0.8)",
        m if m < 1.2 => "Transonic (0.8–1.2)",
        m if m < 5.0 => "Supersonic (1.2–5)",
        _ => "Hypersonic (M ≥ 5)",
    };
    let f = 1.0 + (g - 1.0) / 2.0 * m * m;
    let (t0, p0) = (t * f, p * f.powf(g / (g - 1.0)));
    Ok(format!(
        "{}GIVEN: v = {} m/s, T = {} K, P = {} Pa, γ = {}\n\nRESULT:\n  a = √(γRT) = {} m/s\n  M = {}\n  Regime: {regime}\n\nSTAGNATION:\n  T₀ = {} K\n  P₀ = {} Pa\n  ρ₀ = {} kg/m³\n  q = ½γPM² = {} Pa\n\nSONIC (M = 1):\n  T* = {} K\n  P* = {} Pa\n  a* = {} m/s",
        heading("Mach Number"),
        fmt(v),
        fmt(t),
        fmt(p),
        fmt(g),
        fmt(snd),
        fmt(m),
        fmt(t0),
        fmt(p0),
        fmt(p0 / (R_AIR * t0)),
        fmt(0.5 * g * p * m * m),
        fmt(t0 * 2.0 / (g + 1.0)),
        fmt(p0 * (2.0 / (g + 1.0)).powf(g / (g - 1.0))),
        fmt((g * R_AIR * t0 * 2.0 / (g + 1.0)).sqrt())
    ))
}

fn isentropic(_: &Ctx, a: &Args) -> Result<String> {
    let (m, t0, p0) = (a.f64("M")?, a.f64("T0")?, a.f64("P0")?);
    if m < 0.0 {
        bail!("Mach must be non-negative");
    }
    let g = gamma(a)?;
    let rho0 = a.opt_f64("rho0")?.unwrap_or(p0 / (R_AIR * t0));
    let f = 1.0 + (g - 1.0) / 2.0 * m * m;
    let (t, p, rho) = (
        t0 / f,
        p0 / f.powf(g / (g - 1.0)),
        rho0 / f.powf(1.0 / (g - 1.0)),
    );
    let snd = (g * R_AIR * t).sqrt();
    let mfp = m * (g / R_AIR).sqrt() * f.powf(-(g + 1.0) / (2.0 * (g - 1.0)));
    Ok(format!(
        "{}GIVEN: M = {}, T₀ = {} K, P₀ = {} Pa, ρ₀ = {} kg/m³, γ = {}\n\nSTATIC:\n  T = {} K (T/T₀ = {})\n  P = {} Pa (P/P₀ = {})\n  ρ = {} kg/m³ (ρ/ρ₀ = {})\n\nFLOW:\n  a = {} m/s\n  v = {} m/s\n  A/A* = {}\n  ṁ√T₀/(A·P₀) = {}",
        heading("Isentropic Flow"),
        fmt(m),
        fmt(t0),
        fmt(p0),
        fmt(rho0),
        fmt(g),
        fmt(t),
        fmt(t / t0),
        fmt(p),
        fmt(p / p0),
        fmt(rho),
        fmt(rho / rho0),
        fmt(snd),
        fmt(m * snd),
        fmt(area_ratio(m, g)),
        sci(mfp)
    ))
}

fn normal_shock(_: &Ctx, a: &Args) -> Result<String> {
    let m1 = a.f64("M1")?;
    if m1 <= 1.0 {
        bail!("normal shocks need M1 > 1 (got {})", fmt(m1));
    }
    let g = gamma(a)?;
    let (m2, p, rho, t, p0) = normal_shock_ratios(m1, g);
    let mut s = heading("Normal Shock")
        + &format!(
            "UPSTREAM: M₁ = {}, γ = {}\n\nDOWNSTREAM:\n  M₂ = {} (subsonic)\n  P₂/P₁ = {}",
            fmt(m1),
            fmt(g),
            fmt(m2),
            fmt(p)
        );
    if let Some(p1) = a.opt_f64("P1")? {
        s += &format!("  → P₂ = {} Pa", fmt(p1 * p));
    }
    s += &format!("\n  T₂/T₁ = {}", fmt(t));
    if let Some(t1) = a.opt_f64("T1")? {
        s += &format!("  → T₂ = {} K", fmt(t1 * t));
    }
    s += &format!(
        "\n  ρ₂/ρ₁ = {}\n\nSTAGNATION:\n  P₀₂/P₀₁ = {} ({}% lost)\n  ΔS/R = {}\n  T₀ is unchanged across the shock.",
        fmt(rho),
        fmt(p0),
        fmt((1.0 - p0) * 100.0),
        fmt(-p0.ln())
    );
    Ok(s)
}

fn aerodynamics(_: &Ctx, a: &Args) -> Result<String> {
    let (v, rho, s_ref, cl, cd) = (
        a.f64("velocity")?,
        a.f64("density")?,
        a.f64("area")?,
        a.f64("CL")?,
        a.f64("CD")?,
    );
    let q = 0.5 * rho * v * v;
    let (l, d) = (q * s_ref * cl, q * s_ref * cd);
    let mut s = heading("Lift & Drag")
        + &format!(
            "  q = ½ρv² = {} Pa\n  L = q·S·CL = {} N ({} kN)\n  D = q·S·CD = {} N ({} kN)\n  L/D = {} (glide ratio {}:1)",
            fmt(q),
            fmt(l),
            fmt(l / 1000.0),
            fmt(d),
            fmt(d / 1000.0),
            fmt(cl / cd),
            fmt(cl / cd)
        );
    if let Some(m) = a.opt_f64("mass")? {
        let w = m * G0;
        s += &format!(
            "\n\nWEIGHT {} N:\n  n = L/W = {} ({})\n  Thrust for level flight ≥ {} N",
            fmt(w),
            fmt(l / w),
            if l >= w {
                "lift ≥ weight"
            } else {
                "insufficient lift"
            },
            fmt(d)
        );
    }
    Ok(s)
}

/// Darcy friction factor: laminar 64/Re, else Colebrook–White solved iteratively.
pub fn friction_factor(re: f64, rel_rough: f64) -> (f64, &'static str) {
    if re < 2300.0 {
        return (64.0 / re, "laminar: f = 64/Re");
    }
    // Swamee–Jain start, then fixed-point iteration on 1/√f.
    let mut f = 0.25 / (rel_rough / 3.7 + 5.74 / re.powf(0.9)).log10().powi(2);
    for _ in 0..50 {
        let x = -2.0 * (rel_rough / 3.7 + 2.51 / (re * f.sqrt())).log10();
        let nf = 1.0 / (x * x);
        if (nf - f).abs() < 1e-12 {
            f = nf;
            break;
        }
        f = nf;
    }
    (
        f,
        if re < 4000.0 {
            "Colebrook–White (transitional range: uncertain)"
        } else {
            "Colebrook–White"
        },
    )
}

fn pipe(_: &Ctx, a: &Args) -> Result<String> {
    let (d, len, rho) = (a.f64("diameter")?, a.f64("length")?, a.f64("density")?);
    let nu = a.opt_f64("kinematicViscosity")?.unwrap_or(MU_SL / RHO_SL);
    let eps = a.opt_f64("roughness")?.unwrap_or(0.0);
    let k = a.opt_f64("minorLossK")?.unwrap_or(0.0);
    let area = PI * d * d / 4.0;
    let v = match (a.opt_f64("velocity")?, a.opt_f64("volumeFlowRate")?) {
        (Some(v), _) => v,
        (None, Some(q)) => q / area,
        _ => bail!("give velocity or volumeFlowRate"),
    };
    let re = v * d / nu;
    let (f, method) = friction_factor(re, eps / d);
    let hv = v * v / (2.0 * G0);
    let (hmaj, hmin) = (f * len / d * hv, k * hv);
    let mut s = heading("Pipe Flow (Darcy-Weisbach)")
        + &format!(
            "  D = {} mm, L = {} m, ρ = {} kg/m³, ν = {} m²/s, ε/D = {}\n\nFLOW:\n  v = {} m/s, Q = {} m³/s ({} L/s)\n  Re = {}\n\n  f = {} ({method})\n\nLOSSES:\n  Major: hf = {} m → ΔP = {} Pa\n",
            fmt(d * 1000.0),
            fmt(len),
            fmt(rho),
            sci(nu),
            sci(eps / d),
            fmt(v),
            sci(v * area),
            fmt(v * area * 1000.0),
            fmt_sig(re, 6),
            fmt_sig(f, 6),
            fmt(hmaj),
            fmt(rho * G0 * hmaj)
        );
    if k > 0.0 {
        s += &format!(
            "  Minor: hm = {} m → ΔP = {} Pa\n",
            fmt(hmin),
            fmt(rho * G0 * hmin)
        );
    }
    s += &format!(
        "  Total: {} m → ΔP = {} Pa ({} kPa)",
        fmt(hmaj + hmin),
        fmt(rho * G0 * (hmaj + hmin)),
        fmt(rho * G0 * (hmaj + hmin) / 1000.0)
    );
    Ok(s)
}

fn continuity(_: &Ctx, a: &Args) -> Result<String> {
    let (a1, v1) = (a.f64("A1")?, a.f64("v1")?);
    let rho1 = a.opt_f64("rho1")?;
    let r1 = rho1.unwrap_or(1.0);
    let r2 = a.opt_f64("rho2")?.unwrap_or(r1);
    let md = r1 * a1 * v1;
    let mut s = heading("Continuity Equation")
        + if rho1.is_some() {
            "Formula: ρ₁A₁v₁ = ρ₂A₂v₂\n\n"
        } else {
            "Formula: A₁v₁ = A₂v₂ (incompressible)\n\n"
        }
        + &format!(
            "SECTION 1: A₁ = {} m², v₁ = {} m/s, Q₁ = {} m³/s",
            fmt(a1),
            fmt(v1),
            fmt(a1 * v1)
        );
    if rho1.is_some() {
        s += &format!(", ṁ = {} kg/s", fmt(md));
    }
    s += "\n\nSECTION 2:\n";
    match (a.opt_f64("A2")?, a.opt_f64("v2")?) {
        (None, Some(v2)) => {
            let a2 = md / (r2 * v2);
            s += &format!(
                "  v₂ = {} m/s (given)\n  A₂ = {} m² (solved), equivalent diameter {} mm\n  A₂/A₁ = {}",
                fmt(v2),
                fmt(a2),
                fmt((4.0 * a2 / PI).sqrt() * 1000.0),
                fmt(a2 / a1)
            );
        }
        (Some(a2), None) => {
            let v2 = md / (r2 * a2);
            s += &format!(
                "  A₂ = {} m² (given)\n  v₂ = {} m/s (solved)\n  v₂/v₁ = {}",
                fmt(a2),
                fmt(v2),
                fmt(v2 / v1)
            );
        }
        (Some(a2), Some(v2)) => {
            let m2 = r2 * a2 * v2;
            s += &format!(
                "  ṁ₂ = {} vs ṁ₁ = {} (imbalance {}%)",
                fmt(m2),
                fmt(md),
                fmt((md - m2).abs() / md * 100.0)
            );
        }
        (None, None) => bail!("give A2 or v2 to solve for the other"),
    }
    Ok(s)
}

fn isa_tool(_: &Ctx, a: &Args) -> Result<String> {
    let h = a.f64("altitude")?;
    if !(-500.0..=86_000.0).contains(&h) {
        bail!("altitude must be between -500 and 86000 m");
    }
    let dt = a.opt_f64("isaOffset")?.unwrap_or(0.0);
    let (t_std, p) = isa(h);
    let t = t_std + dt;
    let rho = p / (R_AIR * t);
    let mu = 1.458e-6 * t.powf(1.5) / (t + 110.4);
    let mut title = format!("ISA Atmosphere at {} km", fmt(h / 1000.0));
    if dt != 0.0 {
        title += &format!(" (ISA{}{})", if dt > 0.0 { "+" } else { "" }, fmt(dt));
    }
    Ok(format!(
        "{}  Altitude       = {} m ({} ft)\n  Temperature    = {} K ({} °C)\n  Pressure       = {} Pa ({} hPa)\n  Density        = {} kg/m³ (σ = {})\n  Speed of sound = {} m/s\n  Dyn. viscosity = {} Pa·s\n  Kin. viscosity = {} m²/s\n\n  P/P_SL = {}",
        heading(&title),
        fmt(h),
        fmt_sig(h / 0.3048, 6),
        fmt_sig(t, 6),
        fmt_sig(t - 273.15, 5),
        fmt_sig(p, 6),
        fmt_sig(p / 100.0, 6),
        fmt_sig(rho, 6),
        fmt_sig(rho / RHO_SL, 5),
        fmt_sig((GAMMA * R_AIR * t).sqrt(), 6),
        sci(mu),
        sci(mu / rho),
        fmt_sig(p / P_SL, 5)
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
    fn compressible() {
        // NACA 1135: M=2, θ=10° → β≈39.31°, M2≈1.64
        let o = run(oblique_shock, json!({"M1": 2, "deflectionAngleDeg": 10}));
        assert!(
            o.contains("β  = 39.31") && o.contains("M₂      = 1.64"),
            "{o}"
        );
        let n = run(normal_shock, json!({"M1": 2}));
        assert!(
            n.contains("M₂ = 0.5773") && n.contains("P₂/P₁ = 4.5"),
            "{n}"
        );
        assert!(
            run(pm_expansion, json!({"M1": 1, "turningAngleDeg": 26.38})).contains("M₂ = 2.00")
        );
        assert!(
            run(rocket, json!({"formula": "expansion_ratio", "values": "2"}))
                .contains("Ae/At = 1.6875")
        );
    }

    #[test]
    fn atmosphere_and_pipes() {
        let (t, p) = isa(11_000.0);
        assert!(
            (t - 216.77).abs() < 0.2 && (p - 22_700.0).abs() < 150.0,
            "{t} {p}"
        );
        let (t, p) = isa(50_000.0);
        assert!(
            (t - 270.65).abs() < 0.5 && (p - 79.8).abs() < 1.5,
            "{t} {p}"
        );
        let (t, _) = isa(80_000.0);
        assert!((t - 198.6).abs() < 1.0, "{t}");
        // Moody: Re=1e5, ε/D=0.001 → f≈0.0222
        let (f, _) = friction_factor(1e5, 0.001);
        assert!((f - 0.0222).abs() < 0.0005, "{f}");
        assert!(
            run(flight, json!({"formula": "turn_bank", "values": "100, 60"}))
                .contains("Load factor n = 2")
        );
    }
}
