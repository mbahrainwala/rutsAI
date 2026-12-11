//! Chemistry: periodic table (all 118 elements), molar mass, solutions/pH, gas laws,
//! equilibrium and kinetics (ChemistryTool).

use anyhow::{Result, anyhow, bail};

use super::util::{formula_result as result, nums_min as check, vals};
use crate::tools::{Access, Args, Ctx, Tool, Ty, args::KeyValues, fmt_sig, req, sci as sci_d};

const R_GAS: f64 = 8.314_462_618;
const R_ATM: f64 = 0.082_057;
const FARADAY: f64 = 96_485.332_12;
const N_A: f64 = 6.022_140_76e23;

fn fmt(x: f64) -> String {
    fmt_sig(x, 10)
}
fn sci(x: f64) -> String {
    sci_d(x, 4)
}

/// symbol, name, standard atomic weight, group (0 = f-block), category code.
/// Categories: N nonmetal, G noble gas, A alkali metal, E alkaline earth metal, M metalloid,
/// H halogen, T transition metal, P post-transition metal, L lanthanide, C actinide.
const ELEMENTS: &[(&str, &str, f64, u8, char)] = &[
    ("H", "Hydrogen", 1.008, 1, 'N'),
    ("He", "Helium", 4.0026, 18, 'G'),
    ("Li", "Lithium", 6.94, 1, 'A'),
    ("Be", "Beryllium", 9.0122, 2, 'E'),
    ("B", "Boron", 10.81, 13, 'M'),
    ("C", "Carbon", 12.011, 14, 'N'),
    ("N", "Nitrogen", 14.007, 15, 'N'),
    ("O", "Oxygen", 15.999, 16, 'N'),
    ("F", "Fluorine", 18.998, 17, 'H'),
    ("Ne", "Neon", 20.180, 18, 'G'),
    ("Na", "Sodium", 22.990, 1, 'A'),
    ("Mg", "Magnesium", 24.305, 2, 'E'),
    ("Al", "Aluminium", 26.982, 13, 'P'),
    ("Si", "Silicon", 28.085, 14, 'M'),
    ("P", "Phosphorus", 30.974, 15, 'N'),
    ("S", "Sulfur", 32.06, 16, 'N'),
    ("Cl", "Chlorine", 35.45, 17, 'H'),
    ("Ar", "Argon", 39.948, 18, 'G'),
    ("K", "Potassium", 39.098, 1, 'A'),
    ("Ca", "Calcium", 40.078, 2, 'E'),
    ("Sc", "Scandium", 44.956, 3, 'T'),
    ("Ti", "Titanium", 47.867, 4, 'T'),
    ("V", "Vanadium", 50.942, 5, 'T'),
    ("Cr", "Chromium", 51.996, 6, 'T'),
    ("Mn", "Manganese", 54.938, 7, 'T'),
    ("Fe", "Iron", 55.845, 8, 'T'),
    ("Co", "Cobalt", 58.933, 9, 'T'),
    ("Ni", "Nickel", 58.693, 10, 'T'),
    ("Cu", "Copper", 63.546, 11, 'T'),
    ("Zn", "Zinc", 65.38, 12, 'T'),
    ("Ga", "Gallium", 69.723, 13, 'P'),
    ("Ge", "Germanium", 72.630, 14, 'M'),
    ("As", "Arsenic", 74.922, 15, 'M'),
    ("Se", "Selenium", 78.971, 16, 'N'),
    ("Br", "Bromine", 79.904, 17, 'H'),
    ("Kr", "Krypton", 83.798, 18, 'G'),
    ("Rb", "Rubidium", 85.468, 1, 'A'),
    ("Sr", "Strontium", 87.62, 2, 'E'),
    ("Y", "Yttrium", 88.906, 3, 'T'),
    ("Zr", "Zirconium", 91.224, 4, 'T'),
    ("Nb", "Niobium", 92.906, 5, 'T'),
    ("Mo", "Molybdenum", 95.95, 6, 'T'),
    ("Tc", "Technetium", 98.0, 7, 'T'),
    ("Ru", "Ruthenium", 101.07, 8, 'T'),
    ("Rh", "Rhodium", 102.91, 9, 'T'),
    ("Pd", "Palladium", 106.42, 10, 'T'),
    ("Ag", "Silver", 107.87, 11, 'T'),
    ("Cd", "Cadmium", 112.41, 12, 'T'),
    ("In", "Indium", 114.82, 13, 'P'),
    ("Sn", "Tin", 118.71, 14, 'P'),
    ("Sb", "Antimony", 121.76, 15, 'M'),
    ("Te", "Tellurium", 127.60, 16, 'M'),
    ("I", "Iodine", 126.90, 17, 'H'),
    ("Xe", "Xenon", 131.29, 18, 'G'),
    ("Cs", "Caesium", 132.91, 1, 'A'),
    ("Ba", "Barium", 137.33, 2, 'E'),
    ("La", "Lanthanum", 138.91, 3, 'L'),
    ("Ce", "Cerium", 140.12, 0, 'L'),
    ("Pr", "Praseodymium", 140.91, 0, 'L'),
    ("Nd", "Neodymium", 144.24, 0, 'L'),
    ("Pm", "Promethium", 145.0, 0, 'L'),
    ("Sm", "Samarium", 150.36, 0, 'L'),
    ("Eu", "Europium", 151.96, 0, 'L'),
    ("Gd", "Gadolinium", 157.25, 0, 'L'),
    ("Tb", "Terbium", 158.93, 0, 'L'),
    ("Dy", "Dysprosium", 162.50, 0, 'L'),
    ("Ho", "Holmium", 164.93, 0, 'L'),
    ("Er", "Erbium", 167.26, 0, 'L'),
    ("Tm", "Thulium", 168.93, 0, 'L'),
    ("Yb", "Ytterbium", 173.05, 0, 'L'),
    ("Lu", "Lutetium", 174.97, 0, 'L'),
    ("Hf", "Hafnium", 178.49, 4, 'T'),
    ("Ta", "Tantalum", 180.95, 5, 'T'),
    ("W", "Tungsten", 183.84, 6, 'T'),
    ("Re", "Rhenium", 186.21, 7, 'T'),
    ("Os", "Osmium", 190.23, 8, 'T'),
    ("Ir", "Iridium", 192.22, 9, 'T'),
    ("Pt", "Platinum", 195.08, 10, 'T'),
    ("Au", "Gold", 196.97, 11, 'T'),
    ("Hg", "Mercury", 200.59, 12, 'T'),
    ("Tl", "Thallium", 204.38, 13, 'P'),
    ("Pb", "Lead", 207.2, 14, 'P'),
    ("Bi", "Bismuth", 208.98, 15, 'P'),
    ("Po", "Polonium", 209.0, 16, 'P'),
    ("At", "Astatine", 210.0, 17, 'H'),
    ("Rn", "Radon", 222.0, 18, 'G'),
    ("Fr", "Francium", 223.0, 1, 'A'),
    ("Ra", "Radium", 226.0, 2, 'E'),
    ("Ac", "Actinium", 227.0, 3, 'C'),
    ("Th", "Thorium", 232.04, 0, 'C'),
    ("Pa", "Protactinium", 231.04, 0, 'C'),
    ("U", "Uranium", 238.03, 0, 'C'),
    ("Np", "Neptunium", 237.0, 0, 'C'),
    ("Pu", "Plutonium", 244.0, 0, 'C'),
    ("Am", "Americium", 243.0, 0, 'C'),
    ("Cm", "Curium", 247.0, 0, 'C'),
    ("Bk", "Berkelium", 247.0, 0, 'C'),
    ("Cf", "Californium", 251.0, 0, 'C'),
    ("Es", "Einsteinium", 252.0, 0, 'C'),
    ("Fm", "Fermium", 257.0, 0, 'C'),
    ("Md", "Mendelevium", 258.0, 0, 'C'),
    ("No", "Nobelium", 259.0, 0, 'C'),
    ("Lr", "Lawrencium", 266.0, 0, 'C'),
    ("Rf", "Rutherfordium", 267.0, 4, 'T'),
    ("Db", "Dubnium", 268.0, 5, 'T'),
    ("Sg", "Seaborgium", 269.0, 6, 'T'),
    ("Bh", "Bohrium", 270.0, 7, 'T'),
    ("Hs", "Hassium", 277.0, 8, 'T'),
    ("Mt", "Meitnerium", 278.0, 9, 'T'),
    ("Ds", "Darmstadtium", 281.0, 10, 'T'),
    ("Rg", "Roentgenium", 282.0, 11, 'T'),
    ("Cn", "Copernicium", 285.0, 12, 'T'),
    ("Nh", "Nihonium", 286.0, 13, 'P'),
    ("Fl", "Flerovium", 289.0, 14, 'P'),
    ("Mc", "Moscovium", 290.0, 15, 'P'),
    ("Lv", "Livermorium", 293.0, 16, 'P'),
    ("Ts", "Tennessine", 294.0, 17, 'H'),
    ("Og", "Oganesson", 294.0, 18, 'G'),
];

pub struct Element {
    pub number: usize,
    pub symbol: &'static str,
    pub name: &'static str,
    pub mass: f64,
    pub group: u8,
    pub period: u8,
    pub category: &'static str,
}

fn period_of(z: usize) -> u8 {
    match z {
        1..=2 => 1,
        3..=10 => 2,
        11..=18 => 3,
        19..=36 => 4,
        37..=54 => 5,
        55..=86 => 6,
        _ => 7,
    }
}

fn category(c: char) -> &'static str {
    match c {
        'N' => "Nonmetal",
        'G' => "Noble gas",
        'A' => "Alkali metal",
        'E' => "Alkaline earth metal",
        'M' => "Metalloid",
        'H' => "Halogen",
        'T' => "Transition metal",
        'P' => "Post-transition metal",
        'L' => "Lanthanide",
        _ => "Actinide",
    }
}

fn element_at(i: usize) -> Element {
    let (symbol, name, mass, group, cat) = ELEMENTS[i];
    Element {
        number: i + 1,
        symbol,
        name,
        mass,
        group,
        period: period_of(i + 1),
        category: category(cat),
    }
}

/// By symbol (case-sensitive first, so "Co" ≠ "CO"), name, or atomic number.
pub fn element(q: &str) -> Option<Element> {
    let q = q.trim();
    if let Ok(z) = q.parse::<usize>() {
        return (1..=ELEMENTS.len()).contains(&z).then(|| element_at(z - 1));
    }
    let lq = q.to_lowercase();
    let lq = match lq.as_str() {
        "aluminum" => "aluminium".to_string(),
        "cesium" => "caesium".to_string(),
        "sulphur" => "sulfur".to_string(),
        _ => lq,
    };
    ELEMENTS
        .iter()
        .position(|e| e.0 == q)
        .or_else(|| {
            ELEMENTS
                .iter()
                .position(|e| e.0.eq_ignore_ascii_case(&lq) || e.1.to_lowercase() == lq)
        })
        .map(element_at)
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "element_lookup",
            group: "chemistry",
            description: "Periodic table lookup by symbol, name or atomic number: atomic number, mass, group, period, category.",
            keywords: "element periodic table atomic number mass symbol group period metal",
            params: vec![req(
                "element",
                Ty::Str,
                "symbol (Fe), name (Iron) or atomic number (26)",
            )],
            access: Access::Pure,
            run: lookup,
        },
        Tool {
            name: "molar_mass",
            group: "chemistry",
            description: "Molar mass of a chemical formula with element composition and mass percentages. Handles parentheses, brackets and hydrates (CuSO4·5H2O).",
            keywords: "molar mass molecular weight formula compound grams per mole composition percent chemical",
            params: vec![req(
                "formula",
                Ty::Str,
                "e.g. H2O, Ca(OH)2, C6H12O6, CuSO4·5H2O",
            )],
            access: Access::Pure,
            run: molar_mass,
        },
        Tool {
            name: "chemistry_solutions",
            group: "chemistry",
            description: "Solutions: molarity (n, V L), dilution (M1, V1, V2 → M2), ph ([H+]), poh ([OH-]), ph_to_h (pH), mass_to_moles (g, g/mol), \
                          moles_to_mass (mol, g/mol), moles_to_particles (mol), percent_composition (part, total).",
            keywords: "solution molarity concentration dilution ph poh acid base moles mass particles avogadro percent",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "molarity",
                    "dilution",
                    "ph",
                    "poh",
                    "ph_to_h",
                    "mass_to_moles",
                    "moles_to_mass",
                    "moles_to_particles",
                    "percent_composition",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed",
                ),
            ],
            access: Access::Pure,
            run: solutions,
        },
        Tool {
            name: "chemistry_gas_laws",
            group: "chemistry",
            description: "Gas laws (atm, L, mol, K): ideal_gas (three of P=,V=,n=,T=), combined (P1,V1,T1,P2,V2 → T2), boyle (P1,V1,P2 → V2), \
                          charles (V1,T1,T2 → V2), gay_lussac (P1,T1,T2 → P2), dalton (partial pressures), graham (M1, M2), density (P atm, M g/mol, T K).",
            keywords: "gas law ideal pressure volume temperature boyle charles gay-lussac dalton partial graham effusion density atm",
            params: vec![
                req("formula", Ty::Str, "which law").one_of(&[
                    "ideal_gas",
                    "combined",
                    "boyle",
                    "charles",
                    "gay_lussac",
                    "dalton",
                    "graham",
                    "density",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed",
                ),
            ],
            access: Access::Pure,
            run: gas_laws,
        },
        Tool {
            name: "chemistry_equilibrium",
            group: "chemistry",
            description: "Equilibrium & kinetics: kc ('products | reactants' as products of conc^coef, e.g. '0.4^2 | 0.1*0.2^3'), kp_from_kc (Kc, Δn, T), \
                          half_life_first (k), half_life_zero ([A]0, k), arrhenius (A, Ea J/mol, T), nernst (E°, n, T, Q).",
            keywords: "equilibrium constant kc kp reaction quotient half-life kinetics rate arrhenius activation energy nernst electrochemistry",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "kc",
                    "kp_from_kc",
                    "half_life_first",
                    "half_life_zero",
                    "arrhenius",
                    "nernst",
                ]),
                req("values", Ty::Str, "values as described"),
            ],
            access: Access::Pure,
            run: equilibrium,
        },
    ]
}

fn lookup(_: &Ctx, a: &Args) -> Result<String> {
    let q = a.str("element")?;
    let e = element(&q).ok_or_else(|| {
        anyhow!("element '{q}' not found; use a symbol (Fe), name (Iron) or atomic number")
    })?;
    Ok(format!(
        "Element: {} ({})\n──────────────────\n  Atomic number: {}\n  Atomic mass: {} u\n  Group: {}\n  Period: {}\n  Category: {}\n  Molar mass: {} g/mol",
        e.name,
        e.symbol,
        e.number,
        e.mass,
        if e.group == 0 {
            "f-block".to_string()
        } else {
            e.group.to_string()
        },
        e.period,
        e.category,
        e.mass
    ))
}

/// Element counts of a formula, in order of first appearance.
pub fn parse_formula(f: &str) -> Result<Vec<(String, f64)>> {
    fn merge(out: &mut Vec<(String, f64)>, el: &str, n: f64) {
        match out.iter_mut().find(|(e, _)| e == el) {
            Some((_, c)) => *c += n,
            None => out.push((el.to_string(), n)),
        }
    }
    fn number(c: &[char], i: &mut usize) -> f64 {
        let s = *i;
        while *i < c.len() && (c[*i].is_ascii_digit() || c[*i] == '.') {
            *i += 1;
        }
        if s == *i {
            1.0
        } else {
            c[s..*i].iter().collect::<String>().parse().unwrap_or(1.0)
        }
    }
    fn group(c: &[char], i: &mut usize, mult: f64, out: &mut Vec<(String, f64)>) -> Result<()> {
        while *i < c.len() {
            let ch = c[*i];
            if ch == '(' || ch == '[' {
                *i += 1;
                let mut inner = Vec::new();
                group(c, i, 1.0, &mut inner)?;
                if *i >= c.len() || !(c[*i] == ')' || c[*i] == ']') {
                    bail!("unbalanced parentheses");
                }
                *i += 1;
                let n = number(c, i);
                for (e, k) in inner {
                    merge(out, &e, k * n * mult);
                }
            } else if ch == ')' || ch == ']' {
                return Ok(());
            } else if ch.is_ascii_uppercase() {
                let s = *i;
                *i += 1;
                while *i < c.len() && c[*i].is_ascii_lowercase() {
                    *i += 1;
                }
                let sym: String = c[s..*i].iter().collect();
                if element(&sym).filter(|e| e.symbol == sym).is_none() {
                    bail!("unknown element '{sym}'");
                }
                let n = number(c, i);
                merge(out, &sym, n * mult);
            } else if ch.is_whitespace() || ch == '+' || ch == '-' {
                *i += 1; // ignore charges/spaces
            } else {
                bail!("unexpected '{ch}'");
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    // Hydrates: CuSO4·5H2O, CuSO4*5H2O, CuSO4.5H2O
    for part in f.split(['·', '•', '*']) {
        let chars: Vec<char> = part.trim().chars().collect();
        let mut i = 0;
        let coef = number(&chars, &mut i);
        let mut inner = Vec::new();
        group(&chars, &mut i, 1.0, &mut inner)?;
        if i < chars.len() {
            bail!("unbalanced parentheses");
        }
        for (e, n) in inner {
            merge(&mut out, &e, n * coef);
        }
    }
    if out.is_empty() {
        bail!("no elements found in '{f}'");
    }
    Ok(out)
}

pub fn formula_mass(f: &str) -> Result<f64> {
    Ok(parse_formula(f)?
        .iter()
        .map(|(e, n)| element(e).map(|x| x.mass).unwrap_or(0.0) * n)
        .sum())
}

fn molar_mass(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?;
    let comp = parse_formula(f.trim())?;
    let total = formula_mass(f.trim())?;
    let mut s = format!(
        "Molar Mass: {}\n──────────────────\n\nCOMPOSITION\n",
        f.trim()
    );
    for (e, n) in &comp {
        let m = element(e).map(|x| x.mass).unwrap_or(0.0);
        s += &format!("  {e}: {m:.3} u × {} = {:.3} g/mol\n", fmt(*n), m * n);
    }
    s += &format!(
        "\nMolar Mass = {total:.3} g/mol\nMass of 1 molecule = {} g\n\nMASS PERCENTAGES\n",
        sci_d(total / N_A, 4)
    );
    for (e, n) in &comp {
        let m = element(e).map(|x| x.mass).unwrap_or(0.0) * n;
        s += &format!("  {e}: {:.2}%\n", m / total * 100.0);
    }
    Ok(s.trim_end().to_string())
}

fn solutions(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let v = vals(&a.str("values")?)?;
    Ok(match f.as_str() {
        "molarity" => {
            check(&v, 2, "moles, volume (L)")?;
            result(
                "Molarity",
                "M = n/V",
                &format!("n = {} mol, V = {} L", fmt(v[0]), fmt(v[1])),
                &format!("M = {} mol/L (M)", fmt(v[0] / v[1])),
            )
        }
        "dilution" => {
            check(&v, 3, "M1, V1, V2 (→ M2)")?;
            let m1v1 = v[0] * v[1];
            result(
                "Dilution",
                "M₁V₁ = M₂V₂",
                &format!(
                    "M₁ = {} M, V₁ = {} L, third value = {}",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!(
                    "M₁V₁ = {}\nIf V₂ = {}: M₂ = {} M\nIf M₂ = {}: V₂ = {} L",
                    fmt(m1v1),
                    fmt(v[2]),
                    fmt(m1v1 / v[2]),
                    fmt(v[2]),
                    fmt(m1v1 / v[2])
                ),
            )
        }
        "ph" => {
            check(&v, 1, "[H+] (mol/L)")?;
            let ph = -v[0].log10();
            result(
                "pH Calculation",
                "pH = -log[H⁺]",
                &format!("[H⁺] = {} M", sci(v[0])),
                &format!(
                    "pH = {}\npOH = {}\n[OH⁻] = {} M\nSolution is {}",
                    fmt(ph),
                    fmt(14.0 - ph),
                    sci(10f64.powf(ph - 14.0)),
                    acidity(ph)
                ),
            )
        }
        "poh" => {
            check(&v, 1, "[OH-] (mol/L)")?;
            let poh = -v[0].log10();
            result(
                "pOH Calculation",
                "pOH = -log[OH⁻]",
                &format!("[OH⁻] = {} M", sci(v[0])),
                &format!(
                    "pOH = {}\npH = {}\nSolution is {}",
                    fmt(poh),
                    fmt(14.0 - poh),
                    acidity(14.0 - poh)
                ),
            )
        }
        "ph_to_h" => {
            check(&v, 1, "pH")?;
            result(
                "pH → Concentration",
                "[H⁺] = 10^(-pH)",
                &format!("pH = {}", fmt(v[0])),
                &format!(
                    "[H⁺] = {} M\n[OH⁻] = {} M\npOH = {}",
                    sci(10f64.powf(-v[0])),
                    sci(10f64.powf(v[0] - 14.0)),
                    fmt(14.0 - v[0])
                ),
            )
        }
        "mass_to_moles" => {
            check(&v, 2, "mass (g), molar mass (g/mol)")?;
            let n = v[0] / v[1];
            result(
                "Mass to Moles",
                "n = m/M",
                &format!("m = {} g, M = {} g/mol", fmt(v[0]), fmt(v[1])),
                &format!("n = {} mol\nNumber of particles = {}", fmt(n), sci(n * N_A)),
            )
        }
        "moles_to_mass" => {
            check(&v, 2, "moles, molar mass (g/mol)")?;
            result(
                "Moles to Mass",
                "m = nM",
                &format!("n = {} mol, M = {} g/mol", fmt(v[0]), fmt(v[1])),
                &format!("m = {} g", fmt(v[0] * v[1])),
            )
        }
        "moles_to_particles" => {
            check(&v, 1, "moles")?;
            result(
                "Moles to Particles",
                "N = nNₐ",
                &format!("n = {} mol, Nₐ = {} mol⁻¹", fmt(v[0]), sci(N_A)),
                &format!("N = {} particles", sci(v[0] * N_A)),
            )
        }
        "percent_composition" => {
            check(&v, 2, "part mass, total mass")?;
            result(
                "Percent Composition",
                "% = (part/total) × 100",
                &format!("Part = {} g, Total = {} g", fmt(v[0]), fmt(v[1])),
                &format!("Percentage = {}%", fmt(v[0] / v[1] * 100.0)),
            )
        }
        _ => bail!(
            "unknown formula; use molarity, dilution, ph, poh, ph_to_h, mass_to_moles, moles_to_mass, moles_to_particles, percent_composition"
        ),
    })
}

fn acidity(ph: f64) -> &'static str {
    if (ph - 7.0).abs() < 1e-9 {
        "neutral"
    } else if ph < 7.0 {
        "acidic"
    } else {
        "basic"
    }
}

fn gas_laws(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let raw = a.str("values")?;
    let v = vals(&raw)?;
    Ok(match f.as_str() {
        "ideal_gas" => {
            let kv = KeyValues::parse(&raw);
            let (p, vol, n, t) = (kv.get("P"), kv.get("V"), kv.get("n"), kv.get("T"));
            let given = format!("{} (R = {R_ATM} L⋅atm/(mol⋅K))", raw.trim());
            let answer = match (p, vol, n, t) {
                (Some(p), Some(vol), Some(n), Some(t)) => {
                    let r = p * vol / (n * t);
                    format!(
                        "PV/(nT) = {} ({})",
                        fmt(r),
                        if (r - R_ATM).abs() < 0.01 {
                            "✓ consistent"
                        } else {
                            "✗ inconsistent — check values"
                        }
                    )
                }
                (Some(p), Some(vol), None, Some(t)) => {
                    format!("n = PV/(RT) = {} mol", fmt(p * vol / (R_ATM * t)))
                }
                (Some(p), Some(vol), Some(n), None) => {
                    format!("T = PV/(nR) = {} K", fmt(p * vol / (n * R_ATM)))
                }
                (Some(p), None, Some(n), Some(t)) => {
                    format!("V = nRT/P = {} L", fmt(n * R_ATM * t / p))
                }
                (None, Some(vol), Some(n), Some(t)) => {
                    format!("P = nRT/V = {} atm", fmt(n * R_ATM * t / vol))
                }
                _ => {
                    check(&v, 3, "three of P=, V=, n=, T= (atm, L, mol, K)")?;
                    format!(
                        "If the 3rd value is n: T = PV/(nR) = {} K\nIf the 3rd value is T: n = PV/(RT) = {} mol\n(Label values, e.g. 'P=1, V=22.4, T=273', for a single answer.)",
                        fmt(v[0] * v[1] / (v[2] * R_ATM)),
                        fmt(v[0] * v[1] / (R_ATM * v[2]))
                    )
                }
            };
            result("Ideal Gas Law", "PV = nRT", &given, &answer)
        }
        "combined" => {
            check(&v, 5, "P1, V1, T1, P2, V2 (→ T2)")?;
            let t2 = v[3] * v[4] * v[2] / (v[0] * v[1]);
            result(
                "Combined Gas Law",
                "P₁V₁/T₁ = P₂V₂/T₂",
                &format!(
                    "P₁ = {}, V₁ = {}, T₁ = {} K, P₂ = {}, V₂ = {}",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2]),
                    fmt(v[3]),
                    fmt(v[4])
                ),
                &format!("T₂ = {} K", fmt(t2)),
            )
        }
        "boyle" => {
            check(&v, 3, "P1, V1, P2 (→ V2)")?;
            let k = v[0] * v[1];
            result(
                "Boyle's Law",
                "P₁V₁ = P₂V₂ (constant T, n)",
                &format!("P₁ = {}, V₁ = {}", fmt(v[0]), fmt(v[1])),
                &format!(
                    "If P₂ = {}: V₂ = {}\nIf V₂ = {}: P₂ = {}",
                    fmt(v[2]),
                    fmt(k / v[2]),
                    fmt(v[2]),
                    fmt(k / v[2])
                ),
            )
        }
        "charles" => {
            check(&v, 3, "V1, T1 (K), T2 (K) (→ V2)")?;
            let r = v[0] / v[1];
            result(
                "Charles's Law",
                "V₁/T₁ = V₂/T₂ (constant P, n)",
                &format!("V₁ = {}, T₁ = {} K", fmt(v[0]), fmt(v[1])),
                &format!(
                    "If T₂ = {} K: V₂ = {}\nIf V₂ = {}: T₂ = {} K",
                    fmt(v[2]),
                    fmt(r * v[2]),
                    fmt(v[2]),
                    fmt(v[2] / r)
                ),
            )
        }
        "gay_lussac" => {
            check(&v, 3, "P1, T1 (K), T2 (K) (→ P2)")?;
            let r = v[0] / v[1];
            result(
                "Gay-Lussac's Law",
                "P₁/T₁ = P₂/T₂ (constant V, n)",
                &format!("P₁ = {}, T₁ = {} K", fmt(v[0]), fmt(v[1])),
                &format!(
                    "If T₂ = {} K: P₂ = {}\nIf P₂ = {}: T₂ = {} K",
                    fmt(v[2]),
                    fmt(r * v[2]),
                    fmt(v[2]),
                    fmt(v[2] / r)
                ),
            )
        }
        "dalton" => result(
            "Dalton's Law of Partial Pressures",
            "P_total = P₁ + P₂ + ...",
            &format!(
                "Partial pressures: [{}]",
                v.iter().map(|x| fmt(*x)).collect::<Vec<_>>().join(", ")
            ),
            &format!(
                "P_total = {}\nMole fractions: {}",
                fmt(v.iter().sum()),
                v.iter()
                    .map(|x| fmt(x / v.iter().sum::<f64>()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ),
        "graham" => {
            check(&v, 2, "M1 (g/mol), M2 (g/mol)")?;
            let r = (v[1] / v[0]).sqrt();
            result(
                "Graham's Law of Effusion",
                "rate₁/rate₂ = √(M₂/M₁)",
                &format!("M₁ = {} g/mol, M₂ = {} g/mol", fmt(v[0]), fmt(v[1])),
                &format!(
                    "rate₁/rate₂ = {}\nGas 1 effuses {}× {} than Gas 2",
                    fmt(r),
                    fmt(r),
                    if r > 1.0 { "faster" } else { "slower" }
                ),
            )
        }
        "density" => {
            check(&v, 3, "P (atm), M (g/mol), T (K)")?;
            result(
                "Gas Density",
                "d = PM/(RT)",
                &format!(
                    "P = {} atm, M = {} g/mol, T = {} K",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!("d = {} g/L", fmt(v[0] * v[1] / (R_ATM * v[2]))),
            )
        }
        _ => bail!(
            "unknown law; use ideal_gas, combined, boyle, charles, gay_lussac, dalton, graham, density"
        ),
    })
}

fn equilibrium(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let raw = a.str("values")?;
    if f == "kc" || f == "q" {
        let (prod, reac) = raw
            .split_once('|')
            .ok_or_else(|| anyhow!("give 'products | reactants', e.g. '0.4^2 | 0.1*0.2^3'"))?;
        let p = super::expr::calc(prod)?;
        let r = super::expr::calc(reac)?;
        return Ok(result(
            "Equilibrium Constant",
            "Kc = Π[products]^coef / Π[reactants]^coef",
            &format!("products: {}, reactants: {}", prod.trim(), reac.trim()),
            &format!(
                "Kc = {} / {} = {}\n{}",
                fmt(p),
                fmt(r),
                sci(p / r),
                if p / r > 1.0 {
                    "Products favoured (K > 1)"
                } else {
                    "Reactants favoured (K < 1)"
                }
            ),
        ));
    }
    let v = vals(&raw)?;
    Ok(match f.as_str() {
        "kp_from_kc" => {
            check(&v, 2, "Kc, Δn[, T K]")?;
            let t = v.get(2).copied().unwrap_or(298.15);
            result(
                "Kp from Kc",
                "Kp = Kc(RT)^Δn",
                &format!("Kc = {}, Δn = {}, T = {} K", fmt(v[0]), fmt(v[1]), fmt(t)),
                &format!("Kp = {}", sci(v[0] * (R_ATM * t).powf(v[1]))),
            )
        }
        "half_life_first" => {
            check(&v, 1, "k (s⁻¹)")?;
            result(
                "First-Order Half-Life",
                "t₁/₂ = ln(2)/k",
                &format!("k = {} s⁻¹", sci(v[0])),
                &format!("t₁/₂ = {} s", sci(2f64.ln() / v[0])),
            )
        }
        "half_life_zero" => {
            check(&v, 2, "[A]0 (M), k (M/s)")?;
            result(
                "Zero-Order Half-Life",
                "t₁/₂ = [A]₀/(2k)",
                &format!("[A]₀ = {} M, k = {} M/s", fmt(v[0]), fmt(v[1])),
                &format!("t₁/₂ = {} s", fmt(v[0] / (2.0 * v[1]))),
            )
        }
        "arrhenius" => {
            check(&v, 3, "A, Ea (J/mol), T (K)")?;
            result(
                "Arrhenius Equation",
                "k = Ae^(-Eₐ/RT)",
                &format!(
                    "A = {}, Eₐ = {} J/mol, T = {} K",
                    sci(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!(
                    "k = {} (rate constant)",
                    sci(v[0] * (-v[1] / (R_GAS * v[2])).exp())
                ),
            )
        }
        "nernst" => {
            check(&v, 4, "E° (V), n, T (K), Q")?;
            let e = v[0] - R_GAS * v[2] / (v[1] * FARADAY) * v[3].ln();
            result(
                "Nernst Equation",
                "E = E° - (RT/nF)lnQ",
                &format!(
                    "E° = {} V, n = {}, T = {} K, Q = {}",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2]),
                    fmt(v[3])
                ),
                &format!(
                    "E = {} V\n{}",
                    fmt(e),
                    if e > 0.0 {
                        "Reaction is spontaneous (E > 0)"
                    } else {
                        "Reaction is non-spontaneous (E < 0)"
                    }
                ),
            )
        }
        _ => bail!(
            "unknown formula; use kc, kp_from_kc, half_life_first, half_life_zero, arrhenius, nernst"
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
    fn chemistry() {
        assert_eq!(ELEMENTS.len(), 118);
        assert!(run(lookup, json!({"element": "iron"})).contains("Atomic number: 26"));
        assert!(run(lookup, json!({"element": "79"})).contains("Gold"));
        assert!(
            run(molar_mass, json!({"formula": "C6H12O6"})).contains("Molar Mass = 180.156 g/mol")
        );
        assert!(run(molar_mass, json!({"formula": "Ca(OH)2"})).contains("74.09"));
        assert!(run(molar_mass, json!({"formula": "CuSO4·5H2O"})).contains("249.6"));
        assert!(molar_mass(&Ctx::test(), &Args::of(json!({"formula": "Xy2"}))).is_err());
        assert!(run(solutions, json!({"formula": "ph", "values": "1e-3"})).contains("pH = 3\n"));
        assert!(
            run(
                gas_laws,
                json!({"formula": "ideal_gas", "values": "P=1, V=22.414, T=273.15"})
            )
            .contains("n = PV/(RT) = 1.0000")
        );
        assert!(
            run(
                equilibrium,
                json!({"formula": "kc", "values": "0.4^2 | 0.1*0.2^3"})
            )
            .contains("Kc = 0.16 / 0.0008")
        );
    }
}
