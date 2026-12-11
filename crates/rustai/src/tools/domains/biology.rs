//! Biology: DNA/RNA operations, Hardy-Weinberg, Punnett squares, population growth,
//! enzyme kinetics (BiologyTool).

use anyhow::{Result, bail};

use super::util::{formula_result as result, heading, nums_min as check, vals};
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, opt, req, sci as sci_d};

fn fmt(x: f64) -> String {
    fmt_sig(x, 10)
}

/// Standard genetic code, bases in UCAG order: index = 16*b1 + 4*b2 + b3.
const CODE: &[u8; 64] = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";

fn three_letter(c: u8) -> &'static str {
    match c {
        b'A' => "Ala",
        b'R' => "Arg",
        b'N' => "Asn",
        b'D' => "Asp",
        b'C' => "Cys",
        b'Q' => "Gln",
        b'E' => "Glu",
        b'G' => "Gly",
        b'H' => "His",
        b'I' => "Ile",
        b'L' => "Leu",
        b'K' => "Lys",
        b'M' => "Met",
        b'F' => "Phe",
        b'P' => "Pro",
        b'S' => "Ser",
        b'T' => "Thr",
        b'W' => "Trp",
        b'Y' => "Tyr",
        b'V' => "Val",
        _ => "Stop",
    }
}

/// Average residue masses (Da), i.e. amino acid minus water.
fn residue_mass(c: u8) -> f64 {
    match c {
        b'G' => 57.05,
        b'A' => 71.08,
        b'V' => 99.13,
        b'L' | b'I' => 113.16,
        b'P' => 97.12,
        b'F' => 147.18,
        b'W' => 186.21,
        b'M' => 131.20,
        b'S' => 87.08,
        b'T' => 101.10,
        b'C' => 103.14,
        b'Y' => 163.18,
        b'H' => 137.14,
        b'K' => 128.17,
        b'R' => 156.19,
        b'D' => 115.09,
        b'E' => 129.12,
        b'N' => 114.10,
        b'Q' => 128.13,
        _ => 0.0,
    }
}

fn codon(c: &[u8]) -> Option<u8> {
    let idx = |b: u8| match b {
        b'U' | b'T' => Some(0),
        b'C' => Some(1),
        b'A' => Some(2),
        b'G' => Some(3),
        _ => None,
    };
    Some(CODE[idx(c[0])? * 16 + idx(c[1])? * 4 + idx(c[2])?])
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "dna_operations",
            group: "biology",
            description: "DNA/RNA sequence operations: complement, reverse_complement, transcribe (DNA→mRNA), translate (to protein from first AUG), \
                          gc_content, melting_temp, molecular_weight, analyze (all).",
            keywords: "dna rna sequence complement reverse transcribe translate codon protein amino acid gc content melting temperature nucleotide gene",
            params: vec![
                req("operation", Ty::Str, "what to do").one_of(&[
                    "complement",
                    "reverse_complement",
                    "transcribe",
                    "translate",
                    "gc_content",
                    "melting_temp",
                    "molecular_weight",
                    "analyze",
                ]),
                req("sequence", Ty::Str, "DNA (ATCG) or RNA (AUCG) sequence"),
            ],
            access: Access::Pure,
            run: dna,
        },
        Tool {
            name: "hardy_weinberg",
            group: "biology",
            description: "Hardy-Weinberg equilibrium: from one known frequency (p, q, p2, q2 or heterozygous 2pq) compute all allele and genotype frequencies.",
            keywords: "hardy weinberg allele frequency genotype carrier recessive dominant population genetics equilibrium",
            params: vec![
                req("knownType", Ty::Str, "which frequency is known").one_of(&[
                    "p",
                    "q",
                    "p2",
                    "q2",
                    "heterozygous",
                ]),
                req("value", Ty::Num, "the frequency (0–1)"),
            ],
            access: Access::Pure,
            run: hardy_weinberg,
        },
        Tool {
            name: "punnett_square",
            group: "biology",
            description: "Punnett square for a genetic cross (any number of genes, e.g. Aa × Aa, AaBb × AaBb) with genotype and phenotype ratios.",
            keywords: "punnett square genetic cross genotype phenotype ratio monohybrid dihybrid offspring inheritance mendel",
            params: vec![
                req("parent1", Ty::Str, "genotype, e.g. AaBb"),
                req("parent2", Ty::Str, "genotype, e.g. aabb"),
                opt(
                    "dominantTrait",
                    Ty::Str,
                    "name of the first gene's dominant trait (e.g. Tall)",
                ),
                opt(
                    "recessiveTrait",
                    Ty::Str,
                    "name of the first gene's recessive trait (e.g. Short)",
                ),
            ],
            access: Access::Pure,
            run: punnett,
        },
        Tool {
            name: "population_growth",
            group: "biology",
            description: "Population models: exponential (N0, r, t), logistic (N0, r, K, t), doubling_time (r), growth_rate (N0, Nt, t).",
            keywords: "population growth exponential logistic carrying capacity doubling time rate ecology bacteria",
            params: vec![
                req("model", Ty::Str, "which model").one_of(&[
                    "exponential",
                    "logistic",
                    "doubling_time",
                    "growth_rate",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed",
                ),
            ],
            access: Access::Pure,
            run: population,
        },
        Tool {
            name: "enzyme_kinetics",
            group: "biology",
            description: "Enzyme kinetics: michaelis_menten (Vmax, Km, [S]), lineweaver_burk (Vmax, Km → plot table), \
                          competitive_inhibition (Km, [I], Ki), kcat (Vmax, [E]total[, Km]).",
            keywords: "enzyme kinetics michaelis menten vmax km substrate lineweaver burk inhibition kcat turnover catalytic efficiency",
            params: vec![
                req("formula", Ty::Str, "which formula").one_of(&[
                    "michaelis_menten",
                    "lineweaver_burk",
                    "competitive_inhibition",
                    "kcat",
                ]),
                req(
                    "values",
                    Ty::Str,
                    "comma-separated values in the order listed",
                ),
            ],
            access: Access::Pure,
            run: enzyme,
        },
    ]
}

fn complement(seq: &str, rna: bool) -> String {
    seq.chars()
        .map(|c| match c {
            'A' if rna => 'U',
            'A' => 'T',
            'T' | 'U' => 'A',
            'C' => 'G',
            'G' => 'C',
            o => o,
        })
        .collect()
}

fn seq_result(title: &str, input: &str, output: &str, note: &str) -> String {
    format!(
        "{}Input: 5'-{input}-3'\n\n{output}\n\nNote: {note}",
        heading(title)
    )
}

fn dna(_: &Ctx, a: &Args) -> Result<String> {
    let op = a.str("operation")?.trim().to_lowercase();
    let seq: String = a
        .str("sequence")?
        .to_uppercase()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect();
    if seq.is_empty() || !seq.chars().all(|c| "ATCGU".contains(c)) {
        bail!("invalid sequence; use only A, T, C, G (DNA) or A, U, C, G (RNA)");
    }
    let rna = seq.contains('U');
    if rna && seq.contains('T') {
        bail!("sequence mixes T and U");
    }
    let n = seq.len() as f64;
    let gc = seq.chars().filter(|c| *c == 'G' || *c == 'C').count();
    Ok(match op.as_str() {
        "complement" => seq_result(
            "Complement",
            &seq,
            &format!("5'-{}-3'", complement(&seq, rna)),
            if rna { "A↔U, C↔G" } else { "A↔T, C↔G" },
        ),
        "reverse_complement" => seq_result(
            "Reverse Complement",
            &seq,
            &format!(
                "5'-{}-3'",
                complement(&seq, rna).chars().rev().collect::<String>()
            ),
            "Complement then reverse (antiparallel strand)",
        ),
        "transcribe" => {
            if rna {
                return Ok(
                    "Sequence is already RNA. For reverse transcription, replace U with T.".into(),
                );
            }
            seq_result(
                "Transcription (DNA → mRNA)",
                &seq,
                &format!("mRNA: 5'-{}-3'", seq.replace('T', "U")),
                "Coding strand → mRNA (T→U)",
            )
        }
        "translate" => translate(&seq.replace('T', "U")),
        "gc_content" => seq_result(
            "GC Content",
            &seq,
            &format!("GC = {gc}/{} = {}%", seq.len(), fmt(gc as f64 / n * 100.0)),
            "G+C count / total bases × 100",
        ),
        "melting_temp" => {
            let at = seq.len() - gc;
            let mut s = heading("Melting Temperature (Tm)")
                + &format!("Sequence: {seq} ({} bp)\n", seq.len());
            if seq.len() < 14 {
                s += &format!(
                    "\nWallace Rule (< 14 bp):\n  Tm = 2(A+T) + 4(G+C) = 2({at}) + 4({gc}) = {} °C\n",
                    2 * at + 4 * gc
                );
            }
            s += &format!(
                "\nBasic Formula:\n  Tm = 64.9 + 41(GC - 16.4)/N = {} °C\n",
                fmt(64.9 + 41.0 * (gc as f64 - 16.4) / n)
            );
            s += &format!(
                "\nSalt-adjusted (50mM Na⁺):\n  Tm ≈ {} °C",
                fmt(81.5 + 16.6 * 0.05f64.log10() + 41.0 * (gc as f64 / n) - 600.0 / n)
            );
            s
        }
        "molecular_weight" => {
            let mw = n * if rna { 340.0 } else { 330.0 };
            seq_result(
                "Molecular Weight (approximate)",
                &seq,
                &format!("MW ≈ {} Da ({} kDa)", fmt(mw), fmt(mw / 1000.0)),
                &format!(
                    "Using average nucleotide mass: {} Da",
                    if rna { 340 } else { 330 }
                ),
            )
        }
        "analyze" => {
            let count = |b: char| seq.chars().filter(|c| *c == b).count();
            let pct = |k: usize| fmt(k as f64 / n * 100.0);
            let mut s = heading("Sequence Analysis")
                + &format!(
                    "Type: {}\nLength: {} {}\n\nCOMPOSITION\n",
                    if rna { "RNA" } else { "DNA" },
                    seq.len(),
                    if rna { "nt" } else { "bp" }
                );
            for b in if rna {
                ['A', 'U', 'G', 'C']
            } else {
                ['A', 'T', 'G', 'C']
            } {
                s += &format!("  {b}: {} ({}%)\n", count(b), pct(count(b)));
            }
            s += &format!(
                "\nGC Content: {}%\nAT Content: {}%\n\nMolecular Weight ≈ {} Da\n",
                pct(gc),
                pct(seq.len() - gc),
                fmt(n * if rna { 340.0 } else { 330.0 })
            );
            let c = complement(&seq, rna);
            s += &format!(
                "\nComplement: 5'-{c}-3'\nRev. Complement: 5'-{}-3'",
                c.chars().rev().collect::<String>()
            );
            s
        }
        _ => bail!(
            "unknown operation; use complement, reverse_complement, transcribe, translate, gc_content, melting_temp, molecular_weight, analyze"
        ),
    })
}

fn translate(mrna: &str) -> String {
    let mut s = heading("Translation (mRNA → Protein)") + &format!("mRNA: 5'-{mrna}-3'\n\n");
    let Some(start) = mrna.find("AUG") else {
        return s + "No start codon (AUG) found in sequence.";
    };
    s += &format!(
        "Start codon found at position {}\n\nCodons → Amino Acids:\n",
        start + 1
    );
    let bytes = mrna.as_bytes();
    let mut protein = Vec::new();
    let mut stopped = false;
    let mut i = start;
    while i + 3 <= bytes.len() {
        let c = codon(&bytes[i..i + 3]).unwrap_or(b'?');
        let triplet = &mrna[i..i + 3];
        if c == b'*' {
            s += &format!("  {triplet} → Stop (STOP)\n");
            stopped = true;
            break;
        }
        s += &format!("  {triplet} → {}\n", three_letter(c));
        protein.push(c);
        i += 3;
    }
    let mw: f64 = protein.iter().map(|c| residue_mass(*c)).sum::<f64>()
        + if protein.is_empty() { 0.0 } else { 18.02 };
    s += &format!(
        "\nProtein: {}\nOne-letter: {}\nLength: {} amino acids{}\nApprox. MW: {} Da ({} kDa)",
        protein
            .iter()
            .map(|c| three_letter(*c))
            .collect::<Vec<_>>()
            .join("-"),
        String::from_utf8_lossy(&protein),
        protein.len(),
        if stopped {
            ""
        } else {
            " (no stop codon reached)"
        },
        fmt(mw),
        fmt(mw / 1000.0)
    );
    s
}

fn hardy_weinberg(_: &Ctx, a: &Args) -> Result<String> {
    let kind = a.str("knownType")?.trim().to_lowercase();
    let v = a.f64("value")?;
    if !(0.0..=1.0).contains(&v) {
        bail!("frequency must be between 0 and 1");
    }
    let p = match kind.as_str() {
        "p" => v,
        "q" => 1.0 - v,
        "q2" | "q^2" | "q²" => 1.0 - v.sqrt(),
        "p2" | "p^2" | "p²" => v.sqrt(),
        "heterozygous" | "2pq" | "carrier" => {
            let d = 4.0 - 8.0 * v;
            if d < 0.0 {
                bail!("2pq cannot exceed 0.5");
            }
            (2.0 - d.sqrt()) / 4.0 // the smaller root; p and q are interchangeable
        }
        _ => bail!("unknown type; use p, q, q2, p2, heterozygous"),
    };
    let q = 1.0 - p;
    let (p2, pq2, q2) = (p * p, 2.0 * p * q, q * q);
    Ok(format!(
        "{}\nGiven: {kind} = {}\n\nALLELE FREQUENCIES\n  p (dominant allele):  {}\n  q (recessive allele): {}\n\nGENOTYPE FREQUENCIES\n  \
         p² (AA homozygous dominant):  {} ({}%)\n  2pq (Aa heterozygous/carrier): {} ({}%)\n  q² (aa homozygous recessive):  {} ({}%)\n\n\
         IN A POPULATION OF 10,000\n  AA: ~{} individuals\n  Aa: ~{} carriers\n  aa: ~{} affected",
        heading("Hardy-Weinberg Equilibrium"),
        fmt(v),
        fmt(p),
        fmt(q),
        fmt(p2),
        fmt(p2 * 100.0),
        fmt(pq2),
        fmt(pq2 * 100.0),
        fmt(q2),
        fmt(q2 * 100.0),
        (p2 * 1e4).round(),
        (pq2 * 1e4).round(),
        (q2 * 1e4).round()
    ))
}

fn punnett(_: &Ctx, a: &Args) -> Result<String> {
    let p1: Vec<char> = a
        .str("parent1")?
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    let p2: Vec<char> = a
        .str("parent2")?
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if p1.len() != p2.len() || !p1.len().is_multiple_of(2) || p1.is_empty() {
        bail!(
            "both parents need the same number of gene pairs, e.g. 'Aa' × 'Aa' or 'AaBb' × 'AaBb'"
        );
    }
    if p1.len() > 8 {
        bail!("at most 4 genes");
    }
    for g in [&p1, &p2] {
        for pair in g.chunks(2) {
            if !pair[0].eq_ignore_ascii_case(&pair[1]) {
                bail!(
                    "each gene pair must use one letter, e.g. 'Aa' (got '{}{}')",
                    pair[0],
                    pair[1]
                );
            }
        }
    }
    let dom = a.opt_str("dominantTrait");
    let rec = a.opt_str("recessiveTrait");
    let gametes = |g: &[char]| -> Vec<String> {
        let mut out = vec![String::new()];
        for pair in g.chunks(2) {
            out = out
                .iter()
                .flat_map(|s| [format!("{s}{}", pair[0]), format!("{s}{}", pair[1])])
                .collect();
        }
        out
    };
    let (g1, g2) = (gametes(&p1), gametes(&p2));
    let combine = |x: &str, y: &str| -> String {
        x.chars()
            .zip(y.chars())
            .map(|(a, b)| {
                if a.is_ascii_uppercase() || !b.is_ascii_uppercase() {
                    format!("{a}{b}")
                } else {
                    format!("{b}{a}")
                }
            })
            .collect()
    };
    let phenotype = |g: &str| -> String {
        let c: Vec<char> = g.chars().collect();
        c.chunks(2)
            .enumerate()
            .map(|(i, p)| {
                let d = p[0].is_ascii_uppercase() || p[1].is_ascii_uppercase();
                match (i, &dom, &rec) {
                    (0, Some(dn), Some(rn)) => {
                        if d {
                            dn.clone()
                        } else {
                            rn.clone()
                        }
                    }
                    _ => format!(
                        "{} {}",
                        if d { "dominant" } else { "recessive" },
                        p[0].to_ascii_uppercase()
                    ),
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let w = p1.len().max(4) + 3;
    let mut s = format!(
        "Punnett Square: {} × {}\n─────────────────────────────\n\n",
        p1.iter().collect::<String>(),
        p2.iter().collect::<String>()
    );
    s += &" ".repeat(w);
    for g in &g2 {
        s += &format!("{g:<w$}");
    }
    s.push('\n');
    let mut geno: Vec<(String, usize)> = Vec::new();
    let mut pheno: Vec<(String, usize)> = Vec::new();
    let bump = |v: &mut Vec<(String, usize)>, k: String| match v.iter_mut().find(|(x, _)| *x == k) {
        Some((_, n)) => *n += 1,
        None => v.push((k, 1)),
    };
    for x in &g1 {
        s += &format!("{x:<w$}");
        for y in &g2 {
            let g = combine(x, y);
            s += &format!("{g:<w$}");
            bump(&mut pheno, phenotype(&g));
            bump(&mut geno, g);
        }
        s.push('\n');
    }
    let total = g1.len() * g2.len();
    for (title, mut v) in [("GENOTYPE RATIOS", geno), ("PHENOTYPE RATIOS", pheno)] {
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        s += &format!("\n{title}\n");
        for (k, n) in v {
            s += &format!(
                "  {k}: {n}/{total} ({}%)\n",
                fmt(n as f64 / total as f64 * 100.0)
            );
        }
    }
    Ok(s.trim_end().to_string())
}

fn population(_: &Ctx, a: &Args) -> Result<String> {
    let m = a.str("model")?.trim().to_lowercase();
    let v = vals(&a.str("values")?)?;
    let ln2 = 2f64.ln();
    Ok(match m.as_str() {
        "exponential" => {
            check(&v, 3, "N0, r, t")?;
            let n = v[0] * (v[1] * v[2]).exp();
            result(
                "Exponential Growth",
                "N(t) = N₀e^(rt)",
                &format!("N₀ = {}, r = {}, t = {}", fmt(v[0]), fmt(v[1]), fmt(v[2])),
                &format!(
                    "N({}) = {}\nDoubling time = {} time units\nChange: {}%",
                    fmt(v[2]),
                    fmt(n),
                    fmt(ln2 / v[1]),
                    fmt((n / v[0] - 1.0) * 100.0)
                ),
            )
        }
        "logistic" => {
            check(&v, 4, "N0, r, K, t")?;
            let (n0, r, k, t) = (v[0], v[1], v[2], v[3]);
            let n = k / (1.0 + ((k - n0) / n0) * (-r * t).exp());
            result(
                "Logistic Growth",
                "N(t) = K / (1 + ((K-N₀)/N₀)e^(-rt))",
                &format!(
                    "N₀ = {}, r = {}, K = {}, t = {}",
                    fmt(n0),
                    fmt(r),
                    fmt(k),
                    fmt(t)
                ),
                &format!(
                    "N({}) = {}\nGrowth rate dN/dt at t: {}\nCapacity used: {}%\nMax growth rate at N = K/2 = {}",
                    fmt(t),
                    fmt(n),
                    fmt(r * n * (1.0 - n / k)),
                    fmt(n / k * 100.0),
                    fmt(k / 2.0)
                ),
            )
        }
        "doubling_time" => {
            check(&v, 1, "r")?;
            result(
                "Doubling Time",
                "t_d = ln(2)/r",
                &format!("r = {}", fmt(v[0])),
                &format!("Doubling time = {} time units", fmt(ln2 / v[0])),
            )
        }
        "growth_rate" => {
            check(&v, 3, "N0, Nt, t")?;
            let r = (v[1] / v[0]).ln() / v[2];
            result(
                "Growth Rate Calculation",
                "r = ln(Nt/N0) / t",
                &format!(
                    "N₀ = {}, N(t) = {}, t = {}",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!(
                    "r = {} per time unit\nDoubling time = {} time units",
                    fmt(r),
                    fmt(ln2 / r)
                ),
            )
        }
        _ => bail!("unknown model; use exponential, logistic, doubling_time, growth_rate"),
    })
}

fn enzyme(_: &Ctx, a: &Args) -> Result<String> {
    let f = a.str("formula")?.trim().to_lowercase();
    let v = vals(&a.str("values")?)?;
    Ok(match f.as_str() {
        "michaelis_menten" => {
            check(&v, 3, "Vmax, Km, [S]")?;
            let vel = v[0] * v[2] / (v[1] + v[2]);
            result(
                "Michaelis-Menten Kinetics",
                "V = Vmax[S] / (Km + [S])",
                &format!(
                    "Vmax = {}, Km = {}, [S] = {}",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!(
                    "V = {} (units match Vmax)\nFraction of Vmax: {}%\nAt [S] = Km: V = Vmax/2 = {}",
                    fmt(vel),
                    fmt(vel / v[0] * 100.0),
                    fmt(v[0] / 2.0)
                ),
            )
        }
        "lineweaver_burk" => {
            check(&v, 2, "Vmax, Km")?;
            let mut s = heading("Lineweaver-Burk Plot Data (1/V vs 1/[S])")
                + &format!(
                    "Vmax = {}, Km = {}\n\ny-intercept (1/Vmax) = {}\nx-intercept (-1/Km) = {}\nSlope (Km/Vmax) = {}\n\n{:<12} {:<12} {:<12} {:<12}\n",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(1.0 / v[0]),
                    fmt(-1.0 / v[1]),
                    fmt(v[1] / v[0]),
                    "[S]",
                    "V",
                    "1/[S]",
                    "1/V"
                );
            for k in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0] {
                let sub = k * v[1];
                let vel = v[0] * sub / (v[1] + sub);
                s += &format!(
                    "{:<12} {:<12} {:<12} {:<12}\n",
                    fmt(sub),
                    fmt(vel),
                    fmt(1.0 / sub),
                    fmt(1.0 / vel)
                );
            }
            s.trim_end().to_string()
        }
        "competitive_inhibition" => {
            check(&v, 3, "Km, [I], Ki")?;
            let km = v[0] * (1.0 + v[1] / v[2]);
            result(
                "Competitive Inhibition",
                "Km_app = Km(1 + [I]/Ki)",
                &format!(
                    "Km = {}, [I] = {}, Ki = {}",
                    fmt(v[0]),
                    fmt(v[1]),
                    fmt(v[2])
                ),
                &format!(
                    "Apparent Km = {}\nFold increase: {}×\nNote: Vmax is unchanged in competitive inhibition",
                    fmt(km),
                    fmt(km / v[0])
                ),
            )
        }
        "kcat" => {
            check(&v, 2, "Vmax, [E]total")?;
            let kcat = v[0] / v[1];
            let mut ans = format!(
                "kcat = {} s⁻¹ (turnover number)\nEach enzyme converts {} substrate molecules per second",
                fmt(kcat),
                fmt(kcat)
            );
            if let Some(km) = v.get(2) {
                let eff = kcat / km;
                ans += &format!(
                    "\nCatalytic efficiency (kcat/Km) = {} M⁻¹s⁻¹{}",
                    sci_d(eff, 4),
                    if eff > 1e8 {
                        " (near diffusion limit!)"
                    } else {
                        ""
                    }
                );
            }
            result(
                "Catalytic Constant",
                "kcat = Vmax / [E]total",
                &format!("Vmax = {}, [E] = {}", fmt(v[0]), fmt(v[1])),
                &ans,
            )
        }
        _ => bail!(
            "unknown formula; use michaelis_menten, lineweaver_burk, competitive_inhibition, kcat"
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
    fn biology() {
        let t = run(
            dna,
            json!({"operation": "translate", "sequence": "ccATGGCCTAAgg"}),
        );
        assert!(
            t.contains("Protein: Met-Ala") && t.contains("UAA → Stop"),
            "{t}"
        );
        assert!(
            run(
                dna,
                json!({"operation": "reverse_complement", "sequence": "ATGC"})
            )
            .contains("5'-GCAT-3'")
        );
        assert!(
            run(
                dna,
                json!({"operation": "gc_content", "sequence": "GGCCAT"})
            )
            .contains("GC = 4/6")
        );
        assert!(
            run(hardy_weinberg, json!({"knownType": "q2", "value": 0.04}))
                .contains("q (recessive allele): 0.2")
        );
        let p = run(punnett, json!({"parent1": "AaBb", "parent2": "AaBb"}));
        assert!(
            p.contains("AABB: 1/16") && p.contains("dominant A, dominant B: 9/16"),
            "{p}"
        );
        assert!(
            run(
                population,
                json!({"model": "doubling_time", "values": "0.0693147"})
            )
            .contains("= 10.00000")
        );
        assert!(
            run(
                enzyme,
                json!({"formula": "michaelis_menten", "values": "10, 2, 2"})
            )
            .contains("V = 5 ")
        );
    }
}
