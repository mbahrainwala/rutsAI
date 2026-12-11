//! Algebra, geometry, statistics, number theory and trigonometry (AdvancedMathTool).

use anyhow::{Result, bail};

use super::expr::gcd;
use super::util::{heading, nums_min};
use crate::tools::{
    Access, Args, Ctx, Tool, Ty,
    args::{KeyValues, numbers},
    fmt_num as fmt, opt, req,
};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "solve_quadratic",
            group: "math",
            description: "Solve ax² + bx + c = 0: real or complex roots, discriminant, verification.",
            keywords: "quadratic equation roots solve second degree polynomial discriminant parabola zeros",
            params: vec![
                req("a", Ty::Num, "x² coefficient"),
                req("b", Ty::Num, "x coefficient"),
                req("c", Ty::Num, "constant term"),
            ],
            access: Access::Pure,
            run: quadratic,
        },
        Tool {
            name: "solve_linear_system",
            group: "math",
            description: "Solve two linear equations a1·x + b1·y = c1 and a2·x + b2·y = c2 (Cramer's rule). For larger systems use matrix_operations solve.",
            keywords: "simultaneous linear equations system two unknowns solve x y cramer",
            params: vec![
                req("a1", Ty::Num, "x coefficient, equation 1"),
                req("b1", Ty::Num, "y coefficient, equation 1"),
                req("c1", Ty::Num, "constant, equation 1"),
                req("a2", Ty::Num, "x coefficient, equation 2"),
                req("b2", Ty::Num, "y coefficient, equation 2"),
                req("c2", Ty::Num, "constant, equation 2"),
            ],
            access: Access::Pure,
            run: linear_system,
        },
        Tool {
            name: "compute_polynomial",
            group: "math",
            description: "Evaluate a polynomial at x, from its coefficients (highest degree first), e.g. '3,0,-2,5' for 3x³ − 2x + 5.",
            keywords: "polynomial evaluate horner coefficients degree",
            params: vec![
                req(
                    "coefficients",
                    Ty::Str,
                    "comma-separated, highest degree first",
                ),
                req("x", Ty::Num, "value of x"),
            ],
            access: Access::Pure,
            run: polynomial,
        },
        Tool {
            name: "triangle_properties",
            group: "geometry",
            description: "Everything about a triangle from its three sides: area, perimeter, angles, heights, medians, circumradius, inradius, type.",
            keywords: "triangle sides angles area perimeter heights altitude median circumradius inradius scalene isosceles equilateral",
            params: vec![
                req("a", Ty::Num, "side a"),
                req("b", Ty::Num, "side b"),
                req("c", Ty::Num, "side c"),
            ],
            access: Access::Pure,
            run: triangle,
        },
        Tool {
            name: "triangle_area",
            group: "geometry",
            description: "Triangle area by base_height ('b,h'), two_sides_angle ('a,b,deg'), coordinates ('x1,y1,x2,y2,x3,y3') or herons ('a,b,c').",
            keywords: "triangle area base height coordinates shoelace heron",
            params: vec![
                req(
                    "method",
                    Ty::Str,
                    "base_height | two_sides_angle | coordinates | herons",
                )
                .one_of(&[
                    "base_height",
                    "two_sides_angle",
                    "coordinates",
                    "herons",
                ]),
                req("values", Ty::Str, "comma-separated values for the method"),
            ],
            access: Access::Pure,
            run: triangle_area,
        },
        Tool {
            name: "circle_properties",
            group: "geometry",
            description: "All circle measurements (radius, diameter, circumference, area) from any one of them.",
            keywords: "circle radius diameter circumference area pi round",
            params: vec![
                req(
                    "knownType",
                    Ty::Str,
                    "radius | diameter | area | circumference",
                )
                .one_of(&["radius", "diameter", "area", "circumference"]),
                req("value", Ty::Num, "its value"),
            ],
            access: Access::Pure,
            run: circle,
        },
        Tool {
            name: "shape_area_volume",
            group: "geometry",
            description: "Area/volume of rectangle (l,w), parallelogram (b,h), trapezoid (a,b,h), ellipse (a,b), sphere (r), cylinder (r,h), cone (r,h), cube (s), rectangular_prism (l,w,h), pyramid (l,w,h).",
            keywords: "area volume surface shape rectangle square sphere cylinder cone cube prism box pyramid ellipse trapezoid parallelogram",
            params: vec![
                req("shape", Ty::Str, "shape name"),
                req("dimensions", Ty::Str, "comma-separated dimensions"),
            ],
            access: Access::Pure,
            run: shape,
        },
        Tool {
            name: "statistics",
            group: "statistics",
            description: "Descriptive statistics of numbers: mean, median, mode, std dev & variance (population and sample), min, max, range, quartiles, IQR, sums.",
            keywords: "statistics mean average median mode standard deviation variance quartile iqr range dataset descriptive",
            params: vec![req(
                "data",
                Ty::Str,
                "numbers separated by commas or spaces",
            )],
            access: Access::Pure,
            run: statistics,
        },
        Tool {
            name: "number_properties",
            group: "math",
            description: "Integer analysis: prime?, factors, prime factorization, perfect/abundant, perfect square, and GCD/LCM with a second number.",
            keywords: "integer prime factor factorization divisors gcd lcm greatest common divisor least common multiple even odd perfect",
            params: vec![
                req("number", Ty::Int, "the integer"),
                opt("secondNumber", Ty::Int, "second integer for GCD/LCM"),
            ],
            access: Access::Pure,
            run: number_properties,
        },
        Tool {
            name: "trigonometry",
            group: "geometry",
            description: "mode 'angle': all six trig values of an angle in degrees. mode 'right_triangle': solve a right triangle from two of a (opposite), b (adjacent), c (hypotenuse), angle.",
            keywords: "trigonometry sin cos tan sine cosine tangent angle right triangle hypotenuse opposite adjacent pythagoras",
            params: vec![
                req("mode", Ty::Str, "angle | right_triangle").one_of(&["angle", "right_triangle"]),
                req(
                    "values",
                    Ty::Str,
                    "angle: degrees, e.g. '45'. right_triangle: e.g. 'a=3,b=4' or 'c=10,angle=30'",
                ),
            ],
            access: Access::Pure,
            run: trigonometry,
        },
    ]
}

fn quadratic(_: &Ctx, a: &Args) -> Result<String> {
    let (qa, qb, qc) = (a.f64("a")?, a.f64("b")?, a.f64("c")?);
    if qa == 0.0 {
        if qb == 0.0 {
            return Ok(if qc == 0.0 {
                "Identity: 0 = 0 (infinite solutions)".into()
            } else {
                format!("No solution: {} ≠ 0", fmt(qc))
            });
        }
        return Ok(format!(
            "{}{}x + {} = 0\n\nx = {}",
            heading("Linear Equation"),
            fmt(qb),
            fmt(qc),
            fmt(-qc / qb)
        ));
    }
    let d = qb * qb - 4.0 * qa * qc;
    let mut s = format!(
        "{}Equation: {} = 0\n\nUsing the quadratic formula: x = (-b ± √(b²-4ac)) / 2a\n\nDiscriminant (b²-4ac): {}\n\n",
        heading("Quadratic Equation"),
        poly(&[qa, qb, qc]),
        fmt(d)
    );
    if d > 0.0 {
        let r = d.sqrt();
        // Numerically stable form avoids cancellation when b² ≫ 4ac.
        let q = -0.5 * (qb + qb.signum().max(0.0).mul_add(2.0, -1.0) * r);
        let (mut x1, mut x2) = (q / qa, qc / q);
        if x1 < x2 {
            std::mem::swap(&mut x1, &mut x2);
        }
        s += &format!(
            "Two distinct real roots:\n  x₁ = {}\n  x₂ = {}\n\nVerification:\n  f(x₁) = {}\n  f(x₂) = {}",
            fmt(x1),
            fmt(x2),
            fmt(qa * x1 * x1 + qb * x1 + qc),
            fmt(qa * x2 * x2 + qb * x2 + qc)
        );
    } else if d == 0.0 {
        s += &format!("One repeated real root:\n  x = {}", fmt(-qb / (2.0 * qa)));
    } else {
        let (re, im) = (-qb / (2.0 * qa), (-d).sqrt() / (2.0 * qa).abs());
        s += &format!(
            "Two complex conjugate roots:\n  x₁ = {} + {}i\n  x₂ = {} - {}i",
            fmt(re),
            fmt(im),
            fmt(re),
            fmt(im)
        );
    }
    Ok(s)
}

fn linear_system(_: &Ctx, a: &Args) -> Result<String> {
    let (a1, b1, c1, a2, b2, c2) = (
        a.f64("a1")?,
        a.f64("b1")?,
        a.f64("c1")?,
        a.f64("a2")?,
        a.f64("b2")?,
        a.f64("c2")?,
    );
    let det = a1 * b2 - a2 * b1;
    let mut s = format!(
        "{}  {}x + {}y = {}\n  {}x + {}y = {}\n\nDeterminant: {}\n\n",
        heading("System of Linear Equations"),
        fmt(a1),
        fmt(b1),
        fmt(c1),
        fmt(a2),
        fmt(b2),
        fmt(c2),
        fmt(det)
    );
    if det.abs() < 1e-12 {
        let consistent = (a1 * c2 - a2 * c1).abs() < 1e-12 && (b1 * c2 - b2 * c1).abs() < 1e-12;
        s += if consistent {
            "Infinite solutions (dependent equations — same line)"
        } else {
            "No solution (parallel lines — inconsistent system)"
        };
    } else {
        let x = (c1 * b2 - c2 * b1) / det;
        let y = (a1 * c2 - a2 * c1) / det;
        s += &format!(
            "Solution (Cramer's Rule):\n  x = {}\n  y = {}\n\nVerification:\n  Eq1: {} ✓\n  Eq2: {} ✓",
            fmt(x),
            fmt(y),
            fmt(a1 * x + b1 * y),
            fmt(a2 * x + b2 * y)
        );
    }
    Ok(s)
}

/// "3x^3 - 2x + 5" from [3, 0, -2, 5].
fn poly(c: &[f64]) -> String {
    let deg = c.len() - 1;
    let mut s = String::new();
    for (i, &k) in c.iter().enumerate() {
        let p = deg - i;
        if k == 0.0 && deg > 0 {
            continue;
        }
        if !s.is_empty() {
            s += if k < 0.0 { " - " } else { " + " };
        } else if k < 0.0 {
            s += "-";
        }
        if p == 0 || k.abs() != 1.0 {
            s += &fmt(k.abs());
        }
        match p {
            0 => {}
            1 => s += "x",
            2 => s += "x²",
            _ => s += &format!("x^{p}"),
        }
    }
    if s.is_empty() { "0".into() } else { s }
}

fn polynomial(_: &Ctx, a: &Args) -> Result<String> {
    let c = numbers(&a.str("coefficients")?)?;
    if c.is_empty() {
        bail!("give comma-separated coefficients like '3,0,-2,5'");
    }
    let x = a.f64("x")?;
    let v = c.iter().fold(0.0, |acc, k| acc * x + k);
    Ok(format!(
        "{}P(x) = {}\n\nP({}) = {}",
        heading("Polynomial Evaluation"),
        poly(&c),
        fmt(x),
        fmt(v)
    ))
}

fn triangle(_: &Ctx, a: &Args) -> Result<String> {
    let (sa, sb, sc) = (a.f64("a")?, a.f64("b")?, a.f64("c")?);
    if sa <= 0.0 || sb <= 0.0 || sc <= 0.0 {
        bail!("all sides must be positive");
    }
    if sa + sb <= sc || sa + sc <= sb || sb + sc <= sa {
        bail!("these sides do not form a triangle (triangle inequality)");
    }
    let p = sa + sb + sc;
    let s = p / 2.0;
    let area = (s * (s - sa) * (s - sb) * (s - sc)).sqrt();
    let aa = ((sb * sb + sc * sc - sa * sa) / (2.0 * sb * sc))
        .acos()
        .to_degrees();
    let ab = ((sa * sa + sc * sc - sb * sb) / (2.0 * sa * sc))
        .acos()
        .to_degrees();
    let ac = 180.0 - aa - ab;
    let eq = |x: f64, y: f64| (x - y).abs() < 1e-9;
    let mut kind = vec![if eq(sa, sb) && eq(sb, sc) {
        "Equilateral"
    } else if eq(sa, sb) || eq(sb, sc) || eq(sa, sc) {
        "Isosceles"
    } else {
        "Scalene"
    }];
    let max = aa.max(ab).max(ac);
    kind.push(if (max - 90.0).abs() < 0.01 {
        "Right"
    } else if max > 90.0 {
        "Obtuse"
    } else {
        "Acute"
    });
    let med = |x: f64, y: f64, z: f64| 0.5 * (2.0 * y * y + 2.0 * z * z - x * x).sqrt();
    Ok(format!(
        "{}Sides: a = {}, b = {}, c = {}\nType: {}\n\nMEASUREMENTS\n  Perimeter: {}\n  Area: {} (Heron's formula)\n  Semi-perimeter: {}\n\n\
         ANGLES\n  A (opposite a): {}°\n  B (opposite b): {}°\n  C (opposite c): {}°\n\n\
         HEIGHTS (ALTITUDES)\n  hₐ = {}\n  h_b = {}\n  h_c = {}\n\nMEDIANS\n  mₐ = {}\n  m_b = {}\n  m_c = {}\n\n\
         RADII\n  Circumradius (R): {}\n  Inradius (r): {}",
        heading("Triangle Properties"),
        fmt(sa),
        fmt(sb),
        fmt(sc),
        kind.join(", "),
        fmt(p),
        fmt(area),
        fmt(s),
        fmt(aa),
        fmt(ab),
        fmt(ac),
        fmt(2.0 * area / sa),
        fmt(2.0 * area / sb),
        fmt(2.0 * area / sc),
        fmt(med(sa, sb, sc)),
        fmt(med(sb, sa, sc)),
        fmt(med(sc, sa, sb)),
        fmt(sa * sb * sc / (4.0 * area)),
        fmt(area / s)
    ))
}

fn triangle_area(_: &Ctx, a: &Args) -> Result<String> {
    let method = a.str("method")?.trim().to_lowercase();
    let v = numbers(&a.str("values")?)?;
    Ok(match method.as_str() {
        "base_height" => {
            nums_min(&v, 2, "base, height")?;
            format!(
                "{}base = {}, height = {}\n\nArea = ½ × {} × {} = {}",
                heading("Triangle Area (Base × Height)"),
                fmt(v[0]),
                fmt(v[1]),
                fmt(v[0]),
                fmt(v[1]),
                fmt(0.5 * v[0] * v[1])
            )
        }
        "two_sides_angle" => {
            nums_min(&v, 3, "sideA, sideB, angle in degrees")?;
            let area = 0.5 * v[0] * v[1] * v[2].to_radians().sin();
            format!(
                "{}a = {}, b = {}, θ = {}°\n\nArea = ½ × a × b × sin(θ) = {}",
                heading("Triangle Area (Two Sides + Included Angle)"),
                fmt(v[0]),
                fmt(v[1]),
                fmt(v[2]),
                fmt(area)
            )
        }
        "coordinates" => {
            nums_min(&v, 6, "x1,y1,x2,y2,x3,y3")?;
            let area =
                0.5 * (v[0] * (v[3] - v[5]) + v[2] * (v[5] - v[1]) + v[4] * (v[1] - v[3])).abs();
            format!(
                "{}A({},{}), B({},{}), C({},{})\n\nArea = {}",
                heading("Triangle Area (Coordinates — Shoelace Formula)"),
                fmt(v[0]),
                fmt(v[1]),
                fmt(v[2]),
                fmt(v[3]),
                fmt(v[4]),
                fmt(v[5]),
                fmt(area)
            )
        }
        "herons" | "heron" => {
            nums_min(&v, 3, "sideA, sideB, sideC")?;
            let s = (v[0] + v[1] + v[2]) / 2.0;
            let area = (s * (s - v[0]) * (s - v[1]) * (s - v[2])).sqrt();
            if area.is_nan() {
                bail!("these sides do not form a triangle");
            }
            format!(
                "{}a = {}, b = {}, c = {}, s = {}\n\nArea = √(s(s-a)(s-b)(s-c)) = {}",
                heading("Triangle Area (Heron's Formula)"),
                fmt(v[0]),
                fmt(v[1]),
                fmt(v[2]),
                fmt(s),
                fmt(area)
            )
        }
        _ => bail!(
            "unknown method '{method}'; use base_height, two_sides_angle, coordinates or herons"
        ),
    })
}

fn circle(_: &Ctx, a: &Args) -> Result<String> {
    let kind = a.str("knownType")?.trim().to_lowercase();
    let v = a.f64("value")?;
    if v <= 0.0 {
        bail!("value must be positive");
    }
    let pi = std::f64::consts::PI;
    let r = match kind.as_str() {
        "radius" | "r" => v,
        "diameter" | "d" => v / 2.0,
        "area" | "a" => (v / pi).sqrt(),
        "circumference" | "c" | "perimeter" => v / (2.0 * pi),
        _ => bail!("unknown type '{kind}'; use radius, diameter, area or circumference"),
    };
    let (area, circ) = (pi * r * r, 2.0 * pi * r);
    Ok(format!(
        "{}Given: {kind} = {}\n\n  Radius (r):        {}\n  Diameter (d):      {}\n  Circumference (C): {}\n  Area (A):          {}\n\nFormulas used:\n  C = 2πr = {}\n  A = πr² = {}\n  Sector area per degree: {}",
        heading("Circle Properties"),
        fmt(v),
        fmt(r),
        fmt(2.0 * r),
        fmt(circ),
        fmt(area),
        fmt(circ),
        fmt(area),
        fmt(area / 360.0)
    ))
}

fn shape(_: &Ctx, a: &Args) -> Result<String> {
    let name = a
        .str("shape")?
        .trim()
        .to_lowercase()
        .replace([' ', '-'], "_");
    let d = numbers(&a.str("dimensions")?)?;
    let pi = std::f64::consts::PI;
    let out = |title: &str, dims: String, lines: Vec<String>| {
        format!(
            "{}Dimensions: {dims}\n\n{}",
            heading(title),
            lines.join("\n")
        )
    };
    Ok(match name.as_str() {
        "rectangle" | "square" => {
            let (l, w) = if name == "square" {
                (
                    d.first().copied().unwrap_or(0.0),
                    d.first().copied().unwrap_or(0.0),
                )
            } else {
                nums_min(&d, 2, "length, width")?;
                (d[0], d[1])
            };
            out(
                "Rectangle",
                format!("l={}, w={}", fmt(l), fmt(w)),
                vec![
                    format!("Area = l × w = {}", fmt(l * w)),
                    format!("Perimeter = 2(l+w) = {}", fmt(2.0 * (l + w))),
                    format!("Diagonal = √(l²+w²) = {}", fmt(l.hypot(w))),
                ],
            )
        }
        "parallelogram" => {
            nums_min(&d, 2, "base, height")?;
            out(
                "Parallelogram",
                format!("b={}, h={}", fmt(d[0]), fmt(d[1])),
                vec![format!("Area = b × h = {}", fmt(d[0] * d[1]))],
            )
        }
        "trapezoid" | "trapezium" => {
            nums_min(&d, 3, "base1, base2, height")?;
            out(
                "Trapezoid",
                format!("a={}, b={}, h={}", fmt(d[0]), fmt(d[1]), fmt(d[2])),
                vec![format!(
                    "Area = ½(a+b)×h = {}",
                    fmt(0.5 * (d[0] + d[1]) * d[2])
                )],
            )
        }
        "ellipse" | "oval" => {
            nums_min(&d, 2, "semi_major_axis, semi_minor_axis")?;
            let p = pi * (3.0 * (d[0] + d[1]) - ((3.0 * d[0] + d[1]) * (d[0] + 3.0 * d[1])).sqrt());
            out(
                "Ellipse",
                format!("a={}, b={}", fmt(d[0]), fmt(d[1])),
                vec![
                    format!("Area = πab = {}", fmt(pi * d[0] * d[1])),
                    format!("Approx perimeter (Ramanujan) ≈ {}", fmt(p)),
                ],
            )
        }
        "sphere" | "ball" => {
            nums_min(&d, 1, "radius")?;
            let r = d[0];
            out(
                "Sphere",
                format!("r={}", fmt(r)),
                vec![
                    format!("Surface area = 4πr² = {}", fmt(4.0 * pi * r * r)),
                    format!("Volume = ⁴⁄₃πr³ = {}", fmt(4.0 / 3.0 * pi * r.powi(3))),
                ],
            )
        }
        "cylinder" => {
            nums_min(&d, 2, "radius, height")?;
            let (r, h) = (d[0], d[1]);
            out(
                "Cylinder",
                format!("r={}, h={}", fmt(r), fmt(h)),
                vec![
                    format!("Lateral surface area = 2πrh = {}", fmt(2.0 * pi * r * h)),
                    format!(
                        "Total surface area = 2πr(r+h) = {}",
                        fmt(2.0 * pi * r * (r + h))
                    ),
                    format!("Volume = πr²h = {}", fmt(pi * r * r * h)),
                ],
            )
        }
        "cone" => {
            nums_min(&d, 2, "radius, height")?;
            let (r, h) = (d[0], d[1]);
            let l = r.hypot(h);
            out(
                "Cone",
                format!("r={}, h={}", fmt(r), fmt(h)),
                vec![
                    format!("Slant height = √(r²+h²) = {}", fmt(l)),
                    format!("Total surface area = πr(r+l) = {}", fmt(pi * r * (r + l))),
                    format!("Volume = ⅓πr²h = {}", fmt(pi * r * r * h / 3.0)),
                ],
            )
        }
        "cube" => {
            nums_min(&d, 1, "side")?;
            let s = d[0];
            out(
                "Cube",
                format!("s={}", fmt(s)),
                vec![
                    format!("Surface area = 6s² = {}", fmt(6.0 * s * s)),
                    format!("Volume = s³ = {}", fmt(s.powi(3))),
                    format!("Space diagonal = s√3 = {}", fmt(s * 3f64.sqrt())),
                ],
            )
        }
        "rectangular_prism" | "cuboid" | "box" => {
            nums_min(&d, 3, "length, width, height")?;
            let (l, w, h) = (d[0], d[1], d[2]);
            out(
                "Rectangular Prism",
                format!("l={}, w={}, h={}", fmt(l), fmt(w), fmt(h)),
                vec![
                    format!(
                        "Surface area = 2(lw+wh+lh) = {}",
                        fmt(2.0 * (l * w + w * h + l * h))
                    ),
                    format!("Volume = lwh = {}", fmt(l * w * h)),
                    format!("Space diagonal = {}", fmt((l * l + w * w + h * h).sqrt())),
                ],
            )
        }
        "pyramid" => {
            nums_min(&d, 3, "base_length, base_width, height")?;
            let (l, w, h) = (d[0], d[1], d[2]);
            let lateral = l * (w / 2.0).hypot(h) + w * (l / 2.0).hypot(h);
            out(
                "Rectangular Pyramid",
                format!("l={}, w={}, h={}", fmt(l), fmt(w), fmt(h)),
                vec![
                    format!("Base area = lw = {}", fmt(l * w)),
                    format!("Lateral surface area ≈ {}", fmt(lateral)),
                    format!("Volume = ⅓lwh = {}", fmt(l * w * h / 3.0)),
                ],
            )
        }
        _ => bail!(
            "unknown shape '{name}'; supported: rectangle, square, parallelogram, trapezoid, ellipse, sphere, cylinder, cone, cube, rectangular_prism, pyramid"
        ),
    })
}

pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = p / 100.0 * (sorted.len() - 1) as f64;
    let (lo, hi) = (idx.floor() as usize, idx.ceil() as usize);
    sorted[lo] + (idx - lo as f64) * (sorted[hi] - sorted[lo])
}

fn statistics(_: &Ctx, a: &Args) -> Result<String> {
    let mut v = numbers(&a.str("data")?)?;
    if v.is_empty() {
        bail!("no data given");
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let sum: f64 = v.iter().sum();
    let mean = sum / n as f64;
    let median = if n % 2 == 0 {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    } else {
        v[n / 2]
    };
    // Mode
    let mut freq: Vec<(f64, usize)> = Vec::new();
    for &x in &v {
        match freq.last_mut() {
            Some((y, c)) if *y == x => *c += 1,
            _ => freq.push((x, 1)),
        }
    }
    let maxf = freq.iter().map(|f| f.1).max().unwrap_or(0);
    let mode = if maxf == 1 {
        "No mode (all values unique)".to_string()
    } else {
        format!(
            "{} (frequency: {maxf})",
            freq.iter()
                .filter(|f| f.1 == maxf)
                .map(|f| fmt(f.0))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let ss: f64 = v.iter().map(|x| (x - mean).powi(2)).sum();
    let pvar = ss / n as f64;
    let svar = if n > 1 { ss / (n - 1) as f64 } else { 0.0 };
    let (q1, q3) = (percentile(&v, 25.0), percentile(&v, 75.0));
    let shown: Vec<String> = v.iter().take(21).map(|x| fmt(*x)).collect();
    let more = if n > 21 {
        format!(", ... {} more", n - 21)
    } else {
        String::new()
    };
    Ok(format!(
        "{}Data points (n): {n}\nSorted: [{}{more}]\n\nCENTRAL TENDENCY\n  Mean:   {}\n  Median: {}\n  Mode:   {mode}\n\n\
         DISPERSION\n  Min: {}\n  Max: {}\n  Range: {}\n  Population variance (σ²): {}\n  Population std dev (σ):   {}\n  Sample variance (s²):     {}\n  Sample std dev (s):       {}\n\n\
         QUARTILES\n  Q1 (25th percentile): {}\n  Q2 (50th percentile): {}\n  Q3 (75th percentile): {}\n  IQR (Q3 - Q1): {}\n\nSUMS\n  Sum: {}\n  Sum of squares: {}",
        heading("Descriptive Statistics"),
        shown.join(", "),
        fmt(mean),
        fmt(median),
        fmt(v[0]),
        fmt(v[n - 1]),
        fmt(v[n - 1] - v[0]),
        fmt(pvar),
        fmt(pvar.sqrt()),
        fmt(svar),
        fmt(svar.sqrt()),
        fmt(q1),
        fmt(median),
        fmt(q3),
        fmt(q3 - q1),
        fmt(sum),
        fmt(v.iter().map(|x| x * x).sum())
    ))
}

pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n < 4 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut i = 5u64;
    while i.saturating_mul(i) <= n {
        if n.is_multiple_of(i) || n.is_multiple_of(i + 2) {
            return false;
        }
        i += 6;
    }
    true
}

pub fn prime_factors(mut n: u64) -> String {
    if n <= 1 {
        return n.to_string();
    }
    let mut parts = Vec::new();
    let mut p = 2u64;
    while p.saturating_mul(p) <= n {
        let mut c = 0;
        while n.is_multiple_of(p) {
            c += 1;
            n /= p;
        }
        if c > 0 {
            parts.push(if c > 1 {
                format!("{p}^{c}")
            } else {
                p.to_string()
            });
        }
        p += if p == 2 { 1 } else { 2 };
    }
    if n > 1 {
        parts.push(n.to_string());
    }
    parts.join(" × ")
}

fn number_properties(_: &Ctx, a: &Args) -> Result<String> {
    let n = a.i64("number")?;
    let abs = n.unsigned_abs();
    let root = (abs as f64).sqrt() as u64;
    let square = root * root == abs;
    let mut s = format!(
        "Number Properties: {n}\n{}\n\nCLASSIFICATION\n  Even/Odd: {}\n  Positive/Negative: {}\n  Prime: {}\n  Perfect square: {}\n",
        "─".repeat(19 + n.to_string().len()),
        if n % 2 == 0 { "Even" } else { "Odd" },
        if n > 0 {
            "Positive"
        } else if n < 0 {
            "Negative"
        } else {
            "Zero"
        },
        if is_prime(abs) { "Yes" } else { "No" },
        if square {
            format!("Yes (√{abs} = {root})")
        } else {
            "No".into()
        }
    );
    if abs > 0 && abs <= 1_000_000_000_000 {
        let mut f = Vec::new();
        let mut i = 1u64;
        while i * i <= abs {
            if abs % i == 0 {
                f.push(i);
                if i != abs / i {
                    f.push(abs / i);
                }
            }
            i += 1;
        }
        f.sort_unstable();
        let proper: u64 = f.iter().sum::<u64>() - abs;
        let shown = if f.len() > 60 {
            format!("{:?} … ({} total)", &f[..60], f.len())
        } else {
            format!("{f:?}")
        };
        s += &format!(
            "  Number of factors: {}\n  Factors: {shown}\n  Sum of proper divisors: {proper}{}\n\nPRIME FACTORIZATION\n  {abs} = {}\n",
            f.len(),
            if proper == abs {
                " (Perfect number!)"
            } else if proper > abs {
                " (Abundant number)"
            } else {
                " (Deficient number)"
            },
            prime_factors(abs)
        );
    } else if abs > 0 {
        s += &format!("\nPRIME FACTORIZATION\n  {abs} = {}\n", prime_factors(abs));
    }
    if let Some(m) = a.opt_i64("secondNumber")? {
        let g = gcd(abs, m.unsigned_abs());
        let l = abs.checked_div(g).map_or(0, |q| q * m.unsigned_abs());
        s += &format!("\nGCD & LCM with {m}\n  GCD({n}, {m}) = {g}\n  LCM({n}, {m}) = {l}");
    }
    Ok(s.trim_end().to_string())
}

fn trigonometry(_: &Ctx, a: &Args) -> Result<String> {
    let mode = a.str("mode")?.trim().to_lowercase();
    let values = a.str("values")?;
    match mode.as_str() {
        "angle" => {
            let deg = crate::tools::args::parse_number(values.trim().trim_end_matches('°'))
                .ok_or_else(|| anyhow::anyhow!("give the angle in degrees, e.g. '45'"))?;
            let r = deg.to_radians();
            let (sn, cs) = (r.sin(), r.cos());
            let z = |x: f64| x.abs() < 1e-12;
            let clean = |x: f64| if z(x) { 0.0 } else { x };
            let undef = |cond: bool, v: f64| {
                if cond {
                    "undefined".to_string()
                } else {
                    fmt(clean(v))
                }
            };
            Ok(format!(
                "{}  Radians: {}\n\n  sin({d}°) = {}\n  cos({d}°) = {}\n  tan({d}°) = {}\n\n  csc({d}°) = {}\n  sec({d}°) = {}\n  cot({d}°) = {}",
                heading(&format!("Trigonometric Values for {}°", fmt(deg))),
                fmt(r),
                fmt(clean(sn)),
                fmt(clean(cs)),
                undef(z(cs), sn / cs),
                undef(z(sn), 1.0 / sn),
                undef(z(cs), 1.0 / cs),
                undef(z(sn), cs / sn),
                d = fmt(deg)
            ))
        }
        "right_triangle" => {
            let kv = KeyValues::parse(&values);
            let (mut sa, mut sb, mut sc, mut ang) = (
                kv.get("a"),
                kv.get("b"),
                kv.get("c"),
                kv.any(&["angle", "theta", "θ"]),
            );
            match (sa, sb, sc, ang) {
                (Some(x), Some(y), _, _) => {
                    sc = Some(x.hypot(y));
                    ang = Some((x / y).atan().to_degrees());
                }
                (Some(x), None, Some(h), _) => {
                    sb = Some((h * h - x * x).sqrt());
                    ang = Some((x / h).asin().to_degrees());
                }
                (None, Some(y), Some(h), _) => {
                    sa = Some((h * h - y * y).sqrt());
                    ang = Some((y / h).acos().to_degrees());
                }
                (None, None, Some(h), Some(t)) => {
                    sa = Some(h * t.to_radians().sin());
                    sb = Some(h * t.to_radians().cos());
                }
                (Some(x), None, None, Some(t)) => {
                    sb = Some(x / t.to_radians().tan());
                    sc = Some(x / t.to_radians().sin());
                }
                (None, Some(y), None, Some(t)) => {
                    sa = Some(y * t.to_radians().tan());
                    sc = Some(y / t.to_radians().cos());
                }
                _ => bail!("need two known values among a, b, c, angle (e.g. 'a=3,b=4')"),
            }
            let (x, y, h, t) = (
                sa.unwrap_or(f64::NAN),
                sb.unwrap_or(f64::NAN),
                sc.unwrap_or(f64::NAN),
                ang.unwrap_or(f64::NAN),
            );
            if x.is_nan() || y.is_nan() {
                bail!("the hypotenuse must be the longest side");
            }
            Ok(format!(
                "{}SIDES\n  a (opposite):   {}\n  b (adjacent):   {}\n  c (hypotenuse): {}\n\nANGLES\n  θ = {}°\n  φ = {}°\n  Right angle = 90°\n\n\
                 MEASUREMENTS\n  Area = ½ab = {}\n  Perimeter = {}\n\nVERIFICATION\n  a² + b² = {}\n  c²       = {} ✓",
                heading("Right Triangle Solution"),
                fmt(x),
                fmt(y),
                fmt(h),
                fmt(t),
                fmt(90.0 - t),
                fmt(0.5 * x * y),
                fmt(x + y + h),
                fmt(x * x + y * y),
                fmt(h * h)
            ))
        }
        _ => bail!("unknown mode '{mode}'; use 'angle' or 'right_triangle'"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn algebra_geometry_stats() {
        let q = run(quadratic, json!({"a": 1, "b": -5, "c": 6}));
        assert!(q.contains("x₁ = 3") && q.contains("x₂ = 2"), "{q}");
        assert!(run(quadratic, json!({"a": 1, "b": 0, "c": 4})).contains("x₁ = 0 + 2i"));
        assert!(
            run(
                linear_system,
                json!({"a1": 2, "b1": 1, "c1": 5, "a2": 1, "b2": 3, "c2": 10})
            )
            .contains("x = 1\n  y = 3")
        );
        assert!(
            run(polynomial, json!({"coefficients": "3,0,-2,5", "x": 2}))
                .contains("P(x) = 3x^3 - 2x + 5\n\nP(2) = 25")
        );
        let t = run(triangle, json!({"a": 3, "b": 4, "c": 5}));
        assert!(
            t.contains("Area: 6 ") && t.contains("Scalene, Right"),
            "{t}"
        );
        assert!(
            run(circle, json!({"knownType": "diameter", "value": 10}))
                .contains("Radius (r):        5")
        );
        assert!(
            run(shape, json!({"shape": "cylinder", "dimensions": "5,10"}))
                .contains("Volume = πr²h = 785.398163397448")
        );
        let s = run(statistics, json!({"data": "85, 90, 78, 92, 88"}));
        assert!(
            s.contains("Mean:   86.6") && s.contains("Median: 88"),
            "{s}"
        );
        let n = run(number_properties, json!({"number": 28, "secondNumber": 12}));
        assert!(
            n.contains("Perfect number")
                && n.contains("28 = 2^2 × 7")
                && n.contains("GCD(28, 12) = 4")
                && n.contains("LCM(28, 12) = 84"),
            "{n}"
        );
        assert!(
            run(
                trigonometry,
                json!({"mode": "right_triangle", "values": "a=3,b=4"})
            )
            .contains("c (hypotenuse): 5")
        );
        assert!(
            run(trigonometry, json!({"mode": "angle", "values": "90"}))
                .contains("tan(90°) = undefined")
        );
    }
}
