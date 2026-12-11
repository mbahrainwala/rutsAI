//! Health: BMI, BMR/TDEE, macros, heart-rate zones, hydration, body fat (HealthTool).

use anyhow::{Result, bail};

use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

const DISCLAIMER: &str = "\n\nEstimates for information only, not medical advice.";

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "health_bmi",
            group: "health",
            description: "Body Mass Index from weight (kg) and height (cm): BMI, WHO category, healthy weight range, BMI Prime.",
            keywords: "bmi body mass index weight height overweight obese underweight healthy weight",
            params: vec![
                req("weight_kg", Ty::Num, "weight in kg (1 lb = 0.4536 kg)"),
                req("height_cm", Ty::Num, "height in cm (1 in = 2.54 cm)"),
            ],
            access: Access::Pure,
            run: bmi,
        },
        Tool {
            name: "health_bmr",
            group: "health",
            description: "Basal metabolic rate (Mifflin-St Jeor and Harris-Benedict), daily energy expenditure (TDEE) and calorie targets.",
            keywords: "bmr tdee calories per day metabolism maintenance calories weight loss diet energy expenditure",
            params: vec![
                req("weight_kg", Ty::Num, "kg"),
                req("height_cm", Ty::Num, "cm"),
                req("age", Ty::Int, "years"),
                req("sex", Ty::Str, "male or female").one_of(&["male", "female"]),
                opt("activity_level", Ty::Str, "activity (default sedentary)").one_of(&[
                    "sedentary",
                    "light",
                    "moderate",
                    "active",
                    "very_active",
                ]),
            ],
            access: Access::Pure,
            run: bmr,
        },
        Tool {
            name: "health_macro_calculator",
            group: "health",
            description: "Daily protein/carb/fat grams for a calorie target and goal (maintenance, weight_loss, muscle_gain, keto, balanced).",
            keywords: "macros macronutrients protein carbs fat grams diet calories keto",
            params: vec![
                req("calories", Ty::Num, "daily calories"),
                req("goal", Ty::Str, "dietary goal").one_of(&[
                    "maintenance",
                    "weight_loss",
                    "muscle_gain",
                    "keto",
                    "balanced",
                ]),
            ],
            access: Access::Pure,
            run: macros,
        },
        Tool {
            name: "health_heart_rate_zones",
            group: "health",
            description: "Heart-rate training zones (Karvonen) from age and resting heart rate; max HR by Tanaka (208 − 0.7·age) and 220 − age.",
            keywords: "heart rate zones max heart rate training cardio fat burn karvonen bpm",
            params: vec![
                req("age", Ty::Int, "years"),
                opt("resting_heart_rate", Ty::Int, "bpm (default 70)"),
            ],
            access: Access::Pure,
            run: hr_zones,
        },
        Tool {
            name: "health_hydration",
            group: "health",
            description: "Recommended daily water intake from weight, activity and climate.",
            keywords: "water intake hydration how much water drink litres cups",
            params: vec![
                req("weight_kg", Ty::Num, "kg"),
                opt("activity_level", Ty::Str, "activity (default sedentary)").one_of(&[
                    "sedentary",
                    "light",
                    "moderate",
                    "active",
                    "very_active",
                ]),
                opt("climate", Ty::Str, "climate (default temperate)").one_of(&[
                    "temperate",
                    "hot",
                    "cold",
                ]),
            ],
            access: Access::Pure,
            run: hydration,
        },
        Tool {
            name: "health_body_fat_estimate",
            group: "health",
            description: "Body-fat percentage by the US Navy method (waist, neck, height; plus hip for women). Optional weight gives fat and lean mass.",
            keywords: "body fat percentage navy method waist neck hip lean mass",
            params: vec![
                req("sex", Ty::Str, "male or female").one_of(&["male", "female"]),
                req("waist_cm", Ty::Num, "waist at navel (cm)"),
                req("neck_cm", Ty::Num, "neck (cm)"),
                req("height_cm", Ty::Num, "height (cm)"),
                opt("hip_cm", Ty::Num, "hip (cm), needed for women"),
                opt("weight_kg", Ty::Num, "weight for fat/lean mass"),
            ],
            access: Access::Pure,
            run: body_fat,
        },
    ]
}

fn is_male(a: &Args) -> Result<bool> {
    match a.str("sex")?.trim().to_lowercase().as_str() {
        "male" | "m" | "man" => Ok(true),
        "female" | "f" | "woman" => Ok(false),
        _ => bail!("sex must be male or female"),
    }
}

fn activity(a: &Args) -> Result<(String, f64, f64)> {
    let l = a
        .opt_str("activity_level")
        .unwrap_or_else(|| "sedentary".into())
        .trim()
        .to_lowercase()
        .replace([' ', '-'], "_");
    let (bmr_mult, water_mult) = match l.as_str() {
        "sedentary" => (1.2, 1.0),
        "light" | "lightly_active" => (1.375, 1.1),
        "moderate" | "moderately_active" => (1.55, 1.25),
        "active" => (1.725, 1.4),
        "very_active" | "extra_active" => (1.9, 1.6),
        _ => bail!("activity_level must be sedentary, light, moderate, active or very_active"),
    };
    Ok((l, bmr_mult, water_mult))
}

fn bmi(_: &Ctx, a: &Args) -> Result<String> {
    let w = a.f64("weight_kg")?;
    let h = a.f64("height_cm")?;
    if w <= 0.0 || h <= 0.0 {
        bail!("weight and height must be positive");
    }
    if h < 3.0 {
        bail!("height looks like metres; give centimetres (e.g. 175)");
    }
    let m = h / 100.0;
    let b = w / (m * m);
    let cat = match b {
        b if b < 16.0 => "Underweight (severe thinness)",
        b if b < 18.5 => "Underweight",
        b if b < 25.0 => "Normal weight",
        b if b < 30.0 => "Overweight",
        b if b < 35.0 => "Obese – class I",
        b if b < 40.0 => "Obese – class II",
        _ => "Obese – class III",
    };
    Ok(format!(
        "{}  Weight: {w:.1} kg ({:.1} lb)\n  Height: {h:.1} cm ({}′{:.1}″)\n\n  BMI: {b:.1}\n  Category: {cat}\n  BMI Prime: {:.2}\n  Healthy range for this height: {:.1} – {:.1} kg\n\nBMI does not distinguish muscle from fat.{DISCLAIMER}",
        heading("BMI"),
        w / 0.453_592_37,
        (h / 30.48).floor(),
        (h / 2.54) % 12.0,
        b / 25.0,
        18.5 * m * m,
        24.9 * m * m
    ))
}

fn bmr(_: &Ctx, a: &Args) -> Result<String> {
    let (w, h, age) = (a.f64("weight_kg")?, a.f64("height_cm")?, a.i64("age")?);
    if w <= 0.0 || h <= 0.0 || age <= 0 {
        bail!("weight, height and age must be positive");
    }
    let male = is_male(a)?;
    let (level, mult, _) = activity(a)?;
    let age = age as f64;
    let mifflin = 10.0 * w + 6.25 * h - 5.0 * age + if male { 5.0 } else { -161.0 };
    let harris = if male {
        13.397 * w + 4.799 * h - 5.677 * age + 88.362
    } else {
        9.247 * w + 3.098 * h - 4.330 * age + 447.593
    };
    let tdee = mifflin * mult;
    Ok(format!(
        "{}  {w:.1} kg, {h:.1} cm, {age} years, {}, activity {level} (×{mult})\n\nBMR\n  Mifflin-St Jeor: {mifflin:.0} kcal/day (preferred)\n  Harris-Benedict: {harris:.0} kcal/day\n\nTDEE (Mifflin × activity): {tdee:.0} kcal/day\n\nTARGETS\n  Lose ~0.5 kg/week: {:.0} kcal/day\n  Maintain:          {tdee:.0} kcal/day\n  Gain ~0.5 kg/week: {:.0} kcal/day{DISCLAIMER}",
        heading("BMR / TDEE"),
        if male { "male" } else { "female" },
        (tdee - 500.0).max(if male { 1500.0 } else { 1200.0 }),
        tdee + 500.0
    ))
}

fn macros(_: &Ctx, a: &Args) -> Result<String> {
    let cal = a.f64("calories")?;
    if cal <= 0.0 {
        bail!("calories must be positive");
    }
    let goal = a
        .str("goal")?
        .trim()
        .to_lowercase()
        .replace([' ', '-'], "_");
    let (p, c, f) = match goal.as_str() {
        "maintenance" => (30.0, 40.0, 30.0),
        "weight_loss" | "cut" => (40.0, 25.0, 35.0),
        "muscle_gain" | "bulk" => (30.0, 45.0, 25.0),
        "keto" => (20.0, 5.0, 75.0),
        "balanced" => (25.0, 50.0, 25.0),
        _ => bail!("goal must be maintenance, weight_loss, muscle_gain, keto or balanced"),
    };
    let g = |pct: f64, kcal_per_g: f64| (cal * pct / 100.0, cal * pct / 100.0 / kcal_per_g);
    let ((pk, pg), (ck, cg), (fk, fg)) = (g(p, 4.0), g(c, 4.0), g(f, 9.0));
    Ok(format!(
        "{}  {cal:.0} kcal/day, goal {goal} — protein/carbs/fat {p}/{c}/{f}%\n\n  Protein:       {pg:.0} g ({pk:.0} kcal)\n  Carbohydrates: {cg:.0} g ({ck:.0} kcal)\n  Fat:           {fg:.0} g ({fk:.0} kcal){DISCLAIMER}",
        heading("Macronutrient Targets")
    ))
}

fn hr_zones(_: &Ctx, a: &Args) -> Result<String> {
    let age = a.i64("age")?;
    if !(1..=120).contains(&age) {
        bail!("age must be between 1 and 120");
    }
    let rhr = a
        .opt_i64("resting_heart_rate")?
        .filter(|r| *r > 20 && *r < 150)
        .unwrap_or(70) as f64;
    let max = 208.0 - 0.7 * age as f64;
    let reserve = max - rhr;
    let mut s = heading("Heart-Rate Zones (Karvonen)")
        + &format!(
            "  Age {age}, resting {rhr:.0} bpm\n  Max HR: {max:.0} bpm (Tanaka; 220 − age gives {})\n  Reserve: {reserve:.0} bpm\n\n",
            220 - age
        );
    for (name, lo, hi) in [
        ("Zone 1 – recovery", 0.5, 0.6),
        ("Zone 2 – endurance/fat burn", 0.6, 0.7),
        ("Zone 3 – aerobic", 0.7, 0.8),
        ("Zone 4 – threshold", 0.8, 0.9),
        ("Zone 5 – maximum", 0.9, 1.0),
    ] {
        s += &format!(
            "  {name:<28} {:>3.0} – {:>3.0} bpm ({:.0}–{:.0}%)\n",
            rhr + reserve * lo,
            rhr + reserve * hi,
            lo * 100.0,
            hi * 100.0
        );
    }
    Ok(s.trim_end().to_string() + DISCLAIMER)
}

fn hydration(_: &Ctx, a: &Args) -> Result<String> {
    let w = a.f64("weight_kg")?;
    if w <= 0.0 {
        bail!("weight must be positive");
    }
    let (level, _, af) = activity(a)?;
    let climate = a
        .opt_str("climate")
        .unwrap_or_else(|| "temperate".into())
        .trim()
        .to_lowercase();
    let cf = match climate.as_str() {
        "temperate" | "mild" => 1.0,
        "hot" | "humid" => 1.2,
        "cold" => 1.1,
        _ => bail!("climate must be temperate, hot or cold"),
    };
    let ml = w * 33.0 * af * cf;
    Ok(format!(
        "{}  {w:.1} kg, activity {level} (×{af}), climate {climate} (×{cf})\n\n  Total: {:.2} L/day ({ml:.0} mL, about {:.0} cups)\n  About {:.0} mL per waking hour\n  Includes water from food (~20%).{DISCLAIMER}",
        heading("Daily Water Intake"),
        ml / 1000.0,
        ml / 240.0,
        ml / 16.0
    ))
}

fn body_fat(_: &Ctx, a: &Args) -> Result<String> {
    let male = is_male(a)?;
    let (waist, neck, h) = (a.f64("waist_cm")?, a.f64("neck_cm")?, a.f64("height_cm")?);
    if waist <= 0.0 || neck <= 0.0 || h <= 0.0 {
        bail!("measurements must be positive");
    }
    // US Navy method, metric form (Hodgdon & Beckett).
    let bf = if male {
        if waist <= neck {
            bail!("waist must be larger than neck");
        }
        495.0 / (1.0324 - 0.19077 * (waist - neck).log10() + 0.15456 * h.log10()) - 450.0
    } else {
        let hip = a
            .opt_f64("hip_cm")?
            .filter(|x| *x > 0.0)
            .ok_or_else(|| anyhow::anyhow!("hip_cm is required for women"))?;
        if waist + hip <= neck {
            bail!("waist + hip must be larger than neck");
        }
        495.0 / (1.29579 - 0.35004 * (waist + hip - neck).log10() + 0.22100 * h.log10()) - 450.0
    }
    .max(2.0);
    let cat = match (male, bf) {
        (true, b) if b < 6.0 => "Essential fat",
        (true, b) if b < 14.0 => "Athletic",
        (true, b) if b < 18.0 => "Fit",
        (true, b) if b < 25.0 => "Average",
        (true, _) => "Above average (obese range)",
        (false, b) if b < 14.0 => "Essential fat",
        (false, b) if b < 21.0 => "Athletic",
        (false, b) if b < 25.0 => "Fit",
        (false, b) if b < 32.0 => "Average",
        (false, _) => "Above average (obese range)",
    };
    let mut s = heading("Body Fat (US Navy method)")
        + &format!("  Body fat: {bf:.1}%\n  Category: {cat}\n");
    if let Some(w) = a.opt_f64("weight_kg")? {
        s += &format!(
            "  Fat mass: {:.1} kg\n  Lean mass: {:.1} kg\n",
            w * bf / 100.0,
            w * (1.0 - bf / 100.0)
        );
    }
    s += "  Typical accuracy ±3–4 percentage points.";
    Ok(s + DISCLAIMER)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: serde_json::Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn health() {
        assert!(run(bmi, json!({"weight_kg": 70, "height_cm": 175})).contains("BMI: 22.9"));
        assert!(
            run(
                bmr,
                json!({"weight_kg": 70, "height_cm": 175, "age": 30, "sex": "male"})
            )
            .contains("Mifflin-St Jeor: 1649")
        );
        // 85/38/178 cm ≈ 33.5/15/70 in → ~16.5% by the inch formula.
        let b = run(
            body_fat,
            json!({"sex": "male", "waist_cm": 85, "neck_cm": 38, "height_cm": 178, "weight_kg": 80}),
        );
        assert!(b.contains("Body fat: 16."), "{b}");
    }
}
