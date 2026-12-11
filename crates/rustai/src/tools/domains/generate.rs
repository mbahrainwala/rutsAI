//! Test data: lorem ipsum, fake identities, typed datasets, random values, sequences (DataGeneratorTool).
//! Fake records use reserved/fictional ranges (example.com mail, 555-01xx phones) so they never
//! collide with real people.

use anyhow::{Result, anyhow, bail};
use chrono::{Duration, NaiveDate, NaiveDateTime};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde_json::{Map, Value, json};

use super::datetime::{parse_date, parse_naive};
use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_sig, opt, req};

const LOREM: &[&str] = &[
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
    "elit",
    "sed",
    "do",
    "eiusmod",
    "tempor",
    "incididunt",
    "ut",
    "labore",
    "et",
    "dolore",
    "magna",
    "aliqua",
    "enim",
    "ad",
    "minim",
    "veniam",
    "quis",
    "nostrud",
    "exercitation",
    "ullamco",
    "laboris",
    "nisi",
    "aliquip",
    "ex",
    "ea",
    "commodo",
    "consequat",
    "duis",
    "aute",
    "irure",
    "in",
    "reprehenderit",
    "voluptate",
    "velit",
    "esse",
    "cillum",
    "fugiat",
    "nulla",
    "pariatur",
    "excepteur",
    "sint",
    "occaecat",
    "cupidatat",
    "non",
    "proident",
    "sunt",
    "culpa",
    "qui",
    "officia",
    "deserunt",
    "mollit",
    "anim",
    "id",
    "est",
    "laborum",
    "praesent",
    "viverra",
    "mauris",
    "vitae",
    "ultricies",
    "leo",
    "integer",
    "malesuada",
    "nunc",
    "vel",
    "risus",
    "feugiat",
    "pretium",
    "nibh",
];
const FIRST: &[&str] = &[
    "James",
    "Mary",
    "Robert",
    "Patricia",
    "John",
    "Jennifer",
    "Michael",
    "Linda",
    "David",
    "Elizabeth",
    "William",
    "Barbara",
    "Richard",
    "Susan",
    "Joseph",
    "Jessica",
    "Thomas",
    "Sarah",
    "Carlos",
    "Maria",
    "Wei",
    "Mei",
    "Arjun",
    "Priya",
    "Omar",
    "Fatima",
    "Hiroshi",
    "Yuki",
    "Liam",
    "Emma",
    "Noah",
    "Olivia",
    "Mateo",
    "Sofia",
    "Kwame",
    "Amara",
    "Ivan",
    "Elena",
    "Ahmed",
    "Aisha",
];
const LAST: &[&str] = &[
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Wilson",
    "Anderson",
    "Thomas",
    "Taylor",
    "Moore",
    "Lee",
    "Chen",
    "Wang",
    "Patel",
    "Singh",
    "Khan",
    "Ali",
    "Tanaka",
    "Sato",
    "Kim",
    "Park",
    "Nguyen",
    "Okafor",
    "Mensah",
    "Ivanova",
    "Novak",
    "Rossi",
    "Muller",
    "Dubois",
    "Silva",
    "Cohen",
];
const STREETS: &[&str] = &[
    "Maple",
    "Oak",
    "Cedar",
    "Pine",
    "Elm",
    "Washington",
    "Lake",
    "Hill",
    "Park",
    "Main",
    "Sunset",
    "River",
    "Highland",
    "Forest",
    "Meadow",
    "Willow",
];
const STREET_TYPES: &[&str] = &["St", "Ave", "Rd", "Blvd", "Ln", "Dr", "Ct", "Way"];
const CITIES: &[(&str, &str)] = &[
    ("Springfield", "IL"),
    ("Riverside", "CA"),
    ("Franklin", "TN"),
    ("Greenville", "SC"),
    ("Madison", "WI"),
    ("Georgetown", "TX"),
    ("Salem", "OR"),
    ("Fairview", "NJ"),
    ("Clinton", "MA"),
    ("Arlington", "VA"),
    ("Ashland", "OH"),
    ("Burlington", "VT"),
    ("Dover", "DE"),
    ("Kingston", "NY"),
    ("Milton", "FL"),
    ("Oxford", "MS"),
];
const CO_A: &[&str] = &[
    "Acme",
    "Globex",
    "Initech",
    "Umbrella",
    "Stark",
    "Wayne",
    "Vandelay",
    "Hooli",
    "Pied Piper",
    "Soylent",
    "Cyberdyne",
    "Tyrell",
    "Wonka",
    "Gringotts",
    "Aperture",
    "Oceanic",
];
const CO_B: &[&str] = &[
    "Corp",
    "Inc",
    "LLC",
    "Industries",
    "Labs",
    "Group",
    "Systems",
    "Holdings",
    "Partners",
    "Solutions",
];
const JOBS: &[&str] = &[
    "Software Engineer",
    "Product Manager",
    "Data Analyst",
    "Accountant",
    "Nurse",
    "Teacher",
    "Graphic Designer",
    "Sales Representative",
    "Marketing Manager",
    "Mechanical Engineer",
    "HR Specialist",
    "Customer Support Agent",
    "Operations Manager",
    "Financial Analyst",
    "Project Coordinator",
    "Research Scientist",
    "UX Designer",
    "DevOps Engineer",
    "Pharmacist",
    "Architect",
];
const WORDS: &[&str] = &[
    "alpha", "bravo", "cobalt", "delta", "ember", "falcon", "garnet", "harbor", "indigo", "jasper",
    "kepler", "lumen", "mosaic", "nova", "onyx", "prism", "quartz", "raven", "sierra", "tango",
];

fn rng(a: &Args) -> Result<StdRng> {
    Ok(match a.opt_i64("seed")? {
        Some(s) => StdRng::seed_from_u64(s as u64),
        None => StdRng::seed_from_u64(rand::random()),
    })
}

fn pick<'a, T>(r: &mut StdRng, xs: &'a [T]) -> &'a T {
    &xs[r.random_range(0..xs.len())]
}

fn seed_param() -> crate::tools::Param {
    opt("seed", Ty::Int, "seed for reproducible output")
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "generate_lorem_ipsum",
            group: "generate",
            description: "Placeholder lorem ipsum text: words, sentences or paragraphs.",
            keywords: "lorem ipsum placeholder filler dummy text",
            params: vec![
                req("type", Ty::Str, "unit").one_of(&["words", "sentences", "paragraphs"]),
                req(
                    "count",
                    Ty::Int,
                    "how many (words ≤ 2000, sentences ≤ 200, paragraphs ≤ 50)",
                ),
                seed_param(),
            ],
            access: Access::Pure,
            run: lorem,
        },
        Tool {
            name: "generate_fake_data",
            group: "generate",
            description: "Fake identity records for testing: name, email, phone, address, company, job_title, username, date_of_birth (as text, csv or json). Uses example.com and 555-01xx numbers.",
            keywords: "fake data test users dummy records mock names emails addresses sample people",
            params: vec![
                req("count", Ty::Int, "records (1–200)"),
                opt("fields", Ty::Str, "comma-separated fields (default all)"),
                opt("format", Ty::Str, "output").one_of(&["text", "csv", "json"]),
                seed_param(),
            ],
            access: Access::Pure,
            run: fake_data,
        },
        Tool {
            name: "generate_test_dataset",
            group: "generate",
            description: "Typed test table from column specs 'name:type[:min-max]'. Types: int, float, string, bool, date, email, name, uuid, enum (enum:a|b|c), id (sequential). Output csv, json or sql_insert.",
            keywords: "test dataset generate table columns csv json sql insert mock rows",
            params: vec![
                req(
                    "columns",
                    Ty::Str,
                    "e.g. id:id,age:int:18-65,salary:float:30000-120000,dept:enum:eng|ops,hired:date:2020-2024",
                ),
                req("rows", Ty::Int, "rows (1–1000)"),
                opt("format", Ty::Str, "output").one_of(&["csv", "json", "sql_insert"]),
                opt(
                    "tableName",
                    Ty::Str,
                    "table for sql_insert (default test_data)",
                ),
                seed_param(),
            ],
            access: Access::Pure,
            run: dataset,
        },
        Tool {
            name: "generate_random",
            group: "generate",
            description: "Random values: int, float, normal, string, hex, alphanumeric, date, time, datetime, color, ipv4, ipv6, mac_address, uuid, bool, dice (e.g. min=3 max=6 → 3d6), pick (from a comma list in 'min').",
            keywords: "random number generate dice roll pick random int float date color ip uuid coin flip",
            params: vec![
                req("type", Ty::Str, "kind of value"),
                opt("count", Ty::Int, "how many (1–1000, default 1)"),
                opt(
                    "min",
                    Ty::Str,
                    "minimum / start date / mean (normal) / list for pick / number of dice",
                ),
                opt(
                    "max",
                    Ty::Str,
                    "maximum / end date / std dev (normal) / sides of dice",
                ),
                opt("length", Ty::Int, "string length (default 10)"),
                seed_param(),
            ],
            access: Access::Pure,
            run: random,
        },
        Tool {
            name: "generate_sequence",
            group: "generate",
            description: "Sequences: arithmetic, geometric, fibonacci, primes, squares, dates (step days), months, timestamps (step minutes), ids (prefix + zero-padded counter).",
            keywords: "sequence generate series arithmetic geometric fibonacci primes dates ids numbering",
            params: vec![
                req("type", Ty::Str, "kind").one_of(&[
                    "arithmetic",
                    "geometric",
                    "fibonacci",
                    "primes",
                    "squares",
                    "dates",
                    "months",
                    "timestamps",
                    "ids",
                ]),
                opt(
                    "start",
                    Ty::Str,
                    "start value / date / datetime / id prefix",
                ),
                opt(
                    "step",
                    Ty::Str,
                    "step / ratio / days / minutes / first id number",
                ),
                req("count", Ty::Int, "elements (1–1000)"),
            ],
            access: Access::Pure,
            run: sequence,
        },
    ]
}

fn sentence(r: &mut StdRng) -> String {
    let n = r.random_range(6..16);
    let mut w: Vec<String> = (0..n).map(|_| pick(r, LOREM).to_string()).collect();
    if n > 9 && r.random_bool(0.4) {
        let k = r.random_range(3..n - 3);
        w[k].push(',');
    }
    let mut s = w.join(" ");
    s[..1].make_ascii_uppercase();
    s + "."
}

fn lorem(_: &Ctx, a: &Args) -> Result<String> {
    let mut r = rng(a)?;
    let n = a.i64("count")?.max(1) as usize;
    let kind = a.str("type")?.to_lowercase();
    let out = match kind.trim_end_matches('s') {
        "word" => {
            let n = n.min(2000);
            let mut w: Vec<&str> = vec!["lorem", "ipsum", "dolor", "sit", "amet"]
                .into_iter()
                .take(n)
                .collect();
            while w.len() < n {
                w.push(pick(&mut r, LOREM));
            }
            w.join(" ")
        }
        "sentence" => (0..n.min(200))
            .map(|_| sentence(&mut r))
            .collect::<Vec<_>>()
            .join(" "),
        "paragraph" => (0..n.min(50))
            .map(|i| {
                let k = r.random_range(4..8);
                let p = (0..k)
                    .map(|_| sentence(&mut r))
                    .collect::<Vec<_>>()
                    .join(" ");
                if i == 0 {
                    format!(
                        "Lorem ipsum dolor sit amet, {}",
                        p[..1].to_lowercase() + &p[1..]
                    )
                } else {
                    p
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => bail!("type must be words, sentences or paragraphs"),
    };
    Ok(out)
}

const FAKE_FIELDS: &[&str] = &[
    "name",
    "email",
    "phone",
    "address",
    "company",
    "job_title",
    "username",
    "date_of_birth",
];

fn person(r: &mut StdRng, fields: &[String]) -> Map<String, Value> {
    let first = *pick(r, FIRST);
    let last = *pick(r, LAST);
    let user = format!(
        "{}{}{}",
        first.to_lowercase(),
        [".", "_", ""][r.random_range(0..3)],
        last.to_lowercase()
    ) + &if r.random_bool(0.5) {
        r.random_range(1..100).to_string()
    } else {
        String::new()
    };
    let (city, st) = *pick(r, CITIES);
    let mut m = Map::new();
    for f in fields {
        let v = match f.as_str() {
            "name" => json!(format!("{first} {last}")),
            "first_name" => json!(first),
            "last_name" => json!(last),
            "email" => json!(format!(
                "{user}@{}",
                ["example.com", "example.org", "example.net", "mail.test"][r.random_range(0..4)]
            )),
            "phone" => json!(format!(
                "({}) 555-01{:02}",
                r.random_range(201..990),
                r.random_range(0..100)
            )),
            "address" => json!(format!(
                "{} {} {}, {city}, {st} {:05}",
                r.random_range(10..9999),
                pick(r, STREETS),
                pick(r, STREET_TYPES),
                r.random_range(10000..99999)
            )),
            "company" => json!(format!("{} {}", pick(r, CO_A), pick(r, CO_B))),
            "job_title" | "job" => json!(pick(r, JOBS)),
            "username" => json!(user.replace('.', "_")),
            "date_of_birth" | "dob" | "birthday" => {
                let d = NaiveDate::from_ymd_opt(1950, 1, 1).unwrap()
                    + Duration::days(r.random_range(0..(55 * 365)));
                json!(d.format("%Y-%m-%d").to_string())
            }
            _ => continue,
        };
        m.insert(f.clone(), v);
    }
    m
}

fn render(
    rows: &[Map<String, Value>],
    cols: &[String],
    format: &str,
    table: &str,
) -> Result<String> {
    Ok(match format {
        "json" => serde_json::to_string_pretty(&rows)?,
        "sql_insert" | "sql" => {
            let q = |v: &Value| match v {
                Value::Null => "NULL".into(),
                Value::Bool(b) => {
                    if *b {
                        "TRUE".into()
                    } else {
                        "FALSE".into()
                    }
                }
                Value::Number(n) => n.to_string(),
                Value::String(s) => format!("'{}'", s.replace('\'', "''")),
                other => format!("'{}'", other.to_string().replace('\'', "''")),
            };
            let mut s = format!("INSERT INTO {table} ({}) VALUES\n", cols.join(", "));
            s += &rows
                .iter()
                .map(|r| {
                    format!(
                        "  ({})",
                        cols.iter()
                            .map(|c| q(r.get(c).unwrap_or(&Value::Null)))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })
                .collect::<Vec<_>>()
                .join(",\n");
            s + ";"
        }
        "csv" => {
            let mut w = csv::Writer::from_writer(Vec::new());
            w.write_record(cols)?;
            for r in rows {
                w.write_record(cols.iter().map(|c| match r.get(c) {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Null) | None => String::new(),
                    Some(v) => v.to_string(),
                }))?;
            }
            String::from_utf8(w.into_inner()?)?
        }
        _ => rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                format!(
                    "#{}\n{}",
                    i + 1,
                    cols.iter()
                        .map(|c| format!(
                            "  {c}: {}",
                            r.get(c)
                                .map(|v| v.as_str().map(String::from).unwrap_or(v.to_string()))
                                .unwrap_or_default()
                        ))
                        .collect::<Vec<_>>()
                        .join("\n")
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
    })
}

fn fake_data(_: &Ctx, a: &Args) -> Result<String> {
    let mut r = rng(a)?;
    let n = a.i64("count")?;
    if !(1..=200).contains(&n) {
        bail!("count must be 1–200");
    }
    let fields: Vec<String> = match a
        .opt_str("fields")
        .filter(|f| !f.trim().is_empty() && f.trim() != "all")
    {
        Some(f) => f
            .split(',')
            .map(|x| x.trim().to_lowercase().replace(' ', "_"))
            .filter(|x| !x.is_empty())
            .collect(),
        None => FAKE_FIELDS.iter().map(|s| s.to_string()).collect(),
    };
    let bad: Vec<&String> = fields
        .iter()
        .filter(|f| {
            !FAKE_FIELDS.contains(&f.as_str())
                && !["first_name", "last_name", "job", "dob", "birthday"].contains(&f.as_str())
        })
        .collect();
    if !bad.is_empty() {
        bail!(
            "unknown field(s): {:?}. Available: {}",
            bad,
            FAKE_FIELDS.join(", ")
        );
    }
    let rows: Vec<_> = (0..n).map(|_| person(&mut r, &fields)).collect();
    let format = a
        .opt_str("format")
        .unwrap_or_else(|| "text".into())
        .to_lowercase();
    Ok(heading(&format!("{n} Fake Record(s)")) + &render(&rows, &fields, &format, "people")?)
}

struct Col {
    name: String,
    kind: String,
    lo: Option<String>,
    hi: Option<String>,
    options: Vec<String>,
}

fn parse_cols(spec: &str) -> Result<Vec<Col>> {
    spec.split(',')
        .filter(|c| !c.trim().is_empty())
        .map(|c| {
            let mut p = c.trim().splitn(3, ':');
            let name = p.next().unwrap().trim().to_string();
            let kind = p.next().unwrap_or("string").trim().to_lowercase();
            let range = p.next().map(|x| x.trim().to_string());
            let (lo, hi, options) = match (&kind[..], range) {
                ("enum", Some(r)) => (
                    None,
                    None,
                    r.split('|').map(|x| x.trim().to_string()).collect(),
                ),
                (_, Some(r)) => {
                    // "18-65", "-5-5", "2020-01-01..2024-12-31", "2020-2024"
                    let (x, y) = if let Some((x, y)) = r.split_once("..") {
                        (x.to_string(), y.to_string())
                    } else {
                        let idx = r
                            .char_indices()
                            .skip(1)
                            .filter(|(_, ch)| *ch == '-')
                            .map(|(i, _)| i)
                            .collect::<Vec<_>>();
                        let mid = if kind == "date" && idx.len() == 5 {
                            idx[2]
                        } else {
                            *idx.first()
                                .ok_or_else(|| anyhow!("range '{r}' needs min-max"))?
                        };
                        (r[..mid].to_string(), r[mid + 1..].to_string())
                    };
                    (Some(x), Some(y), vec![])
                }
                _ => (None, None, vec![]),
            };
            if ![
                "int", "integer", "float", "double", "decimal", "string", "text", "bool",
                "boolean", "date", "email", "name", "uuid", "enum", "id", "word",
            ]
            .contains(&kind.as_str())
            {
                bail!("column '{name}': unknown type '{kind}'");
            }
            if kind == "enum" && options.is_empty() {
                bail!("column '{name}': enum needs options like enum:red|green|blue");
            }
            Ok(Col {
                name,
                kind,
                lo,
                hi,
                options,
            })
        })
        .collect()
}

fn date_bound(s: &str, end: bool) -> Result<NaiveDate> {
    if let Ok(y) = s.trim().parse::<i32>() {
        return NaiveDate::from_ymd_opt(y, if end { 12 } else { 1 }, if end { 31 } else { 1 })
            .ok_or_else(|| anyhow!("bad year {y}"));
    }
    parse_date(s)
}

fn cell(r: &mut StdRng, c: &Col, row: usize) -> Result<Value> {
    let num = |s: &Option<String>, d: f64| -> Result<f64> {
        s.as_ref()
            .map(|x| {
                x.trim()
                    .parse::<f64>()
                    .map_err(|_| anyhow!("column '{}': '{x}' is not a number", c.name))
            })
            .transpose()
            .map(|v| v.unwrap_or(d))
    };
    Ok(match c.kind.as_str() {
        "id" => json!(row + num(&c.lo, 1.0)? as usize),
        "int" | "integer" => {
            let (lo, hi) = (num(&c.lo, 0.0)? as i64, num(&c.hi, 1000.0)? as i64);
            if lo > hi {
                bail!("column '{}': min > max", c.name);
            }
            json!(r.random_range(lo..=hi))
        }
        "float" | "double" | "decimal" => {
            let (lo, hi) = (num(&c.lo, 0.0)?, num(&c.hi, 1000.0)?);
            if lo > hi {
                bail!("column '{}': min > max", c.name);
            }
            json!((r.random_range(lo..=hi) * 100.0).round() / 100.0)
        }
        "bool" | "boolean" => json!(r.random_bool(0.5)),
        "date" => {
            let lo = date_bound(c.lo.as_deref().unwrap_or("2020"), false)?;
            let hi = date_bound(c.hi.as_deref().unwrap_or("2025"), true)?;
            let span = (hi - lo).num_days().max(0);
            json!(
                (lo + Duration::days(r.random_range(0..=span)))
                    .format("%Y-%m-%d")
                    .to_string()
            )
        }
        "email" => json!(format!(
            "{}.{}{}@example.com",
            pick(r, FIRST).to_lowercase(),
            pick(r, LAST).to_lowercase(),
            r.random_range(1..100)
        )),
        "name" => json!(format!("{} {}", pick(r, FIRST), pick(r, LAST))),
        "uuid" => json!(
            uuid::Builder::from_random_bytes(r.random())
                .into_uuid()
                .to_string()
        ),
        "enum" => json!(pick(r, &c.options)),
        "word" => json!(pick(r, WORDS)),
        _ => {
            let len = num(&c.hi, 0.0)? as usize;
            if len > 0 {
                json!(
                    (0..len)
                        .map(|_| (b'a' + r.random_range(0..26u8)) as char)
                        .collect::<String>()
                )
            } else {
                json!(format!("{} {}", pick(r, WORDS), pick(r, LOREM)))
            }
        }
    })
}

fn dataset(_: &Ctx, a: &Args) -> Result<String> {
    let mut r = rng(a)?;
    let n = a.i64("rows")?;
    if !(1..=1000).contains(&n) {
        bail!("rows must be 1–1000");
    }
    let cols = parse_cols(&a.str("columns")?)?;
    if cols.is_empty() {
        bail!("no columns given");
    }
    let mut rows = Vec::new();
    for i in 0..n as usize {
        let mut m = Map::new();
        for c in &cols {
            m.insert(c.name.clone(), cell(&mut r, c, i)?);
        }
        rows.push(m);
    }
    let names: Vec<String> = cols.iter().map(|c| c.name.clone()).collect();
    let format = a
        .opt_str("format")
        .unwrap_or_else(|| "csv".into())
        .to_lowercase();
    let table = a.opt_str("tableName").unwrap_or_else(|| "test_data".into());
    if !table
        .chars()
        .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
    {
        bail!("tableName may only contain letters, digits, _ and .");
    }
    Ok(heading(&format!("Test Dataset ({n} rows)")) + &render(&rows, &names, &format, &table)?)
}

fn random(_: &Ctx, a: &Args) -> Result<String> {
    let mut r = rng(a)?;
    let kind = a.str("type")?.trim().to_lowercase();
    let n = a.opt_i64("count")?.unwrap_or(1).clamp(1, 1000) as usize;
    let min = a.opt_str("min");
    let max = a.opt_str("max");
    let len = a.opt_i64("length")?.unwrap_or(10).clamp(1, 4096) as usize;
    let f = |s: &Option<String>, d: f64| -> Result<f64> {
        s.as_ref()
            .filter(|x| !x.trim().is_empty())
            .map(|x| {
                x.trim()
                    .parse::<f64>()
                    .map_err(|_| anyhow!("'{x}' is not a number"))
            })
            .transpose()
            .map(|v| v.unwrap_or(d))
    };
    let chars = |r: &mut StdRng, set: &[u8]| -> String {
        (0..len)
            .map(|_| set[r.random_range(0..set.len())] as char)
            .collect()
    };
    let mut vals: Vec<String> = Vec::new();
    let mut extra = String::new();
    for _ in 0..n {
        let v = match kind.as_str() {
            "int" | "integer" | "number" => {
                let (lo, hi) = (f(&min, 1.0)? as i64, f(&max, 100.0)? as i64);
                if lo > hi {
                    bail!("min > max");
                }
                r.random_range(lo..=hi).to_string()
            }
            "float" | "decimal" => {
                let (lo, hi) = (f(&min, 0.0)?, f(&max, 1.0)?);
                if lo > hi {
                    bail!("min > max");
                }
                fmt_sig(r.random_range(lo..=hi), 6)
            }
            "normal" | "gaussian" => {
                let (mu, sd) = (f(&min, 0.0)?, f(&max, 1.0)?);
                // Box–Muller
                let (u1, u2): (f64, f64) = (r.random_range(f64::EPSILON..1.0), r.random());
                fmt_sig(
                    mu + sd * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos(),
                    6,
                )
            }
            "bool" | "boolean" | "coin" => {
                if kind == "coin" {
                    if r.random_bool(0.5) {
                        "heads".into()
                    } else {
                        "tails".into()
                    }
                } else {
                    r.random_bool(0.5).to_string()
                }
            }
            "dice" | "die" => {
                let (k, sides) = (
                    f(&min, 1.0)?.clamp(1.0, 100.0) as u32,
                    f(&max, 6.0)?.clamp(2.0, 1000.0) as u32,
                );
                let rolls: Vec<u32> = (0..k).map(|_| r.random_range(1..=sides)).collect();
                format!("{}d{sides}: {:?} = {}", k, rolls, rolls.iter().sum::<u32>())
            }
            "pick" | "choice" => {
                let list: Vec<String> = min
                    .as_deref()
                    .unwrap_or("")
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if list.is_empty() {
                    bail!("pick needs a comma-separated list in 'min'");
                }
                pick(&mut r, &list).clone()
            }
            "string" | "letters" => chars(
                &mut r,
                b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
            ),
            "alphanumeric" => chars(
                &mut r,
                b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            ),
            "hex" => chars(&mut r, b"0123456789abcdef"),
            "date" => {
                let lo = date_bound(min.as_deref().unwrap_or("2000-01-01"), false)?;
                let hi = date_bound(max.as_deref().unwrap_or("2030-12-31"), true)?;
                if hi < lo {
                    bail!("end date before start");
                }
                (lo + Duration::days(r.random_range(0..=(hi - lo).num_days())))
                    .format("%Y-%m-%d")
                    .to_string()
            }
            "time" => format!(
                "{:02}:{:02}:{:02}",
                r.random_range(0..24),
                r.random_range(0..60),
                r.random_range(0..60)
            ),
            "datetime" | "timestamp" => {
                let lo = date_bound(min.as_deref().unwrap_or("2020"), false)?
                    .and_hms_opt(0, 0, 0)
                    .unwrap();
                let hi = date_bound(max.as_deref().unwrap_or("2025"), true)?
                    .and_hms_opt(23, 59, 59)
                    .unwrap();
                (lo + Duration::seconds(r.random_range(0..=(hi - lo).num_seconds().max(0))))
                    .format("%Y-%m-%dT%H:%M:%S")
                    .to_string()
            }
            "color" | "colour" => format!("#{:06X}", r.random_range(0..0x1000000u32)),
            "ipv4" | "ip" => format!(
                "{}.{}.{}.{}",
                r.random_range(1..224u8),
                r.random::<u8>(),
                r.random::<u8>(),
                r.random_range(1..255u8)
            ),
            "ipv6" => (0..8)
                .map(|_| format!("{:x}", r.random::<u16>()))
                .collect::<Vec<_>>()
                .join(":"),
            "mac" | "mac_address" => {
                let mut b: [u8; 6] = r.random();
                b[0] = (b[0] | 0x02) & 0xFE; // locally administered, unicast
                b.iter()
                    .map(|x| format!("{x:02X}"))
                    .collect::<Vec<_>>()
                    .join(":")
            }
            "uuid" => uuid::Builder::from_random_bytes(r.random())
                .into_uuid()
                .to_string(),
            _ => bail!(
                "unknown type '{kind}'. Use int, float, normal, string, hex, alphanumeric, date, time, datetime, color, ipv4, ipv6, mac_address, uuid, bool, coin, dice, pick"
            ),
        };
        vals.push(v);
    }
    if n > 1
        && [
            "int", "integer", "number", "float", "decimal", "normal", "gaussian",
        ]
        .contains(&kind.as_str())
    {
        let xs: Vec<f64> = vals.iter().filter_map(|v| v.parse().ok()).collect();
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        extra = format!(
            "\n\nmin {} · max {} · mean {}",
            fmt_sig(xs.iter().cloned().fold(f64::MAX, f64::min), 6),
            fmt_sig(xs.iter().cloned().fold(f64::MIN, f64::max), 6),
            fmt_sig(mean, 6)
        );
    }
    Ok(format!(
        "{}{}{extra}",
        heading(&format!("Random {kind}")),
        vals.join(if vals.iter().any(|v| v.len() > 20) || n <= 20 {
            "\n"
        } else {
            ", "
        })
    ))
}

fn sequence(_: &Ctx, a: &Args) -> Result<String> {
    let kind = a.str("type")?.trim().to_lowercase();
    let n = a.i64("count")?;
    if !(1..=1000).contains(&n) {
        bail!("count must be 1–1000");
    }
    let n = n as usize;
    let start = a.opt_str("start").filter(|s| !s.trim().is_empty());
    let step = a.opt_str("step").filter(|s| !s.trim().is_empty());
    let num = |s: &Option<String>, d: f64| -> Result<f64> {
        s.as_ref()
            .map(|x| {
                x.trim()
                    .parse::<f64>()
                    .map_err(|_| anyhow!("'{x}' is not a number"))
            })
            .transpose()
            .map(|v| v.unwrap_or(d))
    };
    let vals: Vec<String> = match kind.as_str() {
        "arithmetic" | "linear" => {
            let (s, d) = (num(&start, 1.0)?, num(&step, 1.0)?);
            (0..n).map(|i| fmt_sig(s + d * i as f64, 12)).collect()
        }
        "geometric" => {
            let (s, q) = (num(&start, 1.0)?, num(&step, 2.0)?);
            (0..n).map(|i| fmt_sig(s * q.powi(i as i32), 12)).collect()
        }
        "fibonacci" => {
            let mut v: Vec<u128> = vec![0, 1];
            while v.len() < n {
                let next = v[v.len() - 1]
                    .checked_add(v[v.len() - 2])
                    .ok_or_else(|| anyhow!("Fibonacci numbers overflow after {} terms", v.len()))?;
                v.push(next);
            }
            v.truncate(n);
            v.iter().map(|x| x.to_string()).collect()
        }
        "primes" => {
            let mut v = Vec::new();
            let mut k: u64 = num(&start, 2.0)?.max(2.0) as u64;
            while v.len() < n {
                if (2..)
                    .take_while(|d: &u64| d * d <= k)
                    .all(|d| !k.is_multiple_of(d))
                {
                    v.push(k.to_string());
                }
                k += 1;
            }
            v
        }
        "squares" => {
            let s = num(&start, 1.0)? as i64;
            (0..n as i64)
                .map(|i| ((s + i) * (s + i)).to_string())
                .collect()
        }
        "dates" => {
            let d0 = parse_date(start.as_deref().unwrap_or("today"))?;
            let d = num(&step, 1.0)? as i64;
            (0..n as i64)
                .map(|i| (d0 + Duration::days(d * i)).format("%Y-%m-%d").to_string())
                .collect()
        }
        "months" => {
            let d0 = parse_date(start.as_deref().unwrap_or("today"))?;
            let d = num(&step, 1.0)? as u32;
            (0..n as u32)
                .filter_map(|i| d0.checked_add_months(chrono::Months::new(d * i)))
                .map(|x| x.format("%Y-%m-%d").to_string())
                .collect()
        }
        "timestamps" => {
            let t0: NaiveDateTime = parse_naive(start.as_deref().unwrap_or("now"))?;
            let m = num(&step, 60.0)? as i64;
            (0..n as i64)
                .map(|i| {
                    (t0 + Duration::minutes(m * i))
                        .format("%Y-%m-%d %H:%M")
                        .to_string()
                })
                .collect()
        }
        "ids" => {
            let prefix = start.unwrap_or_else(|| "ID-".into());
            let first = num(&step, 1.0)? as u64;
            let width = ((first + n as u64).to_string().len()).max(4);
            (0..n as u64)
                .map(|i| format!("{prefix}{:0width$}", first + i))
                .collect()
        }
        _ => bail!("unknown type '{kind}'"),
    };
    Ok(format!(
        "{}{}",
        heading(&format!("{kind} sequence ({n})")),
        vals.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(f: fn(&Ctx, &Args) -> Result<String>, v: Value) -> String {
        f(&Ctx::test(), &Args::of(v)).unwrap()
    }

    #[test]
    fn generators() {
        let a = run(
            fake_data,
            json!({"count": 3, "fields": "name,email,phone", "format": "json", "seed": 7}),
        );
        assert_eq!(
            a,
            run(
                fake_data,
                json!({"count": 3, "fields": "name,email,phone", "format": "json", "seed": 7})
            )
        );
        assert!(a.contains("@example.") || a.contains("@mail.test"), "{a}");
        assert!(a.contains(" 555-01"), "{a}");
        let d = run(
            dataset,
            json!({"columns": "id:id,age:int:18-65,team:enum:red|blue,hired:date:2020-01-01..2020-01-31", "rows": 20, "format": "sql_insert", "seed": 1}),
        );
        assert!(
            d.contains("INSERT INTO test_data (id, age, team, hired) VALUES")
                && d.contains("(1, ")
                && d.contains("'2020-01-"),
            "{d}"
        );
        let csv = run(
            dataset,
            json!({"columns": "age:int:18-65", "rows": 200, "seed": 3}),
        );
        assert!(
            csv.lines()
                .skip(3)
                .all(|l| l.parse::<i64>().is_ok_and(|v| (18..=65).contains(&v))),
            "{csv}"
        );
        assert!(
            run(
                random,
                json!({"type": "dice", "min": "3", "max": "6", "seed": 1})
            )
            .contains("3d6")
        );
        assert!(
            run(sequence, json!({"type": "fibonacci", "count": 10}))
                .ends_with("0, 1, 1, 2, 3, 5, 8, 13, 21, 34")
        );
        assert!(run(sequence, json!({"type": "primes", "count": 5})).ends_with("2, 3, 5, 7, 11"));
        assert!(
            run(
                sequence,
                json!({"type": "ids", "start": "ORD-", "step": "98", "count": 3})
            )
            .ends_with("ORD-0098, ORD-0099, ORD-0100")
        );
        assert!(
            run(
                sequence,
                json!({"type": "months", "start": "2025-01-31", "count": 3})
            )
            .ends_with("2025-01-31, 2025-02-28, 2025-03-31")
        );
        assert_eq!(
            run(lorem, json!({"type": "words", "count": 3})),
            "lorem ipsum dolor"
        );
    }
}
