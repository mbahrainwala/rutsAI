//! Dates, times, timezones and cron (DateTimeTool + CronTool).

use std::collections::BTreeSet;

use anyhow::{Result, anyhow, bail};
use chrono::{
    DateTime, Datelike, Duration, Months, NaiveDate, NaiveDateTime, NaiveTime, TimeZone, Utc,
    Weekday,
};
use chrono_tz::Tz;

use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

/// The server's own zone.
pub fn local_tz() -> Tz {
    iana_time_zone::get_timezone()
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(Tz::UTC)
}

/// IANA name, city ("Tokyo", "new york"), or a common abbreviation.
pub fn parse_tz(s: &str) -> Result<Tz> {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("local") {
        return Ok(local_tz());
    }
    if let Ok(z) = t.parse::<Tz>() {
        return Ok(z);
    }
    let up = t.to_uppercase();
    let alias = match up.as_str() {
        "UTC" | "GMT" | "Z" | "ZULU" => "UTC",
        "EST" | "EDT" | "ET" | "EASTERN" => "America/New_York",
        "CST" | "CDT" | "CT" | "CENTRAL" => "America/Chicago",
        "MST" | "MDT" | "MT" | "MOUNTAIN" => "America/Denver",
        "PST" | "PDT" | "PT" | "PACIFIC" => "America/Los_Angeles",
        "AKST" | "AKDT" => "America/Anchorage",
        "HST" => "Pacific/Honolulu",
        "IST" => "Asia/Kolkata",
        "PKT" => "Asia/Karachi",
        "JST" => "Asia/Tokyo",
        "KST" => "Asia/Seoul",
        "SGT" => "Asia/Singapore",
        "HKT" => "Asia/Hong_Kong",
        "CET" | "CEST" => "Europe/Paris",
        "EET" | "EEST" => "Europe/Athens",
        "WET" | "WEST" => "Europe/Lisbon",
        "BST" => "Europe/London",
        "MSK" => "Europe/Moscow",
        "GST" => "Asia/Dubai",
        "AEST" | "AEDT" => "Australia/Sydney",
        "ACST" | "ACDT" => "Australia/Adelaide",
        "AWST" => "Australia/Perth",
        "NZST" | "NZDT" => "Pacific/Auckland",
        "BRT" => "America/Sao_Paulo",
        _ => "",
    };
    if !alias.is_empty() {
        return Ok(alias.parse().unwrap());
    }
    // Offsets like UTC+5:30 → Etc zones only cover whole hours; refuse fractional ones clearly.
    if let Some(off) = up.strip_prefix("UTC").or_else(|| up.strip_prefix("GMT"))
        && let Ok(h) = off.parse::<i32>()
    {
        // Etc/GMT signs are inverted.
        let name = if h == 0 {
            "Etc/GMT".to_string()
        } else {
            format!("Etc/GMT{}{}", if h > 0 { "-" } else { "+" }, h.abs())
        };
        if let Ok(z) = name.parse() {
            return Ok(z);
        }
    }
    let city = t.to_lowercase().replace(' ', "_");
    let city_aliases = [
        ("bombay", "kolkata"),
        ("mumbai", "kolkata"),
        ("delhi", "kolkata"),
        ("new_delhi", "kolkata"),
        ("bangalore", "kolkata"),
        ("beijing", "shanghai"),
        ("san_francisco", "los_angeles"),
        ("seattle", "los_angeles"),
        ("boston", "new_york"),
        ("washington", "new_york"),
        ("miami", "new_york"),
        ("dallas", "chicago"),
        ("houston", "chicago"),
        ("munich", "berlin"),
        ("frankfurt", "berlin"),
        ("barcelona", "madrid"),
        ("milan", "rome"),
        ("osaka", "tokyo"),
        ("kyoto", "tokyo"),
        ("melbourne", "melbourne"),
        ("abu_dhabi", "dubai"),
        ("riyadh", "riyadh"),
    ];
    let city = city_aliases
        .iter()
        .find(|(a, _)| *a == city)
        .map(|(_, b)| b.to_string())
        .unwrap_or(city);
    chrono_tz::TZ_VARIANTS
        .iter()
        .find(|z| z.name().rsplit('/').next().is_some_and(|c| c.eq_ignore_ascii_case(&city)))
        .copied()
        .ok_or_else(|| anyhow!("unknown timezone '{t}'; use an IANA name like America/New_York, Europe/London, Asia/Tokyo"))
}

/// Date-time in several common formats; date-only means midnight. "now" is accepted.
pub fn parse_naive(s: &str) -> Result<NaiveDateTime> {
    let t = s.trim().trim_end_matches('Z');
    if t.eq_ignore_ascii_case("now") {
        return Ok(Utc::now().naive_utc());
    }
    for f in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %I:%M %p",
        "%Y-%m-%d %I:%M%p",
        "%Y/%m/%d %H:%M",
    ] {
        if let Ok(d) = NaiveDateTime::parse_from_str(t, f) {
            return Ok(d);
        }
    }
    parse_date(t).map(|d| d.and_time(NaiveTime::MIN))
}

pub fn parse_date(s: &str) -> Result<NaiveDate> {
    let t = s.trim();
    let today = Utc::now().with_timezone(&local_tz()).date_naive();
    match t.to_lowercase().as_str() {
        "today" | "now" => return Ok(today),
        "tomorrow" => return Ok(today + Duration::days(1)),
        "yesterday" => return Ok(today - Duration::days(1)),
        _ => {}
    }
    for f in [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d %B %Y",
        "%B %d, %Y",
        "%B %d %Y",
        "%d %b %Y",
        "%b %d, %Y",
        "%b %d %Y",
        "%Y%m%d",
    ] {
        if let Ok(d) = NaiveDate::parse_from_str(t, f) {
            return Ok(d);
        }
    }
    bail!("could not read date '{t}'; use YYYY-MM-DD")
}

fn long(d: &DateTime<Tz>) -> String {
    d.format("%A, %B %-d, %Y at %-I:%M:%S %p %Z").to_string()
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "get_current_datetime",
            group: "datetime",
            description: "Current date and time (now/today), optionally in a timezone: IANA name, city or abbreviation.",
            keywords: "current date time now today what day what time clock timezone year month weekday",
            params: vec![opt(
                "timezone",
                Ty::Str,
                "e.g. America/New_York, Tokyo, IST (default: server's zone)",
            )],
            access: Access::Pure,
            run: now,
        },
        Tool {
            name: "convert_timezone",
            group: "datetime",
            description: "Convert a date-time from one timezone to another (handles daylight saving).",
            keywords: "convert timezone time zone difference meeting time in tokyo london new york utc",
            params: vec![
                req("dateTime", Ty::Str, "e.g. 2025-03-15T14:30 or 'now'"),
                req("fromTimezone", Ty::Str, "source zone"),
                req("toTimezone", Ty::Str, "target zone(s), comma-separated"),
            ],
            access: Access::Pure,
            run: convert_tz,
        },
        Tool {
            name: "date_difference",
            group: "datetime",
            description: "Difference between two dates: years/months/days, total days, weeks and business days. Also age from a birth date.",
            keywords: "date difference days between how many days until since age weeks business days countdown",
            params: vec![
                req("startDate", Ty::Str, "YYYY-MM-DD or 'today'"),
                req("endDate", Ty::Str, "YYYY-MM-DD or 'today'"),
            ],
            access: Access::Pure,
            run: date_diff,
        },
        Tool {
            name: "date_add",
            group: "datetime",
            description: "Add or subtract days/weeks/months/years/business days from a date, and give the weekday.",
            keywords: "add days date plus weeks months from now deadline what date will it be weekday of date business days",
            params: vec![
                req("date", Ty::Str, "YYYY-MM-DD or 'today'"),
                opt("days", Ty::Int, "days to add (negative subtracts)"),
                opt("weeks", Ty::Int, "weeks to add"),
                opt("months", Ty::Int, "months to add"),
                opt("years", Ty::Int, "years to add"),
                opt("business_days", Ty::Int, "working days (Mon–Fri) to add"),
            ],
            access: Access::Pure,
            run: date_add,
        },
        Tool {
            name: "cron_explain",
            group: "cron",
            description: "Explain a cron expression (5 or 6 fields) in plain English and list its next run times.",
            keywords: "cron expression schedule crontab explain next run job",
            params: vec![
                req("expression", Ty::Str, "e.g. '0 9 * * MON-FRI'"),
                opt("timezone", Ty::Str, "zone for next runs (default server)"),
            ],
            access: Access::Pure,
            run: cron_explain,
        },
        Tool {
            name: "cron_build",
            group: "cron",
            description: "Build a cron expression from plain English ('every 5 minutes', 'weekdays at 8:30am', 'monthly on the 15th at noon').",
            keywords: "cron build create schedule crontab every minutes daily weekly monthly",
            params: vec![req("description", Ty::Str, "the schedule in words")],
            access: Access::Pure,
            run: cron_build,
        },
    ]
}

fn now(_: &Ctx, a: &Args) -> Result<String> {
    let tz = parse_tz(&a.opt_str("timezone").unwrap_or_default())?;
    let n = Utc::now().with_timezone(&tz);
    Ok(format!(
        "{}Date: {}\nTime: {}\nDay: {}\nTimezone: {} (UTC{})\nFormatted: {}\nISO 8601: {}\nUnix timestamp: {}\nWeek {} of {}, day {} of the year",
        heading("Current Date & Time"),
        n.format("%Y-%m-%d"),
        n.format("%H:%M:%S"),
        n.format("%A"),
        tz.name(),
        n.format("%:z"),
        long(&n),
        n.to_rfc3339_opts(chrono::SecondsFormat::Secs, false),
        n.timestamp(),
        n.iso_week().week(),
        n.iso_week().year(),
        n.ordinal()
    ))
}

fn convert_tz(_: &Ctx, a: &Args) -> Result<String> {
    let raw = a.str("dateTime")?;
    let from = parse_tz(&a.str("fromTimezone")?)?;
    let instant: DateTime<Utc> = if raw.trim().eq_ignore_ascii_case("now") {
        Utc::now()
    } else if let Ok(d) = DateTime::parse_from_rfc3339(raw.trim()) {
        d.with_timezone(&Utc)
    } else {
        let naive = parse_naive(&raw)?;
        from.from_local_datetime(&naive)
            .earliest()
            .ok_or_else(|| {
                anyhow!(
                    "{naive} does not exist in {} (skipped by a DST change)",
                    from.name()
                )
            })?
            .with_timezone(&Utc)
    };
    let src = instant.with_timezone(&from);
    let mut s =
        heading("Timezone Conversion") + &format!("From: {} ({})\n", long(&src), from.name());
    for to in a
        .str("toTimezone")?
        .split(',')
        .filter(|x| !x.trim().is_empty())
    {
        let tz = parse_tz(to)?;
        let d = instant.with_timezone(&tz);
        let day = match (d.date_naive() - src.date_naive()).num_days() {
            0 => String::new(),
            1 => " (next day)".into(),
            -1 => " (previous day)".into(),
            n => format!(" ({n:+} days)"),
        };
        s += &format!("To:   {} ({}){day}\n", long(&d), tz.name());
    }
    Ok(s.trim_end().to_string())
}

/// Calendar difference (y, m, d) from a ≤ b.
fn ymd(a: NaiveDate, b: NaiveDate) -> (i32, u32, i64) {
    let mut months = (b.year() - a.year()) * 12 + b.month() as i32 - a.month() as i32;
    if a.checked_add_months(Months::new(months.max(0) as u32))
        .is_some_and(|x| x > b)
    {
        months -= 1;
    }
    let anchor = a
        .checked_add_months(Months::new(months.max(0) as u32))
        .unwrap_or(a);
    ((months / 12), (months % 12) as u32, (b - anchor).num_days())
}

fn business_days(a: NaiveDate, b: NaiveDate) -> i64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let days = (hi - lo).num_days();
    let mut n = days / 7 * 5;
    let mut d = lo + Duration::days(days / 7 * 7);
    while d < hi {
        if d.weekday().num_days_from_monday() < 5 {
            n += 1;
        }
        d += Duration::days(1);
    }
    n
}

fn date_diff(_: &Ctx, a: &Args) -> Result<String> {
    let s = parse_date(&a.str("startDate")?)?;
    let e = parse_date(&a.str("endDate")?)?;
    let (lo, hi) = if s <= e { (s, e) } else { (e, s) };
    let (y, m, d) = ymd(lo, hi);
    let total = (e - s).num_days();
    let mut parts = Vec::new();
    if y > 0 {
        parts.push(format!("{y} year{}", if y == 1 { "" } else { "s" }));
    }
    if m > 0 {
        parts.push(format!("{m} month{}", if m == 1 { "" } else { "s" }));
    }
    parts.push(format!("{d} day{}", if d == 1 { "" } else { "s" }));
    Ok(format!(
        "{}From: {}\nTo:   {}\n\nDifference: {}{}\nTotal days: {total}\nTotal weeks: {} weeks and {} days\nBusiness days (Mon–Fri, end excluded): {}\nHours: {}",
        heading("Date Difference"),
        s.format("%A, %B %-d, %Y"),
        e.format("%A, %B %-d, %Y"),
        parts.join(", "),
        if total < 0 {
            " (end is before start)"
        } else {
            ""
        },
        total.abs() / 7,
        total.abs() % 7,
        business_days(s, e),
        total * 24
    ))
}

fn date_add(_: &Ctx, a: &Args) -> Result<String> {
    let start = parse_date(&a.str("date")?)?;
    let mut d = start;
    let mut ops = Vec::new();
    let months = a.opt_i64("years")?.unwrap_or(0) * 12 + a.opt_i64("months")?.unwrap_or(0);
    if months != 0 {
        d = if months > 0 {
            d.checked_add_months(Months::new(months as u32))
        } else {
            d.checked_sub_months(Months::new((-months) as u32))
        }
        .ok_or_else(|| anyhow!("date out of range"))?;
        ops.push(format!("{months:+} months"));
    }
    let days = a.opt_i64("weeks")?.unwrap_or(0) * 7 + a.opt_i64("days")?.unwrap_or(0);
    if days != 0 {
        if days.abs() > 3_650_000 {
            bail!("too many days");
        }
        d += Duration::days(days);
        ops.push(format!("{days:+} days"));
    }
    if let Some(bd) = a.opt_i64("business_days")?.filter(|x| *x != 0) {
        if bd.abs() > 100_000 {
            bail!("too many business days");
        }
        let step = Duration::days(bd.signum());
        let mut left = bd.abs();
        while left > 0 {
            d += step;
            if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
                left -= 1;
            }
        }
        ops.push(format!("{bd:+} business days"));
    }
    Ok(format!(
        "{}Start:  {}\nChange: {}\nResult: {}\nISO:    {}",
        heading("Date Arithmetic"),
        start.format("%A, %B %-d, %Y"),
        if ops.is_empty() {
            "none".into()
        } else {
            ops.join(", ")
        },
        d.format("%A, %B %-d, %Y"),
        d.format("%Y-%m-%d")
    ))
}

// ── Cron ────────────────────────────────────────────────────────────────────

struct Cron {
    sec: BTreeSet<u32>,
    min: BTreeSet<u32>,
    hour: BTreeSet<u32>,
    dom: BTreeSet<u32>,
    month: BTreeSet<u32>,
    dow: BTreeSet<u32>,
    dom_any: bool,
    dow_any: bool,
    last_dom: bool,
}

const MONTHS: [&str; 12] = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
];
const DAYS: [&str; 7] = ["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"];

fn field(spec: &str, lo: u32, hi: u32, names: &[&str], name_base: u32) -> Result<BTreeSet<u32>> {
    let up = spec.to_uppercase();
    let num = |s: &str| -> Result<u32> {
        if let Some(i) = names.iter().position(|n| s.starts_with(n)) {
            return Ok(i as u32 + name_base);
        }
        s.parse::<u32>()
            .map_err(|_| anyhow!("'{s}' is not valid in '{spec}'"))
    };
    let mut out = BTreeSet::new();
    for part in up.split(',') {
        let (range, step) = match part.split_once('/') {
            Some((r, s)) => (
                r,
                s.parse::<u32>()
                    .map_err(|_| anyhow!("bad step in '{part}'"))?,
            ),
            None => (part, 1),
        };
        if step == 0 {
            bail!("step 0 in '{part}'");
        }
        let (a, b) = if range == "*" || range == "?" {
            (lo, hi)
        } else if let Some((x, y)) = range.split_once('-') {
            (num(x)?, num(y)?)
        } else {
            let v = num(range)?;
            (v, if part.contains('/') { hi } else { v })
        };
        if a < lo || b > hi || a > b {
            bail!("'{part}' is outside {lo}–{hi}");
        }
        out.extend((a..=b).step_by(step as usize));
    }
    Ok(out)
}

impl Cron {
    fn parse(expr: &str) -> Result<(Self, bool)> {
        let p: Vec<&str> = expr.split_whitespace().collect();
        let p: Vec<&str> = match p.as_slice() {
            [one] => match one.to_lowercase().as_str() {
                "@yearly" | "@annually" => vec!["0", "0", "1", "1", "*"],
                "@monthly" => vec!["0", "0", "1", "*", "*"],
                "@weekly" => vec!["0", "0", "*", "*", "0"],
                "@daily" | "@midnight" => vec!["0", "0", "*", "*", "*"],
                "@hourly" => vec!["0", "*", "*", "*", "*"],
                _ => bail!(
                    "expected 5 or 6 fields: [second] minute hour day-of-month month day-of-week"
                ),
            },
            _ => p,
        };
        let secs = match p.len() {
            5 => false,
            6 | 7 => true, // Quartz: seconds first, optional year last (ignored)
            n => bail!("expected 5 or 6 fields, got {n}"),
        };
        let o = secs as usize;
        let dom_s = p[o + 2];
        let last_dom = dom_s.eq_ignore_ascii_case("L");
        // 0 and 7 both mean Sunday.
        let mut dow = field(p[o + 4], 0, 7, &DAYS, 0)?;
        if dow.remove(&7) {
            dow.insert(0);
        }
        Ok((
            Cron {
                sec: if secs {
                    field(p[0], 0, 59, &[], 0)?
                } else {
                    BTreeSet::from([0])
                },
                min: field(p[o], 0, 59, &[], 0)?,
                hour: field(p[o + 1], 0, 23, &[], 0)?,
                dom: if last_dom {
                    BTreeSet::new()
                } else {
                    field(dom_s, 1, 31, &[], 0)?
                },
                month: field(p[o + 3], 1, 12, &MONTHS, 1)?,
                dow,
                dom_any: matches!(dom_s, "*" | "?"),
                dow_any: matches!(p[o + 4], "*" | "?"),
                last_dom,
            },
            secs,
        ))
    }

    fn day_matches(&self, d: NaiveDate) -> bool {
        if !self.month.contains(&d.month()) {
            return false;
        }
        let dom_ok = if self.last_dom {
            (d + Duration::days(1)).month() != d.month()
        } else {
            self.dom.contains(&d.day())
        };
        let dow_ok = self.dow.contains(&d.weekday().num_days_from_sunday());
        // Vixie cron: when both are restricted, either may match.
        match (self.dom_any && !self.last_dom, self.dow_any) {
            (true, true) => true,
            (true, false) => dow_ok,
            (false, true) => dom_ok,
            (false, false) => dom_ok || dow_ok,
        }
    }

    fn next_runs(&self, from: NaiveDateTime, n: usize) -> Vec<NaiveDateTime> {
        let mut out = Vec::new();
        let mut day = from.date();
        for _ in 0..(366 * 8) {
            if self.day_matches(day) {
                for h in &self.hour {
                    for m in &self.min {
                        for s in &self.sec {
                            let t = day.and_hms_opt(*h, *m, *s).unwrap();
                            if t > from {
                                out.push(t);
                                if out.len() == n {
                                    return out;
                                }
                            }
                        }
                    }
                }
            }
            day += Duration::days(1);
        }
        out
    }
}

fn describe_set(s: &BTreeSet<u32>, lo: u32, hi: u32, unit: &str, names: Option<&[&str]>) -> String {
    let all = (lo..=hi).count() == s.len();
    if all {
        return format!("every {unit}");
    }
    let v: Vec<u32> = s.iter().copied().collect();
    if v.len() > 2 {
        let step = v[1] - v[0];
        if v.windows(2).all(|w| w[1] - w[0] == step)
            && step > 1
            && v[0] == lo
            && *v.last().unwrap() + step > hi
        {
            return format!("every {step} {unit}s");
        }
        if step == 1 && v.windows(2).all(|w| w[1] - w[0] == 1) {
            let n = |x: u32| {
                names
                    .map(|ns| ns[(x - if unit == "month" { 1 } else { 0 }) as usize].to_string())
                    .unwrap_or(x.to_string())
            };
            return format!("{unit}s {}–{}", n(v[0]), n(*v.last().unwrap()));
        }
    }
    let label = |x: &u32| match names {
        Some(ns) => {
            let i = if unit == "month" { x - 1 } else { *x } as usize;
            let full = ns[i];
            full.to_string()
        }
        None => x.to_string(),
    };
    format!(
        "{unit} {}",
        v.iter().map(label).collect::<Vec<_>>().join(", ")
    )
}

const DAY_NAMES: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn cron_explain(_: &Ctx, a: &Args) -> Result<String> {
    let expr = a.str("expression")?.trim().to_string();
    let (c, secs) = Cron::parse(&expr)?;
    let tz = parse_tz(&a.opt_str("timezone").unwrap_or_default())?;
    // Time of day.
    let when = if c.hour.len() == 1 && c.min.len() == 1 && c.sec.len() == 1 {
        let (h, m) = (*c.hour.first().unwrap(), *c.min.first().unwrap());
        let t = NaiveTime::from_hms_opt(h, m, *c.sec.first().unwrap()).unwrap();
        format!(
            "at {}",
            t.format(if secs { "%-I:%M:%S %p" } else { "%-I:%M %p" })
        )
    } else {
        let mut parts = Vec::new();
        if secs && c.sec.len() != 1 {
            parts.push(describe_set(&c.sec, 0, 59, "second", None));
        }
        parts.push(if c.min.len() == 1 {
            format!("at minute {}", c.min.first().unwrap())
        } else {
            describe_set(&c.min, 0, 59, "minute", None)
        });
        if c.hour.len() != 24 {
            parts.push(format!(
                "during {}",
                describe_set(&c.hour, 0, 23, "hour", None)
            ));
        }
        parts.join(", ")
    };
    let mut days = Vec::new();
    if c.last_dom {
        days.push("on the last day of the month".to_string());
    } else if !c.dom_any {
        days.push(format!(
            "on {}",
            describe_set(&c.dom, 1, 31, "day-of-month", None)
        ));
    }
    if !c.dow_any {
        days.push(format!(
            "{}on {}",
            if days.is_empty() { "" } else { "or " },
            describe_set(&c.dow, 0, 6, "weekday", Some(&DAY_NAMES))
        ));
    }
    if c.month.len() != 12 {
        days.push(format!(
            "in {}",
            describe_set(&c.month, 1, 12, "month", Some(&MONTH_NAMES))
        ));
    }
    let now = Utc::now().with_timezone(&tz).naive_local();
    let runs = c.next_runs(now, 5);
    let mut s = heading("Cron Expression")
        + &format!(
            "Expression: {expr}\nFormat: {}\n\nMeaning: runs {when}{}{}\n\nNext runs ({}):\n",
            if secs {
                "6-field (with seconds)"
            } else {
                "5-field (standard)"
            },
            if days.is_empty() { ", every day" } else { " " },
            days.join(" "),
            tz.name()
        );
    if runs.is_empty() {
        s += "  none within the next 8 years (impossible date?)";
    }
    for r in runs {
        s += &format!("  {}\n", r.format("%a %Y-%m-%d %H:%M:%S"));
    }
    if !c.dom_any && !c.dow_any && !c.last_dom {
        s += "\nNote: with both day-of-month and day-of-week set, standard cron runs when EITHER matches.";
    }
    Ok(s.trim_end().to_string())
}

fn parse_time_of_day(s: &str) -> Option<(u32, u32)> {
    let re = regex::Regex::new(r"(?i)\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?").unwrap();
    if s.contains("noon") {
        return Some((12, 0));
    }
    if s.contains("midnight") {
        return Some((0, 0));
    }
    let at = s.find(" at ").map(|i| &s[i + 4..]).unwrap_or(s);
    for c in re.captures_iter(at) {
        let mut h: u32 = c[1].parse().ok()?;
        let m: u32 = c
            .get(2)
            .map(|m| m.as_str().parse().unwrap_or(0))
            .unwrap_or(0);
        let ampm = c.get(3).map(|x| x.as_str().to_lowercase());
        if c.get(2).is_none() && ampm.is_none() && !s.contains(" at ") {
            continue;
        }
        match ampm.as_deref() {
            Some(p) if p.starts_with('p') && h < 12 => h += 12,
            Some(p) if p.starts_with('a') && h == 12 => h = 0,
            _ => {}
        }
        if h < 24 && m < 60 {
            return Some((h, m));
        }
    }
    None
}

fn cron_build(_: &Ctx, a: &Args) -> Result<String> {
    let desc = a.str("description")?;
    let l = desc.trim().to_lowercase();
    let num = |re: &str| {
        regex::Regex::new(re)
            .unwrap()
            .captures(&l)
            .and_then(|c| c[1].parse::<u32>().ok())
    };
    let (h, m) = parse_time_of_day(&l).unwrap_or((0, 0));
    let day_list: Vec<u32> = DAY_NAMES
        .iter()
        .enumerate()
        .filter(|(_, d)| l.contains(&d[..3].to_lowercase()))
        .map(|(i, _)| i as u32)
        .collect();
    let (cron, meaning) = if let Some(n) = num(r"every\s+(\d+)\s*s(ec(ond)?s?)?\b") {
        (
            format!("*/{n} * * * * *"),
            format!("every {n} seconds (6-field format)"),
        )
    } else if let Some(n) = num(r"every\s+(\d+)\s*m(in(ute)?s?)?\b") {
        (format!("*/{n} * * * *"), format!("every {n} minutes"))
    } else if let Some(n) = num(r"every\s+(\d+)\s*h(ours?|rs?)?\b") {
        (
            format!("{m} */{n} * * *"),
            format!("every {n} hours at minute {m}"),
        )
    } else if l.contains("every minute") {
        ("* * * * *".into(), "every minute".into())
    } else if l.contains("every hour") || l == "hourly" {
        (format!("{m} * * * *"), format!("every hour at minute {m}"))
    } else if let Some(d) =
        num(r"(?:on the |on day )?(\d{1,2})(?:st|nd|rd|th)?(?: day)? of (?:every|each|the) month")
            .or_else(|| {
                if l.contains("monthly") {
                    num(r"(\d{1,2})(?:st|nd|rd|th)").or(Some(1))
                } else {
                    None
                }
            })
    {
        (
            format!("{m} {h} {d} * *"),
            format!("day {d} of every month at {h:02}:{m:02}"),
        )
    } else if l.contains("first") && l.contains("month") {
        (
            format!("{m} {h} 1 * *"),
            format!("the 1st of every month at {h:02}:{m:02}"),
        )
    } else if l.contains("last day") && l.contains("month") {
        (
            format!("{m} {h} L * *"),
            format!(
                "the last day of every month at {h:02}:{m:02} (L needs Quartz/cronie; else use 28-31 with a script check)"
            ),
        )
    } else if l.contains("weekday")
        || l.contains("business day")
        || l.contains("mon-fri")
        || l.contains("monday to friday")
    {
        (
            format!("{m} {h} * * 1-5"),
            format!("Monday–Friday at {h:02}:{m:02}"),
        )
    } else if l.contains("weekend") {
        (
            format!("{m} {h} * * 0,6"),
            format!("Saturday and Sunday at {h:02}:{m:02}"),
        )
    } else if !day_list.is_empty() {
        let names: Vec<&str> = day_list.iter().map(|d| DAY_NAMES[*d as usize]).collect();
        (
            format!(
                "{m} {h} * * {}",
                day_list
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            format!("every {} at {h:02}:{m:02}", names.join(", ")),
        )
    } else if l.contains("weekly") || l.contains("every week") {
        (
            format!("{m} {h} * * 1"),
            format!("every Monday at {h:02}:{m:02}"),
        )
    } else if l.contains("yearly") || l.contains("annually") || l.contains("every year") {
        (
            format!("{m} {h} 1 1 *"),
            format!("January 1st at {h:02}:{m:02}"),
        )
    } else if l.contains("daily")
        || l.contains("every day")
        || l.contains("noon")
        || l.contains("midnight")
        || parse_time_of_day(&l).is_some()
    {
        (
            format!("{m} {h} * * *"),
            format!("every day at {h:02}:{m:02}"),
        )
    } else {
        bail!(
            "could not understand '{desc}'. Try: 'every 5 minutes', 'every 2 hours', 'daily at 9am', 'weekdays at 8:30am', 'every Monday and Thursday at 18:00', 'monthly on the 15th at noon'"
        );
    };
    let (c, _) = Cron::parse(&cron)?;
    let next = c.next_runs(Utc::now().with_timezone(&local_tz()).naive_local(), 3);
    Ok(format!(
        "{}Description: {desc}\nCron: {cron}\nMeaning: {meaning}\nNext runs: {}",
        heading("Cron Expression"),
        next.iter()
            .map(|t| t.format("%a %Y-%m-%d %H:%M").to_string())
            .collect::<Vec<_>>()
            .join("; ")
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
    fn zones_and_dates() {
        assert_eq!(parse_tz("Tokyo").unwrap().name(), "Asia/Tokyo");
        assert_eq!(parse_tz("new york").unwrap().name(), "America/New_York");
        assert_eq!(parse_tz("IST").unwrap().name(), "Asia/Kolkata");
        let c = run(
            convert_tz,
            json!({"dateTime": "2025-07-01T09:00", "fromTimezone": "America/New_York", "toTimezone": "Asia/Tokyo, UTC"}),
        );
        assert!(
            c.contains("10:00:00 PM JST") && c.contains("1:00:00 PM UTC"),
            "{c}"
        );
        let d = run(
            date_diff,
            json!({"startDate": "2000-02-29", "endDate": "2025-03-01"}),
        );
        assert!(
            d.contains("25 years, 1 day") && d.contains("Total days: 9132"),
            "{d}"
        );
        assert!(run(date_add, json!({"date": "2025-01-31", "months": 1})).contains("2025-02-28"));
        assert!(
            run(date_add, json!({"date": "2025-12-10", "business_days": 3})).contains("2025-12-15")
        );
    }

    #[test]
    fn cron() {
        let (c, _) = Cron::parse("0 9 * * MON-FRI").unwrap();
        let from = NaiveDate::from_ymd_opt(2025, 12, 12)
            .unwrap()
            .and_hms_opt(10, 0, 0)
            .unwrap(); // Friday
        assert_eq!(c.next_runs(from, 1)[0].to_string(), "2025-12-15 09:00:00");
        let (c, _) = Cron::parse("0 0 L * *").unwrap();
        assert_eq!(c.next_runs(from, 1)[0].to_string(), "2025-12-31 00:00:00");
        assert!(
            run(cron_explain, json!({"expression": "*/15 * * * *"})).contains("every 15 minutes")
        );
        assert!(
            run(cron_build, json!({"description": "weekdays at 8:30am"}))
                .contains("Cron: 30 8 * * 1-5")
        );
        assert!(
            run(
                cron_build,
                json!({"description": "every Monday and Thursday at 6pm"})
            )
            .contains("Cron: 0 18 * * 1,4")
        );
        assert!(
            run(
                cron_build,
                json!({"description": "monthly on the 15th at noon"})
            )
            .contains("Cron: 0 12 15 * *")
        );
    }
}
