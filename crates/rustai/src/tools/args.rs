//! Lenient argument access. Small models often send numbers as strings ("3.5"), booleans as
//! "yes", or the whole argument object as a JSON string; accept all of that.

use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Default)]
pub struct Args(Map<String, Value>);

impl Args {
    pub fn from_value(v: &Value) -> Result<Self> {
        match v {
            Value::Object(m) => Ok(Self(m.clone())),
            Value::Null => Ok(Self::default()),
            Value::String(s) if s.trim().is_empty() => Ok(Self::default()),
            Value::String(s) => match serde_json::from_str::<Value>(s) {
                Ok(Value::Object(m)) => Ok(Self(m)),
                _ => bail!("arguments must be a JSON object"),
            },
            _ => bail!("arguments must be a JSON object"),
        }
    }

    #[cfg(test)]
    pub fn of(v: Value) -> Self {
        Self::from_value(&v).unwrap()
    }

    fn get(&self, name: &str) -> Option<&Value> {
        // Exact name first, then case/underscore-insensitive (models mix camelCase and snake_case).
        self.0.get(name).filter(|v| !v.is_null()).or_else(|| {
            let want = norm(name);
            self.0
                .iter()
                .find(|(k, v)| norm(k) == want && !v.is_null())
                .map(|(_, v)| v)
        })
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn has(&self, name: &str) -> bool {
        match self.get(name) {
            None => false,
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(_) => true,
        }
    }

    pub fn opt_str(&self, name: &str) -> Option<String> {
        match self.get(name)? {
            Value::String(s) if s.trim().is_empty() => None,
            Value::String(s) => Some(s.clone()),
            // Arrays/objects given where text was expected: pass their JSON (e.g. a matrix).
            v => Some(v.to_string()),
        }
    }

    /// A string exactly as given, whitespace included ("" and "\n" are kept, not treated as
    /// missing): for text that is spliced into a file.
    pub fn raw_str(&self, name: &str) -> Option<String> {
        match self.get(name)? {
            Value::String(s) => Some(s.clone()),
            v => Some(v.to_string()),
        }
    }

    pub fn str(&self, name: &str) -> Result<String> {
        self.opt_str(name)
            .ok_or_else(|| anyhow!("'{name}' is required"))
    }

    pub fn str_or(&self, name: &str, default: &str) -> String {
        self.opt_str(name).unwrap_or_else(|| default.to_string())
    }

    pub fn opt_f64(&self, name: &str) -> Result<Option<f64>> {
        match self.get(name) {
            None => Ok(None),
            Some(Value::Number(n)) => Ok(n.as_f64()),
            Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
            Some(Value::String(s)) => parse_number(s)
                .map(Some)
                .ok_or_else(|| anyhow!("'{name}' must be a number, got '{s}'")),
            Some(v) => bail!("'{name}' must be a number, got {v}"),
        }
    }

    pub fn f64(&self, name: &str) -> Result<f64> {
        self.opt_f64(name)?
            .ok_or_else(|| anyhow!("'{name}' is required"))
    }

    pub fn opt_i64(&self, name: &str) -> Result<Option<i64>> {
        match self.opt_f64(name)? {
            None => Ok(None),
            Some(x) if x.fract() == 0.0 && x.abs() < 9.2e18 => Ok(Some(x as i64)),
            Some(x) => bail!("'{name}' must be a whole number, got {x}"),
        }
    }

    pub fn i64(&self, name: &str) -> Result<i64> {
        self.opt_i64(name)?
            .ok_or_else(|| anyhow!("'{name}' is required"))
    }

    pub fn i64_or(&self, name: &str, default: i64) -> Result<i64> {
        Ok(self.opt_i64(name)?.unwrap_or(default))
    }

    pub fn opt_bool(&self, name: &str) -> Result<Option<bool>> {
        match self.get(name) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(Value::Number(n)) => Ok(Some(n.as_f64() != Some(0.0))),
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "" => Ok(None),
                "true" | "yes" | "y" | "1" | "on" => Ok(Some(true)),
                "false" | "no" | "n" | "0" | "off" => Ok(Some(false)),
                _ => bail!("'{name}' must be true or false, got '{s}'"),
            },
            Some(v) => bail!("'{name}' must be true or false, got {v}"),
        }
    }

    pub fn bool_or(&self, name: &str, default: bool) -> Result<bool> {
        Ok(self.opt_bool(name)?.unwrap_or(default))
    }
}

fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '_' && *c != '-')
        .flat_map(char::to_lowercase)
        .collect()
}

/// Parse "1,234.5", "1_000", " 3.0e8 ", "50%" (→ 50) as a number.
pub fn parse_number(s: &str) -> Option<f64> {
    let t: String = s
        .trim()
        .trim_end_matches('%')
        .chars()
        .filter(|c| *c != ',' && *c != '_' && *c != ' ')
        .collect();
    t.parse::<f64>()
        .ok()
        .filter(|x| !x.is_nan() || t.eq_ignore_ascii_case("nan"))
}

/// Parse "key=value, key2=value2" (also ":" and ";" / newlines as separators) into pairs with
/// lowercase-insensitive lookup — the format many formula tools take.
#[derive(Debug, Default)]
pub struct KeyValues(Vec<(String, String)>);

impl KeyValues {
    pub fn parse(s: &str) -> Self {
        // A JSON object works too.
        if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(s) {
            return Self(
                m.into_iter()
                    .map(|(k, v)| {
                        (
                            k.trim().to_string(),
                            match v {
                                Value::String(s) => s,
                                v => v.to_string(),
                            },
                        )
                    })
                    .collect(),
            );
        }
        let mut out: Vec<(String, String)> = Vec::new();
        // Split on , ; and newlines, but a piece without "=" or ":" continues the previous value
        // ("F=1,000" is 1000; "data=1,2,3" stays a list).
        for part in s.split([',', ';', '\n']) {
            let t = part.trim();
            if t.is_empty() {
                continue;
            }
            match t.split_once('=').or_else(|| t.split_once(':')) {
                Some((k, v)) if !k.trim().is_empty() && !k.trim().contains(' ') => {
                    out.push((k.trim().to_string(), v.trim().to_string()))
                }
                _ => {
                    if let Some((_, v)) = out.last_mut() {
                        v.push(',');
                        v.push_str(t);
                    }
                }
            }
        }
        Self(out)
    }

    /// Raw text value; exact key first, then case-insensitive.
    pub fn text(&self, key: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .or_else(|| self.0.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)))
            .map(|(_, v)| v.as_str())
    }

    pub fn get(&self, key: &str) -> Option<f64> {
        self.text(key).and_then(parse_number)
    }

    /// First present key among `keys`.
    pub fn any(&self, keys: &[&str]) -> Option<f64> {
        keys.iter().find_map(|k| self.get(k))
    }

    /// First present key among aliases, or an error naming the first one.
    pub fn need_any(&self, keys: &[&str]) -> Result<f64> {
        self.any(keys).ok_or_else(|| {
            anyhow!(
                "missing value '{}' (give it as {}=<number>)",
                keys[0],
                keys[0]
            )
        })
    }

    /// First present text among aliases.
    pub fn text_any(&self, keys: &[&str]) -> Option<&str> {
        keys.iter().find_map(|k| self.text(k))
    }
}

/// Parse a list of numbers separated by commas, spaces, semicolons or newlines (or a JSON array).
pub fn numbers(s: &str) -> Result<Vec<f64>> {
    if let Ok(Value::Array(a)) = serde_json::from_str::<Value>(s) {
        return a
            .iter()
            .map(|v| {
                v.as_f64()
                    .or_else(|| v.as_str().and_then(parse_number))
                    .ok_or_else(|| anyhow!("not a number: {v}"))
            })
            .collect();
    }
    s.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|t| !t.trim().is_empty())
        .map(|t| parse_number(t).ok_or_else(|| anyhow!("not a number: '{t}'")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn lenient() {
        let a = Args::of(json!({"x": "3.5", "flag": "yes", "big_n": 4, "s": 12}));
        assert_eq!(a.f64("x").unwrap(), 3.5);
        assert!(a.bool_or("flag", false).unwrap());
        assert_eq!(a.i64("bigN").unwrap(), 4);
        assert_eq!(a.str("s").unwrap(), "12");
        assert!(a.str("missing").is_err());
        let b = Args::from_value(&json!("{\"q\": \"hi\"}")).unwrap();
        assert_eq!(b.str("q").unwrap(), "hi");
    }

    #[test]
    fn kv() {
        let kv = KeyValues::parse("m=5, a = 2.5; V:10\nF=1,000");
        assert_eq!(kv.get("m"), Some(5.0));
        assert_eq!(kv.get("A"), Some(2.5));
        assert_eq!(kv.get("v"), Some(10.0));
        assert_eq!(kv.get("F"), Some(1000.0));
        assert_eq!(
            KeyValues::parse("data=1,2,3, n=4").text("data"),
            Some("1,2,3")
        );
        assert_eq!(
            KeyValues::parse(r#"{"m": 5, "unit": "kg"}"#).text("unit"),
            Some("kg")
        );
        assert_eq!(
            numbers("1, 2 3;4\n5").unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(numbers("[1, \"2\"]").unwrap(), vec![1.0, 2.0]);
    }
}
