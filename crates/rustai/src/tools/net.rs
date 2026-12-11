//! Outbound HTTP for tools. Every request goes through a DNS resolver that refuses loopback,
//! private, link-local and other internal addresses (unless `allow_private_network`), and
//! redirects are re-checked, so a web page can't steer the model into probing the local network
//! or rustAI's own API. Bodies are size-capped.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use reqwest::blocking::{Client, Response};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};

pub const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) rustAI/0.1";
/// Default body limit for pages and API responses.
pub const MAX_PAGE_BYTES: usize = 8 << 20;
/// Limit for documents (PDF, DOCX, XLSX, images).
pub const MAX_DOC_BYTES: usize = 60 << 20;

pub struct Http {
    client: Client,
    allow_private: bool,
}

pub struct Fetched {
    pub url: String,
    pub status: u16,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Fetched {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

struct GuardedResolver {
    allow_private: bool,
}

impl Resolve for GuardedResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let allow = self.allow_private;
        Box::pin(async move {
            let host = name.as_str().to_string();
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            let ok: Vec<SocketAddr> = addrs
                .into_iter()
                .filter(|a| allow || is_public(a.ip()))
                .collect();
            if ok.is_empty() {
                return Err(format!("{host} resolves to a private or local address; tools may only reach the public internet").into());
            }
            Ok(Box::new(ok.into_iter()) as Addrs)
        })
    }
}

impl Http {
    pub fn new(allow_private: bool) -> Self {
        let redirect = reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= 8 {
                return attempt.error("too many redirects");
            }
            match literal_ip(attempt.url()) {
                Some(ip) if !allow_private && !is_public(ip) => {
                    attempt.error("redirect to a private address")
                }
                _ => attempt.follow(),
            }
        });
        let client = Client::builder()
            .user_agent(USER_AGENT)
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10))
            .redirect(redirect)
            .dns_resolver(Arc::new(GuardedResolver { allow_private }))
            .build()
            .expect("http client");
        Self {
            client,
            allow_private,
        }
    }

    fn check_url(&self, url: &str) -> Result<reqwest::Url> {
        let u = reqwest::Url::parse(url.trim()).with_context(|| format!("invalid URL '{url}'"))?;
        if !matches!(u.scheme(), "http" | "https") {
            bail!("only http and https URLs are supported");
        }
        if let Some(ip) = literal_ip(&u)
            && !self.allow_private
            && !is_public(ip)
        {
            bail!("{ip} is a private or local address; tools may only reach the public internet");
        }
        Ok(u)
    }

    pub fn get(&self, url: &str, max_bytes: usize) -> Result<Fetched> {
        self.send(self.client.get(self.check_url(url)?), max_bytes)
    }

    pub fn get_with(
        &self,
        url: &str,
        headers: &[(&str, &str)],
        max_bytes: usize,
    ) -> Result<Fetched> {
        let mut rb = self.client.get(self.check_url(url)?);
        for (k, v) in headers {
            rb = rb.header(*k, *v);
        }
        self.send(rb, max_bytes)
    }

    pub fn get_json(&self, url: &str) -> Result<serde_json::Value> {
        let f = self.get_with(url, &[("Accept", "application/json")], MAX_PAGE_BYTES)?;
        if f.status >= 400 {
            bail!("HTTP {} from {}", f.status, f.url);
        }
        serde_json::from_slice(&f.body).with_context(|| format!("{} did not return JSON", f.url))
    }

    pub fn post_form(&self, url: &str, form: &[(&str, &str)], max_bytes: usize) -> Result<Fetched> {
        self.send(self.client.post(self.check_url(url)?).form(form), max_bytes)
    }

    /// Arbitrary request for the `http_request` tool.
    pub fn request(
        &self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        body: Option<String>,
    ) -> Result<Fetched> {
        let m = reqwest::Method::from_bytes(method.trim().to_uppercase().as_bytes())
            .map_err(|_| anyhow!("invalid HTTP method '{method}'"))?;
        let mut rb = self.client.request(m, self.check_url(url)?);
        for (k, v) in headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        if let Some(b) = body {
            rb = rb.body(b);
        }
        self.send(rb, MAX_PAGE_BYTES)
    }

    fn send(&self, rb: reqwest::blocking::RequestBuilder, max_bytes: usize) -> Result<Fetched> {
        let resp = rb
            .send()
            .map_err(|e| anyhow!("request failed: {}", root_cause(&e)))?;
        read_limited(resp, max_bytes)
    }
}

fn read_limited(mut resp: Response, max: usize) -> Result<Fetched> {
    use std::io::Read;
    let url = resp.url().to_string();
    let status = resp.status().as_u16();
    let headers: Vec<(String, String)> = resp
        .headers()
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string()))
        .collect();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if let Some(len) = resp.content_length()
        && len as usize > max
    {
        bail!(
            "{url} is {:.1} MB, over the {:.0} MB limit",
            len as f64 / 1e6,
            max as f64 / 1e6
        );
    }
    let mut body = Vec::new();
    (&mut resp).take(max as u64 + 1).read_to_end(&mut body)?;
    if body.len() > max {
        bail!("{url} is larger than the {:.0} MB limit", max as f64 / 1e6);
    }
    Ok(Fetched {
        url,
        status,
        content_type,
        headers,
        body,
    })
}

fn root_cause(e: &(dyn std::error::Error + 'static)) -> String {
    let mut cur = e;
    let mut msg = e.to_string();
    while let Some(next) = cur.source() {
        msg = next.to_string();
        cur = next;
    }
    msg
}

fn literal_ip(u: &reqwest::Url) -> Option<IpAddr> {
    match u.host()? {
        url::Host::Ipv4(a) => Some(IpAddr::V4(a)),
        url::Host::Ipv6(a) => Some(IpAddr::V6(a)),
        url::Host::Domain(d)
            if d.eq_ignore_ascii_case("localhost")
                || d.to_ascii_lowercase().ends_with(".localhost") =>
        {
            Some(IpAddr::V4(std::net::Ipv4Addr::LOCALHOST))
        }
        url::Host::Domain(_) => None,
    }
}

/// True for globally routable addresses.
pub fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => {
            let o = a.octets();
            !(a.is_loopback()
                || a.is_private()
                || a.is_link_local()
                || a.is_unspecified()
                || a.is_broadcast()
                || a.is_multicast()
                || a.is_documentation()
                || o[0] == 0
                || (o[0] == 100 && (64..128).contains(&o[1])) // CGNAT
                || (o[0] == 198 && (o[1] == 18 || o[1] == 19)) // benchmarking
                || o[0] >= 240)
        }
        IpAddr::V6(a) => {
            if let Some(v4) = a.to_ipv4_mapped() {
                return is_public(IpAddr::V4(v4));
            }
            let s = a.segments();
            !(a.is_loopback()
                || a.is_unspecified()
                || a.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00 // unique local
                || (s[0] & 0xffc0) == 0xfe80 // link local
                || (s[0] == 0x2001 && s[1] == 0xdb8))
        }
    }
}

/// Percent-encode a query component.
pub fn enc(s: &str) -> String {
    url::form_urlencoded::byte_serialize(s.as_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_ips() {
        for p in ["8.8.8.8", "1.1.1.1", "2606:4700::1111"] {
            assert!(is_public(p.parse().unwrap()), "{p}");
        }
        for p in [
            "127.0.0.1",
            "10.1.2.3",
            "192.168.1.1",
            "172.16.0.1",
            "169.254.1.1",
            "100.64.0.1",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "fd00::1",
            "::ffff:127.0.0.1",
        ] {
            assert!(!is_public(p.parse().unwrap()), "{p}");
        }
    }

    #[test]
    fn blocks_local_urls() {
        let h = Http::new(false);
        for u in [
            "http://127.0.0.1:11500/api/status",
            "http://localhost/",
            "http://[::1]/",
            "http://192.168.1.1/",
            "file:///c:/x",
        ] {
            assert!(h.get(u, 1000).is_err(), "{u}");
        }
    }
}
