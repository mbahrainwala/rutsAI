//! IPv4/IPv6 subnetting, address info, CIDR ranges and a port reference (NetworkTool).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use anyhow::{Result, anyhow, bail};

use super::util::heading;
use crate::tools::{Access, Args, Ctx, Tool, Ty, opt, req};

/// (port, protocol, service, description)
const PORTS: &[(u16, &str, &str, &str)] = &[
    (
        20,
        "TCP",
        "FTP-Data",
        "File Transfer Protocol (data channel)",
    ),
    (21, "TCP", "FTP", "File Transfer Protocol (control channel)"),
    (22, "TCP", "SSH", "Secure Shell"),
    (23, "TCP", "Telnet", "Telnet remote login"),
    (25, "TCP", "SMTP", "Simple Mail Transfer Protocol"),
    (53, "TCP/UDP", "DNS", "Domain Name System"),
    (
        67,
        "UDP",
        "DHCP-Server",
        "Dynamic Host Configuration Protocol (server)",
    ),
    (
        68,
        "UDP",
        "DHCP-Client",
        "Dynamic Host Configuration Protocol (client)",
    ),
    (69, "UDP", "TFTP", "Trivial File Transfer Protocol"),
    (80, "TCP", "HTTP", "Hypertext Transfer Protocol"),
    (110, "TCP", "POP3", "Post Office Protocol v3"),
    (111, "TCP/UDP", "RPC", "Remote Procedure Call"),
    (119, "TCP", "NNTP", "Network News Transfer Protocol"),
    (123, "UDP", "NTP", "Network Time Protocol"),
    (135, "TCP/UDP", "MS-RPC", "Microsoft Remote Procedure Call"),
    (137, "UDP", "NetBIOS-NS", "NetBIOS Name Service"),
    (138, "UDP", "NetBIOS-DGM", "NetBIOS Datagram Service"),
    (139, "TCP", "NetBIOS-SSN", "NetBIOS Session Service"),
    (143, "TCP", "IMAP", "Internet Message Access Protocol"),
    (161, "UDP", "SNMP", "Simple Network Management Protocol"),
    (162, "UDP", "SNMP-Trap", "SNMP Trap"),
    (
        389,
        "TCP/UDP",
        "LDAP",
        "Lightweight Directory Access Protocol",
    ),
    (443, "TCP", "HTTPS", "HTTP over TLS/SSL"),
    (445, "TCP", "SMB", "Server Message Block / Microsoft-DS"),
    (
        465,
        "TCP",
        "SMTPS",
        "SMTP over SSL (deprecated, now Submission over TLS)",
    ),
    (514, "UDP", "Syslog", "System Logging Protocol"),
    (
        587,
        "TCP",
        "Submission",
        "Email Message Submission (SMTP with STARTTLS)",
    ),
    (636, "TCP", "LDAPS", "LDAP over SSL/TLS"),
    (993, "TCP", "IMAPS", "IMAP over SSL/TLS"),
    (995, "TCP", "POP3S", "POP3 over SSL/TLS"),
    (1080, "TCP", "SOCKS", "SOCKS Proxy"),
    (1433, "TCP", "MSSQL", "Microsoft SQL Server"),
    (1521, "TCP", "Oracle", "Oracle Database"),
    (1723, "TCP", "PPTP", "Point-to-Point Tunneling Protocol"),
    (2049, "TCP/UDP", "NFS", "Network File System"),
    (2181, "TCP", "ZooKeeper", "Apache ZooKeeper"),
    (3306, "TCP", "MySQL", "MySQL Database"),
    (3389, "TCP/UDP", "RDP", "Remote Desktop Protocol"),
    (5432, "TCP", "PostgreSQL", "PostgreSQL Database"),
    (
        5672,
        "TCP",
        "AMQP",
        "Advanced Message Queuing Protocol (RabbitMQ)",
    ),
    (5900, "TCP", "VNC", "Virtual Network Computing"),
    (6379, "TCP", "Redis", "Redis In-Memory Data Store"),
    (6443, "TCP", "Kubernetes", "Kubernetes API Server"),
    (
        8080,
        "TCP",
        "HTTP-Alt",
        "HTTP Alternate (commonly used for proxies/dev servers)",
    ),
    (8443, "TCP", "HTTPS-Alt", "HTTPS Alternate"),
    (
        8888,
        "TCP",
        "HTTP-Alt-2",
        "HTTP Alternate (Jupyter Notebook default)",
    ),
    (9090, "TCP", "Prometheus", "Prometheus Metrics"),
    (9092, "TCP", "Kafka", "Apache Kafka Broker"),
    (9200, "TCP", "Elasticsearch", "Elasticsearch HTTP"),
    (11211, "TCP/UDP", "Memcached", "Memcached"),
    (27017, "TCP", "MongoDB", "MongoDB Database"),
    (500, "UDP", "IKE", "IPsec key exchange"),
    (853, "TCP", "DNS-over-TLS", "Encrypted DNS (DoT)"),
    (1194, "UDP", "OpenVPN", "OpenVPN tunnel"),
    (1883, "TCP", "MQTT", "MQTT message broker"),
    (
        3000,
        "TCP",
        "Dev-Server",
        "Common dev server port (Node, Grafana)",
    ),
    (
        5000,
        "TCP",
        "Dev-Server-2",
        "Common dev server port (Flask, Docker registry)",
    ),
    (5353, "UDP", "mDNS", "Multicast DNS / Bonjour"),
    (
        8000,
        "TCP",
        "HTTP-Dev",
        "Common dev HTTP port (Django, uvicorn)",
    ),
    (8883, "TCP", "MQTTS", "MQTT over TLS"),
    (11434, "TCP", "Ollama", "Ollama local LLM API"),
    (
        11500,
        "TCP",
        "rustAI",
        "rustAI OpenAI-compatible API and web UI",
    ),
    (25565, "TCP", "Minecraft", "Minecraft Java server"),
    (51820, "UDP", "WireGuard", "WireGuard VPN"),
];

fn v4(s: &str) -> Result<Ipv4Addr> {
    s.trim()
        .parse()
        .map_err(|_| anyhow!("'{}' is not an IPv4 address", s.trim()))
}

/// "24", "/24" or "255.255.255.0" → prefix length.
fn prefix_of(s: &str) -> Result<u32> {
    let t = s.trim().trim_start_matches('/');
    if let Ok(p) = t.parse::<u32>() {
        if p > 32 {
            bail!("prefix must be 0–32");
        }
        return Ok(p);
    }
    let m = u32::from(v4(t)?);
    if m.leading_ones() + m.trailing_zeros() != 32 {
        bail!("{t} is not a valid (contiguous) subnet mask");
    }
    Ok(m.leading_ones())
}

fn mask(p: u32) -> u32 {
    if p == 0 { 0 } else { u32::MAX << (32 - p) }
}

fn ip(v: u32) -> Ipv4Addr {
    Ipv4Addr::from(v)
}

fn dotted_bin(v: u32) -> String {
    v.to_be_bytes()
        .iter()
        .map(|b| format!("{b:08b}"))
        .collect::<Vec<_>>()
        .join(".")
}

fn v4_kind(a: Ipv4Addr) -> &'static str {
    let o = a.octets();
    if a.is_unspecified() {
        "unspecified (0.0.0.0)"
    } else if a.is_loopback() {
        "loopback (127.0.0.0/8)"
    } else if a.is_private() {
        match o[0] {
            10 => "private (10.0.0.0/8, RFC 1918)",
            172 => "private (172.16.0.0/12, RFC 1918)",
            _ => "private (192.168.0.0/16, RFC 1918)",
        }
    } else if a.is_link_local() {
        "link-local / APIPA (169.254.0.0/16)"
    } else if o[0] == 100 && (64..128).contains(&o[1]) {
        "carrier-grade NAT (100.64.0.0/10)"
    } else if a.is_multicast() {
        "multicast (224.0.0.0/4)"
    } else if a.is_broadcast() {
        "broadcast (255.255.255.255)"
    } else if a.is_documentation() {
        "documentation (TEST-NET, RFC 5737)"
    } else if o[0] == 198 && (o[1] == 18 || o[1] == 19) {
        "benchmarking (198.18.0.0/15)"
    } else if o[0] >= 240 {
        "reserved (240.0.0.0/4)"
    } else {
        "public (globally routable)"
    }
}

fn v6_kind(a: Ipv6Addr) -> &'static str {
    let s = a.segments();
    if a.is_unspecified() {
        "unspecified (::)"
    } else if a.is_loopback() {
        "loopback (::1)"
    } else if a.is_multicast() {
        "multicast (ff00::/8)"
    } else if s[0] & 0xffc0 == 0xfe80 {
        "link-local (fe80::/10)"
    } else if s[0] & 0xfe00 == 0xfc00 {
        "unique local / private (fc00::/7)"
    } else if s[0] == 0x2001 && s[1] == 0x0db8 {
        "documentation (2001:db8::/32)"
    } else if a.to_ipv4_mapped().is_some() {
        "IPv4-mapped (::ffff:0:0/96)"
    } else if s[0] & 0xe000 == 0x2000 {
        "global unicast (2000::/3)"
    } else {
        "reserved / other"
    }
}

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "network_subnet_calculator",
            group: "network",
            description: "Subnet details for an IPv4 address + prefix (or IPv6/prefix): network, broadcast, mask, wildcard, host range and count; optional split into smaller subnets.",
            keywords: "subnet calculator cidr netmask network broadcast hosts ip range ipv4 ipv6 prefix",
            params: vec![
                req(
                    "ip_address",
                    Ty::Str,
                    "e.g. 192.168.1.10 or 192.168.1.10/24 or 2001:db8::1/48",
                ),
                opt(
                    "cidr",
                    Ty::Str,
                    "prefix length or mask (if not in ip_address)",
                ),
                opt(
                    "split_into",
                    Ty::Int,
                    "new prefix length to divide the network into",
                ),
            ],
            access: Access::Pure,
            run: subnet,
        },
        Tool {
            name: "network_ip_info",
            group: "network",
            description: "Information about an IPv4 or IPv6 address: type (private/public/loopback/…), class, decimal/hex/binary forms, reverse DNS name.",
            keywords: "ip address info private public class loopback ipv4 ipv6 reverse dns",
            params: vec![req("ip_address", Ty::Str, "IPv4 or IPv6 address")],
            access: Access::Pure,
            run: ip_info,
        },
        Tool {
            name: "network_cidr_range",
            group: "network",
            description: "List the addresses in an IPv4 CIDR range (up to 256 shown), or turn a start–end range into the minimal CIDR blocks.",
            keywords: "cidr range list ip addresses block start end",
            params: vec![req(
                "cidr_notation",
                Ty::Str,
                "e.g. 192.168.1.0/28, or 10.0.0.5-10.0.0.20",
            )],
            access: Access::Pure,
            run: cidr_range,
        },
        Tool {
            name: "network_port_reference",
            group: "network",
            description: "Look up common network ports by number or service name (SSH, MySQL, 443…), with port classification.",
            keywords: "port number service tcp udp well-known ssh http https mysql postgres rdp",
            params: vec![req("query", Ty::Str, "port number or service name")],
            access: Access::Pure,
            run: port_ref,
        },
        Tool {
            name: "network_subnet_compare",
            group: "network",
            description: "Check whether two IPv4 addresses are on the same subnet for a given mask or prefix.",
            keywords: "same subnet compare two ip addresses mask network",
            params: vec![
                req("ip1", Ty::Str, "first address"),
                req("ip2", Ty::Str, "second address"),
                req(
                    "subnet_mask",
                    Ty::Str,
                    "mask (255.255.255.0) or prefix (24)",
                ),
            ],
            access: Access::Pure,
            run: compare,
        },
    ]
}

fn subnet(_: &Ctx, a: &Args) -> Result<String> {
    let raw = a.str("ip_address")?;
    let (addr, pfx) = match raw.split_once('/') {
        Some((x, p)) => (x.trim().to_string(), Some(p.to_string())),
        None => (raw.trim().to_string(), a.opt_str("cidr")),
    };
    let pfx = pfx.ok_or_else(|| anyhow!("give a prefix: '192.168.1.0/24' or cidr=24"))?;
    if let Ok(v6) = addr.parse::<Ipv6Addr>() {
        let p: u32 = pfx
            .trim()
            .parse()
            .map_err(|_| anyhow!("IPv6 prefix must be a number"))?;
        if p > 128 {
            bail!("IPv6 prefix must be 0–128");
        }
        let m: u128 = if p == 0 { 0 } else { u128::MAX << (128 - p) };
        let n = u128::from(v6) & m;
        let last = n | !m;
        let count = if p == 0 {
            "2^128".to_string()
        } else {
            format!(
                "2^{} = {}",
                128 - p,
                if p >= 1 && 128 - p < 128 {
                    (1u128 << (128 - p)).to_string()
                } else {
                    String::new()
                }
            )
        };
        return Ok(format!(
            "{}Address: {v6}\nPrefix: /{p}\nNetwork: {}/{p}\nFirst:   {}\nLast:    {}\nAddresses: {count}\nType: {}{}",
            heading("IPv6 Subnet"),
            Ipv6Addr::from(n),
            Ipv6Addr::from(n),
            Ipv6Addr::from(last),
            v6_kind(v6),
            if p == 64 {
                "\n(/64 is the standard size for a single LAN segment)"
            } else {
                ""
            }
        ));
    }
    let a4 = u32::from(v4(&addr)?);
    let p = prefix_of(&pfx)?;
    let m = mask(p);
    let net = a4 & m;
    let bc = net | !m;
    let (first, last, hosts) = match p {
        32 => (net, net, 1u64),
        31 => (net, bc, 2),
        _ => (net + 1, bc - 1, (1u64 << (32 - p)) - 2),
    };
    let mut s = heading("IPv4 Subnet")
        + &format!(
            "Address:   {}/{p}\nNetwork:   {}\nBroadcast: {}\nMask:      {} (/{p})\nWildcard:  {}\nHosts:     {} – {}\nUsable hosts: {hosts}{}\nTotal addresses: {}\nType: {}\n\nBinary\n  address: {}\n  mask:    {}",
            ip(a4),
            ip(net),
            if p >= 31 {
                "n/a".into()
            } else {
                ip(bc).to_string()
            },
            ip(m),
            ip(!m),
            ip(first),
            ip(last),
            if p == 31 {
                " (point-to-point link, RFC 3021)"
            } else {
                ""
            },
            1u64 << (32 - p),
            v4_kind(ip(a4)),
            dotted_bin(a4),
            dotted_bin(m)
        );
    if let Some(np) = a.opt_i64("split_into")? {
        let np = np as u32;
        if np <= p || np > 32 {
            bail!("split_into must be a longer prefix than /{p} (up to 32)");
        }
        let n = 1u64 << (np - p);
        let size = 1u64 << (32 - np);
        s += &format!("\n\nSplit into {n} × /{np} ({size} addresses each):\n");
        for i in 0..n.min(64) {
            let st = net as u64 + i * size;
            s += &format!(
                "  {}/{np}  ({} – {})\n",
                ip(st as u32),
                ip(st as u32),
                ip((st + size - 1) as u32)
            );
        }
        if n > 64 {
            s += &format!("  … {} more\n", n - 64);
        }
    }
    Ok(s.trim_end().to_string())
}

fn ip_info(_: &Ctx, a: &Args) -> Result<String> {
    let raw = a.str("ip_address")?;
    match raw
        .trim()
        .parse::<IpAddr>()
        .map_err(|_| anyhow!("'{}' is not an IP address", raw.trim()))?
    {
        IpAddr::V4(x) => {
            let v = u32::from(x);
            let o = x.octets();
            let class = match o[0] {
                0..=127 => "A (default /8)",
                128..=191 => "B (default /16)",
                192..=223 => "C (default /24)",
                224..=239 => "D (multicast)",
                _ => "E (reserved)",
            };
            Ok(format!(
                "{}Address: {x}\nType: {}\nClass: {class} (classful addressing is historical; CIDR is used today)\n\nDecimal: {v}\nHex:     0x{v:08X}\nBinary:  {}\nIPv4-mapped IPv6: ::ffff:{x}\nReverse DNS: {}.{}.{}.{}.in-addr.arpa",
                heading("IP Address Info"),
                v4_kind(x),
                dotted_bin(v),
                o[3],
                o[2],
                o[1],
                o[0]
            ))
        }
        IpAddr::V6(x) => {
            let full = x
                .segments()
                .iter()
                .map(|s| format!("{s:04x}"))
                .collect::<Vec<_>>()
                .join(":");
            let nibbles: String = full
                .replace(':', "")
                .chars()
                .rev()
                .map(|c| format!("{c}."))
                .collect();
            Ok(format!(
                "{}Address: {x}\nExpanded: {full}\nType: {}{}\nReverse DNS: {nibbles}ip6.arpa",
                heading("IP Address Info"),
                v6_kind(x),
                x.to_ipv4_mapped()
                    .map(|v| format!("\nEmbedded IPv4: {v}"))
                    .unwrap_or_default()
            ))
        }
    }
}

/// Minimal set of CIDR blocks covering [start, end].
fn range_to_cidrs(mut start: u64, end: u64) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    while start <= end {
        let mut size = if start == 0 {
            32
        } else {
            (start as u32).trailing_zeros().min(32)
        };
        while size > 0 && start + (1u64 << size) - 1 > end {
            size -= 1;
        }
        out.push((start as u32, 32 - size));
        start += 1u64 << size;
    }
    out
}

fn cidr_range(_: &Ctx, a: &Args) -> Result<String> {
    let raw = a.str("cidr_notation")?;
    if let Some((x, y)) = raw.split_once('-').filter(|_| !raw.contains('/')) {
        let (s, e) = (u32::from(v4(x)?), u32::from(v4(y)?));
        if e < s {
            bail!("end is before start");
        }
        let blocks = range_to_cidrs(s as u64, e as u64);
        let mut out = heading("Range → CIDR")
            + &format!(
                "{} – {} ({} addresses) = {} block(s):\n",
                ip(s),
                ip(e),
                e as u64 - s as u64 + 1,
                blocks.len()
            );
        for (b, p) in blocks {
            out += &format!("  {}/{p}\n", ip(b));
        }
        return Ok(out.trim_end().to_string());
    }
    let (x, p) = raw.split_once('/').ok_or_else(|| {
        anyhow!("use CIDR like 192.168.1.0/28, or a range like 10.0.0.5-10.0.0.20")
    })?;
    let p = prefix_of(p)?;
    let net = u32::from(v4(x)?) & mask(p);
    let total = 1u64 << (32 - p);
    let show = total.min(256);
    let mut out = heading("CIDR Range")
        + &format!(
            "{}/{p}: {} – {} ({total} addresses)\n\n",
            ip(net),
            ip(net),
            ip((net as u64 + total - 1) as u32)
        );
    for i in 0..show {
        let v = (net as u64 + i) as u32;
        let tag = if p < 31 && i == 0 {
            "  (network)"
        } else if p < 31 && i == total - 1 {
            "  (broadcast)"
        } else {
            ""
        };
        out += &format!("{}{tag}\n", ip(v));
    }
    if total > show {
        out += &format!("… {} more not shown\n", total - show);
    }
    Ok(out.trim_end().to_string())
}

fn port_class(p: u32) -> &'static str {
    match p {
        0..=1023 => "well-known (0–1023, needs admin/root to bind on most systems)",
        1024..=49151 => "registered (1024–49151)",
        _ => "dynamic/ephemeral (49152–65535)",
    }
}

fn port_ref(_: &Ctx, a: &Args) -> Result<String> {
    let q = a.str("query")?.trim().to_string();
    let hits: Vec<_> = match q.parse::<u32>() {
        Ok(n) => {
            if n > 65535 {
                bail!("ports are 0–65535");
            }
            PORTS.iter().filter(|e| e.0 as u32 == n).collect()
        }
        Err(_) => {
            let l = q.to_lowercase();
            PORTS
                .iter()
                .filter(|e| e.2.to_lowercase().contains(&l) || e.3.to_lowercase().contains(&l))
                .collect()
        }
    };
    if hits.is_empty() {
        return Ok(match q.parse::<u32>() {
            Ok(n) => format!(
                "Port {n} is not in the reference table.\nClassification: {}",
                port_class(n)
            ),
            Err(_) => format!(
                "No port found for '{q}'. Try a number (22) or a service (SSH, PostgreSQL)."
            ),
        });
    }
    let mut s = heading("Port Reference");
    for (p, proto, svc, desc) in hits {
        s += &format!("{p}/{proto}  {svc}: {desc}\n  {}\n", port_class(*p as u32));
    }
    Ok(s.trim_end().to_string())
}

fn compare(_: &Ctx, a: &Args) -> Result<String> {
    let x = u32::from(v4(&a.str("ip1")?)?);
    let y = u32::from(v4(&a.str("ip2")?)?);
    let p = prefix_of(&a.str("subnet_mask")?)?;
    let m = mask(p);
    let same = x & m == y & m;
    let common = (x ^ y).leading_zeros();
    Ok(format!(
        "{}{} → network {}/{p}\n{} → network {}/{p}\n\nSame subnet: {}\nLongest common prefix: /{common} ({}/{common})",
        heading("Subnet Comparison"),
        ip(x),
        ip(x & m),
        ip(y),
        ip(y & m),
        if same {
            "YES — they can talk directly"
        } else {
            "NO — traffic must go through a router"
        },
        ip(x & mask(common)),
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
    fn networking() {
        let s = run(
            subnet,
            json!({"ip_address": "192.168.1.130/26", "split_into": 28}),
        );
        assert!(
            s.contains("Network:   192.168.1.128")
                && s.contains("Broadcast: 192.168.1.191")
                && s.contains("Usable hosts: 62"),
            "{s}"
        );
        assert!(s.contains("192.168.1.176/28"), "{s}");
        assert!(
            run(
                subnet,
                json!({"ip_address": "10.0.0.1", "cidr": "255.255.240.0"})
            )
            .contains("Network:   10.0.0.0")
        );
        assert!(
            run(ip_info, json!({"ip_address": "172.20.1.1"})).contains("private (172.16.0.0/12")
        );
        assert!(run(ip_info, json!({"ip_address": "fe80::1"})).contains("link-local"));
        let r = run(cidr_range, json!({"cidr_notation": "10.0.0.5-10.0.0.20"}));
        assert!(
            r.contains("10.0.0.5/32")
                && r.contains("10.0.0.8/29")
                && r.contains("10.0.0.16/30")
                && r.contains("10.0.0.20/32"),
            "{r}"
        );
        assert!(run(port_ref, json!({"query": "postgres"})).contains("5432"));
        assert!(
            run(
                compare,
                json!({"ip1": "192.168.1.10", "ip2": "192.168.1.200", "subnet_mask": "25"})
            )
            .contains("Same subnet: NO")
        );
    }
}
