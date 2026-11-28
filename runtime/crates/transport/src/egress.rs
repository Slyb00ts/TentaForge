// =============================================================================
// File: egress.rs
// Description: The egress/SSRF policy for fetching a remote resource: what may be asked for, what
//              the name is allowed to resolve to, and what has to be true before bytes are
//              published.
// Example: let approved = policy.approve(&url, &mut resolver)?;
// =============================================================================

use crate::error::{BlockedAddressClass, TransportError, TransportErrorKind, TransportResult};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// The longest URL this parser will look at. A length nobody bounded is a length an attacker picks.
pub const MAX_URL_BYTES: usize = 2_048;

/// The longest host name this parser will look at.
pub const MAX_HOST_BYTES: usize = 253;

/// A URL, after parsing and before any policy decision.
///
/// The parser is deliberately small and refuses everything it does not understand — userinfo,
/// non-ASCII, control characters, an empty host, a port that does not fit. A URL with a `@` in the
/// authority is the classic way to make a host allowlist read the wrong half of the string, so it
/// is refused rather than resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestUrl {
    scheme: String,
    host: String,
    port: Option<u16>,
    path: String,
}

impl RequestUrl {
    /// Parses untrusted text.
    pub fn parse(text: &str) -> TransportResult<Self> {
        if text.len() > MAX_URL_BYTES || text.is_empty() {
            return Err(TransportError::new(
                TransportErrorKind::EgressSchemeNotAllowed,
            ));
        }
        if !text.is_ascii() || text.bytes().any(|byte| byte <= 0x20 || byte == 0x7f) {
            return Err(TransportError::new(
                TransportErrorKind::EgressSchemeNotAllowed,
            ));
        }
        let Some((scheme, rest)) = text.split_once("://") else {
            return Err(TransportError::new(
                TransportErrorKind::EgressSchemeNotAllowed,
            ));
        };
        if scheme.is_empty()
            || !scheme
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'+')
        {
            return Err(TransportError::new(
                TransportErrorKind::EgressSchemeNotAllowed,
            ));
        }
        let (authority, path) = match rest.find('/') {
            Some(index) => rest.split_at(index),
            None => (rest, "/"),
        };
        // Userinfo is refused outright. `https://allowed.example@169.254.169.254/` has an authority
        // whose *host* is the metadata address and whose prefix reads like the allowlisted name.
        if authority.contains('@') {
            return Err(TransportError::new(
                TransportErrorKind::EgressHostNotAllowed,
            ));
        }
        let (host, port) = split_authority(authority)?;
        if host.is_empty() || host.len() > MAX_HOST_BYTES {
            return Err(TransportError::new(
                TransportErrorKind::EgressHostNotAllowed,
            ));
        }
        Ok(Self {
            scheme: scheme.to_owned(),
            host,
            port,
            path: path.to_owned(),
        })
    }

    #[must_use]
    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }

    #[must_use]
    pub const fn port(&self) -> Option<u16> {
        self.port
    }

    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }
}

fn split_authority(authority: &str) -> TransportResult<(String, Option<u16>)> {
    // A bracketed IPv6 literal: `[::1]:8080`.
    if let Some(rest) = authority.strip_prefix('[') {
        let Some((literal, tail)) = rest.split_once(']') else {
            return Err(TransportError::new(
                TransportErrorKind::EgressHostNotAllowed,
            ));
        };
        let port = parse_port(tail)?;
        return Ok((literal.to_ascii_lowercase(), port));
    }
    match authority.rsplit_once(':') {
        Some((host, port)) => Ok((
            host.to_ascii_lowercase(),
            Some(
                port.parse::<u16>()
                    .map_err(|_| TransportError::new(TransportErrorKind::EgressHostNotAllowed))?,
            ),
        )),
        None => Ok((authority.to_ascii_lowercase(), None)),
    }
}

fn parse_port(tail: &str) -> TransportResult<Option<u16>> {
    if tail.is_empty() {
        return Ok(None);
    }
    let Some(digits) = tail.strip_prefix(':') else {
        return Err(TransportError::new(
            TransportErrorKind::EgressHostNotAllowed,
        ));
    };
    digits
        .parse::<u16>()
        .map(Some)
        .map_err(|_| TransportError::new(TransportErrorKind::EgressHostNotAllowed))
}

/// Classifies an address against the ranges the policy blocks.
///
/// `None` means the address is not in a blocked class — it does **not** mean the address is
/// allowed; the host allowlist is a separate check and both have to pass.
#[must_use]
pub fn blocked_class(address: IpAddr) -> Option<BlockedAddressClass> {
    match address {
        IpAddr::V4(v4) => blocked_v4(v4),
        IpAddr::V6(v6) => blocked_v6(v6),
    }
}

fn blocked_v4(address: Ipv4Addr) -> Option<BlockedAddressClass> {
    let octets = address.octets();
    // The cloud metadata endpoints, named before the ranges that contain them so the report says
    // "metadata" rather than "link-local".
    let metadata = [
        Ipv4Addr::new(169, 254, 169, 254),
        Ipv4Addr::new(169, 254, 170, 2),
        Ipv4Addr::new(100, 100, 100, 200),
    ];
    if metadata.contains(&address) {
        return Some(BlockedAddressClass::Metadata);
    }
    if address.is_unspecified() {
        return Some(BlockedAddressClass::Unspecified);
    }
    if address.is_loopback() {
        return Some(BlockedAddressClass::Loopback);
    }
    if address.is_link_local() {
        return Some(BlockedAddressClass::LinkLocal);
    }
    if address.is_broadcast() {
        return Some(BlockedAddressClass::Broadcast);
    }
    if address.is_multicast() {
        return Some(BlockedAddressClass::Multicast);
    }
    if address.is_private() {
        return Some(BlockedAddressClass::Private);
    }
    // 100.64.0.0/10, carrier-grade NAT. `Ipv4Addr::is_shared` is not stable, so the range is
    // written out; the test walks the boundary addresses rather than trusting the arithmetic.
    let Some(&first) = octets.first() else {
        return Some(BlockedAddressClass::Unspecified);
    };
    let Some(&second) = octets.get(1) else {
        return Some(BlockedAddressClass::Unspecified);
    };
    if first == 100 && (64..=127).contains(&second) {
        return Some(BlockedAddressClass::Private);
    }
    None
}

fn blocked_v6(address: Ipv6Addr) -> Option<BlockedAddressClass> {
    if address == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254) {
        return Some(BlockedAddressClass::Metadata);
    }
    if address.is_unspecified() {
        return Some(BlockedAddressClass::Unspecified);
    }
    if address.is_loopback() {
        return Some(BlockedAddressClass::Loopback);
    }
    if address.is_multicast() {
        return Some(BlockedAddressClass::Multicast);
    }
    let segments = address.segments();
    let Some(&first) = segments.first() else {
        return Some(BlockedAddressClass::Unspecified);
    };
    // fe80::/10 link-local, fc00::/7 unique local.
    if first & 0xffc0 == 0xfe80 {
        return Some(BlockedAddressClass::LinkLocal);
    }
    if first & 0xfe00 == 0xfc00 {
        return Some(BlockedAddressClass::Private);
    }
    // An IPv4-mapped address carries an IPv4 policy decision, not an IPv6 one. `::ffff:127.0.0.1`
    // is loopback however it is spelled.
    if let Some(mapped) = address.to_ipv4_mapped() {
        return blocked_v4(mapped);
    }
    None
}

/// Turns a host name into addresses. A deployment supplies the real one; a test supplies one whose
/// answer changes between calls, which is how per-connection revalidation is proved.
pub trait EgressResolver {
    fn resolve(&mut self, host: &str) -> TransportResult<Vec<IpAddr>>;
}

/// Whether the transport must use TLS with hostname verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsRequirement {
    /// TLS with hostname verification, always.
    RequiredWithHostnameVerification,
    /// Not required. Only legal for a scheme the policy declared plaintext-safe.
    NotRequired,
}

/// The bounds a fetch runs under. All four, always; there is no unlimited variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchLimits {
    pub max_bytes: u64,
    pub max_duration_ms: u64,
    pub max_redirects: u32,
    pub max_bytes_per_second: u64,
}

impl FetchLimits {
    /// Builds the bounds, refusing a zero anywhere. A zero limit is not "unlimited"; it is a
    /// configuration mistake that would read as unlimited if it were accepted.
    pub fn new(
        max_bytes: u64,
        max_duration_ms: u64,
        max_redirects: u32,
        max_bytes_per_second: u64,
    ) -> TransportResult<Self> {
        if max_bytes == 0 {
            return Err(TransportError::new(
                TransportErrorKind::EgressSizeLimitExceeded { limit: 0 },
            ));
        }
        if max_duration_ms == 0 {
            return Err(TransportError::new(
                TransportErrorKind::EgressTimeLimitExceeded { limit_ms: 0 },
            ));
        }
        if max_bytes_per_second == 0 {
            return Err(TransportError::new(
                TransportErrorKind::EgressBandwidthLimitExceeded {
                    limit_bytes_per_second: 0,
                },
            ));
        }
        Ok(Self {
            max_bytes,
            max_duration_ms,
            max_redirects,
            max_bytes_per_second,
        })
    }
}

/// The egress policy: what may be fetched, from where, and under what limits.
#[derive(Clone, Debug)]
pub struct EgressPolicy {
    schemes: BTreeSet<String>,
    hosts: BTreeSet<String>,
    /// Addresses an administrator explicitly allowed despite their class. Empty by default: the
    /// blocked classes are blocked, and an exception is a deliberate entry with a name on it.
    permitted_exceptions: BTreeSet<IpAddr>,
    tls: TlsRequirement,
    limits: FetchLimits,
}

/// A single approved connection: the exact address this attempt will use.
///
/// Approval is per connection, not per name. Every attempt — the first and every redirect — goes
/// back through [`EgressPolicy::approve`], because a name that answered with an allowed address a
/// moment ago can answer with the metadata address now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovedConnection {
    pub host: String,
    pub address: IpAddr,
    pub port: Option<u16>,
    pub tls: TlsRequirement,
}

impl EgressPolicy {
    /// Builds the policy. An empty scheme or host allowlist is refused: an allowlist that allows
    /// nothing is indistinguishable from one nobody configured, and the second is the dangerous
    /// one to guess at.
    pub fn new(
        schemes: &[&str],
        hosts: &[&str],
        tls: TlsRequirement,
        limits: FetchLimits,
    ) -> TransportResult<Self> {
        if schemes.is_empty() {
            return Err(TransportError::new(
                TransportErrorKind::EgressSchemeNotAllowed,
            ));
        }
        if hosts.is_empty() {
            return Err(TransportError::new(
                TransportErrorKind::EgressHostNotAllowed,
            ));
        }
        Ok(Self {
            schemes: schemes.iter().map(|s| s.to_ascii_lowercase()).collect(),
            hosts: hosts.iter().map(|h| h.to_ascii_lowercase()).collect(),
            permitted_exceptions: BTreeSet::new(),
            tls,
            limits,
        })
    }

    /// Adds an address that is allowed despite being in a blocked class — the "explicitly permitted
    /// administrative endpoint" chapter 33 carves out.
    pub fn permit_address(&mut self, address: IpAddr) {
        self.permitted_exceptions.insert(address);
    }

    #[must_use]
    pub const fn limits(&self) -> FetchLimits {
        self.limits
    }

    /// Decides one connection attempt.
    ///
    /// Scheme, then host, then TLS, then **resolve and check every address the name answers with**.
    /// If any answer is in a blocked class the attempt is refused — not "use the first good one",
    /// because a name that answers with both is a name being used to smuggle one past the check.
    pub fn approve(
        &self,
        url: &RequestUrl,
        resolver: &mut dyn EgressResolver,
    ) -> TransportResult<ApprovedConnection> {
        if !self.schemes.contains(url.scheme()) {
            return Err(TransportError::new(
                TransportErrorKind::EgressSchemeNotAllowed,
            ));
        }
        if !self.hosts.contains(url.host()) {
            return Err(TransportError::new(
                TransportErrorKind::EgressHostNotAllowed,
            ));
        }
        if self.tls == TlsRequirement::RequiredWithHostnameVerification && url.scheme() != "https" {
            return Err(TransportError::new(TransportErrorKind::EgressTlsRequired));
        }
        let addresses = resolver.resolve(url.host())?;
        if addresses.is_empty() {
            return Err(TransportError::new(
                TransportErrorKind::EgressResolutionFailed,
            ));
        }
        for address in &addresses {
            if self.permitted_exceptions.contains(address) {
                continue;
            }
            if let Some(class) = blocked_class(*address) {
                return Err(TransportError::new(
                    TransportErrorKind::EgressAddressBlocked { class },
                ));
            }
        }
        let Some(&address) = addresses.first() else {
            return Err(TransportError::new(
                TransportErrorKind::EgressResolutionFailed,
            ));
        };
        Ok(ApprovedConnection {
            host: url.host().to_owned(),
            address,
            port: url.port(),
            tls: self.tls,
        })
    }

    /// Decides a redirect.
    ///
    /// The redirect target goes through the same [`Self::approve`] — the whole check, resolution
    /// included — plus the redirect count. A redirect that leaves the allowlist is refused with its
    /// own kind so the audit record can tell it apart from a first-hop refusal.
    pub fn approve_redirect(
        &self,
        location: &str,
        redirects_so_far: u32,
        resolver: &mut dyn EgressResolver,
    ) -> TransportResult<ApprovedConnection> {
        if redirects_so_far >= self.limits.max_redirects {
            return Err(TransportError::new(
                TransportErrorKind::EgressRedirectLimitExceeded {
                    limit: self.limits.max_redirects,
                },
            ));
        }
        let url = RequestUrl::parse(location).map_err(|error| {
            TransportError::new(TransportErrorKind::EgressRedirectOutsideAllowlist)
                .with_cause(error)
        })?;
        self.approve(&url, resolver).map_err(|error| {
            TransportError::new(TransportErrorKind::EgressRedirectOutsideAllowlist)
                .with_cause(error)
        })
    }

    /// Checks a body against the size and bandwidth bounds.
    pub fn check_body(&self, bytes: u64, elapsed_ms: u64) -> TransportResult<()> {
        if bytes > self.limits.max_bytes {
            return Err(TransportError::new(
                TransportErrorKind::EgressSizeLimitExceeded {
                    limit: self.limits.max_bytes,
                },
            ));
        }
        if elapsed_ms > self.limits.max_duration_ms {
            return Err(TransportError::new(
                TransportErrorKind::EgressTimeLimitExceeded {
                    limit_ms: self.limits.max_duration_ms,
                },
            ));
        }
        // Bandwidth over the whole transfer, in integer arithmetic. A zero elapsed time is treated
        // as one millisecond rather than as a division by zero.
        let millis = elapsed_ms.max(1);
        let rate = bytes
            .checked_mul(1_000)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?
            / millis;
        if rate > self.limits.max_bytes_per_second {
            return Err(TransportError::new(
                TransportErrorKind::EgressBandwidthLimitExceeded {
                    limit_bytes_per_second: self.limits.max_bytes_per_second,
                },
            ));
        }
        Ok(())
    }
}

/// Bytes that have been fetched but not yet published.
///
/// The only way out of quarantine is [`Quarantine::publish`], which hashes what is actually held
/// and compares it with what the caller expected. There is no accessor that hands the bytes over
/// without the check.
#[derive(Debug)]
pub struct Quarantine {
    bytes: Vec<u8>,
}

impl Quarantine {
    #[must_use]
    pub const fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The digest of what is held.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"tenta-transport-remote-resource-v1\0");
        hasher.update((self.bytes.len() as u64).to_be_bytes());
        hasher.update(&self.bytes);
        hasher.finalize().into()
    }

    /// Releases the bytes if and only if they hash to `expected`.
    ///
    /// The quarantined value is consumed either way, so a caller cannot retry the comparison
    /// against a second guess.
    pub fn publish(self, expected: &[u8; 32]) -> TransportResult<Vec<u8>> {
        if crate::auth::constant_time_eq(&self.digest(), expected) {
            Ok(self.bytes)
        } else {
            Err(TransportError::new(
                TransportErrorKind::EgressDigestMismatch,
            ))
        }
    }
}
