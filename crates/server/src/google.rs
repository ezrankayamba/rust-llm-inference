//! Google ID tokens (`Sign in with Google`) as API credentials: RS256 JWTs checked against
//! Google's published keys, the audience set to this server's OAuth client ID.

use aws_lc_rs::signature::{RSA_PKCS1_2048_8192_SHA256, RsaPublicKeyComponents};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CERTS_URL: &str = "https://www.googleapis.com/oauth2/v3/certs";
const ISSUERS: [&str; 2] = ["accounts.google.com", "https://accounts.google.com"];
/// How long keys are kept when Google's response doesn't say.
const DEFAULT_MAX_AGE: Duration = Duration::from_secs(3600);
/// A token naming a key we don't hold refetches at most this often, so forged key IDs can't
/// turn every request into a call to Google.
const MIN_REFETCH: Duration = Duration::from_secs(60);
/// Clock difference tolerated on `exp`.
const LEEWAY_SECS: u64 = 60;

/// RSA modulus and exponent, big-endian, by key ID.
pub type Keys = HashMap<String, (Vec<u8>, Vec<u8>)>;
type Fetch = Box<dyn Fn() -> Result<(Keys, Duration), String> + Send + Sync>;

pub struct GoogleAuth {
    client_id: String,
    fetch: Fetch,
    cache: Mutex<Cache>,
}

struct Cache {
    keys: Keys,
    expires: Instant,
    fetched: Option<Instant>,
}

impl GoogleAuth {
    pub fn new(client_id: String) -> Self {
        Self::with_fetch(client_id, Box::new(fetch_google_keys))
    }

    pub fn with_fetch(client_id: String, fetch: Fetch) -> Self {
        let now = Instant::now();
        Self {
            client_id,
            fetch,
            cache: Mutex::new(Cache {
                keys: Keys::new(),
                expires: now,
                fetched: None,
            }),
        }
    }

    pub fn client_id(&self) -> &str {
        &self.client_id
    }

    /// The token's verified email address, or why it was refused.
    pub fn verify(&self, token: &str) -> Result<String, String> {
        let mut parts = token.split('.');
        let (Some(h), Some(p), Some(s), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err("not a JWT".into());
        };
        let header = decode_json(h)?;
        if header["alg"] != "RS256" {
            return Err("alg is not RS256".into());
        }
        let kid = header["kid"].as_str().ok_or("no kid")?;
        let (n, e) = self.key(kid)?;
        let sig = B64.decode(s).map_err(|_| "bad signature encoding")?;
        let signed = &token[..h.len() + 1 + p.len()];
        RsaPublicKeyComponents { n: &n, e: &e }
            .verify(&RSA_PKCS1_2048_8192_SHA256, signed.as_bytes(), &sig)
            .map_err(|_| "bad signature")?;

        let claims = decode_json(p)?;
        if claims["aud"] != self.client_id.as_str() {
            return Err("wrong audience".into());
        }
        if !ISSUERS.iter().any(|i| claims["iss"] == *i) {
            return Err("wrong issuer".into());
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let exp = claims["exp"].as_u64().ok_or("no exp")?;
        if exp + LEEWAY_SECS < now {
            return Err("expired".into());
        }
        if claims["email_verified"] != true {
            return Err("email not verified".into());
        }
        Ok(claims["email"].as_str().unwrap_or_default().to_owned())
    }

    fn key(&self, kid: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
        let mut c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        let stale = now >= c.expires;
        let unknown = !c.keys.contains_key(kid);
        let may_refetch = c
            .fetched
            .is_none_or(|t| now.duration_since(t) >= MIN_REFETCH);
        if stale || (unknown && may_refetch) {
            c.fetched = Some(now);
            match (self.fetch)() {
                Ok((keys, max_age)) => {
                    c.keys = keys;
                    c.expires = now + max_age;
                }
                // Keys that have only just expired still beat refusing everyone while Google
                // is unreachable; with none at all every token fails below.
                Err(e) => eprintln!("google-auth: fetching keys failed: {e}"),
            }
        }
        c.keys.get(kid).cloned().ok_or_else(|| "unknown key".into())
    }
}

fn decode_json(part: &str) -> Result<Value, String> {
    let bytes = B64.decode(part).map_err(|_| "bad base64")?;
    serde_json::from_slice(&bytes).map_err(|_| "bad JSON".into())
}

fn fetch_google_keys() -> Result<(Keys, Duration), String> {
    let mut resp = ureq::get(CERTS_URL).call().map_err(|e| e.to_string())?;
    let max_age = resp
        .headers()
        .get("cache-control")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.split(',')
                .find_map(|d| d.trim().strip_prefix("max-age=")?.parse().ok())
        })
        .map_or(DEFAULT_MAX_AGE, Duration::from_secs);
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    Ok((parse_jwks(&body)?, max_age))
}

pub fn parse_jwks(body: &str) -> Result<Keys, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
    let mut keys = Keys::new();
    for k in v["keys"].as_array().ok_or("no keys")? {
        if let (Some(kid), Some(n), Some(e), "RSA") = (
            k["kid"].as_str(),
            k["n"].as_str(),
            k["e"].as_str(),
            k["kty"].as_str().unwrap_or(""),
        ) {
            let dec = |s: &str| B64.decode(s).map_err(|_| format!("key {kid}: bad base64"));
            keys.insert(kid.to_owned(), (dec(n)?, dec(e)?));
        }
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::rand::SystemRandom;
    use aws_lc_rs::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
    use serde_json::json;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A 2048-bit key made for these tests only (`openssl genpkey -algorithm RSA`, then
    /// `openssl pkcs8 -topk8 -nocrypt` since LibreSSL writes PKCS#1), and its public
    /// half as Google publishes keys, under kid "k1".
    const TEST_KEY: &[u8] = include_bytes!("../tests/fixtures/test_rsa_pkcs8.der");
    const TEST_JWKS: &str = include_str!("../tests/fixtures/test_jwks.json");
    const CLIENT: &str = "client-1.apps.googleusercontent.com";

    fn keypair() -> RsaKeyPair {
        RsaKeyPair::from_pkcs8(TEST_KEY).unwrap()
    }

    fn token(kp: &RsaKeyPair, kid: &str, claims: Value) -> String {
        let h = B64.encode(json!({"alg": "RS256", "kid": kid, "typ": "JWT"}).to_string());
        let p = B64.encode(claims.to_string());
        let signed = format!("{h}.{p}");
        let mut sig = vec![0; kp.public_modulus_len()];
        kp.sign(
            &RSA_PKCS1_SHA256,
            &SystemRandom::new(),
            signed.as_bytes(),
            &mut sig,
        )
        .unwrap();
        format!("{signed}.{}", B64.encode(sig))
    }

    fn now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    fn claims() -> Value {
        json!({"iss": "https://accounts.google.com", "aud": CLIENT, "exp": now() + 3600,
               "email": "a@example.com", "email_verified": true})
    }

    fn auth(fetches: Arc<AtomicUsize>) -> GoogleAuth {
        GoogleAuth::with_fetch(
            CLIENT.into(),
            Box::new(move || {
                fetches.fetch_add(1, Ordering::SeqCst);
                Ok((parse_jwks(TEST_JWKS)?, Duration::from_secs(3600)))
            }),
        )
    }

    fn with(f: impl FnOnce(&mut Value)) -> Value {
        let mut c = claims();
        f(&mut c);
        c
    }

    #[test]
    fn accepts_a_valid_token() {
        let a = auth(Arc::default());
        assert_eq!(
            a.verify(&token(&keypair(), "k1", claims())),
            Ok("a@example.com".into())
        );
    }

    #[test]
    fn refuses_bad_claims() {
        let a = auth(Arc::default());
        let kp = keypair();
        for (c, why) in [
            (with(|c| c["aud"] = json!("other")), "wrong audience"),
            (with(|c| c["iss"] = json!("evil.example")), "wrong issuer"),
            (
                with(|c| c["exp"] = json!(now() - LEEWAY_SECS - 10)),
                "expired",
            ),
            (
                with(|c| c["email_verified"] = json!(false)),
                "email not verified",
            ),
        ] {
            assert_eq!(a.verify(&token(&kp, "k1", c)), Err(why.into()));
        }
    }

    #[test]
    fn refuses_a_tampered_token() {
        let a = auth(Arc::default());
        let t = token(&keypair(), "k1", claims());
        let mut parts: Vec<&str> = t.split('.').collect();
        let forged = B64.encode(with(|c| c["email"] = json!("b@example.com")).to_string());
        parts[1] = &forged;
        assert_eq!(a.verify(&parts.join(".")), Err("bad signature".into()));
        assert_eq!(a.verify("not-a-jwt"), Err("not a JWT".into()));
    }

    #[test]
    fn unknown_key_ids_refetch_at_most_once_a_minute() {
        let fetches = Arc::new(AtomicUsize::new(0));
        let a = auth(fetches.clone());
        let kp = keypair();
        assert!(a.verify(&token(&kp, "k1", claims())).is_ok());
        for _ in 0..5 {
            assert_eq!(
                a.verify(&token(&kp, "k9", claims())),
                Err("unknown key".into())
            );
        }
        assert_eq!(fetches.load(Ordering::SeqCst), 1);
    }

    /// Needs the network: `cargo test -p rli-server --features google-auth -- --ignored`.
    #[test]
    #[ignore]
    fn fetches_googles_keys() {
        let (keys, max_age) = fetch_google_keys().unwrap();
        assert!(!keys.is_empty());
        assert!(keys.values().all(|(n, _)| n.len() >= 256));
        assert!(max_age > Duration::ZERO);
    }

    #[test]
    fn parses_googles_jwks_shape() {
        let body = r#"{"keys":[{"kty":"RSA","kid":"abc","n":"AQAB","e":"AQAB","alg":"RS256","use":"sig"},
                                {"kty":"EC","kid":"ec1","x":"AA","y":"AA"}]}"#;
        let keys = parse_jwks(body).unwrap();
        assert_eq!(keys.len(), 1);
        assert_eq!(keys["abc"].1, vec![1, 0, 1]);
    }
}
