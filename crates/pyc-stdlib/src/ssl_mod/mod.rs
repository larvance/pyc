//! Phase 31 Pure-Rust TLS/SSL Module (`ssl` / `_ssl`) backed by `rustls` + `webpki-roots`.
//!
//! Zero `unsafe`, zero `libssl` ABI drift, full TLS 1.3 / TLS 1.2 support, SNI, ALPN,
//! certificate chain verification, custom CA loading, and static `pyc bundle` compatibility.

use std::io::{self, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

mod socket_ctx;

pub(crate) use socket_ctx::build_ssl_module;
#[allow(unused_imports)]
use socket_ctx::*;

#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::sync::{Arc, Mutex, OnceLock};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::{
    ClientConfig, ClientConnection, Connection, DigitallySignedStruct, RootCertStore, ServerConfig,
    ServerConnection, SignatureScheme,
};

use pyc_rt::fmt;
use pyc_rt::ops;
use pyc_rt::val::PyVal;

use crate::sys_net_mod::{SockInner, extract_socket_handle, sock_io_err};
use crate::{
    as_bytes_exact, as_f64, as_i64, as_str_exact, collect_seq, ensure_exc_subclass,
    extract_payload, kw_get, make_fn, make_module, make_native_obj, make_native_obj_with,
    py_bytes_val, py_dict_val, py_int_val, py_io_err, py_str_val, py_tuple_val, raise_exc,
};

pub(crate) const PROTOCOL_TLS: i64 = 2;
pub(crate) const PROTOCOL_TLS_CLIENT: i64 = 16;
pub(crate) const PROTOCOL_TLS_SERVER: i64 = 17;
const PROTOCOL_TLSV1_2: i64 = 5;

pub(crate) const CERT_NONE: i64 = 0;
pub(crate) const CERT_OPTIONAL: i64 = 1;
pub(crate) const CERT_REQUIRED: i64 = 2;

const OP_NO_SSLV2: i64 = 0x0100_0000;
const OP_NO_SSLV3: i64 = 0x0200_0000;
const OP_NO_TLSV1: i64 = 0x0400_0000;
const OP_NO_TLSV1_1: i64 = 0x1000_0000;
const OP_NO_COMPRESSION: i64 = 0x0002_0000;

fn ring_provider() -> Arc<CryptoProvider> {
    static PROVIDER: OnceLock<Arc<CryptoProvider>> = OnceLock::new();
    Arc::clone(PROVIDER.get_or_init(|| Arc::new(rustls::crypto::ring::default_provider())))
}

/// Custom certificate verifier used ONLY when the user explicitly sets `verify_mode = CERT_NONE`
/// (or disables hostname checking via `check_hostname = False` with custom roots).
#[derive(Debug)]
struct PermissiveCertVerifier {
    algs: WebPkiSupportedAlgorithms,
    verify_chain_only: Option<Arc<dyn ServerCertVerifier>>,
}

impl ServerCertVerifier for PermissiveCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if let Some(ref inner) = self.verify_chain_only {
            match inner.verify_server_cert(
                end_entity,
                intermediates,
                server_name,
                ocsp_response,
                now,
            ) {
                Ok(v) => return Ok(v),
                Err(rustls::Error::InvalidCertificate(
                    rustls::CertificateError::NotValidForName
                    | rustls::CertificateError::NotValidForNameContext { .. },
                )) => return Ok(ServerCertVerified::assertion()),
                Err(e) => return Err(e),
            }
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

pub(crate) struct SslContextState {
    pub(crate) protocol: i64,
    pub(crate) verify_mode: i64,
    pub(crate) check_hostname: bool,
    pub(crate) options: i64,
    pub(crate) roots: RootCertStore,
    pub(crate) cert_chain: Vec<CertificateDer<'static>>,
    pub(crate) private_key: Option<Vec<u8>>,
    pub(crate) alpn_protocols: Vec<Vec<u8>>,
}

impl SslContextState {
    fn new(protocol: i64) -> Self {
        let is_client = protocol == PROTOCOL_TLS_CLIENT;
        Self {
            protocol,
            verify_mode: if is_client { CERT_REQUIRED } else { CERT_NONE },
            check_hostname: is_client,
            options: OP_NO_SSLV2 | OP_NO_SSLV3 | OP_NO_TLSV1 | OP_NO_TLSV1_1,
            roots: RootCertStore::empty(),
            cert_chain: Vec::new(),
            private_key: None,
            alpn_protocols: Vec::new(),
        }
    }

    fn load_default_roots(&mut self) {
        self.roots
            .extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    }

    fn load_pem_certs_from_bytes(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let mut reader = BufReader::new(bytes);
        let mut loaded = 0usize;
        for cert in rustls_pemfile::certs(&mut reader) {
            let der = cert.map_err(|e| format!("failed to parse PEM certificate: {e}"))?;
            self.roots
                .add(der)
                .map_err(|e| format!("invalid CA certificate: {e}"))?;
            loaded += 1;
        }
        Ok(loaded)
    }

    fn load_cert_chain_files(
        &mut self,
        certfile: &str,
        keyfile: Option<&str>,
    ) -> Result<(), String> {
        let cert_bytes = std::fs::read(certfile)
            .map_err(|e| format!("cannot read certfile '{certfile}': {e}"))?;
        let mut cert_reader = BufReader::new(cert_bytes.as_slice());
        let mut chain = Vec::new();
        for c in rustls_pemfile::certs(&mut cert_reader) {
            chain.push(c.map_err(|e| format!("invalid PEM cert in '{certfile}': {e}"))?);
        }
        if chain.is_empty() {
            return Err(format!("no certificates found in '{certfile}'"));
        }
        let key_path = keyfile.unwrap_or(certfile);
        let key_bytes = std::fs::read(key_path)
            .map_err(|e| format!("cannot read keyfile '{key_path}': {e}"))?;
        let mut key_reader = BufReader::new(key_bytes.as_slice());
        let key_opt = rustls_pemfile::private_key(&mut key_reader)
            .map_err(|e| format!("invalid PEM private key in '{key_path}': {e}"))?;
        if key_opt.is_none() {
            return Err(format!("no private key found in '{key_path}'"));
        }
        self.cert_chain = chain;
        self.private_key = Some(key_bytes);
        Ok(())
    }

    fn parse_private_key(&self) -> Result<PrivateKeyDer<'static>, String> {
        let Some(ref raw) = self.private_key else {
            return Err("no certificate/key loaded on SSLContext".to_owned());
        };
        let mut r = BufReader::new(raw.as_slice());
        rustls_pemfile::private_key(&mut r)
            .map_err(|e| format!("invalid private key: {e}"))?
            .ok_or_else(|| "no private key found in SSLContext".to_owned())
    }

    pub(crate) fn build_client_config(&self) -> Result<Arc<ClientConfig>, String> {
        let provider = ring_provider();
        let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("rustls client protocol init error: {e}"))?;

        let mut cfg = if self.verify_mode == CERT_NONE {
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(PermissiveCertVerifier {
                    algs: provider.signature_verification_algorithms,
                    verify_chain_only: None,
                }))
                .with_no_client_auth()
        } else if !self.check_hostname {
            let roots = if self.roots.is_empty() {
                let mut r = RootCertStore::empty();
                r.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
                r
            } else {
                self.roots.clone()
            };
            let webpki = rustls::client::WebPkiServerVerifier::builder_with_provider(
                Arc::new(roots),
                Arc::clone(&provider),
            )
            .build()
            .map_err(|e| format!("rustls verifier build error: {e}"))?;
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(PermissiveCertVerifier {
                    algs: provider.signature_verification_algorithms,
                    verify_chain_only: Some(webpki),
                }))
                .with_no_client_auth()
        } else {
            let roots = if self.roots.is_empty() {
                let mut r = RootCertStore::empty();
                r.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
                r
            } else {
                self.roots.clone()
            };
            builder.with_root_certificates(roots).with_no_client_auth()
        };

        if !self.alpn_protocols.is_empty() {
            cfg.alpn_protocols = self.alpn_protocols.clone();
        }
        Ok(Arc::new(cfg))
    }

    pub(crate) fn build_server_config(&self) -> Result<Arc<ServerConfig>, String> {
        if self.cert_chain.is_empty() {
            return Err("server SSLContext requires load_cert_chain() before wrapping".to_owned());
        }
        let key = self.parse_private_key()?;
        let provider = ring_provider();
        let mut cfg = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("rustls server protocol init error: {e}"))?
            .with_no_client_auth()
            .with_single_cert(self.cert_chain.clone(), key)
            .map_err(|e| format!("invalid server cert/key pair: {e}"))?;
        if !self.alpn_protocols.is_empty() {
            cfg.alpn_protocols = self.alpn_protocols.clone();
        }
        Ok(Arc::new(cfg))
    }
}

pub(crate) struct SslContextHandle(pub(crate) Arc<Mutex<SslContextState>>);

pub(crate) fn extract_ssl_context(v: PyVal) -> Option<Arc<Mutex<SslContextState>>> {
    extract_payload::<SslContextHandle>(v).map(|h| Arc::clone(&h.0))
}

pub(crate) fn default_client_ssl_state() -> SslContextState {
    let mut s = SslContextState::new(PROTOCOL_TLS_CLIENT);
    s.load_default_roots();
    s
}

pub(crate) fn build_client_tls_conn(
    ctx: &SslContextState,
    server_hostname: Option<&str>,
) -> Result<ClientConnection, String> {
    let cfg = ctx.build_client_config()?;
    let host_str = server_hostname
        .filter(|s| !s.is_empty())
        .unwrap_or("localhost");
    let sni = ServerName::try_from(host_str.to_owned())
        .map_err(|e| format!("invalid server_hostname '{host_str}': {e}"))?;
    ClientConnection::new(cfg, sni).map_err(|e| format!("TLS client init failed: {e}"))
}

pub(crate) fn build_server_tls_conn(ctx: &SslContextState) -> Result<ServerConnection, String> {
    let cfg = ctx.build_server_config()?;
    ServerConnection::new(cfg).map_err(|e| format!("TLS server init failed: {e}"))
}

fn ensure_ssl_exceptions() -> (PyVal, PyVal, PyVal, PyVal, PyVal, PyVal) {
    let ssl_err = ensure_exc_subclass("SSLError", "OSError");
    let cert_err = ensure_exc_subclass("SSLCertVerificationError", "SSLError");
    let want_read = ensure_exc_subclass("SSLWantReadError", "SSLError");
    let want_write = ensure_exc_subclass("SSLWantWriteError", "SSLError");
    let eof_err = ensure_exc_subclass("SSLEOFError", "SSLError");
    let zero_err = ensure_exc_subclass("SSLZeroReturnError", "SSLError");
    (ssl_err, cert_err, want_read, want_write, eof_err, zero_err)
}

pub(crate) fn raise_rustls_io_error(e: &io::Error) -> PyVal {
    let _ = ensure_ssl_exceptions();
    if let Some(inner) = e.get_ref()
        && let Some(tls_err) = inner.downcast_ref::<rustls::Error>()
    {
        if matches!(tls_err, rustls::Error::InvalidCertificate(_)) {
            return raise_exc("SSLCertVerificationError", tls_err.to_string());
        }
        return raise_exc("SSLError", tls_err.to_string());
    }
    if e.kind() == io::ErrorKind::WouldBlock {
        return raise_exc("SSLWantReadError", e.to_string());
    }
    if e.kind() == io::ErrorKind::UnexpectedEof {
        return raise_exc("SSLEOFError", e.to_string());
    }
    raise_exc("SSLError", e.to_string())
}

pub(crate) fn tls_version_str(conn: &Connection) -> Option<&'static str> {
    conn.protocol_version().map(|v| match v {
        rustls::ProtocolVersion::TLSv1_3 => "TLSv1.3",
        rustls::ProtocolVersion::TLSv1_2 => "TLSv1.2",
        rustls::ProtocolVersion::TLSv1_1 => "TLSv1.1",
        rustls::ProtocolVersion::TLSv1_0 => "TLSv1",
        _ => "TLS",
    })
}

pub(crate) fn tls_cipher_tuple(conn: &Connection) -> PyVal {
    let Some(suite) = conn.negotiated_cipher_suite() else {
        return PyVal::NONE;
    };
    let name = format!("{:?}", suite.suite());
    let proto = tls_version_str(conn).unwrap_or("TLS");
    let bits = if name.contains("256") || name.contains("CHACHA20") {
        256
    } else {
        128
    };
    py_tuple_val(vec![py_str_val(name), py_str_val(proto), py_int_val(bits)])
}

pub(crate) fn tls_alpn_str(conn: &Connection) -> PyVal {
    match conn.alpn_protocol() {
        Some(p) => py_str_val(String::from_utf8_lossy(p).into_owned()),
        None => PyVal::NONE,
    }
}

pub(crate) fn tls_peercert_val(conn: &Connection, binary_form: bool) -> PyVal {
    let Some(certs) = conn.peer_certificates() else {
        return if binary_form {
            PyVal::NONE
        } else {
            py_dict_val(Vec::new())
        };
    };
    let Some(first) = certs.first() else {
        return if binary_form {
            PyVal::NONE
        } else {
            py_dict_val(Vec::new())
        };
    };
    if binary_form {
        py_bytes_val(first.as_ref().to_vec())
    } else {
        py_dict_val(vec![(py_str_val("version"), py_int_val(3))])
    }
}

// =========================================================================
// SSLSocket (client, server-connected, and listening TLS wrapper)
// =========================================================================

enum SslSockInner {
    Connected {
        stream: TcpStream,
        conn: Box<Connection>,
        handshaken: bool,
    },
    UnconnectedClient {
        ctx: Arc<Mutex<SslContextState>>,
        server_hostname: Option<String>,
        do_handshake_on_connect: bool,
    },
    ListeningServer {
        listener: TcpListener,
        ctx: Arc<Mutex<SslContextState>>,
        do_handshake_on_connect: bool,
    },
    Closed,
}

impl SslSockInner {
    fn complete_handshake_if_needed(&mut self) -> io::Result<()> {
        if let Self::Connected {
            stream,
            conn,
            handshaken,
        } = self
            && !*handshaken
        {
            while conn.is_handshaking() {
                conn.complete_io(stream)?;
            }
            *handshaken = true;
        }
        Ok(())
    }
}
