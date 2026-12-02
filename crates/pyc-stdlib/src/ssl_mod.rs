//! Phase 31 Pure-Rust TLS/SSL Module (`ssl` / `_ssl`) backed by `rustls` + `webpki-roots`.
//!
//! Zero `unsafe`, zero `libssl` ABI drift, full TLS 1.3 / TLS 1.2 support, SNI, ALPN,
//! certificate chain verification, custom CA loading, and static `pyc bundle` compatibility.

use std::io::{self, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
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

fn wrap_ssl_socket(inner: SslSockInner) -> PyVal {
    let st = Arc::new(Mutex::new(inner));
    let self_ref: Arc<Mutex<Option<PyVal>>> = Arc::new(Mutex::new(None));

    let s = Arc::clone(&st);
    let do_handshake_fn = make_fn("do_handshake", move |_, _| {
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "ssl socket lock poisoned");
        };
        if let Err(e) = g.complete_handshake_if_needed() {
            return raise_rustls_io_error(&e);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let connect_fn = make_fn("connect", move |args, _| {
        let Some(&addr) = args.first() else {
            return raise_exc("TypeError", "connect() requires address tuple");
        };
        let parts = collect_seq(addr);
        if parts.len() != 2 {
            return raise_exc("TypeError", "address must be a (host, port) 2-tuple");
        }
        let host = fmt::py_str(parts[0]);
        let port = as_i64(parts[1]).unwrap_or(0) as u16;
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "ssl socket lock poisoned");
        };
        let (ctx_arc, sni, do_hs) = match &*g {
            SslSockInner::UnconnectedClient {
                ctx,
                server_hostname,
                do_handshake_on_connect,
            } => (
                Arc::clone(ctx),
                server_hostname.clone().or_else(|| Some(host.clone())),
                *do_handshake_on_connect,
            ),
            _ => return raise_exc("OSError", "SSLSocket already connected or closed"),
        };
        let stream = match TcpStream::connect((host.as_str(), port)) {
            Ok(st) => st,
            Err(e) => return sock_io_err(&e),
        };
        let client_conn = {
            let Ok(cg) = ctx_arc.lock() else {
                return raise_exc("RuntimeError", "SSLContext lock poisoned");
            };
            match build_client_tls_conn(&cg, sni.as_deref()) {
                Ok(c) => c,
                Err(e) => return raise_exc("SSLError", e),
            }
        };
        *g = SslSockInner::Connected {
            stream,
            conn: Box::new(Connection::Client(client_conn)),
            handshaken: false,
        };
        if do_hs && let Err(e) = g.complete_handshake_if_needed() {
            return raise_rustls_io_error(&e);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let accept_fn = make_fn("accept", move |_, _| {
        let (listener, ctx_arc, do_hs) = {
            let Ok(g) = s.lock() else {
                return raise_exc("RuntimeError", "ssl socket lock poisoned");
            };
            match &*g {
                SslSockInner::ListeningServer {
                    listener,
                    ctx,
                    do_handshake_on_connect,
                } => match listener.try_clone() {
                    Ok(l) => (l, Arc::clone(ctx), *do_handshake_on_connect),
                    Err(e) => return py_io_err(&e),
                },
                _ => return raise_exc("OSError", "SSLSocket is not a listening server socket"),
            }
        };
        let (stream, addr) = match listener.accept() {
            Ok(p) => p,
            Err(e) => return sock_io_err(&e),
        };
        let srv_conn = {
            let Ok(cg) = ctx_arc.lock() else {
                return raise_exc("RuntimeError", "SSLContext lock poisoned");
            };
            match build_server_tls_conn(&cg) {
                Ok(c) => c,
                Err(e) => return raise_exc("SSLError", e),
            }
        };
        let mut inner = SslSockInner::Connected {
            stream,
            conn: Box::new(Connection::Server(srv_conn)),
            handshaken: false,
        };
        if do_hs && let Err(e) = inner.complete_handshake_if_needed() {
            return raise_rustls_io_error(&e);
        }
        let ssl_sock = wrap_ssl_socket(inner);
        let addr_tup = py_tuple_val(vec![
            py_str_val(addr.ip().to_string()),
            py_int_val(i64::from(addr.port())),
        ]);
        py_tuple_val(vec![ssl_sock, addr_tup])
    });

    let s = Arc::clone(&st);
    let send_fn = make_fn("send", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "ssl socket lock poisoned");
        };
        if let Err(e) = g.complete_handshake_if_needed() {
            return raise_rustls_io_error(&e);
        }
        match &mut *g {
            SslSockInner::Connected { stream, conn, .. } => {
                let res = match conn.as_mut() {
                    Connection::Client(c) => {
                        let mut ts = rustls::Stream::new(c, stream);
                        ts.write(&data).inspect(|_| {
                            let _ = ts.flush();
                        })
                    }
                    Connection::Server(s) => {
                        let mut ts = rustls::Stream::new(s, stream);
                        ts.write(&data).inspect(|_| {
                            let _ = ts.flush();
                        })
                    }
                };
                match res {
                    Ok(n) => py_int_val(n as i64),
                    Err(e) => raise_rustls_io_error(&e),
                }
            }
            _ => raise_exc("OSError", "SSLSocket is not connected"),
        }
    });

    let s = Arc::clone(&st);
    let sendall_fn = make_fn("sendall", move |args, _| {
        let Some(data) = args.first().and_then(|&v| as_bytes_exact(v)) else {
            return raise_exc("TypeError", "a bytes-like object is required");
        };
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "ssl socket lock poisoned");
        };
        if let Err(e) = g.complete_handshake_if_needed() {
            return raise_rustls_io_error(&e);
        }
        match &mut *g {
            SslSockInner::Connected { stream, conn, .. } => {
                let res = match conn.as_mut() {
                    Connection::Client(c) => {
                        let mut ts = rustls::Stream::new(c, stream);
                        ts.write_all(&data).and_then(|()| ts.flush())
                    }
                    Connection::Server(s) => {
                        let mut ts = rustls::Stream::new(s, stream);
                        ts.write_all(&data).and_then(|()| ts.flush())
                    }
                };
                match res {
                    Ok(()) => PyVal::NONE,
                    Err(e) => raise_rustls_io_error(&e),
                }
            }
            _ => raise_exc("OSError", "SSLSocket is not connected"),
        }
    });

    let s = Arc::clone(&st);
    let recv_fn = make_fn("recv", move |args, _| {
        let bufsize = args.first().and_then(|&v| as_i64(v)).unwrap_or(1024).max(1) as usize;
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "ssl socket lock poisoned");
        };
        if let Err(e) = g.complete_handshake_if_needed() {
            return raise_rustls_io_error(&e);
        }
        match &mut *g {
            SslSockInner::Connected { stream, conn, .. } => {
                let mut buf = vec![0u8; bufsize];
                let res = match conn.as_mut() {
                    Connection::Client(c) => rustls::Stream::new(c, stream).read(&mut buf),
                    Connection::Server(s) => rustls::Stream::new(s, stream).read(&mut buf),
                };
                match res {
                    Ok(n) => {
                        buf.truncate(n);
                        py_bytes_val(buf)
                    }
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => py_bytes_val(Vec::new()),
                    Err(e) => raise_rustls_io_error(&e),
                }
            }
            _ => raise_exc("OSError", "SSLSocket is not connected"),
        }
    });

    let s = Arc::clone(&st);
    let version_fn = make_fn("version", move |_, _| {
        let Ok(g) = s.lock() else {
            return PyVal::NONE;
        };
        match &*g {
            SslSockInner::Connected { conn, .. } => match tls_version_str(conn) {
                Some(v) => py_str_val(v),
                None => PyVal::NONE,
            },
            _ => PyVal::NONE,
        }
    });

    let s = Arc::clone(&st);
    let alpn_fn = make_fn("selected_alpn_protocol", move |_, _| {
        let Ok(g) = s.lock() else {
            return PyVal::NONE;
        };
        match &*g {
            SslSockInner::Connected { conn, .. } => tls_alpn_str(conn),
            _ => PyVal::NONE,
        }
    });

    let s = Arc::clone(&st);
    let cipher_fn = make_fn("cipher", move |_, _| {
        let Ok(g) = s.lock() else {
            return PyVal::NONE;
        };
        match &*g {
            SslSockInner::Connected { conn, .. } => tls_cipher_tuple(conn),
            _ => PyVal::NONE,
        }
    });

    let s = Arc::clone(&st);
    let peercert_fn = make_fn("getpeercert", move |args, kw| {
        let binary = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "binary_form"))
            .is_some_and(ops::py_truthy);
        let Ok(g) = s.lock() else {
            return PyVal::NONE;
        };
        match &*g {
            SslSockInner::Connected { conn, .. } => tls_peercert_val(conn, binary),
            _ => PyVal::NONE,
        }
    });

    let s = Arc::clone(&st);
    let getsockname_fn = make_fn("getsockname", move |_, _| {
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "ssl socket lock poisoned");
        };
        let res = match &*g {
            SslSockInner::Connected { stream, .. } => stream.local_addr(),
            SslSockInner::ListeningServer { listener, .. } => listener.local_addr(),
            _ => return raise_exc("OSError", "SSLSocket not bound"),
        };
        match res {
            Ok(a) => py_tuple_val(vec![
                py_str_val(a.ip().to_string()),
                py_int_val(i64::from(a.port())),
            ]),
            Err(e) => sock_io_err(&e),
        }
    });

    let s = Arc::clone(&st);
    let getpeername_fn = make_fn("getpeername", move |_, _| {
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "ssl socket lock poisoned");
        };
        match &*g {
            SslSockInner::Connected { stream, .. } => match stream.peer_addr() {
                Ok(a) => py_tuple_val(vec![
                    py_str_val(a.ip().to_string()),
                    py_int_val(i64::from(a.port())),
                ]),
                Err(e) => sock_io_err(&e),
            },
            _ => raise_exc("OSError", "SSLSocket not connected"),
        }
    });

    let s = Arc::clone(&st);
    let fileno_fn = make_fn("fileno", move |_, _| {
        let Ok(g) = s.lock() else {
            return py_int_val(-1);
        };
        #[cfg(unix)]
        let fd = match &*g {
            SslSockInner::Connected { stream, .. } => stream.as_raw_fd(),
            SslSockInner::ListeningServer { listener, .. } => listener.as_raw_fd(),
            _ => -1,
        };
        #[cfg(not(unix))]
        let fd = -1;
        py_int_val(i64::from(fd))
    });

    let s = Arc::clone(&st);
    let settimeout_fn = make_fn("settimeout", move |args, _| {
        let dur = args
            .first()
            .filter(|v| !v.is_none())
            .and_then(|&v| as_f64(v))
            .map(|secs| std::time::Duration::from_secs_f64(secs.max(0.0)));
        if let Ok(g) = s.lock()
            && let SslSockInner::Connected { stream, .. } = &*g
        {
            let _ = stream.set_read_timeout(dur);
            let _ = stream.set_write_timeout(dur);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let close_fn = make_fn("close", move |_, _| {
        if let Ok(mut g) = s.lock() {
            if let SslSockInner::Connected { stream, conn, .. } = &mut *g {
                conn.send_close_notify();
                let _ = conn.write_tls(stream);
            }
            *g = SslSockInner::Closed;
        }
        PyVal::NONE
    });

    let sr = Arc::clone(&self_ref);
    let enter_fn = make_fn("__enter__", move |_, _| {
        sr.lock().ok().and_then(|g| *g).unwrap_or(PyVal::NONE)
    });

    let s = Arc::clone(&st);
    let exit_fn = make_fn("__exit__", move |_, _| {
        if let Ok(mut g) = s.lock() {
            if let SslSockInner::Connected { stream, conn, .. } = &mut *g {
                conn.send_close_notify();
                let _ = conn.write_tls(stream);
            }
            *g = SslSockInner::Closed;
        }
        PyVal::FALSE
    });

    let obj = make_native_obj(
        "SSLSocket",
        vec![
            ("do_handshake".to_owned(), do_handshake_fn),
            ("connect".to_owned(), connect_fn),
            ("accept".to_owned(), accept_fn),
            ("send".to_owned(), send_fn),
            ("write".to_owned(), send_fn),
            ("sendall".to_owned(), sendall_fn),
            ("recv".to_owned(), recv_fn),
            ("read".to_owned(), recv_fn),
            ("version".to_owned(), version_fn),
            ("selected_alpn_protocol".to_owned(), alpn_fn),
            ("cipher".to_owned(), cipher_fn),
            ("getpeercert".to_owned(), peercert_fn),
            ("getsockname".to_owned(), getsockname_fn),
            ("getpeername".to_owned(), getpeername_fn),
            ("fileno".to_owned(), fileno_fn),
            ("settimeout".to_owned(), settimeout_fn),
            ("close".to_owned(), close_fn),
            ("__enter__".to_owned(), enter_fn),
            ("__exit__".to_owned(), exit_fn),
        ],
    );
    if let Ok(mut g) = self_ref.lock() {
        *g = Some(obj);
    }
    obj
}

fn make_ssl_context_obj(state: SslContextState) -> PyVal {
    let st = Arc::new(Mutex::new(state));

    let s = Arc::clone(&st);
    let load_default_fn = make_fn("load_default_certs", move |_, _| {
        if let Ok(mut g) = s.lock() {
            g.load_default_roots();
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let load_verify_fn = make_fn("load_verify_locations", move |args, kw| {
        let cafile = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "cafile"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let capath = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "capath"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let cadata = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "cadata"))
            .filter(|v| !v.is_none());

        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "SSLContext lock poisoned");
        };
        if let Some(ref path) = cafile {
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(e) => return py_io_err(&e),
            };
            if let Err(e) = g.load_pem_certs_from_bytes(&bytes) {
                return raise_exc("SSLError", e);
            }
        }
        if let Some(ref dir) = capath
            && let Ok(rd) = std::fs::read_dir(dir)
        {
            for ent in rd.flatten() {
                if let Ok(bytes) = std::fs::read(ent.path()) {
                    let _ = g.load_pem_certs_from_bytes(&bytes);
                }
            }
        }
        if let Some(data_v) = cadata {
            let raw = if let Some(b) = as_bytes_exact(data_v) {
                b
            } else {
                fmt::py_str(data_v).into_bytes()
            };
            if let Err(e) = g.load_pem_certs_from_bytes(&raw) {
                return raise_exc("SSLError", e);
            }
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let load_cert_chain_fn = make_fn("load_cert_chain", move |args, kw| {
        let Some(certfile) = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "certfile"))
            .map(fmt::py_str)
        else {
            return raise_exc("TypeError", "load_cert_chain() missing 'certfile'");
        };
        let keyfile = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "keyfile"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "SSLContext lock poisoned");
        };
        if let Err(e) = g.load_cert_chain_files(&certfile, keyfile.as_deref()) {
            return raise_exc("SSLError", e);
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let set_alpn_fn = make_fn("set_alpn_protocols", move |args, _| {
        let Some(&protos_v) = args.first() else {
            return raise_exc("TypeError", "set_alpn_protocols() missing protocols");
        };
        let protos: Vec<Vec<u8>> = collect_seq(protos_v)
            .into_iter()
            .map(|p| fmt::py_str(p).into_bytes())
            .collect();
        if let Ok(mut g) = s.lock() {
            g.alpn_protocols = protos;
        }
        PyVal::NONE
    });

    let s = Arc::clone(&st);
    let wrap_socket_fn = make_fn("wrap_socket", move |args, kw| {
        let _ = ensure_ssl_exceptions();
        let Some(&sock_v) = args.first() else {
            return raise_exc(
                "TypeError",
                "wrap_socket() missing required 'sock' argument",
            );
        };
        let server_side = args
            .get(1)
            .copied()
            .or_else(|| kw_get(kw, "server_side"))
            .is_some_and(ops::py_truthy);
        let do_handshake = args
            .get(2)
            .copied()
            .or_else(|| kw_get(kw, "do_handshake_on_connect"))
            .is_none_or(ops::py_truthy);
        let server_hostname = args
            .get(4)
            .copied()
            .or_else(|| kw_get(kw, "server_hostname"))
            .filter(|v| !v.is_none())
            .map(fmt::py_str);

        let Some(sock_arc) = extract_socket_handle(sock_v) else {
            return raise_exc("TypeError", "wrap_socket() requires a socket object");
        };

        enum TakenSock {
            Connected(TcpStream),
            Listening(TcpListener),
            Unbound,
        }
        let taken = {
            let Ok(g) = sock_arc.lock() else {
                return raise_exc("RuntimeError", "socket lock poisoned");
            };
            match &*g {
                SockInner::TcpStream(st) => match st.try_clone() {
                    Ok(c) => TakenSock::Connected(c),
                    Err(e) => return py_io_err(&e),
                },
                SockInner::TcpListener(l) => match l.try_clone() {
                    Ok(c) => TakenSock::Listening(c),
                    Err(e) => return py_io_err(&e),
                },
                SockInner::Unbound { .. } => TakenSock::Unbound,
                _ => return raise_exc("OSError", "cannot wrap closed or non-TCP socket with TLS"),
            }
        };

        match (taken, server_side) {
            (TakenSock::Listening(listener), true) => {
                wrap_ssl_socket(SslSockInner::ListeningServer {
                    listener,
                    ctx: Arc::clone(&s),
                    do_handshake_on_connect: do_handshake,
                })
            }
            (TakenSock::Unbound, false) => wrap_ssl_socket(SslSockInner::UnconnectedClient {
                ctx: Arc::clone(&s),
                server_hostname,
                do_handshake_on_connect: do_handshake,
            }),
            (TakenSock::Connected(stream), false) => {
                let client_conn = {
                    let Ok(cg) = s.lock() else {
                        return raise_exc("RuntimeError", "SSLContext lock poisoned");
                    };
                    match build_client_tls_conn(&cg, server_hostname.as_deref()) {
                        Ok(c) => c,
                        Err(e) => return raise_exc("SSLError", e),
                    }
                };
                let mut inner = SslSockInner::Connected {
                    stream,
                    conn: Box::new(Connection::Client(client_conn)),
                    handshaken: false,
                };
                if do_handshake && let Err(e) = inner.complete_handshake_if_needed() {
                    return raise_rustls_io_error(&e);
                }
                wrap_ssl_socket(inner)
            }
            (TakenSock::Connected(stream), true) => {
                let srv_conn = {
                    let Ok(cg) = s.lock() else {
                        return raise_exc("RuntimeError", "SSLContext lock poisoned");
                    };
                    match build_server_tls_conn(&cg) {
                        Ok(c) => c,
                        Err(e) => return raise_exc("SSLError", e),
                    }
                };
                let mut inner = SslSockInner::Connected {
                    stream,
                    conn: Box::new(Connection::Server(srv_conn)),
                    handshaken: false,
                };
                if do_handshake && let Err(e) = inner.complete_handshake_if_needed() {
                    return raise_rustls_io_error(&e);
                }
                wrap_ssl_socket(inner)
            }
            _ => raise_exc("OSError", "socket state incompatible with server_side mode"),
        }
    });

    let s = Arc::clone(&st);
    let getattr_fn = make_fn("__getattr__", move |args, _| {
        let name = args
            .first()
            .and_then(|&v| as_str_exact(v))
            .unwrap_or_default();
        let Ok(g) = s.lock() else {
            return raise_exc("RuntimeError", "SSLContext lock poisoned");
        };
        match name.as_str() {
            "protocol" => py_int_val(g.protocol),
            "verify_mode" => py_int_val(g.verify_mode),
            "check_hostname" => PyVal::from_bool(g.check_hostname),
            "options" => py_int_val(g.options),
            _ => raise_exc(
                "AttributeError",
                format!("'SSLContext' object has no attribute '{name}'"),
            ),
        }
    });

    let s = Arc::clone(&st);
    let setattr_fn = make_fn("__setattr__", move |args, _| {
        if args.len() < 2 {
            return PyVal::NONE;
        }
        let name = as_str_exact(args[0]).unwrap_or_default();
        let val = args[1];
        let Ok(mut g) = s.lock() else {
            return raise_exc("RuntimeError", "SSLContext lock poisoned");
        };
        match name.as_str() {
            "verify_mode" => {
                if let Some(m) = as_i64(val) {
                    if m == CERT_NONE && g.check_hostname {
                        return raise_exc(
                            "ValueError",
                            "Cannot set verify_mode to CERT_NONE when check_hostname is enabled.",
                        );
                    }
                    g.verify_mode = m;
                }
            }
            "check_hostname" => {
                let enable = ops::py_truthy(val);
                g.check_hostname = enable;
                if enable && g.verify_mode == CERT_NONE {
                    g.verify_mode = CERT_REQUIRED;
                }
            }
            "options" => {
                if let Some(o) = as_i64(val) {
                    g.options = o;
                }
            }
            _ => {}
        }
        PyVal::NONE
    });

    make_native_obj_with(
        "SSLContext",
        vec![
            ("load_default_certs".to_owned(), load_default_fn),
            ("load_verify_locations".to_owned(), load_verify_fn),
            ("load_cert_chain".to_owned(), load_cert_chain_fn),
            ("set_alpn_protocols".to_owned(), set_alpn_fn),
            ("wrap_socket".to_owned(), wrap_socket_fn),
            ("__getattr__".to_owned(), getattr_fn),
            ("__setattr__".to_owned(), setattr_fn),
        ],
        SslContextHandle(st),
    )
}

pub(crate) fn build_ssl_module(name: &str) -> PyVal {
    let (ssl_err, cert_err, want_read, want_write, eof_err, zero_err) = ensure_ssl_exceptions();

    let ctx_ctor = make_fn("SSLContext", |args, _| {
        let proto = args
            .first()
            .and_then(|&v| as_i64(v))
            .unwrap_or(PROTOCOL_TLS_CLIENT);
        make_ssl_context_obj(SslContextState::new(proto))
    });

    let create_default_fn = make_fn("create_default_context", |args, kw| {
        let purpose = args
            .first()
            .copied()
            .or_else(|| kw_get(kw, "purpose"))
            .and_then(as_i64)
            .unwrap_or(1);
        let proto = if purpose == 2 {
            PROTOCOL_TLS_SERVER
        } else {
            PROTOCOL_TLS_CLIENT
        };
        let mut st = SslContextState::new(proto);
        let cafile = kw_get(kw, "cafile")
            .filter(|v| !v.is_none())
            .map(fmt::py_str);
        let cadata = kw_get(kw, "cadata").filter(|v| !v.is_none());
        if cafile.is_none() && cadata.is_none() {
            st.load_default_roots();
        }
        if let Some(ref path) = cafile {
            match std::fs::read(path) {
                Ok(b) => {
                    if let Err(e) = st.load_pem_certs_from_bytes(&b) {
                        return raise_exc("SSLError", e);
                    }
                }
                Err(e) => return py_io_err(&e),
            }
        }
        if let Some(dv) = cadata {
            let raw = as_bytes_exact(dv).unwrap_or_else(|| fmt::py_str(dv).into_bytes());
            if let Err(e) = st.load_pem_certs_from_bytes(&raw) {
                return raise_exc("SSLError", e);
            }
        }
        make_ssl_context_obj(st)
    });

    let purpose_obj = make_native_obj(
        "Purpose",
        vec![
            ("SERVER_AUTH".to_owned(), py_int_val(1)),
            ("CLIENT_AUTH".to_owned(), py_int_val(2)),
        ],
    );

    make_module(
        name,
        vec![
            ("PROTOCOL_TLS".to_owned(), py_int_val(PROTOCOL_TLS)),
            (
                "PROTOCOL_TLS_CLIENT".to_owned(),
                py_int_val(PROTOCOL_TLS_CLIENT),
            ),
            (
                "PROTOCOL_TLS_SERVER".to_owned(),
                py_int_val(PROTOCOL_TLS_SERVER),
            ),
            ("PROTOCOL_TLSv1_2".to_owned(), py_int_val(PROTOCOL_TLSV1_2)),
            ("CERT_NONE".to_owned(), py_int_val(CERT_NONE)),
            ("CERT_OPTIONAL".to_owned(), py_int_val(CERT_OPTIONAL)),
            ("CERT_REQUIRED".to_owned(), py_int_val(CERT_REQUIRED)),
            ("OP_NO_SSLv2".to_owned(), py_int_val(OP_NO_SSLV2)),
            ("OP_NO_SSLv3".to_owned(), py_int_val(OP_NO_SSLV3)),
            ("OP_NO_TLSv1".to_owned(), py_int_val(OP_NO_TLSV1)),
            ("OP_NO_TLSv1_1".to_owned(), py_int_val(OP_NO_TLSV1_1)),
            (
                "OP_NO_COMPRESSION".to_owned(),
                py_int_val(OP_NO_COMPRESSION),
            ),
            ("HAS_SNI".to_owned(), PyVal::TRUE),
            ("HAS_ALPN".to_owned(), PyVal::TRUE),
            ("HAS_TLSv1_3".to_owned(), PyVal::TRUE),
            (
                "OPENSSL_VERSION".to_owned(),
                py_str_val("rustls 0.23 (pyc pure-Rust TLS)"),
            ),
            ("Purpose".to_owned(), purpose_obj),
            ("SSLError".to_owned(), ssl_err),
            ("SSLCertVerificationError".to_owned(), cert_err),
            ("SSLWantReadError".to_owned(), want_read),
            ("SSLWantWriteError".to_owned(), want_write),
            ("SSLEOFError".to_owned(), eof_err),
            ("SSLZeroReturnError".to_owned(), zero_err),
            ("SSLContext".to_owned(), ctx_ctor),
            ("create_default_context".to_owned(), create_default_fn),
        ],
    )
}
