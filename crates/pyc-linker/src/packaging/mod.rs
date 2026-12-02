//! Phase 40 — PyPI / PEP 425 / PEP 427 / PEP 517 / PEP 660 Packaging & Wheel Engine (`packaging.rs`).
//!
//! Pure-safe (`#![deny(unsafe_code)]`), zero-external-dependency implementation of:
//! - PEP 425 platform/ABI/interpreter tag negotiation (`cp314-cp314-manylinux_*`, `cp314-abi3-*`, `py3-none-any`),
//! - Pure-safe ZIP reader (supporting both `ZIP_STORED` and RFC 1951 `ZIP_DEFLATED` fixed & dynamic Huffman)
//!   and deterministic PEP 427 wheel writer,
//! - PEP 427 wheel installation into PEP 405 virtual environments (`purelib`, `platlib`, `scripts`, `.dist-info`),
//! - PEP 517/518 `pyproject.toml` inspection,
//! - PEP 660 editable installation (`__editable__.*.py` `MAPPING` + `.pth` import hook),
//! - Venv `.dist-info` metadata & native extension asset collection for `pyc bundle --venv`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use pyc_codegen::BundledAsset;
use pyc_source::PythonVersion;

// =========================================================================
// PEP 425 Tag Negotiation
// =========================================================================

mod venv;

#[allow(unused_imports)]
use venv::*;
#[allow(unused_imports)]
pub use venv::{
    InstallReport, PyProjectMeta, collect_venv_bundle_assets, create_venv_layout,
    install_editable_into_venv, install_wheel_into_venv, list_venv_distributions,
    read_pyproject_toml, venv_site_packages,
};

/// A single PEP 425 compatibility tag triple (`<python>-<abi>-<platform>`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct WheelTag {
    pub python: String,
    pub abi: String,
    pub platform: String,
}

impl WheelTag {
    pub fn new(
        python: impl Into<String>,
        abi: impl Into<String>,
        platform: impl Into<String>,
    ) -> Self {
        Self {
            python: python.into(),
            abi: abi.into(),
            platform: platform.into(),
        }
    }
}

impl fmt::Display for WheelTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{}-{}", self.python, self.abi, self.platform)
    }
}

/// Parsed PEP 427 wheel filename (`{dist}-{ver}(-{build})?-{py}-{abi}-{plat}.whl`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WheelFilename {
    pub distribution: String,
    pub version: String,
    pub build_tag: Option<String>,
    pub tags: Vec<WheelTag>,
}

/// Normalizes a PEP 503 distribution name (`Foo_Bar.Baz` -> `foo-bar-baz`).
pub fn normalize_dist_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_dash = false;
    for ch in name.chars() {
        if matches!(ch, '-' | '_' | '.') {
            if !prev_dash {
                out.push('-');
                prev_dash = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        }
    }
    out.trim_matches('-').to_owned()
}

/// Normalizes a distribution name for wheel filenames & `.dist-info` directories (PEP 427: `_`).
pub fn wheel_dist_segment(name: &str) -> String {
    normalize_dist_name(name).replace('-', "_")
}

/// Host architecture tag token (`x86_64` / `aarch64`).
pub fn host_arch() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else {
        "x86_64"
    }
}

/// Host OS tag family (`linux` / `macos` / `windows`).
pub fn host_os() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    }
}

/// Generates priority-ordered PEP 425 wheel compatibility tags for `(py_ver, arch, os)`.
///
/// Order matches `packaging.tags.sys_tags()` (most specific native CPython ABI first, then
/// `abi3` stable ABI across minor versions down to 3.8, then `cpXY-none`, then pure Python `py3-none-any`).
pub fn supported_wheel_tags(py_ver: PythonVersion, arch: &str, os: &str) -> Vec<WheelTag> {
    let minor = py_ver.minor();
    let cp = format!("cp3{minor}");
    let platforms: Vec<String> = match os {
        "linux" => vec![
            format!("manylinux_2_39_{arch}"),
            format!("manylinux_2_38_{arch}"),
            format!("manylinux_2_35_{arch}"),
            format!("manylinux_2_34_{arch}"),
            format!("manylinux_2_31_{arch}"),
            format!("manylinux_2_28_{arch}"),
            format!("manylinux_2_27_{arch}"),
            format!("manylinux_2_24_{arch}"),
            format!("manylinux_2_17_{arch}"),
            format!("manylinux2014_{arch}"),
            format!("manylinux_2_12_{arch}"),
            format!("manylinux2010_{arch}"),
            format!("manylinux_2_5_{arch}"),
            format!("manylinux1_{arch}"),
            format!("linux_{arch}"),
        ],
        "macos" => {
            let mac_arch = if arch == "aarch64" { "arm64" } else { arch };
            let mut p = Vec::new();
            for ver in (11..=15).rev() {
                p.push(format!("macosx_{ver}_0_{mac_arch}"));
                p.push(format!("macosx_{ver}_0_universal2"));
            }
            p
        }
        "windows" => {
            if arch == "aarch64" {
                vec!["win_arm64".to_owned()]
            } else {
                vec!["win_amd64".to_owned()]
            }
        }
        _ => vec![format!("{os}_{arch}")],
    };

    let mut tags = Vec::new();
    // 1. Exact interpreter + CPython ABI (`cp314-cp314-<plat>`).
    for plat in &platforms {
        tags.push(WheelTag::new(&cp, &cp, plat));
    }
    // 2. Stable Limited API (`cp314-abi3-<plat>` down to `cp38-abi3-<plat>`).
    for m in (8..=minor).rev() {
        let py_tag = format!("cp3{m}");
        for plat in &platforms {
            tags.push(WheelTag::new(&py_tag, "abi3", plat));
        }
    }
    // 3. Interpreter-specific no-ABI (`cp314-none-<plat>` and `cp314-none-any`).
    for plat in &platforms {
        tags.push(WheelTag::new(&cp, "none", plat));
    }
    tags.push(WheelTag::new(&cp, "none", "any"));
    // 4. Generic Python 3 (`py314-none-<plat>`, `py3-none-<plat>`, `py314-none-any`, `py3-none-any`, `py3X-none-any`).
    for plat in &platforms {
        tags.push(WheelTag::new(format!("py3{minor}"), "none", plat));
        tags.push(WheelTag::new("py3", "none", plat));
    }
    tags.push(WheelTag::new(format!("py3{minor}"), "none", "any"));
    tags.push(WheelTag::new("py3", "none", "any"));
    for m in (0..minor).rev() {
        tags.push(WheelTag::new(format!("py3{m}"), "none", "any"));
    }
    tags
}

/// Parses a PEP 427 wheel filename, expanding compressed dot-separated multi-tags.
pub fn parse_wheel_filename(filename: &str) -> Result<WheelFilename, String> {
    let base = Path::new(filename)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(filename);
    let stem = base
        .strip_suffix(".whl")
        .ok_or_else(|| format!("not a .whl filename: {base}"))?;
    let parts: Vec<&str> = stem.split('-').collect();
    if parts.len() != 5 && parts.len() != 6 {
        return Err(format!(
            "invalid PEP 427 wheel filename '{base}' (expected 5 or 6 '-' parts, got {})",
            parts.len()
        ));
    }
    let distribution = parts[0].to_owned();
    let version = parts[1].to_owned();
    let (build_tag, py_seg, abi_seg, plat_seg) = if parts.len() == 6 {
        (Some(parts[2].to_owned()), parts[3], parts[4], parts[5])
    } else {
        (None, parts[2], parts[3], parts[4])
    };
    let mut tags = Vec::new();
    for py in py_seg.split('.') {
        for abi in abi_seg.split('.') {
            for plat in plat_seg.split('.') {
                if !py.is_empty() && !abi.is_empty() && !plat.is_empty() {
                    tags.push(WheelTag::new(py, abi, plat));
                }
            }
        }
    }
    if tags.is_empty() {
        return Err(format!("wheel '{base}' carries no PEP 425 tags"));
    }
    Ok(WheelFilename {
        distribution,
        version,
        build_tag,
        tags,
    })
}

/// Returns the best (lowest) compatibility priority rank of `wheel_tags` against `supported`,
/// or `None` if incompatible.
pub fn wheel_tag_rank(wheel_tags: &[WheelTag], supported: &[WheelTag]) -> Option<usize> {
    wheel_tags
        .iter()
        .filter_map(|t| supported.iter().position(|s| s == t))
        .min()
}

/// Selects the highest-priority compatible wheel path from `candidates`.
pub fn select_best_wheel<'a>(
    candidates: &'a [PathBuf],
    supported: &[WheelTag],
) -> Option<&'a PathBuf> {
    candidates
        .iter()
        .filter_map(|p| {
            let fname = p.file_name()?.to_str()?;
            let parsed = parse_wheel_filename(fname).ok()?;
            let rank = wheel_tag_rank(&parsed.tags, supported)?;
            Some((rank, p))
        })
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, p)| p)
}

// =========================================================================
// Pure-Safe RFC 1951 DEFLATE Inflate + ZIP Archive Reader / Writer
// =========================================================================

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure(&mut self, n: u32) {
        while self.bit_cnt < n && self.byte_pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n);
        if self.bit_cnt < n {
            return Err("truncated DEFLATE stream".into());
        }
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt % 8;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_aligned_u16(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u8;
        let hi = self.read_bits(8)? as u8;
        Ok(u16::from_le_bytes([lo, hi]))
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &l in lengths {
            let lu = usize::from(l);
            if lu > 15 {
                return Err("Huffman code length > 15".into());
            }
            if lu > 0 {
                counts[lu] = counts[lu].saturating_add(1);
                if lu > max_bits {
                    max_bits = lu;
                }
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..16 {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            let lu = usize::from(l);
            if lu > 0 {
                let idx = offsets[lu];
                if idx >= symbols.len() {
                    return Err("corrupt Huffman table".into());
                }
                symbols[idx] = sym as u16;
                offsets[lu] += 1;
            }
        }
        Ok(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=self.max_bits {
            let bit = br.read_bits(1)? as i32;
            code = (code << 1) | bit;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                let sym_idx = index + usize::try_from(code - first).unwrap_or(0);
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or_else(|| "invalid Huffman symbol".into());
            }
            index += usize::from(self.counts[len]);
            first = (first + count) << 1;
        }
        Err("invalid Huffman code in DEFLATE stream".into())
    }
}

/// Pure-safe RFC 1951 raw DEFLATE decompressor (stored, fixed Huffman, and dynamic Huffman blocks).
pub fn inflate_raw(input: &[u8]) -> Result<Vec<u8>, String> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(input);
    let mut out = Vec::new();

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored (uncompressed) block.
                let len = br.read_aligned_u16()?;
                let nlen = br.read_aligned_u16()?;
                if len != !nlen {
                    return Err("corrupt stored DEFLATE block length".into());
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (litlen_tree, dist_tree) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    ll[..144].fill(8);
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    ll[280..288].fill(8);
                    let d = [5u8; 32];
                    (
                        HuffmanTree::from_lengths(&ll)?,
                        HuffmanTree::from_lengths(&d)?,
                    )
                } else {
                    let hlit = (br.read_bits(5)? as usize) + 257;
                    let hdist = (br.read_bits(5)? as usize) + 1;
                    let hclen = (br.read_bits(4)? as usize) + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tree.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or_else(|| {
                                    "DEFLATE repeat without prior length".to_owned()
                                })?;
                                let rep = (br.read_bits(2)? as usize) + 3;
                                for _ in 0..rep {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = (br.read_bits(3)? as usize) + 3;
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = (br.read_bits(7)? as usize) + 11;
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => return Err("invalid DEFLATE code-length symbol".into()),
                        }
                    }
                    if lens.len() < total {
                        return Err("truncated dynamic Huffman lengths".into());
                    }
                    (
                        HuffmanTree::from_lengths(&lens[..hlit])?,
                        HuffmanTree::from_lengths(&lens[hlit..hlit + hdist])?,
                    )
                };

                loop {
                    let sym = litlen_tree.decode(&mut br)?;
                    match sym {
                        0..=255 => out.push(sym as u8),
                        256 => break,
                        257..=285 => {
                            let li = usize::from(sym - 257);
                            let length = LEN_BASE[li] + (br.read_bits(LEN_EXTRA[li])? as usize);
                            let dsym = usize::from(dist_tree.decode(&mut br)?);
                            if dsym >= DIST_BASE.len() {
                                return Err("invalid DEFLATE distance symbol".into());
                            }
                            let dist = DIST_BASE[dsym] + (br.read_bits(DIST_EXTRA[dsym])? as usize);
                            if dist == 0 || dist > out.len() {
                                return Err("invalid DEFLATE back-reference distance".into());
                            }
                            for _ in 0..length {
                                let byte = out[out.len() - dist];
                                out.push(byte);
                            }
                        }
                        _ => return Err("invalid DEFLATE literal/length symbol".into()),
                    }
                }
            }
            _ => return Err("invalid DEFLATE block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

/// Reads all entries from a `.whl` / `.zip` archive (supports `ZIP_STORED` and `ZIP_DEFLATED`).
pub fn read_zip_archive(bytes: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, String> {
    if bytes.len() < 22 {
        return Err("archive too small to be a valid ZIP/wheel".into());
    }
    // Locate End of Central Directory (0x06054b50).
    let min_off = bytes.len().saturating_sub(65557);
    let mut eocd = None;
    for i in (min_off..=bytes.len() - 22).rev() {
        if read_u32_le(bytes, i) == Some(0x0605_4b50) {
            eocd = Some(i);
            break;
        }
    }
    let eocd_off = eocd.ok_or_else(|| "missing ZIP End of Central Directory".to_owned())?;
    let entry_count = usize::from(read_u16_le(bytes, eocd_off + 10).unwrap_or(0));
    let cd_offset = read_u32_le(bytes, eocd_off + 16).unwrap_or(0) as usize;

    let mut out = BTreeMap::new();
    let mut pos = cd_offset;
    for _ in 0..entry_count {
        if read_u32_le(bytes, pos) != Some(0x0201_4b50) {
            return Err("corrupt ZIP central directory entry".into());
        }
        let method = read_u16_le(bytes, pos + 10).unwrap_or(0);
        let comp_size = read_u32_le(bytes, pos + 20).unwrap_or(0) as usize;
        let name_len = usize::from(read_u16_le(bytes, pos + 28).unwrap_or(0));
        let extra_len = usize::from(read_u16_le(bytes, pos + 30).unwrap_or(0));
        let comment_len = usize::from(read_u16_le(bytes, pos + 32).unwrap_or(0));
        let local_off = read_u32_le(bytes, pos + 42).unwrap_or(0) as usize;

        let name_slice = bytes
            .get(pos + 46..pos + 46 + name_len)
            .ok_or_else(|| "truncated ZIP filename".to_owned())?;
        let name = String::from_utf8_lossy(name_slice).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        if name.ends_with('/') {
            continue;
        }
        if read_u32_le(bytes, local_off) != Some(0x0403_4b50) {
            return Err(format!("corrupt ZIP local header for '{name}'"));
        }
        let lh_name_len = usize::from(read_u16_le(bytes, local_off + 26).unwrap_or(0));
        let lh_extra_len = usize::from(read_u16_le(bytes, local_off + 28).unwrap_or(0));
        let data_start = local_off + 30 + lh_name_len + lh_extra_len;
        let comp_data = bytes
            .get(data_start..data_start + comp_size)
            .ok_or_else(|| format!("truncated ZIP entry data for '{name}'"))?;

        let raw = match method {
            0 => comp_data.to_vec(),
            8 => inflate_raw(comp_data)?,
            other => {
                return Err(format!(
                    "unsupported ZIP compression method {other} for '{name}'"
                ));
            }
        };
        out.insert(name, raw);
    }
    Ok(out)
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Writes a deterministic PEP 427 `.whl` / ZIP archive (`ZIP_STORED`, sorted entries, fixed epoch).
pub fn write_zip_archive(entries: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    let mut count = 0u16;

    for (name, data) in entries {
        let local_off = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_b = name.as_bytes();
        let nlen = name_b.len() as u16;

        // Local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // STORED
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x0021u16.to_le_bytes()); // 1980-01-01
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(data);

        // Central directory header
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&0x0314u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0x0021u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&nlen.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&(0o100644u32 << 16).to_le_bytes());
        cd.extend_from_slice(&local_off.to_le_bytes());
        cd.extend_from_slice(name_b);
        count = count.saturating_add(1);
    }

    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);

    // End of Central Directory
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}
