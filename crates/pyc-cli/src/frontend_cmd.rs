//! Frontend CLI subcommands (`lex`, `parse`, `dump-ast`, `check`, `diff-test`).

#[allow(unused_imports)]
use super::*;

pub(super) fn cmd_lex(args: &[String]) -> ExitCode {
    let mut version = PythonVersion::LATEST;
    let mut type_comments = false;
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => type_comments = true,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let src = match SourceText::from_bytes(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("encoding error in '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let res = tokenize(src.as_str(), version, ParseMode::Exec, type_comments);
    for tok in &res.tokens {
        let lc = src.line_index().line_col(tok.range.start());
        let snippet = tok.range.slice(src.as_str()).unwrap_or("");
        println!("{}:{} {:?} {:?}", lc.line, lc.col, tok.kind, snippet);
    }
    let mut had_err = false;
    for diag in &res.diagnostics {
        if diag.is_error() {
            had_err = true;
        }
        eprint!(
            "{}",
            render_diagnostic(diag, path, src.as_str(), src.line_index())
        );
    }
    if had_err {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

pub(super) fn cmd_parse(args: &[String]) -> ExitCode {
    let mut opts = ParseOptions::default();
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--mode" => {
                i += 1;
                let Some(m) = args.get(i) else {
                    eprintln!("error: --mode requires a value");
                    return ExitCode::from(2);
                };
                match parse_mode_arg(m) {
                    Ok(mode) => opts.mode = mode,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => opts.type_comments = true,
            "--strict" => opts.validation = ValidationLevel::CompileStrict,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let src = match SourceText::from_bytes(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("encoding error in '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let parsed = pyc_parser::parse_source(&src, opts);
    let elapsed = t0.elapsed();

    for diag in &parsed.diagnostics {
        eprint!(
            "{}",
            render_diagnostic(diag, path, src.as_str(), src.line_index())
        );
    }

    if parsed.has_errors() {
        ExitCode::FAILURE
    } else {
        println!(
            "ok: parsed '{}' ({} bytes, Python {}) in {:.3} ms",
            path,
            bytes.len(),
            opts.version,
            elapsed.as_secs_f64() * 1000.0
        );
        ExitCode::SUCCESS
    }
}

pub(super) fn cmd_dump_ast(args: &[String]) -> ExitCode {
    let mut opts = ParseOptions::default();
    let mut include_attributes = false;
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => opts.version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--mode" => {
                i += 1;
                let Some(m) = args.get(i) else {
                    eprintln!("error: --mode requires a value");
                    return ExitCode::from(2);
                };
                match parse_mode_arg(m) {
                    Ok(mode) => opts.mode = mode,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => opts.type_comments = true,
            "--include-attributes" => include_attributes = true,
            path => file = Some(path),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: missing input file");
        return ExitCode::from(2);
    };
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let src = match SourceText::from_bytes(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("encoding error in '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let parsed = pyc_parser::parse_source(&src, opts);
    for diag in &parsed.diagnostics {
        eprint!(
            "{}",
            render_diagnostic(diag, path, src.as_str(), src.line_index())
        );
    }
    let mut dump_opts = AstDumpOptions::for_version(opts.version);
    dump_opts.include_attributes = include_attributes;
    println!(
        "{}",
        dump_mod(
            &parsed.module,
            &parsed.interner,
            Some(src.line_index()),
            dump_opts
        )
    );
    if parsed.has_errors() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

pub(super) fn cmd_check(args: &[String]) -> ExitCode {
    let mut opts = ParseOptions::default().with_validation(ValidationLevel::CompileStrict);
    let mut aot_opts = AotOptions::default();
    let mut targets: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match crate::opt_flags::try_parse_opt_flag(&mut aot_opts, args, &mut i) {
            Ok(true) => {
                i += 1;
                continue;
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
            Ok(false) => {}
        }
        match args[i].as_str() {
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => {
                        opts.version = ver;
                        aot_opts.version = ver;
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--type-comments" => opts.type_comments = true,
            path => targets.push(PathBuf::from(path)),
        }
        i += 1;
    }

    let mut files = Vec::new();
    for target in &targets {
        if target.is_dir() {
            collect_py_files(target, &mut files);
        } else {
            files.push(target.clone());
        }
    }
    files.sort();

    let t0 = Instant::now();
    let mut total_bytes = 0usize;
    let mut error_files = 0usize;
    let run_static_check = aot_opts.opt_config.static_errors != pyc_codegen::StaticErrorMode::Off;
    for path in &files {
        let Ok(bytes) = fs::read(path) else {
            eprintln!("error: cannot read '{}'", path.display());
            error_files += 1;
            continue;
        };
        total_bytes += bytes.len();
        let src = match SourceText::from_bytes(&bytes) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("encoding error in '{}': {e}", path.display());
                error_files += 1;
                continue;
            }
        };
        let parsed = pyc_parser::parse_source(&src, opts);
        let path_str = path.to_string_lossy();
        if parsed.has_errors() {
            error_files += 1;
            for diag in &parsed.diagnostics {
                if diag.is_error() {
                    eprint!(
                        "{}",
                        render_diagnostic(diag, &path_str, src.as_str(), src.line_index())
                    );
                }
            }
            continue;
        }
        if run_static_check {
            let mut file_aot = aot_opts.clone();
            file_aot.source_path = Some(path.clone());
            let mod_name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("module");
            if let Err(err) = frontend_to_ir(mod_name, &bytes, file_aot) {
                eprintln!("{err}");
                error_files += 1;
            }
        }
    }
    let elapsed = t0.elapsed();
    let mb_per_s = if elapsed.as_secs_f64() > 0.0 {
        (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed.as_secs_f64()
    } else {
        0.0
    };
    println!(
        "checked {} files ({:.2} MB) in {:.3} s ({:.1} MB/s): {} file(s) with errors",
        files.len(),
        total_bytes as f64 / (1024.0 * 1024.0),
        elapsed.as_secs_f64(),
        mb_per_s,
        error_files
    );

    if error_files > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

pub(super) fn cmd_diff_test(args: &[String]) -> ExitCode {
    let mut python_bin = String::from("python3");
    let mut version = PythonVersion::LATEST;
    let mut dir: Option<PathBuf> = None;
    let mut include_attributes = false;
    let mut type_comments = false;
    let mut max_mismatches = 20usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--python" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    python_bin = p.clone();
                }
            }
            "--version" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --version requires a value");
                    return ExitCode::from(2);
                };
                match parse_version_arg(v) {
                    Ok(ver) => version = ver,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--dir" => {
                i += 1;
                if let Some(d) = args.get(i) {
                    dir = Some(PathBuf::from(d));
                }
            }
            "--include-attributes" => include_attributes = true,
            "--type-comments" => type_comments = true,
            "--max-mismatches" => {
                i += 1;
                if let Some(n) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    max_mismatches = n;
                }
            }
            other => {
                eprintln!("error: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(root_dir) = dir else {
        eprintln!("error: --dir is required");
        return ExitCode::from(2);
    };

    let mut files = Vec::new();
    collect_py_files(&root_dir, &mut files);
    files.sort();

    // Persistent Python batch worker returning exact ast.dump output per file.
    let worker_script = format!(
        "import ast, sys, warnings\n\
warnings.simplefilter('ignore')\n\
for line in sys.stdin:\n\
\x20   p = line.rstrip('\\n')\n\
\x20   if not p:\n\
\x20       continue\n\
\x20   try:\n\
\x20       data = open(p, 'rb').read()\n\
\x20       tree = ast.parse(data, filename=p, type_comments={tc})\n\
\x20       out = ast.dump(tree, include_attributes={attrs}).encode('utf-8', 'surrogatepass')\n\
\x20       sys.stdout.buffer.write(f'OK {{len(out)}}\\n'.encode('ascii') + out + b'\\n')\n\
\x20   except Exception as e:\n\
\x20       msg = str(e).encode('utf-8', 'replace')\n\
\x20       sys.stdout.buffer.write(f'ERR {{len(msg)}}\\n'.encode('ascii') + msg + b'\\n')\n\
\x20   sys.stdout.buffer.flush()\n",
        tc = if type_comments { "True" } else { "False" },
        attrs = if include_attributes { "True" } else { "False" },
    );

    let mut child = match Command::new(&python_bin)
        .arg("-c")
        .arg(&worker_script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to spawn '{python_bin}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let Some(mut py_in) = child.stdin.take() else {
        return ExitCode::FAILURE;
    };
    let Some(py_out) = child.stdout.take() else {
        return ExitCode::FAILURE;
    };
    let mut py_reader = BufReader::new(py_out);

    let opts = ParseOptions::for_version(version).with_type_comments(type_comments);
    let mut dump_opts = AstDumpOptions::for_version(version);
    dump_opts.include_attributes = include_attributes;

    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut mismatches = 0usize;
    let mut pyc_time = std::time::Duration::ZERO;
    let mut total_bytes = 0usize;

    for path in &files {
        let path_str = path.to_string_lossy();
        if writeln!(py_in, "{path_str}").is_err() || py_in.flush().is_err() {
            break;
        }

        let mut header = String::new();
        if py_reader.read_line(&mut header).unwrap_or(0) == 0 {
            break;
        }
        let mut parts = header.split_whitespace();
        let status = parts.next().unwrap_or("ERR");
        let byte_len: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut payload = vec![0u8; byte_len];
        if py_reader.read_exact(&mut payload).is_err() {
            break;
        }
        let mut nl = [0u8; 1];
        let _ = py_reader.read_exact(&mut nl);

        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        total_bytes += bytes.len();
        checked += 1;

        let t0 = Instant::now();
        let src_res = SourceText::from_bytes(&bytes);
        let pyc_result = match &src_res {
            Ok(src) => {
                let parsed = pyc_parser::parse_source(src, opts);
                if parsed.has_errors() {
                    Err(parsed
                        .errors()
                        .next()
                        .map(|d| d.message.clone())
                        .unwrap_or_else(|| "parse error".to_owned()))
                } else {
                    Ok(dump_mod(
                        &parsed.module,
                        &parsed.interner,
                        Some(src.line_index()),
                        dump_opts,
                    ))
                }
            }
            Err(e) => Err(e.message.clone()),
        };
        pyc_time += t0.elapsed();

        // Also exercise parse_bytes directly on first file? Already exercised via SourceText + parse_source.
        let _ = parse_bytes;

        match (status, pyc_result) {
            ("ERR", Err(_)) => {
                matched += 1;
            }
            ("OK", Ok(pyc_dump)) => {
                let cpy_dump = String::from_utf8_lossy(&payload);
                if pyc_dump == cpy_dump {
                    matched += 1;
                } else {
                    mismatches += 1;
                    if mismatches <= max_mismatches {
                        print_first_diff(&path_str, &cpy_dump, &pyc_dump);
                    }
                }
            }
            ("OK", Err(err)) => {
                mismatches += 1;
                if mismatches <= max_mismatches {
                    eprintln!("MISMATCH {path_str}: CPython succeeded, pyc failed: {err}");
                }
            }
            ("ERR", Ok(_)) => {
                mismatches += 1;
                if mismatches <= max_mismatches {
                    let msg = String::from_utf8_lossy(&payload);
                    eprintln!("MISMATCH {path_str}: CPython errored ({msg}), pyc succeeded");
                }
            }
            _ => {}
        }
    }

    drop(py_in);
    let _ = child.wait();

    let mb = total_bytes as f64 / (1024.0 * 1024.0);
    let mb_s = if pyc_time.as_secs_f64() > 0.0 {
        mb / pyc_time.as_secs_f64()
    } else {
        0.0
    };
    println!(
        "diff-test ({python_bin}, Python {version}, attrs={include_attributes}, tc={type_comments}): \
         {matched}/{checked} matched ({mismatches} mismatches) | {mb:.2} MB parsed in {:.3}s ({mb_s:.1} MB/s)",
        pyc_time.as_secs_f64()
    );

    if mismatches > 0 || checked != files.len() {
        if checked != files.len() {
            eprintln!(
                "error: worker checked only {checked} of {} files",
                files.len()
            );
        }
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

pub(super) fn print_first_diff(path: &str, cpy: &str, pyc: &str) {
    let mut diff_byte = 0usize;
    for (i, (a, b)) in cpy.bytes().zip(pyc.bytes()).enumerate() {
        if a != b {
            diff_byte = i;
            break;
        }
        diff_byte = i + 1;
    }
    let start = floor_char_boundary(cpy, diff_byte.saturating_sub(60));
    let cpy_end = ceil_char_boundary(cpy, (diff_byte + 100).min(cpy.len()));
    let pyc_start = floor_char_boundary(pyc, diff_byte.saturating_sub(60));
    let pyc_end = ceil_char_boundary(pyc, (diff_byte + 100).min(pyc.len()));
    eprintln!("MISMATCH {path} at byte {diff_byte}:");
    eprintln!("  CPython: {}", &cpy[start..cpy_end]);
    eprintln!("  pyc    : {}", &pyc[pyc_start..pyc_end]);
}

pub(super) fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

pub(super) fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

pub(super) fn collect_py_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_py_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(p);
        }
    }
}
