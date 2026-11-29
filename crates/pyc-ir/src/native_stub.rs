//! Cross-module native stub resolution.
//!
//! A *native stub* is a top-level function whose entire body is one `__pyc_native__` call that
//! forwards its parameters unchanged (the shape emitted by `pyc bindgen`). When the linker knows
//! the stub table for all project modules, call sites in importing modules lower directly to an
//! unboxed [`crate::IrOp::CallNative`] instead of a boxed dynamic call into the stub module.
//!
//! Soundness assumptions (documented user-visible behaviour): a stub module attribute is not
//! monkey-patched at run time, and the importing module binds the module/function name exactly
//! once via a top-level `import` / `from ... import`.

use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};

use pyc_ast::{Expr, Mod, Stmt};
use pyc_sema::{ScopeId, SemanticModel};
use pyc_source::{Interner, SymbolId};

use crate::ir::NativeTy;
use crate::lower::collect_stmt_top_assigns;

/// A forwarding function resolved to its native signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeStub {
    /// Shared library path or soname.
    pub lib: String,
    /// Exported symbol.
    pub sym: String,
    /// Parameter ABI types.
    pub params: Vec<NativeTy>,
    /// Return ABI type.
    pub ret: NativeTy,
    /// Raw signature text (kept for the table fingerprint).
    pub signature: String,
}

/// Native stubs of every project module, keyed by dotted module name then function name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeStubTable {
    modules: BTreeMap<String, BTreeMap<String, NativeStub>>,
}

impl NativeStubTable {
    /// True when no module exposes a native stub.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Registers the stubs of `module`; empty maps are ignored.
    pub fn insert_module(&mut self, module: &str, stubs: BTreeMap<String, NativeStub>) {
        if !stubs.is_empty() {
            self.modules.insert(module.to_owned(), stubs);
        }
    }

    /// Looks up `module.func`.
    pub fn get(&self, module: &str, func: &str) -> Option<&NativeStub> {
        self.modules.get(module).and_then(|m| m.get(func))
    }

    /// Stable textual fingerprint used to invalidate incremental caches when a stub changes.
    pub fn fingerprint(&self) -> String {
        let mut out = String::new();
        for (module, funcs) in &self.modules {
            for (name, s) in funcs {
                out.push_str(&format!(
                    "{module}.{name}={}|{}|{};",
                    s.lib, s.sym, s.signature
                ));
            }
        }
        out
    }
}

/// Parses `"i32,f64->f64"` into parameter and return ABI types.
pub(crate) fn parse_native_signature(sig: &str) -> Option<(Vec<NativeTy>, NativeTy)> {
    let (param_str, ret_str) = sig.split_once("->")?;
    let ret = NativeTy::parse(ret_str)?;
    let mut params = Vec::new();
    for tok in param_str.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        params.push(NativeTy::parse(tok)?);
    }
    Some((params, ret))
}

fn string_literal(e: &Expr) -> Option<String> {
    let Expr::StringLiteral(s) = e else {
        return None;
    };
    Some(match s.value.as_utf8() {
        Some(u) => u.to_owned(),
        None => String::from_utf8_lossy(s.value.as_raw_bytes()).into_owned(),
    })
}

/// Detects pure forwarding native stubs among the top-level functions of a module.
pub fn detect_native_stubs(
    module: &Mod,
    interner: &Interner,
    sema: &SemanticModel,
) -> BTreeMap<String, NativeStub> {
    let mut found = BTreeMap::new();
    let Mod::Module(m) = module else {
        return found;
    };
    let mut counts: FxHashMap<SymbolId, u32> = FxHashMap::default();
    let mut mutated_via_global: FxHashSet<SymbolId> = FxHashSet::default();
    for scope in &sema.scopes {
        if scope.id != ScopeId::MODULE {
            for (&sym, info) in &scope.symbols {
                if info.is_global && info.is_assigned {
                    mutated_via_global.insert(sym);
                }
            }
        }
    }
    for stmt in &m.body {
        collect_stmt_top_assigns(stmt, &mut counts);
    }
    for stmt in &m.body {
        let Stmt::FunctionDef(f) = stmt else {
            continue;
        };
        if f.is_async
            || !f.decorator_list.is_empty()
            || f.args.vararg.is_some()
            || f.args.kwarg.is_some()
            || !f.args.kwonlyargs.is_empty()
            || !f.args.defaults.is_empty()
            || !f.args.posonlyargs.is_empty()
            || counts.get(&f.name).copied().unwrap_or(0) != 1
            || mutated_via_global.contains(&f.name)
            || f.body.len() != 1
        {
            continue;
        }
        let Stmt::Return(ret) = &f.body[0] else {
            continue;
        };
        let Some(Expr::Call(call)) = ret.value.as_deref() else {
            continue;
        };
        let Expr::Name(callee) = &*call.func else {
            continue;
        };
        if interner.resolve(callee.id) != "__pyc_native__"
            || !call.keywords.is_empty()
            || call.args.len() != f.args.args.len() + 3
        {
            continue;
        }
        let (Some(lib), Some(sym), Some(sig)) = (
            string_literal(&call.args[0]),
            string_literal(&call.args[1]),
            string_literal(&call.args[2]),
        ) else {
            continue;
        };
        let Some((params, ret_ty)) = parse_native_signature(&sig) else {
            continue;
        };
        if params.len() != f.args.args.len() {
            continue;
        }
        let forwards = f
            .args
            .args
            .iter()
            .zip(&call.args[3..])
            .all(|(p, a)| matches!(a, Expr::Name(n) if n.id == p.arg));
        if !forwards {
            continue;
        }
        found.insert(
            interner.resolve(f.name).to_owned(),
            NativeStub {
                lib,
                sym,
                params,
                ret: ret_ty,
                signature: sig,
            },
        );
    }
    found
}
