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

/// Describes how each native C parameter is derived from Python call arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StubArgMap {
    /// Forward Python argument at index `idx` directly.
    Param(usize),
    /// Pass `len(arg[idx])` as an unboxed `i64` (used for buffer/span length parameters).
    LenOf(usize),
}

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
    /// Number of Python arguments expected by the wrapper function.
    pub py_arity: usize,
    /// Mapping from each native parameter to either a Python argument or `len(arg)`.
    pub arg_map: Vec<StubArgMap>,
}

/// Native stubs of every project module, keyed by dotted module name then function/class name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeStubTable {
    modules: BTreeMap<String, BTreeMap<String, NativeStub>>,
    /// Per-module native class method stubs: `module -> class_name -> method_name -> NativeStub`.
    class_methods: BTreeMap<String, BTreeMap<String, BTreeMap<String, NativeStub>>>,
    /// Per-module namespace class aliases: `module -> (namespace, attr) -> class_name`.
    class_aliases: BTreeMap<String, BTreeMap<(String, String), String>>,
}

impl NativeStubTable {
    /// True when no module exposes any native function or class-method stub.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty() && self.class_methods.is_empty()
    }

    /// Registers the stubs of `module`; empty maps are ignored.
    pub fn insert_module(&mut self, module: &str, stubs: BTreeMap<String, NativeStub>) {
        if !stubs.is_empty() {
            self.modules.insert(module.to_owned(), stubs);
        }
    }

    /// Registers native class method stubs of `module`.
    pub fn insert_class_methods(
        &mut self,
        module: &str,
        classes: BTreeMap<String, BTreeMap<String, NativeStub>>,
    ) {
        if !classes.is_empty() {
            self.class_methods.insert(module.to_owned(), classes);
        }
    }

    /// Registers namespace class aliases (`class geom: Box = Box`) of `module`.
    pub fn insert_class_aliases(
        &mut self,
        module: &str,
        aliases: BTreeMap<(String, String), String>,
    ) {
        if !aliases.is_empty() {
            self.class_aliases.insert(module.to_owned(), aliases);
        }
    }

    /// Looks up `module.func`.
    pub fn get(&self, module: &str, func: &str) -> Option<&NativeStub> {
        self.modules.get(module).and_then(|m| m.get(func))
    }

    /// Looks up `module.class.method`.
    pub fn get_method(&self, module: &str, class: &str, method: &str) -> Option<&NativeStub> {
        self.class_methods
            .get(module)
            .and_then(|c| c.get(class))
            .and_then(|m| m.get(method))
    }

    /// True when `module` defines a native stub class named `class`.
    pub fn has_class(&self, module: &str, class: &str) -> bool {
        self.class_methods
            .get(module)
            .is_some_and(|c| c.contains_key(class))
    }

    /// Resolves a namespace attribute (`module.ns.attr`) to its target native class name.
    pub fn resolve_ns_class(&self, module: &str, ns: &str, attr: &str) -> Option<&str> {
        self.class_aliases
            .get(module)
            .and_then(|a| a.get(&(ns.to_owned(), attr.to_owned())))
            .map(String::as_str)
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
        for (module, classes) in &self.class_methods {
            for (cls, methods) in classes {
                for (mname, s) in methods {
                    out.push_str(&format!(
                        "{module}.{cls}.{mname}={}|{}|{};",
                        s.lib, s.sym, s.signature
                    ));
                }
            }
        }
        for (module, aliases) in &self.class_aliases {
            for ((ns, attr), target) in aliases {
                out.push_str(&format!("{module}.{ns}.{attr}=>{target};"));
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
        {
            continue;
        }
        let body_stmt = match f.body.as_slice() {
            [s] => s,
            [Stmt::Expr(doc), s] if matches!(doc.value.as_ref(), Expr::StringLiteral(_)) => s,
            _ => continue,
        };
        let call = match body_stmt {
            Stmt::Return(ret) => match ret.value.as_deref() {
                Some(Expr::Call(c)) => c,
                _ => continue,
            },
            Stmt::Expr(e) => match e.value.as_ref() {
                Expr::Call(c) => c,
                _ => continue,
            },
            _ => continue,
        };
        let Expr::Name(callee) = &*call.func else {
            continue;
        };
        if interner.resolve(callee.id) != "__pyc_native__"
            || !call.keywords.is_empty()
            || call.args.len() < 3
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
        let native_args = &call.args[3..];
        if params.len() != native_args.len() {
            continue;
        }
        let mut arg_map = Vec::with_capacity(native_args.len());
        let mut ok = true;
        for a in native_args {
            if let Expr::Name(n) = a
                && let Some(idx) = f.args.args.iter().position(|p| p.arg == n.id)
            {
                arg_map.push(StubArgMap::Param(idx));
            } else if let Expr::Call(lc) = a
                && lc.keywords.is_empty()
                && lc.args.len() == 1
                && matches!(&*lc.func, Expr::Name(ln) if interner.resolve(ln.id) == "len")
                && let Expr::Name(target) = &lc.args[0]
                && let Some(idx) = f.args.args.iter().position(|p| p.arg == target.id)
            {
                arg_map.push(StubArgMap::LenOf(idx));
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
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
                py_arity: f.args.args.len(),
                arg_map,
            },
        );
    }
    found
}

/// Detects pure forwarding native class methods (`def m(self, ...): return __pyc_native__(..., self._ptr, ...)`)
/// and namespace class aliases (`class ns: Foo = Foo`) emitted by `pyc bindgen --c++`.
#[allow(clippy::type_complexity)]
pub fn detect_native_class_methods(
    module: &Mod,
    interner: &Interner,
    sema: &SemanticModel,
) -> (
    BTreeMap<String, BTreeMap<String, NativeStub>>,
    BTreeMap<(String, String), String>,
) {
    let mut classes: BTreeMap<String, BTreeMap<String, NativeStub>> = BTreeMap::new();
    let mut aliases: BTreeMap<(String, String), String> = BTreeMap::new();
    let Mod::Module(m) = module else {
        return (classes, aliases);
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

    let mut base_links: Vec<(String, String)> = Vec::new();
    let mut candidate_aliases: Vec<(String, String, String)> = Vec::new();

    for stmt in &m.body {
        let Stmt::ClassDef(cls) = stmt else {
            continue;
        };
        if !cls.decorator_list.is_empty()
            || counts.get(&cls.name).copied().unwrap_or(0) != 1
            || mutated_via_global.contains(&cls.name)
        {
            continue;
        }
        let cls_name = interner.resolve(cls.name).to_owned();
        for base in &cls.bases {
            if let Expr::Name(bn) = base {
                base_links.push((cls_name.clone(), interner.resolve(bn.id).to_owned()));
            }
        }

        let mut methods: BTreeMap<String, NativeStub> = BTreeMap::new();
        for item in &cls.body {
            match item {
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    if let (Expr::Name(lhs), Expr::Name(rhs)) = (&a.targets[0], &*a.value) {
                        candidate_aliases.push((
                            cls_name.clone(),
                            interner.resolve(lhs.id).to_owned(),
                            interner.resolve(rhs.id).to_owned(),
                        ));
                    }
                }
                Stmt::FunctionDef(f) => {
                    if f.is_async
                        || !f.decorator_list.is_empty()
                        || f.args.vararg.is_some()
                        || f.args.kwarg.is_some()
                        || !f.args.kwonlyargs.is_empty()
                        || !f.args.defaults.is_empty()
                        || !f.args.posonlyargs.is_empty()
                        || f.args.args.is_empty()
                    {
                        continue;
                    }
                    let mname = interner.resolve(f.name);
                    if mname.starts_with("__") && mname.ends_with("__") {
                        continue;
                    }
                    let body_stmt = match f.body.as_slice() {
                        [s] => s,
                        [Stmt::Expr(doc), s]
                            if matches!(doc.value.as_ref(), Expr::StringLiteral(_)) =>
                        {
                            s
                        }
                        _ => continue,
                    };
                    let call = match body_stmt {
                        Stmt::Return(ret) => match ret.value.as_deref() {
                            Some(Expr::Call(c)) => c,
                            _ => continue,
                        },
                        Stmt::Expr(e) => match e.value.as_ref() {
                            Expr::Call(c) => c,
                            _ => continue,
                        },
                        _ => continue,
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
                    if params.len() != f.args.args.len() || params.first() != Some(&NativeTy::Ptr) {
                        continue;
                    }
                    let self_sym = f.args.args[0].arg;
                    let self_ptr_ok = matches!(
                        &call.args[3],
                        Expr::Attribute(attr)
                            if matches!(&*attr.value, Expr::Name(n) if n.id == self_sym)
                                && interner.resolve(attr.attr) == "_ptr"
                    );
                    if !self_ptr_ok {
                        continue;
                    }
                    let forwards = f.args.args[1..]
                        .iter()
                        .zip(&call.args[4..])
                        .all(|(p, a)| matches!(a, Expr::Name(n) if n.id == p.arg));
                    if !forwards {
                        continue;
                    }
                    let arity = f.args.args.len();
                    methods.insert(
                        mname.to_owned(),
                        NativeStub {
                            lib,
                            sym,
                            params,
                            ret: ret_ty,
                            signature: sig,
                            py_arity: arity,
                            arg_map: (0..arity).map(StubArgMap::Param).collect(),
                        },
                    );
                }
                _ => {}
            }
        }
        if !methods.is_empty() {
            classes.insert(cls_name, methods);
        }
    }

    // Propagate inherited native methods from base classes in the same module.
    for (derived, base) in base_links {
        if let Some(base_methods) = classes.get(&base).cloned() {
            let entry = classes.entry(derived).or_default();
            for (mname, stub) in base_methods {
                entry.entry(mname).or_insert(stub);
            }
        }
    }

    for (ns, attr, target) in candidate_aliases {
        if classes.contains_key(&target) {
            aliases.insert((ns, attr), target);
        }
    }

    (classes, aliases)
}
