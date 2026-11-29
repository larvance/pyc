//! Minimal, dynamically loaded libclang shim used to read C/C++ header declarations.
//!
//! libclang is opened with `dlopen` at runtime, so building `pyc` does not require LLVM headers or
//! development libraries. Only the small slice of the stable libclang C API that is needed to
//! enumerate top-level function declarations (names, parameter types, return types) is bound. All
//! unsafe code is confined to this file; everything it returns is owned, safe Rust data.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fs;
use std::path::{Path, PathBuf};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

/// `CXString`: a libclang-owned string that must be released with `clang_disposeString`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CxString {
    data: *const c_void,
    private_flags: c_uint,
}

/// `CXCursor`: an opaque AST node handle, valid while its translation unit is alive.
#[repr(C)]
#[derive(Clone, Copy)]
struct CxCursor {
    kind: c_int,
    xdata: c_int,
    data: [*const c_void; 3],
}

/// `CXType`: an opaque type handle, valid while its translation unit is alive.
#[repr(C)]
#[derive(Clone, Copy)]
struct CxType {
    kind: c_int,
    data: [*mut c_void; 2],
}

/// `CXSourceLocation`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CxSourceLocation {
    ptr_data: [*const c_void; 2],
    int_data: c_uint,
}

/// `CXSourceRange`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CxSourceRange {
    ptr_data: [*const c_void; 2],
    begin_int_data: c_uint,
    end_int_data: c_uint,
}

type Visitor = extern "C" fn(CxCursor, CxCursor, *mut c_void) -> c_int;

const CURSOR_FUNCTION_DECL: c_int = 8;
const CHILD_VISIT_CONTINUE: c_int = 1;
const DIAG_ERROR: c_int = 3;

const KIND_VOID: c_int = 2;
const KIND_BOOL: c_int = 3;
const KIND_POINTER: c_int = 101;

/// A resolved libclang entry-point table.
struct Api {
    create_index: unsafe extern "C" fn(c_int, c_int) -> *mut c_void,
    dispose_index: unsafe extern "C" fn(*mut c_void),
    parse: unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *const *const c_char,
        c_int,
        *mut c_void,
        c_uint,
        c_uint,
    ) -> *mut c_void,
    dispose_tu: unsafe extern "C" fn(*mut c_void),
    tu_cursor: unsafe extern "C" fn(*mut c_void) -> CxCursor,
    visit_children: unsafe extern "C" fn(CxCursor, Visitor, *mut c_void) -> c_uint,
    cursor_kind: unsafe extern "C" fn(CxCursor) -> c_int,
    cursor_spelling: unsafe extern "C" fn(CxCursor) -> CxString,
    cursor_type: unsafe extern "C" fn(CxCursor) -> CxType,
    cursor_result_type: unsafe extern "C" fn(CxCursor) -> CxType,
    num_arguments: unsafe extern "C" fn(CxCursor) -> c_int,
    get_argument: unsafe extern "C" fn(CxCursor, c_uint) -> CxCursor,
    canonical_type: unsafe extern "C" fn(CxType) -> CxType,
    pointee_type: unsafe extern "C" fn(CxType) -> CxType,
    is_const: unsafe extern "C" fn(CxType) -> c_uint,
    size_of: unsafe extern "C" fn(CxType) -> i64,
    type_spelling: unsafe extern "C" fn(CxType) -> CxString,
    cursor_location: unsafe extern "C" fn(CxCursor) -> CxSourceLocation,
    is_from_main_file: unsafe extern "C" fn(CxSourceLocation) -> c_int,
    is_variadic: unsafe extern "C" fn(CxType) -> c_uint,
    cursor_mangling: unsafe extern "C" fn(CxCursor) -> CxString,
    get_cstring: unsafe extern "C" fn(CxString) -> *const c_char,
    dispose_string: unsafe extern "C" fn(CxString),
    num_diagnostics: unsafe extern "C" fn(*mut c_void) -> c_uint,
    get_diagnostic: unsafe extern "C" fn(*mut c_void, c_uint) -> *mut c_void,
    diagnostic_severity: unsafe extern "C" fn(*mut c_void) -> c_int,
    format_diagnostic: unsafe extern "C" fn(*mut c_void, c_uint) -> CxString,
    dispose_diagnostic: unsafe extern "C" fn(*mut c_void),
    cursor_extent: unsafe extern "C" fn(CxCursor) -> CxSourceRange,
    range_start: unsafe extern "C" fn(CxSourceRange) -> CxSourceLocation,
    range_end: unsafe extern "C" fn(CxSourceRange) -> CxSourceLocation,
    file_location: unsafe extern "C" fn(
        CxSourceLocation,
        *mut *mut c_void,
        *mut c_uint,
        *mut c_uint,
        *mut c_uint,
    ),
    cursor_kind_spelling: unsafe extern "C" fn(c_int) -> CxString,
    cursor_referenced: unsafe extern "C" fn(CxCursor) -> CxCursor,
}

fn load_symbol(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let c = CString::new(name).map_err(|e| format!("invalid symbol name {name}: {e}"))?;
    // SAFETY: `handle` is a live dlopen handle and `c` is a valid NUL-terminated string.
    let p = unsafe { dlsym(handle, c.as_ptr()) };
    if p.is_null() {
        Err(format!("libclang is missing symbol `{name}`"))
    } else {
        Ok(p)
    }
}

/// Resolves `name` and reinterprets the address as the function-pointer type `T`.
fn load_fn<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    if std::mem::size_of::<T>() != std::mem::size_of::<*mut c_void>() {
        return Err(format!("`{name}` target type is not pointer sized"));
    }
    let p = load_symbol(handle, name)?;
    // SAFETY: `T` is a function-pointer type with the same size as a data pointer (checked
    // above), and the symbol is resolved by exact libclang C API name.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

macro_rules! sym {
    ($handle:expr, $name:literal) => {
        load_fn($handle, $name)?
    };
}

impl Api {
    fn load() -> Result<Api, String> {
        let candidates = [
            "libclang-18.so.1",
            "libclang.so.1",
            "libclang.so",
            "/usr/lib/llvm-18/lib/libclang-18.so.1",
            "/usr/lib/llvm-18/lib/libclang.so.1",
            "/usr/lib/x86_64-linux-gnu/libclang-18.so.1",
        ];
        let mut handle = std::ptr::null_mut();
        for cand in candidates {
            let Ok(c) = CString::new(cand) else { continue };
            // SAFETY: valid NUL-terminated path/soname.
            handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return Err("could not load libclang (tried libclang-18.so.1, libclang.so.1)".into());
        }
        Ok(Api {
            create_index: sym!(handle, "clang_createIndex"),
            dispose_index: sym!(handle, "clang_disposeIndex"),
            parse: sym!(handle, "clang_parseTranslationUnit"),
            dispose_tu: sym!(handle, "clang_disposeTranslationUnit"),
            tu_cursor: sym!(handle, "clang_getTranslationUnitCursor"),
            visit_children: sym!(handle, "clang_visitChildren"),
            cursor_kind: sym!(handle, "clang_getCursorKind"),
            cursor_spelling: sym!(handle, "clang_getCursorSpelling"),
            cursor_type: sym!(handle, "clang_getCursorType"),
            cursor_result_type: sym!(handle, "clang_getCursorResultType"),
            num_arguments: sym!(handle, "clang_Cursor_getNumArguments"),
            get_argument: sym!(handle, "clang_Cursor_getArgument"),
            canonical_type: sym!(handle, "clang_getCanonicalType"),
            pointee_type: sym!(handle, "clang_getPointeeType"),
            is_const: sym!(handle, "clang_isConstQualifiedType"),
            size_of: sym!(handle, "clang_Type_getSizeOf"),
            type_spelling: sym!(handle, "clang_getTypeSpelling"),
            cursor_location: sym!(handle, "clang_getCursorLocation"),
            is_from_main_file: sym!(handle, "clang_Location_isFromMainFile"),
            is_variadic: sym!(handle, "clang_isFunctionTypeVariadic"),
            cursor_mangling: sym!(handle, "clang_Cursor_getMangling"),
            get_cstring: sym!(handle, "clang_getCString"),
            dispose_string: sym!(handle, "clang_disposeString"),
            num_diagnostics: sym!(handle, "clang_getNumDiagnostics"),
            get_diagnostic: sym!(handle, "clang_getDiagnostic"),
            diagnostic_severity: sym!(handle, "clang_getDiagnosticSeverity"),
            format_diagnostic: sym!(handle, "clang_formatDiagnostic"),
            dispose_diagnostic: sym!(handle, "clang_disposeDiagnostic"),
            cursor_extent: sym!(handle, "clang_getCursorExtent"),
            range_start: sym!(handle, "clang_getRangeStart"),
            range_end: sym!(handle, "clang_getRangeEnd"),
            file_location: sym!(handle, "clang_getFileLocation"),
            cursor_kind_spelling: sym!(handle, "clang_getCursorKindSpelling"),
            cursor_referenced: sym!(handle, "clang_getCursorReferenced"),
        })
    }

    /// Converts and releases a libclang string.
    fn string(&self, s: CxString) -> String {
        // SAFETY: `s` was just returned by libclang and is disposed exactly once below.
        unsafe {
            let p = (self.get_cstring)(s);
            let out = if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            };
            (self.dispose_string)(s);
            out
        }
    }

    fn describe_type(&self, ty: CxType) -> RawType {
        // SAFETY: `ty` belongs to a translation unit that outlives this call.
        unsafe {
            let canon = (self.canonical_type)(ty);
            let size = (self.size_of)(canon);
            let spelling = self.string((self.type_spelling)(ty));
            let pointee = if canon.kind == KIND_POINTER {
                let inner = (self.pointee_type)(canon);
                Some(Box::new(self.describe_type(inner)))
            } else {
                None
            };
            RawType {
                kind: canon.kind,
                size,
                is_const: (self.is_const)(canon) != 0,
                pointee,
                spelling,
            }
        }
    }
}

/// A canonicalized C type as seen by libclang.
#[derive(Debug, Clone)]
pub(crate) struct RawType {
    /// Canonical `CXTypeKind` value.
    pub(crate) kind: i32,
    /// Size in bytes when known (negative when incomplete or dependent).
    pub(crate) size: i64,
    /// Whether the canonical type is `const` qualified.
    pub(crate) is_const: bool,
    /// Pointee description for pointer types.
    pub(crate) pointee: Option<Box<RawType>>,
    /// Source spelling used in diagnostics.
    pub(crate) spelling: String,
}

impl RawType {
    pub(crate) fn is_void(&self) -> bool {
        self.kind == KIND_VOID
    }

    pub(crate) fn is_bool(&self) -> bool {
        self.kind == KIND_BOOL
    }
}

/// A function declaration extracted from a header's main file.
#[derive(Debug, Clone)]
pub(crate) struct RawFunction {
    pub(crate) name: String,
    pub(crate) ret: RawType,
    pub(crate) params: Vec<(String, RawType)>,
    pub(crate) variadic: bool,
    /// False when the linker-visible name differs from the source name (C++ mangling).
    pub(crate) plain_symbol: bool,
}

/// Result of parsing one header.
#[derive(Debug, Default)]
pub(crate) struct RawHeader {
    pub(crate) functions: Vec<RawFunction>,
    pub(crate) errors: Vec<String>,
}

struct VisitCtx<'a> {
    api: &'a Api,
    cursors: Vec<CxCursor>,
    follow_includes: bool,
}

extern "C" fn collect_functions(cursor: CxCursor, _parent: CxCursor, data: *mut c_void) -> c_int {
    // SAFETY: `data` is the `VisitCtx` owned by `parse_header` for the duration of the visit.
    let ctx = unsafe { &mut *(data as *mut VisitCtx<'_>) };
    // SAFETY: `cursor` is valid for the visit; the API pointers were resolved by `Api::load`.
    unsafe {
        if (ctx.api.cursor_kind)(cursor) == CURSOR_FUNCTION_DECL {
            let loc = (ctx.api.cursor_location)(cursor);
            if ctx.follow_includes || (ctx.api.is_from_main_file)(loc) != 0 {
                ctx.cursors.push(cursor);
            }
        }
    }
    CHILD_VISIT_CONTINUE
}

/// Locates the clang builtin header directory (stddef.h, stdint.h) so libclang can resolve it.
fn builtin_include_dir() -> Option<PathBuf> {
    let mut best: Option<(u32, PathBuf)> = None;
    for root in ["/usr/lib", "/usr/local/lib", "/usr/lib64"] {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let clang_root = if name.starts_with("llvm-") {
                entry.path().join("lib").join("clang")
            } else if name == "clang" {
                entry.path()
            } else {
                continue;
            };
            let Ok(versions) = fs::read_dir(&clang_root) else {
                continue;
            };
            for v in versions.flatten() {
                let inc = v.path().join("include");
                if !inc.join("stddef.h").is_file() {
                    continue;
                }
                let major = v
                    .file_name()
                    .to_string_lossy()
                    .split('.')
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                if best.as_ref().is_none_or(|(m, _)| major > *m) {
                    best = Some((major, inc));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Parses `header` with libclang and returns its function declarations.
///
/// `args` are extra compiler arguments (`-I...`, `-D...`, `-x c++`). When `follow_includes` is
/// set, declarations from every included header are returned, not only those in `header` itself
/// (needed for umbrella headers such as `math.h` whose prototypes live in `bits/*.h`).
pub(crate) fn parse_header(
    header: &Path,
    args: &[String],
    follow_includes: bool,
) -> Result<RawHeader, String> {
    let api = Api::load()?;
    let path = CString::new(header.to_string_lossy().as_bytes())
        .map_err(|e| format!("invalid header path: {e}"))?;
    let mut all_args: Vec<String> = Vec::new();
    all_args.extend(args.iter().cloned());
    if let Some(dir) = builtin_include_dir() {
        all_args.push("-isystem".into());
        all_args.push(dir.to_string_lossy().into_owned());
    }
    let c_args: Vec<CString> = all_args
        .iter()
        .map(|a| CString::new(a.as_bytes()).map_err(|e| format!("invalid argument {a}: {e}")))
        .collect::<Result<_, _>>()?;
    let arg_ptrs: Vec<*const c_char> = c_args.iter().map(|c| c.as_ptr()).collect();

    // SAFETY: all pointers passed to libclang outlive the calls; every handle created here is
    // disposed before returning, and extracted data is copied into owned Rust values first.
    unsafe {
        let index = (api.create_index)(0, 0);
        if index.is_null() {
            return Err("clang_createIndex failed".into());
        }
        let tu = (api.parse)(
            index,
            path.as_ptr(),
            arg_ptrs.as_ptr(),
            arg_ptrs.len() as c_int,
            std::ptr::null_mut(),
            0,
            0,
        );
        if tu.is_null() {
            (api.dispose_index)(index);
            return Err(format!("libclang failed to parse {}", header.display()));
        }
        let mut result = RawHeader::default();
        for i in 0..(api.num_diagnostics)(tu) {
            let diag = (api.get_diagnostic)(tu, i);
            if diag.is_null() {
                continue;
            }
            if (api.diagnostic_severity)(diag) >= DIAG_ERROR {
                result
                    .errors
                    .push(api.string((api.format_diagnostic)(diag, 0)));
            }
            (api.dispose_diagnostic)(diag);
        }
        let mut ctx = VisitCtx {
            api: &api,
            cursors: Vec::new(),
            follow_includes,
        };
        (api.visit_children)(
            (api.tu_cursor)(tu),
            collect_functions,
            &mut ctx as *mut VisitCtx<'_> as *mut c_void,
        );
        for cursor in ctx.cursors.iter().copied() {
            let name = api.string((api.cursor_spelling)(cursor));
            let mangled = api.string((api.cursor_mangling)(cursor));
            let fn_type = (api.cursor_type)(cursor);
            let variadic = (api.is_variadic)((api.canonical_type)(fn_type)) != 0;
            let ret = api.describe_type((api.cursor_result_type)(cursor));
            let mut params = Vec::new();
            let count = (api.num_arguments)(cursor).max(0) as c_uint;
            for i in 0..count {
                let arg = (api.get_argument)(cursor, i);
                let pname = api.string((api.cursor_spelling)(arg));
                params.push((pname, api.describe_type((api.cursor_type)(arg))));
            }
            result.functions.push(RawFunction {
                plain_symbol: mangled.is_empty() || mangled == name,
                name,
                ret,
                params,
                variadic,
            });
        }
        (api.dispose_tu)(tu);
        (api.dispose_index)(index);
        Ok(result)
    }
}

/// A node of the libclang AST, copied into owned Rust data.
#[derive(Debug, Clone)]
pub struct AstNode {
    /// libclang cursor kind spelling (`FunctionDecl`, `IfStmt`, `CallExpr`, ...).
    pub kind: String,
    /// Cursor spelling (identifier name where applicable).
    pub spelling: String,
    /// Start byte offset of the node extent in its source file.
    pub start: usize,
    /// End byte offset (exclusive) of the node extent.
    pub end: usize,
    /// Kind spelling of the declaration a `DeclRefExpr` refers to (empty otherwise).
    pub referenced_kind: String,
    /// Canonical type: the variable type for `VarDecl`/`ParmDecl`, the result type for
    /// `FunctionDecl`.
    pub ty: Option<RawTypeInfo>,
    /// Child nodes in source order.
    pub children: Vec<AstNode>,
}

/// Public view of a canonical C type attached to an [`AstNode`].
#[derive(Debug, Clone)]
pub struct RawTypeInfo {
    /// Source spelling of the type.
    pub spelling: String,
    /// Canonical `CXTypeKind`.
    pub kind: i32,
    /// Size in bytes when known.
    pub size: i64,
    /// True for pointer types.
    pub is_pointer: bool,
}

/// Result of [`parse_function_definitions`].
#[derive(Debug, Default)]
pub struct AstFile {
    /// Function definitions (with bodies) declared in the parsed file itself.
    pub functions: Vec<AstNode>,
    /// Error diagnostics reported by clang.
    pub errors: Vec<String>,
}

extern "C" fn collect_children(cursor: CxCursor, _parent: CxCursor, data: *mut c_void) -> c_int {
    // SAFETY: `data` is the `Vec<CxCursor>` owned by the caller for the duration of the visit.
    let out = unsafe { &mut *(data as *mut Vec<CxCursor>) };
    out.push(cursor);
    CHILD_VISIT_CONTINUE
}

const MAX_AST_DEPTH: usize = 48;

impl Api {
    fn offset_of(&self, loc: CxSourceLocation) -> usize {
        let mut file: *mut c_void = std::ptr::null_mut();
        let (mut line, mut col, mut off) = (0 as c_uint, 0 as c_uint, 0 as c_uint);
        // SAFETY: all out-pointers reference live locals.
        unsafe { (self.file_location)(loc, &mut file, &mut line, &mut col, &mut off) };
        off as usize
    }

    fn build_node(&self, cursor: CxCursor, depth: usize) -> AstNode {
        // SAFETY: `cursor` belongs to a translation unit that outlives this call.
        unsafe {
            let kind = self.string((self.cursor_kind_spelling)((self.cursor_kind)(cursor)));
            let spelling = self.string((self.cursor_spelling)(cursor));
            let range = (self.cursor_extent)(cursor);
            let start = self.offset_of((self.range_start)(range));
            let end = self.offset_of((self.range_end)(range));
            let referenced_kind = if kind == "DeclRefExpr" {
                let r = (self.cursor_referenced)(cursor);
                self.string((self.cursor_kind_spelling)((self.cursor_kind)(r)))
            } else {
                String::new()
            };
            let ty = match kind.as_str() {
                "VarDecl" | "ParmDecl" | "FunctionDecl" => {
                    let t = if kind == "FunctionDecl" {
                        (self.cursor_result_type)(cursor)
                    } else {
                        (self.cursor_type)(cursor)
                    };
                    let raw = self.describe_type(t);
                    Some(RawTypeInfo {
                        spelling: raw.spelling,
                        kind: raw.kind,
                        size: raw.size,
                        is_pointer: raw.kind == KIND_POINTER,
                    })
                }
                _ => None,
            };
            let mut children = Vec::new();
            if depth < MAX_AST_DEPTH {
                let mut kids: Vec<CxCursor> = Vec::new();
                (self.visit_children)(
                    cursor,
                    collect_children,
                    &mut kids as *mut Vec<CxCursor> as *mut c_void,
                );
                for k in kids {
                    children.push(self.build_node(k, depth + 1));
                }
            }
            AstNode {
                kind,
                spelling,
                start,
                end,
                referenced_kind,
                ty,
                children,
            }
        }
    }
}

/// Parses `source` with libclang and returns every function *definition* located in the file
/// itself (not in included headers) as an owned AST subtree.
pub fn parse_function_definitions(source: &Path, args: &[String]) -> Result<AstFile, String> {
    let api = Api::load()?;
    let path = CString::new(source.to_string_lossy().as_bytes())
        .map_err(|e| format!("invalid source path: {e}"))?;
    let mut all_args: Vec<String> = args.to_vec();
    if let Some(dir) = builtin_include_dir() {
        all_args.push("-isystem".into());
        all_args.push(dir.to_string_lossy().into_owned());
    }
    let c_args: Vec<CString> = all_args
        .iter()
        .map(|a| CString::new(a.as_bytes()).map_err(|e| format!("invalid argument {a}: {e}")))
        .collect::<Result<_, _>>()?;
    let arg_ptrs: Vec<*const c_char> = c_args.iter().map(|c| c.as_ptr()).collect();
    // SAFETY: see `parse_header`; handles are disposed before returning.
    unsafe {
        let index = (api.create_index)(0, 0);
        if index.is_null() {
            return Err("clang_createIndex failed".into());
        }
        let tu = (api.parse)(
            index,
            path.as_ptr(),
            arg_ptrs.as_ptr(),
            arg_ptrs.len() as c_int,
            std::ptr::null_mut(),
            0,
            0,
        );
        if tu.is_null() {
            (api.dispose_index)(index);
            return Err(format!("libclang failed to parse {}", source.display()));
        }
        let mut result = AstFile::default();
        for i in 0..(api.num_diagnostics)(tu) {
            let diag = (api.get_diagnostic)(tu, i);
            if diag.is_null() {
                continue;
            }
            if (api.diagnostic_severity)(diag) >= DIAG_ERROR {
                result
                    .errors
                    .push(api.string((api.format_diagnostic)(diag, 0)));
            }
            (api.dispose_diagnostic)(diag);
        }
        let mut ctx = VisitCtx {
            api: &api,
            cursors: Vec::new(),
            follow_includes: false,
        };
        (api.visit_children)(
            (api.tu_cursor)(tu),
            collect_functions,
            &mut ctx as *mut VisitCtx<'_> as *mut c_void,
        );
        for cursor in ctx.cursors.iter().copied() {
            let node = api.build_node(cursor, 0);
            if node.children.iter().any(|c| c.kind == "CompoundStmt") {
                result.functions.push(node);
            }
        }
        (api.dispose_tu)(tu);
        (api.dispose_index)(index);
        Ok(result)
    }
}
