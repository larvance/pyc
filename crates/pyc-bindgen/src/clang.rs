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

const CURSOR_STRUCT_DECL: c_int = 2;
const CURSOR_CLASS_DECL: c_int = 4;
const CURSOR_ENUM_DECL: c_int = 5;
const CURSOR_FIELD_DECL: c_int = 6;
const CURSOR_ENUM_CONSTANT_DECL: c_int = 7;
const CURSOR_FUNCTION_DECL: c_int = 8;
const CURSOR_TYPEDEF_DECL: c_int = 20;
const CURSOR_CXX_METHOD: c_int = 21;
const CURSOR_NAMESPACE: c_int = 22;
const CURSOR_LINKAGE_SPEC: c_int = 23;
const CURSOR_CONSTRUCTOR: c_int = 24;
const CURSOR_DESTRUCTOR: c_int = 25;
const CURSOR_TEMPLATE_TYPE_PARAMETER: c_int = 27;
const CURSOR_CLASS_TEMPLATE: c_int = 31;
const CURSOR_TYPE_ALIAS_DECL: c_int = 36;
const CURSOR_CXX_BASE_SPECIFIER: c_int = 44;

const CXX_ACCESS_INVALID: c_int = 0;
const CXX_ACCESS_PUBLIC: c_int = 1;

const CHILD_VISIT_CONTINUE: c_int = 1;
const DIAG_ERROR: c_int = 3;

const KIND_VOID: c_int = 2;
const KIND_BOOL: c_int = 3;
const KIND_POINTER: c_int = 101;
const KIND_LVALUE_REF: c_int = 103;
const KIND_RVALUE_REF: c_int = 104;
const KIND_RECORD: c_int = 105;
const KIND_ENUM: c_int = 106;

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
    // Phase 37: C++17/20 AST inspection symbols
    cxx_access: unsafe extern "C" fn(CxCursor) -> c_int,
    cxx_is_static: unsafe extern "C" fn(CxCursor) -> c_uint,
    cxx_is_const: unsafe extern "C" fn(CxCursor) -> c_uint,
    cxx_is_deleted: unsafe extern "C" fn(CxCursor) -> c_uint,
    cxx_ctor_is_copy: unsafe extern "C" fn(CxCursor) -> c_uint,
    cxx_ctor_is_move: unsafe extern "C" fn(CxCursor) -> c_uint,
    cxx_record_is_abstract: unsafe extern "C" fn(CxCursor) -> c_uint,
    is_definition: unsafe extern "C" fn(CxCursor) -> c_uint,
    enum_const_val: unsafe extern "C" fn(CxCursor) -> i64,
    enum_is_scoped: unsafe extern "C" fn(CxCursor) -> c_uint,
    type_decl: unsafe extern "C" fn(CxType) -> CxCursor,
    is_anonymous: unsafe extern "C" fn(CxCursor) -> c_uint,
    semantic_parent: unsafe extern "C" fn(CxCursor) -> CxCursor,
    brief_comment: unsafe extern "C" fn(CxCursor) -> CxString,
    type_num_template_args: unsafe extern "C" fn(CxType) -> c_int,
    type_template_arg: unsafe extern "C" fn(CxType, c_uint) -> CxType,
    typedef_underlying: unsafe extern "C" fn(CxCursor) -> CxType,
    get_num_arg_types: unsafe extern "C" fn(CxType) -> c_int,
    get_arg_type: unsafe extern "C" fn(CxType, c_uint) -> CxType,
    get_result_type: unsafe extern "C" fn(CxType) -> CxType,
    file_name: unsafe extern "C" fn(*mut c_void) -> CxString,
    specialized_template: unsafe extern "C" fn(CxCursor) -> CxCursor,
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
            cxx_access: sym!(handle, "clang_getCXXAccessSpecifier"),
            cxx_is_static: sym!(handle, "clang_CXXMethod_isStatic"),
            cxx_is_const: sym!(handle, "clang_CXXMethod_isConst"),
            cxx_is_deleted: sym!(handle, "clang_CXXMethod_isDeleted"),
            cxx_ctor_is_copy: sym!(handle, "clang_CXXConstructor_isCopyConstructor"),
            cxx_ctor_is_move: sym!(handle, "clang_CXXConstructor_isMoveConstructor"),
            cxx_record_is_abstract: sym!(handle, "clang_CXXRecord_isAbstract"),
            is_definition: sym!(handle, "clang_isCursorDefinition"),
            enum_const_val: sym!(handle, "clang_getEnumConstantDeclValue"),
            enum_is_scoped: sym!(handle, "clang_EnumDecl_isScoped"),
            type_decl: sym!(handle, "clang_getTypeDeclaration"),
            is_anonymous: sym!(handle, "clang_Cursor_isAnonymous"),
            semantic_parent: sym!(handle, "clang_getCursorSemanticParent"),
            brief_comment: sym!(handle, "clang_Cursor_getBriefCommentText"),
            type_num_template_args: sym!(handle, "clang_Type_getNumTemplateArguments"),
            type_template_arg: sym!(handle, "clang_Type_getTemplateArgumentAsType"),
            typedef_underlying: sym!(handle, "clang_getTypedefDeclUnderlyingType"),
            get_num_arg_types: sym!(handle, "clang_getNumArgTypes"),
            get_arg_type: sym!(handle, "clang_getArgType"),
            get_result_type: sym!(handle, "clang_getResultType"),
            file_name: sym!(handle, "clang_getFileName"),
            specialized_template: sym!(handle, "clang_getSpecializedCursorTemplate"),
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

    fn qualified_cursor_name(&self, cursor: CxCursor) -> String {
        let mut parts: Vec<String> = Vec::new();
        let mut cur = cursor;
        // SAFETY: cursor traversal stops at TranslationUnit or invalid cursor (bounded depth).
        unsafe {
            for _ in 0..32 {
                let kind = (self.cursor_kind)(cur);
                if matches!(
                    kind,
                    CURSOR_NAMESPACE | CURSOR_CLASS_DECL | CURSOR_STRUCT_DECL | CURSOR_ENUM_DECL
                ) {
                    let sp = self.string((self.cursor_spelling)(cur));
                    if !sp.is_empty() && sp != "__cxx11" && sp != "__1" {
                        parts.push(sp);
                    }
                    cur = (self.semantic_parent)(cur);
                } else {
                    break;
                }
            }
        }
        parts.reverse();
        parts.join("::")
    }

    fn describe_type(&self, ty: CxType) -> RawType {
        self.describe_type_depth(ty, 0)
    }

    fn describe_type_depth(&self, ty: CxType, depth: usize) -> RawType {
        // SAFETY: `ty` belongs to a translation unit that outlives this call.
        unsafe {
            let canon = (self.canonical_type)(ty);
            let size = (self.size_of)(canon);
            let spelling = self.string((self.type_spelling)(ty));
            let canon_spelling = self.string((self.type_spelling)(canon));
            let is_const = (self.is_const)(canon) != 0 || (self.is_const)(ty) != 0;

            let pointee = if canon.kind == KIND_POINTER && depth < 6 {
                let inner = (self.pointee_type)(canon);
                Some(Box::new(self.describe_type_depth(inner, depth + 1)))
            } else {
                None
            };

            let is_lvalue_ref = canon.kind == KIND_LVALUE_REF;
            let is_rvalue_ref = canon.kind == KIND_RVALUE_REF;
            let ref_inner = if (is_lvalue_ref || is_rvalue_ref) && depth < 6 {
                let inner = (self.pointee_type)(canon);
                Some(Box::new(self.describe_type_depth(inner, depth + 1)))
            } else {
                None
            };

            let record_qualified = if matches!(canon.kind, KIND_RECORD | KIND_ENUM) {
                let decl = (self.type_decl)(canon);
                let q = self.qualified_cursor_name(decl);
                if q.is_empty() { None } else { Some(q) }
            } else {
                None
            };

            let mut template_args = Vec::new();
            if canon.kind == KIND_RECORD && depth < 4 {
                let n = (self.type_num_template_args)(canon);
                if n > 0 {
                    for i in 0..(n as c_uint).min(4) {
                        let ta = (self.type_template_arg)(canon, i);
                        if ta.kind != 0 {
                            template_args.push(self.describe_type_depth(ta, depth + 1));
                        }
                    }
                }
            }

            RawType {
                kind: canon.kind,
                size,
                is_const,
                pointee,
                spelling,
                canon_spelling,
                is_lvalue_ref,
                is_rvalue_ref,
                ref_inner,
                record_qualified,
                template_args,
            }
        }
    }
}

/// A canonicalized C/C++ type as seen by libclang.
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
    /// Canonical spelling (resolved typedefs/aliases).
    pub(crate) canon_spelling: String,
    /// True for `T&` / `const T&`.
    pub(crate) is_lvalue_ref: bool,
    /// True for `T&&`.
    pub(crate) is_rvalue_ref: bool,
    /// Referenced inner type for lvalue/rvalue references.
    pub(crate) ref_inner: Option<Box<RawType>>,
    /// Qualified C++ record/enum name (`ns::Type`) when `kind` is Record or Enum.
    pub(crate) record_qualified: Option<String>,
    /// Concrete template type arguments when `kind` is a class template specialization.
    pub(crate) template_args: Vec<RawType>,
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

// =========================================================================
// Phase 37: Full C++17/20 AST Extraction (Classes, Namespaces, Enums, Templates)
// =========================================================================

/// A C++ method or constructor extracted from libclang.
#[derive(Debug, Clone)]
pub(crate) struct RawCppMethod {
    pub(crate) name: String,
    pub(crate) ret: RawType,
    pub(crate) params: Vec<(String, RawType)>,
    pub(crate) is_static: bool,
    pub(crate) is_const: bool,
    pub(crate) variadic: bool,
    pub(crate) doc: String,
}

/// A public data field of a C++ class or struct.
#[derive(Debug, Clone)]
pub(crate) struct RawCppField {
    pub(crate) name: String,
    pub(crate) ty: RawType,
    pub(crate) is_const: bool,
}

/// A C++ class, struct, or explicitly instantiated class template.
#[derive(Debug, Clone)]
pub(crate) struct RawCppClass {
    pub(crate) namespace: Vec<String>,
    pub(crate) name: String,
    /// Full C++ type spelling usable in `static_cast<T*>` / `new T(...)` (e.g. `geom::RingBuf<double>`).
    pub(crate) cpp_qualified: String,
    pub(crate) is_struct: bool,
    pub(crate) is_abstract: bool,
    /// Public base class qualified names (in declaration order).
    pub(crate) bases: Vec<String>,
    pub(crate) constructors: Vec<RawCppMethod>,
    pub(crate) has_user_ctor: bool,
    pub(crate) has_public_dtor: bool,
    pub(crate) methods: Vec<RawCppMethod>,
    pub(crate) fields: Vec<RawCppField>,
    pub(crate) doc: String,
}

/// A C++ `enum` or `enum class`.
#[derive(Debug, Clone)]
pub(crate) struct RawCppEnum {
    pub(crate) namespace: Vec<String>,
    pub(crate) name: String,
    pub(crate) is_scoped: bool,
    pub(crate) variants: Vec<(String, i64)>,
}

/// A C++ free or namespaced function (or instantiated function template).
#[derive(Debug, Clone)]
pub(crate) struct RawCppFunction {
    pub(crate) namespace: Vec<String>,
    pub(crate) name: String,
    /// Full C++ callable expression (e.g. `math::clamp_val<double>` or `geom::area`).
    pub(crate) cpp_qualified: String,
    pub(crate) ret: RawType,
    pub(crate) params: Vec<(String, RawType)>,
    pub(crate) variadic: bool,
    pub(crate) doc: String,
}

/// Complete C++17/20 declarations extracted from one or more headers.
#[derive(Debug, Default)]
pub(crate) struct RawCppHeader {
    pub(crate) classes: Vec<RawCppClass>,
    pub(crate) enums: Vec<RawCppEnum>,
    pub(crate) functions: Vec<RawCppFunction>,
    pub(crate) errors: Vec<String>,
}

/// Auto-discovers libstdc++ STL include directories (`/usr/include/c++/<ver>` + arch dir).
pub(crate) fn cpp_stl_include_dirs() -> Vec<PathBuf> {
    let mut best: Option<(u32, PathBuf, Option<PathBuf>)> = None;
    let Ok(entries) = fs::read_dir("/usr/include/c++") else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let ver_str = entry.file_name().to_string_lossy().into_owned();
        let major = ver_str
            .split('.')
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        if major == 0 {
            continue;
        }
        let main_inc = entry.path();
        if !main_inc.join("vector").is_file() {
            continue;
        }
        let arch_inc = PathBuf::from(format!("/usr/include/x86_64-linux-gnu/c++/{ver_str}"));
        let arch_opt = arch_inc.is_dir().then_some(arch_inc);
        if best.as_ref().is_none_or(|(m, _, _)| major > *m) {
            best = Some((major, main_inc, arch_opt));
        }
    }
    let mut dirs = Vec::new();
    if let Some((_, main_inc, arch_opt)) = best {
        dirs.push(main_inc);
        if let Some(a) = arch_opt {
            dirs.push(a);
        }
    }
    dirs
}

impl Api {
    fn cursor_file_path(&self, cursor: CxCursor) -> Option<PathBuf> {
        // SAFETY: all out-pointers are live stack locals.
        unsafe {
            let loc = (self.cursor_location)(cursor);
            let mut file: *mut c_void = std::ptr::null_mut();
            let (mut line, mut col, mut off) = (0 as c_uint, 0 as c_uint, 0 as c_uint);
            (self.file_location)(loc, &mut file, &mut line, &mut col, &mut off);
            if file.is_null() {
                return None;
            }
            let name = self.string((self.file_name)(file));
            if name.is_empty() {
                None
            } else {
                Some(PathBuf::from(name))
            }
        }
    }

    fn extract_callable_params(&self, cursor: CxCursor) -> Vec<(String, RawType)> {
        let mut params = Vec::new();
        // SAFETY: `cursor` belongs to a live translation unit.
        unsafe {
            let count = (self.num_arguments)(cursor);
            if count >= 0 {
                for i in 0..(count as c_uint) {
                    let arg = (self.get_argument)(cursor, i);
                    let pname = self.string((self.cursor_spelling)(arg));
                    params.push((pname, self.describe_type((self.cursor_type)(arg))));
                }
            } else {
                // Fallback via canonical function prototype type (e.g., template instantiations).
                let fty = (self.canonical_type)((self.cursor_type)(cursor));
                let n = (self.get_num_arg_types)(fty).max(0) as c_uint;
                for i in 0..n {
                    let aty = (self.get_arg_type)(fty, i);
                    params.push((format!("arg{i}"), self.describe_type(aty)));
                }
            }
        }
        params
    }

    fn extract_class(
        &self,
        cursor: CxCursor,
        namespace: &[String],
        override_name: Option<(String, String)>,
        subst: Option<&std::collections::BTreeMap<String, RawType>>,
    ) -> Option<RawCppClass> {
        // SAFETY: `cursor` is a valid ClassDecl/StructDecl/ClassTemplate definition.
        unsafe {
            let kind = (self.cursor_kind)(cursor);
            let is_tmpl = kind == CURSOR_CLASS_TEMPLATE;
            if (!is_tmpl && (self.is_definition)(cursor) == 0) || (self.is_anonymous)(cursor) != 0 {
                return None;
            }
            let is_struct = kind == CURSOR_STRUCT_DECL;
            let raw_name = self.string((self.cursor_spelling)(cursor));
            let (name, cpp_qualified) = if let Some((n, q)) = override_name {
                (n, q)
            } else {
                if raw_name.is_empty() {
                    return None;
                }
                let q = if namespace.is_empty() {
                    raw_name.clone()
                } else {
                    format!("{}::{raw_name}", namespace.join("::"))
                };
                (raw_name, q)
            };
            let is_abstract = !is_tmpl && (self.cxx_record_is_abstract)(cursor) != 0;
            let doc = self.string((self.brief_comment)(cursor));

            let mut kids: Vec<CxCursor> = Vec::new();
            (self.visit_children)(
                cursor,
                collect_children,
                &mut kids as *mut Vec<CxCursor> as *mut c_void,
            );

            let apply_subst = |ty: RawType| -> RawType {
                match subst {
                    Some(map) if !map.is_empty() => substitute_template_type(ty, map),
                    _ => ty,
                }
            };

            let mut bases = Vec::new();
            let mut constructors = Vec::new();
            let mut has_user_ctor = false;
            let mut has_public_dtor = true;
            let mut methods = Vec::new();
            let mut fields = Vec::new();

            for k in kids {
                let kk = (self.cursor_kind)(k);
                let acc = (self.cxx_access)(k);
                let is_public =
                    acc == CXX_ACCESS_PUBLIC || (acc == CXX_ACCESS_INVALID && is_struct);

                match kk {
                    CURSOR_CXX_BASE_SPECIFIER => {
                        if is_public {
                            let bty = (self.canonical_type)((self.cursor_type)(k));
                            let bdecl = (self.type_decl)(bty);
                            let bqual = self.qualified_cursor_name(bdecl);
                            if !bqual.is_empty() {
                                bases.push(bqual);
                            }
                        }
                    }
                    CURSOR_DESTRUCTOR => {
                        if !is_public || (self.cxx_is_deleted)(k) != 0 {
                            has_public_dtor = false;
                        }
                    }
                    CURSOR_CONSTRUCTOR => {
                        let is_copy = (self.cxx_ctor_is_copy)(k) != 0;
                        let is_move = (self.cxx_ctor_is_move)(k) != 0;
                        if !is_copy && !is_move {
                            has_user_ctor = true;
                        }
                        if !is_public || (self.cxx_is_deleted)(k) != 0 || is_move {
                            continue;
                        }
                        let fty = (self.canonical_type)((self.cursor_type)(k));
                        let variadic = (self.is_variadic)(fty) != 0;
                        let params: Vec<(String, RawType)> = self
                            .extract_callable_params(k)
                            .into_iter()
                            .map(|(pn, pt)| (pn, apply_subst(pt)))
                            .collect();
                        if is_copy {
                            continue;
                        }
                        constructors.push(RawCppMethod {
                            name: "__init__".to_owned(),
                            ret: apply_subst(self.describe_type((self.cursor_result_type)(k))),
                            params,
                            is_static: false,
                            is_const: false,
                            variadic,
                            doc: self.string((self.brief_comment)(k)),
                        });
                    }
                    CURSOR_CXX_METHOD => {
                        if !is_public || (self.cxx_is_deleted)(k) != 0 {
                            continue;
                        }
                        let mname = self.string((self.cursor_spelling)(k));
                        if mname.is_empty() || mname.starts_with("operator") {
                            continue;
                        }
                        let fty = (self.canonical_type)((self.cursor_type)(k));
                        let variadic = (self.is_variadic)(fty) != 0;
                        let ret_ty = {
                            let rt = (self.cursor_result_type)(k);
                            if rt.kind == 0 {
                                (self.get_result_type)(fty)
                            } else {
                                rt
                            }
                        };
                        let params: Vec<(String, RawType)> = self
                            .extract_callable_params(k)
                            .into_iter()
                            .map(|(pn, pt)| (pn, apply_subst(pt)))
                            .collect();
                        methods.push(RawCppMethod {
                            name: mname,
                            ret: apply_subst(self.describe_type(ret_ty)),
                            params,
                            is_static: (self.cxx_is_static)(k) != 0,
                            is_const: (self.cxx_is_const)(k) != 0,
                            variadic,
                            doc: self.string((self.brief_comment)(k)),
                        });
                    }
                    CURSOR_FIELD_DECL => {
                        if !is_public {
                            continue;
                        }
                        let fname = self.string((self.cursor_spelling)(k));
                        if fname.is_empty() {
                            continue;
                        }
                        let fty = apply_subst(self.describe_type((self.cursor_type)(k)));
                        let is_const = fty.is_const;
                        fields.push(RawCppField {
                            name: fname,
                            ty: fty,
                            is_const,
                        });
                    }
                    _ => {}
                }
            }

            Some(RawCppClass {
                namespace: namespace.to_vec(),
                name,
                cpp_qualified,
                is_struct,
                is_abstract,
                bases,
                constructors,
                has_user_ctor,
                has_public_dtor,
                methods,
                fields,
                doc,
            })
        }
    }

    fn extract_enum(&self, cursor: CxCursor, namespace: &[String]) -> Option<RawCppEnum> {
        // SAFETY: `cursor` is a valid EnumDecl cursor.
        unsafe {
            if (self.is_definition)(cursor) == 0 {
                return None;
            }
            let name = self.string((self.cursor_spelling)(cursor));
            let is_scoped = (self.enum_is_scoped)(cursor) != 0;
            let mut kids: Vec<CxCursor> = Vec::new();
            (self.visit_children)(
                cursor,
                collect_children,
                &mut kids as *mut Vec<CxCursor> as *mut c_void,
            );
            let mut variants = Vec::new();
            for k in kids {
                if (self.cursor_kind)(k) == CURSOR_ENUM_CONSTANT_DECL {
                    let vname = self.string((self.cursor_spelling)(k));
                    let vval = (self.enum_const_val)(k);
                    if !vname.is_empty() {
                        variants.push((vname, vval));
                    }
                }
            }
            if variants.is_empty() {
                return None;
            }
            Some(RawCppEnum {
                namespace: namespace.to_vec(),
                name,
                is_scoped,
                variants,
            })
        }
    }

    fn walk_cpp_scope(
        &self,
        parent: CxCursor,
        namespace: &mut Vec<String>,
        allowed_files: &[PathBuf],
        follow_includes: bool,
        out: &mut RawCppHeader,
    ) {
        let mut kids: Vec<CxCursor> = Vec::new();
        // SAFETY: `parent` belongs to a live translation unit.
        unsafe {
            (self.visit_children)(
                parent,
                collect_children,
                &mut kids as *mut Vec<CxCursor> as *mut c_void,
            );
        }
        for k in kids {
            if !follow_includes {
                let in_allowed = self.cursor_file_path(k).is_some_and(|fp| {
                    let canon = fs::canonicalize(&fp).unwrap_or(fp);
                    allowed_files.iter().any(|af| af == &canon)
                });
                if !in_allowed {
                    continue;
                }
            }
            let kk = unsafe { (self.cursor_kind)(k) };
            match kk {
                CURSOR_NAMESPACE => {
                    let ns = self.string(unsafe { (self.cursor_spelling)(k) });
                    if !ns.is_empty() {
                        namespace.push(ns);
                        self.walk_cpp_scope(k, namespace, allowed_files, follow_includes, out);
                        namespace.pop();
                    }
                }
                CURSOR_LINKAGE_SPEC => {
                    self.walk_cpp_scope(k, namespace, allowed_files, follow_includes, out);
                }
                CURSOR_CLASS_DECL | CURSOR_STRUCT_DECL => {
                    if let Some(cls) = self.extract_class(k, namespace, None, None)
                        && !out
                            .classes
                            .iter()
                            .any(|c| c.cpp_qualified == cls.cpp_qualified)
                    {
                        out.classes.push(cls);
                    }
                }
                CURSOR_ENUM_DECL => {
                    if let Some(en) = self.extract_enum(k, namespace) {
                        out.enums.push(en);
                    }
                }
                CURSOR_FUNCTION_DECL => {
                    let name = self.string(unsafe { (self.cursor_spelling)(k) });
                    if name.is_empty() || name.starts_with("operator") {
                        continue;
                    }
                    if name.starts_with("__pyc_") && !name.starts_with("__pyc_fn_inst_") {
                        continue;
                    }
                    let fty = unsafe { (self.canonical_type)((self.cursor_type)(k)) };
                    let variadic = unsafe { (self.is_variadic)(fty) } != 0;
                    let ret = self.describe_type(unsafe { (self.cursor_result_type)(k) });
                    let params = self.extract_callable_params(k);
                    let doc = self.string(unsafe { (self.brief_comment)(k) });
                    let cpp_qualified = if namespace.is_empty() {
                        name.clone()
                    } else {
                        format!("{}::{name}", namespace.join("::"))
                    };
                    out.functions.push(RawCppFunction {
                        namespace: namespace.clone(),
                        name,
                        cpp_qualified,
                        ret,
                        params,
                        variadic,
                        doc,
                    });
                }
                CURSOR_TYPE_ALIAS_DECL | CURSOR_TYPEDEF_DECL => {
                    let alias_name = self.string(unsafe { (self.cursor_spelling)(k) });
                    if alias_name.starts_with("__pyc_inst_") {
                        let under = unsafe { (self.typedef_underlying)(k) };
                        let canon = unsafe { (self.canonical_type)(under) };
                        let spelling = self.string(unsafe { (self.type_spelling)(under) });
                        let decl = unsafe { (self.type_decl)(canon) };
                        let dkind = unsafe { (self.cursor_kind)(decl) };
                        if matches!(dkind, CURSOR_CLASS_DECL | CURSOR_STRUCT_DECL) {
                            let (ns_vec, clean_name) = split_cpp_template_name(&spelling);
                            // libclang skips instantiated children on ClassTemplateSpecializationDecl;
                            // resolve the primary ClassTemplate and substitute concrete template args!
                            let tmpl = unsafe { (self.specialized_template)(decl) };
                            let tkind = unsafe { (self.cursor_kind)(tmpl) };
                            let extracted = if tkind == CURSOR_CLASS_TEMPLATE {
                                let raw_canon = self.describe_type(canon);
                                let mut tmpl_kids: Vec<CxCursor> = Vec::new();
                                unsafe {
                                    (self.visit_children)(
                                        tmpl,
                                        collect_children,
                                        &mut tmpl_kids as *mut Vec<CxCursor> as *mut c_void,
                                    );
                                }
                                let mut subst = std::collections::BTreeMap::new();
                                let mut param_idx = 0usize;
                                for tk in tmpl_kids {
                                    if unsafe { (self.cursor_kind)(tk) }
                                        == CURSOR_TEMPLATE_TYPE_PARAMETER
                                    {
                                        let pname =
                                            self.string(unsafe { (self.cursor_spelling)(tk) });
                                        if let Some(arg_ty) = raw_canon.template_args.get(param_idx)
                                        {
                                            subst.insert(pname, arg_ty.clone());
                                        }
                                        param_idx += 1;
                                    }
                                }
                                self.extract_class(
                                    tmpl,
                                    &ns_vec,
                                    Some((clean_name, spelling.clone())),
                                    Some(&subst),
                                )
                            } else {
                                self.extract_class(
                                    decl,
                                    &ns_vec,
                                    Some((clean_name, spelling.clone())),
                                    None,
                                )
                            };
                            if let Some(cls) = extracted
                                && !out
                                    .classes
                                    .iter()
                                    .any(|c| c.cpp_qualified == cls.cpp_qualified)
                            {
                                out.classes.push(cls);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn substitute_template_type(
    mut ty: RawType,
    subst: &std::collections::BTreeMap<String, RawType>,
) -> RawType {
    let bare = ty
        .spelling
        .trim()
        .trim_start_matches("const ")
        .trim_end_matches(" const")
        .trim();
    if let Some(rep) = subst.get(bare) {
        let mut out = rep.clone();
        out.is_const |= ty.is_const;
        return out;
    }
    if let Some(inner) = ty.ref_inner.take() {
        ty.ref_inner = Some(Box::new(substitute_template_type(*inner, subst)));
    }
    if let Some(pt) = ty.pointee.take() {
        ty.pointee = Some(Box::new(substitute_template_type(*pt, subst)));
    }
    if !ty.template_args.is_empty() {
        ty.template_args = ty
            .template_args
            .into_iter()
            .map(|a| substitute_template_type(a, subst))
            .collect();
    }
    ty
}

fn split_cpp_template_name(spec: &str) -> (Vec<String>, String) {
    let trimmed = spec.trim();
    // Split namespace before any `<` template arguments.
    let head_end = trimmed.find('<').unwrap_or(trimmed.len());
    let head = &trimmed[..head_end];
    let tail = &trimmed[head_end..];
    let mut parts: Vec<&str> = head.split("::").filter(|s| !s.is_empty()).collect();
    let base = parts.pop().unwrap_or(trimmed);
    let ns: Vec<String> = parts.into_iter().map(str::to_owned).collect();
    let py_suffix: String = tail
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let py_suffix = py_suffix.trim_matches('_').replace("__", "_");
    let clean = if py_suffix.is_empty() {
        base.to_owned()
    } else {
        format!("{base}_{py_suffix}")
    };
    (ns, clean)
}

/// Parses one or more C++17/20 headers (plus optional explicit template instantiations)
/// using libclang and returns all public classes, structs, enums, and functions.
pub(crate) fn parse_cpp_headers(
    headers: &[PathBuf],
    args: &[String],
    follow_includes: bool,
    instantiations: &[String],
) -> Result<RawCppHeader, String> {
    let api = Api::load()?;

    // Create a temporary wrapper `.hpp` that includes all headers and forces explicit template instantiations.
    static WRAP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = WRAP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let wrap_path =
        std::env::temp_dir().join(format!("pyc_bindgen_cpp_{}_{seq}.hpp", std::process::id()));

    let mut allowed_files: Vec<PathBuf> = Vec::new();
    let mut wrap_src = String::new();
    for h in headers {
        let canon = fs::canonicalize(h).unwrap_or_else(|_| h.clone());
        wrap_src.push_str(&format!("#include \"{}\"\n", canon.display()));
        allowed_files.push(canon);
    }

    let mut fn_inst_specs: Vec<(String, String)> = Vec::new();
    for (idx, raw_spec) in instantiations.iter().enumerate() {
        let spec = raw_spec.trim();
        if spec.is_empty() {
            continue;
        }
        if let Some(paren_pos) = spec.find('(') {
            // Explicit function template instantiation: e.g. `double math::clamp_val<double>(double, double, double)`
            let before_paren = spec[..paren_pos].trim();
            let args_part = &spec[paren_pos..];
            // Split return type from qualified function template name (handles `const T& ns::fn<U>`).
            if let Some(ws_pos) = before_paren.rfind(|c: char| c.is_whitespace()) {
                let ret_part = before_paren[..ws_pos].trim();
                let qual = before_paren[ws_pos..].trim().to_owned();
                let tag = format!("__pyc_fn_inst_{idx}");
                wrap_src.push_str(&format!(
                    "static inline {ret_part} (*__pyc_fn_chk_{idx}){args_part} = &{qual};\n{ret_part} {tag}{args_part};\n"
                ));
                fn_inst_specs.push((tag, qual));
            }
        } else {
            // Explicit class template instantiation alias resolved via `clang_getSpecializedCursorTemplate`.
            wrap_src.push_str(&format!("using __pyc_inst_{idx} = {spec};\n"));
        }
    }

    fs::write(&wrap_path, &wrap_src)
        .map_err(|e| format!("failed to write temporary C++ wrapper: {e}"))?;
    let canon_wrap = fs::canonicalize(&wrap_path).unwrap_or_else(|_| wrap_path.clone());
    allowed_files.push(canon_wrap);

    let path_c = CString::new(wrap_path.to_string_lossy().as_bytes())
        .map_err(|e| format!("invalid wrapper path: {e}"))?;

    let mut all_args: Vec<String> = Vec::new();
    all_args.extend(args.iter().cloned());
    for stl_dir in cpp_stl_include_dirs() {
        all_args.push("-isystem".into());
        all_args.push(stl_dir.to_string_lossy().into_owned());
    }
    if let Some(dir) = builtin_include_dir() {
        all_args.push("-isystem".into());
        all_args.push(dir.to_string_lossy().into_owned());
    }

    let c_args: Vec<CString> = all_args
        .iter()
        .map(|a| CString::new(a.as_bytes()).map_err(|e| format!("invalid argument {a}: {e}")))
        .collect::<Result<_, _>>()?;
    let arg_ptrs: Vec<*const c_char> = c_args.iter().map(|c| c.as_ptr()).collect();

    // SAFETY: all pointers passed to libclang outlive the calls; TU and index are disposed cleanly.
    let res = unsafe {
        let index = (api.create_index)(0, 0);
        if index.is_null() {
            let _ = fs::remove_file(&wrap_path);
            return Err("clang_createIndex failed".into());
        }
        let tu = (api.parse)(
            index,
            path_c.as_ptr(),
            arg_ptrs.as_ptr(),
            arg_ptrs.len() as c_int,
            std::ptr::null_mut(),
            0,
            0,
        );
        if tu.is_null() {
            (api.dispose_index)(index);
            let _ = fs::remove_file(&wrap_path);
            return Err("libclang failed to parse C++ headers".into());
        }
        let mut out = RawCppHeader::default();
        for i in 0..(api.num_diagnostics)(tu) {
            let diag = (api.get_diagnostic)(tu, i);
            if diag.is_null() {
                continue;
            }
            if (api.diagnostic_severity)(diag) >= DIAG_ERROR {
                out.errors
                    .push(api.string((api.format_diagnostic)(diag, 0)));
            }
            (api.dispose_diagnostic)(diag);
        }
        let mut ns = Vec::new();
        api.walk_cpp_scope(
            (api.tu_cursor)(tu),
            &mut ns,
            &allowed_files,
            follow_includes,
            &mut out,
        );
        // Rewrite synthetic `__pyc_fn_inst_N` declarations to their concrete `ns::fn<T>` names.
        for (tag, qual) in &fn_inst_specs {
            let (ns_vec, clean_name) = split_cpp_template_name(qual);
            for f in &mut out.functions {
                if f.name == *tag {
                    f.namespace = ns_vec.clone();
                    f.name = clean_name.clone();
                    f.cpp_qualified = qual.clone();
                    break;
                }
            }
        }
        (api.dispose_tu)(tu);
        (api.dispose_index)(index);
        Ok(out)
    };
    let _ = fs::remove_file(&wrap_path);
    res
}
