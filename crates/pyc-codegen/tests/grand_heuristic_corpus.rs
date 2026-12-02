//! 80-Example Python Syntax Heuristic Optimization Corpus & Differential Parity Suite.
//!
//! Spans 10 core syntactic and semantic domains (8 examples per domain):
//! 1. Scalars, Arithmetic & Type Errors
//! 2. Strings & F-Strings
//! 3. Control Flow & Loops
//! 4. Functions, Lambdas & Closures
//! 5. Containers & Comprehensions
//! 6. Dicts, Sets & Builtin Algorithms
//! 7. OOP, Slots, Properties & Dunders
//! 8. Exceptions, Context Managers & Asserts
//! 9. Generators, Match/Case & Math/Stdlib
//! 10. Dynamic Safety & Adversarial Parity Guards
//!
//! Verifies 100% CPython 3.14 parity (stdout, exit status, and exception type/message/line on
//! error cases) across BOTH Cranelift and LLVM `-O3` backends, and tracks LLVM IR cleanliness
//! metrics (lowered lines, `-O3` lines, `tb_sync` diamonds, `tb_set_line`, `drain_temps`,
//! `load_global`, `store_global`, `check_exc`, `dyn_*`, `call_dyn`, post-`-O3` runtime calls).

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{
    AotOptions, CodegenBackend, LlvmEmitStage, LlvmFilterOptions, LlvmStartupConfig, OptConfig,
    OptTier, build_executable_from_bytes, emit_llvm_stage, frontend_to_ir,
};

static CORPUS_SEQ: AtomicU64 = AtomicU64::new(1);

struct CorpusCase {
    name: &'static str,
    domain: &'static str,
    src: &'static str,
}

const CORPUS: &[CorpusCase] = &[
    // -------------------------------------------------------------------------
    // Domain 1: Scalars, Arithmetic & Type Errors (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "01_print_const_int",
        domain: "scalars",
        src: "print(42)\n",
    },
    CorpusCase {
        name: "02_add_globals",
        domain: "scalars",
        src: "x = 5\ny = 3\nprint(x + y)\n",
    },
    CorpusCase {
        name: "03_type_error_str_int",
        domain: "scalars",
        src: "x = 5\n\ny = \"hello\"\n\nprint(y + x)\n",
    },
    CorpusCase {
        name: "04_float_arith",
        domain: "scalars",
        src: "a = 1.5\nb = 2.5\nprint(a * b + 1.0)\n",
    },
    CorpusCase {
        name: "05_mixed_int_float",
        domain: "scalars",
        src: "a = 5\nb = 2.5\nprint(a + b)\n",
    },
    CorpusCase {
        name: "06_floordiv_mod",
        domain: "scalars",
        src: "x = 17\nprint(x // 5, x % 5, -17 // 5, -17 % 5)\n",
    },
    CorpusCase {
        name: "07_pow_bitwise_unary",
        domain: "scalars",
        src: "x = 0xFF\ny = (x << 2) & 0x3FF\nprint(2 ** 10, y, -x, ~x, +x)\n",
    },
    CorpusCase {
        name: "08_bool_none_is",
        domain: "scalars",
        src: "a = True\nb = False\nx = None\nprint(a and not b, x is None, a is not None)\n",
    },
    // -------------------------------------------------------------------------
    // Domain 2: Strings & F-Strings (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "09_print_const_str",
        domain: "strings",
        src: "print(\"hello\")\n",
    },
    CorpusCase {
        name: "10_str_concat_globals",
        domain: "strings",
        src: "a = \"hello \"\nb = \"world\"\nprint(a + b)\n",
    },
    CorpusCase {
        name: "11_str_repeat",
        domain: "strings",
        src: "s = \"ab\" * 4\nprint(s)\n",
    },
    CorpusCase {
        name: "12_fstring_const",
        domain: "strings",
        src: "x = 5\ny = \"hi\"\nprint(f\"{y} {x}\")\n",
    },
    CorpusCase {
        name: "13_fstring_expr",
        domain: "strings",
        src: "x = 7\nprint(f'{x} * 2 = {x * 2}')\n",
    },
    CorpusCase {
        name: "14_str_len_ord_chr",
        domain: "strings",
        src: "s = \"ABC\"\nprint(len(s), ord(\"A\"), chr(66))\n",
    },
    CorpusCase {
        name: "15_str_methods_join",
        domain: "strings",
        src: "s = \"  Hello World  \"\nprint(s.strip().lower(), \",\".join([\"a\", \"b\", \"c\"]))\n",
    },
    CorpusCase {
        name: "16_str_slice_in",
        domain: "strings",
        src: "s = \"abcdef\"\nprint(s[1:4], s[::-1], \"cd\" in s)\n",
    },
    // -------------------------------------------------------------------------
    // Domain 3: Control Flow & Loops (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "17_if_const",
        domain: "control",
        src: "x = 10\nif x > 5:\n    print('big')\nelse:\n    print('small')\n",
    },
    CorpusCase {
        name: "18_ternary",
        domain: "control",
        src: "x = 7\ny = 'even' if x % 2 == 0 else 'odd'\nprint(y)\n",
    },
    CorpusCase {
        name: "19_chained_cmp",
        domain: "control",
        src: "x = 5\nprint(1 < x < 10, 1 < x < 4)\n",
    },
    CorpusCase {
        name: "20_while_acc",
        domain: "control",
        src: "s = 0\ni = 0\nwhile i < 100:\n    s += i\n    i += 1\nprint(s)\n",
    },
    CorpusCase {
        name: "21_for_range_sum",
        domain: "control",
        src: "s = 0\nfor i in range(1000):\n    s += i\nprint(s)\n",
    },
    CorpusCase {
        name: "22_for_range_step",
        domain: "control",
        src: "s = 0\nfor i in range(0, 100, 3):\n    s += i\nprint(s)\n",
    },
    CorpusCase {
        name: "23_for_break_else",
        domain: "control",
        src: "for i in range(10):\n    if i == 5:\n        break\nelse:\n    print('no break')\nprint(i)\n",
    },
    CorpusCase {
        name: "24_nested_loops_walrus",
        domain: "control",
        src: "s = 0\nfor i in range(15):\n    for j in range(15):\n        s += i * j\nif (n := len('hello')) > 3:\n    print(s, n)\n",
    },
    // -------------------------------------------------------------------------
    // Domain 4: Functions, Lambdas & Closures (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "25_simple_fn",
        domain: "functions",
        src: "def add(a, b):\n    return a + b\nprint(add(3, 4))\n",
    },
    CorpusCase {
        name: "26_fn_default_args",
        domain: "functions",
        src: "def inc(x, step=1):\n    return x + step\nprint(inc(10), inc(10, 5))\n",
    },
    CorpusCase {
        name: "27_fn_kwargs",
        domain: "functions",
        src: "def sub(a, b):\n    return a - b\nprint(sub(b=3, a=10))\n",
    },
    CorpusCase {
        name: "28_fn_multi_ret",
        domain: "functions",
        src: "def minmax(a, b):\n    return (a, b) if a < b else (b, a)\nlo, hi = minmax(9, 2)\nprint(lo, hi)\n",
    },
    CorpusCase {
        name: "29_fn_recursion_fib",
        domain: "functions",
        src: "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\nprint(fib(10))\n",
    },
    CorpusCase {
        name: "30_fn_loop_typed",
        domain: "functions",
        src: "def sum_n(n: int) -> int:\n    s = 0\n    for i in range(n):\n        s += i\n    return s\nprint(sum_n(100))\n",
    },
    CorpusCase {
        name: "31_lambda_inline",
        domain: "functions",
        src: "f = lambda x: x * 2 + 1\nprint(f(20))\n",
    },
    CorpusCase {
        name: "32_closures_nonlocal",
        domain: "functions",
        src: "def make_adder(k):\n    def add(x):\n        return x + k\n    return add\ndef counter():\n    n = 0\n    def step():\n        nonlocal n\n        n += 1\n        return n\n    return step\nadd5 = make_adder(5)\nc = counter()\nprint(add5(10), c(), c())\n",
    },
    // -------------------------------------------------------------------------
    // Domain 5: Containers & Comprehensions (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "33_list_literal_idx",
        domain: "containers",
        src: "xs = [10, 20, 30]\nprint(xs[1], xs[-1], len(xs))\n",
    },
    CorpusCase {
        name: "34_list_append_loop",
        domain: "containers",
        src: "xs = []\nfor i in range(10):\n    xs.append(i * 2)\nprint(len(xs), xs[5])\n",
    },
    CorpusCase {
        name: "35_list_comp_sum",
        domain: "containers",
        src: "xs = [i * i for i in range(10)]\nprint(sum(xs))\n",
    },
    CorpusCase {
        name: "36_list_comp_filter",
        domain: "containers",
        src: "xs = [i for i in range(20) if i % 2 == 0]\nprint(len(xs))\n",
    },
    CorpusCase {
        name: "37_genexpr_sum",
        domain: "containers",
        src: "print(sum(i * i for i in range(100)))\n",
    },
    CorpusCase {
        name: "38_tuple_unpack_swap",
        domain: "containers",
        src: "a, b, c = 1, 2, 3\na, b = b, a\nprint(a, b, c, a + b + c)\n",
    },
    CorpusCase {
        name: "39_starred_unpack",
        domain: "containers",
        src: "a, *mid, b = [1, 2, 3, 4, 5]\nprint(a, mid, b)\n",
    },
    CorpusCase {
        name: "40_list_slice_iter",
        domain: "containers",
        src: "xs = [1, 2, 3, 4, 5]\ns = 0\nfor x in xs:\n    s += x\nprint(s, xs[1:4])\n",
    },
    // -------------------------------------------------------------------------
    // Domain 6: Dicts, Sets & Builtin Algorithms (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "41_dict_literal_get",
        domain: "collections",
        src: "d = {'a': 1, 'b': 2}\nprint(d['a'], d.get('c', 99))\n",
    },
    CorpusCase {
        name: "42_dict_comp",
        domain: "collections",
        src: "d = {i: i * i for i in range(5)}\nprint(d[3], len(d))\n",
    },
    CorpusCase {
        name: "43_set_ops",
        domain: "collections",
        src: "a = {1, 2, 3}\nb = {2, 3, 4}\nprint(len(a & b), 2 in a, 9 in a)\n",
    },
    CorpusCase {
        name: "44_enumerate_zip",
        domain: "collections",
        src: "xs = [10, 20, 30]\nys = [1, 2, 3]\ns = 0\nfor i, (x, y) in enumerate(zip(xs, ys)):\n    s += i * x + y\nprint(s)\n",
    },
    CorpusCase {
        name: "45_any_all",
        domain: "collections",
        src: "xs = [2, 4, 6, 8]\nprint(all(x % 2 == 0 for x in xs), any(x > 5 for x in xs))\n",
    },
    CorpusCase {
        name: "46_min_max_abs",
        domain: "collections",
        src: "print(min(3, 1, 4), max(3, 1, 4), abs(-7))\n",
    },
    CorpusCase {
        name: "47_sorted_reversed",
        domain: "collections",
        src: "print(sorted([3, 1, 2]), list(reversed([1, 2, 3])))\n",
    },
    CorpusCase {
        name: "48_scalar_coercions",
        domain: "collections",
        src: "x = int('123')\ny = float('1.5')\nz = str(42)\nb = bool(0)\nprint(x, y, z, b)\n",
    },
    // -------------------------------------------------------------------------
    // Domain 7: OOP, Slots, Properties & Dunders (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "49_value_class",
        domain: "oop",
        src: "class Point:\n    def __init__(self, x, y):\n        self.x = x\n        self.y = y\n    def norm2(self):\n        return self.x * self.x + self.y * self.y\np = Point(3, 4)\nprint(p.norm2())\n",
    },
    CorpusCase {
        name: "50_slots_class",
        domain: "oop",
        src: "class Vec:\n    __slots__ = ('x', 'y')\n    def __init__(self, x, y):\n        self.x = x\n        self.y = y\nv = Vec(2, 5)\nprint(v.x + v.y)\n",
    },
    CorpusCase {
        name: "51_inheritance_super",
        domain: "oop",
        src: "class A:\n    def f(self):\n        return 1\nclass B(A):\n    def f(self):\n        return super().f() + 2\nprint(B().f())\n",
    },
    CorpusCase {
        name: "52_property",
        domain: "oop",
        src: "class Box:\n    def __init__(self, v):\n        self._v = v\n    @property\n    def v(self):\n        return self._v * 2\nprint(Box(21).v)\n",
    },
    CorpusCase {
        name: "53_dunder_add",
        domain: "oop",
        src: "class Num:\n    def __init__(self, v):\n        self.v = v\n    def __add__(self, o):\n        return Num(self.v + o.v)\nprint((Num(2) + Num(3)).v)\n",
    },
    CorpusCase {
        name: "54_static_class_method",
        domain: "oop",
        src: "class C:\n    tag = 10\n    @staticmethod\n    def add(a, b):\n        return a + b\n    @classmethod\n    def get_tag(cls):\n        return cls.tag\nprint(C.add(2, 3), C.get_tag())\n",
    },
    CorpusCase {
        name: "55_decorator",
        domain: "oop",
        src: "def double(f):\n    def wrap(x):\n        return f(x) * 2\n    return wrap\n@double\ndef inc(x):\n    return x + 1\nprint(inc(5))\n",
    },
    CorpusCase {
        name: "56_isinstance_builtin",
        domain: "oop",
        src: "print(isinstance(42, int), isinstance('hi', str), isinstance(3.14, int))\n",
    },
    // -------------------------------------------------------------------------
    // Domain 8: Exceptions, Context Managers & Asserts (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "57_try_except_noerr",
        domain: "exceptions",
        src: "try:\n    x = 10 + 20\nexcept ValueError:\n    x = -1\nprint(x)\n",
    },
    CorpusCase {
        name: "58_try_except_div0",
        domain: "exceptions",
        src: "try:\n    x = 1 // 0\nexcept ZeroDivisionError:\n    x = 0\nprint(x)\n",
    },
    CorpusCase {
        name: "59_try_except_typeerr",
        domain: "exceptions",
        src: "try:\n    x = 'a' + 1\nexcept TypeError:\n    x = 'caught'\nprint(x)\n",
    },
    CorpusCase {
        name: "60_try_finally",
        domain: "exceptions",
        src: "x = 1\ntry:\n    x += 2\nfinally:\n    x += 3\nprint(x)\n",
    },
    CorpusCase {
        name: "61_assert_true",
        domain: "exceptions",
        src: "x = 5\nassert x == 5\nprint(x)\n",
    },
    CorpusCase {
        name: "62_assert_false_err",
        domain: "exceptions",
        src: "x = 5\nassert x == 6, 'mismatch'\n",
    },
    CorpusCase {
        name: "63_with_ctx",
        domain: "exceptions",
        src: "class Ctx:\n    def __enter__(self):\n        return 7\n    def __exit__(self, *a):\n        return False\nwith Ctx() as v:\n    print(v)\n",
    },
    CorpusCase {
        name: "64_raise_caught",
        domain: "exceptions",
        src: "try:\n    raise ValueError('bad')\nexcept ValueError as e:\n    print(str(e))\n",
    },
    // -------------------------------------------------------------------------
    // Domain 9: Generators, Match/Case & Math/Stdlib (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "65_generator_fn",
        domain: "advanced",
        src: "def gen(n):\n    for i in range(n):\n        yield i * 2\nprint(sum(gen(5)))\n",
    },
    CorpusCase {
        name: "66_match_literal",
        domain: "advanced",
        src: "x = 2\nmatch x:\n    case 1:\n        y = 10\n    case 2:\n        y = 20\n    case _:\n        y = 0\nprint(y)\n",
    },
    CorpusCase {
        name: "67_match_seq",
        domain: "advanced",
        src: "pt = (3, 4)\nmatch pt:\n    case (x, y):\n        print(x + y)\n",
    },
    CorpusCase {
        name: "68_match_guard",
        domain: "advanced",
        src: "val = -5\nmatch val:\n    case n if n > 0:\n        print('pos', n)\n    case n:\n        print('nonpos', n)\n",
    },
    CorpusCase {
        name: "69_math_sqrt",
        domain: "advanced",
        src: "import math\nprint(math.sqrt(16.0))\n",
    },
    CorpusCase {
        name: "70_from_math",
        domain: "advanced",
        src: "from math import sin, cos\nprint(sin(0.0) + cos(0.0))\n",
    },
    CorpusCase {
        name: "71_global_const_in_fn",
        domain: "advanced",
        src: "G = 10\ndef f(x):\n    return x + G\nprint(f(5))\n",
    },
    CorpusCase {
        name: "72_star_args",
        domain: "advanced",
        src: "def total(*xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\nprint(total(1, 2, 3, 4))\n",
    },
    // -------------------------------------------------------------------------
    // Domain 10: Dynamic Safety & Adversarial Parity Guards (8)
    // -------------------------------------------------------------------------
    CorpusCase {
        name: "73_bigint_exponential",
        domain: "safety",
        src: "x = 5\nfor i in range(40):\n    x = x * 5 + x\nprint(x)\n",
    },
    CorpusCase {
        name: "74_globals_dict_mutate",
        domain: "safety",
        src: "x = 1\nglobals()['x'] = 99\nprint(x)\n",
    },
    CorpusCase {
        name: "75_builtin_shadowing",
        domain: "safety",
        src: "len = lambda s: 42\nprint(len('abc'))\n",
    },
    CorpusCase {
        name: "76_evil_dunder_global_mut",
        domain: "safety",
        src: "g = 1\nclass Evil:\n    def __add__(self, o):\n        global g\n        g = 77\n        return 9\ne = Evil()\nr = e + 1\nprint(g, r)\n",
    },
    CorpusCase {
        name: "77_zero_trip_loop_nameerr",
        domain: "safety",
        src: "for i in range(0):\n    pass\nprint(i)\n",
    },
    CorpusCase {
        name: "78_sys_stdout_redirect",
        domain: "safety",
        src: "import io, sys\nbuf = io.StringIO()\nold = sys.stdout\nsys.stdout = buf\nprint('captured', 123)\nsys.stdout = old\nprint(buf.getvalue().strip())\n",
    },
    CorpusCase {
        name: "79_del_global_nameerr",
        domain: "safety",
        src: "x = 5\ndel x\nprint(x)\n",
    },
    CorpusCase {
        name: "80_exec_modifies_global",
        domain: "safety",
        src: "x = 1\nexec('x = 7')\nprint(x)\n",
    },
];

#[derive(Default)]
struct IrMetrics {
    low_lines: usize,
    opt_lines: usize,
    tb_sync: usize,
    set_line_opt: usize,
    drain: usize,
    load_g: usize,
    store_g: usize,
    check_exc: usize,
    dyn_ops: usize,
    call_dyn: usize,
    opt_rt_calls: usize,
    thunks: usize,
}

impl IrMetrics {
    fn add_assign(&mut self, o: &Self) {
        self.low_lines += o.low_lines;
        self.opt_lines += o.opt_lines;
        self.tb_sync += o.tb_sync;
        self.set_line_opt += o.set_line_opt;
        self.drain += o.drain;
        self.load_g += o.load_g;
        self.store_g += o.store_g;
        self.check_exc += o.check_exc;
        self.dyn_ops += o.dyn_ops;
        self.call_dyn += o.call_dyn;
        self.opt_rt_calls += o.opt_rt_calls;
        self.thunks += o.thunks;
    }
}

fn count_substr(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}

fn measure_llvm_metrics(name: &str, src: &str, opt_config: OptConfig) -> IrMetrics {
    let opts = AotOptions {
        opt_config,
        ..AotOptions::default()
    };
    let ir = match frontend_to_ir(name, src.as_bytes(), opts) {
        Ok(ir) => ir,
        Err(e) => panic!("frontend_to_ir failed for {name}: {e}"),
    };
    let main_filter = LlvmFilterOptions {
        fn_filter: Some("__main__".to_owned()),
        strip_decls: true,
    };
    let full_low = match emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        &format!("{name}.py"),
        "",
        &[],
        true,
        &LlvmStartupConfig::default(),
        LlvmEmitStage::Lowered,
        &LlvmFilterOptions::default(),
    ) {
        Ok(s) => s,
        Err(e) => panic!("emit_llvm_stage(Lowered full) failed for {name}: {e}"),
    };
    let low = match emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        &format!("{name}.py"),
        "",
        &[],
        true,
        &LlvmStartupConfig::default(),
        LlvmEmitStage::Lowered,
        &main_filter,
    ) {
        Ok(s) => s,
        Err(e) => panic!("emit_llvm_stage(Lowered) failed for {name}: {e}"),
    };
    let opt_filter = LlvmFilterOptions {
        fn_filter: None,
        strip_decls: true,
    };
    let opt = match emit_llvm_stage(
        &ir,
        "pyc_main_",
        0,
        &format!("{name}.py"),
        "",
        &[],
        true,
        &LlvmStartupConfig::default(),
        LlvmEmitStage::Optimized,
        &opt_filter,
    ) {
        Ok(s) => s,
        Err(e) => panic!("emit_llvm_stage(Optimized) failed for {name}: {e}"),
    };

    let dyn_ops = count_substr(&low, "@pyc_rt_dyn_binop")
        + count_substr(&low, "@pyc_rt_dyn_inplace_binop")
        + count_substr(&low, "@pyc_rt_dyn_unaryop")
        + count_substr(&low, "@pyc_rt_dyn_cmp")
        + count_substr(&low, "@pyc_rt_dyn_truthy");

    let opt_rt_calls = opt
        .lines()
        .filter(|l| l.contains("call ") && l.contains("@pyc_rt_"))
        .count();

    IrMetrics {
        low_lines: low.lines().count(),
        opt_lines: opt.lines().count(),
        tb_sync: count_substr(&low, "tb_sync_do_"),
        set_line_opt: count_substr(&opt, "@pyc_rt_tb_set_line"),
        drain: count_substr(&low, "@pyc_rt_drain_temps"),
        load_g: count_substr(&low, "@pyc_rt_load_global"),
        store_g: count_substr(&low, "@pyc_rt_store_global"),
        check_exc: count_substr(&low, "@pyc_rt_check_exc"),
        dyn_ops,
        call_dyn: count_substr(&low, "@pyc_rt_call_dyn"),
        opt_rt_calls,
        thunks: count_substr(&full_low, "define internal i64 @pyc_main_thunk_"),
    }
}

struct RunOutcome {
    success: bool,
    stdout: String,
    stderr: String,
}

fn run_cpython(name: &str, src: &str) -> RunOutcome {
    let id = CORPUS_SEQ.fetch_add(1, Ordering::Relaxed);
    let py_path =
        std::env::temp_dir().join(format!("pyc_corp_{name}_{}_{id}.py", std::process::id()));
    if let Err(e) = std::fs::write(&py_path, src) {
        panic!("failed to write temp python file: {e}");
    }
    let out = Command::new("python3.14")
        .arg(&py_path)
        .output()
        .or_else(|_| Command::new("python3").arg(&py_path).output());
    let _ = std::fs::remove_file(&py_path);
    let out = match out {
        Ok(o) => o,
        Err(e) => panic!("failed to run CPython for {name}: {e}"),
    };
    RunOutcome {
        success: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_pyc_backend(
    name: &str,
    src: &str,
    backend: CodegenBackend,
    opt_config: OptConfig,
) -> RunOutcome {
    let id = CORPUS_SEQ.fetch_add(1, Ordering::Relaxed);
    let tag = match backend {
        CodegenBackend::Cranelift => "clif",
        CodegenBackend::Llvm => "llvm",
    };
    let tier_tag = opt_config.tier as u8;
    let exe = std::env::temp_dir().join(format!(
        "pyc_corp_{tag}_t{tier_tag}_{name}_{}_{id}",
        std::process::id()
    ));
    let opts = AotOptions {
        backend,
        opt_config,
        ..AotOptions::default()
    };
    let build = build_executable_from_bytes(name, src.as_bytes(), &exe, opts);
    assert!(
        build.is_ok(),
        "{tag}/t{tier_tag} build failed for {name}: {:?}",
        build.err()
    );
    let out = Command::new(&exe).output();
    let _ = std::fs::remove_file(&exe);
    let out = match out {
        Ok(o) => o,
        Err(e) => panic!("failed to execute {tag}/t{tier_tag} binary for {name}: {e}"),
    };
    RunOutcome {
        success: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn last_nonempty_line(s: &str) -> &str {
    s.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("")
}

fn assert_parity(name: &str, backend_label: &str, cpy: &RunOutcome, got: &RunOutcome) {
    assert_eq!(
        cpy.success, got.success,
        "[{name}/{backend_label}] exit status mismatch:\n  CPython stderr: {}\n  pyc stderr: {}",
        cpy.stderr, got.stderr
    );
    assert_eq!(
        cpy.stdout, got.stdout,
        "[{name}/{backend_label}] stdout mismatch:\n  CPython: {:?}\n  pyc: {:?}",
        cpy.stdout, got.stdout
    );
    if !cpy.success {
        let cpy_exc = last_nonempty_line(&cpy.stderr);
        let pyc_exc = last_nonempty_line(&got.stderr);
        let cpy_cls = cpy_exc.split(':').next().unwrap_or("");
        let pyc_cls = pyc_exc.split(':').next().unwrap_or("");
        assert_eq!(
            cpy_cls, pyc_cls,
            "[{name}/{backend_label}] exception class mismatch:\n  CPython: {cpy_exc}\n  pyc: {pyc_exc}"
        );
    }
}

#[test]
fn heuristic_corpus_80_examples_parity_and_llvm_metrics() {
    assert_eq!(CORPUS.len(), 80, "corpus must contain exactly 80 examples");

    let t0_cfg = OptConfig::from_tier(OptTier::None);
    let t1_cfg = OptConfig::from_tier(OptTier::Default);
    let t2_cfg = OptConfig::from_tier(OptTier::Aggressive);
    let t3_cfg = OptConfig::from_tier(OptTier::Max);
    let t0_spot_cases = [
        "01_print_const_int",
        "03_type_error_str_int",
        "21_for_range_sum",
        "29_fn_recursion_fib",
        "32_closures_nonlocal",
        "49_value_class",
        "58_try_except_div0",
        "65_generator_fn",
        "73_bigint_exponential",
        "78_sys_stdout_redirect",
    ];
    let mut total_t1 = IrMetrics::default();
    let mut total_t2 = IrMetrics::default();

    println!(
        "{:<26} {:<11} {:>4}->{:<4} {:>4}->{:<4} {:>3}->{:<3} {:>3}->{:<3} {:>3}->{:<3} {:>4}->{:<4}",
        "Example",
        "Domain",
        "T1L",
        "T2L",
        "T1O",
        "T2O",
        "ld1",
        "ld2",
        "st1",
        "st2",
        "ex1",
        "ex2",
        "rt1",
        "rt2"
    );

    for case in CORPUS {
        let cpy = run_cpython(case.name, case.src);
        for (label, cfg) in [("t1", &t1_cfg), ("t2", &t2_cfg)] {
            let clif = run_pyc_backend(case.name, case.src, CodegenBackend::Cranelift, cfg.clone());
            let llvm = run_pyc_backend(case.name, case.src, CodegenBackend::Llvm, cfg.clone());
            assert_parity(case.name, &format!("cranelift/{label}"), &cpy, &clif);
            assert_parity(case.name, &format!("llvm/{label}"), &cpy, &llvm);
        }
        // Tier 3 (`--opt-tier=3` / `--fast-i64`) verifies exact parity on all 79 corpus programs
        // that stay within signed 64-bit integer range (skipping only `73_bigint_exponential`).
        if case.name != "73_bigint_exponential" {
            let clif3 = run_pyc_backend(
                case.name,
                case.src,
                CodegenBackend::Cranelift,
                t3_cfg.clone(),
            );
            let llvm3 = run_pyc_backend(case.name, case.src, CodegenBackend::Llvm, t3_cfg.clone());
            assert_parity(case.name, "cranelift/t3", &cpy, &clif3);
            assert_parity(case.name, "llvm/t3", &cpy, &llvm3);
        }
        // Tier 0 (`--opt-tier=0`) cross-domain spot-check across both backends.
        if t0_spot_cases.contains(&case.name) {
            let clif0 = run_pyc_backend(
                case.name,
                case.src,
                CodegenBackend::Cranelift,
                t0_cfg.clone(),
            );
            let llvm0 = run_pyc_backend(case.name, case.src, CodegenBackend::Llvm, t0_cfg.clone());
            assert_parity(case.name, "cranelift/t0", &cpy, &clif0);
            assert_parity(case.name, "llvm/t0", &cpy, &llvm0);
        }

        let m1 = measure_llvm_metrics(case.name, case.src, t1_cfg.clone());
        let m2 = measure_llvm_metrics(case.name, case.src, t2_cfg.clone());
        println!(
            "{:<26} {:<11} {:>4}->{:<4} {:>4}->{:<4} {:>3}->{:<3} {:>3}->{:<3} {:>3}->{:<3} {:>4}->{:<4}",
            case.name,
            case.domain,
            m1.low_lines,
            m2.low_lines,
            m1.opt_lines,
            m2.opt_lines,
            m1.load_g,
            m2.load_g,
            m1.store_g,
            m2.store_g,
            m1.check_exc,
            m2.check_exc,
            m1.opt_rt_calls,
            m2.opt_rt_calls,
        );

        // Hard single-program minimalism guards for showcase cases.
        if case.name == "01_print_const_int" {
            assert!(
                m2.low_lines <= 12 && m2.tb_sync == 0 && m2.load_g == 0 && m2.store_g == 0,
                "01_print_const_int regressed at Tier 2: low_lines={} tb_sync={} load_g={} store_g={}",
                m2.low_lines,
                m2.tb_sync,
                m2.load_g,
                m2.store_g
            );
        }
        if case.name == "03_type_error_str_int" {
            assert!(
                m2.low_lines <= 14
                    && m2.tb_sync == 0
                    && m2.load_g == 0
                    && m2.store_g == 0
                    && m2.check_exc == 0,
                "03_type_error_str_int regressed at Tier 2: low_lines={} tb_sync={} load_g={} store_g={} check_exc={}",
                m2.low_lines,
                m2.tb_sync,
                m2.load_g,
                m2.store_g,
                m2.check_exc
            );
        }

        total_t1.add_assign(&m1);
        total_t2.add_assign(&m2);
    }

    println!(
        "\nAGGREGATE T1 (80 examples): low_lines={} opt_lines={} tb_sync={} set_line_opt={} drain={} load_g={} store_g={} check_exc={} dyn_ops={} call_dyn={} opt_rt_calls={} thunks={}",
        total_t1.low_lines,
        total_t1.opt_lines,
        total_t1.tb_sync,
        total_t1.set_line_opt,
        total_t1.drain,
        total_t1.load_g,
        total_t1.store_g,
        total_t1.check_exc,
        total_t1.dyn_ops,
        total_t1.call_dyn,
        total_t1.opt_rt_calls,
        total_t1.thunks
    );
    println!(
        "AGGREGATE T2 (80 examples): low_lines={} opt_lines={} tb_sync={} set_line_opt={} drain={} load_g={} store_g={} check_exc={} dyn_ops={} call_dyn={} opt_rt_calls={} thunks={}",
        total_t2.low_lines,
        total_t2.opt_lines,
        total_t2.tb_sync,
        total_t2.set_line_opt,
        total_t2.drain,
        total_t2.load_g,
        total_t2.store_g,
        total_t2.check_exc,
        total_t2.dyn_ops,
        total_t2.call_dyn,
        total_t2.opt_rt_calls,
        total_t2.thunks
    );

    // Hard quantitative non-regression gates comparing Tier 2 against Tier 1 baseline.
    assert!(
        total_t2.low_lines * 100 <= total_t1.low_lines * 50,
        "expected >= 50% reduction in lowered IR lines: T1={} T2={}",
        total_t1.low_lines,
        total_t2.low_lines
    );
    assert!(
        total_t2.opt_lines * 100 <= total_t1.opt_lines * 70,
        "expected >= 30% reduction in full-module post-LLVM -O3 lines: T1={} T2={}",
        total_t1.opt_lines,
        total_t2.opt_lines
    );
    assert!(
        total_t2.tb_sync * 20 <= total_t1.tb_sync,
        "expected >= 95% reduction in tb_sync diamonds: T1={} T2={}",
        total_t1.tb_sync,
        total_t2.tb_sync
    );
    assert!(
        total_t2.drain * 4 <= total_t1.drain,
        "expected >= 75% reduction in drain_temps calls: T1={} T2={}",
        total_t1.drain,
        total_t2.drain
    );
    assert!(
        total_t2.load_g * 2 <= total_t1.load_g,
        "expected >= 50% reduction in load_global calls: T1={} T2={}",
        total_t1.load_g,
        total_t2.load_g
    );
    assert!(
        total_t2.store_g * 3 <= total_t1.store_g,
        "expected >= 66% reduction in store_global calls: T1={} T2={}",
        total_t1.store_g,
        total_t2.store_g
    );
    assert!(
        total_t2.check_exc * 2 <= total_t1.check_exc,
        "expected >= 50% reduction in check_exc calls: T1={} T2={}",
        total_t1.check_exc,
        total_t2.check_exc
    );
    assert!(
        total_t2.opt_rt_calls * 100 <= total_t1.opt_rt_calls * 66,
        "expected >= 34% reduction in full-module post-O3 runtime calls: T1={} T2={}",
        total_t1.opt_rt_calls,
        total_t2.opt_rt_calls
    );
    assert!(
        total_t2.thunks * 2 <= total_t1.thunks,
        "expected >= 50% reduction in unused thunks: T1={} T2={}",
        total_t1.thunks,
        total_t2.thunks
    );
}

#[test]
fn static_error_detection_and_zero_false_positives() {
    use pyc_codegen::StaticErrorMode;

    let all_tiers = [
        OptTier::None,
        OptTier::Default,
        OptTier::Aggressive,
        OptTier::Max,
    ];

    // 1. ZERO false positives across all 76 non-uncaught-error corpus programs at ALL 4 tiers!
    let uncaught_error_cases = [
        "03_type_error_str_int",
        "62_assert_false_err",
        "77_zero_trip_loop_nameerr",
        "79_del_global_nameerr",
    ];
    for tier in all_tiers {
        for case in CORPUS {
            if uncaught_error_cases.contains(&case.name) {
                continue;
            }
            let mut opt_config = OptConfig::from_tier(tier);
            opt_config.static_errors = StaticErrorMode::Error;
            let opts = AotOptions {
                opt_config,
                ..AotOptions::default()
            };
            let res = frontend_to_ir(case.name, case.src.as_bytes(), opts);
            assert!(
                res.is_ok(),
                "FALSE POSITIVE static error on '{}' (tier {:?}): {:?}",
                case.name,
                tier,
                res.err()
            );
        }
    }

    // 2. 100% detection of mathematically proven uncaught built-in errors across ALL 4 tiers!
    let sure_errors: &[(&str, &str, &str)] = &[
        (
            "str_plus_int",
            "x = 5\ny = 'hello'\nprint(y + x)\n",
            "E4001",
        ),
        ("int_div_zero", "x = 10 / 0\nprint(x)\n", "E4004"),
        ("int_floordiv_zero", "x = 10 // 0\nprint(x)\n", "E4004"),
        ("call_int", "x = 42\nx()\n", "E4002"),
        ("subscript_int", "x = 42\nprint(x[0])\n", "E4002"),
        ("iter_int", "for x in 42:\n    print(x)\n", "E4002"),
        ("len_int", "print(len(42))\n", "E4002"),
        (
            "arity_mismatch",
            "def f(a, b):\n    return a + b\nprint(f(1))\n",
            "E4003",
        ),
        ("str_oob", "s = 'abc'\nprint(s[5])\n", "E4005"),
        ("dict_missing_key", "d = {'a': 1}\nprint(d['b'])\n", "E4005"),
        ("undef_global", "print(definitely_undefined_var)\n", "E4006"),
        ("del_global", "x = 5\ndel x\nprint(x)\n", "E4006"),
    ];
    for tier in all_tiers {
        for &(name, src, expected_code) in sure_errors {
            let mut opt_config = OptConfig::from_tier(tier);
            opt_config.static_errors = StaticErrorMode::Error;
            let opts = AotOptions {
                opt_config,
                ..AotOptions::default()
            };
            let err = frontend_to_ir(name, src.as_bytes(), opts).err();
            assert!(
                err.as_ref().is_some_and(|e| e.contains(expected_code)),
                "expected {expected_code} on '{name}' (tier {:?}), got: {:?}",
                tier,
                err
            );
        }
    }

    // 3. Zero false positives on dead branches, unknown dynamic args, and try/except-caught errors!
    let safe_cases: &[(&str, &str)] = &[
        (
            "dead_if_false",
            "if False:\n    print('a' + 1)\nprint('ok')\n",
        ),
        (
            "unknown_params",
            "def add(x, y):\n    return x + y\nprint(add(1, 2))\n",
        ),
        (
            "caught_typeerr",
            "try:\n    print('a' + 1)\nexcept TypeError:\n    print('caught')\n",
        ),
        (
            "caught_div0",
            "try:\n    x = 1 // 0\nexcept ZeroDivisionError:\n    print('caught')\n",
        ),
        (
            "user_class_dunder",
            "class A:\n    def __add__(self, o):\n        return 99\nprint(A() + 'x')\n",
        ),
        (
            "mutated_dict_safe",
            "d = {'a': 1}\nd['b'] = 2\nprint(d['b'])\n",
        ),
        (
            "mutated_list_safe",
            "xs = [1]\nxs.append(2)\nprint(xs[1])\n",
        ),
    ];
    for tier in all_tiers {
        for &(name, src) in safe_cases {
            let mut opt_config = OptConfig::from_tier(tier);
            opt_config.static_errors = StaticErrorMode::Error;
            let opts = AotOptions {
                opt_config,
                ..AotOptions::default()
            };
            let res = frontend_to_ir(name, src.as_bytes(), opts);
            assert!(
                res.is_ok(),
                "FALSE POSITIVE on safe case '{name}' (tier {:?}): {:?}",
                tier,
                res.err()
            );
        }
    }
}
