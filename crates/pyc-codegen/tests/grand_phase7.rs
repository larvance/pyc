#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pyc_codegen::{AotOptions, build_executable_from_bytes};
use pyc_source::PythonVersion;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn run_python314(src: &str) -> (i32, String) {
    let out = Command::new("/usr/bin/python3.14")
        .arg("-c")
        .arg(src)
        .output()
        .expect("run /usr/bin/python3.14");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    (code, stdout)
}

fn compile_and_run_pyc(name: &str, src: &str) -> (i32, String, String) {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let exe_path: PathBuf = std::env::temp_dir().join(format!(
        "pyc_grand_phase7_{}_{}_{name}",
        std::process::id(),
        id
    ));
    let opts = AotOptions {
        version: PythonVersion::Py314,
        optimize: true,
        emit_clif: false,
        ..AotOptions::default()
    };
    let report = build_executable_from_bytes(name, src.as_bytes(), &exe_path, opts)
        .unwrap_or_else(|e| panic!("AOT build failed for '{name}': {e}"));

    let out = Command::new(&report.exe_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run '{}': {e}", report.exe_path.display()));
    let _ = std::fs::remove_file(&report.exe_path);

    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (code, stdout, stderr)
}

fn assert_diff_matches(name: &str, src: &str) {
    let (py_code, py_out) = run_python314(src);
    let (pyc_code, pyc_out, pyc_err) = compile_and_run_pyc(name, src);
    assert_eq!(
        pyc_code, py_code,
        "[{name}] exit code mismatch (pyc={pyc_code}, py={py_code})\nstderr:\n{pyc_err}\nstdout:\n{pyc_out}"
    );
    assert_eq!(
        pyc_out, py_out,
        "[{name}] stdout mismatch vs /usr/bin/python3.14!\n--- pyc ---\n{pyc_out}\n--- python3.14 ---\n{py_out}"
    );
}

#[test]
fn phase7_c3_mro_and_cooperative_super() {
    let src = r#"
class O:
    def trace(self):
        return ["O"]

class A(O):
    def trace(self):
        return ["A"] + super().trace()

class B(O):
    def trace(self):
        return ["B"] + super().trace()

class C(A, B):
    def trace(self):
        return ["C"] + super().trace()

class D(B, O):
    pass

print("mro_C", [cls.__name__ for cls in C.__mro__])
print("trace_C", C().trace())
print("super_2arg", super(A, C()).trace())

# Cooperative @classmethod super()
class BaseCM:
    @classmethod
    def who(cls):
        return [f"BaseCM:{cls.__name__}"]

class MidCM(BaseCM):
    @classmethod
    def who(cls):
        return [f"MidCM:{cls.__name__}"] + super().who()

class SubCM(MidCM):
    pass

print("cm_super", SubCM.who())

# Inconsistent MRO must raise TypeError
class X:
    pass
class Y:
    pass
class XY(X, Y):
    pass
class YX(Y, X):
    pass

try:
    class Bad(XY, YX):
        pass
    print("bad_mro", "no_error")
except TypeError:
    print("bad_mro", "TypeError")
"#;
    assert_diff_matches("c3_mro_super", src);
}

#[test]
fn phase7_metaclasses_prepare_init_subclass_and_dynamic_type() {
    let src = r#"
# 1. Metaclass with __prepare__, __new__, __call__ (Singleton!)
class OrderedNS:
    def __init__(self):
        self._data = {}
        self.keys_order = []
    def __setitem__(self, k, v):
        if k not in self._data:
            self.keys_order.append(k)
        self._data[k] = v
    def __getitem__(self, k):
        return self._data[k]
    def __iter__(self):
        return iter(self._data)

class SingletonMeta(type):
    @classmethod
    def __prepare__(mcs, name, bases, **kw):
        return OrderedNS()

    def __new__(mcs, name, bases, ns, **kw):
        order = [k for k in ns.keys_order if not k.startswith("__")]
        d = {}
        for k in ns:
            d[k] = ns[k]
        d["_defined_order"] = order
        d["_meta_tag"] = kw.get("tag", "none")
        cls = super().__new__(mcs, name, bases, d)
        cls._instance = None
        return cls

    def __call__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__call__(*args, **kwargs)
        return cls._instance

class Config(metaclass=SingletonMeta, tag="prod"):
    host = "localhost"
    port = 8080
    def __init__(self, label):
        self.label = label

c1 = Config("first")
c2 = Config("second")
print("singleton_same", c1 is c2, c1.label)
print("order", Config._defined_order, Config._meta_tag)
print("type_is_meta", type(Config) is SingletonMeta, isinstance(Config, SingletonMeta))

# 2. PEP 487 __init_subclass__
registry = []
class Plugin:
    def __init_subclass__(cls, name="anon", **kwargs):
        registry.append((cls.__name__, name))

class AudioPlugin(Plugin, name="audio"):
    pass

class VideoPlugin(Plugin, name="video"):
    pass

print("registry", registry)

# 3. 3-arg dynamic type(name, bases, dict)
class BaseDyn:
    base_v = 10

DynCls = type("DynCls", (BaseDyn,), {"x": 32, "total": lambda self: self.base_v + self.x})
d = DynCls()
print("dyn_type", DynCls.__name__, d.total(), isinstance(d, BaseDyn))
"#;
    assert_diff_matches("metaclasses_and_type", src);
}

#[test]
fn phase7_descriptors_properties_slots_and_attr_hooks() {
    let src = r#"
# 1. @property with getter/setter/deleter + @classmethod + @staticmethod
class Temp:
    scale = "C"
    def __init__(self, c):
        self._c = c

    @property
    def celsius(self):
        return self._c

    @celsius.setter
    def celsius(self, v):
        self._c = v

    @celsius.deleter
    def celsius(self):
        self._c = -999

    @property
    def readonly(self):
        return self._c * 2

    @classmethod
    def unit(cls):
        return cls.scale

    @staticmethod
    def c_to_f(c):
        return c * 9 // 5 + 32

t = Temp(20)
print("prop", t.celsius, t.readonly, Temp.unit(), t.unit(), Temp.c_to_f(100), t.c_to_f(0))
t.celsius = 35
print("prop_set", t.celsius, t.readonly)
del t.celsius
print("prop_del", t.celsius)
try:
    t.readonly = 1
except AttributeError:
    print("readonly_err", "AttributeError")

# 2. Data Descriptor (with __set_name__) vs Non-Data Descriptor precedence
class Validated:
    def __set_name__(self, owner, name):
        self.public_name = name
        self.private_name = "_" + name
    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return getattr(obj, self.private_name)
    def __set__(self, obj, value):
        if value < 0:
            raise ValueError("negative")
        setattr(obj, self.private_name, value)

class NonData:
    def __get__(self, obj, objtype=None):
        return "from_nondata"

class Account:
    balance = Validated()
    tag = NonData()
    def __init__(self, bal):
        self.balance = bal

acc = Account(100)
print("data_desc", acc.balance, Account.balance.public_name)
print("nondata_before", acc.tag)
acc.tag = "from_instance"
print("nondata_after", acc.tag)
try:
    acc.balance = -5
except ValueError:
    print("validated_err", "ValueError")

# 3. __slots__ enforcement
class Point:
    __slots__ = ("x", "y")
    def __init__(self, x, y):
        self.x = x
        self.y = y

p = Point(3, 4)
print("slots_ok", p.x, p.y)
try:
    p.z = 5
except AttributeError:
    print("slots_err", "AttributeError")

# 4. __getattr__ fallback and __new__ returning custom instance
class DynamicBag:
    def __init__(self):
        self.known = 7
    def __getattr__(self, name):
        return "missing:" + name

bag = DynamicBag()
print("getattr_hook", bag.known, bag.other)
"#;
    assert_diff_matches("descriptors_slots", src);
}

#[test]
fn phase7_reflected_inplace_dunders_and_metadata() {
    let src = r#"
class Num:
    """Numeric wrapper docstring."""
    def __init__(self, v):
        self.v = v
    def __add__(self, other):
        if isinstance(other, Num):
            return Num(self.v + other.v)
        return NotImplemented
    def __radd__(self, other):
        if isinstance(other, int):
            return Num(other + self.v)
        return NotImplemented
    def __iadd__(self, other):
        self.v = self.v + (other.v if isinstance(other, Num) else other)
        return self
    def __lt__(self, other):
        if isinstance(other, Num):
            return self.v < other.v
        return NotImplemented
    def __gt__(self, other):
        if isinstance(other, int):
            return self.v > other
        return NotImplemented
    def __eq__(self, other):
        if isinstance(other, Num):
            return self.v == other.v
        return NotImplemented
    def __abs__(self):
        return abs(self.v)
    def __int__(self):
        return self.v
    def __hash__(self):
        return self.v * 31
    def __format__(self, spec):
        return f"Num[{self.v}:{spec}]"
    def __repr__(self):
        return f"Num({self.v})"

a = Num(10)
b = Num(25)
print("add_radd", a + b, 5 + a)
alias = a
a += 7
print("iadd_alias", a, alias, a is alias)
print("cmp_refl", Num(3) < Num(5), 2 < Num(5), Num(17) == a, Num(17) != b)
print("dunders", abs(Num(-9)), int(Num(42)), hash(Num(3)), format(Num(8), "hex"))

# In-place list += aliasing
xs = [1, 2]
ys = xs
xs += [3, 4]
print("list_iadd", ys, xs is ys)

# __reversed__
class Countdown:
    def __init__(self, n):
        self.n = n
    def __reversed__(self):
        res = []
        i = 1
        while i <= self.n:
            res.append(i)
            i += 1
        return iter(res)

print("reversed_custom", list(reversed(Countdown(4))))

# Introspection metadata (__name__, __qualname__, __doc__, __code__)
class Outer:
    """Outer doc."""
    class Inner:
        def method(self, x, y=1):
            """Method doc."""
            return x + y

print("meta_cls", Outer.__name__, Outer.__qualname__, Outer.__doc__, Outer.Inner.__qualname__)
fn = Outer.Inner.method
print("meta_fn", fn.__name__, fn.__qualname__, fn.__doc__, fn.__code__.co_name, fn.__code__.co_argcount, fn.__code__.co_varnames)
"#;
    assert_diff_matches("dunders_and_metadata", src);
}
