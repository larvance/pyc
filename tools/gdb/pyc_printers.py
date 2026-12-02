"""GDB pretty-printer and value decoder for pyc 64-bit NaN-boxed PyVal(u64).

Usage inside GDB:
    (gdb) source tools/gdb/pyc_printers.py
    (gdb) print my_pyval
    (gdb) pyc-val my_pyval

This module is also safely importable outside GDB (pure Python 3 stdlib) so
automated verification suites can validate bit-pattern decoding directly.
"""

import struct

# Exact constants from crates/pyc-rt/src/val.rs:
QNAN_MASK = 0xFFF8_0000_0000_0000
CANONICAL_NAN_BITS = 0x7FF8_0000_0000_0000
TAG_SHIFT = 48
TAG_MASK = 0x7
PAYLOAD_MASK = (1 << 48) - 1
SIGN_BIT_48 = 1 << 47
SIGN_EXT_48 = 1 << 48
SLOT_MASK = 0x00FF_FFFF

TAG_NONE = 0
TAG_BOOL = 1
TAG_INT = 2
TAG_OBJ = 3
TAG_SENTINEL = 4
TAG_FOREIGN = 5


def decode_pyval(bits: int) -> str:
    """Decodes a raw 64-bit NaN-boxed PyVal bit pattern into a human-readable string."""
    u = bits & 0xFFFF_FFFF_FFFF_FFFF
    if (u & QNAN_MASK) != QNAN_MASK:
        f = struct.unpack("<d", struct.pack("<Q", u))[0]
        if f != f:
            return "PyFloat(nan)"
        return f"PyFloat({f!r})"

    tag = (u >> TAG_SHIFT) & TAG_MASK
    payload = u & PAYLOAD_MASK

    if tag == TAG_NONE:
        return "PyNone"
    if tag == TAG_BOOL:
        return "PyBool(True)" if payload != 0 else "PyBool(False)"
    if tag == TAG_INT:
        val = payload - SIGN_EXT_48 if (payload & SIGN_BIT_48) else payload
        return f"PyInt({val})"
    if tag == TAG_OBJ:
        obj_id = payload & 0xFFFF_FFFF
        shard = (obj_id >> 24) & 0xFF
        slot = obj_id & SLOT_MASK
        return f"PyObj(shard={shard}, slot={slot}, id=0x{obj_id:08x})"
    if tag == TAG_SENTINEL:
        return "PySentinel(StopIteration)" if payload == 1 else f"PySentinel({payload})"
    if tag == TAG_FOREIGN:
        return f"PyForeign(0x{payload:x})"
    return f"PyVal(unknown_tag={tag}, raw=0x{u:016x})"


try:
    import gdb
    import gdb.printing

    def _extract_bits(val):
        try:
            return int(val["__0"])
        except Exception:
            try:
                return int(val["0"])
            except Exception:
                return int(val.cast(gdb.lookup_type("unsigned long long")))

    class PyValPrinter:
        """GDB pretty-printer for `pyc_rt::val::PyVal`."""

        def __init__(self, val):
            self.val = val

        def to_string(self):
            return decode_pyval(_extract_bits(self.val))

    class PycValCommand(gdb.Command):
        """Decode any integer/PyVal expression as a pyc NaN-boxed PyVal."""

        def __init__(self):
            super().__init__("pyc-val", gdb.COMMAND_DATA)

        def invoke(self, arg, from_tty):
            val = gdb.parse_and_eval(arg)
            gdb.write(decode_pyval(_extract_bits(val)) + "\n")

    def build_pretty_printer():
        pp = gdb.printing.RegexpCollectionPrettyPrinter("pyc")
        pp.add_printer("PyVal", r"^(pyc_rt::val::)?PyVal$", PyValPrinter)
        return pp

    gdb.printing.register_pretty_printer(gdb.current_objfile(), build_pretty_printer(), replace=True)
    PycValCommand()
except ImportError:
    # Imported outside GDB (e.g. direct unit verification).
    pass
