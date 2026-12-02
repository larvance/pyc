"""LLDB type summary provider for pyc 64-bit NaN-boxed PyVal(u64).

Usage inside LLDB:
    (lldb) command script import tools/lldb/pyc_formatters.py
    (lldb) frame variable my_pyval

This module is also safely importable outside LLDB (pure Python 3 stdlib) so
automated verification suites can validate bit-pattern decoding directly.
"""

import struct

# Exact constants from crates/pyc-rt/src/val.rs:
QNAN_MASK = 0xFFF8_0000_0000_0000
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


def pyval_summary(valobj, _internal_dict):
    """LLDB summary callback formatting `pyc_rt::val::PyVal`."""
    child = valobj.GetChildAtIndex(0)
    if child and child.IsValid():
        bits = child.GetValueAsUnsigned(0)
    else:
        bits = valobj.GetValueAsUnsigned(0)
    return decode_pyval(bits)


def __lldb_init_module(debugger, _internal_dict):
    debugger.HandleCommand(
        'type summary add -F pyc_formatters.pyval_summary -x "^(pyc_rt::val::)?PyVal$" --category pyc'
    )
    debugger.HandleCommand("type category enable pyc")
