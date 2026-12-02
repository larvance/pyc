//! Phase 19 Pure-Safe DWARF v4 Debug Info Emitter (`-g`).
//!
//! Translates Cranelift `MachSrcLoc` line-offset tables into standard ELF DWARF sections
//! (`.debug_info`, `.debug_abbrev`, `.debug_str`, `.debug_line`) attached directly to a
//! `cranelift_object::ObjectProduct`, enabling `readelf --debug-dump=decodedline`, `addr2line`,
//! `gdb`, and `lldb` to resolve native machine addresses back to Python source files and line numbers.

use std::path::Path;

use cranelift_module::FuncId as ClifFuncId;
use cranelift_object::ObjectProduct;
use gimli::write::{
    Address, AttributeValue, DwarfUnit, EndianVec, LineProgram, LineString, RelocateWriter,
    Relocation, RelocationTarget, Sections,
};
use gimli::{Encoding, Format, LineEncoding, RunTimeEndian, SectionId};
use object::write::{
    Relocation as ObjRelocation, SectionId as ObjSectionId, SymbolId as ObjSymbolId,
};
use object::{RelocationEncoding, RelocationFlags, RelocationKind, SectionKind};
use rustc_hash::FxHashMap;

/// Source-line mapping collected for a single Cranelift-compiled Python function.
#[derive(Clone, Debug)]
pub struct DebugFuncRecord {
    pub clif_id: ClifFuncId,
    pub name: String,
    pub decl_line: u32,
    pub code_size: u32,
    /// Sorted `(byte_offset_in_func, python_line_1_based)` entries.
    pub line_entries: Vec<(u32, u32)>,
}

#[derive(Clone)]
struct DwarfSectionWriter {
    writer: EndianVec<RunTimeEndian>,
    relocs: Vec<Relocation>,
}

impl DwarfSectionWriter {
    fn new(endian: RunTimeEndian) -> Self {
        Self {
            writer: EndianVec::new(endian),
            relocs: Vec::new(),
        }
    }
}

impl RelocateWriter for DwarfSectionWriter {
    type Writer = EndianVec<RunTimeEndian>;

    fn writer(&self) -> &Self::Writer {
        &self.writer
    }

    fn writer_mut(&mut self) -> &mut Self::Writer {
        &mut self.writer
    }

    fn relocate(&mut self, relocation: Relocation) {
        self.relocs.push(relocation);
    }
}

/// Appends DWARF v4 `.debug_info`, `.debug_abbrev`, `.debug_str`, and `.debug_line` sections
/// (with ELF relocations) to `product.object` for all compiled Python functions in `funcs`.
pub fn emit_dwarf_sections(
    product: &mut ObjectProduct,
    source_path: &str,
    funcs: &[DebugFuncRecord],
) -> Result<(), String> {
    if funcs.is_empty() {
        return Ok(());
    }

    let path = Path::new(source_path);
    let comp_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".to_owned());
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "<module>.py".to_owned());

    // DWARF v4 64-bit little-endian (matching x86_64/aarch64 Linux ELF).
    let encoding = Encoding {
        format: Format::Dwarf32,
        version: 4,
        address_size: 8,
    };
    let line_encoding = LineEncoding {
        minimum_instruction_length: 1,
        ..LineEncoding::default()
    };

    let mut dwarf = DwarfUnit::new(encoding);
    let comp_dir_ls = LineString::new(comp_dir.as_bytes(), encoding, &mut dwarf.line_strings);
    let file_name_ls = LineString::new(file_name.as_bytes(), encoding, &mut dwarf.line_strings);
    let mut line_program = LineProgram::new(
        encoding,
        line_encoding,
        comp_dir_ls,
        None,
        file_name_ls,
        None,
    );

    let dir_id = line_program.default_directory();
    let file_id = line_program.add_file(
        LineString::new(file_name.as_bytes(), encoding, &mut dwarf.line_strings),
        dir_id,
        None,
    );

    let root = dwarf.unit.root();
    {
        let root_entry = dwarf.unit.get_mut(root);
        let prod_id = dwarf.strings.add("pyc 0.1.0");
        let name_id = dwarf.strings.add(file_name.as_bytes());
        let dir_str_id = dwarf.strings.add(comp_dir.as_bytes());
        root_entry.set(gimli::DW_AT_producer, AttributeValue::StringRef(prod_id));
        root_entry.set(
            gimli::DW_AT_language,
            AttributeValue::Language(gimli::DW_LANG_Python),
        );
        root_entry.set(gimli::DW_AT_name, AttributeValue::StringRef(name_id));
        root_entry.set(gimli::DW_AT_comp_dir, AttributeValue::StringRef(dir_str_id));
        root_entry.set(gimli::DW_AT_stmt_list, AttributeValue::LineProgramRef);
    }

    // Build an explicit index table mapping gimli symbol indices -> `object::write::SymbolId`.
    let mut obj_symbols: Vec<ObjSymbolId> = Vec::with_capacity(funcs.len());

    for rec in funcs {
        if rec.code_size == 0 {
            continue;
        }
        let Some((obj_sym, _defined)) = product.functions[rec.clif_id] else {
            continue;
        };
        let sym_idx = obj_symbols.len();
        obj_symbols.push(obj_sym);

        let sub_id = dwarf.unit.add(root, gimli::DW_TAG_subprogram);
        let fn_name_id = dwarf.strings.add(rec.name.as_bytes());
        {
            let sub = dwarf.unit.get_mut(sub_id);
            sub.set(gimli::DW_AT_name, AttributeValue::StringRef(fn_name_id));
            sub.set(
                gimli::DW_AT_low_pc,
                AttributeValue::Address(Address::Symbol {
                    symbol: sym_idx,
                    addend: 0,
                }),
            );
            sub.set(
                gimli::DW_AT_high_pc,
                AttributeValue::Udata(u64::from(rec.code_size)),
            );
            sub.set(
                gimli::DW_AT_decl_file,
                AttributeValue::FileIndex(Some(file_id)),
            );
            sub.set(
                gimli::DW_AT_decl_line,
                AttributeValue::Udata(u64::from(rec.decl_line.max(1))),
            );
        }

        // Emit `.debug_line` sequence for this function.
        line_program.begin_sequence(Some(Address::Symbol {
            symbol: sym_idx,
            addend: 0,
        }));
        if rec.line_entries.is_empty() {
            line_program.row().file = file_id;
            line_program.row().address_offset = 0;
            line_program.row().line = u64::from(rec.decl_line.max(1));
            line_program.row().column = 1;
            line_program.row().is_statement = true;
            line_program.generate_row();
        } else {
            let mut last_off: Option<u32> = None;
            let mut last_line: u32 = 0;
            for &(off, line) in &rec.line_entries {
                if off >= rec.code_size || line == 0 {
                    continue;
                }
                if last_off == Some(off) || (last_off.is_some() && line == last_line) {
                    continue;
                }
                line_program.row().file = file_id;
                line_program.row().address_offset = u64::from(off);
                line_program.row().line = u64::from(line);
                line_program.row().column = 1;
                line_program.row().is_statement = true;
                line_program.generate_row();
                last_off = Some(off);
                last_line = line;
            }
            if last_off.is_none() {
                line_program.row().file = file_id;
                line_program.row().address_offset = 0;
                line_program.row().line = u64::from(rec.decl_line.max(1));
                line_program.row().column = 1;
                line_program.row().is_statement = true;
                line_program.generate_row();
            }
        }
        line_program.end_sequence(u64::from(rec.code_size));
    }

    dwarf.unit.line_program = line_program;

    let endian = if cfg!(target_endian = "little") {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };
    let mut sections = Sections::new(DwarfSectionWriter::new(endian));
    dwarf
        .write(&mut sections)
        .map_err(|e| format!("DWARF write error: {e}"))?;

    let format = product.object.format();
    if format == object::BinaryFormat::Coff {
        // Windows COFF uses CodeView (`.debug$S`/`.debug$T`), emitted by the LLVM backend when `-g` is set.
        return Ok(());
    }
    let is_macho = format == object::BinaryFormat::MachO;

    // First pass: register all non-empty DWARF sections and record their object section IDs.
    let mut sec_map: FxHashMap<SectionId, ObjSectionId> = FxHashMap::default();
    let _: Result<(), String> = sections.for_each_mut(|id, data| {
        let slice = data.writer.slice();
        if slice.is_empty() {
            return Ok(());
        }
        let (segment, sec_name) = if is_macho {
            let macho_name = id
                .name()
                .strip_prefix('.')
                .map(|rest| format!("__{rest}"))
                .unwrap_or_else(|| id.name().to_owned());
            (b"__DWARF".to_vec(), macho_name.into_bytes())
        } else {
            (Vec::new(), id.name().as_bytes().to_vec())
        };
        let obj_sec = product
            .object
            .add_section(segment, sec_name, SectionKind::Debug);
        product.object.append_section_data(obj_sec, slice, 1);
        sec_map.insert(id, obj_sec);
        Ok(())
    });

    // Second pass: apply relocations between DWARF sections and code symbols.
    sections.for_each_mut(|id, data| -> Result<(), String> {
        let Some(&obj_sec) = sec_map.get(&id) else {
            return Ok(());
        };
        for reloc in &data.relocs {
            let symbol = match reloc.target {
                RelocationTarget::Symbol(idx) => {
                    let Some(&sym) = obj_symbols.get(idx) else {
                        return Err(format!("DWARF relocation references unknown symbol {idx}"));
                    };
                    sym
                }
                RelocationTarget::Section(target_sec_id) => {
                    if is_macho {
                        // In Mach-O relocatable objects, DWARF intra-section offsets (`.debug_abbrev`,
                        // `.debug_str`, `.debug_line`) are encoded directly as section-relative values
                        // without ELF-style section-symbol relocations.
                        continue;
                    }
                    let Some(&target_obj_sec) = sec_map.get(&target_sec_id) else {
                        continue;
                    };
                    product.object.section_symbol(target_obj_sec)
                }
            };
            let flags = RelocationFlags::Generic {
                kind: RelocationKind::Absolute,
                encoding: RelocationEncoding::Generic,
                size: reloc.size * 8,
            };
            product
                .object
                .add_relocation(
                    obj_sec,
                    ObjRelocation {
                        offset: reloc.offset as u64,
                        symbol,
                        addend: reloc.addend,
                        flags,
                    },
                )
                .map_err(|e| format!("DWARF relocation error: {e}"))?;
        }
        Ok(())
    })?;

    Ok(())
}
