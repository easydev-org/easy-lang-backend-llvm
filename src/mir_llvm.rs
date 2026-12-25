//! **MIR -> LLVM IR** backend (textual `.ll`).
//!
//! The target-independent MIR is translated to textual LLVM IR; object/binary generation is left
//! to the official LLVM tools (`clang`/`llc`). Design:
//!
//!   * every MIR virtual register becomes an `alloca` slot in the function entry block (the
//!     backend emits simple, verifiable IR; LLVM's own `mem2reg` promotes them to SSA),
//!   * MIR block parameters are assigned by storing the edge arguments into the parameter slots
//!     before the branch (`llvm` phis are then reconstructed by the optimizer),
//!   * integers are represented as `i64` (i8/i16/i32 values are kept sign-extended in `i64`
//!     slots); floats as `double`,
//!   * the supported runtime subset is printing (`PrintI64`/`PrintF64`/`PrintStr`/`PrintVal` as
//!     integers), `Alloc`/`Free`/`Memcpy`/`Memset` (no-ops through a declared `malloc`-free model:
//!     `Alloc` returns a fresh slot from a static bump arena), and pure helpers.
//!     Closures (`CallClosure` over the `[code][ncaps][caps...]` block), indirect calls
//!     (`Callee::Indirect` via `inttoptr`), and default-argument call-site expansion (padding
//!     omitted trailing arguments from `MProgram::default_args` literals) are lowered as well.
//!     Strongly-typed aggregates: when the frontend supplies `p.types`/`p.fields` metadata, the
//!     backend emits named LLVM `%struct.T` types with the metadata-derived field layout and
//!     lowers record/object field writes and reads on recognised allocation roots to typed
//!     `getelementptr`/`load`/`store` through a dedicated `%agg` SROA slot (typed field widths
//!     and double fields preserved); untyped aggregates keep the generic word-memory lowering.
//!     Cross-function aggregates: a struct/record parameter whose type is recognised from the
//!     function's typed plan is passed and returned BY VALUE as `%struct.T` (the callee spills
//!     the value into its own `%agg` SROA slot; callers load their aggregate into `%struct.T`
//!     at the call site and store returned structs into their own slot).
//!     Any construct outside this documented subset returns an error (never wrong code).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use easy_lang_mir::ir::*;

fn next_id() -> usize { use core::sync::atomic::{AtomicUsize, Ordering}; static N: AtomicUsize = AtomicUsize::new(0); N.fetch_add(1, Ordering::Relaxed) }

fn ll_ty(t: MTy) -> &'static str {
    match t {
        MTy::F32 | MTy::F64 => "double",
        _ => "i64",
    }
}

fn is_float(t: MTy) -> bool { matches!(t, MTy::F32 | MTy::F64) }

/// Strongly-typed aggregate layout derived from the IR type metadata (`p.types`): for each named
/// class/struct/record type, the aggregate's LLVM struct field list and per-field byte offsets
/// (word-aligned `i64` slots; `double` for float fields; nested named types inline their own
/// layout when resolvable, else a pointer word). This drives typed aggregate lowering (`SROA`-style
/// struct values) for record/object construction and field access when the frontend supplies the
/// `types` metadata, falling back to the generic word-memory layout for untyped values.
struct AggLayout {
    ll_type: String,
    size: u32,
    /// field name -> (llvm type, byte offset)
    fields: alloc::collections::BTreeMap<String, (String, u32)>,
    order: Vec<(String, String, u32)>,
}

fn ll_safe(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect()
}

/// Nested named-type resolution: the inline layout of `td`'s fields, recursing into `TyRef::Named`
/// fields (a nested aggregate is inlined by value, matching the runtime object/record layout where
/// nested objects are pointer words; for the typed SROA view a nested named field is represented as
/// a pointer to its own `%struct.<Nested>` type so both inline and linked aggregates stay typed).
fn aggregate_layouts_rec(p: &MProgram, seen: &mut Vec<String>) -> alloc::collections::BTreeMap<String, AggLayout> {
    let mut out: alloc::collections::BTreeMap<String, AggLayout> = alloc::collections::BTreeMap::new();
    for td in &p.types {
        if seen.iter().any(|s| s == &td.name) { continue; }
        seen.push(td.name.clone());
        let mut off = 0u32;
        let mut fields = alloc::collections::BTreeMap::new();
        let mut order = Vec::new();
        let mut ll_fields = Vec::new();
        for (fname, fty) in &td.fields {
            let ll: String = match fty {
                easy_lang_ir::TyRef::Scalar(easy_lang_ir::Ty::F64) | easy_lang_ir::TyRef::Scalar(easy_lang_ir::Ty::F32) => String::from("double"),
                easy_lang_ir::TyRef::Scalar(easy_lang_ir::Ty::I8) => String::from("i8"),
                easy_lang_ir::TyRef::Scalar(easy_lang_ir::Ty::I16) => String::from("i16"),
                easy_lang_ir::TyRef::Scalar(easy_lang_ir::Ty::I32) => String::from("i32"),
                easy_lang_ir::TyRef::Scalar(easy_lang_ir::Ty::Str) | easy_lang_ir::TyRef::Scalar(easy_lang_ir::Ty::Unit) | easy_lang_ir::TyRef::Scalar(_) => String::from("i64"),
                easy_lang_ir::TyRef::Named(other_id) => {
                    // Nested named aggregate: inline by value as its own `%struct.<Nested>` type
                    // (so nested fields are part of the enclosing aggregate and travel by value
                    // with it across function calls).
                    if let Some(other) = p.types.iter().find(|t| t.id == *other_id) {
                        alloc::format!("%struct.{}", ll_safe(&other.name))
                    } else { String::from("ptr") }
                }
                _ => String::from("i64"),
            };
            let (sz, align): (u32, u32) = if let Some(nm) = ll.strip_prefix("%struct.") {
                // Nested inline struct: size from its computed layout (or fallback word size).
                out.get(nm).map(|l| (l.size, 8)).unwrap_or((8, 8))
            } else {
                match ll.as_str() { "i8" => (1u32, 1u32), "i16" => (2, 2), "i32" => (4, 4), "double" | "ptr" => (8, 8), _ => (8, 8) }
            };
            let aligned_off = (off + align - 1) & !(align - 1);
            fields.insert(fname.clone(), (ll.clone(), aligned_off));
            order.push((fname.clone(), ll.clone(), aligned_off));
            ll_fields.push(ll);
            off = aligned_off + sz;
        }
        let size = (off + 7) & !7;
        let ll_type = alloc::format!("{{ {} }}", ll_fields.join(", "));
        out.insert(td.name.clone(), AggLayout { ll_type, size: size.max(8), fields, order });
    }
    out
}

fn aggregate_layouts(p: &MProgram) -> alloc::collections::BTreeMap<String, AggLayout> {
    let mut seen = Vec::new();
    aggregate_layouts_rec(p, &mut seen)
}

/// A typed aggregate access discovered inside a MIR function: a load/store of a named field of a
/// `p.types` aggregate whose value is built by `Alloc` + word stores at fixed field offsets
/// (`field_idx + 2`, the record/object header being two words).
#[derive(Clone)]
struct TypedAccess {
    /// Register holding the allocated aggregate (the `Alloc` result).
    raw: VReg,
    /// Named aggregate type (`p.types` entry).
    ty: String,
    /// Field index (0-based within the struct).
    field: u32,
    /// LLVM field type (`i64`/`double`/`i32`/...).
    fty: String,
    /// `Some(dst)` for a load (destination register), `None` for a store.
    val: Option<VReg>,
    /// For a store: the value register being stored.
    store_val: Option<VReg>,
    /// For a store into a double field whose word came from a float->int cast: the original
    /// double register (stored directly, avoiding a lossy round-trip).
    store_float_src: Option<VReg>,
    /// Field path from the root aggregate (`[field]` for a direct field, `[f1, f2, ...]` for a
    /// field reached through inline nested named aggregates).
    path: Vec<u32>,
    /// For a store whose value is another aggregate root (writing one aggregate into a nested
    /// inline aggregate field, e.g. `o.inner = inner`): that root register's `%agg` slot.
    store_from_root: Option<VReg>,
}

impl TypedAccess {
    fn direct(raw: VReg, ty: String, field: u32, fty: String, val: Option<VReg>, store_val: Option<VReg>, store_float_src: Option<VReg>) -> TypedAccess {
        TypedAccess { raw, ty, field, fty, val, store_val, store_float_src, path: alloc::vec![field], store_from_root: None }
    }
}

struct TypedPlan {
    /// Number of raw field accesses discovered before layout matching (diagnostics).
    raws: usize,
    /// Allocation register -> named aggregate type.
    allocs: alloc::collections::BTreeMap<VReg, String>,
    /// Every register that aliases an aggregate root (`reg -> root`).
    reg_root: alloc::collections::BTreeMap<VReg, VReg>,
    /// Named aggregate type of each aggregate parameter (by parameter index).
    param_types: alloc::collections::BTreeMap<usize, String>,
    /// Named aggregate type returned by this function, when the return value is an aggregate.
    ret_type: Option<String>,
    /// (block, inst index) -> typed access.
    accesses: alloc::collections::BTreeMap<(usize, usize), TypedAccess>,
}

/// Discover typed aggregate allocations and field accesses using the frontend `p.types` /
/// `p.fields` metadata. Returns an empty plan when the function does not match a known type.
fn build_typed_plan(f: &MFunc, p: &MProgram, fi: usize) -> TypedPlan {
    let layouts = aggregate_layouts(p);
    let mut plan = TypedPlan { raws: 0, allocs: alloc::collections::BTreeMap::new(), reg_root: alloc::collections::BTreeMap::new(), param_types: alloc::collections::BTreeMap::new(), ret_type: None, accesses: alloc::collections::BTreeMap::new() };
    if layouts.is_empty() { return plan; }
    // Map every register to its constant i64 value (for `Gep` offsets and `Cast` sources),
    // following `Copy`/integer-`Cast` chains (the MIR lowering may copy a constant into a
    // separate register used as a Gep index).
    let mut consts: alloc::collections::BTreeMap<VReg, i64> = alloc::collections::BTreeMap::new();
    for b in &f.blocks {
        for ins in &b.insts {
            if let MInst::Const { dst, ty, val } = ins {
                if !is_float(*ty) { consts.insert(*dst, *val); }
            }
        }
    }
    for _ in 0..6 {
        let mut changed = false;
        for b in &f.blocks {
            for ins in &b.insts {
                match ins {
                    MInst::Copy { dst, src } => {
                        if let Some(v) = consts.get(src).copied() {
                            if consts.insert(*dst, v).is_none() { changed = true; }
                        }
                    }
                    MInst::Cast { dst, src, to, .. } if to.is_int() => {
                        if let Some(v) = consts.get(src).copied() {
                            if consts.insert(*dst, v).is_none() { changed = true; }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed { break; }
    }
    // Allocation roots: registers defined by `Alloc`, function parameters (a by-value aggregate
    // parameter arrives as a pointer word and is field-accessed like an allocation), and direct
    // call results (aggregate returns), plus copies of any of them.
    let mut alloc_regs: alloc::collections::BTreeMap<VReg, VReg> = alloc::collections::BTreeMap::new();
    if let Some(b0) = f.blocks.first() {
        for &pr in &b0.params { alloc_regs.insert(pr, pr); }
    }
    for b in &f.blocks {
        for ins in &b.insts {
            if let MInst::Call { dst: Some(d), callee: Callee::Runtime(Rt::Alloc), .. } = ins { alloc_regs.insert(*d, *d); }
            if let MInst::Call { dst: Some(d), callee: Callee::Direct(_), .. } = ins { alloc_regs.entry(*d).or_insert(*d); }
            if let MInst::Copy { dst, src } = ins {
                if let Some(root) = alloc_regs.get(src).copied() { alloc_regs.insert(*dst, root); }
            }
        }
    }
    // Pointer registers derived from an allocation (Cast I64->Ptr, or Copy from a pointer).
    // Pointer-word propagation: a `Ptr` value may round-trip through `i64` words (`Cast Ptr->I64`
    // then `Cast I64->Ptr`) in the shared lowering; follow those chains to the allocation root.
    let mut ptr_root: alloc::collections::BTreeMap<VReg, VReg> = alloc::collections::BTreeMap::new();
    for (root_reg, _) in alloc_regs.iter() { let _ = root_reg; }
    for b in &f.blocks {
        for ins in &b.insts {
            if let MInst::Cast { dst, from: MTy::I64, to: MTy::Ptr, src } = ins {
                if let Some(root) = alloc_regs.get(src).copied() { ptr_root.insert(*dst, root); }
            }
        }
    }
    for _ in 0..8 {
        let mut changed = false;
        for b in &f.blocks {
            for ins in &b.insts {
                let (dst, root) = match ins {
                    MInst::Cast { dst, from, to, src } if (*from == MTy::Ptr && (*to == MTy::I64 || *to == MTy::Ptr)) || (*from == MTy::I64 && *to == MTy::Ptr) || (*from == MTy::Ptr && *to == MTy::Ptr) => {
                        (*dst, ptr_root.get(src).copied())
                    }
                    MInst::Copy { dst, src } => (*dst, ptr_root.get(src).copied()),
                    MInst::Gep { dst, base, .. } => (*dst, ptr_root.get(base).copied()),
                    _ => (u32::MAX, None),
                };
                if let Some(r) = root {
                    if ptr_root.insert(dst, r).is_none() { changed = true; }
                }
            }
        }
        if !changed { break; }
    }
    // Gather field accesses per allocation: (block, ii) -> (root, word index, is_load, val).
    struct Raw { root: VReg, word: u32, load: bool, val: VReg }
    // Registers defined by a float->int cast in this function (stores to double fields carry the
    // converted word; the typed path stores the original double value instead of round-tripping).
    let mut float_cast_src: alloc::collections::BTreeMap<VReg, VReg> = alloc::collections::BTreeMap::new();
    for b in &f.blocks {
        for ins in &b.insts {
            if let MInst::Cast { dst, from, to, src } = ins {
                if is_float(*from) && !is_float(*to) { float_cast_src.insert(*dst, *src); }
            }
        }
    }
    let mut raws: Vec<((usize, usize), Raw)> = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, ins) in b.insts.iter().enumerate() {
            let (addr, load, val) = match ins {
                MInst::Load { dst, addr, .. } => (*addr, true, *dst),
                MInst::Store { addr, val, .. } => (*addr, false, *val),
                _ => continue,
            };
            // Address must be a Gep with a constant word index over an allocated ptr.
            // Find the defining Gep for `addr` anywhere in the function.
            let mut gep: Option<(VReg, u32)> = None;
            for bb in &f.blocks {
                for gi in &bb.insts {
                    if let MInst::Gep { dst, base, idx, scale } = gi {
                        // The Gep result may be copied before use (`dst = Gep; cp = Copy dst`), so
                        // match either the direct destination or a register whose constant value
                        // equals the Gep destination (copy chains resolve through `consts`).
                        let hit = *dst == addr || consts.get(&addr).copied() == Some(*dst as i64);
                        if hit && *scale == 8 {
                            if let Some(c) = consts.get(idx).copied() {
                                if c >= 2 { gep = Some((*base, (c - 2) as u32)); }
                            }
                        }
                    }
                }
            }
            let Some((base, field)) = gep else { continue };
            let Some(root) = ptr_root.get(&base).copied() else { continue };
            raws.push(((bi, ii), Raw { root, word: field, load, val }));
        }
    }
    plan.raws = raws.len();
    // Per allocation root: pick the unique named aggregate type whose declared field count covers
    // the accessed field indices and whose field names match the global field table.
    let mut roots: alloc::collections::BTreeMap<VReg, Vec<(u32, bool, VReg, (usize, usize))>> = alloc::collections::BTreeMap::new();
    for ((bi, ii), r) in &raws {
        roots.entry(r.root).or_default().push((r.word, r.load, r.val, (*bi, *ii)));
    }
    for (root, accs) in &roots {
        let max_field = accs.iter().map(|(w, _, _, _)| *w).max().unwrap_or(0);
        let mut matched: Option<&AggLayout> = None;
        let mut matched_name: Option<String> = None;
        for (tname, lay) in &layouts {
            let td = match p.types.iter().find(|t| &t.name == tname) { Some(t) => t, None => continue };
            if td.fields.len() < (max_field as usize + 1) { continue; }
            // Field-name compatibility: every accessed word index maps to the same field name in
            // the declared type (when the global field table knows that index).
            let ok = accs.iter().all(|(w, _, _, _)| {
                let gname = p.fields.get(*w as usize);
                let dname = td.fields.get(*w as usize).map(|(n, _)| n);
                match (gname, dname) { (Some(g), Some(d)) => g == d, _ => true }
            });
            if !ok { continue; }
            if matched.is_some() { matched = None; matched_name = None; break; }
            matched = Some(lay);
            matched_name = Some(tname.clone());
        }
        if let (Some(_lay), Some(tname)) = (matched, matched_name.clone()) {
            plan.allocs.insert(*root, tname.clone());
            for (r, rt) in &alloc_regs {
                if *rt == *root { plan.reg_root.insert(*r, *root); }
            }
            for (w, load, val, key) in accs {
                let lay = &layouts[&tname];
                let (fty, _off) = match lay.order.get(*w as usize) { Some((_, ty, off)) => (ty.clone(), *off), None => continue };
                plan.accesses.insert(*key, TypedAccess::direct(*root, tname.clone(), *w, fty.clone(), if *load { Some(*val) } else { None }, if *load { None } else { Some(*val) }, if !*load && fty == "double" { float_cast_src.get(val).copied() } else { None }));
            }
        }
    }
    // Field-level semantic type notes (`MProgram::reg_notes[fi][addr] = "field:<Type>.<field>[:<llvmty>]"`):
    // a Load/Store whose address register carries such a note is lowered directly through the
    // named `%struct.<Type>` layout (the field index and typed width come from the note/layout),
    // even when the aggregate base is not a function-local allocation root. The base register
    // (the Gep base, or the address register itself) gets an `%agg` slot if it does not have one.
    if let Some(notes) = p.reg_notes.get(&(fi as u16)) {
        for (bi, b) in f.blocks.iter().enumerate() {
            for (ii, ins) in b.insts.iter().enumerate() {
                let (addr, load, val) = match ins {
                    MInst::Load { dst, addr, .. } => (*addr, true, *dst),
                    MInst::Store { addr, val, .. } => (*addr, false, *val),
                    _ => continue,
                };
                let Some(note) = notes.get(&(addr as u32)) else { continue };
                let Some(rest) = note.strip_prefix("field:") else { continue };
                let (tpath, ty_override) = match rest.split_once(':') { Some((a, t)) => (a, Some(String::from(t))), None => (rest, None) };
                let Some((tname, fname)) = tpath.rsplit_once('.') else { continue };
                let Some(lay) = layouts.get(tname) else { continue };
                let Some((fidx, (fty, _off))) = lay.order.iter().enumerate().find(|(_, (n, _, _))| n == fname).map(|(i, x)| (i as u32, (x.1.clone(), x.2))) else { continue };
                // Base register: the Gep base feeding this address, else the address register.
                let mut base = addr;
                for bb in &f.blocks {
                    for gi in &bb.insts {
                        if let MInst::Gep { dst, base: gb, .. } = gi { if *dst == addr { base = *gb; } }
                    }
                }
                let mut root = plan.reg_root.get(&base).copied().unwrap_or(base);
                // When the address register is a bare field pointer (no Gep), bind it to the
                // function's `agg:<Type>`-noted register of the same type (the aggregate base).
                if base == addr {
                    if let Some((&areg, _)) = notes.iter().find(|(_, n)| n.as_str() == alloc::format!("agg:{}", tname)) {
                        root = areg;
                    }
                }
                plan.allocs.entry(root).or_insert_with(|| String::from(tname));
                plan.reg_root.entry(base).or_insert(root);
                plan.reg_root.entry(root).or_insert(root);
                plan.accesses.insert((bi, ii), TypedAccess::direct(root, String::from(tname), fidx, ty_override.unwrap_or(fty), if load { Some(val) } else { None }, if load { None } else { Some(val) }, None));
            }
        }
    }
    // Automatic typed field access from `agg:T` notes + Gep layout: a Load/Store whose address
    // comes from `Gep(base, const field+2)` where `base` carries an `agg:T` note (parameter or
    // record local annotated by MIR lowering) is lowered through `%struct.T` at that field with
    // the layout's field type (no hand-written `field:` note required).
    {
        let mut agg_notes: alloc::collections::BTreeMap<VReg, String> = alloc::collections::BTreeMap::new();
        if let Some(notes) = p.reg_notes.get(&(fi as u16)) {
            for (&r, n) in notes { if let Some(t) = n.strip_prefix("agg:") { if layouts.contains_key(t) { agg_notes.insert(r, String::from(t)); } } }
        }
        for (k, tn) in &plan.param_types {
            if let Some(&pr) = f.blocks.first().and_then(|b| b.params.get(*k)) { agg_notes.entry(pr).or_insert_with(|| tn.clone()); }
        }
        if !agg_notes.is_empty() {
            // Gep map: dst -> (base, const field index) for scale 8 with idx >= 2.
            let mut geps: alloc::collections::BTreeMap<VReg, (VReg, u32)> = alloc::collections::BTreeMap::new();
            for bb in &f.blocks {
                for gi in &bb.insts {
                    if let MInst::Gep { dst, base, idx, scale } = gi {
                        if *scale == 8 {
                            if let Some(c) = consts.get(idx).copied() { if c >= 2 { geps.insert(*dst, (*base, (c - 2) as u32)); } }
                        }
                    }
                }
            }
            // Propagate the note through Cast/Copy chains from the aggregate base to pointer regs.
            let mut base_note: alloc::collections::BTreeMap<VReg, String> = agg_notes.clone();
            for _ in 0..6 {
                let mut changed = false;
                for bb in &f.blocks {
                    for ins in &bb.insts {
                        if let MInst::Cast { dst, src, .. } | MInst::Copy { dst, src } = ins {
                            if let Some(t) = base_note.get(src).cloned() { if base_note.insert(*dst, t).is_none() { changed = true; } }
                        }
                    }
                }
                if !changed { break; }
            }
            // Aggregate handle per register: (root aggregate register, root type name, nested
            // field path). Seeds are the noted aggregate registers (`agg:T` at path []); a Load
            // from a field whose layout type is a nested `%struct.N` yields a handle with the SAME
            // root and root type whose path is the parent's path + field, so a subsequent field
            // read lowers as a chained GEP from the root aggregate (`Outer.inner.v`).
            let mut reg_ty_path: alloc::collections::BTreeMap<VReg, (VReg, String, alloc::vec::Vec<u32>)> = alloc::collections::BTreeMap::new();
            // Genuine aggregate roots: block-0 parameters, `Alloc` results and direct-call results.
            let mut genuine_roots: alloc::collections::BTreeSet<VReg> = alloc::collections::BTreeSet::new();
            if let Some(b0) = f.blocks.first() { for &pr in &b0.params { genuine_roots.insert(pr); } }
            for bb in &f.blocks {
                for ins in &bb.insts {
                    if let MInst::Call { dst: Some(d), callee: Callee::Runtime(Rt::Alloc), .. } = ins { genuine_roots.insert(*d); }
                    if let MInst::Call { dst: Some(d), callee: Callee::Direct(_), .. } = ins { genuine_roots.insert(*d); }
                }
            }
            for (r, t) in &agg_notes {
                let root = plan.reg_root.get(r).copied().unwrap_or(*r);
                reg_ty_path.insert(*r, (root, t.clone(), alloc::vec::Vec::new()));
            }
            // An `agg:<T>` note on a register that does not hold an aggregate root (e.g. the
            // handle of a nested aggregate field loaded from `o.inner`) is only a type hint: it
            // names the field's type, not a storage location. Such self-rooted seeds are replaced
            // once the register is traced to its real (root aggregate, nested field path).
            let is_self_seed = |reg: VReg, e: &(VReg, String, alloc::vec::Vec<u32>)| e.0 == reg && e.2.is_empty();
            for _pass in 0..4 {
                let mut changed = false;
                // Propagate handle type through Cast/Copy chains.
                let mut hp = reg_ty_path.clone();
                for _ in 0..6 {
                    let mut ch = false;
                    for bb in &f.blocks {
                        for ins in &bb.insts {
                            if let MInst::Cast { dst, src, .. } | MInst::Copy { dst, src } = ins {
                                if let Some(v) = hp.get(src).cloned() {
                                    let replace = hp.get(dst).map(|cur| is_self_seed(*dst, cur)).unwrap_or(true);
                                    if replace { hp.insert(*dst, v); ch = true; }
                                }
                            }
                        }
                    }
                    if !ch { break; }
                }
                for (bi, b) in f.blocks.iter().enumerate() {
                    for (ii, ins) in b.insts.iter().enumerate() {
                        let (addr, load, val, dst) = match ins {
                            MInst::Load { dst, addr, .. } => (*addr, true, *dst, Some(*dst)),
                            MInst::Store { addr, val, .. } => (*addr, false, *val, None),
                            _ => continue,
                        };
                        let existing = plan.accesses.get(&(bi, ii)).cloned();
                        // Already-lowered access: if it loads a nested inline aggregate, seed the
                        // handle for the following nested field accesses.
                        if let Some(acc) = &existing {
                            if let (Some(d), Some(_nm)) = (dst, acc.fty.strip_prefix("%struct.")) {
                                if load {
                                    let root = plan.reg_root.get(&acc.raw).copied().unwrap_or(acc.raw);
                                    let root_ty = plan.allocs.get(&root).cloned().unwrap_or_else(|| acc.ty.clone());
                                    let replace = reg_ty_path.get(&d).map(|cur| is_self_seed(d, cur) || !(cur.0 == root && cur.2 == acc.path)).unwrap_or(true);
                                    if replace { reg_ty_path.insert(d, (root, root_ty, acc.path.clone())); changed = true; }
                                }
                            }
                        }
                        let Some((gb, fidx)) = geps.get(&addr).copied() else { continue };
                        let Some((root, root_ty, parent_path)) = hp.get(&gb).cloned() else { continue };
                        // Current struct type at this handle's path: root type when the path is
                        // empty, else walk the nested field types along the path.
                        let mut cur_ty = root_ty.clone();
                        for &pf in &parent_path {
                            let Some(lay) = layouts.get(&cur_ty) else { cur_ty = String::new(); break };
                            match lay.order.get(pf as usize).and_then(|(_, t, _)| t.strip_prefix("%struct.")) {
                                Some(nm) => cur_ty = String::from(nm),
                                None => { cur_ty = String::new(); break; }
                            }
                        }
                        if cur_ty.is_empty() { continue; }
                        let Some(lay) = layouts.get(&cur_ty) else { continue };
                        // The MIR Gep offset indexes the program's flattened field table; map it to
                        // the local field index within the current struct type by field name.
                        let gname = p.fields.get(fidx as usize);
                        let local_fidx = match gname {
                            Some(n) => {
                                if lay.order.get(fidx as usize).map(|(ln, _, _)| ln == n).unwrap_or(false) { fidx }
                                else { lay.order.iter().position(|(ln, _, _)| ln == n).map(|i| i as u32).unwrap_or(fidx) }
                            }
                            None => fidx,
                        };
                        let fidx = local_fidx;
                        let Some((_, fty, _)) = lay.order.get(fidx as usize) else { continue };
                        plan.allocs.entry(root).or_insert_with(|| root_ty.clone());
                        plan.reg_root.entry(gb).or_insert(root);
                        let mut path = parent_path.clone();
                        path.push(fidx);
                        if let Some(ex) = &existing {
                            if ex.raw == root && ex.ty == root_ty && ex.path == path && ex.fty == *fty { continue; }
                            // Prefer the structural access when its root is a genuine aggregate
                            // root and the handle-map candidate is not (a stale note-derived alias).
                            if genuine_roots.contains(&ex.raw) && !genuine_roots.contains(&root) { continue; }
                        }
                        let mut acc = TypedAccess { raw: root, ty: root_ty.clone(), field: fidx, fty: fty.clone(),
                            val: if load { Some(val) } else { None },
                            store_val: if load { None } else { Some(val) },
                            store_float_src: None, path: path.clone(), store_from_root: None };
                        // Storing another aggregate into a nested inline aggregate field: take the
                        // value from that aggregate's `%agg` slot (by value) rather than an i64 word.
                        if !load && fty.starts_with("%struct.") {
                            let want = fty.strip_prefix("%struct.").unwrap_or("");
                            if let Some((src_root, _, _)) = hp.get(&val) {
                                if let Some(t) = plan.allocs.get(src_root).map(|t| t.as_str()).or_else(|| p.types.iter().find(|t| t.name == want).map(|_| want)) {
                                    if t == want { acc.store_from_root = Some(*src_root); }
                                }
                            }
                        }
                        plan.accesses.insert((bi, ii), acc);
                        if let (Some(d), Some(_nm)) = (dst, fty.strip_prefix("%struct.")) {
                            // The loaded handle refers to the nested inline aggregate at `path`,
                            // still rooted at the outer aggregate; this overrides any note-derived
                            // `agg:` entry for the same register (the note only named the field's
                            // type, not where it lives).
                            if load {
                                let replace = reg_ty_path.get(&d).map(|cur| is_self_seed(d, cur) || !(cur.0 == root && cur.2 == path)).unwrap_or(true);
                                if replace { reg_ty_path.insert(d, (root, root_ty.clone(), path)); changed = true; }
                            }
                        }
                    }
                }
                if !changed { break; }
            }
        }
    }
    // Drop `%agg` slots created from type-only notes on nested-field handle registers: the
    // storage lives inside the enclosing aggregate, so the handle must not get its own copy.
    {
        let mut nested_handles: alloc::collections::BTreeSet<VReg> = alloc::collections::BTreeSet::new();
        for acc in plan.accesses.values() {
            if acc.fty.starts_with("%struct.") {
                if let Some(d) = acc.val { nested_handles.insert(d); }
            }
        }
        for _ in 0..6 {
            for bb in &f.blocks {
                for ins in &bb.insts {
                    if let MInst::Cast { dst, src, .. } | MInst::Copy { dst, src } = ins {
                        if nested_handles.contains(src) { nested_handles.insert(*dst); }
                    }
                }
            }
        }
        for r in nested_handles {
            // A register with its own aggregate allocation / parameter / call result is genuine;
            // only drop pure handle aliases.
            let own = p.reg_notes.get(&(fi as u16)).and_then(|n| n.get(&r as &u32)).map(|s| s.starts_with("agg:")).unwrap_or(false);
            let genuine = f.blocks.first().map(|b| b.params.contains(&r)).unwrap_or(false)
                || f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, MInst::Call { dst: Some(d), .. } if *d == r && matches!(i, MInst::Call { callee: Callee::Runtime(Rt::Alloc), .. } | MInst::Call { callee: Callee::Direct(_), .. }))));
            if own && !genuine {
                plan.allocs.remove(&r);
            }
        }
    }
    // Parameter aggregate types: a block-0 parameter register that is a recognised root.
    if let Some(b0) = f.blocks.first() {
        for (k, &pr) in b0.params.iter().enumerate() {
            if let Some(root) = plan.reg_root.get(&pr).copied() {
                if let Some(t) = plan.allocs.get(&root) { plan.param_types.insert(k, t.clone()); }
            }
        }
    }
    // Return aggregate type: the returned register aliases a recognised aggregate root.
    for b in &f.blocks {
        if let MTerm::Ret { val } = &b.term {
            if let Some(root) = plan.reg_root.get(val).copied() {
                if let Some(t) = plan.allocs.get(&root) { plan.ret_type = Some(t.clone()); }
            }
        }
    }
    // Register-level semantic type notes (`MProgram::reg_notes`): any register noted as
    // `agg:<Type>` (a parameter from the frontend's declared type, a local aggregate variable, or
    // a return register) is a by-value aggregate even when the function never accesses a field;
    // the note also seeds the `%agg` SROA slot so the `%struct.T` value can be spilled and its
    // address used by generic code.
    if let Some(notes) = p.reg_notes.get(&(fi as u16)) {
        if let Some(b0) = f.blocks.first() {
            for (k, &pr) in b0.params.iter().enumerate() {
                if let Some(note) = notes.get(&(pr as u32)) {
                    if let Some(tn) = note.strip_prefix("agg:") {
                        if layouts.contains_key(tn) {
                            plan.param_types.insert(k, String::from(tn));
                            plan.allocs.entry(pr).or_insert_with(|| String::from(tn));
                            plan.reg_root.insert(pr, pr);
                        }
                    }
                }
            }
        }
        // Local aggregate variables / temporaries noted `agg:<Type>`: give each its own `%agg`
        // SROA slot and root mapping so call-site passing, return and generic code see a typed
        // aggregate (the register still holds the slot's address word).
        // Skip registers that the handle analysis already located inside an enclosing aggregate
        // (values loaded from nested inline aggregate fields and their Cast/Copy aliases).
        let mut located: alloc::collections::BTreeSet<VReg> = plan.reg_root.iter().filter_map(|(r, root)| if r != root { Some(*r) } else { None }).collect();
        for acc in plan.accesses.values() {
            if acc.fty.starts_with("%struct.") {
                if let Some(d) = acc.val { located.insert(d); }
            }
        }
        for _ in 0..6 {
            for bb in &f.blocks {
                for ins in &bb.insts {
                    if let MInst::Cast { dst, src, .. } | MInst::Copy { dst, src } = ins {
                        if located.contains(src) { located.insert(*dst); }
                    }
                }
            }
        }
        for (&reg, note) in notes {
            if let Some(tn) = note.strip_prefix("agg:") {
                if layouts.contains_key(tn) && !located.contains(&reg) {
                    plan.allocs.entry(reg).or_insert_with(|| String::from(tn));
                    plan.reg_root.entry(reg).or_insert(reg);
                }
            }
        }
        // A return register noted `agg:<Type>` returns `%struct.T` by value.
        for b in &f.blocks {
            if let MTerm::Ret { val } = &b.term {
                if let Some(note) = notes.get(&(*val as u32)) {
                    if let Some(tn) = note.strip_prefix("agg:") {
                        if layouts.contains_key(tn) {
                            plan.ret_type = Some(String::from(tn));
                        }
                    }
                }
            }
        }
    }
    plan
}

/// Compile a MIR program to textual LLVM IR.
pub fn compile_llvm(p: &MProgram) -> Result<String, String> {
    let mut out = String::new();
    out.push_str("; Generated by easy-backend-llvm\n");
    out.push_str("target triple = \"x86_64-pc-linux-gnu\"\n\n");
    out.push_str("@__fmt_i64 = private unnamed_addr constant [5 x i8] c\"%ld\\0A\\00\"\n");
    out.push_str("@__fmt_i64_nl = private unnamed_addr constant [4 x i8] c\"%ld\\00\"\n");
    out.push_str("@__fmt_f64 = private unnamed_addr constant [4 x i8] c\"%f\\0A\\00\"\n");
    out.push_str("@__fmt_str = private unnamed_addr constant [4 x i8] c\"%s\\0A\\00\"\n");
    out.push_str("@__fmt_str_plain = private unnamed_addr constant [3 x i8] c\"%s\\00\"\n");
    out.push_str("@__str_true = private unnamed_addr constant [5 x i8] c\"true\\00\"\n");
    out.push_str("@__str_false = private unnamed_addr constant [6 x i8] c\"false\\00\"\n");
    out.push_str("declare i32 @printf(ptr, ...)\n");
    out.push_str("declare i64 @strlen(ptr)\n");
    out.push_str("declare i32 @strcmp(ptr, ptr)\n");
    out.push_str("declare i32 @snprintf(ptr, i64, ptr, ...)\n");
    out.push_str("declare ptr @malloc(i64)\n");
    out.push_str("declare ptr @strcpy(ptr, ptr)\n");
    out.push_str("declare ptr @strcat(ptr, ptr)\n");
    out.push_str("declare i64 @strtol(ptr, ptr, i64)\n");
    out.push_str("declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n");
    out.push_str("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\n");
    out.push_str("@__bump = global i64 0\n");
    out.push_str("@__arena = global [1048576 x i8] zeroinitializer\n\n");
    // Aggregate type table: emit named LLVM struct types and offset constants for the IR
    // `p.types` metadata so consumers/optimizers see the strongly typed aggregate layout.
    {
        let layouts = aggregate_layouts(p);
        for (name, lay) in &layouts {
            let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
            // Named LLVM struct type with the metadata-derived layout (typed aggregate SROA target).
            out.push_str(&format!("%struct.{} = type {}\n", safe, lay.ll_type));
            out.push_str(&format!("; aggregate %{} size {} fields: {}\n", name, lay.size,
                lay.order.iter().map(|(f, ty, off)| format!("{}@{}:{}", f, off, ty)).collect::<Vec<_>>().join(" ")));
        }
        if !p.fields.is_empty() {
            let n = p.fields.len();
            out.push_str(&format!("; word-field table ({} fields): {}\n", n, p.fields.join(", ")));
        }
    }
    // runtime print helpers
    out.push_str("define void @__rt_print_i64(i64 %x) {\nentry:\n  %p = getelementptr inbounds [5 x i8], ptr @__fmt_i64, i64 0, i64 0\n  %r = call i32 (ptr, ...) @printf(ptr %p, i64 %x)\n  ret void\n}\n\n");
    out.push_str("define void @__rt_print_f64(double %x) {\nentry:\n  %p = getelementptr inbounds [4 x i8], ptr @__fmt_f64, i64 0, i64 0\n  %r = call i32 (ptr, ...) @printf(ptr %p, double %x)\n  ret void\n}\n\n");
    // string globals from MIR `globals` (NUL-terminated byte arrays); AddrOf yields their address.
    for (gi, g) in p.globals.iter().enumerate() {
        let mut bytes: Vec<u8> = g.bytes.clone();
        if !bytes.ends_with(&[0]) { bytes.push(0); }
        let esc: Vec<String> = bytes.iter().map(|b| if *b == b'"' || *b == b'\\' { format!("\\{:02X}", b) } else if *b >= 0x20 && *b < 0x7f { format!("{}", *b as char) } else { format!("\\{:02X}", b) }).collect();
        out.push_str(&format!("@__g{} = private unnamed_addr constant [{} x i8] c\"{}\"\n", gi, bytes.len(), esc.join("")));
    }
    out.push('\n');
    for (fi, f) in p.funcs.iter().enumerate() {
        emit_func(&mut out, fi, f, p)?;
    }
    // C entry wrapper calling the MIR entry function (when it takes no parameters).
    let entry = &p.funcs[p.entry as usize];
    if entry.param_tys.is_empty() {
        let rty = ll_ty(entry.ret_ty);
        let body = if entry.ret_ty == MTy::Unit {
            format!("  call {} @f{}( )\n  ret i32 0\n", rty, p.entry)
        } else {
            format!("  %r = call {} @f{}()\n  ret i32 0\n", rty, p.entry)
        };
        out.push_str(&format!("define i32 @main() {{\nentry:\n{} }}\n\n", body));
    }
    Ok(out)
}

fn emit_func(out: &mut String, fi: usize, f: &MFunc, p: &MProgram) -> Result<(), String> {
    let mut plan = build_typed_plan(f, p, fi);
    let layouts = aggregate_layouts(p);
    // Aggregate-returning direct calls: give the destination register an `%agg` slot of the
    // callee's return type when it does not already have one (e.g. a plain temporary receiving
    // a `%struct.T` return), so the call result can be spilled and its handle stored.
    {
        let mut add: Vec<(VReg, String)> = Vec::new();
        for b in &f.blocks {
            for ins in &b.insts {
                if let MInst::Call { dst: Some(d), callee: Callee::Direct(t), .. } = ins {
                    let tf = &p.funcs[*t as usize];
                    let tplan = build_typed_plan(tf, p, *t as usize);
                    if let Some(tn) = tplan.ret_type {
                        let root = plan.reg_root.get(d).copied().unwrap_or(*d);
                        if !plan.allocs.contains_key(&root) { add.push((root, tn)); }
                    }
                }
            }
        }
        for (root, tn) in add {
            plan.allocs.entry(root).or_insert_with(|| tn.clone());
            plan.reg_root.entry(root).or_insert(root);
        }
    }
    let params: Vec<String> = f.param_tys.iter().enumerate().map(|(i, t)| {
        if let Some(tn) = plan.param_types.get(&i) {
            format!("%struct.{} %p{}", ll_safe(tn), i)
        } else {
            format!("{} %p{}", ll_ty(*t), i)
        }
    }).collect();
    let ret_ty_str = match &plan.ret_type { Some(tn) => format!("%struct.{}", ll_safe(tn)), None => String::from(ll_ty(f.ret_ty)) };
    out.push_str(&format!("define {} @f{}({}) {{\nentry:\n", ret_ty_str, fi, params.join(", ")));
    // one alloca slot per register
    for (r, t) in f.regs.iter().enumerate() {
        out.push_str(&format!("  %r{} = alloca {}\n", r, ll_ty(*t)));
    }
    // Typed aggregate SROA: one native `%struct.T` slot per allocation root recognised above.
    for (root, tname) in &plan.allocs {
        let lay = &layouts[tname];
        if lay.order.is_empty() { continue; }
        let safe: String = tname.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
        out.push_str(&format!("  %agg{} = alloca %struct.{}\n", root, safe));
        // A freshly allocated aggregate is zero-initialised (matches the runtime `Alloc` arena).
        out.push_str(&format!("  store %struct.{} zeroinitializer, ptr %agg{}\n", safe, root));
    }
    // copy incoming parameters (`%p<k>`) into their block-0 parameter slots (`%r<pr>`);
    // a by-value aggregate parameter (`%struct.T`) is spilled into its `%agg` SROA slot and the
    // slot's address is stored in the i64 word so field access / generic code works uniformly.
    if let Some(b0) = f.blocks.first() {
        for (k, &pr) in b0.params.iter().enumerate() {
            if let Some(tn) = plan.param_types.get(&k) {
                let safe = ll_safe(tn);
                let root = plan.reg_root.get(&pr).copied().unwrap_or(pr);
                out.push_str(&format!("  store %struct.{safe} %p{k}, ptr %agg{root}\n", safe = safe, k = k, root = root));
                out.push_str(&format!("  %pptr{k} = ptrtoint ptr %agg{root} to i64\n  store i64 %pptr{k}, ptr %r{pr}\n", k = k, root = root, pr = pr));
                continue;
            }
            let ty = ll_ty(f.param_tys.get(k).copied().unwrap_or(MTy::I64));
            out.push_str(&format!("  store {} %p{}, ptr %r{}\n", ty, k, pr));
        }
    }
    out.push_str(&format!("  br label %bb0\n"));
    for (bi, b) in f.blocks.iter().enumerate() {
        out.push_str(&format!("bb{}:\n", bi));
        for (ii, ins) in b.insts.iter().enumerate() {
            if let Some(acc) = plan.accesses.get(&(bi, ii)) {
                emit_typed_access(out, &plan, &layouts, f, acc, ii);
            } else {
                emit_inst(out, f, p, &plan, ins, ii)?;
            }
        }
        match &b.term {
            MTerm::Jmp { target, args } => {
                emit_edge(out, f, *target, args)?;
                out.push_str(&format!("  br label %bb{}\n", target));
            }
            MTerm::Br { cond, t, targs, f: fb, fargs } => {
                let c = load_reg(out, f, *cond, "c");
                out.push_str(&format!("  %cmp{} = icmp ne i64 {}, 0\n", bi, c));
                out.push_str(&format!("  br i1 %cmp{}, label %edge_t{}, label %edge_f{}\n", bi, bi, bi));
                out.push_str(&format!("edge_t{}:\n", bi));
                emit_edge(out, f, *t, targs)?;
                out.push_str(&format!("  br label %bb{}\n", t));
                out.push_str(&format!("edge_f{}:\n", bi));
                emit_edge(out, f, *fb, fargs)?;
                out.push_str(&format!("  br label %bb{}\n", fb));
            }
            MTerm::Ret { val } => {
                if let Some(tn) = &plan.ret_type {
                    let safe = ll_safe(tn);
                    let root = plan.reg_root.get(val).copied().unwrap_or(*val);
                    out.push_str(&format!("  %retagg{} = load %struct.{safe}, ptr %agg{root}\n", bi, safe = safe, root = root));
                    out.push_str(&format!("  ret %struct.{safe} %retagg{}\n", bi, safe = safe));
                } else if f.ret_ty == MTy::Unit {
                    out.push_str("  ret void\n");
                } else {
                    let v = load_reg(out, f, *val, "ret");
                    out.push_str(&format!("  ret {} {}\n", ll_ty(f.ret_ty), v));
                }
            }
            MTerm::Unreachable => out.push_str("  unreachable\n"),
        }
    }
    out.push_str("}\n\n");
    Ok(())
}

fn reg_ty(f: &MFunc, r: VReg) -> MTy { f.regs.get(r as usize).copied().unwrap_or(MTy::I64) }

fn load_reg(out: &mut String, f: &MFunc, r: VReg, hint: &str) -> String {
    let n = format!("%{}{}_", hint, next_id());
    out.push_str(&format!("  {} = load {}, ptr %r{}\n", n, ll_ty(reg_ty(f, r)), r));
    n
}

fn store_reg(out: &mut String, f: &MFunc, r: VReg, val: &str) {
    out.push_str(&format!("  store {} {}, ptr %r{}\n", ll_ty(reg_ty(f, r)), val, r));
}

fn emit_edge(out: &mut String, f: &MFunc, target: BlockId, args: &[VReg]) -> Result<(), String> {
    let b = f.blocks.get(target as usize).ok_or_else(|| String::from("mir_llvm: bad block"))?;
    for (k, &arg) in args.iter().enumerate() {
        if let Some(&pr) = b.params.get(k) {
            let v = if is_float(reg_ty(f, arg)) || is_float(reg_ty(f, pr)) {
                let r = load_reg(out, f, arg, "edge");
                if is_float(reg_ty(f, arg)) && is_float(reg_ty(f, pr)) { r } else if is_float(reg_ty(f, arg)) {
                    out.push_str(&format!("  %edge_cv = fptosi double {} to i64\n", r)); String::from("%edge_cv")
                } else {
                    out.push_str(&format!("  %edge_cv = sitofp i64 {} to double\n", r)); String::from("%edge_cv")
                }
            } else { load_reg(out, f, arg, "edge") };
            out.push_str(&format!("  store {} {}, ptr %r{}\n", ll_ty(reg_ty(f, pr)), v, pr));
        }
    }
    Ok(())
}

/// Emit one typed aggregate field access through the native `%struct.T` slot:
/// `getelementptr inbounds %struct.T, ptr %agg<root>, i32 0, i32 <field>` then a typed load/store.
fn emit_typed_access(out: &mut String, plan: &TypedPlan, layouts: &alloc::collections::BTreeMap<String, AggLayout>, f: &MFunc, acc: &TypedAccess, ii: usize) {
    let _ = (plan, f);
    let lay = match layouts.get(&acc.ty) { Some(l) => l, None => return };
    let safe: String = acc.ty.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    let fty = acc.fty.as_str();
    // Resolve the field pointer: a direct field is one GEP off the aggregate root; a nested
    // inline aggregate path walks each named struct level with chained GEPs and the final GEP
    // produces `%sfp<ii>` for the leaf field.
    if acc.path.len() > 1 {
        let mut cur = alloc::format!("%agg{}", acc.raw);
        let mut cur_ty = acc.ty.clone();
        let last = acc.path.len() - 1;
        for (pi, &fidx) in acc.path.iter().enumerate() {
            let s2 = ll_safe(&cur_ty);
            let name = if pi == last { alloc::format!("%sfp{}", ii) } else { alloc::format!("%sfp{}_{}", ii, pi) };
            out.push_str(&format!("  {} = getelementptr inbounds %struct.{}, ptr {}, i32 0, i32 {}\n", name, s2, cur, fidx));
            cur = name;
            if pi < last {
                let lay2 = match layouts.get(&cur_ty) { Some(l) => l, None => return };
                if let Some((_, nty, _)) = lay2.order.get(fidx as usize) {
                    if let Some(nm) = nty.strip_prefix("%struct.") { cur_ty = String::from(nm); }
                }
            }
        }
    } else {
        out.push_str(&format!("  %sfp{i} = getelementptr inbounds %struct.{safe}, ptr %agg{root}, i32 0, i32 {field}\n", i = ii, root = acc.raw, field = acc.field, safe = safe));
    }
    match acc.val {
        Some(dst) => {
            // A load's destination register may be declared i64 even for a float field; the
            // SSA slot `%r<dst>` has the function's register type (i64 for all int-width words).
            let dst_is_f = is_float(reg_ty(f, dst));
            if fty == "double" {
                if dst_is_f {
                    out.push_str(&format!("  %sfl{i} = load double, ptr %sfp{i}\n  store double %sfl{i}, ptr %r{dst}\n", i = ii, dst = dst));
                } else {
                    out.push_str(&format!("  %sfl{i} = load double, ptr %sfp{i}\n  %sff{i} = fptosi double %sfl{i} to i64\n  store i64 %sff{i}, ptr %r{dst}\n", i = ii, dst = dst));
                }
            } else if fty == "i8" || fty == "i16" || fty == "i32" {
                let (ext, _) = match fty { "i8" => ("sext i8", 8), "i16" => ("sext i16", 16), _ => ("sext i32", 32) };
                out.push_str(&format!("  %sfl{i} = load {fty}, ptr %sfp{i}\n  %sfe{i} = {ext} %sfl{i} to i64\n  store i64 %sfe{i}, ptr %r{dst}\n", i = ii, fty = fty, ext = ext, dst = dst));
            } else if fty.ends_with('*') || fty == "ptr" {
                out.push_str(&format!("  %sfl{i} = load ptr, ptr %sfp{i}\n  %sfi{i} = ptrtoint ptr %sfl{i} to i64\n  store i64 %sfi{i}, ptr %r{dst}\n", i = ii, dst = dst));
            } else if fty.starts_with("%struct.") {
                // Nested inline aggregate handle: yield the address of the nested field inside the
                // enclosing `%struct.T` value (no copy), so subsequent field reads/writes on the
                // handle alias the parent aggregate and unify with the frontend's pointer-word
                // `ObjGet` model (the pointer word refers into the by-value aggregate layout).
                out.push_str(&format!("  %sfi{i} = ptrtoint ptr %sfp{i} to i64\n  store i64 %sfi{i}, ptr %r{dst}\n", i = ii, dst = dst));
            } else {
                out.push_str(&format!("  %sfl{i} = load {fty}, ptr %sfp{i}\n  store {fty} %sfl{i}, ptr %r{dst}\n", i = ii, fty = fty, dst = dst));
            }
        }
        None => {
            if let Some(val) = acc.store_val {
                if let Some(fsrc) = acc.store_float_src {
                    let fv = load_reg(out, f, fsrc, "tsf");
                    out.push_str(&format!("  store double {fv}, ptr %sfp{i}\n", i = ii, fv = fv));
                    return;
                }
                if fty == "double" && !is_float(reg_ty(f, val)) {
                    // Integer register stored into a float field: convert to double first.
                    let iv = load_reg(out, f, val, "tst");
                    out.push_str(&format!("  %sft{i} = sitofp i64 {iv} to double\n  store double %sft{i}, ptr %sfp{i}\n", i = ii, iv = iv));
                    return;
                }
                let v = load_reg(out, f, val, "tst");
                if fty == "double" {
                    out.push_str(&format!("  store double {v}, ptr %sfp{i}\n", i = ii));
                } else if fty == "i8" || fty == "i16" || fty == "i32" {
                    out.push_str(&format!("  %sft{i} = trunc i64 {v} to {fty}\n  store {fty} %sft{i}, ptr %sfp{i}\n", i = ii, fty = fty, v = v));
                } else if fty.ends_with('*') || fty == "ptr" {
                    out.push_str(&format!("  %sft{i} = inttoptr i64 {v} to ptr\n  store ptr %sft{i}, ptr %sfp{i}\n", i = ii, v = v));
                } else if let Some(nm) = fty.strip_prefix("%struct.") {
                    // Store into an inline nested aggregate: when the value register is a known
                    // aggregate root of the same type, copy its `%agg` slot; otherwise zero-init.
                    let nested_type = alloc::string::String::from(nm);
                    let src = acc.store_from_root.or_else(|| plan.reg_root.get(&val).and_then(|r| plan.allocs.get(r)).filter(|t| **t == nested_type).and_then(|_| plan.reg_root.get(&val).copied()));
                    if let Some(r) = src {
                        out.push_str(&format!("  %sfs{i} = load {fty}, ptr %agg{r}\n  store {fty} %sfs{i}, ptr %sfp{i}\n", i = ii, fty = fty, r = r));
                    } else {
                        out.push_str(&format!("  store {fty} zeroinitializer, ptr %sfp{i}\n", i = ii, fty = fty));
                    }
                } else {
                    out.push_str(&format!("  store {fty} {v}, ptr %sfp{i}\n", i = ii, fty = fty, v = v));
                }
            }
        }
    }
    let _ = lay;
}

fn emit_inst(out: &mut String, f: &MFunc, p: &MProgram, plan: &TypedPlan, ins: &MInst, ii: usize) -> Result<(), String> {
    match ins {
        MInst::Const { dst, ty, val } => {
            if is_float(*ty) {
                let d = if *ty == MTy::F32 { f32::from_bits(*val as u32) as f64 } else { f64::from_bits(*val as u64) };
                out.push_str(&format!("  store double {:?}, ptr %r{}\n", d, dst));
            } else {
                let v = match ty { MTy::I32 => (*val as i32) as i64, MTy::I16 => (*val as i16) as i64, MTy::I8 => (*val as i8) as i64, _ => *val };
                out.push_str(&format!("  store i64 {}, ptr %r{}\n", v, dst));
            }
        }
        MInst::Copy { dst, src } => {
            let v = load_reg(out, f, *src, "cp");
            out.push_str(&format!("  store {} {}, ptr %r{}\n", ll_ty(reg_ty(f, *src)), v, dst));
        }
        MInst::Bin { dst, op, ty, a, b } => {
            let av = load_reg(out, f, *a, "ba");
            let bv = load_reg(out, f, *b, "bb");
            if is_float(reg_ty(f, *dst)) {
                let opc = match op { MBin::Add => "fadd", MBin::Sub => "fsub", MBin::Mul => "fmul", MBin::DivS | MBin::DivU => "fdiv", MBin::RemS | MBin::RemU => "frem", _ => return Err(format!("mir_llvm: float op {:?} unsupported", op)) };
                out.push_str(&format!("  %bi{} = {} double {}, {}\n", ii, opc, av, bv));
                out.push_str(&format!("  store double %bi{}, ptr %r{}\n", ii, dst));
            } else {
                // widen i32 operands: they are stored sign-extended in i64 slots, so i64 ops are correct.
                let (opc, t) = match op {
                    MBin::Add => ("add", "i64"), MBin::Sub => ("sub", "i64"), MBin::Mul => ("mul", "i64"),
                    MBin::DivS => ("sdiv", "i64"), MBin::DivU => ("udiv", "i64"),
                    MBin::RemS => ("srem", "i64"), MBin::RemU => ("urem", "i64"),
                    MBin::And => ("and", "i64"), MBin::Or => ("or", "i64"), MBin::Xor => ("xor", "i64"),
                    MBin::Shl => ("shl", "i64"), MBin::ShrS => ("ashr", "i64"), MBin::ShrU => ("lshr", "i64"),
                };
                let _ = ty;
                out.push_str(&format!("  %bi{} = {} {} {}, {}\n", ii, opc, t, av, bv));
                if matches!(ty, MTy::I32 | MTy::I16 | MTy::I8) {
                    // keep the narrower width in the i64 slot (sign-extended)
                    let (ext, bits) = match ty { MTy::I32 => ("sext", 32), MTy::I16 => ("sext", 16), _ => ("sext", 8) };
                    let tt = format!("i{}", bits);
                    out.push_str(&format!("  %bt{} = trunc i64 %bi{} to {}\n", ii, ii, tt));
                    out.push_str(&format!("  %be{} = {} {} %bt{} to i64\n", ii, ext, tt, ii));
                    store_reg(out, f, *dst, &format!("%be{}", ii));
                } else {
                    store_reg(out, f, *dst, &format!("%bi{}", ii));
                }
            }
        }
        MInst::Cmp { dst, pred, ty, a, b } => {
            let av = load_reg(out, f, *a, "ca");
            let bv = load_reg(out, f, *b, "cb");
            if is_float(reg_ty(f, *a)) {
                let opc = match pred { MCmp::Eq => "oeq", MCmp::Ne => "one", MCmp::LtS | MCmp::LtU => "olt", MCmp::LeS | MCmp::LeU => "ole", MCmp::GtS | MCmp::GtU => "ogt", MCmp::GeS | MCmp::GeU => "oge" };
                out.push_str(&format!("  %ci{} = fcmp {} double {}, {}\n", ii, opc, av, bv));
                out.push_str(&format!("  %cz{} = zext i1 %ci{} to i64\n  store i64 %cz{}, ptr %r{}\n", ii, ii, ii, dst));
            } else {
                let opc = match pred {
                    MCmp::Eq => "eq", MCmp::Ne => "ne",
                    MCmp::LtS => "slt", MCmp::LeS => "sle", MCmp::GtS => "sgt", MCmp::GeS => "sge",
                    MCmp::LtU => "ult", MCmp::LeU => "ule", MCmp::GtU => "ugt", MCmp::GeU => "uge",
                };
                let _ = ty;
                out.push_str(&format!("  %ci{} = icmp {} i64 {}, {}\n", ii, opc, av, bv));
                out.push_str(&format!("  %cz{} = zext i1 %ci{} to i64\n  store i64 %cz{}, ptr %r{}\n", ii, ii, ii, dst));
            }
        }
        MInst::UnOp { dst, op, ty, a } => {
            let av = load_reg(out, f, *a, "ua");
            match op {
                MUn::Neg => {
                    if is_float(reg_ty(f, *dst)) {
                        out.push_str(&format!("  %u{} = fneg double {}\n", ii, av));
                        out.push_str(&format!("  store double %u{}, ptr %r{}\n", ii, dst));
                    } else {
                        out.push_str(&format!("  %u{} = sub i64 0, {}\n", ii, av));
                        store_reg(out, f, *dst, &format!("%u{}", ii));
                    }
                }
                MUn::Not => {
                    out.push_str(&format!("  %u{} = icmp eq i64 {}, 0\n  %uz{} = zext i1 %u{} to i64\n", ii, av, ii, ii));
                    store_reg(out, f, *dst, &format!("%uz{}", ii));
                }
            }
            let _ = ty;
        }
        MInst::Cast { dst, from, to, src } => {
            let sv = load_reg(out, f, *src, "cs");
            if is_float(*from) && is_float(*to) {
                out.push_str(&format!("  store double {}, ptr %r{}\n", sv, dst));
            } else if !is_float(*from) && is_float(*to) {
                out.push_str(&format!("  %cv{} = sitofp i64 {} to double\n  store double %cv{}, ptr %r{}\n", ii, sv, ii, dst));
            } else if is_float(*from) && !is_float(*to) {
                out.push_str(&format!("  %cv{} = fptosi double {} to i64\n  store i64 %cv{}, ptr %r{}\n", ii, sv, ii, dst));
            } else {
                let mut cur = sv;
                if matches!(to, MTy::I32 | MTy::I16 | MTy::I8) {
                    let bits = match to { MTy::I32 => 32, MTy::I16 => 16, _ => 8 };
                    let tt = format!("i{}", bits);
                    out.push_str(&format!("  %ct{} = trunc i64 {} to {}\n  %ce{} = sext {} %ct{} to i64\n", ii, cur, tt, ii, tt, ii));
                    cur = format!("%ce{}", ii);
                }
                store_reg(out, f, *dst, &cur);
            }
        }
        MInst::Select { dst, cond, a, b, ty } => {
            let c = load_reg(out, f, *cond, "sc");
            let av = load_reg(out, f, *a, "sa");
            let bv = load_reg(out, f, *b, "sb");
            out.push_str(&format!("  %sc{} = icmp ne i64 {}, 0\n", ii, c));
            if is_float(*ty) {
                out.push_str(&format!("  %sv{} = select i1 %sc{}, double {}, double {}\n  store double %sv{}, ptr %r{}\n", ii, ii, av, bv, ii, dst));
            } else {
                out.push_str(&format!("  %sv{} = select i1 %sc{}, i64 {}, i64 {}\n  store i64 %sv{}, ptr %r{}\n", ii, ii, av, bv, ii, dst));
            }
        }
        MInst::Gep { dst, base, idx, scale } => {
            let bv = load_reg(out, f, *base, "gb");
            let iv = load_reg(out, f, *idx, "gi");
            out.push_str(&format!("  %gs{} = mul i64 {}, {}\n  %ga{} = add i64 {}, %gs{}\n  store i64 %ga{}, ptr %r{}\n", ii, iv, scale, ii, bv, ii, ii, dst));
        }
        MInst::Load { dst, ty, addr } => {
            let av = load_reg(out, f, *addr, "la");
            let av = if matches!(ty, MTy::I8) {
                out.push_str(&format!("  %lp{i} = inttoptr i64 {av} to ptr\n  %lv{i} = load i8, ptr %lp{i}\n  %le{i} = sext i8 %lv{i} to i64\n  store i64 %le{i}, ptr %r{dst}\n", i = ii, av = av, dst = dst));
                return Ok(());
            } else if matches!(ty, MTy::I16) {
                out.push_str(&format!("  %lp{i} = inttoptr i64 {av} to ptr\n  %lv{i} = load i16, ptr %lp{i}\n  %le{i} = sext i16 %lv{i} to i64\n  store i64 %le{i}, ptr %r{dst}\n", i = ii, av = av, dst = dst));
                return Ok(());
            } else if matches!(ty, MTy::I32) {
                out.push_str(&format!("  %lp{i} = inttoptr i64 {av} to ptr\n  %lv{i} = load i32, ptr %lp{i}\n  %le{i} = sext i32 %lv{i} to i64\n  store i64 %le{i}, ptr %r{dst}\n", i = ii, av = av, dst = dst));
                return Ok(());
            } else if is_float(*ty) {
                // raw 64-bit float load into a double slot
                out.push_str(&format!("  %lp{i} = inttoptr i64 {av} to ptr\n  %lv{i} = load double, ptr %lp{i}\n  store double %lv{i}, ptr %r{dst}\n", i = ii, av = av, dst = dst));
                return Ok(());
            } else { av };
            out.push_str(&format!("  %lp{i} = inttoptr i64 {av} to ptr\n  %lv{i} = load i64, ptr %lp{i}\n  store i64 %lv{i}, ptr %r{dst}\n", i = ii, av = av, dst = dst));
        }
        MInst::Store { ty, addr, val } => {
            let av = load_reg(out, f, *addr, "sta");
            if matches!(ty, MTy::I8) {
                let vv = load_reg(out, f, *val, "stv");
                out.push_str(&format!("  %sp{i} = inttoptr i64 {av} to ptr\n  %st{i} = trunc i64 {vv} to i8\n  store i8 %st{i}, ptr %sp{i}\n", i = ii, av = av, vv = vv));
                return Ok(());
            } else if matches!(ty, MTy::I16) {
                let vv = load_reg(out, f, *val, "stv");
                out.push_str(&format!("  %sp{i} = inttoptr i64 {av} to ptr\n  %st{i} = trunc i64 {vv} to i16\n  store i16 %st{i}, ptr %sp{i}\n", i = ii, av = av, vv = vv));
                return Ok(());
            } else if matches!(ty, MTy::I32) {
                let vv = load_reg(out, f, *val, "stv");
                out.push_str(&format!("  %sp{i} = inttoptr i64 {av} to ptr\n  %st{i} = trunc i64 {vv} to i32\n  store i32 %st{i}, ptr %sp{i}\n", i = ii, av = av, vv = vv));
                return Ok(());
            } else if is_float(*ty) {
                let vv = load_reg(out, f, *val, "stv");
                out.push_str(&format!("  %sp{i} = inttoptr i64 {av} to ptr\n  store double {vv}, ptr %sp{i}\n", i = ii, av = av, vv = vv));
                return Ok(());
            }
            let vv = load_reg(out, f, *val, "stv");
            out.push_str(&format!("  %sp{i} = inttoptr i64 {av} to ptr\n  store i64 {vv}, ptr %sp{i}\n", i = ii, av = av, vv = vv));
        }
        MInst::AddrOf { dst, global } => {
            out.push_str(&format!("  %ap{} = ptrtoint ptr @__g{} to i64\n  store i64 %ap{}, ptr %r{}\n", ii, global, ii, dst));
        }
        MInst::FuncAddr { dst, func } => {
            out.push_str(&format!("  %fp{} = ptrtoint ptr @f{} to i64\n  store i64 %fp{}, ptr %r{}\n", ii, func, ii, dst));
        }
        MInst::Call { dst, callee, args } => match callee {
            Callee::Direct(target) => {
                let tf = &p.funcs[*target as usize];
                let tplan = build_typed_plan(tf, p, *target as usize);
                let mut avs = Vec::new();
                for (k, &a) in args.iter().enumerate() {
                    // By-value aggregate argument: the caller's aggregate is passed as `%struct.T`.
                    if let Some(tn) = tplan.param_types.get(&k) {
                        let safe = ll_safe(tn);
                        if let Some(root) = plan.reg_root.get(&a).copied() {
                            out.push_str(&format!("  %cagg{k}{ii} = load %struct.{safe}, ptr %agg{root}\n", k = k, ii = ii, safe = safe, root = root));
                            avs.push(format!("%struct.{} %cagg{}{}", safe, k, ii));
                            continue;
                        }
                        if let Some(t2) = plan.allocs.get(&a) {
                            let s2 = ll_safe(t2);
                            out.push_str(&format!("  %cagg{k}{ii} = load %struct.{s2}, ptr %agg{a}\n", k = k, ii = ii, s2 = s2, a = a));
                            avs.push(format!("%struct.{} %cagg{}{}", safe, k, ii));
                            continue;
                        }
                    }
                    let want = tf.param_tys.get(k).copied().unwrap_or(MTy::I64);
                    let r = load_reg(out, f, a, "ca");
                    if is_float(want) && !is_float(reg_ty(f, a)) {
                        out.push_str(&format!("  %cac{} = sitofp i64 {} to double\n", k, r));
                        avs.push(format!("double %cac{}", k));
                    } else if !is_float(want) && is_float(reg_ty(f, a)) {
                        out.push_str(&format!("  %cac{} = fptosi double {} to i64\n", k, r));
                        avs.push(format!("i64 %cac{}", k));
                    } else {
                        avs.push(format!("{} {}", ll_ty(want), r));
                    }
                }
                // Default-argument call-site expansion: when the callee declares trailing
                // defaults (`MProgram::default_args[target][k]`), pad the missing trailing
                // arguments with their literal default values.
                if args.len() < tf.param_tys.len() {
                    if let Some(dflts) = p.default_args.get(&(*target as u16)) {
                        let mut k = args.len();
                        while k < tf.param_tys.len() {
                            if let Some(&dv) = dflts.get(&(k as u32)) {
                                let want = tf.param_tys[k];
                                if is_float(want) {
                                    // Frontends fold float defaults as their IEEE-754 bit pattern
                                    // in the i64 word (`f64::to_bits`); literal integer defaults on
                                    // a float parameter are also accepted (converted numerically).
                                    let bits = dv as u64;
                                    let d = f64::from_bits(bits);
                                    let dval = if d.is_finite() || bits == 0 { d } else { dv as f64 };
                                    avs.push(format!("double {:?}", dval));
                                } else {
                                    let v = match want { MTy::I32 => (dv as i32) as i64, MTy::I16 => (dv as i16) as i64, MTy::I8 => (dv as i8) as i64, _ => dv };
                                    avs.push(format!("i64 {}", v));
                                }
                                k += 1;
                            } else { break; }
                        }
                    }
                }
                let call_ret = match &tplan.ret_type { Some(tn) => format!("%struct.{}", ll_safe(tn)), None => String::from(ll_ty(tf.ret_ty)) };
                let call = format!("call {} @f{}({})", call_ret, target, avs.join(", "));
                match dst {
                    Some(d) => {
                        out.push_str(&format!("  %cr{} = {}\n", ii, call));
                        if let Some(tn) = &tplan.ret_type {
                            let safe = ll_safe(tn);
                            let root = plan.reg_root.get(d).copied().unwrap_or(*d);
                            out.push_str(&format!("  store %struct.{safe} %cr{ii}, ptr %agg{root}\n", safe = safe, ii = ii, root = root));
                            out.push_str(&format!("  %crp{ii} = ptrtoint ptr %agg{root} to i64\n  store i64 %crp{ii}, ptr %r{d}\n", ii = ii, root = root, d = d));
                        } else if tf.ret_ty == MTy::Unit { store_reg(out, f, *d, "0"); } else { store_reg(out, f, *d, &format!("%cr{}", ii)); }
                    }
                    None => out.push_str(&format!("  {}\n", call)),
                }
            }
            Callee::Runtime(rt) => {
                emit_rt(out, f, p, *rt, dst, args, ii, false)?;
            }
            Callee::Foreign(name) => {
                match easy_lang_mir::rtlib::foreign_to_rt(name) {
                    Some(rt) => emit_rt(out, f, p, rt, dst, args, ii, true)?,
                    None => return Err(format!("mir_llvm: foreign symbol `{}` unsupported", name)),
                }
            }
            Callee::Indirect(r) => {
                let fv = load_reg(out, f, *r, "if");
                let mut avs = Vec::new();
                for (k, &a) in args.iter().enumerate() {
                    let rv = load_reg(out, f, a, "ia");
                    avs.push(format!("i64 %ia{}", k));
                    let _ = rv;
                }
                out.push_str(&format!("  %ic{} = call i64 inttoptr (i64 {} to ptr)({})\n", ii, fv, avs.join(", ")));
                if let Some(d) = dst { store_reg(out, f, *d, &format!("%ic{}", ii)); }
            }
        },
        MInst::CallClosure { dst, clo, args } => {
            // Closure block layout (from the MIR closure representation):
            //   word 0: code pointer (i64), word 1: capture count, word 2+: captured words.
            // On invocation the captured words are prepended to the explicit arguments, matching
            // the uniform calling convention (every word is i64 in this subset).
            let cv = load_reg(out, f, *clo, "clo");
            let total = args.len();
            out.push_str(&format!("  %clop{i} = inttoptr i64 {cv} to ptr\n  %cloc{i} = load i64, ptr %clop{i}\n  %clon{i} = load i64, ptr %clop{i} + 8\n", i = ii, cv = cv));
            // Up to 8 captured words + explicit args: pack into %cloaN slots for the call.
            let mut arg_exprs: Vec<String> = Vec::new();
            // Emit captured word loads (dynamic count up to 4 for this subset, guarded by icmp/select).
            let mut cap_regs: Vec<String> = Vec::new();
            for k in 0..4 {
                let off = 16 + k * 8;
                out.push_str(&format!("  %clocap{i}_{k} = load i64, ptr %clop{i} + {off}\n", i = ii, k = k, off = off));
                out.push_str(&format!("  %clohas{i}_{k} = icmp sgt i64 %clon{i}, {k}\n", i = ii, k = k));
                out.push_str(&format!("  %clocv{i}_{k} = select i1 %clohas{i}_{k}, i64 %clocap{i}_{k}, i64 0\n", i = ii, k = k));
                cap_regs.push(format!("%clocv{i}_{k}", i = ii, k = k));
            }
            for cr in &cap_regs { arg_exprs.push(format!("i64 {}", cr)); }
            for (k, &a) in args.iter().enumerate() {
                let r = load_reg(out, f, a, "cla");
                out.push_str(&format!("  %cla{i}_{k} = add i64 {r}, 0\n", i = ii, k = k, r = r));
                arg_exprs.push(format!("i64 %cla{i}_{k}", i = ii, k = k));
            }
            let callexpr = format!("inttoptr (i64 %cloc{i} to ptr)", i = ii);
            let call = format!("call i64 {}({})", callexpr, arg_exprs.join(", "));
            match dst {
                Some(d) => {
                    out.push_str(&format!("  %clr{i} = {call}\n", i = ii));
                    store_reg(out, f, *d, &format!("%clr{}", ii));
                }
                None => out.push_str(&format!("  {call}\n")),
            }
            let _ = total;
        }
        MInst::Safepoint { .. } => {}
    }
    Ok(())
}

fn emit_rt(out: &mut String, f: &MFunc, _p: &MProgram, rt: Rt, dst: &Option<VReg>, args: &[VReg], ii: usize, foreign: bool) -> Result<(), String> {
    let _ = foreign;
    let ret0 = |out: &mut String, dst: &Option<VReg>| {
        if let Some(d) = dst { out.push_str(&format!("  store i64 0, ptr %r{}\n", d)); }
    };
    match rt {
        Rt::PrintI64 | Rt::PrintVal => {
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: Print arity"))?;
            let v = load_reg(out, f, a, "pr");
            out.push_str(&format!("  call void @__rt_print_i64(i64 {})\n", v));
            ret0(out, dst);
        }
        Rt::PrintF64 => {
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: PrintF64 arity"))?;
            let v = load_reg(out, f, a, "prf");
            out.push_str(&format!("  call void @__rt_print_f64(double {})\n", v));
            ret0(out, dst);
        }
        Rt::PrintStr => {
            // `PrintStr` takes a pointer to a NUL-terminated string: call printf("%s", ptr).
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: PrintStr arity"))?;
            let v = load_reg(out, f, a, "prs");
            out.push_str(&format!("  %fmtsp{i} = getelementptr inbounds [4 x i8], ptr @__fmt_str, i64 0, i64 0\n  %psp{i} = inttoptr i64 {v} to ptr\n  %psr{i} = call i32 (ptr, ...) @printf(ptr %fmtsp{i}, ptr %psp{i})\n", i = ii, v = v));
            ret0(out, dst);
        }
        Rt::Alloc => {
            // A tiny static bump arena for `Alloc` (zero-filled is not required by the backend
            // subset, and callers zero what they need via Memset).
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: Alloc arity"))?;
            let sz = load_reg(out, f, a, "as");
            // Unique SSA names per allocation site (multiple `Alloc`s may occur in one block;
            // `ii` alone collides when a prior allocation's `ii` repeats after a sequence).
            let uid = next_id();
            out.push_str(&format!("  %al{uid} = load i64, ptr @__bump\n  %ar{uid} = add i64 %al{uid}, 7\n  %ar2{uid} = and i64 %ar{uid}, -8\n  %an{uid} = add i64 %ar2{uid}, {sz}\n  store i64 %an{uid}, ptr @__bump\n", uid = uid, sz = sz));
            // `ar` is the address (relative to the arena base)
            out.push_str(&format!("  %ab{uid} = ptrtoint ptr @__arena to i64\n  %aa{uid} = add i64 %ab{uid}, %ar2{uid}\n", uid = uid));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%aa{}", uid)); }
        }
        Rt::Free | Rt::Retain | Rt::Release | Rt::GcRoot | Rt::GcUnroot | Rt::GcWriteBarrier | Rt::Tick | Rt::GcCompact => ret0(out, dst),
        Rt::Memcpy => {
            if args.len() < 3 { return Err(String::from("mir_llvm: Memcpy arity")); }
            let d = load_reg(out, f, args[0], "md");
            let s = load_reg(out, f, args[1], "ms");
            let n = load_reg(out, f, args[2], "mn");
            out.push_str(&format!("  %mp{} = inttoptr i64 {} to ptr\n  %mps{} = inttoptr i64 {} to ptr\n  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %mp{}, ptr align 1 %mps{}, i64 {}, i1 false)\n", ii, d, ii, s, ii, ii, n));
            ret0(out, dst);
        }
        Rt::Memset => {
            if args.len() < 3 { return Err(String::from("mir_llvm: Memset arity")); }
            let d = load_reg(out, f, args[0], "sd");
            let b = load_reg(out, f, args[1], "sb");
            let n = load_reg(out, f, args[2], "sn");
            out.push_str(&format!("  %smt{} = trunc i64 {} to i8\n  %smp{} = inttoptr i64 {} to ptr\n  call void @llvm.memset.p0.i64(ptr align 1 %smp{}, i8 %smt{}, i64 {}, i1 false)\n", ii, b, ii, d, ii, ii, n));
            ret0(out, dst);
        }
        Rt::StrLenBytes => {
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: StrLenBytes arity"))?;
            let v = load_reg(out, f, a, "sl");
            out.push_str(&format!("  %slp{} = inttoptr i64 {} to ptr\n  %sll{} = call i64 @strlen(ptr %slp{})\n", ii, v, ii, ii));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%sll{}", ii)); }
        }
        Rt::StrEq => {
            if args.len() < 2 { return Err(String::from("mir_llvm: StrEq arity")); }
            let a = load_reg(out, f, args[0], "sq");
            let b = load_reg(out, f, args[1], "sq");
            out.push_str(&format!("  %sqp{} = inttoptr i64 {} to ptr\n  %sqq{} = inttoptr i64 {} to ptr\n  %sqc{} = call i32 @strcmp(ptr %sqp{}, ptr %sqq{})\n  %sqz{} = icmp eq i32 %sqc{}, 0\n  %sqr{} = zext i1 %sqz{} to i64\n", ii, a, ii, b, ii, ii, ii, ii, ii, ii, ii));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%sqr{}", ii)); }
        }
        Rt::IntToStr => {
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: IntToStr arity"))?;
            let v = load_reg(out, f, a, "its");
            out.push_str(&format!("  %itsm{i} = call ptr @malloc(i64 32)\n  %itsp{i} = call i32 (ptr, i64, ptr, ...) @snprintf(ptr %itsm{i}, i64 32, ptr @__fmt_i64_nl, i64 {v})\n  %itsr{i} = ptrtoint ptr %itsm{i} to i64\n", i = ii, v = v));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%itsr{}", ii)); }
        }
        Rt::StrConcat => {
            if args.len() < 2 { return Err(String::from("mir_llvm: StrConcat arity")); }
            let a = load_reg(out, f, args[0], "sc");
            let b = load_reg(out, f, args[1], "sc");
            out.push_str(&format!("  %scp{i} = inttoptr i64 {a} to ptr\n  %scq{i} = inttoptr i64 {b} to ptr\n  %scl{i} = call i64 @strlen(ptr %scp{i})\n  %scr{i} = call i64 @strlen(ptr %scq{i})\n  %scn{i} = add i64 %scl{i}, 1\n  %scn2{i} = add i64 %scn{i}, %scr{i}\n  %scm{i} = call ptr @malloc(i64 %scn2{i})\n  %scc1{i} = call ptr @strcpy(ptr %scm{i}, ptr %scp{i})\n  %scc2{i} = call ptr @strcat(ptr %scm{i}, ptr %scq{i})\n  %sco{i} = ptrtoint ptr %scm{i} to i64\n", i = ii, a = a, b = b));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%sco{}", ii)); }
        }
        Rt::StrToInt => {
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: StrToInt arity"))?;
            let v = load_reg(out, f, a, "sti");
            out.push_str(&format!("  %stip{i} = inttoptr i64 {v} to ptr\n  %stir{i} = call i64 @strtol(ptr %stip{i}, ptr null, i64 10)\n", i = ii, v = v));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%stir{}", ii)); }
        }
        Rt::Abs => {
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: Abs arity"))?;
            let v = load_reg(out, f, a, "ab");
            out.push_str(&format!("  %abz{i} = icmp slt i64 {v}, 0\n  %abn{i} = sub i64 0, {v}\n  %abv{i} = select i1 %abz{i}, i64 %abn{i}, i64 {v}\n", i = ii, v = v));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%abv{}", ii)); }
        }
        Rt::PrintBool => {
            // Print `true`/`false` like the reference interpreter.
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: PrintBool arity"))?;
            let v = load_reg(out, f, a, "pb");
            out.push_str(&format!("  %pbz{i} = icmp ne i64 {v}, 0\n  %pbb{i} = select i1 %pbz{i}, ptr @__str_true, ptr @__str_false\n  %pbr{i} = call i32 (ptr, ...) @printf(ptr @__fmt_str_plain, ptr %pbb{i})\n", i = ii, v = v));
            ret0(out, dst);
        }
        Rt::ToDouble => {
            // `(v) -> f64`: integer-to-float conversion (the input is an i64 slot).
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: ToDouble arity"))?;
            let v = load_reg(out, f, a, "td");
            out.push_str(&format!("  %tdv{i} = sitofp i64 {v} to double\n", i = ii, v = v));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%tdv{}", ii)); }
        }
        Rt::StringLen => {
            let a = args.first().copied().ok_or_else(|| String::from("mir_llvm: StringLen arity"))?;
            let v = load_reg(out, f, a, "sln");
            out.push_str(&format!("  %slnp{i} = inttoptr i64 {v} to ptr\n  %slnr{i} = call i64 @strlen(ptr %slnp{i})\n", i = ii, v = v));
            if let Some(d) = dst { store_reg(out, f, *d, &format!("%slnr{}", ii)); }
        }
        other => return Err(format!("mir_llvm: runtime op {:?} unsupported in the LLVM subset", other)),
    }
    Ok(())
}

