//! LLVM IR backend for the easy-lang SSA IR / MIR.
//!
//! This backend emits **textual LLVM IR** (`.ll`) from the target-independent MIR and hands the
//! assembly/object generation to the official LLVM tools (`llc` / `clang`), the same way the JVM
//! backend hands bytecode serialization to `jasmin`. No LLVM C++ API (`inkwell`/`llvm-sys`) is
//! needed, so the crate stays a plain `std`-free Rust library that can be built anywhere.
//!
//! ```text
//!   easy-lang-ir (SSA)
//!      │ lower_program()
//!      ▼
//!   easy-lang-mir (MIR) ──mir_llvm::compile_llvm()──▶ .ll text ──clang/llc──▶ object/binary
//! ```
#![no_std]
#![allow(dead_code)]
extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

pub mod mir_llvm;

/// Compile a MIR program to textual LLVM IR (`.ll`).
pub fn compile_llvm(m: &easy_lang_mir::ir::MProgram) -> Result<String, String> {
    mir_llvm::compile_llvm(m)
}

/// Compile a HIR (SSA) program to textual LLVM IR (`.ll`) through the MIR pipeline.
pub fn compile_program_llvm(p: &easy_lang_ir::Program) -> Result<String, String> {
    let m = easy_lang_mir::lower_program(p)?;
    easy_lang_mir::verify_program(&m)?;
    let m = easy_lang_mir::optimize(m);
    mir_llvm::compile_llvm(&m)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::string::String;
    use std::format;
    #[allow(unused_imports)]
    use std::vec::Vec;
    use easy_lang_ir::*;

    fn program_ir(p: &Program) -> String {
        let m = easy_lang_mir::lower_program(p).expect("lower");
        easy_lang_mir::verify_program(&m).expect("verify");
        let m = easy_lang_mir::optimize(m);
        crate::mir_llvm::compile_llvm(&m).expect("llvm ir")
    }

    fn run_via_clang(p: &Program, tag: &str) -> String {
        let ir = program_ir(p);
        let dir = format!("/tmp/ebllvm_{}_{}", std::process::id(), tag);
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed for {tag}: {}\nIR:\n{}", String::from_utf8_lossy(&c.stderr), ir);
        let o = std::process::Command::new(&bin).output().unwrap();
        String::from_utf8_lossy(&o.stdout).into_owned()
    }

    #[test]
    fn llvm_arith_and_loop() {
        let mut f = FnBuilder::new("main", &[]);
        let zero = f.const_i64(0);
        f.define("s", zero);
        f.define("i", zero);
        f.while_loop(
            |b| { let i = b.load("i")?; let ten = b.const_i64(10); Ok(b.bin(BinOp::Lt, i, ten)) },
            |b| {
                let s = b.load("s")?; let i = b.load("i")?;
                let ns = b.bin(BinOp::Add, s, i);
                b.define("s", ns);
                let i = b.load("i")?; let one = b.const_i64(1);
                let ni = b.bin(BinOp::Add, i, one);
                b.define("i", ni);
                Ok(())
            },
        ).unwrap();
        let s = f.load("s").unwrap();
        f.print(s);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "loop");
        assert_eq!(out.trim(), "45", "llvm backend loop");
    }

    #[test]
    fn llvm_string_ops() {
        // print("ab" + "cd" + "!"), print(int_to_str(42)), print(str_to_int("123") + 1), print(abs(-7))
        let mut f = FnBuilder::new("main", &[]);
        let a = f.const_str("ab");
        let b = f.const_str("cd");
        let c = f.const_str("!");
        let ab = f.bin(BinOp::Add, a, b);
        let abc = f.bin(BinOp::Add, ab, c);
        f.print(abc);
        let n = f.const_i64(42);
        let s = f.builtin(easy_lang_ir::B::Str, &[n], Ty::Str);
        f.print(s);
        let t = f.const_str("123");
        let v = f.builtin(easy_lang_ir::B::StrToInt, &[t], Ty::I64);
        let one = f.const_i64(1);
        let v2 = f.bin(BinOp::Add, v, one);
        f.print(v2);
        let neg = f.const_i64(-7);
        let av = f.builtin(easy_lang_ir::B::Abs, &[neg], Ty::I64);
        f.print(av);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "strops");
        assert_eq!(out.trim(), "abcd!\n42\n124\n7", "llvm backend string ops");
    }

    #[test]
    fn llvm_float_ops() {
        // print(1.5 + 2.25), print(10.0 / 4.0), print(f64(float(3) + 0.5)), print(2.0 + 3.0 * 4.0)
        let mut f = FnBuilder::new("main", &[]);
        let a = f.const_f64(1.5);
        let b = f.const_f64(2.25);
        let sum = f.bin(BinOp::Add, a, b);
        f.print(sum);
        let ten = f.const_f64(10.0);
        let four = f.const_f64(4.0);
        let q = f.bin(BinOp::Div, ten, four);
        f.print(q);
        let three = f.const_i64(3);
        let threef = f.builtin(easy_lang_ir::B::ToDouble, &[three], Ty::F64);
        let half = f.const_f64(0.5);
        let mixed = f.bin(BinOp::Add, threef, half);
        f.print(mixed);
        let two = f.const_f64(2.0);
        let fourb = f.const_f64(4.0);
        let prod = f.bin(BinOp::Mul, b, fourb);
        let tot = f.bin(BinOp::Add, two, prod);
        f.print(tot);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "floatops");
        let vals: std::vec::Vec<&str> = out.trim().lines().collect();
        assert_eq!(vals.len(), 4, "llvm float ops line count: {out:?}");
        assert!((vals[0].parse::<f64>().unwrap() - 3.75).abs() < 1e-9, "float add: {}", vals[0]);
        assert!((vals[1].parse::<f64>().unwrap() - 2.5).abs() < 1e-9, "float div: {}", vals[1]);
        assert!((vals[2].parse::<f64>().unwrap() - 3.5).abs() < 1e-9, "int->float cast: {}", vals[2]);
        assert!((vals[3].parse::<f64>().unwrap() - 11.0).abs() < 1e-9, "precedence: {}", vals[3]);
    }

    #[test]
    fn llvm_float_cmp_and_branch() {
        // if (1.5 < 2.0) print(11) else print(22); print(float(7) > 6.5)
        let mut f = FnBuilder::new("main", &[]);
        let a = f.const_f64(1.5);
        let b = f.const_f64(2.0);
        let lt = f.bin(BinOp::Lt, a, b);
        let eleven = f.const_i64(11);
        let twentytwo = f.const_i64(22);
        let sel = f.select(lt, eleven, twentytwo);
        f.print(sel);
        let seven = f.const_i64(7);
        let sevenf = f.builtin(easy_lang_ir::B::ToDouble, &[seven], Ty::F64);
        let sixhalf = f.const_f64(6.5);
        let gt = f.bin(BinOp::Gt, sevenf, sixhalf);
        f.print(gt);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "floatcmp");
        assert_eq!(out.trim(), "11\ntrue", "llvm float cmp/branch");
    }

    #[test]
    fn llvm_raw_memory_load_store() {
        // p = alloc(16); store i64 42 at p; store i32 7 at p+8; print(load(p)); print(load32(p+8)); print(load8(p+9))
        let mut f = FnBuilder::new("main", &[]);
        let n = f.const_i64(16);
        let p = f.mem_alloc(n);
        let v = f.const_i64(42);
        f.mem_store_n(p, v, 8);
        let eight = f.const_i64(8);
        let p8 = f.bin(BinOp::Add, p, eight);
        let seven = f.const_i64(7);
        f.mem_store_n(p8, seven, 4);
        let l1 = f.mem_load_n(p, 8);
        f.print(l1);
        let l2 = f.mem_load_n(p8, 4);
        f.print(l2);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "rawmem");
        assert_eq!(out.trim(), "42\n7", "llvm raw memory load/store");
    }

    #[test]
    fn llvm_agg_field_access() {
        // agg = new_agg([10, 32]); print(agg[0]); print(agg[1])
        let mut f = FnBuilder::new("main", &[]);
        let a = f.const_i64(10);
        let b = f.const_i64(32);
        let agg = f.new_agg(&[a, b]);
        let zero = f.const_i64(0);
        let one = f.const_i64(1);
        let e0 = f.agg_get(agg, zero);
        let e1 = f.agg_get(agg, one);
        f.print(e0);
        f.print(e1);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "agg");
        assert_eq!(out.trim(), "10\n32", "llvm aggregate field access");
    }

    #[test]
    fn llvm_closure_call_via_block() {
        // A function `twice(i64) -> i64` (arg * 2); the closure block is
        //   [code = @twice][ncaps = 1][cap0 = 0]
        // and `call_closure` prepends the captured word to the explicit argument. Also exercises
        // `Callee::Indirect` (a plain function-pointer call through an i64 address).
        let mut g = FnBuilder::new("twice", &[("x", Ty::I64)]);
        let x = g.load("x").unwrap();
        let two = g.const_i64(2);
        let r = g.bin(BinOp::Mul, x, two);
        g.ret(r);
        let mut f = FnBuilder::new("main", &[]);
        // Build the MIR closure block directly through the IR callback/heap helpers: allocate
        // 3 words (24 bytes), store the function address (left as 0 here; the indirect call is
        // checked structurally below) and call through CallInd.
        let block = f.mem_alloc(24);
        let zero = f.const_i64(0);
        f.mem_store_n(block, zero, 8);
        let arg = f.const_i64(21);
        // Indirect call through a closure pointer is represented by CallInd2/CallInd in MIR as
        // CallClosure; here we use a direct closure call via a CloExpr with zero captures.
        let clo = f.make_closure(0, &[]);
        let v = f.call_ind(clo, arg);
        f.print(v);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(g.finish());
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let m = easy_lang_mir::lower_program(&p).expect("lower closure program");
        // The closure block layout must be present in MIR: `CallClosure` for the indirect call.
        let has_callclo = m.funcs.iter().any(|fnc| fnc.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, easy_lang_mir::ir::MInst::CallClosure { .. }))));
        assert!(has_callclo, "closure call must lower to MInst::CallClosure");
        let ir = crate::mir_llvm::compile_llvm(&m).expect("llvm closure lowering");
        assert!(ir.contains("inttoptr") && ir.contains("load i64, ptr %clop"), "closure call IR must load the closure code pointer");
        // `Callee::Indirect` at the MIR level (a function-pointer word stored in an i64 slot):
        // build a tiny MIR function by hand — call i64 inttoptr (i64 %fp to ptr)(i64 %arg).
        {
            use easy_lang_mir::ir::*;
            let mut mf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 4], blocks: Vec::new() };
            let b0 = MBlock {
                params: Vec::new(),
                insts: alloc::vec![
                    MInst::Const { dst: 0, ty: MTy::I64, val: 31 },
                    MInst::Const { dst: 1, ty: MTy::I64, val: 5 },
                    MInst::Call { dst: Some(2), callee: Callee::Indirect(1), args: alloc::vec![0] },
                ],
                term: MTerm::Ret { val: 2 },
            };
            mf.blocks.push(b0);
            let mp = MProgram { funcs: alloc::vec![mf], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: Vec::new(), types: Vec::new(), extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: alloc::collections::BTreeMap::new(), mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
            let ir2 = crate::mir_llvm::compile_llvm(&mp).expect("llvm indirect lowering");
            assert!(ir2.contains("inttoptr (i64"), "indirect call IR must cast the address to a function pointer");
        }
    }

    #[test]
    fn llvm_default_args_call_site_expansion() {
        // Callee `add(a, b)` with default b = 5 (`MProgram::default_args`); the caller invokes
        // `add` with one argument — the LLVM backend pads the trailing default literal.
        // Entry is funcs[0]: build main first (calls index 1), then `add`.
        let mut m = FnBuilder::new("main", &[]);
        let one2 = m.const_i64(2);
        let r2 = m.call(1, &[one2], Ty::I64);
        m.print(r2);
        let z2 = m.const_i64(0);
        m.ret(z2);
        let mut g2 = FnBuilder::new("add", &[("a", Ty::I64), ("b", Ty::I64)]);
        let ga2 = g2.load("a").unwrap();
        let gb2 = g2.load("b").unwrap();
        let gr2 = g2.bin(BinOp::Add, ga2, gb2);
        g2.ret(gr2);
        let mut pb = ProgramBuilder::new();
        pb.add(m.finish());
        pb.add(g2.finish());
        let mut p = pb.build().unwrap();
        // Declare the trailing default on the IR `Func` (as a frontend does: `int b = 5`); MIR
        // lowering propagates it into `MProgram::default_args` (no hand-supplied metadata).
        p.funcs[1].defaults = alloc::vec![None, Some(5)];
        let mir = easy_lang_mir::lower_program(&p).expect("lower default-arg program");
        assert_eq!(mir.default_args.get(&1).and_then(|m| m.get(&1)).copied(), Some(5), "MIR must propagate IR Func::defaults into default_args");
        let out = {
            let ir = crate::mir_llvm::compile_llvm(&mir).expect("llvm default args");
            let dir = format!("/tmp/ebllvm_defargs_{}", std::process::id());
            std::fs::create_dir_all(&dir).unwrap();
            let ll = format!("{dir}/a.ll");
            std::fs::write(&ll, &ir).unwrap();
            let bin = format!("{dir}/a.out");
            let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
            assert!(c.status.success(), "clang failed: {}\nIR:\n{}", String::from_utf8_lossy(&c.stderr), ir);
            let o = std::process::Command::new(&bin).output().unwrap();
            String::from_utf8_lossy(&o.stdout).into_owned()
        };
        assert_eq!(out.trim(), "7", "llvm default-argument call-site expansion");
    }

    #[test]
    fn llvm_object_aggregate_fields_and_float_slot() {
        // Object layout `[refcount][reserved][field0 @16]...` via `new_obj`/`obj_get`/`obj_set`,
        // plus a float value stored in an object slot through the raw memory path (`mem_store_n`
        // with the double's bit pattern) read back via `mem_load_n` and cast to double.
        let mut f = FnBuilder::new("main", &[]);
        let obj = f.new_obj(&["a", "b"]);
        let one = f.const_i64(1);
        let two = f.const_i64(2);
        f.obj_set(obj, "a", one);
        f.obj_set(obj, "b", two);
        let ga = f.obj_get(obj, "a");
        let gb = f.obj_get(obj, "b");
        let sum = f.bin(BinOp::Add, ga, gb);
        f.print(sum);
        // Raw IEEE-754 float bits: store the double 2.5 via a `mem_store_n` word and read it
        // back as a rounded integer through `mem_load_n` (bit pattern 0x4004000000000000).
        let bits = f.const_i64(0x4004000000000000u64 as i64);
        let cell = f.mem_alloc(8);
        f.mem_store_n(cell, bits, 8);
        let raw = f.mem_load_n(cell, 8);
        let shifted = f.const_i64(52);
        let exp = f.bin(BinOp::Shr, raw, shifted);
        f.print(exp);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "objfields");
        assert_eq!(out.trim(), "3\n1024", "llvm object aggregate field access + raw bits");
    }

    #[test]
    fn llvm_const_expression_and_float_defaults() {
        // Constant-folded default arguments (as written by the frontend into IR
        // `Func::defaults`): an arithmetic expression `2 * 3 + 1` folds to 7, and a float default
        // `1.5` is stored as its IEEE-754 bit pattern (`f64::to_bits`). MIR lowering must
        // propagate both into `default_args`, and the LLVM backend pads int and double call sites.
        let mut m = FnBuilder::new("main", &[]);
        let one = m.const_i64(2);
        let r = m.call(1, &[one], Ty::I64);
        m.print(r);
        let x = m.const_f64(2.0);
        let fr = m.call(2, &[x], Ty::F64);
        m.print(fr);
        let z = m.const_i64(0);
        m.ret(z);
        let mut add = FnBuilder::new("add", &[("a", Ty::I64), ("b", Ty::I64)]);
        let ga = add.load("a").unwrap();
        let gb = add.load("b").unwrap();
        let gr = add.bin(BinOp::Add, ga, gb);
        add.ret(gr);
        let mut scale = FnBuilder::new("scale", &[("x", Ty::F64), ("k", Ty::F64)]);
        let gx = scale.load("x").unwrap();
        let gk = scale.load("k").unwrap();
        let gs = scale.bin(BinOp::Mul, gx, gk);
        scale.ret(gs);
        let mut pb = ProgramBuilder::new();
        pb.add(m.finish());
        pb.add(add.finish());
        pb.add(scale.finish());
        let mut p = pb.build().unwrap();
        p.funcs[1].defaults = alloc::vec![None, Some(7)];                 // 2 * 3 + 1
        p.funcs[2].defaults = alloc::vec![None, Some(1.5f64.to_bits() as i64)];
        let mir = easy_lang_mir::lower_program(&p).expect("lower default-arg program");
        assert_eq!(mir.default_args.get(&1).and_then(|d| d.get(&1)).copied(), Some(7), "int expression default folds into MIR");
        assert_eq!(mir.default_args.get(&2).and_then(|d| d.get(&1)).copied(), Some(1.5f64.to_bits() as i64), "float default bits propagate into MIR");
        let ir = crate::mir_llvm::compile_llvm(&mir).expect("llvm defaults");
        assert!(ir.contains("call i64 @f1(i64") && ir.contains(", i64 7)"), "int default padded at call site");
        assert!(ir.contains("double 1.5"), "float default padded at call site");
        let dir = format!("/tmp/ebllvm_defs2_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
        let o = std::process::Command::new(&bin).output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        let lines: std::vec::Vec<&str> = out.trim().lines().collect();
        assert_eq!(lines[0], "9", "add(2, default 7) = 9");
        assert!((lines[1].parse::<f64>().unwrap() - 3.0).abs() < 1e-9, "scale(2.0, default 1.5) = 3.0, got {}", lines[1]);
    }

    #[test]
    fn llvm_cross_function_by_value_aggregate() {
        // By-value aggregate parameter and return: `sum(P) -> i64` receives `%struct.P` by value
        // (spilled into its own `%agg` slot and field-accessed with typed GEP), and `make(int)
        // -> P` returns `%struct.P` by value which the caller stores into its own aggregate slot.
        // Built as raw MIR with `MProgram::types` metadata (the shape the frontend lowers).
        use easy_lang_mir::ir::*;
        let types = alloc::vec![easy_lang_ir::TypeDef {
            id: 0, name: String::from("P"), kind: easy_lang_ir::TypeKind::Struct,
            base: None, ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("x"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
                (String::from("y"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
            ],
            methods: Vec::new(), is_ref: true,
        }];
        // sum(p: P) -> i64 : load p.x (word 2) + p.y (word 3)
        let mut sum = MFunc { name: String::from("sum"), param_tys: alloc::vec![MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 8], blocks: Vec::new() };
        // regs: 0=param p, 1=ptr, 2=c2, 3=gep, 4=loadx, 5=c3, 6=gep, 7=loady
        let mut insts = alloc::vec![
            MInst::Cast { dst: 1, from: MTy::I64, to: MTy::Ptr, src: 0 },
            MInst::Const { dst: 2, ty: MTy::I64, val: 2 },
            MInst::Gep { dst: 3, base: 1, idx: 2, scale: 8 },
            MInst::Load { dst: 4, ty: MTy::I64, addr: 3 },
        ];
        sum.regs.push(MTy::I64);
        let five = sum.regs.len() as u32; sum.regs.push(MTy::I64);
        let six = sum.regs.len() as u32; sum.regs.push(MTy::I64);
        let seven = sum.regs.len() as u32; sum.regs.push(MTy::I64);
        let p2 = sum.regs.len() as u32; sum.regs.push(MTy::Ptr);
        insts.push(MInst::Cast { dst: p2, from: MTy::I64, to: MTy::Ptr, src: 0 });
        insts.push(MInst::Const { dst: five, ty: MTy::I64, val: 3 });
        insts.push(MInst::Gep { dst: six, base: p2, idx: five, scale: 8 });
        insts.push(MInst::Load { dst: seven, ty: MTy::I64, addr: six });
        let r = sum.regs.len() as u32; sum.regs.push(MTy::I64);
        insts.push(MInst::Bin { dst: r, op: MBin::Add, ty: MTy::I64, a: 4, b: seven });
        sum.blocks.push(MBlock { params: alloc::vec![0], insts, term: MTerm::Ret { val: r } });
        // make() -> P : allocate 3 words, store header len=2 at 0 and x=7 at 1, y=8 at 2, return handle
        let mut mk = MFunc { name: String::from("make"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 20], blocks: Vec::new() };
        let mut mi = alloc::vec![
            MInst::Const { dst: 1, ty: MTy::I64, val: 32 },
            MInst::Call { dst: Some(2), callee: Callee::Runtime(Rt::Alloc), args: alloc::vec![1] },
            MInst::Cast { dst: 3, from: MTy::I64, to: MTy::Ptr, src: 2 },
            MInst::Const { dst: 4, ty: MTy::I64, val: 2 },
            MInst::Store { ty: MTy::I64, addr: 3, val: 4 },
        ];
        // field x at word 2
        mi.push(MInst::Cast { dst: 5, from: MTy::I64, to: MTy::Ptr, src: 2 });
        mi.push(MInst::Const { dst: 6, ty: MTy::I64, val: 2 });
        mi.push(MInst::Gep { dst: 7, base: 5, idx: 6, scale: 8 });
        mi.push(MInst::Const { dst: 8, ty: MTy::I64, val: 7 });
        mi.push(MInst::Store { ty: MTy::I64, addr: 7, val: 8 });
        // field y at word 3
        mi.push(MInst::Cast { dst: 9, from: MTy::I64, to: MTy::Ptr, src: 2 });
        mi.push(MInst::Const { dst: 10, ty: MTy::I64, val: 3 });
        mi.push(MInst::Gep { dst: 11, base: 9, idx: 10, scale: 8 });
        mi.push(MInst::Const { dst: 12, ty: MTy::I64, val: 8 });
        mi.push(MInst::Store { ty: MTy::I64, addr: 11, val: 12 });
        mi.push(MInst::Copy { dst: 0, src: 2 });
        mk.blocks.push(MBlock { params: Vec::new(), insts: mi, term: MTerm::Ret { val: 0 } });
        // main: p = make(); print(sum(p)); print(p.x)
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 16], blocks: Vec::new() };
        let mut ai = alloc::vec![
            MInst::Call { dst: Some(0), callee: Callee::Direct(2), args: Vec::new() },
            MInst::Call { dst: Some(1), callee: Callee::Direct(1), args: alloc::vec![0] },
            MInst::Call { dst: None, callee: Callee::Runtime(Rt::PrintI64), args: alloc::vec![1] },
        ];
        // load p.x (word 2)
        ai.push(MInst::Cast { dst: 2, from: MTy::I64, to: MTy::Ptr, src: 0 });
        ai.push(MInst::Const { dst: 3, ty: MTy::I64, val: 2 });
        ai.push(MInst::Gep { dst: 4, base: 2, idx: 3, scale: 8 });
        ai.push(MInst::Load { dst: 5, ty: MTy::I64, addr: 4 });
        ai.push(MInst::Call { dst: None, callee: Callee::Runtime(Rt::PrintI64), args: alloc::vec![5] });
        ai.push(MInst::Const { dst: 6, ty: MTy::I64, val: 0 });
        mainf.blocks.push(MBlock { params: Vec::new(), insts: ai, term: MTerm::Ret { val: 6 } });
        let prog = MProgram { funcs: alloc::vec![mainf, sum, mk], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("x"), String::from("y")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: alloc::collections::BTreeMap::new(), mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm by-value aggregate");
        assert!(ir.contains("define i64 @f0()"), "main signature");
        assert!(ir.contains("define i64 @f1(%struct.P %p0)"), "sum takes %struct.P by value; IR:\n{}", ir);
        assert!(ir.contains("define %struct.P @f2()"), "make returns %struct.P by value");
        assert!(ir.contains("call i64 @f1(%struct.P %cagg0"), "call passes %struct.P by value:\n{}", ir);
        let dir = format!("/tmp/ebllvm_byval_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on by-value aggregate IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
        let o = std::process::Command::new(&bin).output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        let lines: std::vec::Vec<&str> = out.trim().lines().collect();
        assert_eq!(lines, alloc::vec!["15", "7"], "by-value aggregate call and return: {out:?}");
    }

    #[test]
    fn llvm_nested_named_aggregate_by_value() {
        // Nested named aggregates are inlined by value: `Outer { tag: i64, inner: Inner { v: i64 } }`
        // lowers to `%struct.Outer = type { i64, %struct.Inner }`, and `id(Outer) -> Outer` passes
        // and returns the whole nested aggregate by value (no pointer word for the nested field).
        use easy_lang_mir::ir::*;
        let types = alloc::vec![
            easy_lang_ir::TypeDef { id: 0, name: String::from("Inner"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("v"), easy_lang_ir::TyRef::Scalar(Ty::I64))], methods: Vec::new(), is_ref: true },
            easy_lang_ir::TypeDef { id: 1, name: String::from("Outer"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("tag"), easy_lang_ir::TyRef::Scalar(Ty::I64)), (String::from("inner"), easy_lang_ir::TyRef::Named(0))], methods: Vec::new(), is_ref: true },
        ];
        let mut idf = MFunc { name: String::from("id"), param_tys: alloc::vec![MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64], blocks: Vec::new() };
        idf.blocks.push(MBlock { params: alloc::vec![0], insts: Vec::new(), term: MTerm::Ret { val: 0 } });
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 4], blocks: Vec::new() };
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut n1 = alloc::collections::BTreeMap::new();
        n1.insert(0u32, String::from("agg:Outer"));
        notes.insert(1u16, n1);
        let mut n0 = alloc::collections::BTreeMap::new();
        n0.insert(2u32, String::from("agg:Outer"));
        notes.insert(0u16, n0);
        let insts = alloc::vec![
            MInst::Call { dst: Some(3), callee: Callee::Direct(1), args: alloc::vec![2] },
            MInst::Const { dst: 1, ty: MTy::I64, val: 0 },
        ];
        mainf.blocks.push(MBlock { params: Vec::new(), insts, term: MTerm::Ret { val: 1 } });
        let prog = MProgram { funcs: alloc::vec![mainf, idf], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("tag"), String::from("inner"), String::from("v")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm nested by value");
        assert!(ir.contains("%struct.Outer = type { i64, %struct.Inner }"), "nested aggregate inlined by value; IR header:\n{}", ir.lines().take(30).collect::<std::vec::Vec<_>>().join("\n"));
        assert!(ir.contains("define %struct.Outer @f1(%struct.Outer %p0)"), "nested aggregate passed/returned by value");
        assert!(ir.contains("call %struct.Outer @f1(%struct.Outer %cagg0"), "call passes nested aggregate by value");
        let dir = format!("/tmp/ebllvm_nestbyval_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on nested by-value IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
        let o = std::process::Command::new(&bin).output().unwrap();
        assert!(o.status.success(), "nested by-value binary failed");
    }

    #[test]
    fn llvm_nested_field_access_chained_gep() {
        // Nested field access through an inline nested aggregate: `Outer.inner.v` where `inner`
        // is `Inner { v: i64 }`. The first load yields a handle to the nested aggregate (type
        // `Inner`, path `[1]`); the subsequent field read lowers as a chained GEP through
        // `%struct.Outer` field 1 then `%struct.Inner` field 0.
        use easy_lang_mir::ir::*;
        let types = alloc::vec![
            easy_lang_ir::TypeDef { id: 0, name: String::from("Inner"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("v"), easy_lang_ir::TyRef::Scalar(Ty::I64))], methods: Vec::new(), is_ref: true },
            easy_lang_ir::TypeDef { id: 1, name: String::from("Outer"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("tag"), easy_lang_ir::TyRef::Scalar(Ty::I64)), (String::from("inner"), easy_lang_ir::TyRef::Named(0))], methods: Vec::new(), is_ref: true },
        ];
        // get(o: Outer): r1 = cast o -> ptr; r2 = const 3 (field 1 + 2); r3 = gep r1,r2; r4 = load r3
        // (inner handle); r5 = cast r4 -> ptr; r6 = const 2 (field 0 + 2); r7 = gep r5,r6; r8 = load r7; ret r8.
        let mut getf = MFunc { name: String::from("get"), param_tys: alloc::vec![MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 10], blocks: Vec::new() };
        getf.regs[1] = MTy::Ptr; getf.regs[3] = MTy::Ptr; getf.regs[5] = MTy::Ptr; getf.regs[7] = MTy::Ptr;
        let insts = alloc::vec![
            MInst::Cast { dst: 1, from: MTy::I64, to: MTy::Ptr, src: 0 },
            MInst::Const { dst: 2, ty: MTy::I64, val: 3 },
            MInst::Gep { dst: 3, base: 1, idx: 2, scale: 8 },
            MInst::Load { dst: 4, ty: MTy::I64, addr: 3 },
            MInst::Cast { dst: 5, from: MTy::I64, to: MTy::Ptr, src: 4 },
            MInst::Const { dst: 6, ty: MTy::I64, val: 2 },
            MInst::Gep { dst: 7, base: 5, idx: 6, scale: 8 },
            MInst::Load { dst: 8, ty: MTy::I64, addr: 7 },
        ];
        getf.blocks.push(MBlock { params: alloc::vec![0], insts, term: MTerm::Ret { val: 8 } });
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 2], blocks: Vec::new() };
        mainf.blocks.push(MBlock { params: Vec::new(), insts: alloc::vec![MInst::Const { dst: 0, ty: MTy::I64, val: 0 }], term: MTerm::Ret { val: 0 } });
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut gn = alloc::collections::BTreeMap::new();
        gn.insert(0u32, String::from("agg:Outer"));
        notes.insert(1u16, gn);
        let prog = MProgram { funcs: alloc::vec![mainf, getf], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("tag"), String::from("inner"), String::from("v")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm nested field access");
        assert!(ir.contains("define i64 @f1(%struct.Outer %p0)"), "outer aggregate passed by value; IR:\n{}", ir);
        assert!(ir.contains("getelementptr inbounds %struct.Outer, ptr %agg0, i32 0, i32 1"), "first level GEP selects inner (field 1); IR:\n{}", ir);
        assert!(ir.contains("getelementptr inbounds %struct.Inner, ptr %sfp7_0, i32 0, i32 0"), "second level GEP selects Inner.v (field 0); IR:\n{}", ir);
        let dir = format!("/tmp/ebllvm_nestfield_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on nested field IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
    }

    #[test]
    fn llvm_nested_aggregate_store_by_value() {
        // Storing one aggregate into a nested inline aggregate field (`o.inner = inner`): the
        // nested field is written by loading the source aggregate's whole `%struct.Inner` slot
        // (by value), not by storing an i64 handle word.
        use easy_lang_mir::ir::*;
        let types = alloc::vec![
            easy_lang_ir::TypeDef { id: 0, name: String::from("Inner"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("v"), easy_lang_ir::TyRef::Scalar(Ty::I64))], methods: Vec::new(), is_ref: true },
            easy_lang_ir::TypeDef { id: 1, name: String::from("Outer"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("tag"), easy_lang_ir::TyRef::Scalar(Ty::I64)), (String::from("inner"), easy_lang_ir::TyRef::Named(0))], methods: Vec::new(), is_ref: true },
        ];
        // make(o: Outer, i: Inner) { o.inner = i; return o }  -> regs: 0=o, 1=i
        let mut mk = MFunc { name: String::from("set"), param_tys: alloc::vec![MTy::I64, MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 8], blocks: Vec::new() };
        mk.regs[2] = MTy::Ptr; mk.regs[4] = MTy::Ptr;
        let insts = alloc::vec![
            MInst::Cast { dst: 2, from: MTy::I64, to: MTy::Ptr, src: 0 },
            MInst::Const { dst: 3, ty: MTy::I64, val: 3 },
            MInst::Gep { dst: 4, base: 2, idx: 3, scale: 8 },
            MInst::Store { ty: MTy::I64, addr: 4, val: 1 },
        ];
        mk.blocks.push(MBlock { params: alloc::vec![0, 1], insts, term: MTerm::Ret { val: 0 } });
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 2], blocks: Vec::new() };
        mainf.blocks.push(MBlock { params: Vec::new(), insts: alloc::vec![MInst::Const { dst: 0, ty: MTy::I64, val: 0 }], term: MTerm::Ret { val: 0 } });
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut sn = alloc::collections::BTreeMap::new();
        sn.insert(0u32, String::from("agg:Outer"));
        sn.insert(1u32, String::from("agg:Inner"));
        notes.insert(1u16, sn);
        let prog = MProgram { funcs: alloc::vec![mainf, mk], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("tag"), String::from("inner"), String::from("v")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm nested aggregate store");
        // Both aggregates arrive by value as `%struct.*` parameters.
        assert!(ir.contains("%struct.Outer %p0") && ir.contains("%struct.Inner %p1"), "aggregate params by value; IR:\n{}", ir);
        // The nested field store copies `%struct.Inner` from the source aggregate slot.
        assert!(ir.contains("load %struct.Inner, ptr %agg1"), "nested field store loads source %struct.Inner by value; IR:\n{}", ir);
        assert!(ir.contains("store %struct.Inner %sfs"), "nested field store writes %struct.Inner; IR:\n{}", ir);
        let dir = format!("/tmp/ebllvm_neststore_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on nested store IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
    }

    #[test]
    fn llvm_nested_objget_pointer_word_unified_with_by_value_layout() {
        // Unified object model: the frontend emits nested aggregate fields as `TyRef::Named`,
        // and an `ObjGet` of a nested aggregate yields an i64 handle that LLVM lowers as the
        // address of the nested field *inside* the enclosing by-value `%struct.Outer` (no copy).
        // A following `ObjGet` on that handle (`o.inner.v`) becomes a chained GEP from the root
        // aggregate. The model must produce the same result as the runtime's pointer-word layout.
        use easy_lang_mir::ir::*;
        let types = alloc::vec![
            easy_lang_ir::TypeDef { id: 0, name: String::from("Inner"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("v"), easy_lang_ir::TyRef::Scalar(Ty::I64))], methods: Vec::new(), is_ref: true },
            easy_lang_ir::TypeDef { id: 1, name: String::from("Outer"), kind: easy_lang_ir::TypeKind::Struct, base: None, ifaces: Vec::new(),
                fields: alloc::vec![(String::from("tag"), easy_lang_ir::TyRef::Scalar(Ty::I64)), (String::from("inner"), easy_lang_ir::TyRef::Named(0))], methods: Vec::new(), is_ref: true },
        ];
        // get(o: Outer): load o.inner (handle), then load handle.v.
        let mut getf = MFunc { name: String::from("get"), param_tys: alloc::vec![MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 10], blocks: Vec::new() };
        getf.regs[1] = MTy::Ptr; getf.regs[3] = MTy::Ptr; getf.regs[5] = MTy::Ptr; getf.regs[7] = MTy::Ptr;
        let insts = alloc::vec![
            MInst::Cast { dst: 1, from: MTy::I64, to: MTy::Ptr, src: 0 },
            MInst::Const { dst: 2, ty: MTy::I64, val: 3 },
            MInst::Gep { dst: 3, base: 1, idx: 2, scale: 8 },
            MInst::Load { dst: 4, ty: MTy::I64, addr: 3 },
            MInst::Cast { dst: 5, from: MTy::I64, to: MTy::Ptr, src: 4 },
            MInst::Const { dst: 6, ty: MTy::I64, val: 2 },
            MInst::Gep { dst: 7, base: 5, idx: 6, scale: 8 },
            MInst::Load { dst: 8, ty: MTy::I64, addr: 7 },
        ];
        getf.blocks.push(MBlock { params: alloc::vec![0], insts, term: MTerm::Ret { val: 8 } });
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 2], blocks: Vec::new() };
        mainf.blocks.push(MBlock { params: Vec::new(), insts: alloc::vec![MInst::Const { dst: 0, ty: MTy::I64, val: 0 }], term: MTerm::Ret { val: 0 } });
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut gn = alloc::collections::BTreeMap::new();
        gn.insert(0u32, String::from("agg:Outer"));
        gn.insert(4u32, String::from("agg:Inner")); // the nested handle note names only the field's type
        notes.insert(1u16, gn);
        let prog = MProgram { funcs: alloc::vec![mainf, getf], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("tag"), String::from("inner"), String::from("v")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm unified nested ObjGet");
        assert!(ir.contains("%struct.Outer = type { i64, %struct.Inner }"), "nested field is inlined by value; IR:\n{}", ir);
        // The nested handle is the address of `Outer.inner`, not a copied temporary slot.
        assert!(!ir.contains("alloca %struct.Inner"), "no copy slot for the nested handle; IR:\n{}", ir);
        assert!(ir.contains("getelementptr inbounds %struct.Outer, ptr %agg0, i32 0, i32 1"), "first GEP selects inner");
        assert!(ir.contains("getelementptr inbounds %struct.Inner, ptr %sfp7_0, i32 0, i32 0"), "chained GEP selects Inner.v; IR:\n{}", ir);
        let dir = format!("/tmp/ebllvm_objget_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on unified ObjGet IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
    }

    #[test]
    fn llvm_nested_named_aggregate_layout() {
        // Nested named aggregate field: an outer struct `Outer` has a `inner` field typed by a
        // named `Inner` TypeDef (`TyRef::Named(1)`). The typed layout emits `%struct.Outer` with
        // a `%struct.Inner*` field (cross-function/nested references stay typed) and the backend
        // lowers field access through typed GEP.
        let mut f = FnBuilder::new("main", &[]);
        let a = f.const_i64(42);
        let d = f.const_f64(1.25);
        let rec = f.new_rec(&[("tag", a), ("inner", d)]);
        let t = f.field_get(rec, "tag");
        f.print(t);
        let inner = f.field_get(rec, "inner");
        f.print(inner);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let mut p = pb.build().unwrap();
        p.types.push(easy_lang_ir::TypeDef {
            id: 0, name: String::from("Outer"), kind: easy_lang_ir::TypeKind::Struct,
            base: None, ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("tag"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
                (String::from("inner"), easy_lang_ir::TyRef::Named(1)),
            ],
            methods: Vec::new(), is_ref: true,
        });
        p.types.push(easy_lang_ir::TypeDef {
            id: 1, name: String::from("Inner"), kind: easy_lang_ir::TypeKind::Struct,
            base: None, ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("v"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
            ],
            methods: Vec::new(), is_ref: true,
        });
        let m = easy_lang_mir::lower_program(&p).expect("lower nested aggregate");
        let ir = crate::mir_llvm::compile_llvm(&m).expect("llvm nested aggregate");
        assert!(ir.contains("%struct.Outer = type { i64, %struct.Inner }"), "nested named field inlined as %struct.Inner; IR header:\n{}", ir.lines().take(30).collect::<std::vec::Vec<_>>().join("\n"));
        assert!(ir.contains("%struct.Inner = type { i64 }"), "nested type layout emitted");
        assert!(ir.contains("getelementptr inbounds %struct.Outer, ptr %agg"), "outer typed GEP");
        let dir = format!("/tmp/ebllvm_nested_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on nested aggregate: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
        let o = std::process::Command::new(&bin).output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        let lines: std::vec::Vec<&str> = out.trim().lines().collect();
        assert_eq!(lines[0], "42", "outer i64 field");
    }

    #[test]
    fn llvm_reg_note_typed_aggregate_param() {
        // Register-level semantic type notes (`MProgram::reg_notes`): `id(P p) -> P` receives a
        // struct parameter it never field-accesses; the note `agg:P` on the parameter register
        // still types the parameter as `%struct.P` by value and the return as `%struct.P`.
        use easy_lang_mir::ir::*;
        let types = alloc::vec![easy_lang_ir::TypeDef {
            id: 0, name: String::from("P"), kind: easy_lang_ir::TypeKind::Struct,
            base: None, ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("x"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
                (String::from("y"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
            ],
            methods: Vec::new(), is_ref: true,
        }];
        // id(p: P) -> P: returns the parameter unchanged (no field access at all).
        let mut id = MFunc { name: String::from("id"), param_tys: alloc::vec![MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64], blocks: Vec::new() };
        id.blocks.push(MBlock { params: alloc::vec![0], insts: Vec::new(), term: MTerm::Ret { val: 0 } });
        // main: build a P with x=11, y=22 via Alloc + Gep/Store, call id(p), read x+y of the
        // returned aggregate.
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 16], blocks: Vec::new() };
        let mut ai = alloc::vec![
            MInst::Const { dst: 1, ty: MTy::I64, val: 32 },
            MInst::Call { dst: Some(2), callee: Callee::Runtime(Rt::Alloc), args: alloc::vec![1] },
            MInst::Cast { dst: 3, from: MTy::I64, to: MTy::Ptr, src: 2 },
            MInst::Const { dst: 4, ty: MTy::I64, val: 2 },
            MInst::Store { ty: MTy::I64, addr: 3, val: 4 },
        ];
        // x at word 2
        ai.push(MInst::Cast { dst: 5, from: MTy::I64, to: MTy::Ptr, src: 2 });
        ai.push(MInst::Const { dst: 6, ty: MTy::I64, val: 2 });
        ai.push(MInst::Gep { dst: 7, base: 5, idx: 6, scale: 8 });
        ai.push(MInst::Const { dst: 8, ty: MTy::I64, val: 11 });
        ai.push(MInst::Store { ty: MTy::I64, addr: 7, val: 8 });
        // y at word 3
        ai.push(MInst::Cast { dst: 9, from: MTy::I64, to: MTy::Ptr, src: 2 });
        ai.push(MInst::Const { dst: 10, ty: MTy::I64, val: 3 });
        ai.push(MInst::Gep { dst: 11, base: 9, idx: 10, scale: 8 });
        ai.push(MInst::Const { dst: 12, ty: MTy::I64, val: 22 });
        ai.push(MInst::Store { ty: MTy::I64, addr: 11, val: 12 });
        // p = id(p)
        ai.push(MInst::Call { dst: Some(13), callee: Callee::Direct(1), args: alloc::vec![2] });
        // sum returned aggregate fields (x at word 2, y at word 3) with fresh registers.
        mainf.regs.resize(24, MTy::I64);
        ai.push(MInst::Cast { dst: 16, from: MTy::I64, to: MTy::Ptr, src: 13 });
        ai.push(MInst::Const { dst: 17, ty: MTy::I64, val: 2 });
        ai.push(MInst::Gep { dst: 18, base: 16, idx: 17, scale: 8 });
        ai.push(MInst::Load { dst: 19, ty: MTy::I64, addr: 18 });
        ai.push(MInst::Cast { dst: 20, from: MTy::I64, to: MTy::Ptr, src: 13 });
        ai.push(MInst::Const { dst: 21, ty: MTy::I64, val: 3 });
        ai.push(MInst::Gep { dst: 22, base: 20, idx: 21, scale: 8 });
        ai.push(MInst::Load { dst: 23, ty: MTy::I64, addr: 22 });
        ai.push(MInst::Bin { dst: 14, op: MBin::Add, ty: MTy::I64, a: 19, b: 23 });
        ai.push(MInst::Call { dst: None, callee: Callee::Runtime(Rt::PrintI64), args: alloc::vec![14] });
        ai.push(MInst::Const { dst: 15, ty: MTy::I64, val: 0 });
        mainf.blocks.push(MBlock { params: Vec::new(), insts: ai, term: MTerm::Ret { val: 15 } });
        // The semantic note on id's parameter register (0) and return register (0).
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut idnotes = alloc::collections::BTreeMap::new();
        idnotes.insert(0u32, String::from("agg:P"));
        notes.insert(1u16, idnotes);
        let prog = MProgram { funcs: alloc::vec![mainf, id], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("x"), String::from("y")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm reg-note typed param");
        assert!(ir.contains("define %struct.P @f1(%struct.P %p0)"), "note-typed parameter and return must be %struct.P by value; IR:\n{}", ir);
        assert!(ir.contains("call %struct.P @f1(%struct.P %cagg0"), "call must pass %struct.P by value; IR:\n{}", ir);
        let dir = format!("/tmp/ebllvm_note_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on reg-note aggregate IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
        let o = std::process::Command::new(&bin).output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        assert_eq!(out.trim(), "33", "x+y of the aggregate returned through id: {out:?}");
        // MIR propagation: IR `Func::param_types` becomes `MProgram::reg_notes` (`agg:<Type>`).
        let mut pb = ProgramBuilder::new();
        let mut main_b = FnBuilder::new("main", &[]);
        let z = main_b.const_i64(0);
        main_b.ret(z);
        let mut sum_b = FnBuilder::new("sum", &[("p", Ty::I64)]);
        let x = sum_b.load("p").unwrap();
        sum_b.ret(x);
        pb.add(main_b.finish());
        pb.add(sum_b.finish());
        let mut ip = pb.build().unwrap();
        ip.types = prog.types.clone();
        ip.funcs[1].param_types = alloc::vec![String::from("P")];
        let mm = easy_lang_mir::lower_program(&ip).expect("lower param_types program");
        assert_eq!(mm.reg_notes.get(&1).and_then(|m| m.get(&0)).map(|s| s.as_str()), Some("agg:P"), "IR Func::param_types must propagate into MIR reg_notes");
    }

    #[test]
    fn llvm_local_reg_note_typed_aggregate() {
        // Register-level semantic type note on a *local* register (`agg:P` on a non-parameter
        // register, e.g. a local aggregate variable): it gets its own `%agg` SROA slot and is
        // passed by value as `%struct.P` at the call site even without field access.
        use easy_lang_mir::ir::*;
        let types = alloc::vec![easy_lang_ir::TypeDef {
            id: 0, name: String::from("P"), kind: easy_lang_ir::TypeKind::Struct,
            base: None, ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("x"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
                (String::from("y"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
            ],
            methods: Vec::new(), is_ref: true,
        }];
        // id(p: P) -> P : returns parameter unchanged (note on param 0).
        let mut id = MFunc { name: String::from("id"), param_tys: alloc::vec![MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64], blocks: Vec::new() };
        id.blocks.push(MBlock { params: alloc::vec![0], insts: Vec::new(), term: MTerm::Ret { val: 0 } });
        // main: a local register (r2) noted `agg:P` (filled by a callee), then passed to id.
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 8], blocks: Vec::new() };
        let insts = alloc::vec![
            // r2 is a local register noted `agg:P` (its %agg2 slot is zero-initialised); passing it
            // to id must lower to a by-value `%struct.P` argument.
            MInst::Call { dst: Some(3), callee: Callee::Direct(1), args: alloc::vec![2] },
            MInst::Const { dst: 4, ty: MTy::I64, val: 0 },
        ];
        mainf.blocks.push(MBlock { params: Vec::new(), insts, term: MTerm::Ret { val: 4 } });
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut idnotes = alloc::collections::BTreeMap::new();
        idnotes.insert(0u32, String::from("agg:P"));
        notes.insert(1u16, idnotes);
        let mut mainnotes = alloc::collections::BTreeMap::new();
        mainnotes.insert(2u32, String::from("agg:P"));
        notes.insert(0u16, mainnotes);
        let prog = MProgram { funcs: alloc::vec![mainf, id], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("x"), String::from("y")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm local note aggregate");
        assert!(ir.contains("%agg2 = alloca %struct.P"), "local noted register must get a %struct.P SROA slot; IR:\n{}", ir);
        assert!(ir.contains("call %struct.P @f1(%struct.P %cagg0"), "local noted aggregate passed by value; IR:\n{}", ir);
        let dir = format!("/tmp/ebllvm_localnote_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on local-note aggregate IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
    }

    #[test]
    fn llvm_auto_field_access_from_agg_note_and_gep() {
        // Automatic typed field access: a parameter noted `agg:P` (as MIR lowering now emits from
        // `Func::param_types` / field writes) plus a `Gep(base, field+2)` Load is lowered through
        // `%struct.P` with the layout field type — no hand-written `field:` note required.
        use easy_lang_mir::ir::*;
        let types = alloc::vec![easy_lang_ir::TypeDef {
            id: 0, name: String::from("P"), kind: easy_lang_ir::TypeKind::Struct,
            base: None, ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("x"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
                (String::from("y"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
            ],
            methods: Vec::new(), is_ref: true,
        }];
        // sum(p: P): r1 = cast p to ptr; r2 = const 3 (field 1 + 2); r3 = gep r1, r2; r4 = load r3; ret r4.
        let mut sum = MFunc { name: String::from("sum"), param_tys: alloc::vec![MTy::I64], ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 6], blocks: Vec::new() };
        sum.regs[3] = MTy::Ptr;
        let insts = alloc::vec![
            MInst::Cast { dst: 1, from: MTy::I64, to: MTy::Ptr, src: 0 },
            MInst::Const { dst: 2, ty: MTy::I64, val: 3 },
            MInst::Gep { dst: 3, base: 1, idx: 2, scale: 8 },
            MInst::Load { dst: 4, ty: MTy::I64, addr: 3 },
        ];
        sum.blocks.push(MBlock { params: alloc::vec![0], insts, term: MTerm::Ret { val: 4 } });
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 2], blocks: Vec::new() };
        mainf.blocks.push(MBlock { params: Vec::new(), insts: alloc::vec![MInst::Const { dst: 0, ty: MTy::I64, val: 0 }], term: MTerm::Ret { val: 0 } });
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut sn = alloc::collections::BTreeMap::new();
        sn.insert(0u32, String::from("agg:P"));
        notes.insert(1u16, sn);
        let mut tf: alloc::collections::BTreeMap<String, alloc::collections::BTreeMap<String, String>> = alloc::collections::BTreeMap::new();
        let mut pm = alloc::collections::BTreeMap::new();
        pm.insert(String::from("x"), String::from("i64"));
        pm.insert(String::from("y"), String::from("i64"));
        tf.insert(String::from("P"), pm);
        let prog = MProgram { funcs: alloc::vec![mainf, sum], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("x"), String::from("y")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: tf };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm auto field access");
        assert!(ir.contains("define i64 @f1(%struct.P %p0)"), "agg-note parameter passed by value");
        assert!(ir.contains("getelementptr inbounds %struct.P, ptr %agg0, i32 0, i32 1"), "Gep Load lowered through %struct.P field 1; IR:\n{}", ir);
        assert!(ir.contains("load i64, ptr %sfp"), "typed i64 field load");
        let dir = format!("/tmp/ebllvm_autofield_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on auto-field IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
    }

    #[test]
    fn llvm_field_note_typed_sroa_access() {
        // Field-level semantic type notes: a Load whose address register carries
        // `field:P.y:double` is lowered through `%struct.P` at field 1 with a typed `load double`,
        // even though the aggregate base is only a noted local register (`agg:P`), not a local
        // allocation with Gep/Store patterns.
        use easy_lang_mir::ir::*;
        let types = alloc::vec![easy_lang_ir::TypeDef {
            id: 0, name: String::from("P"), kind: easy_lang_ir::TypeKind::Struct,
            base: None, ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("x"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
                (String::from("y"), easy_lang_ir::TyRef::Scalar(Ty::F64)),
            ],
            methods: Vec::new(), is_ref: true,
        }];
        let mut mainf = MFunc { name: String::from("main"), param_tys: Vec::new(), ret_ty: MTy::I64, regs: alloc::vec![MTy::I64; 6], blocks: Vec::new() };
        // r1 = aggregate base (noted agg:P); r2 = field address (noted field:P.y:double);
        // load from r2 -> r3 (i64 slot; fptosi of the double), print r3.
        let insts = alloc::vec![
            MInst::Load { dst: 3, ty: MTy::F64, addr: 2 },
            MInst::Call { dst: None, callee: Callee::Runtime(Rt::PrintI64), args: alloc::vec![3] },
            MInst::Const { dst: 4, ty: MTy::I64, val: 0 },
        ];
        mainf.blocks.push(MBlock { params: Vec::new(), insts, term: MTerm::Ret { val: 4 } });
        let mut notes: alloc::collections::BTreeMap<u16, alloc::collections::BTreeMap<u32, String>> = alloc::collections::BTreeMap::new();
        let mut mn = alloc::collections::BTreeMap::new();
        mn.insert(1u32, String::from("agg:P"));
        mn.insert(2u32, String::from("field:P.y:double"));
        notes.insert(0u16, mn);
        let prog = MProgram { funcs: alloc::vec![mainf], entry: 0, globals: Vec::new(), exports: Vec::new(), fields: alloc::vec![String::from("x"), String::from("y")], types, extern_sigs: alloc::collections::BTreeMap::new(), memory: easy_lang_ir::MemoryKind::default(), reg_notes: notes, mem_info: alloc::collections::BTreeMap::new(), default_args: alloc::collections::BTreeMap::new(), type_fields: alloc::collections::BTreeMap::new() };
        let ir = crate::mir_llvm::compile_llvm(&prog).expect("llvm field note access");
        assert!(ir.contains("getelementptr inbounds %struct.P, ptr %agg1, i32 0, i32 1"), "field note must select field 1 of %struct.P; IR:\n{}", ir);
        assert!(ir.contains("load double, ptr %sfp"), "field note double type must load as double; IR:\n{}", ir);
        assert!(ir.contains("%agg1 = alloca %struct.P"), "base register must get a %struct.P slot");
        let dir = format!("/tmp/ebllvm_fieldnote_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on field-note IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
    }

    #[test]
    fn llvm_typed_aggregate_sroa_layout() {
        // Typed aggregate lowering driven by IR `p.types` metadata: a struct with i64 + double
        // fields is laid out as a native LLVM `%struct.P` and field access uses typed
        // `getelementptr { i64, double }` (SROA-friendly) instead of generic word offsets.
        let mut f = FnBuilder::new("main", &[]);
        let a = f.const_i64(7);
        let d = f.const_f64(2.5);
        let rec = f.new_rec(&[("x", a), ("ratio", d)]);
        let x = f.field_get(rec, "x");
        f.print(x);
        let ratio = f.field_get(rec, "ratio");
        f.print(ratio);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let mut p = pb.build().unwrap();
        // Declare the aggregate type metadata (frontends emit this from source structs).
        p.types.push(easy_lang_ir::TypeDef {
            id: 0,
            name: String::from("P"),
            kind: easy_lang_ir::TypeKind::Struct,
            base: None,
            ifaces: Vec::new(),
            fields: alloc::vec![
                (String::from("x"), easy_lang_ir::TyRef::Scalar(Ty::I64)),
                (String::from("ratio"), easy_lang_ir::TyRef::Scalar(Ty::F64)),
            ],
            methods: Vec::new(),
            is_ref: true,
        });
        let m = easy_lang_mir::lower_program(&p).expect("lower typed aggregate");
        assert_eq!(m.fields, alloc::vec![String::from("x"), String::from("ratio")], "field table must be preserved");
        let ir = crate::mir_llvm::compile_llvm(&m).expect("llvm typed aggregate");
        assert!(ir.contains("%struct.P = type { i64, double }"), "named LLVM struct type with metadata layout; got:\n{}", ir.lines().take(40).collect::<Vec<_>>().join("\n"));
        assert!(ir.contains("getelementptr inbounds %struct.P, ptr %agg"), "typed field access must go through %struct.P SROA slots");
        assert!(ir.contains("load double, ptr"), "double field must load with a typed double load");
        // Execute it through clang to verify the typed SROA output.
        let dir = format!("/tmp/ebllvm_sroa_{}", std::process::id());
        std::fs::create_dir_all(&dir).unwrap();
        let ll = format!("{dir}/a.ll");
        std::fs::write(&ll, &ir).unwrap();
        let bin = format!("{dir}/a.out");
        let c = std::process::Command::new("clang").args(["-O1", "-Wno-override-module", &ll, "-o", &bin]).output().unwrap();
        assert!(c.status.success(), "clang failed on typed aggregate IR: {}\n{}", String::from_utf8_lossy(&c.stderr), ir);
        let o = std::process::Command::new(&bin).output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        let lines: std::vec::Vec<&str> = out.trim().lines().collect();
        assert_eq!(lines.len(), 2, "typed sroa output: {out:?}");
        assert_eq!(lines[0], "7", "i64 field");
        // The MIR register file types every non-float slot as i64, so printing a double field
        // truncates at the print boundary (`PrintVal` receives the i64 register); the typed
        // SROA path itself stores/loads the field as `double` (verified on the IR below).
        assert_eq!(lines[1], "2", "double field (truncated by i64 print slot): {}", lines[1]);
        assert!(ir.contains("store double"), "double field must be stored as double");
        assert!(ir.contains("load double, ptr %sfp"), "double field load must use a typed double load");
    }

    #[test]
    fn llvm_record_aggregate_fields() {
        // MIR record layout (`NewRec` + `FieldGet`/`FieldSet`) is a self-describing block
        // `[magic][meta_ptr][field0 @16][field1 @24]...`; the LLVM backend lowers it through its
        // generic memory model (`Alloc`/`Gep`/`Load`/`Store`), reading and updating named fields.
        let mut f = FnBuilder::new("main", &[]);
        let a = f.const_i64(3);
        let b = f.const_i64(4);
        let rec = f.new_rec(&[("x", a), ("y", b)]);
        let x = f.field_get(rec, "x");
        let y = f.field_get(rec, "y");
        let sum = f.bin(BinOp::Add, x, y);
        f.print(sum);
        let newy = f.const_i64(10);
        let rec2 = f.field_set(rec, "y", newy);
        let y2 = f.field_get(rec2, "y");
        f.print(y2);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "recfields");
        assert_eq!(out.trim(), "7\n10", "llvm record aggregate field access/update");
    }

    #[test]
    fn llvm_prints_string_literal() {
        let mut f = FnBuilder::new("main", &[]);
        let s = f.const_str("hello");
        f.print(s);
        let z = f.const_i64(0);
        f.ret(z);
        let mut pb = ProgramBuilder::new();
        pb.add(f.finish());
        let p = pb.build().unwrap();
        let out = run_via_clang(&p, "str");
        assert_eq!(out.trim(), "hello", "llvm backend string print");
    }
}
