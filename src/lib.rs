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
