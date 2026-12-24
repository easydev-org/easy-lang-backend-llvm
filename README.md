# easy-lang-backend-llvm

Split component of the easy-lang compiler family. Layout on disk:

- `../easy-compiler` — core IR/MIR/runtime/CLI/specs/tests
- `../easy-lang-frontend-core` — shared frontend core + plugin SDK
- `../easy-lang-frontend-{jamo,chamo,jsomo,eramo,cimo,komo,damo}` — demo language frontends
- `../easy-lang-backend-{core,cranelift,wasm,jvm,js,clr,beam,llvm}` — backend contracts + per-target backends
- `../easy-lang-backends` — backend registry aggregator (`default_set` / `compile_to`)

Build: `cargo build --release` (or `--target wasm32-unknown-unknown` for frontends).
