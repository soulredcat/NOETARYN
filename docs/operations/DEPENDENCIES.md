# Third-party dependencies (Rust workspace)

Generated offline from `cargo metadata` over the exact versions pinned in `Cargo.lock`. Every crate was resolved from the local Cargo cache; nothing was downloaded. Regenerate after any `Cargo.lock` change. `python3 -I tools/checks/licenses.py` fails while this inventory is out of date, or when any package's license is not on the compatible list.

Total third-party packages: 111. All licenses are permissive (MIT, Apache-2.0, BSD-style, ISC, Zlib, Unicode-3.0, BSL-1.0, Unlicense); no copyleft license is present.

## Direct dependencies

| Crate | Version | License | Purpose |
|---|---|---|---|
| clap | 4.6.9 | MIT OR Apache-2.0 | command-line parsing |
| cudarc | 0.19.10 | MIT OR Apache-2.0 | CUDA driver, NVRTC, cuBLAS and cuBLASLt bindings (libraries loaded at run time) |
| getrandom | 0.4.4 | MIT OR Apache-2.0 | operating-system randomness for the evaluator's exam seeds |
| libc | 0.2.191 | MIT OR Apache-2.0 | renameat2, flock, posix_fadvise, getrusage, umask, geteuid |
| memmap2 | 0.9.11 | MIT OR Apache-2.0 | read-only mappings of verified CAS objects (token shards read by training) |
| serde | 1.0.230 | MIT OR Apache-2.0 | serialization framework |
| serde_json | 1.0.157 | MIT OR Apache-2.0 | JSON parsing and output |
| sha2 | 0.11.3 | MIT OR Apache-2.0 | SHA-256 (RustCrypto; SHA-NI detected at runtime) |
| tempfile | 3.27.0 | MIT OR Apache-2.0 | scratch directories (tests, benchmark, ephemeral clusters); signature files for OpenSSH verification |
| thiserror | 2.0.21 | MIT OR Apache-2.0 | error types |
| tokio | 1.54.1 | MIT | async runtime for the catalog client |
| tokio-postgres | 0.7.18 | MIT OR Apache-2.0 | PostgreSQL wire protocol client |
| flate2 | 1.1.11 | MIT OR Apache-2.0 | streaming gzip dialogue input |
| quick-xml | 0.41.0 | MIT | streaming XML page parsing |
| rayon | 1.12.0 | MIT OR Apache-2.0 | ordered CPU-parallel ingestion and compression |
| zstd | 0.14.3 | BSD-3-Clause | Zstandard frame compression and decoding for CAS representations |

## Full closure

| Crate | Version | License |
|---|---|---|
| adler2 | 2.0.1 | 0BSD OR MIT OR Apache-2.0 |
| anstream | 1.0.0 | MIT OR Apache-2.0 |
| anstyle | 1.0.14 | MIT OR Apache-2.0 |
| anstyle-parse | 1.0.0 | MIT OR Apache-2.0 |
| anstyle-query | 1.1.5 | MIT OR Apache-2.0 |
| async-trait | 0.1.92 | MIT OR Apache-2.0 |
| base64 | 0.22.1 | MIT OR Apache-2.0 |
| bitflags | 2.13.2 | MIT OR Apache-2.0 |
| block-buffer | 0.12.1 | MIT OR Apache-2.0 |
| byteorder | 1.5.0 | Unlicense OR MIT |
| bytes | 1.12.2 | MIT |
| cc | 1.14.0 | MIT OR Apache-2.0 |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 |
| chacha20 | 0.10.2 | MIT OR Apache-2.0 |
| clap | 4.6.9 | MIT OR Apache-2.0 |
| clap_builder | 4.6.7 | MIT OR Apache-2.0 |
| clap_derive | 4.6.9 | MIT OR Apache-2.0 |
| clap_lex | 1.1.2 | MIT OR Apache-2.0 |
| cmov | 0.5.4 | Apache-2.0 OR MIT |
| colorchoice | 1.0.5 | MIT OR Apache-2.0 |
| const-oid | 0.10.3 | Apache-2.0 OR MIT |
| cpufeatures | 0.3.1 | MIT OR Apache-2.0 |
| crc32fast | 1.5.6 | MIT OR Apache-2.0 |
| crossbeam-deque | 0.8.8 | MIT OR Apache-2.0 |
| crossbeam-epoch | 0.9.21 | MIT OR Apache-2.0 |
| crossbeam-utils | 0.8.23 | MIT OR Apache-2.0 |
| crypto-common | 0.2.2 | MIT OR Apache-2.0 |
| ctutils | 0.4.8 | Apache-2.0 OR MIT |
| cudarc | 0.19.10 | MIT OR Apache-2.0 |
| digest | 0.11.3 | MIT OR Apache-2.0 |
| either | 1.19.0 | MIT OR Apache-2.0 |
| errno | 0.3.15 | MIT OR Apache-2.0 |
| fallible-iterator | 0.2.0 | MIT/Apache-2.0 |
| fastrand | 2.5.0 | Apache-2.0 OR MIT |
| find-msvc-tools | 0.1.18 | MIT OR Apache-2.0 |
| flate2 | 1.1.11 | MIT OR Apache-2.0 |
| futures-channel | 0.3.34 | MIT OR Apache-2.0 |
| futures-core | 0.3.34 | MIT OR Apache-2.0 |
| futures-sink | 0.3.34 | MIT OR Apache-2.0 |
| futures-task | 0.3.34 | MIT OR Apache-2.0 |
| futures-util | 0.3.34 | MIT OR Apache-2.0 |
| getrandom | 0.4.4 | MIT OR Apache-2.0 |
| heck | 0.5.0 | MIT OR Apache-2.0 |
| hmac | 0.13.0 | MIT OR Apache-2.0 |
| hybrid-array | 0.4.15 | MIT OR Apache-2.0 |
| is_terminal_polyfill | 1.70.2 | MIT OR Apache-2.0 |
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| jobserver | 0.1.35 | MIT OR Apache-2.0 |
| libc | 0.2.191 | MIT OR Apache-2.0 |
| libloading | 0.9.0 | ISC |
| linux-raw-sys | 0.12.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| lock_api | 0.4.14 | MIT OR Apache-2.0 |
| log | 0.4.35 | MIT OR Apache-2.0 |
| md-5 | 0.11.0 | MIT OR Apache-2.0 |
| memchr | 2.8.4 | Unlicense OR MIT |
| memmap2 | 0.9.11 | MIT OR Apache-2.0 |
| miniz_oxide | 0.9.1 | MIT OR Zlib OR Apache-2.0 |
| mio | 1.2.5 | MIT |
| once_cell | 1.21.4 | MIT OR Apache-2.0 |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 |
| percent-encoding | 2.3.2 | MIT OR Apache-2.0 |
| phf | 0.13.1 | MIT |
| phf_shared | 0.13.1 | MIT |
| pin-project-lite | 0.2.19 | Apache-2.0 OR MIT |
| pkg-config | 0.3.34 | MIT OR Apache-2.0 |
| postgres-protocol | 0.6.12 | MIT OR Apache-2.0 |
| postgres-types | 0.2.14 | MIT OR Apache-2.0 |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 |
| quick-xml | 0.41.0 | MIT |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| rand | 0.10.4 | MIT OR Apache-2.0 |
| rand_core | 0.10.1 | MIT OR Apache-2.0 |
| rayon | 1.12.0 | MIT OR Apache-2.0 |
| rayon-core | 1.13.0 | MIT OR Apache-2.0 |
| rustix | 1.1.6 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 |
| serde | 1.0.230 | MIT OR Apache-2.0 |
| serde_core | 1.0.230 | MIT OR Apache-2.0 |
| serde_derive | 1.0.230 | MIT OR Apache-2.0 |
| serde_json | 1.0.157 | MIT OR Apache-2.0 |
| sha2 | 0.11.3 | MIT OR Apache-2.0 |
| shlex | 2.0.1 | MIT OR Apache-2.0 |
| simd-adler32 | 0.3.10 | MIT |
| siphasher | 1.0.4 | MIT OR Apache-2.0 |
| slab | 0.4.12 | MIT |
| smallvec | 1.16.6 | MIT OR Apache-2.0 |
| socket2 | 0.6.5 | MIT OR Apache-2.0 |
| stringprep | 0.1.5 | MIT/Apache-2.0 |
| strsim | 0.11.1 | MIT |
| syn | 3.0.10 | MIT OR Apache-2.0 |
| tempfile | 3.27.0 | MIT OR Apache-2.0 |
| thiserror | 2.0.21 | MIT OR Apache-2.0 |
| thiserror-impl | 2.0.21 | MIT OR Apache-2.0 |
| tinyvec | 1.13.3 | Zlib OR Apache-2.0 OR MIT |
| tokio | 1.54.1 | MIT |
| tokio-macros | 2.7.2 | MIT |
| tokio-postgres | 0.7.18 | MIT OR Apache-2.0 |
| tokio-util | 0.7.20 | MIT |
| typenum | 1.20.1 | MIT OR Apache-2.0 |
| unicode-bidi | 0.3.18 | MIT OR Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-normalization | 0.1.26 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-properties | 0.1.5 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| utf8parse | 0.2.2 | Apache-2.0 OR MIT |
| whoami | 2.1.3 | Apache-2.0 OR BSL-1.0 OR MIT |
| zlib-rs | 0.6.9 | Zlib |
| zmij | 1.0.23 | MIT |
| zstd | 0.14.3 | BSD-3-Clause |
| zstd-safe | 8.2.0 | BSD-3-Clause |
| zstd-sys | 2.1.2+zstd.1.5.7 | BSD-3-Clause |

## License compliance (NOETARYN is Apache-2.0; ADR-024)
- **Compatibility.** Every package in the closure has an SPDX expression that can be met with permissive licenses compatible with Apache-2.0 distribution (Apache-2.0, MIT, BSD-2/3-Clause, ISC, Zlib, Unicode-3.0, BSL-1.0, Unlicense). There is no copyleft license, and none is unknown or unverified.
- **Redistribution obligations.** This repository does not vendor dependencies. Cargo fetches them, under their own licenses, from crates.io using `Cargo.lock`. No binaries are distributed (`publish = false`; there are no releases). If binaries are ever distributed, they must carry the license texts and copyright notices of the bundled crates, which each crate ships in its own source package. MIT, BSD, ISC, Zlib, Unicode and BSL all require this.
- **Copyright notices.** No third-party source code is copied into this repository. The copyright notices stay in each crate's own files and are not reproduced or relicensed here.
- **Proprietary components.** The NVIDIA CUDA driver, NVRTC, cuBLAS and cuBLASLt are proprietary NVIDIA software under NVIDIA's license terms. `cudarc` loads them at run time from the system installation. They are not part of this repository, not distributed with it, and not covered by its license. The CUDA kernels in `crates/noetaryn-learn` are project source, compiled at run time by NVRTC.

## Non-Rust runtime dependencies

- PostgreSQL 18 server and client tools (`pg_dump`, `pg_restore`; `initdb`, `pg_ctl`, `createdb` for ephemeral test clusters), from the operating system packages (PostgreSQL License). Located via `$NOETARYN_PG_BINDIR` or `pg_config --bindir`.
- NVIDIA CUDA driver, NVRTC, cuBLAS and cuBLASLt (proprietary, NVIDIA license terms; cuBLASLt ships in the cuBLAS package), loaded at run time; see License compliance.
- OpenSSH `ssh-keygen` (`/usr/bin/ssh-keygen`, BSD-style license) for the independent evaluator's Ed25519 signatures (docs/evaluation/EVALUATOR.md); `sudo` for running the evaluator as its own account.
- System `/usr/bin/bzip2` decodes Wikipedia streams and compressed indexes via standard input and output. It is installed separately.
- Linux kernel interfaces: `renameat2(RENAME_NOREPLACE)` (fallback: link + unlink), `flock`, `posix_fadvise`, `/proc/self/io`, `/proc/self/clear_refs`.
- No containers, no network services other than the local PostgreSQL server.
