# Environment setup notes

The complete default v0.1.9 installation, dependency setup, startup and
first test are documented in [the README](../README.md#installation-and-startup).
Follow that procedure on a fresh machine. This companion preserves the
optional Buddy v0.1.8 setup and additional environment and review notes.
The locked versions are in
[config/toolchain-lock.json](../config/toolchain-lock.json).

## 1. Optional Buddy v0.1.8 compatibility combination

Use the workspace variables prepared in the README. Install only if the
compatibility combination is required; keep the default v0.1.9 installation.
The same test and gem5 environments, locked Ruyi revision and GNU toolchain
apply.

For the separately registered v0.1.8 compatibility combination, use the
[Buddy v0.1.8 release](https://github.com/buddy-compiler/buddy-mlir/releases/tag/release%2Fv0.1.8).
Install its corresponding files without replacing v0.1.9:

```bash
(
  set -euo pipefail
  cd "$AME_TOOLCHAIN_ROOT"
  BUDDY_ARCHIVE=buddy-0.1.8-cp312-abi3-manylinux_2_28_x86_64.tar.zst
  curl -fL --retry 3 \
    "https://github.com/buddy-compiler/buddy-mlir/releases/download/release%2Fv0.1.8/$BUDDY_ARCHIVE" \
    -o "$BUDDY_ARCHIVE"
  printf '%s  %s\n' \
    27c59f61aa587feccb7e86f946502a8230f123a66aee6ca6866a41ce02e29df1 \
    "$BUDDY_ARCHIVE" | sha256sum -c -
  mkdir -p buddy-v0.1.8
  tar --zstd -xf "$BUDDY_ARCHIVE" -C buddy-v0.1.8
  "$AME_TOOLCHAIN_ROOT/buddy-v0.1.8/bin/buddy-opt" --version
  git clone https://github.com/buddy-compiler/buddy-mlir.git buddy-mlir
  git -C buddy-mlir checkout --detach b21513e8447f98ad2589cbde6e17134e9bf7244b
  git -C buddy-mlir submodule update --init --recursive
)
```

Both source checkouts must retain their matching LLVM dependency revisions.
The original archives, source trees and installed binary directories are
separate. The default setup does not require installing both combinations.

After installation, select the compatibility combination in a clean Bash
shell from the project root:

```bash
conda activate ame-ztt-v06
source config/env.sh v0.1.8
python -m suite.cli check
python -m suite.cli preflight --run-id "setup-v018-$(date +%Y%m%d-%H%M%S-%N)"
```

Keep the original Buddy archive. Extracted tools must be directly beneath
`buddy-v0.1.8/bin/`. Preserve internal links and the matching LLVM submodule
revisions. Do not substitute system LLVM or modify the release binaries.

## 2. Paths and Python dependencies

The test environment uses [requirements.txt](../requirements.txt); the
separate `ame-gem5` environment contains Python 3.10.22 and SCons/build-side
packages. The `gdb` module comes from a Python-enabled GDB. The toolchain
root can be overridden through `AME_TOOLCHAIN_ROOT` before sourcing
`config/env.sh`; GNU is resolved from the root's parent using the locked
relative `bin_dir`. AME_gem5 remains a sibling of the project checkout.
Do not recreate a verified Conda environment or move an approved toolchain.

## 3. Build provenance and environment review

Keep the original compiler and simulator source checkouts, build logs,
CMake cache, gem5 build information, debug symbols and actual binaries.
Preflight checks the locked configuration and records the installed tools,
Python environments and original runtime. Technical execution does not
require inventing an approval or reconstructing a historical build log.

Formal review uses `GEM5_BUILD_RECORD` and `RUYI_BUILD_RECORD` for actual,
separately reviewed build records. The existing verifier
(`suite/preflight.py`, `build_record_verified`) defines the schema and
checks build-time events, the original build log, a separate review capture,
source identity, configuration and actual artifact digests. A normal
installation log is not by itself a verified build record. Do not append
later inspections to a historical build log or fabricate missing evidence.

When genuine reviewed records are available, set these variables to their
actual absolute paths before starting a new formal Run. Independent source,
environment and instruction contract approvals are separate. The report
shows the outstanding obligations; do not fill approval lists merely to
make a gate pass. See [Testing and delivery](../docs/testing_and_delivery.md).

## 4. Troubleshooting and repeat startup

For the default combination use `source config/env.sh v0.1.9`; for the
optional compatibility combination use `source config/env.sh v0.1.8`.
Select the same combination for every command relating to an existing Run.

- Missing tool or directory: check the selected root and locked paths.
- Source, build option or library mismatch: inspect the actual revisions and
  active environments before rebuilding.
- Missing official asset: restore the original and run the checksum check.
- GDB failure: check Python support and unstripped simulator symbols; select
  the actual reviewed debugger with `GDB_BIN` only when necessary.
- Failed test: inspect its original logs and `reports/issues.md`.

Retain the complete Run and the matching project revision even when tests
fail. The static checker does not certify the DUT binaries. The main README
contains the standard activation, smoke test, verification and packaging
commands.
