# AME_Dialect

Instruction validation and defect investigation for the RISC-V Ztt v0.6
matrix extension. The suite runs encoded instructions, Buddy MLIR programs
and independently generated Ruyi LLVM programs on AME_gem5, then compares
their observations with a Python reference.

The project provides 138 registered instructions, 471 fixed target cases and
18 shared controls. The three execution routes use the same simulator;
independent reference checking remains necessary. Counts refer to registered
obligations, not a claim that every DUT case has passed.

**Documentation:** [Installation and startup](#installation-and-startup) ·
[Run tests](#run-tests) · [Results](#results) ·
[Troubleshooting](#troubleshooting) · [Test coverage](#test-coverage) ·
[Project layout](#project-layout).

## Installation and startup

The default combination is Buddy v0.1.9 with the pinned Ruyi LLVM and
AME_gem5 revisions. The documented deployment targets Ubuntu on Linux x86-64
with Bash; the original setup targets Ubuntu 24.04 and a successful Run was
recorded on Ubuntu 26.04.1. Other hosts are not claimed to be validated.
A RISC-V host or physical AME board is not required: the cross-compiled
RISC-V ELF files run inside gem5. The build needs network access, a writable
workspace, a C/C++ toolchain and sufficient disk space and RAM for LLVM and
gem5. Reduce build parallelism if memory is limited.

For an empty machine, follow steps 0–8 in order in the same Bash session.
For an existing installation, use the quick start without reinstalling or
rebuilding. Each new toolchain installation must pass preflight.

### Locked dependencies

| Component | Required version or revision | Installation |
| --- | --- | --- |
| Ztt specification | v0.6 (`8d27acd`) | Original assets in the checkout |
| Test Python | 3.12.16 (`ame-ztt-v06`) | Conda |
| Test packages | `openpyxl==3.1.5`, `et-xmlfile==2.0.0` | [requirements.txt](requirements.txt) |
| Simulator Python | 3.10.22 (`ame-gem5`) | Separate Conda environment |
| Simulator build packages | SCons 4.11.1; ply 3.11; pydot 4.0.1; pyparsing 3.3.3; six 1.17.0 | Step 2, build environment |
| GNU RISC-V Embedded GCC | xPack 15.2.0-1; GCC 15.2.0; binutils 2.45 | Release archive |
| Buddy MLIR | v0.1.9, `100cd561b3fd817044f33aa7d235dd7413d49f03` | Release archive and matching source |
| Ruyi LLVM | `163d6a753b583aa6b216cd54da198e2769d249c6` | CMake / Ninja build |
| AME_gem5 | `6677b2c8f6e76363050427009d47c5481f9e53bf` | SCons RISCV optimized build |
| GDB | Python-enabled; 16.3 in the recorded run | Conda or compatible host GDB |

The exact lock is [config/toolchain-lock.json](config/toolchain-lock.json).
`requirements.txt` lists the test framework's direct dependency and its
pinned XML dependency. It is intentionally not a dump of every package in
an existing Conda environment. `pip`, `setuptools` and `wheel` are package
management/build tools and are not pinned as application requirements.
`packaging`, `Pygments`, `six` and SCons were also present in the recorded
*test* environment, but the test framework does not import or invoke them.
Conda and other packages may supply their own dependencies. GCC, Buddy,
Ruyi, gem5 and GDB are installed separately; simulator build dependencies
are installed in `ame-gem5`, not through the test requirements.

### Quick start: an existing verified installation

Do not reinstall dependencies or rebuild components unnecessarily. From a
new Bash session, enter the actual project root and activate the existing
Conda environment. For a non-default toolchain location, export
`AME_TOOLCHAIN_ROOT` before sourcing the environment script.

```bash
# Run from the AME_Dialect checkout root.
# Optional: select an existing non-default installation.
# export AME_TOOLCHAIN_ROOT="$HOME/toolchains/ame-ztt-v06-latest"
conda activate ame-ztt-v06 &&
source config/env.sh v0.1.9 &&
python -m suite.cli check &&
RUN_ID="R4-mmul.ew-base-$(date +%Y%m%d-%H%M%S-%N)" &&
python -m suite.cli run --group R4 --instruction mmul.ew \
  --case base --run-id "$RUN_ID"
```

The smoke test selects one target and four shared controls, with the scalar
checks executed before the matrix tests. It exercises Direct, Buddy and
Ruyi without changing the fixed case data. See [Results](#results) for
verification and reports. For a fresh machine, complete the steps below.

### 0. Prepare the Linux host and install Conda

Check the host and the available build resources:

```bash
uname -srm
cat /etc/os-release
df -h "$HOME"
free -h
```

The following Ubuntu packages cover the documented host build setup. On a
managed server ask the administrator to install any missing packages.
Install the Python-enabled host GDB through Conda in step 2; a compatible
system GDB is also supported. Avoid installing optional gem5 development
libraries solely to change auto-detected build features: preflight checks
the exact locked gem5 build options.

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential git curl ca-certificates python3 python3-dev \
  cmake ninja-build m4 pkg-config libboost-dev zlib1g-dev \
  libprotobuf-dev protobuf-compiler libprotoc-dev zstd binutils
```

```bash
cc --version
c++ --version
cmake --version
ninja --version
git --version
```

If Conda is already installed, make its Bash activation available and skip
the Miniforge installation. Otherwise, install
[Miniforge](https://github.com/conda-forge/miniforge) into your home directory.
The following is an example of a versioned Linux x86-64 installer from the
[official releases](https://github.com/conda-forge/miniforge/releases/tag/26.9.4-2).
The bootstrap version is not part of the project toolchain lock; the named
Python environments created below are.

```bash
(
  set -euo pipefail
  cd "$HOME"
  INSTALLER=Miniforge3-26.9.4-2-Linux-x86_64.sh
  curl -fL --retry 3 \
    "https://github.com/conda-forge/miniforge/releases/download/26.9.4-2/$INSTALLER" \
    -o "$INSTALLER"
  printf '%s  %s\n' \
    bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf \
    "$INSTALLER" | sha256sum -c -
  bash "$INSTALLER" -b -p "$HOME/miniforge3"
) && source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda --version
```

If you use another Conda installation, source its own
`etc/profile.d/conda.sh` instead. For future Bash sessions you can run
`conda init bash` once, then reopen the shell. Do not install over an existing
Conda prefix.

### 1. Obtain the project and prepare the workspace

Clone this repository using its actual HTTPS or SSH URL (shown by the
repository hosting service). The prompt below avoids hard-coding a private
repository address or the original developer's filesystem paths. The
example creates a workspace under your home directory.

```bash
mkdir -p "$HOME/ame-workspace"
cd "$HOME/ame-workspace"
read -r -p 'AME_Dialect repository URL: ' AME_REPOSITORY_URL
git clone "$AME_REPOSITORY_URL" AME_Dialect && cd AME_Dialect
```

If you already have a complete checkout, enter its root instead. Use a real
checkout or complete source release, including `specs/`, `isa/` and `pilot/`.
A Markdown export is not an installable checkout: it can omit required
binary assets, assembly and MLIR files. Stop on any failed command before
continuing to the next step.

```bash
export PROJECT_ROOT="$(pwd -P)"
export WORKSPACE="$(dirname "$PROJECT_ROOT")"
# Change only this root if using an existing non-default installation.
export AME_TOOLCHAIN_ROOT="$WORKSPACE/toolchains/ame-ztt-v06"
export GNU_INSTALL_ROOT="$(dirname "$AME_TOOLCHAIN_ROOT")/ame-ztt-v06"

test -f "$PROJECT_ROOT/config/toolchain-lock.json"
mkdir -p "$AME_TOOLCHAIN_ROOT" "$GNU_INSTALL_ROOT" \
  "$PROJECT_ROOT/logs" "$PROJECT_ROOT/tmp" \
  "$PROJECT_ROOT/runs" "$PROJECT_ROOT/deliveries"
```

Check the original 32 assets before installing or generating test data.
The manifest includes `isa/instructions.csv`, `isa/trap.S`, the original
pilot MLIR files, `specs/Ztt-v0.6.pdf` and the instruction workbook. Restore
any missing or changed file from the matching source release; do not edit
its expected checksum.

```bash
cd "$PROJECT_ROOT"
sha256sum -c docs/official-sha256.txt
```

The default directory layout is:

```text
workspace/
  AME_Dialect/
  AME_gem5/
    build/RISCV/gem5.opt
  toolchains/
    ame-ztt-v06/
      gnu-riscv/xpack-riscv-none-elf-gcc-15.2.0-1/bin/
      buddy-v0.1.9/bin/
      buddy-mlir-v0.1.9/
      buddy-0.1.9-cp312-abi3-manylinux_2_28_x86_64.tar.zst
      ruyi-llvm/
      ruyi-build/bin/
```

`AME_gem5` must remain a sibling of `AME_Dialect`. Buddy and Ruyi are
resolved inside the selected `AME_TOOLCHAIN_ROOT`. GNU is resolved from
`$(dirname "$AME_TOOLCHAIN_ROOT")/ame-ztt-v06/gnu-riscv/...` by the lock.
For example, with `AME_TOOLCHAIN_ROOT="$HOME/toolchains/ame-ztt-v06-latest"`,
GNU remains in `$HOME/toolchains/ame-ztt-v06/gnu-riscv/`.

### 2. Install Python dependencies

Create these two named environments only on a fresh installation. The
Python versions and environment names are required by the toolchain lock.
The package versions in `requirements.txt` were recorded in a successful
Run. GDB 16.3 is the recorded debugger version; preflight requires Python
support, not this exact GDB version.

#### Test environment: `ame-ztt-v06`

```bash
conda create -n ame-ztt-v06 -c conda-forge --override-channels \
  python=3.12.16 pip gdb=16.3
conda activate ame-ztt-v06
cd "$PROJECT_ROOT"
python -m pip install -r requirements.txt
python --version
python -m pip check
python -c 'import sys, openpyxl; print(sys.executable, openpyxl.__version__)'
"${GDB_BIN:-gdb}" --version
"${GDB_BIN:-gdb}" --batch --nx --quiet -ex 'python import gdb; print("GDB Python OK")'
python -m suite.cli check
```

`check` can run before the DUTs are built. It validates the fixed corpus,
reference calculations and static integration checks; it is not a real
simulator test. `openpyxl` reads the official instruction workbook. The
`gdb` module is supplied by the Python-enabled debugger, not a pip package.
A compatible Python-enabled host GDB can be used instead of the Conda GDB
if the pinned Conda debugger is unavailable. On Ubuntu, install it with
`sudo apt-get install -y gdb`, omit `gdb=16.3` from the Conda creation
command, and set `GDB_BIN=/usr/bin/gdb` (export it in the test shell).
Keep the locked test Python and pass preflight.
Do not install a package named `gdb` from PyPI. The `check` command should
report 489 static cases and 475 Native Ruyi IR inputs; neither number is
an execution PASS count.

#### Simulator build environment: `ame-gem5`

The separate environment supplies the Python interpreter linked into gem5,
SCons and the build-side packages recorded in the working Run.

```bash
conda create -n ame-gem5 -c conda-forge --override-channels \
  python=3.10.22 scons=4.11.1 pip
conda activate ame-gem5
python -m pip install ply==3.11 pydot==4.0.1 pyparsing==3.3.3 six==1.17.0
python --version
python -m pip check
scons --version
python -c 'import sys; print(sys.executable)'
conda activate ame-ztt-v06
```

Do not use the test Python to build gem5 or mix the two environments.
For an exact historical environment comparison, inspect the Run's Conda
package records rather than adding unrelated packages to the application
requirements. Preflight records both environments, including installed
packages and interpreter identities. If you need a separate installation
record, the following optional commands save it under the ignored `logs/`
directory:

```bash
cd "$PROJECT_ROOT"
conda list -n ame-ztt-v06 --explicit > logs/test-conda-explicit.txt
conda run -n ame-ztt-v06 python -m pip freeze --all > logs/test-pip-freeze.txt
conda list -n ame-gem5 --explicit > logs/gem5-conda-explicit.txt
conda run -n ame-gem5 python -m pip freeze --all > logs/gem5-pip-freeze.txt
```

A newly installed environment requires its own review; matching Python
package versions alone are not proof of identical builds or approved
provenance.

### 3. Install the GNU RISC-V toolchain

Use the Linux x86-64 asset of
[xPack GNU RISC-V Embedded GCC 15.2.0-1](https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/tag/v15.2.0-1),
not a distribution-provided GCC with a different version or prefix.
The release asset SHA-256 below is the publisher's Linux x64 checksum.

```bash
(
  set -euo pipefail
  cd "$GNU_INSTALL_ROOT"
  GNU_ARCHIVE=xpack-riscv-none-elf-gcc-15.2.0-1-linux-x64.tar.gz
  curl -fL --retry 3 \
    "https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/download/v15.2.0-1/$GNU_ARCHIVE" \
    -o "$GNU_ARCHIVE"
  printf '%s  %s\n' \
    aaaa8060c914851a3e5ee1ba82cc3d6f80972f90638a05c6e823a37557a33758 \
    "$GNU_ARCHIVE" | sha256sum -c -
  mkdir -p gnu-riscv
  tar -xzf "$GNU_ARCHIVE" -C gnu-riscv
  GNU_BIN="$GNU_INSTALL_ROOT/gnu-riscv/xpack-riscv-none-elf-gcc-15.2.0-1/bin"
  "$GNU_BIN/riscv-none-elf-gcc" --version
  "$GNU_BIN/riscv-none-elf-objdump" --version
  "$GNU_BIN/riscv-none-elf-readelf" --version
)
```

Retain the original archive. `GNU_INSTALL_ROOT` is the locked GNU directory
below the parent of `AME_TOOLCHAIN_ROOT`; it is not always the same as the
selected Buddy/Ruyi installation root. Do not replace a verified installation.

### 4. Install Buddy MLIR v0.1.9

The default combination uses the
[Buddy v0.1.9 release](https://github.com/buddy-compiler/buddy-mlir/releases/tag/release%2Fv0.1.9)
and the corresponding source commit. Keep the release archive in the
installation root because preflight compares its checksum and the actual
executed tools against its contents.

```bash
(
  set -euo pipefail
  cd "$AME_TOOLCHAIN_ROOT"
  BUDDY_ARCHIVE=buddy-0.1.9-cp312-abi3-manylinux_2_28_x86_64.tar.zst
  curl -fL --retry 3 \
    "https://github.com/buddy-compiler/buddy-mlir/releases/download/release%2Fv0.1.9/$BUDDY_ARCHIVE" \
    -o "$BUDDY_ARCHIVE"
  printf '%s  %s\n' \
    e90bcab4085edd5d83cc8f049ba664b7d5cd20195917d9ae2fef62dbbbcac713 \
    "$BUDDY_ARCHIVE" | sha256sum -c -
  mkdir -p buddy-v0.1.9
  # Preserve the installation layout and internal links.
  tar --zstd -xf "$BUDDY_ARCHIVE" -C buddy-v0.1.9
  "$AME_TOOLCHAIN_ROOT/buddy-v0.1.9/bin/buddy-opt" --version
  "$AME_TOOLCHAIN_ROOT/buddy-v0.1.9/bin/buddy-translate" --version
  "$AME_TOOLCHAIN_ROOT/buddy-v0.1.9/bin/buddy-llc" --version
  git clone https://github.com/buddy-compiler/buddy-mlir.git buddy-mlir-v0.1.9
  git -C buddy-mlir-v0.1.9 checkout --detach 100cd561b3fd817044f33aa7d235dd7413d49f03
  git -C buddy-mlir-v0.1.9 submodule update --init --recursive
  git -C buddy-mlir-v0.1.9 rev-parse HEAD
  git -C buddy-mlir-v0.1.9 submodule status --recursive
)
```

The extraction must place `bin/buddy-opt`, `bin/buddy-translate` and
`bin/buddy-llc` directly beneath `buddy-v0.1.9/`. If the published archive
contains an enclosing directory, inspect its layout with
`tar --zstd -tf "$AME_TOOLCHAIN_ROOT/buddy-0.1.9-cp312-abi3-manylinux_2_28_x86_64.tar.zst"`.
If every installation file is under one enclosing directory, extract into
an empty `buddy-v0.1.9/` with `--strip-components=1`; then run the version
checks and source checkout commands. Preserve internal links. Do not patch
executables or shared libraries. Use the release page to retrieve the exact
named archive if the direct asset link is unavailable.

The v0.1.8 combination is optional and is documented separately in
[pilot/environment_setup.md](pilot/environment_setup.md). Do not replace
the default release or use its source tree with the other release's binary.

### 5. Build Ruyi LLVM

Build the exact [Ruyi LLVM](https://github.com/RuyiAI-Stack/llvm-project)
commit. The CMake settings are the values checked by preflight.

```bash
conda activate ame-ztt-v06
(
  set -euo pipefail
  cd "$AME_TOOLCHAIN_ROOT"
  git clone https://github.com/RuyiAI-Stack/llvm-project.git ruyi-llvm
  git -C ruyi-llvm checkout --detach 163d6a753b583aa6b216cd54da198e2769d249c6
  cmake -G Ninja -S ruyi-llvm/llvm -B ruyi-build \
    -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_PROJECTS='clang;lld' \
    -DLLVM_TARGETS_TO_BUILD=RISCV -DLLVM_INCLUDE_TESTS=ON \
    -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_ENABLE_ZSTD=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
    -DCLANG_ENABLE_ARCMT=OFF
  cmake --build ruyi-build --target clang llc lld llvm-objdump \
    clang-resource-headers --parallel 4 2>&1 | tee "$PROJECT_ROOT/logs/ruyi-build.log"
  git -C ruyi-llvm rev-parse HEAD
  ruyi-build/bin/clang --version
  ruyi-build/bin/llc --version
  ruyi-build/bin/ld.lld --version
  ruyi-build/bin/llvm-objdump --version
  ruyi-build/bin/llc -mtriple=riscv64 -mattr=help /dev/null -o /dev/null
)
```

Do not substitute a system LLVM. Keep the CMake cache, original build log
and exact source revision. If memory is limited, reduce build parallelism.

### 6. Build AME_gem5

Build the locked [AME_gem5](https://github.com/OpenXiangShan/AME_gem5)
checkout as a sibling of this repository. The simulator must link the
Python interpreter from `ame-gem5`, not the system Python. Use the
optimized build with its debugging information intact for host GDB.

```bash
conda activate ame-gem5
(
  set -euo pipefail
  cd "$WORKSPACE"
  git clone https://github.com/OpenXiangShan/AME_gem5.git AME_gem5
  git -C AME_gem5 checkout --detach 6677b2c8f6e76363050427009d47c5481f9e53bf
  git -C AME_gem5 submodule update --init --recursive
  cd AME_gem5
  "$CONDA_PREFIX/bin/scons" build/RISCV/gem5.opt -j4 2>&1 | \
    tee "$PROJECT_ROOT/logs/gem5-build.log"
  git rev-parse HEAD
  cd "$PROJECT_ROOT/tmp"
  GEM5="$WORKSPACE/AME_gem5/build/RISCV/gem5.opt"
  "$GEM5" --build-info
  ldd "$GEM5" | grep 'libpython3\.10'
  readelf -S "$GEM5" | grep -E '\.debug_info|\.symtab'
)
```

Check that the `ldd` output resolves libpython3.10 inside `ame-gem5` and
that the symbol/debug information remains available for GDB. Do not add
unrelated global library overrides to force the check to succeed. Preflight
checks the complete locked build options and the simulator's original
`example/ame_config.py` and `example/common/` runtime. The example
`gem5.opt` build command is a starting point; hardware, host libraries
and CMake/SCons discovery can produce different build options on a new host.
Resolve such differences against the locked configuration rather than
editing the lock. Formal review uses `GEM5_BUILD_RECORD` and
`RUYI_BUILD_RECORD`.

The build logs above are installation records, not independently approved
provenance. Keep actual build logs, source revisions, build configuration
and binaries. Formal packaging requires separate reviewed build evidence
as described in [the setup notes](pilot/environment_setup.md) and
[testing and delivery](docs/testing_and_delivery.md).

### 7. Activate and validate the complete environment

```bash
cd "$PROJECT_ROOT"
conda activate ame-ztt-v06
source config/env.sh v0.1.9

printf 'Toolchain: %s\n' "$AME_TOOLCHAIN"
command -v python3
command -v riscv-none-elf-gcc
printf 'Buddy: %s\nRuyi: %s\ngem5: %s\n' \
  "$BUDDY_BIN" "$RUYI_CLANG" "$GEM5_BIN"
python --version
conda run -n ame-gem5 python --version
python -m pip check
"${GDB_BIN:-gdb}" --batch --nx --quiet -ex 'python import gdb; print("GDB Python OK")'
python -m suite.cli check
python -m suite.cli plan --all-groups
python -m suite.cli preflight --run-id "setup-$(date +%Y%m%d-%H%M%S-%N)"
```

Preflight checks locked paths, revisions, unmodified tracked component
sources, libraries, Python environments, original assets and build options.
A standalone preflight records its own inspection; a formal Run always
performs its required checks again. Do not run tests until activation and
preflight succeed. Set `GDB_BIN` only when the reviewed debugger differs
from the one on PATH.
Do not strip simulator debug symbols or add `PYTHONPATH`, `LD_PRELOAD`,
custom compiler include paths or other unreviewed environment overrides.

Use a clean shell when switching toolchain roots. In each new shell enter
the project root, activate `ame-ztt-v06`, export a non-default
`AME_TOOLCHAIN_ROOT` if necessary, and source `config/env.sh` again.

### 8. Run the first real test

```bash
RUN_ID="R4-mmul.ew-base-$(date +%Y%m%d-%H%M%S-%N)"
python -m suite.cli run --group R4 --instruction mmul.ew \
  --case base --run-id "$RUN_ID"
python -m suite.cli status --run-id "$RUN_ID"
python -m suite.cli verify --run-id "$RUN_ID"
```

Inspect the report files even when the test reports a failure. The smoke
case selects five registered cases (one target and four controls), plus
the scalar checks. A technically successful smoke run has `all_pass: true`,
`evidence_complete: true` and zero `functional_fail` and
`incomplete_observation` counts in `reports/gate.json`. `verify` should
report no integrity errors. A successful smoke test is not full R4 coverage
or formal delivery approval.

## Run tests

Use the activation steps above before running any command. The following
examples assume the same Bash session. Use a fresh Run ID for each new
selection or changed execution environment.

List and plan before execution:

```bash
python -m suite.cli list --group R4 --instruction mmul.ew
python -m suite.cli plan --group R4 --instruction mmul.ew --case base
python -m suite.cli plan --group R4
```

Select the scope you need:

| Scope | Arguments to `python -m suite.cli run` |
| --- | --- |
| One case | `--group R4 --instruction mmul.ew --case base` |
| All cases of one instruction | `--group R4 --instruction mmul.ew` |
| Entire R4 group | `--group R4` |
| R4 without the 20 extra cases | `--group R4 --directed` |
| Selected groups | `--groups R3 R4` |
| All seven groups | `--all-groups` |

The suite adds the applicable controls automatically. No extra switch is
needed to enable the applicable Direct/Buddy/Ruyi routes. For example, run
all nine cases of `mmul.ew`:

```bash
RUN_ID="R4-mmul.ew-$(date +%Y%m%d-%H%M%S-%N)"
python -m suite.cli run --group R4 --instruction mmul.ew --run-id "$RUN_ID"
```

Or run all 118 R4 target cases and their dependent controls:

```bash
RUN_ID="R4-full-$(date +%Y%m%d-%H%M%S-%N)"
python -m suite.cli run --group R4 --run-id "$RUN_ID"
```

To run every registered group:

```bash
RUN_ID="all-groups-$(date +%Y%m%d-%H%M%S-%N)"
python -m suite.cli run --all-groups --run-id "$RUN_ID"
```

## Results

Keep the Run ID printed or set by the original command. From the matching
project and selected toolchain, inspect and verify the results:

```bash
python -m suite.cli status --run-id "$RUN_ID"
python -m suite.cli verify --run-id "$RUN_ID"
cat "runs/$RUN_ID/reports/summary.csv"
cat "runs/$RUN_ID/reports/issues.md"
cat "runs/$RUN_ID/reports/gate.json"
```

| Report | Contents |
| --- | --- |
| `summary.csv` | Case/route verdicts and observed compilation/execution results |
| `coverage.csv` | Selected scope and route coverage |
| `assertions.csv` | Reference differences and comparable Attempt history |
| `issues.md` | Failure observations, diagnostic evidence and open obligations |
| `gate.json` | Technical acceptance, evidence completeness and delivery status |

Reports are in `runs/<run-id>/reports/`; the original Run also retains
inputs, actual attempts and their execution evidence. `status` displays
progress when a Run is active. `verify` checks historical evidence and
recomputes published reports; it is not a substitute for a functional PASS.

| Gate field | Meaning |
| --- | --- |
| `all_pass` | All selected technical obligations pass |
| `functional_fail` | Cases with a rechecked functional mismatch |
| `incomplete_observation` | Cases lacking complete technical observations |
| `evidence_complete` | Technical observation completeness |
| `submission_ready` | Selected-scope formal delivery eligibility |
| `program_submission_ready` | Full-program delivery eligibility |

A failed obligation is not automatically a confirmed component bug.
A technically successful Run can still require independent instruction,
environment, source and build-provenance reviews. Missing execution or an
unreviewed precision limit must not be counted as functional success.

### Failure reproduction and delivery

To reproduce eligible failures, use the original Run ID, project version
and selected toolchain. The suite retains prior Attempts:

```bash
python -m suite.cli diagnose --run-id "$RUN_ID"
python -m suite.cli report --run-id "$RUN_ID"
python -m suite.cli verify --run-id "$RUN_ID"
```

For an R4 Run, create a draft review archive with:

```bash
python -m suite.cli package --group R4 --run-id "$RUN_ID" --draft
```

Only when the current independent approval and provenance requirements are
satisfied, refresh delivery status and request formal packaging:

```bash
python -m suite.cli report --run-id "$RUN_ID"
python -m suite.cli verify --run-id "$RUN_ID"
python -m suite.cli package --group R4 --run-id "$RUN_ID"
```

Use the scope frozen in the Run when packaging; the example above is for
R4. Review ZIPs may include excerpts rather than all original traces. Retain
the matching source revision and complete original Run. Do not modify prior
results or approval records to produce PASS. See
[Testing and delivery](docs/testing_and_delivery.md) for details.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `conda activate` fails | Initialize Conda for Bash; open a new shell |
| `No module named openpyxl` | Activate `ame-ztt-v06`; install `requirements.txt` in that environment |
| Conda cannot resolve the exact Python version | Check the conda-forge channel and available platform; use the locked version, not a silent substitution |
| `gem5 Python library does not belong to the locked environment` | Check `ldd` and rebuild gem5 using `ame-gem5` if needed |
| gem5 or Ruyi build options differ | Inspect `gem5.opt --build-info` or `CMakeCache.txt`; compare with the lock |
| Out of memory during a compiler build | Reduce parallel build jobs; keep all locked build settings |
| `Missing toolchain directory` or path mismatch | Set `AME_TOOLCHAIN_ROOT` before sourcing; check the locked GNU and sibling gem5 paths |
| Buddy archive or version mismatch | Restore the exact archive, installation and source revision |
| GDB Python or symbol failure | Use a Python-enabled GDB and the unstripped `gem5.opt` |
| Wrong Python or library resolution | Check the two named Conda environments and remove unreviewed overrides |
| Official asset checksum mismatch | Restore the original file; do not change the expected checksum |
| Compiler or execution failure | Read the Run's actual logs, `summary.csv` and `issues.md` |
| Historical source identity mismatch | Use the matching project revision and original verifier |
| Technical PASS but delivery not ready | Read `gate.json`; obtain actual independent reviews and build provenance |

## Test coverage

The default profile uses 4×4 row-major matrices (`ameudsz=32`), RV64GC
and MinorCPU. The fixed inventory covers 138 instructions, with 471 target
cases and 18 shared controls.

| Group | Instructions | Target cases | Native cases per route | Main test items | Example cases |
| --- | ---: | ---: | ---: | --- | --- |
| [R1](tests/R1/manifest.json) | 19 | 62 | 60 | Ownership, descriptors, memory layout and stride | `mzero.2d.m/highest-m`, `mls.st/byte-overlap-stride`, `msettyp/same-descriptor-clear` |
| [R2](tests/R2/manifest.json) | 20 | 67 | 67 | Movement, broadcast, conversion, rounding and FP flags | `mmove8.m.x/last-subword`, `mconv.ew/f32-to-i32-rne`, `mfrintn.ew/signaling-nan` |
| [R3](tests/R3/manifest.json) | 19 | 78 | 76 | Elementwise arithmetic, signed/unsigned comparison, saturation and selection | `madd.ew/saturation-boundary`, `mhdiff.ew/rne-ties`, `mselge.ew/mixed-predicate` |
| [R4](tests/R4/manifest.json) | 20 | 118 | 118 | Products, accumulation, wraparound, fused rounding and exponent scaling | `mmul.ew/wrap-boundary`, `mmulacc.ew/fused-rounding`, `mldexpacc.ew.x/extreme-exponent-qnan` |
| [R5](tests/R5/manifest.json) | 20 | 53 | 53 | Special functions, prefix operations and finite-error measurements | `msqrt.ew/base`, `mprefixmax.row/unsigned-order`, `msin.ew/finite-measurement` |
| [R6](tests/R6/manifest.json) | 20 | 47 | 47 | Bitwise operations, comparison masks and shifts | `mcmpge.ew/unsigned-mask`, `msll.ew.x/shift-mask-bit4` |
| [R7](tests/R7/manifest.json) | 20 | 46 | 46 | Rearrangement, indexing and reduction | `mrowid.ew/base`, `mreduceadd.row/variation` |
| [Controls](tests/controls/manifest.json) | — | 18 | 8 | Scalar/ABI and shared matrix operation controls | `mls.rm`, `mss.rm`, `move32-write-memory`, `move32-read-scalar` |
| **Total** | **138** | **489 (including controls)** | **475** | | |

Each instruction has a `base` and `variation` case. The R4 inventory
includes 20 `extra` cases; a further 175 named targets cover specific
boundaries and regressions across the seven groups.

The manifests list every fixed case, its directory and its required
controls. Each instruction directory has an `instruction.md`; each case
has `design.json`, `case.json` and `golden.json`.

### Test methods

| Class | Method | Implemented scope | Cases |
| --- | --- | --- | --- |
| Conventional | Directed regression | All 138 instructions; base, variation, boundary, exception, state and regression cases | 471 fixed targets |
| Conventional | Shared controls | Applicable load/store, movement, scalar and other prerequisites | 18 fixed controls |
| Conventional / shared | Differential and reference checking | Direct, Buddy Native and independent Ruyi Native on the same simulator | 489 Direct, 475 per Native route in the fixed inventory |
| Conventional | Failure reproduction | Repeated execution of eligible fixed-case failures with retained Attempt history | Same registered inputs |

The counts describe registered test obligations, not completed simulator runs.
The Direct route has 489 configured cases; Buddy and Ruyi each have 475.

### Test items and representative cases

| Test item | Registered example(s) |
| --- | --- |
| Ownership and descriptor state | `madd.ew/ownership-trap`, `msettyp/same-descriptor-clear` |
| Physical register boundary | `mzero.2d.m/highest-m`, `mgettyp/highest-m` |
| Memory layout and stride | `mls.st/byte-overlap-stride`, `mss.tst/descending-stride` |
| Scalar movement and subword preservation | `mmove8.m.x/last-subword`, `mmove64.m.x/last-subword` |
| Conversion and integer rounding | `mconv.ew/f32-to-i32-rne`, `mhdiff.ew/rne-ties` |
| Wraparound and sticky saturation | `mmul.ew/negative-wrap-nonzero`, `mmul.ew/sticky-sat` |
| FP exceptions and fused arithmetic | `mfrintn.ew/signaling-nan`, `mmulacc.ew/fused-rounding` |
| Matrix accumulator and transpose | `mmulacc.2d/base`, `mmulacc.2d/swap` |
| Predicate and old destination | `mcmovge.ew/mixed-predicate` |
| Exponent scaling regression | `mldexpacc.ew.x/extreme-exponent-qnan` |
| Special-function measurement | `msin.ew/finite-measurement` |
| Masks, shift and rearrangement | `mcmpge.ew/unsigned-mask`, `msll.ew.x/shift-mask-bit4`, `mrowzip.ew/base` |
| Prefix and reduction | `mprefixmax.row/unsigned-order`, `mreduceadd.row/variation` |

## Test workflow

```mermaid
flowchart TD
    A["Select group, instruction and case"] --> B["Fixed cases and applicable controls"]
    B --> C["Independent Python reference / Golden"]
    B --> D["Environment checks and scalar controls"]
    D --> E["Shared case controls"]
    E --> F["Direct / Buddy / Ruyi execution"]
    F --> G["Observed outputs, instruction identity and state"]
    C --> H["Compare actual observations"]
    G --> H
    H --> I["Case and route results"]
    I --> J["Reproduce failures and write reports"]
```

References are established before target execution. The applicable controls
are run before the selected targets, and each target binds their evidence.

## Compilation and execution

```mermaid
flowchart TD
    A["Case inputs and instruction contract"] --> B["Direct: encoded instruction probe"]
    A --> C["Buddy: AME MLIR"]
    A --> D["Ruyi: independent LLVM intrinsic IR"]
    B --> E["GNU RISC-V compile and link"]
    C --> F["buddy-opt: verify and lower"]
    F --> G["buddy-translate: LLVM IR"]
    G --> H["buddy-llc: assembly and object"]
    D --> I["Ruyi llc: assembly and object"]
    H --> J["Native runtime and checker; Ruyi clang / lld link"]
    I --> J
    E --> K["Direct ELF / disassembly"]
    J --> L["Separate Buddy and Ruyi ELFs / disassembly"]
    K --> M["AME_gem5: Direct execution"]
    L --> N["AME_gem5: Native execution and GDB Primary observation"]
    M --> O["Recorded target, exit and architectural observations"]
    N --> P["Recorded target, exit and physical state observations"]
    O --> Q["Independent reference and cross-route comparison"]
    P --> Q
```

Direct uses GNU LP64D; Native programs use LP64. Native target evidence
binds the linked and executed instruction. Both Native routes use their
own compiler output and the same logical case inputs.

### Scope limits

Four special targets currently have Direct coverage only. Eleven finite
special-function cases record measurements without a reviewed accuracy
bound; four mixed-predicate cases have unresolved NV contracts. Direct
observations do not cover the entire physical register bank. Formal result
delivery also requires the applicable independent reviews and build
provenance. The fixed corpus retains regressions for
[AME_gem5 issue #17](https://github.com/OpenXiangShan/AME_gem5/issues/17).

## Reporting and reproducing issues

When reporting a test or component failure, include the project revision,
selected toolchain ID, exact `suite.cli run` command, Run ID, group,
instruction and case. Attach the relevant report and original execution
logs, including actual/expected observations and the failed stage. A
minimal fixed-case reproduction is preferred to an entire repository or
all Run directories. Keep the full original Run locally and avoid posting
machine credentials or private paths. Do not identify an upstream component
bug solely from a failed compilation, missing evidence or disagreement
with an unreviewed contract.

## Project layout

| Path | Contents |
| --- | --- |
| `specs/`, `isa/` | Original specification, encodings and Direct probes |
| `pilot/` | Runtime, compiler probes and setup guide |
| `suite/` | Case generation, reference models, execution and verification |
| `registry/`, `tests/` | Instruction contracts, case manifests and inputs |
| `config/` | Toolchain lock, environment and profile |
| `requirements.txt` | Minimal pinned Python test-framework dependencies |
| `docs/` | Original asset manifest and testing guide |

Run data is written to `runs/`. The suite records source identity without
copying the project. Retain the matching Git revision for historical review.
`verify` reproduces the published reports; `report` refreshes delivery approval
status before formal packaging.
