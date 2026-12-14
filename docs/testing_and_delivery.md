# Testing and delivery

## Execution and observations

The fixed test inventory is described in the README. `check` verifies the
official assets, reference results and framework integration regressions;
`plan` selects targets and dependent controls. `run` also validates the
selected inputs and environment, records source identity, and records each
execution Attempt. The GNU and Native runtime scalar controls precede
applicable shared controls and targets. Each target binds the preceding
control Attempts. Direct uses GNU LP64D, Native routes use LP64.

Buddy lowers AME MLIR; Ruyi generates independent intrinsic IR from the same
case. Each route has its own compiler artifacts, actual ELF, target PC and
instruction word, exit status, observations and trace. Compare these against
the frozen independent reference, including applicable input and post-state.
Native Primary evidence binds the actual linked program and dynamically
executed target; historical shared-IR runs are diagnostic only.

For memory operations, Primary observations bind the logical request, request
flags, LSQ parent, accepted fragments, responses, retries, aggregate completion
and target commit. Register observations distinguish execute return from
commit/accounting and preserve the applicable physical M/Acc, descriptors,
scalar and CSR boundaries. Unexpected changes cannot establish preservation.
Direct currently uses its architectural sampler rather than complete physical
bank observation. Ownership cases check new-grant reset and applicable state;
complete unowned trap post-state is not established.

## Reports

- `summary.csv`: per-case and per-route required-obligation verdicts, with
  separate observed compile and functional outcomes when decidable.
- `coverage.csv`: selected scope and route coverage.
- `assertions.csv`: independent assertion mismatches and comparable Attempt
  history.
- `issues.md`: failure details and open obligations.
- `gate.json`: technical acceptance, evidence and delivery decisions.

`all_pass` requires all selected technical obligations. `evidence_complete`
tracks the completeness of independently rechecked technical observations;
`technical_evidence_complete` gives the corresponding case-level result.
`delivery_evidence_complete`, `submission_ready` and `program_submission_ready`
retain the applicable review, reproduction and provenance requirements.
The `fail` count represents non-passing obligations, not DUT bug counts;
`functional_fail` counts cases with a rechecked functional mismatch, while
`incomplete_observation` counts cases lacking complete technical evidence.
A case can be counted in both categories. A complete finite measurement can
have valid observations without an applicable accuracy bound or a functional
PASS. `verify` recomputes the reports from stored evidence and the approval
context published in `gate.json`. `report` evaluates current approvals; run
it before formal packaging if approvals have changed. Verification of the
historical report is not authentication of an independent reviewer. A failed
test can have valid evidence. A compiler error
or missing execution is recorded at its own stage; an independently bound
wrong value or flag remains visible even if another assertion is undecidable.

Four Native mappings have outstanding interface questions: the M31 probes
for `mzero.2d.m` and `mgettyp`, and the `madd.ew` unsupported-type and ownership
trap probes. The eleven finite special-math measurements have no reviewed
maximum FP32 reference-step bound; four mixed-predicate cases have unresolved
NV contracts. The independent review and actual environment/build records
are required for formal delivery. The case and specification hashes identify
review scope; approval is separate. The Run records the execution-source
identity for the selected groups, controls, shared execution files and
all case manifests, excluding documentation-only changes and the environment
approval lists in the toolchain lock. Full `check` still verifies every group.
Environment approval uses the verified content identity rather than file
modification times or inode numbers. Start/end and route-boundary checks
retain file metadata to detect changes during execution. After changing the
lock file, use a new Run for further execution; historical verification of
completed Runs is unaffected by approval-only edits. Use the original verifier
for Runs registered under an earlier identity format.

## Reproduce a failure

Use the original Run ID with `status`, `diagnose`, `report` or `verify`.
A retry creates another Attempt using the same registered inputs and project version.
For a new execution or changed source/toolchain, choose a new ID. Keep the
original failure even if a later Attempt passes. Compare histories only when
the expected assertion and relevant inputs are the same. A shared failure on
all routes can originate in the simulator, runtime or reference; a single
Native failure can originate in its compiler or ABI. Locate the first
independent mismatch before attributing it upstream.

The two original issue #17 cases require three valid observations per
applicable route. The signaling-NaN case extends the known extreme-exponent
mechanism. FRINT regressions are retained in R2.

## Package

```bash
python -m suite.cli package --group R4 --run-id "$RUN_ID" --draft
```

Use the selection frozen in the Run. The draft is staged separately; full
formal packaging also requires the appropriate current independent gates.
The recorded approval status alone cannot authorize packaging. Retain the
matching project version, complete Run, raw traces and reproductions for
historical verification. An interrupted Run can provide sealed diagnostic
leads, but requires a new execution for acceptance. Successful trace excerpts
in a review ZIP are
bounded excerpts of those originals. Archives above 80,000,000 bytes use
numbered ZIP volumes; `suite.delivery.verify_archive_volumes()` verifies
reconstruction and member integrity. Use the verifier from the exact project version for historical evidence.
