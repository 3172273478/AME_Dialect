"""One command line for all registered Ztt task groups."""
import argparse
import csv
import subprocess
import sys

from .check import check
from .backends import cross_required
from .delivery import package, report, source_root
from .executor import (RunActiveError, diagnose_run, execute, result,
                       project_lock, run_lock, run_path, scope)
from .generator import generate
from .inventory import contract_gaps, plan, registry, selected_groups
from .common import ROOT, interrupt_signals, load
from .toolchains import frozen_lock, live_lock
from .preflight import preflight


def add_scope(parser, *, instruction=True):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--group', dest='groups', nargs=1)
    choice.add_argument('--groups', nargs='+')
    choice.add_argument('--all-groups', action='store_true')
    if instruction:
        parser.add_argument('--instruction')


def show_status(run):
    summary = run / 'reports/summary.csv'
    if summary.is_file():
        # The final CSV is derived evidence, never the authority by itself.
        errors = report(run, write=False, verify_only=True)
        if errors:
            raise ValueError('Report integrity check failed: ' + '; '.join(errors[:3]))
        with summary.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if rows and all('result' in row for row in rows):
            print('Case / Direct obligation / Buddy obligation / Ruyi obligation / Acceptance / Reason')
            for row in rows:
                print(row['id'], row['direct'] or '-', row['buddy_execution'] or '-',
                      row['ruyi_execution'] or '-', row['result'], row['reason'])
                if row.get('failure_kinds'):
                    print('  Failure categories:', row['failure_kinds'])
                for route, phase, key in (
                        ('Direct', 'functional', 'direct_functional'),
                        ('Buddy', 'compilation', 'buddy_compile_observed'),
                        ('Buddy', 'functional', 'buddy_functional'),
                        ('Ruyi', 'compilation', 'ruyi_compile_observed'),
                        ('Ruyi', 'functional', 'ruyi_functional')):
                    if row.get(key):
                        print(f'  {route} {phase}: {row[key]}')
            return
        raise ValueError('Final report schema does not match the current verifier')
    source_root(run)
    print('Execution progress (raw observations, not final verdicts)')
    for item in scope(run)['items']:
        value = result(run, item)
        print(item['id'], value['direct']['status'], value['ame']['status'],
              value['ame'].get('ruyi_execution', {}).get('status', 'NOT_RUN'))


def print_toolchain(lock):
    if 'toolchain' in lock:
        identity = lock['toolchain']
        print('Toolchain:', identity['id'], identity['sha256'])
    else:
        print('Toolchain: legacy', lock['commits']['buddy'])


def review_run(run, args):
    root = ROOT
    record = scope(run)
    lock = frozen_lock(run, root)
    print_toolchain(lock)
    if args.mode == 'status':
        show_status(run)
    elif args.mode == 'package':
        if selected_groups(args, record['groups'], root=root) != record['groups']:
            raise ValueError('Package scope must match the registered run scope')
        package(run, args.draft)
    elif args.mode == 'verify':
        errors = report(run, write=False, verify_only=True)
        print(f'{len(errors)} evidence/report integrity errors; see reports/gate.json '
              'for test results and submission eligibility')
        for error in errors:
            print(error)
        return int(bool(errors))
    else:
        pending = report(run)
        print(f'{len(pending)} delivery obligations: {run / "reports/gate.json"}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('check')
    for name in ('inventory', 'list', 'plan', 'generate'):
        mode_parser = sub.add_parser(name)
        add_scope(mode_parser)
        if name == 'plan':
            mode_parser.add_argument('--case')
            mode_parser.add_argument('--directed', action='store_true',
                                     help='Exclude R4 extra target cases from active testing')
    p = sub.add_parser('preflight')
    p.add_argument('--run-id', required=True)
    p = sub.add_parser('run')
    add_scope(p)
    p.add_argument('--run-id')
    p.add_argument('--case')
    p.add_argument('--retry', action='store_true')
    p.add_argument('--directed', action='store_true',
                   help='Exclude R4 extra target cases from active testing')
    for name in ('status', 'verify', 'report', 'package', 'diagnose'):
        p = sub.add_parser(name)
        p.add_argument('--run-id', required=True)
        if name == 'package':
            add_scope(p, instruction=False)
            p.add_argument('--draft', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'check':
            lock = live_lock()
            print_toolchain(lock)
            check(lock=lock)
        elif args.mode == 'generate':
            with project_lock(exclusive=True):
                groups = selected_groups(args)
                selection = {'instruction': args.instruction} if args.instruction else None
                items, _ = plan(groups, baseline=False, selection=selection)
                if not items:
                    raise ValueError('No implemented case generator for selection')
                generate(items, groups=groups)
        elif args.mode in ('inventory', 'list', 'plan'):
            groups = selected_groups(args)
            if args.mode == 'inventory':
                if not (args.groups or args.all_groups or args.instruction):
                    groups = sorted({r['group'] for r in registry().values()})
                for row in registry().values():
                    if row['group'] in groups and (not args.instruction or
                                                   row['instruction'] == args.instruction):
                        print(row['group'], row['section'], row['instruction'],
                              row['implementation_status'])
            else:
                lock = live_lock()
                if args.mode == 'plan':
                    print_toolchain(lock)
                selection = {key: value for key, value in (
                    ('instruction', args.instruction),
                    ('case', getattr(args, 'case', None)),
                    ('directed', getattr(args, 'directed', False))) if value}
                items, missing = plan(groups, lock=lock, selection=selection)
                for row in items:
                    print(row['id'], row['purpose'])
                if args.mode == 'plan':
                    if not items:
                        raise ValueError('No implemented cases selected; inspect plan')
                    print('Selected:', ', '.join(groups), 'cases:', len(items))
                    print('Target instructions:', len({row['instruction'] for row in items}))
                    print('Controls:', len({name for row in items
                                            for name in row.get('controls', [])}))
                    print('Direct ISA:', len(items))
                    print('Buddy Native:', sum(row.get('ame') == 'native' for row in items))
                    print('Ruyi Native:', sum(cross_required(row) for row in items))
                    print('Mapping investigations:',
                          sum(row.get('ame') == 'review_required' for row in items))
                    pending = contract_gaps(items)
                    print('Independent instruction reviews pending:', len(pending))
                    for name in pending:
                        print('CONTRACT REVIEW:', name)

                    for item in missing:
                        print('PLANNED:', item)
                    return 1 if missing else 0
        elif args.mode == 'preflight':
            # Separate inspection, never overwrite a formal run's environment evidence.
            from .executor import timestamp
            dest = run_path(args.run_id) / 'preflight-checks' / timestamp()
            lock = live_lock()
            print_toolchain(lock)
            with run_lock(run_path(args.run_id)), interrupt_signals():
                preflight(dest, lock=lock)
            print(dest)
        elif args.mode == 'run':
            return execute(args)
        else:
            run = run_path(args.run_id)
            if not (run / 'selected-scope.json').is_file():
                raise ValueError('Formal run not found')
            if args.mode in ('status', 'verify', 'report', 'package'):
                try:
                    with run_lock(run):
                        return review_run(run, args)
                except RunActiveError:
                    if args.mode != 'status':
                        raise
                    progress = run / 'progress.json'
                    print('Run active:', run.name)
                    if progress.is_file():
                        state = load(progress)
                        print(f"{state['phase']}: {state['completed']}/{state['total']}; "
                              f"elapsed {state['elapsed_seconds']}s; "
                              f"case {state['case'] or '-'}")
                        if state['remaining_seconds'] is not None:
                            print('Approximate remaining seconds:', state['remaining_seconds'])
                    return 0
            with run_lock(run), interrupt_signals():
                pending = diagnose_run(run)
            print(f'{len(pending)} open items: {run / "reports/gate.json"}')
            print('Issues:', run / 'reports/issues.md')
        return 0
    except KeyboardInterrupt:
        print('Interrupted; completed attempts remain available.', file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print('Error:', exc, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
