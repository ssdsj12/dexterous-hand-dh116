"""Collect native routing demonstrations or assemble and verify existing captures."""

import argparse
from collections import Counter
import json
from pathlib import Path

from dh116.env.contracts import ProjectPaths
from dh116.rl.routing_data import assemble_routing_manifest, verify_routing_manifest

PATHS = ProjectPaths()


def _assembly_arguments(parser):
    parser.add_argument('--output', type=Path, required=True, help='New dataset directory inside runs/ or build/')
    parser.add_argument('--holdout-ei', type=float, action='append', default=[], metavar='EI',
                        help='Reserve this bending stiffness for test. Repeat to reserve several values.')
    parser.add_argument('--holdout-board', action='append', default=[],
                        help='Reserve the exact board identity across seeds and materials.')
    parser.add_argument('--holdout-board-tilt', type=str, nargs=2, action='append', default=[],
                        metavar=('BOARD', 'TILT'), help='Reserve a board and tilt combination for test.')


def _report(path):
    manifest = verify_routing_manifest(path)
    episodes = manifest['episodes']
    print(json.dumps({
        'manifest': str(path),
        'episode_count': len(episodes),
        'splits': dict(Counter(row['split'] for row in episodes)),
        'success_count': sum(row['success'] for row in episodes),
        'failure_count': sum(not row['success'] for row in episodes),
        'recovery_count': sum(row['recovery'] is not None for row in episodes),
        'hard_holdout_count': sum(row['hard_holdout'] for row in episodes),
    }, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    collect = commands.add_parser('collect', help='Invoke the native routing runner with data capture.')
    _assembly_arguments(collect)
    collect.add_argument('--counterfactual-probability', type=float, default=0.,
                         help='Start guarded native action bursts during expert collection.')
    collect.add_argument('routing_args', nargs=argparse.REMAINDER, metavar='-- ROUTING_ARGS')

    assemble = commands.add_parser('assemble', help='Assemble a dataset from existing native episode sidecars.')
    _assembly_arguments(assemble)
    assemble.add_argument('--input', type=Path, action='append', required=True, metavar='CAPTURE',
                          help='Capture tree or episode sidecar. Repeat to combine native runs.')

    replay = commands.add_parser('replay-stereo', help='Render archived native poses with the calibrated stereo rig.')
    replay.add_argument('--output', type=Path, required=True)
    replay.add_argument('--source', type=Path, required=True, help='Sealed native capture run')
    replay.add_argument('--gpu', type=int, choices=(0, 2), required=True)
    replay.add_argument('--frames', type=int, required=True)
    replay.add_argument('--long-overhang-samples', type=int, default=0)
    replay.add_argument('--studio', action='store_true')
    replay.add_argument('--studio-precheck', action='store_true')

    verify = commands.add_parser('verify', help='Verify a dataset and its referenced compressed episodes.')
    verify.add_argument('manifest', type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == 'verify':
            return _report(PATHS.file(args.manifest))

        output = PATHS.output(args.output)
        if output.exists():
            raise FileExistsError(f'dataset output already exists: {output}')
        if args.command == 'replay-stereo':
            from dh116.env.routing_stereo_replay import capture_archived_stereo

            return capture_archived_stereo(
                PATHS.file(args.source / 'attempt.json').parent, output, gpu=args.gpu,
                frames=args.frames, long_overhang_samples=args.long_overhang_samples,
                studio=args.studio, precheck=args.studio_precheck,
            )
        if args.command == 'collect':
            from dh116.rl.routing import run_routing_main

            route_args = args.routing_args
            if route_args[:1] == ['--']:
                route_args = route_args[1:]
            reserved = {'--output', '--worker', '--plan-only', '--collect-routing-data'}
            if any(arg.split('=', maxsplit=1)[0] in reserved for arg in route_args):
                raise ValueError('collect owns --output, --worker, --plan-only and --collect-routing-data')
            capture = output.with_name(f'{output.name}-capture')
            start = [] if any(arg.split('=', 1)[0] == '--start-mode' for arg in route_args) else [
                '--start-mode', 'tabletop',
            ]
            probe = ['--counterfactual-probability', str(args.counterfactual_probability)] if args.counterfactual_probability else []
            result = run_routing_main([*start, *route_args, *probe, '--collect-routing-data', '--output', str(capture)])
            if result:
                return result
            inputs = [capture]
        else:
            inputs = [PATHS.file(path) for path in args.input]

        return _report(assemble_routing_manifest(
            inputs, output, holdout_ei=args.holdout_ei, holdout_board_tilt=args.holdout_board_tilt,
            holdout_board=args.holdout_board,
        ))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
