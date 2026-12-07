"""Run and summarize paired native routing evaluations."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import subprocess
import sys

from dh116.env.contracts import PROJECT_ROOT, ProjectPaths
from dh116.rl.routing import ROUTING_CHECKPOINT_POLICIES, ROUTING_POLICIES, _wilson_95_ci


POLICIES = ROUTING_POLICIES
SPLITS = ('train', 'in_distribution', 'unseen_board', 'unseen_material', 'recovery')
SAFE_ID = re.compile(r'[a-zA-Z0-9_-]+\Z')


def _load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def read_evaluation_attempt(directory):
    """Admit successful measurements only after checked receipt and natural exit."""
    process = directory / 'process_exit.json'
    receipt = directory / 'routing_receipt.json'
    native_result = directory / 'native' / 'result.json'
    audit = directory / 'native' / 'source_freeze_audit.json'
    row = dict(
        directory=str(directory), status='missing', process_returncode=None,
        verified_episodes=0, strict_successes=0, physical_completed=0,
    )
    if not process.is_file():
        if (directory / 'timeout.json').is_file():
            row['status'] = 'timeout'
        return row
    row['process_returncode'] = _load(process)['returncode']
    if row['process_returncode'] != 0:
        row['status'] = 'process_failed'
        row['provisional_native_result_sha256'] = _sha(native_result) if native_result.is_file() else None
        attempt = directory / 'attempt.json'
        close = directory / 'native' / 'app_close_returned.json'
        if row['process_returncode'] == -11 and all(p.is_file() for p in (native_result, audit, attempt, close)):
            freeze = _load(audit)
            raw = _load(native_result)
            if (_load(attempt).get('routing_policy') == 'stereo'
                    and freeze.get('admissible') and not freeze.get('drift')
                    and freeze['attempt_sha256'] == _sha(attempt)
                    and _load(close).get('app_close_returned') is True
                    and raw.get('failure') is None and raw.get('close_mode') == 'normal'
                    and raw.get('lifetime_released_before_close') and raw.get('ppo_updates') == 0):
                acquisition = raw['acquisition']
                lanes = acquisition['lane_episodes']
                row['provisional_observations'] = {
                    'episodes': len(lanes),
                    'physical_completed': sum(lane['physical_task_completed'] for lane in lanes),
                    'final_stages': dict(Counter(lane['final_stage'] for lane in lanes)),
                    'failure_counts': acquisition.get('failure_counts', {}),
                    'skills': acquisition.get('routing_skills', {}),
                    'native_result': str(native_result),
                    'source_freeze_audit_sha256': _sha(audit),
                    'process_exit_sha256': _sha(process),
                }
        return row
    attempt_file = directory / 'attempt.json'
    close_file = directory / 'native' / 'app_close_returned.json'
    if not all(path.is_file() for path in (receipt, native_result, audit, attempt_file, close_file)):
        row['status'] = 'incomplete'
        return row
    binding = _load(receipt)
    freeze = _load(audit)
    attempt = _load(attempt_file)
    raw = _load(native_result)
    if (binding['exit_code'] != 0 or binding['close_mode'] != 'normal'
            or not binding['process_exit_verified'] or not freeze.get('admissible') or freeze.get('drift')
            or binding['native_result_sha256'] != _sha(native_result)
            or binding['source_freeze_audit_sha256'] != _sha(audit)
            or freeze['attempt_sha256'] != _sha(attempt_file)
            or freeze.get('source_sha256') != attempt.get('source_sha256')
            or raw.get('failure') is not None or raw.get('close_mode') != 'normal'
            or not raw.get('lifetime_released_before_close') or raw.get('ppo_updates') != 0
            or not _load(close_file).get('app_close_returned')
            or binding.get('acquisition') != raw.get('acquisition')):
        row['status'] = 'invalid_receipt'
        return row
    acq = binding['acquisition']
    lanes = acq['lane_episodes']
    control = acq['routing_control']
    skills = acq.get('routing_skills') or {}
    perception = acq.get('perception') or {}
    if attempt['routing_policy'] == 'visuotactile':
        sources = perception.get('control_sources') or {}
        if (control['policy'] != 'visuotactile' or control['applied_windows'] != 0
                or sources.get('ground_truth') != 0 or sources.get('ground_truth_fallback') != 0
                or skills.get('expert_action_used_in_safety_projection') is not False
                or any((lane.get('visuotactile_shield') or {}).get(key) != 0
                       for lane in lanes for key in ('expert_fallback_windows', 'diffusion_windows'))):
            row['status'] = 'invalid_receipt'
            return row
    row.update(
        status='verified', receipt=str(receipt), receipt_sha256=_sha(receipt),
        actual_case={key: attempt[key] for key in (
            'board', 'start_mode', 'seed', 'jitter_mm', 'micro_seed', 'micro_fixtures',
            'skill_disturbance_mm', 'routing_policy', 'routing_checkpoint_sha256',
            'skill_fgn_checkpoint_sha256', 'board_spec_sha256',
            'max_windows', 'nodes', 'num_envs', 'trials', 'ppo_updates',
        )} | _case_conditions(attempt) | {key: attempt.get(key) for key in (
            'stereo_dlo_checkpoint_sha256', 'routing_depth_checkpoint_sha256',
        )} | {'stereo_appearance': perception.get('appearance')},
        source_sha256=sha256(json.dumps(attempt['source_sha256'], sort_keys=True).encode()).hexdigest(),
        segment_manifest_sha256=(attempt.get('segment_contact_candidate') or {}).get('manifest_sha256'),
        actual_ei=binding['wire_spec']['bend_stiffness_n_m2'],
        solver_sha256=binding['ropesim_binary_sha256'],
        verified_episodes=len(lanes), strict_successes=sum(lane['success'] for lane in lanes),
        physical_completed=sum(lane['physical_task_completed'] for lane in lanes),
        wall_seconds=binding['wall_seconds'], lane_offsets_m=(acq.get('initial_jitter') or {}).get('lane_offsets_m'),
        trace_sha256=acq.get('trajectory_lane0_sha256'), failure_counts=acq['failure_counts'],
        final_stages=dict(Counter(lane['final_stage'] for lane in lanes)),
        max_slip_mm=max((lane['max_left_anchor_slip_mm'] for lane in lanes
                         if lane['max_left_anchor_slip_mm'] is not None), default=None),
        max_penetration_mm=max(lane['peak_bore_conservative_upper_bound_mm'] for lane in lanes),
        mean_pulled_through_mm=math.fsum(lane['pulled_through_mm'] for lane in lanes) / len(lanes),
        recovery_triggers=skills.get('recovery_triggers', 0),
        native_expert_recoveries=sum(len(lane['recovery_attempts']) for lane in lanes),
        perturbation_windows=skills.get('perturbation_windows', 0),
        stereo_samples=skills.get('stereo_samples', []),
        control=control, skills=skills, demonstrations=acq.get('demonstrations', []),
    )
    takeover = _case_conditions(attempt)['skill_takeover']
    followup = {'thread_send': 'thread_bypass', 'thread_bypass': 'thread_receive'}.get(takeover)
    if followup is not None:
        row['takeover_entered'] = sum(takeover in lane['events_s'] for lane in lanes)
        row['takeover_advanced'] = sum(followup in lane['events_s'] for lane in lanes)
    if row['verified_episodes'] != acq['total_episodes'] or row['strict_successes'] != acq['success_count']:
        raise ValueError('native acquisition totals disagree')
    return row



def _case_conditions(case):
    return {
        'skill_takeover': case.get('skill_takeover', 'all'),
        'skill_perturbation': case.get('skill_perturbation', 'clean'),
        'fgn_observation_noise': case.get('fgn_observation_noise', 'clean'),
        'micro_angle_profile': case.get('micro_angle_profile', 'legacy'),
    }


def _case_key(case):
    return (case['board'], float(case.get('ei', .009)), int(case.get('seed', 20261130)),
            float(case.get('jitter_mm', 0.)), case.get('micro_seed'), case.get('micro_fixtures'),
            float(case.get('disturbance_mm', 0.)))


def _validate(plan):
    cases, policies = plan['cases'], plan['policies']
    if not cases or not policies or not set(policies) <= set(POLICIES):
        raise ValueError('supply known routing policies and one or more cases')
    ids, groups, micro_boards, micro_profiles = set(), {}, {}, {}
    for case in cases:
        name, split = case['id'], case['split']
        if not SAFE_ID.fullmatch(name) or name in ids or split not in SPLITS:
            raise ValueError('case must have a unique safe id and known split')
        ids.add(name)
        if type(case.get('use_segment_contact', True)) is not bool:
            raise ValueError(f'invalid segment contact selection: {name}')
        board, ei, seed, jitter, micro_seed, fixture_count, disturbance = _case_key(case)
        conditions = _case_conditions(case)
        if (conditions['skill_takeover'] not in ('all', 'thread_send', 'thread_bypass')
                or conditions['skill_perturbation'] not in ('clean', 'noisy')
                or conditions['fgn_observation_noise'] not in ('clean', 'noisy')
                or conditions['micro_angle_profile'] not in ('legacy', 'tabletop_v2', 'compact_v3')
                or (conditions['micro_angle_profile'] != 'legacy' and micro_seed is None)):
            raise ValueError(f'invalid routing takeover or perturbation case: {name}')
        if (not all(math.isfinite(x) and x >= 0. for x in (jitter, disturbance)) or not math.isfinite(ei)
                or ei <= 0. or seed < 0 or (micro_seed is None) != (fixture_count is None)
                or (micro_seed is not None and (type(micro_seed) is not int or micro_seed < 0
                                                or fixture_count not in (1, 2)))
                or case.get('start_mode', 'tabletop') not in ('tabletop', 'airborne')
                or split == 'unseen_board' and micro_seed is None
                or split == 'unseen_material' and ei not in (.005, .015)
                or split == 'train' and ei in (.005, .015)):
            raise ValueError(f'invalid or leaking experiment case: {name}')
        # Jitter or extra control perturbations never turn a known training group into held-out data.
        identity = (board, ei, seed, micro_seed, fixture_count)
        previous = groups.setdefault(identity, split)
        if previous != split:
            raise ValueError(f'experiment condition crosses {previous} and {split}: {name}')
        if micro_seed is not None:
            micro_boards.setdefault((fixture_count, micro_seed), set()).add(split)
            profile = micro_profiles.setdefault((fixture_count, micro_seed), conditions['micro_angle_profile'])
            if profile != conditions['micro_angle_profile']:
                raise ValueError(f'a board seed mixes geometry profiles: {name}')
    if any({'train', 'unseen_board'} <= splits for splits in micro_boards.values()):
        raise ValueError('an unseen board pose also occurs in training')
    for name, weights in policies.items():
        if name in ROUTING_CHECKPOINT_POLICIES:
            if not isinstance(weights, str):
                raise ValueError(f'{name} needs its own checkpoint file')
        elif weights is not None:
            raise ValueError(f'{name} cannot use a policy checkpoint')
    if 'visuotactile' in policies:
        required = ('stereo_dlo_checkpoint', 'routing_depth_checkpoint', 'fgn_checkpoint')
        if any(not isinstance(plan.get(name), str) for name in required):
            raise ValueError('visuotactile needs stereo, depth and FGN checkpoints')
        if any(case.get('stereo_appearance') not in ('orange', 'black_on_dark', 'compact_markerless')
               for case in cases):
            raise ValueError('visuotactile needs an explicit stereo appearance for each case')
        if any(case.get('disturbance_mm', 0.) for case in cases):
            raise ValueError('visuotactile does not accept injected disturbances')


def _case_manifest(plan, case):
    if not case.get('use_segment_contact', True):
        return None
    return case.get('segment_contact_manifest', plan.get('segment_contact_manifest'))


def _run_job(job, gpu, plan, *, collect, output, gpu_min_free_mib=None):
    case, policy = job
    directory = output / case['id'] / policy
    if directory.exists():
        if (directory / 'routing_receipt.json').is_file() or (directory / 'process_exit.json').is_file():
            print(f'Keep existing evidence {directory}', flush=True)
            return
        raise FileExistsError(directory)
    board, ei, seed, jitter, micro_seed, fixture_count, disturbance = _case_key(case)
    argv = [
        sys.executable, '-B', str(PROJECT_ROOT / 'scripts/run_routing.py'),
        '--board', board, '--start-mode', case.get('start_mode', 'tabletop'),
        '--num-envs', '2', '--nodes', '81', '--trials', '1',
        '--seed', str(seed), '--jitter-mm', str(jitter), '--wire-ei', str(ei), '--gpu', str(gpu),
        '--outer-timeout-s', str(plan.get('timeout_s', 1800)), '--output', str(directory),
        '--routing-policy', policy,
    ]
    if gpu_min_free_mib is not None:
        argv.extend(('--gpu-min-free-mib', str(gpu_min_free_mib)))
    if case.get('max_windows') is not None:
        argv.extend(('--max-windows', str(case['max_windows'])))
    for key, value in _case_conditions(case).items():
        if key in case:
            argv.extend(('--' + key.replace('_', '-'), value))
    if micro_seed is not None:
        argv.extend(('--micro-seed', str(micro_seed), '--micro-fixtures', str(fixture_count)))
    if disturbance:
        argv.extend(('--skill-disturbance-mm', str(disturbance)))
    manifest = _case_manifest(plan, case)
    if manifest:
        argv.extend(('--segment-contact-manifest', str(Path(manifest).resolve(strict=True))))
    if policy in ROUTING_CHECKPOINT_POLICIES:
        argv.extend(('--routing-checkpoint', str(Path(plan['policies'][policy]).resolve(strict=True))))
    if policy == 'visuotactile':
        argv.extend(('--perception-mode', 'stereo_closed_loop', '--stereo-dlo-size', '1280x720',
                     '--stereo-baseline-m', '0.16', '--stereo-appearance', case['stereo_appearance']))
        for option, key in (('--stereo-dlo-checkpoint', 'stereo_dlo_checkpoint'),
                            ('--routing-depth-checkpoint', 'routing_depth_checkpoint'),
                            ('--skill-fgn-checkpoint', 'fgn_checkpoint')):
            argv.extend((option, str(Path(plan[key]).resolve(strict=True))))
        if plan.get('routing_studio', False):
            argv.append('--routing-studio')
    if collect:
        argv.append('--collect-routing-data')
    print(f'Start {case["id"]} / {policy} on physical GPU {gpu}', flush=True)
    result = subprocess.run(argv, cwd=PROJECT_ROOT, check=False)
    print(f'End {case["id"]} / {policy} wrapper={result.returncode}', flush=True)
    if (directory / 'timeout.json').is_file():
        raise TimeoutError(f'GPU {gpu} may still be held by {directory}')


def _summarize(plan, output):
    rows = []
    source = None
    for case in plan['cases']:
        pairing = None
        manifest = _case_manifest(plan, case)
        expected_segment_sha = _sha(Path(manifest)) if manifest else None
        for policy, weights in plan['policies'].items():
            row = read_evaluation_attempt(output / case['id'] / policy)
            if row['status'] == 'verified':
                board, ei, seed, jitter, micro_seed, count, disturbance = _case_key(case)
                expected = dict(board=board, start_mode=case.get('start_mode', 'tabletop'), seed=seed,
                                jitter_mm=jitter, micro_seed=micro_seed, micro_fixtures=count,
                                skill_disturbance_mm=disturbance, routing_policy=policy,
                                routing_checkpoint_sha256=_sha(Path(weights)) if weights else None,
                                skill_fgn_checkpoint_sha256=(_sha(Path(plan['fgn_checkpoint']))
                                    if policy == 'visuotactile' else None),
                                nodes=81, num_envs=2, trials=1, ppo_updates=0, **_case_conditions(case))
                if policy == 'visuotactile':
                    expected.update(
                        stereo_dlo_checkpoint_sha256=_sha(Path(plan['stereo_dlo_checkpoint'])),
                        routing_depth_checkpoint_sha256=_sha(Path(plan['routing_depth_checkpoint'])),
                        stereo_appearance=case['stereo_appearance'],
                    )
                if case.get('max_windows') is not None:
                    expected['max_windows'] = case['max_windows']
                identity = row['actual_case']
                if (row['actual_ei'] != ei or row['segment_manifest_sha256'] != expected_segment_sha
                        or any(identity[key] != value for key, value in expected.items())):
                    raise ValueError(f'verified receipt differs from the paired evaluation plan: {case["id"]}/{policy}')
                actual = (row['lane_offsets_m'], identity['board_spec_sha256'], row['solver_sha256'])
                if pairing is None:
                    pairing = actual
                if pairing != actual:
                    raise ValueError(f'policies do not share seed offsets, board and solver: {case["id"]}')
                if source is None:
                    source = row['source_sha256']
                if source != row['source_sha256']:
                    raise ValueError('native evaluation rows have different source freeze manifests')
            rows.append({'case': case, 'policy': policy, **row})
    groups = []
    partitions = {}
    for row in rows:
        case = row['case']
        key = (case['split'], row['policy'], tuple(_case_conditions(case).values()))
        partitions.setdefault(key, []).append(row)
    for (split, policy, conditions), group in partitions.items():
        n = sum(r['verified_episodes'] for r in group)
        strict = sum(r['strict_successes'] for r in group)
        physical = sum(r['physical_completed'] for r in group)
        quantiles = [r['skills']['active_decision_ms'] for r in group
                     if r['status'] == 'verified' and r['skills'].get('active_decision_ms', {}).get('samples')]
        provisional = [r['provisional_observations'] for r in group if 'provisional_observations' in r]
        provisional_times = [r['skills']['active_decision_ms'] for r in provisional
                             if r['skills'].get('active_decision_ms', {}).get('samples')]
        groups.append({
            'split': split, 'policy': policy, 'planned_episodes': 2 * len(group),
            **dict(zip(_case_conditions({}), conditions, strict=True)),
            'takeover_entered': sum(r.get('takeover_entered', 0) for r in group),
            'takeover_advanced': sum(r.get('takeover_advanced', 0) for r in group),
            'learner_applied_windows': sum(r.get('control', {}).get('applied_windows', 0) for r in group),
            'provisional_episodes': sum(r['episodes'] for r in provisional),
            'provisional_physical_completed': sum(r['physical_completed'] for r in provisional),
            'provisional_decision_ms_case_p95_range': (
                [min(x['p95'] for x in provisional_times), max(x['p95'] for x in provisional_times)]
                if provisional_times else None
            ),
            'verified_episodes': n, 'physical_completed': physical, 'strict_successes': strict,
            'physical_rate': physical / n if n else None,
            'strict_rate': strict / n if n else None,
            'physical_wilson_95_ci': _wilson_95_ci(physical, n) if n else None,
            'strict_wilson_95_ci': _wilson_95_ci(strict, n) if n else None,
            'recovery_triggers': sum(r.get('recovery_triggers', 0) for r in group),
            'native_expert_recoveries': sum(r.get('native_expert_recoveries', 0) for r in group),
            'perturbation_windows': sum(r.get('perturbation_windows', 0) for r in group),
            'decision_ms_case_p50_range': [min(x['p50'] for x in quantiles), max(x['p50'] for x in quantiles)]
            if quantiles else None,
            'decision_ms_case_p95_range': [min(x['p95'] for x in quantiles), max(x['p95'] for x in quantiles)]
            if quantiles else None,
            'statuses': dict(Counter(r['status'] for r in group)),
        })
    return rows, groups


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', nargs='+', choices=(0, 2), type=int, default=[0, 2])
    parser.add_argument('--gpu-min-free-mib', type=int, help='Require this much free memory for each locked GPU')
    parser.add_argument('--case', action='append', help='Run a subset while keeping a common plan')
    parser.add_argument('--policy', action='append', choices=POLICIES)
    parser.add_argument('--collect-routing-data', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--summarize-only', action='store_true')
    mode.add_argument('--runs-only', action='store_true')
    args = parser.parse_args(argv)
    if args.gpu_min_free_mib is not None and args.gpu_min_free_mib < 8192:
        parser.error('--gpu-min-free-mib must be at least 8192')
    args.plan = args.plan.resolve(strict=True)
    plan = _load(args.plan)
    _validate(plan)
    output = ProjectPaths(PROJECT_ROOT).output(args.output)
    if not args.summarize_only:
        jobs = [(case, policy) for case in plan['cases'] for policy in plan['policies']
                if (not args.case or case['id'] in args.case) and (not args.policy or policy in args.policy)]
        if not jobs or len(set(args.gpus)) != len(args.gpus):
            parser.error('select existing jobs and unique GPU indices')
        if args.collect_routing_data and any(
                case['split'] != 'train' for case, _ in jobs):
            parser.error('aggregation data may only be collected on training groups')
        def queue(gpu, subset):
            for job in subset:
                _run_job(job, gpu, plan, collect=args.collect_routing_data,
                         output=output,
                         gpu_min_free_mib=args.gpu_min_free_mib)
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(queue, gpu, jobs[i::len(args.gpus)]) for i, gpu in enumerate(args.gpus)]
            for future in futures:
                future.result()
    if not args.runs_only:
        rows, groups = _summarize(plan, output)
        policy_hashes = {name: _sha(Path(path)) if path is not None else None
                         for name, path in plan['policies'].items()}
        _write(output / 'result.json', {
            'schema': 'dh116-routing-skill-native-evaluation-v1', 'plan_sha256': _sha(args.plan),
            'policy_checkpoint_sha256': policy_hashes,
            'fgn_checkpoint_sha256': _sha(Path(plan['fgn_checkpoint'])) if 'fgn_checkpoint' in plan else None,
            'cases': rows, 'by_split_and_policy': groups,
        })
        print(output / 'result.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
