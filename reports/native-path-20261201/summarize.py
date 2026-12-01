"""Complete R/F native-path control report; never inspect partial quality."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path


ARMS = ('recent', 'full')
SUBJECTS = ('initial_recent', 'recent', 'full')
DRAWS, SEED = 4000, 23


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def gate(root, cfg):
    missing = []
    for arm in ARMS:
        for name in ('run.json', 'initialization.json', 'metrics.jsonl', 'checkpoint-000256/complete.json'):
            path = root / 'train' / arm / name
            if not path.is_file():
                missing.append(str(path))
    for dataset in ('nextqa', 'ovo'):
        for subject in SUBJECTS:
            folder = root / 'eval' / dataset / subject
            for name in ('run.json', 'predictions.jsonl', 'report.json'):
                if not (folder / name).is_file():
                    missing.append(str(folder / name))
    require(not missing, 'Complete native-path comparison held; missing: ' + ', '.join(missing[:10]))
    for arm in ARMS:
        marker = read(root / 'train' / arm / 'checkpoint-000256/complete.json')
        require(marker.get('update') == 256 and bool(marker.get('files')), 'native checkpoint incomplete')
    for dataset in ('nextqa', 'ovo'):
        for subject in SUBJECTS:
            marker = read(root / 'eval' / dataset / subject / 'report.json')
            require(marker.get('completed') is True and marker.get('n') == cfg['evaluation'][dataset]['questions'],
                    'native complete-cohort marker differs')


def audit_training(root, cfg, package):
    import torch
    from trace_vl.core_vlm.data import read_split
    from trace_vl.core_vlm.train import checked_checkpoint

    require(sha(root / 'train.jsonl') == cfg['data']['manifest_sha256'], 'TRAIN bytes changed')
    require(sha(root / 'schedule.json') == cfg['data']['schedule_sha256'], 'schedule changed')
    require(sha(root / 'qualification.json') == cfg['data']['parent_qualification_sha256'], 'inherited qualification changed')
    rows = sorted(read_split(root / 'train.jsonl', 'train'), key=lambda row: row['id'])
    require(len(rows) == 2418 and len({r.get('source_group', r['video']) for r in rows}) == 833,
            'inherited TRAIN population differs')
    schedule = read(root / 'schedule.json')
    runs, receipts, audits = {}, {}, {}
    common_initial, common_code, realized = None, None, None
    for arm in ARMS:
        folder = root / 'train' / arm
        run, initial = read(folder / 'run.json'), read(folder / 'initialization.json')
        settings = run['config']
        prefix = cfg['training']['arms'][arm]['native_prefix']
        require(settings.get('native_prefix', 'all') == prefix
                and settings.get('allow_native_observation_migration') is True
                and settings.get('temporal', 'none') == settings.get('side_attention', 'none') == 'none',
                'native arm/migration or module scope differs')
        require(run['world_size'] == 4 and settings['updates'] == 256 and settings['steps'] == 64
                and settings['recent_dense_steps'] == 2 and settings['pixels'] == 65536
                and settings['rank'] == 8 and settings['lr'] == 2e-5 and settings['seed'] == 17
                and settings['pool_grid'] == [4, 4] and settings.get('preservation_weight', 0) == 0
                and settings['accumulation'] * settings.get('microbatch_size', 1) * 4 == 16,
                'native training budget differs')
        require(run['manifest_sha256'] == cfg['data']['manifest_sha256']
                and run['ids'] == [r['id'] for r in rows], 'native TRAIN identity differs')
        require(initial['run'] == run['id'] and initial['parameter_groups']['temporal']['parameters'] == 0,
                'native control contains added visual parameters')
        common = initial['lora_sha256']
        if common_initial is None:
            common_initial, common_code = common, run['code']
        else:
            require(common == common_initial and run['code'] == common_code, 'native initialization/source differ')
        for name, expected in run['code'].items():
            require(sha(package / name) == expected, 'executed native training source changed: ' + name)
        for name, expected in cfg['data']['visual_producer_hashes'].items():
            require(run['code'][name] == expected, 'inherited visual feature producer differs: ' + name)
        origin = run['initial_checkpoint']
        for key in ('run', 'update', 'adapter_sha256', 'files'):
            require(origin[key] == cfg['common_initialization']['receipt'][key], 'common Plain128 authentication differs')
        migration = origin['native_observation_migration']
        require(migration['authorized'] is True and migration['from_steps'] == 16
                and migration['to_steps'] == 64 and migration['to_native_prefix'] == prefix
                and migration['optimizer_reused'] is False, 'native migration was not explicit/fresh')
        checkpoint = folder / 'checkpoint-000256'
        receipt = checked_checkpoint(checkpoint, run['id'])
        state = torch.load(checkpoint / 'training.pt', map_location='cpu', weights_only=True)
        require(all('lora_' in name for name in state['parameters']), 'native checkpoint contains non-LoRA trainable parameters')
        metrics = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line.strip()]
        require(state['metrics'] == metrics and state['update'] == 256 and len(state['rng']) == 4
                and [m['update'] for m in metrics] == list(range(1, 257)), 'native final checkpoint/log coverage differs')
        order = []
        for item in metrics:
            ids = item['question_ids_by_rank']
            require(len(ids) == 4 and all(len(rank) == 4 for rank in ids), 'native rank QA count differs')
            for key in ('lora_gradient_norm_after_clip', 'lora_parameter_update_l2', 'lr', 'seconds_per_update'):
                require(math.isfinite(item[key]) and item[key] > 0, 'native LoRA failed to learn: ' + key)
            require(item['temporal_gradient_norm_after_clip'] == 0 and item['temporal_parameter_update_l2'] == 0,
                    'native control updated an added visual module')
            require(item['teacher_questions'] == 0, 'native control used an auxiliary teacher')
            order.append((ids, item['lr'], item['answer_tokens'], item['teacher_questions']))
        require([item[0] for item in order] == schedule, 'native realized QA schedule differs')
        exposed = [qid for item in order for rank in item[0] for qid in rank]
        require(len(exposed) == 4096 and len(set(exposed)) == 2418, 'native presentation count differs')
        if realized is None:
            realized = order
        else:
            require(order == realized, 'native matched QA/LR/answer-token schedule differs')
        runs[arm], receipts[arm] = run, receipt
        audits[arm] = {'passed': True, 'run': run['id'], 'native_prefix': prefix,
            'updates': 256, 'qa_presentations': 4096, 'distinct_QAs': 2418, 'repeat_presentations': 1678,
            'source_videos': 833, 'initial_lora_sha256': common, 'added_parameters': 0,
            'trainable_parameters': initial['trainable_parameters'], 'migration': migration,
            'checkpoint': receipt, 'metrics_sha256': sha(folder / 'metrics.jsonl'),
            'sum_update_wall_seconds': sum(m['seconds_per_update'] for m in metrics),
            'peak_allocated_gib': max(m['peak_allocated_gib_max'] for m in metrics)}
        del state
    require(runs['recent']['model'] == runs['full']['model'], 'native base model differs')
    return {'passed': True, 'arms': audits, 'source_code': common_code,
            'model': runs['recent']['model'], 'schedule_sha256': cfg['data']['schedule_sha256']}, receipts


def aggregate(rows, metrics):
    n = len(rows)
    return {"questions": n, "strict_correct": sum(metrics[r["id"]]["strict"] for r in rows),
            "strict_accuracy": sum(metrics[r["id"]]["strict"] for r in rows) / n,
            "choice_correct": sum(metrics[r["id"]]["choice"] for r in rows),
            "choice_accuracy": sum(metrics[r["id"]]["choice"] for r in rows) / n,
            "valid_format": sum(metrics[r["id"]]["format"] for r in rows),
            "format_fraction": sum(metrics[r["id"]]["format"] for r in rows) / n,
            "gold_option_nll": statistics.mean(metrics[r["id"]]["nll"] for r in rows)}


def paired(rows, alternative, reference, *, macro=False):
    """Source-cluster percentile bootstrap; preserve per-QA or task-macro weight."""
    import numpy as np

    sources = sorted({r.get("source_group", r["video"]) for r in rows})
    tasks = sorted({r.get("task", "unspecified") for r in rows}) if macro else ["all"]
    source_index = {value: i for i, value in enumerate(sources)}
    task_index = {value: i for i, value in enumerate(tasks)}
    sums = np.zeros((len(sources), len(tasks), 3), dtype=np.float64)
    counts = np.zeros((len(sources), len(tasks)), dtype=np.float64)
    for row in rows:
        i = source_index[row.get("source_group", row["video"])]
        j = task_index[row.get("task", "unspecified")] if macro else 0
        p, r = alternative[row["id"]], reference[row["id"]]
        sums[i, j] += (r["nll"] - p["nll"], 100 * (p["strict"] - r["strict"]),
                       100 * (p["choice"] - r["choice"]))
        counts[i, j] += 1
    point = (sums.sum(0) / counts.sum(0)[:, None]).mean(0)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(sources), size=(DRAWS, len(sources)))
    draw_counts = counts[draws].sum(1)
    valid = (draw_counts > 0).all(1)
    require(int(valid.sum()) >= DRAWS // 2, "too few defined source-cluster task-macro replicates")
    values = (sums[draws[valid]].sum(1) / draw_counts[valid, :, None]).mean(1)
    bounds = np.quantile(values, (.025, .975), axis=0)
    labels = ("nll_gain_reference_minus_alternative", "strict_gain_pp", "choice_gain_pp")
    return {"questions": len(rows), "source_clusters": len(sources), "task_macro": macro,
            "bootstrap_draws": DRAWS, "defined_draws": int(valid.sum()), "seed": SEED,
            "method": "source-cluster percentile95%; per-question weighted" if not macro
                      else "source-cluster percentile95%; equal mean over original task labels; undefined draws excluded",
            **{name: {"estimate": float(point[i]), "ci95": [float(bounds[0, i]), float(bounds[1, i])]}
               for i, name in enumerate(labels)}}



def score(rows, predictions, run_id):
    from trace_vl.core_vlm.control import score_answer

    metrics = {}
    for row in rows:
        item = predictions[row['id']]
        require(item['run'] == run_id, 'prediction run differs')
        values = item['option_logits']
        require(len(values) == len(row['options']) and all(math.isfinite(x) for x in values), 'invalid option logits')
        choice = max(range(len(values)), key=values.__getitem__)
        maximum = max(values)
        nll = maximum + math.log(math.fsum(math.exp(x - maximum) for x in values)) - values[row['answer']]
        require(choice == item['choice'] and math.isclose(nll, item['gold_option_nll'], rel_tol=1e-6, abs_tol=1e-6),
                'choice/NLL cannot be reconstructed')
        strict = score_answer(item['answer'], row)
        metrics[row['id']] = {'strict': int(strict['correct']), 'choice': int(choice == row['answer']),
                              'format': int(strict['parsed'] is not None), 'nll': nll}
    return metrics


def load_evaluations(root, cfg, package, training, checkpoints):
    from trace_vl.core_vlm.data import read_split

    collections, evidence, shared_code = {}, {}, None
    for dataset in ('nextqa', 'ovo'):
        info = cfg['evaluation'][dataset]
        require(sha(info['manifest']) == info['sha256'], 'native development manifest changed')
        rows = read_split(Path(info['manifest']), 'val')
        require(len(rows) == info['questions'], 'native cohort count differs')
        ids = {r['id'] for r in rows}
        subjects, runs, reference_observations = {}, {}, None
        for subject in SUBJECTS:
            folder = root / 'eval' / dataset / subject
            run = read(folder / 'run.json')
            require(run['model'] == training['model'] and run['manifest_sha256'] == info['sha256']
                    and set(run['ids']) == ids and len(run['ids']) == len(ids), 'native evaluation identity differs')
            require(run['config']['steps'] == 64 and run['config']['pixels'] == 65536
                    and run['config']['max_new_tokens'] == 8, 'native evaluation observation/generation budget differs')
            expected = cfg['common_initialization']['receipt'] if subject == 'initial_recent' else checkpoints[subject]
            for key in ('run', 'update', 'adapter_sha256', 'files'):
                require(run['checkpoint'][key] == expected[key], 'native evaluation checkpoint differs')
            if shared_code is None:
                shared_code = run['code']
            else:
                require(run['code'] == shared_code, 'native evaluation source differs')
            for name, expected_hash in run['code'].items():
                require(sha(package / name) == expected_hash, 'native evaluator source changed: ' + name)
            items = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines() if line.strip()]
            found = {item['id']: item for item in items}
            require(len(items) == len(found) == len(rows) and set(found) == ids, 'native prediction coverage differs')
            observations = {}
            for row in rows:
                item = found[row['id']]
                require(item['run'] == run['id'] and item['video'] == row['video'], 'native prediction identity differs')
                obs, proof = item['observation'], item['architecture']
                flat = [time for pair in obs['frame_times'] for time in pair]
                require(obs['video_sha256'] == run['videos'][row['video']]
                        and 4 <= len(flat) <= 128 and len(flat) % 2 == 0
                        and len(set(obs['frame_indices'])) == len(flat)
                        and all(a < b for a, b in zip(flat, flat[1:]))
                        and max(flat) <= obs['query_time'], 'native actual observation is noncausal/repeated')
                prefix = 'all' if subject == 'full' else 'recent'
                require(proof['native_prefix'] == prefix and proof.get('side_readers') is False
                        and proof.get('carried_lm_state') is False
                        and proof['lm_prefix_frame_times'] == (flat if prefix == 'all' else flat[-4:]),
                        'native evaluated prefix/module scope differs')
                observations[row['id']] = obs
            if reference_observations is None:
                reference_observations = observations
            else:
                require(observations == reference_observations, 'native observed inputs differ across subjects')
            subjects[subject], runs[subject] = found, run
            evidence[f'{dataset}/{subject}'] = {'run_sha256': sha(folder / 'run.json'),
                'predictions_sha256': sha(folder / 'predictions.jsonl'), 'run': run['id']}
        for row in rows:
            require(subjects['initial_recent'][row['id']]['architecture']['native_input_ids_sha256']
                    == subjects['recent'][row['id']]['architecture']['native_input_ids_sha256'],
                    'initial/trained recent native prompt differs')
        collections[dataset] = {'rows': rows, 'predictions': subjects, 'runs': runs,
                                'observations': reference_observations}
    # All new source/checkpoint/input gates above precede quality computation.
    for group in collections.values():
        group['metrics'] = {subject: score(group['rows'], found, group['runs'][subject]['id'])
                            for subject, found in group['predictions'].items()}
    return collections, evidence


def optional_unary(root, cfg, package, collections):
    """Only reached after ALL new comparisons pass their complete-input gates."""
    try:
        old = {}
        for dataset, group in collections.items():
            folder = Path(cfg['parent_t2_root']) / 'eval' / dataset / 'unary'
            require(read(folder / 'report.json')['completed'] is True, 'old unary incomplete')
            run = read(folder / 'run.json')
            require(run['manifest_sha256'] == cfg['evaluation'][dataset]['sha256']
                    and run['model'] == group['runs']['recent']['model'], 'old unary base/cohort differs')
            for name, expected in cfg['data']['visual_producer_hashes'].items():
                require(run['code'][name] == expected == sha(package / name), 'old unary visual producer differs')
            require(run['code']['t2_native.py'] == sha(package / 't2_native.py'), 'old current-prefix slicer differs')
            items = [json.loads(line) for line in (folder / 'predictions.jsonl').read_text().splitlines() if line.strip()]
            found = {item['id']: item for item in items}
            require(len(items) == len(found) == len(group['rows']) and set(found) == {r['id'] for r in group['rows']},
                    'old unary IDs differ')
            for row in group['rows']:
                item, current = found[row['id']], group['predictions']['recent'][row['id']]
                require(item['observation'] == current['observation']
                        and item['architecture']['lm_prefix_frame_times'] == current['architecture']['lm_prefix_frame_times'],
                        'old unary observations/current frames differ')
            old[dataset] = (found, run['id'], sha(folder / 'predictions.jsonl'))
        result = {'status': 'identity-gated contextual comparison',
                  'caveat': 'T2 unary has added trained reader parameters; this is not isolated capacity-matched attribution',
                  'sign': 'accuracy S-minus-R; positive NLL(R)-NLL(S) favors S', 'datasets': {}}
        for dataset, (found, run_id, prediction_hash) in old.items():
            group = collections[dataset]
            values = score(group['rows'], found, run_id)
            result['datasets'][dataset] = {'unary': aggregate(group['rows'], values),
                'unary_vs_recent': paired(group['rows'], values, group['metrics']['recent']),
                'predictions_sha256': prediction_hash}
        return result
    except (OSError, KeyError, ValueError, TypeError) as error:
        return {'status': 'held; excluded from primary controls', 'reason': str(error)}


def compute(collections):
    from trace_vl.core_vlm.score_ovo import BACKWARD, REALTIME

    result = {}
    for dataset, group in collections.items():
        rows, values = group['rows'], group['metrics']
        item = {'subjects': {name: aggregate(rows, values[name]) for name in SUBJECTS},
                'contrasts': {'training_recent_vs_initial': paired(rows, values['recent'], values['initial_recent']),
                              'history_full_vs_recent': paired(rows, values['full'], values['recent'])},
                'by_task': {task: {name: aggregate([r for r in rows if r['task'] == task], values[name])
                                   for name in SUBJECTS} for task in sorted({r['task'] for r in rows})},
                'actual_frame_counts': dict(Counter(len(group['observations'][r['id']]['frame_indices']) for r in rows))}
        if dataset == 'ovo':
            item['category_task_macros'] = {}
            for category, tasks in (('backward', BACKWARD), ('realtime', REALTIME)):
                selected = [r for r in rows if r['task'] in tasks]
                if not selected:
                    continue
                labels = sorted({r['task'] for r in selected})
                macros = {}
                for name in SUBJECTS:
                    task_scores = [aggregate([r for r in selected if r['task'] == task], values[name]) for task in labels]
                    macros[name] = {key: statistics.mean(item[key] for item in task_scores)
                                    for key in ('strict_accuracy', 'choice_accuracy', 'gold_option_nll', 'format_fraction')}
                item['category_task_macros'][category] = {'task_labels': labels, 'subjects': macros,
                    'contrasts': {'training_recent_vs_initial': paired(selected, values['recent'], values['initial_recent'], macro=True),
                                  'history_full_vs_recent': paired(selected, values['full'], values['recent'], macro=True)}}
        result[dataset] = item
    return result


def render(report):
    lines = ['# Native-path controls: complete development comparison', '',
        'R and F each trained for256 updates /4,096 QA presentations on2,418 distinct TRAIN QAs /833 sources, from the same authenticated Plain128 LoRA. There are no added visual/reader parameters. All six new evaluations passed their complete-input gates before quality was inspected.', '',
        'This is offline uniform128-frame sampled-prefix evaluation. Initial recent is re-evaluated under this exact observation; the old Plain32 score is not used as a matched reference. R versus initial measures additional recent-path training. F versus R changes history, token budget and computation; it is not a pure isolated-causality comparison.', '']
    for dataset, item in report['results'].items():
        lines += ['## ' + dataset, '', '| Subject | Strict correct | Strict % | Choice correct | Choice % | Valid format | Gold-option NLL |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for name, value in item['subjects'].items():
            lines.append(f"| {name} | {value['strict_correct']}/{value['questions']} | {100*value['strict_accuracy']:.3f} | {value['choice_correct']}/{value['questions']} | {100*value['choice_accuracy']:.3f} | {value['valid_format']}/{value['questions']} | {value['gold_option_nll']:.6f} |")
        lines += ['', 'Positive NLL gain favors R over initial, or F over R respectively. Accuracy gains use the same alternative-minus-reference direction.', '', '| Contrast | NLL gain [95% CI] | Strict gain pp [95% CI] | Choice gain pp [95% CI] |', '| --- | ---: | ---: | ---: |']
        for name, contrast in item['contrasts'].items():
            cells = []
            for key in ('nll_gain_reference_minus_alternative', 'strict_gain_pp', 'choice_gain_pp'):
                value = contrast[key]
                cells.append(f"{value['estimate']:+.5f} [{value['ci95'][0]:+.5f}, {value['ci95'][1]:+.5f}]")
            lines.append('| ' + name + ' | ' + ' | '.join(cells) + ' |')
        if dataset == 'ovo':
            lines += ['', 'Available OVO task-category macros, kept separate; no official overall score:', '', '| Category | Subject | Strict macro % | Choice macro % | NLL macro |', '| --- | --- | ---: | ---: | ---: |']
            for category, group in item['category_task_macros'].items():
                for name, value in group['subjects'].items():
                    lines.append(f"| {category} | {name} | {100*value['strict_accuracy']:.3f} | {100*value['choice_accuracy']:.3f} | {value['gold_option_nll']:.6f} |")
        lines += ['', 'Per-task counts, actual-frame inventory and source-paired task-macro intervals are retained in final_report.json.', '']
    lines += ['## Context and limits', '',
        'Both signs are reported; no requirement that both contrasts be positive is imposed. Strict, option and format results remain separate. These reused development cohorts, one seed and short training do not establish a new architecture, continuous streaming memory, or publication-level generalization.', '',
        'Optional T2 unary comparison status: ' + report['optional_t2_unary']['status'] + '.',
        'Any S−R comparison has extra reader parameters and a different trained path. It is contextual rather than isolated capacity-matched attribution. Its signed estimates and identity evidence are in final_report.json.', '',
        'Training checkpoint integrity, identical QA/LR schedules and initial LoRA, zero added-module parameters, real LoRA gradients/updates, executed source hashes and shared observations were audited. Costs include the realized cache/preparation work; they are not isolated module throughput.', '']
    optional = report['optional_t2_unary']
    if 'datasets' in optional:
        lines += ['## Optional T2 unary S versus R', '',
            'Positive accuracy differences are S−R; positive NLL(R)−NLL(S) favors S. S has extra reader parameters.', '',
            '| Dataset | S−R strict pp [95% CI] | S−R choice pp [95% CI] | NLL(R)−NLL(S) [95% CI] |',
            '| --- | ---: | ---: | ---: |']
        for dataset, value in optional['datasets'].items():
            cells = []
            for key in ('strict_gain_pp', 'choice_gain_pp', 'nll_gain_reference_minus_alternative'):
                item = value['unary_vs_recent'][key]
                cells.append(f"{item['estimate']:+.5f} [{item['ci95'][0]:+.5f}, {item['ci95'][1]:+.5f}]")
            lines.append('| ' + dataset + ' | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = read(root / 'protocol.json')
    gate(root, cfg)
    package = root / 'source/src/trace_vl/core_vlm'
    sys.path.insert(0, str(root / 'source/src'))
    training, checkpoints = audit_training(root, cfg, package)
    collections, evidence = load_evaluations(root, cfg, package, training, checkpoints)
    report = {'complete': True, 'protocol': cfg['protocol'], 'scope': cfg['scope'],
              'training_audit': training, 'prediction_evidence': evidence, 'results': compute(collections),
              'optional_t2_unary': optional_unary(root, cfg, package, collections),
              'bootstrap': {'draws': DRAWS, 'seed': SEED, 'confidence': .95, 'unit': 'source-video'},
              'summarizer_sha256': sha(Path(__file__)), 'protocol_sha256': sha(root / 'protocol.json')}
    from trace_vl.v3.run_io import atomic_text
    atomic_text(root / 'final_report.json', json.dumps(report, indent=2, allow_nan=False) + '\n')
    atomic_text(root / 'RESULTS.md', render(report))
    print(json.dumps({'complete': True, 'root': str(root), 'report': str(root / 'final_report.json')}), flush=True)


if __name__ == '__main__':
    main()
