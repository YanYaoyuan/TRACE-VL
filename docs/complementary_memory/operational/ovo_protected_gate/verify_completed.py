"""Independent completed OVO gate audit: stored lineage/decisions/statistics only.

Run on A100 with its existing NumPy/Transformers tokenizer environment.
No project imports, model forwards, pixel decoding or gate refitting.
"""
from __future__ import annotations

import argparse
import ast
import bisect
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

TASKS = ('EPM', 'ASI', 'HLD', 'OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR')
ARMS = ('recent', 'history', 'gate', 'entropy')
NAMES = [*[f'prompt_projection_{i}' for i in range(32)],
         'full_vocab_entropy', 'top1_logprob', 'top1_top2_logprob_gap']


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(8 << 20), b''):
            result.update(part)
    return result.hexdigest()


def read(path):
    def reject(value):
        raise ValueError(f'nonfinite JSON constant {value}')
    return json.loads(Path(path).read_text(), parse_constant=reject)


class NumericChecks:
    def __init__(self):
        self.count = 0
        self.maximum = 0.

    def close(self, actual, expected, name, tolerance=1e-10):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        require(a.shape == b.shape, f'{name}: shape mismatch')
        require(np.isfinite(a).all() and np.isfinite(b).all(), f'{name}: nonfinite')
        error = float(np.max(np.abs(a-b), initial=0.))
        require(error <= tolerance, f'{name}: difference {error} exceeds {tolerance}')
        self.maximum = max(self.maximum, error)
        self.count += a.size


def schedule(metadata, cutoff):
    values = [frame.get('best_effort_timestamp_time') for frame in metadata['frames']]
    pts = np.asarray([np.nan if value in (None, 'N/A') else float(value) for value in values])
    require(len(pts) > 0 and np.isfinite(pts[0]), 'finite first PTS required')
    finite = np.isfinite(pts)
    keep, high = [], -math.inf
    for index, value in enumerate(pts):
        if finite[index] and value > high:
            keep.append(index)
        if finite[index]:
            high = max(high, float(value))
    valid = np.asarray(keep, dtype=int)
    relative = pts-pts[0]
    require(0 <= cutoff <= relative[valid[-1]]+1e-5, 'query outside valid media')
    slots = np.arange(0., cutoff+1e-8, .5)
    chosen = []
    valid_times = relative[valid].tolist()
    for slot in slots:
        chosen.append(int(valid[max(0, bisect.bisect_right(valid_times, float(slot))-1)]))
    indices = sorted(set(chosen))
    indices = indices[:len(indices)//2*2]
    return indices, relative[indices].reshape(-1, 2).tolist()


def feature_vector(value):
    require(set(value) == {'features', 'feature_names', 'projection_dim', 'projection_seed'},
            'features contain an unexpected field')
    require(value['feature_names'] == NAMES and value['projection_dim'] == 32
            and type(value['projection_dim']) is int
            and value['projection_seed'] == 17 and type(value['projection_seed']) is int,
            'feature schema or projection changed')
    raw = value['features']
    require(isinstance(raw, list) and len(raw) == 35
            and all(type(x) in (int, float) and math.isfinite(x) for x in raw), 'invalid feature vector')
    require(raw[32] >= 0 and raw[33] <= 1e-6 and raw[34] >= 0, 'invalid vocabulary confidence statistics')
    norm = math.sqrt(math.fsum(x*x for x in raw[:32]))
    require(norm <= 1.00001, 'invalid normalized prompt projection')
    return raw


def verify_generation(value, tokenizer):
    require(isinstance(value, dict), 'generation must be an object')
    tokens = value['token_ids']
    require(isinstance(tokens, list) and all(type(x) is int and 0 <= x < len(tokenizer) for x in tokens),
            'invalid generated token IDs')
    require(value['response'] == tokenizer.decode(tokens, skip_special_tokens=True), 'raw token decode mismatch')
    require(type(value['eos']) is bool and type(value['truncated']) is bool
            and value['truncated'] == (not value['eos']), 'invalid generation termination flags')
    require(value['max_new_tokens'] == 16
            and value['predicted_tokens'] == len(tokens)+int(value['eos']) <= 16, 'generation budget changed')
    require(value['stop_reason'] == ('eos' if value['eos'] else 'max_new_tokens'), 'stop reason mismatch')
    require(value['stop_token_id'] == 248044 if value['eos'] else value['stop_token_id'] is None,
            'generation EOS differs from frozen reference contract')


def audit(root):
    started = time.monotonic()
    checks = NumericChecks()
    inputs, report, status = [read(root/name) for name in ('inputs.json', 'report.json', 'status.json')]
    require(status['stage'] == 'completed' and report['completed'] is True, 'evaluation incomplete')
    require(inputs['id'] == digest({k:v for k,v in inputs.items() if k != 'id'}), 'input identity')
    require(report['inputs'] == status['inputs'] == inputs['id'], 'report/status input mismatch')
    require(inputs['training'] is False and inputs['gate_refitting'] is False, 'frozen transfer flags')
    require(inputs['config'] == {'pixels':65536, 'max_new_tokens':16}, 'evaluation configuration')
    report_sha, input_sha = sha(root/'report.json'), sha(root/'inputs.json')
    for phase in ('cpu', 'lint', 'smoke', 'full'):
        jobs = read(root/f'{phase}-jobs.json')
        require(jobs['status'] == 'completed' and all(w['exit_code'] == 0 for w in jobs['workers'].values()),
                f'{phase} workers did not all complete')
    for name, expected in inputs['code'].items():
        path = (root/name).resolve()
        require(path.is_relative_to(root.resolve()) and sha(path) == expected, f'new source hash: {name}')
    base = Path(inputs['reference_root'])
    previous, data, previous_report = [read(base/name) for name in ('inputs.json', 'data.json', 'report.json')]
    require(previous['id'] == digest({k:v for k,v in previous.items() if k != 'id'}) == inputs['reference_inputs'],
            'reference input identity')
    require(data['id'] == digest({k:v for k,v in data.items() if k != 'id'}) == inputs['reference_data_id'],
            'reference data identity')
    require(sha(base/'data.json') == inputs['reference_data_sha256'] == previous['data_sha256'],
            'reference data bytes')
    require(sha(base/'report.json') == inputs['reference_report_sha256'] and previous_report['completed'],
            'reference report bytes')
    for name, expected in previous['code'].items():
        require(sha(base/'source/src/trace_vl'/name) == expected, f'old source hash: {name}')
        require(sha(root/'source/src/trace_vl'/name) == expected, f'copied old helper changed: {name}')
    require(inputs['model_identity'] == data['model_identity'] and inputs['model'] == data['model'],
            'original model identity')
    for name, expected in inputs['model_identity'].items():
        require(sha(Path(inputs['model'])/name) == expected, f'model hash: {name}')
    gate_root = Path(inputs['gate_root'])
    gate, training = read(gate_root/'gate.json'), read(gate_root/'inputs.json')
    require(sha(gate_root/'gate.json') == inputs['gate_sha256'], 'gate file bytes')
    require(gate['id'] == digest({k:v for k,v in gate.items() if k != 'id'}) == inputs['gate_id'], 'gate identity')
    require(training['id'] == digest({k:v for k,v in training.items() if k != 'id'})
            == inputs['gate_training_inputs'] == gate['inputs'], 'gate TRAIN identity')
    require(gate['inputs_sha256'] == sha(gate_root/'inputs.json'), 'TRAIN input bytes')
    require(sha(gate_root/'report.json') == inputs['gate_validation_report_sha256'], 'native pilot report bytes')
    require(sha(gate_root/'independent-verification.json') == inputs['gate_verification_sha256'], 'native pilot audit bytes')
    require(read(gate_root/'independent-verification.json')['verified'] is True, 'native fit audit failed')
    require(gate['validation_used_for_parameter_updates'] is False and gate['hyperparameter_search'] is False
            and gate['train_sources'] == 128 and gate['validation_sources'] == 32, 'fixed TRAIN fit contract')
    require(gate['feature_names'] == [f'{branch}.{name}' for branch in ('recent','history') for name in NAMES],
            'saved joined feature order')
    require(gate['threshold'] == .05 and gate['ridge_lambda'] == 1., 'frozen gate parameters')
    means, scales, coefficients = (np.asarray(gate[name], dtype=np.float64)
                                    for name in ('means','scales','coefficients'))
    require(all(a.shape == (70,) and np.isfinite(a).all() for a in (means,scales,coefficients))
            and (scales > 0).all() and math.isfinite(gate['intercept']), 'finite gate vectors')
    sources = data['sources']
    require(len(sources) == len({s['source_key'] for s in sources}) == 260, 'source population')
    require(sum(len(s['queries']) for s in sources) == 674, 'question population')
    assigned = sum(inputs['shards'], [])
    require(len(assigned) == len(set(assigned)) == 260
            and set(assigned) == {s['source_key'] for s in sources}, 'source shard coverage')
    require(not ({s['video_sha256'] for s in sources} &
                 {s['video_sha256'] for s in training['sources']}), 'TRAIN/OVO media byte overlap')
    model = Path(inputs['model'])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    constant_path = base/'upstream/constant.py'
    raw_constant = constant_path.read_bytes()
    require(hashlib.sha1(f'blob {len(raw_constant)}\0'.encode()+raw_constant).hexdigest()
            == 'b9a03ca03b7e94a93b6fc8173e5b20a9638dbfc1', 'pinned upstream template')
    tree = ast.parse(raw_constant.decode())
    templates = [ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='BR_PROMPT_TEMPLATE' for t in node.targets)]
    require(len(templates) == 1 and isinstance(templates[0], str), 'upstream template data')
    template = templates[0]
    require(len(list((root/'full/sources').glob('*.json'))) == len(report['source_receipts']) == 260,
            'complete source files')
    rows, questions, audits, source_hashes, receipts, old_hashes, source_receipts = [], [], [], {}, {}, {}, {}
    smoke_summary = read(root/'smoke-ok.json')
    require(smoke_summary['passed'] is True and smoke_summary['questions'] == 7
            and smoke_summary['sources'] == 4, 'complete fixed smoke')
    smoke_full_feature_max_difference = 0.
    seen = set()
    for source in sources:
        key = source['source_key']
        path = root/'full/sources'/f'{key}.json'
        require(sha(path) == report['source_receipts'][str(path)], 'new source receipt hash')
        receipts[str(path)] = sha(path)
        record = read(path)
        require(record['completed'] is True and record['inputs'] == inputs['id']
                and record['source_key'] == key and record['video_sha256'] == source['video_sha256'], 'source binding')
        require(record['gate_id'] == gate['id'] and record['gate_sha256'] == inputs['gate_sha256'], 'source gate binding')
        require(record['TRAIN_history_seed'] == 17
                and record['effective_history_seed'] == int(digest(
                    ['complementary-test-a-reservoir-v1',source['source_group'],17])[:8],16)
                and record['memory_seed_rule'] == 'native.memory_seed(source_group,17)', 'history seed transfer')
        require(sha(source['video']) == source['video_sha256'], 'actual media hash')
        require(sha(source['metadata']) == source['metadata_sha256'], 'actual metadata hash')
        metadata = read(source['metadata'])
        indices, times = schedule(metadata, source['queries'][-1]['query_time'])
        require(indices == source['indices'] and len(times) == source['steps'], 'causal frame schedule')
        checks.close(times,source['times'],'frame PTS')
        require(record['steps'] == source['steps'], 'complete source step coverage')
        old_source_path = base/'full/original/sources'/f'{key}.json'
        old_source_sha = sha(old_source_path)
        require(old_source_sha == previous_report['prediction_receipt_sha256'][str(old_source_path)]
                == record['reference_source_sha256'], 'old source receipt')
        source_receipts[str(old_source_path)] = old_source_sha
        old_source = read(old_source_path)
        require(record['decoded_lineage_matches_reference'] is True
                and record['decoded_lineage_sha256'] == old_source['decoded_lineage_sha256'], 'RGB lineage mismatch')
        require(old_source['inputs'] == previous['id'] and old_source['video_sha256'] == source['video_sha256']
                and old_source['steps'] == source['steps'] and old_source['completed'] is True, 'old source identity')
        require(record['parity']['exact_packing'] is True
                and record['parity']['max_full_vocabulary_logit_gap'] <= .5, 'unchanged OVO parity failed')
        if key in inputs['smoke_sources']:
            smoke_path = root/'smoke/sources'/f'{key}.json'
            require(sha(smoke_path) == smoke_summary['source_receipts'][str(smoke_path)], 'smoke receipt hash')
            smoke = read(smoke_path)
            require(smoke['parity']['full_greedy_sequence_equal'] is True, 'smoke native generation parity')
            require(smoke['decoded_lineage_sha256'] == record['decoded_lineage_sha256'], 'smoke/full RGB lineage')
            require(smoke['inputs'] == inputs['id'], 'smoke input identity')
            smoke_rows = {q['id']:q for q in smoke['questions']}
        else:
            smoke_rows = {}
        require(len(record['questions']) == len(source['queries'])
                and record['exact_recent_reproductions'] == record['exact_history_reproductions']
                == len(source['queries']), 'source query/reproduction count')
        by_id = {row['id']:row for row in record['questions']}
        require(len(by_id) == len(record['questions'])
                and set(by_id) == {q['id'] for q in source['queries']}, 'source question identities')
        for question in source['queries']:
            qid, row = question['id'], by_id[question['id']]
            require(qid not in seen and row['completed'] is True and row['inputs'] == inputs['id']
                    and row['source_key'] == key and row['video_sha256'] == source['video_sha256'], 'query binding')
            seen.add(qid)
            n = question['planned_encoder_calls']
            require(n == bisect.bisect_right([pair[-1] for pair in source['times']],question['query_time'])
                    and row['steps_seen'] == n and n > 0, 'causal completed-block count')
            require(row['query_time'] == question['query_time']
                    and row['last_frame_time'] == source['times'][n-1][-1] <= row['query_time'], 'query causality')
            expected_prompt = template.format(question['question'],
                '; '.join(f'{chr(65+i)}. {option}' for i,option in enumerate(question['options']))+';')
            require(row['question_prompt_sha256'] == hashlib.sha256(expected_prompt.encode()).hexdigest(), 'prompt identity')
            old_path = base/'full/original/questions'/f'{digest(qid)}.json'
            checksum = sha(old_path)
            require(checksum == previous_report['prediction_receipt_sha256'][str(old_path)]
                    == row['reference_prediction_sha256'], 'reference prediction hash')
            old_hashes[str(old_path)] = checksum
            old = read(old_path)
            require(old['completed'] is True and old['inputs'] == previous['id'] and old['variant'] == 'original'
                    and old['id'] == qid and old['source_key'] == key and old['steps_seen'] == n
                    and old['question_prompt_sha256'] == row['question_prompt_sha256'], 'old prediction binding')
            require(set(row['predictions']) == {'recent','history','gate'}, 'branch predictions')
            require(row['predictions']['recent'] == old['predictions']['native_recent2']
                    and row['predictions']['history'] == old['predictions']['reservoir40'], 'exact raw reference mismatch')
            require(row['streams']['recent'] == old['streams']['native_recent2']
                    and row['streams']['history'] == old['streams']['reservoir40'], 'stream audit mismatch')
            require(row['read_steps']['recent'] == list(range(max(0,n-2),n))
                    and row['read_steps']['history'] == old['read_steps']['reservoir40'], 'read steps mismatch')
            require(row['streams']['history']['kv_steps'] <= 40
                    and row['streams']['recent']['kv_steps'] == min(2,n), 'read budgets')
            require(row['exact_recent_reference'] is True and row['exact_history_reference'] is True
                    and row['live_KV_values_unchanged'] is True and row['recent_KV_values_unchanged'] is True, 'query isolation flags')
            vectors = [feature_vector(row['features'][arm]) for arm in ('recent','history')]
            vector = vectors[0]+vectors[1]
            predicted = math.fsum((float(x)-float(mean))/float(scale)*float(coefficient)
                                 for x,mean,scale,coefficient in zip(vector,means,scales,coefficients,strict=True))
            predicted += float(gate['intercept'])
            checks.close(row['decision']['predicted_utility'],predicted,'independent gate utility')
            selected = predicted > .05
            require(type(row['decision']['use_history']) is bool and row['decision']['use_history'] == selected,
                    'hard gate decision mismatch')
            require(row['entropy_use_history'] == (vectors[1][32] < vectors[0][32])
                    and type(row['entropy_use_history']) is bool, 'entropy route mismatch')
            require(row['predictions']['gate'] == row['predictions']['history' if selected else 'recent'], 'routed raw generation')
            for arm in ('recent','history'):
                verify_generation(row['predictions'][arm],tokenizer)
            if qid in smoke_rows:
                require(row['predictions'] == smoke_rows[qid]['predictions'], 'smoke/full generation reproduction')
                # Full inference can place a smoke source on a different physical
                # A100. Record any feature-level BF16 drift separately rather
                # than inventing a new unplanned hidden-value equality gate.
                smoke_vectors = [feature_vector(smoke_rows[qid]['features'][arm]) for arm in ('recent','history')]
                smoke_full_feature_max_difference = max(smoke_full_feature_max_difference,
                    max(abs(float(a)-float(b)) for a,b in zip(vector,smoke_vectors[0]+smoke_vectors[1],strict=True)))
            rows.append(row)
            questions.append(question)
        audits.append(record)
        source_hashes[key] = source['video_sha256']
    require(len(seen) == len(rows) == report['questions'] == 674 and report['sources'] == 260, 'complete question coverage')
    require(report['exact_recent_reproductions'] == report['exact_history_reproductions'] == 674, 'complete branch reproductions')
    checks.close(report['costs']['source_seconds'],sum(a['seconds'] for a in audits),'aggregate source seconds')
    checks.close(report['costs']['steps'],sum(s['steps'] for s in sources),'aggregate steps')
    checks.close(report['costs']['peak_allocated_gib'],max(a['peak_allocated_gib'] for a in audits),'joint experiment peak')
    responses = {}
    values = {}
    invalid = {}
    for arm in ARMS:
        responses[arm] = [row['predictions'][('history' if row['entropy_use_history'] else 'recent')
                                          if arm == 'entropy' else arm]['response'] for row in rows]
        values[arm] = np.asarray([[int(chr(65+q['answer']) in response),
                                 int(response.strip() == chr(65+q['answer']))]
                                for q,response in zip(questions,responses[arm],strict=True)],dtype=np.int64)
        invalid[arm] = sum(not (len(text.strip()) == 1 and text.strip() in
                               [chr(65+i) for i in range(len(q['options']))])
                           for q,text in zip(questions,responses[arm],strict=True))
        wanted = report['scores'][arm]
        require(wanted['questions'] == 674 and wanted['official_overall'] is None
                and wanted['upstream_revision'] == 'c34093f9a072d93f9e1c6b923446dfba71f4528e'
                and set(wanted['per_task']) == set(TASKS), 'score scope/revision')
        for task in TASKS:
            ids = [i for i,q in enumerate(questions) if q['task'] == task]
            require(wanted['per_task'][task]['n'] == len(ids), 'task population')
            for col,name in enumerate(('upstream_percent','strict_percent')):
                checks.close(wanted['per_task'][task][name],100*values[arm][ids,col].mean(),f'{arm}/{task}/{name}')
        for category,task_list in (('backward',TASKS[:3]),('realtime',TASKS[3:])):
            for col,name in enumerate(('upstream_percent','strict_percent')):
                score = np.mean([values[arm][[i for i,q in enumerate(questions) if q['task']==t],col].mean()
                                 for t in task_list])*100
                checks.close(wanted['category_macros'][category][name],score,f'{arm}/{category}/{name}')
        export = read(root/'official-format'/f'{arm}.private.json')
        expected_export = {'backward':[],'realtime':[],'forward':[]}
        for q,text in zip(questions,responses[arm],strict=True):
            item = {key:q[key] for key in ('id','video','task','question')}
            item.update(response=text,ground_truth=chr(65+q['answer']))
            expected_export['backward' if q['task'] in TASKS[:3] else 'realtime'].append(item)
        require(export == expected_export,'upstream-format raw export mismatch')
    clusters = {}
    for index,row in enumerate(rows):
        clusters.setdefault(row['video_sha256'],[]).append(index)
    groups = list(clusters.values())
    require(len(groups) == report['exact_byte_clusters'] == 260,'byte cluster coverage')
    counts = np.asarray([[sum(questions[i]['task']==task for i in group) for task in TASKS] for group in groups])
    sample = np.random.default_rng(7).integers(0,len(groups),size=(10000,len(groups)))
    multiplicity = np.zeros((10000,len(groups)),dtype=np.int64)
    np.add.at(multiplicity,(np.arange(10000)[:,None],sample),1)
    denominator = multiplicity@counts
    require((denominator > 0).all(),'bootstrap missing task')
    for first,second in (('gate','recent'),('gate','history'),('entropy','recent')):
        delta = values[first]-values[second]
        sums = np.asarray([[delta[[i for i in group if questions[i]['task']==task]].sum(0)
                            for task in TASKS] for group in groups])
        draws = (multiplicity@sums.reshape(len(groups),-1)).reshape(10000,9,2)/denominator[:,:,None]
        point = sums.sum(0)/counts.sum(0)[:,None]
        wanted = report['contrasts'][f'{first}_minus_{second}']
        for col,name in enumerate(('upstream','strict')):
            for category,selected in (('backward',slice(0,3)),('realtime',slice(3,9))):
                x = 100*draws[:,selected,col].mean(1)
                target = wanted[name][category]
                checks.close(target['delta_pp'],100*point[selected,col].mean(),'paired task-macro point')
                checks.close(target['ci95_pp'],np.quantile(x,[.025,.975]),'paired 95 interval')
                checks.close(target['ci97_5_pp'],np.quantile(x,[.0125,.9875]),'paired 97.5 interval')
            x = 50*(draws[:,:3,col].mean(1)+draws[:,3:,col].mean(1))
            checks.close(wanted[name]['MC_two_category_average']['delta_pp'],
                         50*(point[:3,col].mean()+point[3:,col].mean()),'paired MC point')
            checks.close(wanted[name]['MC_two_category_average']['ci95_pp'],
                         np.quantile(x,[.025,.975]),'paired MC interval')
    chosen = np.asarray([row['decision']['use_history'] for row in rows],dtype=bool)
    require(int(chosen.sum()) == report['gate_history_questions'],'overall route count')
    for task in TASKS:
        ids = [i for i,q in enumerate(questions) if q['task']==task]
        require(int(chosen[ids].sum()) == report['gate_history_by_task'][task],'task route count')
    require(report['bootstrap'] == {'draws':10000,'seed':7,'clusters':'exact video bytes'}
            and report['official_overall'] is None,'reported bootstrap/scope')
    require(sha(root/'inputs.json') == input_sha and sha(root/'report.json') == report_sha
            and sha(gate_root/'gate.json') == inputs['gate_sha256'],'top-level artifact changed during audit')
    for path,expected in {**receipts,**old_hashes,**source_receipts}.items():
        require(sha(path) == expected,'source/reference changed during audit')
    posthoc = {}
    for category,tasks in (('backward',TASKS[:3]),('realtime',TASKS[3:]),('all',TASKS)):
        selected = np.asarray([q['task'] in tasks for q in questions])
        posthoc[category] = {}
        for col,name in enumerate(('upstream','strict')):
            recent,history = values['recent'][:,col].astype(bool),values['history'][:,col].astype(bool)
            posthoc[category][name] = {
                'questions':int(selected.sum()),'gate_history_choices':int((selected&chosen).sum()),
                'history_selected_gain_over_recent':int((selected&chosen&~recent&history).sum()),
                'history_selected_loss_vs_recent':int((selected&chosen&recent&~history).sum()),
                'missed_history_rescues':int((selected&~chosen&~recent&history).sum()),
                'avoided_history_losses':int((selected&~chosen&recent&~history).sum())}
    result = {'verified':True,'inputs':inputs['id'],'report_sha256':report_sha,'gate_sha256':inputs['gate_sha256'],
              'checked_unix':time.time(),'seconds':time.monotonic()-started,
              'source_records':260,'question_records':674,'unique_branch_generations_token_decoded':1348,
              'exact_recent_reproductions':674,'exact_history_reproductions':674,
              'new_source_receipt_hashes':len(receipts),'old_source_receipt_hashes':len(source_receipts),
              'old_question_receipt_hashes':len(old_hashes),'model_file_hashes':len(inputs['model_identity']),
              'new_source_code_hashes':len(inputs['code']),'media_file_hashes':260,'metadata_file_hashes':260,
              'numeric_entries_checked':checks.count,'maximum_numeric_difference':checks.maximum,
              'independent_gate_sum':'stdlib math.fsum over saved TRAIN normalization and coefficients',
              'independent_bootstrap':'first-occurrence byte clusters with multiplicity matrix products',
              'format_invalid_counts':invalid,'gate_history_questions':int(chosen.sum()),
              'smoke_full_feature_max_difference':smoke_full_feature_max_difference,
              'posthoc_branch_success_decomposition':posthoc,'posthoc_scope':'Descriptive correctness/branch-choice counts, not causal historical-necessity or a tuned model.',
              'model_forwards':0,'project_imports':0,'tokenizer_only':True,'official_overall':None,
              'scope':'Independent stored-artifact/lineage/token/decision/scoring/statistics verification. No pixel or model regeneration, grounding certification or official overall claim.'}
    destination = root/'independent-verification.json'
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(temporary,destination)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root),sort_keys=True,allow_nan=False),flush=True)
