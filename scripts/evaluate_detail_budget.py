#!/usr/bin/env python3
"""Same-checkpoint native-coordinate detail controls; no model training.

The frozen release supplies the unchanged vision producer and original grid256
initialization. New consumers live in an external module namespace. No existing
run or imported producer is edited. Full-FA access is explicit in every cell.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types

POLICIES = ('grid4', 'random', 'residual')
RANDOM_SEEDS = (17, 23, 41)


def need(value, code):
    if not value:
        raise ValueError(code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n'
    if immutable and path.exists():
        need(path.read_text() == raw, 'immutable_detail_identity_changed')
        return
    fd, name = tempfile.mkstemp(prefix='.detail-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                need(path.read_text() == raw, 'immutable_detail_unit_race_changed')
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def configuration(path):
    path = Path(path).resolve()
    config = read(path)
    need(config['schema'] == 'trace-detail-budget-native-controls-v1'
         and config['policies'] == list(POLICIES) and config['random_seeds'] == list(RANDOM_SEEDS)
         and config['history_FA_policy'] == 'full' and config['questions'] == 512,
         'fixed_complete512_detail_controls_required')
    repo = Path(__file__).resolve().parents[1]
    for name, pin in config['source_sha256'].items():
        need(sha(repo/name) == pin, 'detail_consumer_source_changed_'+name)
    for key in ('loader_script', 'loader_config', 'cache_template_run', 'dev_manifest',
                'dev_media_index', 'train_manifest', 'train_media_index'):
        need(sha(config[key]) == config[key+'_sha256'], 'detail_external_pin_changed_'+key)
    return path, config, repo


def exact_observation_id(row):
    # Available before decoding. Frozen sample cache verifies original pixels,
    # native layout and actual PTS; unit proof also records actual step geometry.
    return digest([row['video'], row.get('media_sha256'), row.get('observation', {}),
                   row.get('query_time'), row.get('protocol')])


def rows_and_identity(config_path, config):
    rows = [json.loads(line) for line in Path(config['dev_manifest']).read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r:r['id'])
    need(len(rows) == len({r['id'] for r in rows}) == 512
         and all(r['split'] == 'val' and isinstance(r['source_group'], str) for r in rows),
         'frozen512_source_disjoint_development_population_required')
    identity = {'schema':'trace-detail-budget-screen-v1', 'expected_ids':[r['id'] for r in rows],
        'policies':list(POLICIES), 'random_seeds':list(RANDOM_SEEDS), 'config_sha256':sha(config_path),
        'checkpoint_sha256':config['parent_complete_sha256'],
        'source_group_by_id':{r['id']:r['source_group'] for r in rows},
        'gold_by_id':{r['id']:r['answer'] for r in rows},
        'options_count_by_id':{r['id']:len(r['options']) for r in rows},
        'observation_id_by_id':{r['id']:exact_observation_id(r) for r in rows},
        'model_training_started':False, 'full_history_FA':True, 'recent_dense_steps':2,
        'frozen_parent_checkpoint':config['parent_checkpoint'], 'reader_trainable':False,
        'selection_uses_question_or_gold':False, 'constant_memory_streaming_claim':False,
        'scope':'Frozen-reader spatial-control screen; cannot establish trained-writer efficacy or novelty.'}
    identity['id'] = digest(identity)
    return rows, identity


def load_runtime(config, repo):
    loader = module_at('trace_detail_original_parent_loader', config['loader_script'])
    bb, net, construction = loader.build_history_model(config['loader_config'], 'capacity', 'cuda:0')
    torch = importlib.import_module('torch')
    torch.set_num_threads(config.get('torch_threads', 4))
    helper = importlib.import_module('trace_vl.core_vlm.protected_state_training')
    parent, receipt = helper.parent_training(config['model'])
    proof = helper.verify_initialization(net, parent)
    need(receipt['adapter_sha256'] == config['parent_parameter_sha256']
         and sha(Path(config['parent_checkpoint'])/'complete.json') == config['parent_complete_sha256']
         and proof['gates_zero'] is True, 'same_original_grid256_function_required')
    net.eval()
    net.requires_grad_(False)
    # No new module is inserted into the authenticated trace_vl release.
    package = types.ModuleType('trace_detail_new')
    package.__path__ = [str(repo/'src/trace_vl/core_vlm')]
    sys.modules['trace_detail_new'] = package
    sys.modules['trace_detail_new.qa'] = importlib.import_module('trace_vl.core_vlm.qa')
    pool = module_at('trace_detail_new.detail_budget', repo/'src/trace_vl/core_vlm/detail_budget.py')
    wrapper = module_at('trace_detail_new.detail_budget_native', repo/'src/trace_vl/core_vlm/detail_budget_native.py')
    core = module_at('trace_detail_explicit_full_FA_core', Path(config['loader_repo'])/'src/trace_vl/core_vlm/history_attention.py')
    return types.SimpleNamespace(bb=bb, net=net, torch=torch, helper=helper, pool=pool,
        wrapper=wrapper, core=core, parent_proof=proof, construction=construction)


def make_samples(runtime, config, *, engineering=False):
    t = read(config['loader_config'])['training']
    rows_raw = [json.loads(x) for x in Path(config['train_manifest'] if engineering else config['dev_manifest']).read_text().splitlines() if x.strip()]
    if engineering:
        rows_raw.sort(key=lambda r:digest([17,r['id']]))
        rows_raw = rows_raw[:2]
    data = importlib.import_module('trace_vl.core_vlm.data')
    normalized = data.read_split(Path(config['train_manifest'] if engineering else config['dev_manifest']), 'train' if engineering else 'val')
    wanted = {r['id'] for r in rows_raw}
    rows = sorted([r for r in normalized if r['id'] in wanted], key=lambda r:r['id'])
    old = read(config['cache_template_run'])
    old_eval = module_at('trace_detail_frozen_cache_factory', config['cache_factory_script'])
    cfg, run = old_eval.static_cache_run(runtime.helper, old, rows,
        config['train_media_index'] if engineering else config['dev_media_index'],
        config['train_manifest_sha256'] if engineering else config['dev_manifest_sha256'],
        Path(config['run_root'])/'engineering/features' if engineering else config['dev_feature_cache'],
        {'manifest':config['train_manifest'] if engineering else config['dev_manifest']})
    # This is the original authenticated frozen feature producer. Selection is
    # a downstream consumer and never changes its dense numeric cache identity.
    return rows, runtime.helper.training_samples(runtime.bb, cfg, rows, run)


def path_for(root, qid, policy, seed):
    return Path(root)/'private/questions'/policy/f'seed{seed}'/(hashlib.sha256(qid.encode()).hexdigest()+'.json')


def validate_existing(v, identity, row, policy, seed):
    need(v['run'] == identity['id'] and v['id'] == row['id'] and v['policy'] == policy
         and v['seed'] == seed and v['config_sha256'] == identity['config_sha256']
         and v['checkpoint_sha256'] == identity['checkpoint_sha256']
         and v['observation_id'] == identity['observation_id_by_id'][row['id']],
         'existing_native_detail_unit_identity_changed')


def cell(runtime, row, steps, record, identity, policy, seed):
    torch, bb, net = runtime.torch, runtime.bb, runtime.net
    handle = runtime.wrapper.attach_detail_budget(net, policy=policy,
        pool_fn=runtime.pool.detail_budget_pool, base_seed=seed)
    try:
        torch.cuda.synchronize(bb.device)
        torch.cuda.reset_peak_memory_stats(bb.device)
        start = time.monotonic()
        with torch.no_grad():
            generated, first = runtime.core.generate_history_answer(net, steps, record, 'full',
                recent_steps=2, max_new_tokens=8, return_first_logits=True)
        torch.cuda.synchronize(bb.device)
        raw_seconds = time.monotonic()-start
        option_ids = [bb.ids(chr(65+i)) for i in range(len(row['options']))]
        need(all(len(v)==1 for v in option_ids) and len({v[0] for v in option_ids})==len(option_ids),
             'distinct_single_letter_option_token_IDs_required')
        option_ids = [v[0] for v in option_ids]
        option_nll = float(-first[option_ids].float().log_softmax(-1)[row['answer']])
        teacher_at = time.monotonic()
        with torch.no_grad():
            logits, targets, meta = runtime.core.history_answer_logits(net, steps, record, 'full', recent_steps=2)
            need(tuple(targets.shape)==(2,) and int(targets[0]) == option_ids[row['answer']]
                 and int(targets[1]) == net.answer_end_token_id, 'gold_answer_plus_EOS_required')
            teacher_nll = float(torch.nn.functional.cross_entropy(logits[0], targets))
        torch.cuda.synchronize(bb.device)
        teacher_seconds = time.monotonic()-teacher_at
        need(math.isfinite(option_nll) and math.isfinite(teacher_nll)
             and meta['history_FA_policy']=='full' and meta['dropped_visual_tokens']==0,
             'finite_NLL_and_full_FA_required')
        response = generated['response']
        letter = response.strip()
        pred = ord(letter)-65 if len(letter)==1 and letter in 'ABCDE' and ord(letter)-65<len(option_ids) else None
        need(meta['visual_tokens_total'] == sum(meta['visual_tokens_per_step']), 'matched_visual_budget_required')
        return {'run':identity['id'], 'id':row['id'], 'source_group':row['source_group'],
            'policy':policy,'seed':seed,'gold':row['answer'],'options_count':len(option_ids),
            'raw_response':response,'raw_prediction':pred,'raw_accuracy':pred==row['answer'],
            'parser_valid':pred is not None,'option_normalized_gold_nll':option_nll,
            'teacher_answer_eos_nll':teacher_nll,'observation_id':identity['observation_id_by_id'][row['id']],
            'config_sha256':identity['config_sha256'],'checkpoint_sha256':identity['checkpoint_sha256'],
            'prefix_audit':{'visual_tokens_total':meta['visual_tokens_total'],
                'visual_tokens_per_step':meta['visual_tokens_per_step'],
                'recent_dense_steps':2,'full_FA':True,'native_MRoPE_preserved':True,
                'detail_selection':handle.last_audit,'observed_frame_times':[list(s.frame_times) for s in steps],
                'actual_query_time':record['query_time']},
            'timing':{'raw_greedy_seconds':raw_seconds,'teacher_answer_eos_seconds':teacher_seconds,
                'cell_seconds':time.monotonic()-start,
                'peak_allocated_GiB':torch.cuda.max_memory_allocated(bb.device)/2**30,
                'peak_reserved_GiB':torch.cuda.max_memory_reserved(bb.device)/2**30}}
    finally:
        handle.close()


def smoke(config_path, config, repo):
    runtime = load_runtime(config, repo)
    out = Path(config['run_root'])/'engineering'
    try:
        rows, samples = make_samples(runtime, config, engineering=True)
        checks = []
        for row in rows:
            steps, record = samples.batch([row])[0]
            original = runtime.net.prefix(steps, record)
            with runtime.wrapper.attach_detail_budget(runtime.net, policy='grid4', pool_fn=runtime.pool.detail_budget_pool) as handle:
                packed = runtime.net.prefix(steps, record)
                need(runtime.torch.equal(original[0], packed[0]) and runtime.torch.equal(original[1], packed[1])
                     and original[4] == packed[4], 'real_grid4_original_prefix_exactness_failed')
            identity = {'id':'engineering-only','config_sha256':sha(config_path),
                'checkpoint_sha256':config['parent_complete_sha256'],
                'observation_id_by_id':{row['id']:exact_observation_id(row)}}
            for policy in POLICIES:
                unit = cell(runtime,row,steps,record,identity,policy,17)
                checks.append({'id_sha256':digest(row['id']),'policy':policy,
                    'visual_tokens_total':unit['prefix_audit']['visual_tokens_total'],
                    'peak_allocated_GiB':unit['timing']['peak_allocated_GiB'],
                    'peak_reserved_GiB':unit['timing']['peak_reserved_GiB'],
                    'cell_seconds':unit['timing']['cell_seconds']})
        need(all(checks[i]['visual_tokens_total']==checks[i//3*3]['visual_tokens_total'] for i in range(len(checks))),
             'real_three_policy_equal_token_budget_failed')
        receipt={'passed':True,'actual_TRAIN_examples':len(rows),'quality_summary_emitted':False,
            'original_grid4_prefix_exact':True,'full_FA':True,'E_Q_computed':False,
            'no_new_training_started':True,'parent_proof':runtime.parent_proof,'checks':checks,
            'config_sha256':sha(config_path),'unix':time.time()}
        atomic(out/'smoke-ok.json',receipt,immutable=True)
        print(json.dumps({'phase':'real-TRAIN-smoke-passed','examples':len(rows),
            'max_reserved_GiB':max(c['peak_reserved_GiB'] for c in checks)}),flush=True)
    finally:
        runtime.net.close()


def evaluate(config_path, config, repo, policy):
    root=Path(config['run_root'])
    rows, identity=rows_and_identity(config_path,config)
    atomic(root/'run.json',identity,immutable=True)
    lock=(root/'private'/('.'+policy+'.lock')).open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    seeds=RANDOM_SEEDS if policy=='random' else (17,)
    if all(path_for(root,r['id'],policy,seed).exists() for r in rows for seed in seeds):
        for row in rows:
            for seed in seeds:validate_existing(read(path_for(root,row['id'],policy,seed)),identity,row,policy,seed)
        return
    runtime=load_runtime(config,repo)
    versions=[p._version for p in runtime.net.parameters()]
    try:
        all_rows,samples=make_samples(runtime,config)
        normalized={r['id']:r for r in all_rows}
        count=0
        for row in rows:
            todo=[]
            for seed in seeds:
                p=path_for(root,row['id'],policy,seed)
                if p.exists():validate_existing(read(p),identity,row,policy,seed)
                else:todo.append(seed)
            if todo:
                began=time.monotonic()
                steps,record=samples.batch([normalized[row['id']]])[0]
                prep=time.monotonic()-began
                for seed in todo:
                    v=cell(runtime,row,steps,record,identity,policy,seed)
                    v['sample_features_seconds']=prep
                    atomic(path_for(root,row['id'],policy,seed),v,immutable=True)
            count+=len(seeds)
            need(versions==[p._version for p in runtime.net.parameters()], 'frozen_parent_parameter_version_changed')
            atomic(root/'private'/(policy+'-status.json'),{'phase':'evaluating','policy':policy,
                'completed_units':count,'total_units':512*len(seeds),'unix':time.time(),'pid':os.getpid()})
        atomic(root/'private'/(policy+'-completion.json'),{'complete':True,'units':count,
            'config_sha256':sha(config_path),'run':identity['id'],'no_model_training':True,'unix':time.time()},immutable=True)
    finally:
        runtime.net.close()


def supervise(config_path,config,repo):
    root=Path(config['run_root']);(root/'private').mkdir(parents=True,exist_ok=True)
    lock=(root/'private/.controller.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    children=[]
    def status(phase,**extra):
        atomic(root/'status.json',{'phase':phase,'pid':os.getpid(),'unix':time.time(),
            'config_sha256':sha(config_path),'model_training_started':False,'unrelated_jobs_stopped':0,**extra})
    def launch(extra,log):
        f=(root/'private'/log).open('ab',buffering=0)
        p=subprocess.Popen([config['python'],'-B',str(Path(__file__).resolve()),'--config',str(config_path),*extra],
            stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(config['gpu']),
                OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'),start_new_session=True)
        children.append((p,f));return p
    try:
        status('real-TRAIN-smoke')
        p=launch(['--smoke'],'smoke.private.log')
        while p.poll() is None:
            status('real-TRAIN-smoke',child_pids=[p.pid]);time.sleep(10)
        need(p.returncode==0,'real-TRAIN-smoke-failed')
        smoke_result=read(root/'engineering/smoke-ok.json')
        peak=max(c['peak_reserved_GiB'] for c in smoke_result['checks'])
        free=read_gpu_free(config['gpu'])
        concurrent=min(config['max_workers'],max(1,int((free-2048)/(max(peak,10.5)*1024))))
        # Reserve headroom from actual smoke. No other GPU/process is reclaimed.
        status('launching-complete512',concurrent_workers=concurrent,measured_reserved_GiB=peak)
        pending=list(POLICIES);active=[]
        while pending or active:
            while pending and len(active)<concurrent:
                policy=pending.pop(0);child=launch(['--policy',policy],policy+'.private.log');active.append((policy,child))
            for policy,child in list(active):
                if child.poll() is not None:
                    need(child.returncode==0,'detail-evaluation-worker-failed-'+policy)
                    active.remove((policy,child))
            status('evaluating-complete512',child_pids=[p.pid for _,p in active],policies=[v for v,_ in active],queued=pending)
            time.sleep(15)
        status('scoring-complete512')
        subprocess.run([config['python'],'-B',str(repo/'scripts/score_detail_budget.py'),
            '--root',str(root),'--out',str(root/'report.json')],check=True)
        status('complete',complete=True,passed=True)
    except BaseException as error:
        import traceback
        (root/'private/error.private.txt').write_text(traceback.format_exc())
        status('held',passed=False,error_type=type(error).__name__,error=str(error))
        # Only this controller's own workers are stopped on failure.
        for p,_ in children:
            if p.poll() is None:
                import signal
                os.killpg(p.pid,signal.SIGTERM)
        raise
    finally:
        for _,f in children:f.close()


def read_gpu_free(gpu):
    value=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    return float(value.strip())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--policy',choices=POLICIES)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--supervise',action='store_true')
    args=p.parse_args();os.umask(0o077);sys.dont_write_bytecode=True
    config_path,config,repo=configuration(args.config)
    if args.supervise:supervise(config_path,config,repo)
    elif args.smoke:smoke(config_path,config,repo)
    else:
        need(args.policy is not None,'explicit_detail_policy_required')
        evaluate(config_path,config,repo,args.policy)


if __name__=='__main__':main()
