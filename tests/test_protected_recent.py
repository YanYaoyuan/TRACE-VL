import json

import pytest
import torch
from torch.nn import functional as F
from trace_vl.core_vlm.protected_recent import branch_evidence, branch_features, feature_names, hard_route


def test_disabled_history_is_lazy_and_returns_the_exact_recent_object():
    recent = {'token_ids': [12, 13], 'eos': True}
    before = json.dumps(recent, sort_keys=True)

    def forbidden_history():
        raise AssertionError('a disabled history branch was evaluated')

    assert hard_route(recent, forbidden_history, False) is recent
    assert json.dumps(recent, sort_keys=True) == before
    history = {'token_ids': [14], 'eos': False}
    assert hard_route(recent, history, True) is history
    assert hard_route(recent, lambda: history, True) is history
    assert recent == {'token_ids': [12, 13], 'eos': True}
    with pytest.raises(ValueError, match='boolean'):
        hard_route(recent, forbidden_history, 0)


@pytest.fixture
def example():
    pytest.importorskip('transformers')
    from test_native_generate import blocks, tiny_backbone
    from trace_vl.complementary_memory.state_stream import NativeStream

    bb, head, items = tiny_backbone(), [5, 6], blocks(10)
    stream = NativeStream(bb, head, 'reservoir', recent=2, capacity=2, seed=17)
    with torch.no_grad():
        for item in items[:-1]:
            stream.append(item)
    return bb, head, items, stream


def test_features_do_not_depend_on_gold_and_use_named_full_vocab_statistics(example):
    bb, _, _, stream = example
    before, rng = stream.snapshot(), stream.rng.getstate()
    cpu_rng = torch.get_rng_state().clone()
    kv = [(stream.cache.layers[i].keys.clone(), stream.cache.layers[i].values.clone())
          for i in bb.full_layers]
    first = branch_evidence(bb, stream, [10, 11, 12], [40, 41, 2], projection_dim=8)
    second = branch_evidence(bb, stream, [10, 11, 12], [42, 2], projection_dim=8)
    standalone = branch_features(bb, stream, [10, 11, 12], projection_dim=8)
    assert first['features'] == second['features'] == standalone['features']
    assert first['feature_names'] == feature_names(8) and len(first['features']) == 11
    assert first['answer_tokens'] == 3 and second['answer_tokens'] == 2
    assert first['question_tail_tokens'] == 3 and first['live_stream_unchanged']
    assert first['answer_mean_ce'] != second['answer_mean_ce']
    assert first['features'][-3] >= 0 and first['features'][-2] <= 0 and first['features'][-1] >= 0
    assert torch.linalg.vector_norm(torch.tensor(first['features'][:8])).item() == pytest.approx(1.)
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert all(parameter.grad is None for parameter in bb.model.parameters())
    stream.verify(before)
    assert stream.rng.getstate() == rng
    for index, (keys, values) in zip(bb.full_layers, kv, strict=True):
        assert torch.equal(stream.cache.layers[index].keys, keys)
        assert torch.equal(stream.cache.layers[index].values, values)
    json.dumps(first, allow_nan=False)


@torch.no_grad()
def test_answer_only_ce_matches_uncached_hybrid_reference_including_supplied_eos(example):
    from trace_vl.complementary_memory.state_stream import block_inputs, replay
    from trace_vl.v3.positions import PositionCounter

    bb, head, items, _ = example
    selected, tail, answer = items[:4], [10, 11, 12], [40, 41, 2]
    stream = replay(bb, head, selected)
    actual = branch_evidence(bb, stream, tail, answer)
    counter = PositionCounter()
    pieces = [(bb.embed_ids(head), counter.text(len(head)))]
    pieces += [block_inputs(bb, item, counter) for item in selected]
    teacher = [*tail, *answer[:-1]]
    pieces.append((bb.embed_ids(teacher), counter.text(len(teacher))))
    hidden = bb.lm(torch.cat([p[0] for p in pieces], 1), torch.cat([p[1] for p in pieces], 1),
                   cache=None, use_cache=False)
    logits = bb.logits(hidden[:, -len(answer):]).float()
    expected = F.cross_entropy(logits.reshape(len(answer), -1), torch.tensor(answer))
    assert actual['answer_mean_ce'] == pytest.approx(float(expected), abs=3e-5, rel=1e-4)


@torch.no_grad()
def test_feature_and_label_queries_do_not_change_subsequent_ingestion(example):
    from trace_vl.complementary_memory.state_stream import NativeStream, state_tensors

    bb, head, items, stream = example
    control = NativeStream(bb, head, 'reservoir', recent=2, capacity=2, seed=17)
    for item in items[:-1]:
        control.append(item)
    branch_features(bb, stream, [10, 11])
    branch_evidence(bb, stream, [12, 13, 14], [41, 42, 2])
    stream.append(items[-1])
    control.append(items[-1])
    assert stream.audit() == control.audit()
    for a, b in zip(state_tensors(bb, stream.cache), state_tensors(bb, control.cache), strict=True):
        assert torch.equal(a, b)
    for index in bb.full_layers:
        assert torch.equal(stream.cache.layers[index].keys, control.cache.layers[index].keys)
        assert torch.equal(stream.cache.layers[index].values, control.cache.layers[index].values)


@pytest.mark.parametrize('options', [
    {'projection_dim': 0}, {'projection_dim': True}, {'projection_dim': 2.5},
    {'seed': True}, {'seed': -1}, {'seed': 2**63},
])
def test_invalid_projection_config_is_rejected_before_stream_access(options):
    with pytest.raises(ValueError):
        branch_features(object(), object(), [10], **options)


@pytest.mark.parametrize('tail', [[], [True], [-1], '12'])
def test_invalid_tail_is_rejected_before_stream_access(tail):
    with pytest.raises(ValueError, match='question tail'):
        branch_features(object(), object(), tail)


@pytest.mark.parametrize('answer', [[], [True], [-1], [2] * 513])
def test_invalid_answer_budget_is_rejected_before_stream_access(answer):
    with pytest.raises(ValueError, match='answer'):
        branch_evidence(object(), object(), [10], answer)


def test_training_mode_and_foreign_stream_are_rejected(example):
    bb, _, _, stream = example
    bb.model.train()
    with pytest.raises(ValueError, match='eval mode'):
        branch_features(bb, stream, [10])
    bb.model.eval()
    foreign = object()
    with pytest.raises(ValueError, match='belong'):
        branch_features(foreign, stream, [10])
