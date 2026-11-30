from types import SimpleNamespace

import pytest
import torch

from trace_vl.core_vlm.native_generate import greedy_from_cache


class FakeBackbone:
    def __init__(self, outputs, eos=9):
        self.device = torch.device('cpu')
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=eos))
        self.tokenizer = SimpleNamespace(decode=lambda ids, **_: ' '.join(map(str, ids)))
        self.outputs, self.calls = outputs, []

    def embed_ids(self, ids):
        return torch.tensor(ids, dtype=torch.float32).view(1, -1, 1)

    def lm(self, embeds, positions, cache):
        self.calls.append({'inputs': embeds[0, :, 0].long().tolist(), 'positions': positions.clone()})
        cache['tokens'].extend(self.calls[-1]['inputs'])
        return torch.zeros(1, embeds.shape[1], 1)

    def logits(self, hidden):
        values = torch.zeros(1, 1, 10)
        values[0, 0, self.outputs[len(self.calls) - 1]] = 10
        return values


def test_absolute_positions_full_vocabulary_and_eos():
    bb, cache = FakeBackbone([7, 6, 9], eos=[8, 9]), {'tokens': [1]}
    value, first = greedy_from_cache(bb, cache, 123, [2, 3], return_first_logits=True)
    assert value == {'token_ids': [7, 6], 'response': '7 6', 'eos': True, 'truncated': False,
                     'stop_reason': 'eos', 'stop_token_id': 9, 'predicted_tokens': 3, 'max_new_tokens': 16}
    assert first.shape == (10,) and first.dtype == torch.float32 and int(first.argmax()) == 7
    assert [call['inputs'] for call in bb.calls] == [[2, 3], [7], [6]]
    assert [call['positions'][0].tolist() for call in bb.calls] == [[123, 124], [125], [126]]
    assert all(torch.equal(call['positions'][0], call['positions'][axis])
               for call in bb.calls for axis in (1, 2))
    assert cache['tokens'] == [1, 2, 3, 7, 6]


def test_immediate_eos_and_explicit_override():
    bb = FakeBackbone([7], eos=9)
    value = greedy_from_cache(bb, {'tokens': []}, 0, [2], eos_ids=7)
    assert value['token_ids'] == [] and value['response'] == ''
    assert value['eos'] and value['predicted_tokens'] == 1 and len(bb.calls) == 1


def test_token_budget_does_not_consume_last_prediction():
    bb, cache = FakeBackbone([7, 6]), {'tokens': []}
    value = greedy_from_cache(bb, cache, 50, [2], max_new_tokens=2)
    assert value['token_ids'] == [7, 6] and value['truncated'] and not value['eos']
    assert value['stop_reason'] == 'max_new_tokens' and value['stop_token_id'] is None
    assert cache['tokens'] == [2, 7]


@pytest.mark.parametrize('changes', [
    {'cache': None}, {'position': -1}, {'position': True}, {'tail': []}, {'tail': [True]},
    {'tail': '12'}, {'max_new_tokens': 0}, {'max_new_tokens': True}, {'eos_ids': []},
    {'eos_ids': True}, {'eos_ids': [-1]}, {'eos_ids': ['9']}, {'return_first_logits': 1},
])
def test_invalid_arguments_fail_before_forward(changes):
    bb = FakeBackbone([9])
    args = {'cache': {'tokens': []}, 'position': 0, 'tail': [2], **changes}
    with pytest.raises(ValueError):
        greedy_from_cache(bb, **args)
    assert bb.calls == []


def test_nonfinite_logits_and_out_of_vocabulary_eos_are_rejected():
    bb = FakeBackbone([9])
    bb.logits = lambda _: torch.full((1, 1, 10), float('nan'))
    with pytest.raises(ValueError, match='finite'):
        greedy_from_cache(bb, {'tokens': []}, 0, [2])
    with pytest.raises(ValueError, match='outside'):
        greedy_from_cache(FakeBackbone([7]), {'tokens': []}, 0, [2], eos_ids=10)


def tiny_backbone():
    pytest.importorskip('transformers')
    from test_core_vlm_native import tiny_example

    bb, _, _ = tiny_example()
    bb.text_config = bb.model.config.text_config
    bb.linear_layers, bb.full_layers = [0], [1]
    bb.vision_start, bb.vision_end = 1, 2
    bb.tokenizer = SimpleNamespace(decode=lambda ids, **_: ' '.join(map(str, ids)))
    return bb


def blocks(count):
    from trace_vl.complementary_memory.state_stream import Block

    generator = torch.Generator().manual_seed(14)
    return [Block(i, float(i), (8, 9), torch.randn(4, 32, generator=generator),
                  torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]), (2, 2))
            for i in range(count)]


@torch.no_grad()
def test_tiny_hybrid_cached_greedy_matches_uncached_logits_and_tokens():
    from trace_vl.complementary_memory.state_stream import NativeStream, block_inputs
    from trace_vl.v3.positions import PositionCounter

    bb, head, tail = tiny_backbone(), [5, 6], [10, 11, 12]
    items = blocks(4)
    stream = NativeStream(bb, head, 'full', recent=2)
    for item in items:
        stream.append(item)
    before, rng = stream.snapshot(), stream.rng.getstate()
    saved_kv = [(stream.cache.layers[i].keys.clone(), stream.cache.layers[i].values.clone())
                for i in bb.full_layers]
    actual, first = greedy_from_cache(bb, stream.fork(), stream.counter.pos, tail,
                                      max_new_tokens=4, eos_ids=63, return_first_logits=True)
    stream.verify(before)
    assert stream.rng.getstate() == rng
    for i, (keys, values) in zip(bb.full_layers, saved_kv, strict=True):
        assert torch.equal(stream.cache.layers[i].keys, keys)
        assert torch.equal(stream.cache.layers[i].values, values)
    counter = PositionCounter()
    parts = [(bb.embed_ids(head), counter.text(len(head)))]
    parts += [block_inputs(bb, item, counter) for item in items]
    parts.append((bb.embed_ids(tail), counter.text(len(tail))))
    embeds, positions = torch.cat([x[0] for x in parts], 1), torch.cat([x[1] for x in parts], 1)
    expected = []
    for index in range(4):
        hidden = bb.lm(embeds, positions, cache=None, use_cache=False)
        logits = bb.logits(hidden[:, -1:])[0, 0].float()
        if index == 0:
            torch.testing.assert_close(first, logits, atol=1e-4, rtol=1e-4)
        token = int(logits.argmax())
        if token == 63:
            break
        expected.append(token)
        embeds = torch.cat([embeds, bb.embed_ids([token])], 1)
        positions = torch.cat([positions, counter.text(1)], 1)
    assert actual['token_ids'] == expected


@torch.no_grad()
def test_queries_after_eviction_leave_subsequent_ingestion_unchanged():
    from trace_vl.complementary_memory.state_stream import NativeStream, state_tensors

    bb, items = tiny_backbone(), blocks(10)
    queried = NativeStream(bb, [5, 6], 'reservoir', recent=2, capacity=2, seed=17)
    control = NativeStream(bb, [5, 6], 'reservoir', recent=2, capacity=2, seed=17)
    for item in items[:-1]:
        queried.append(item)
        control.append(item)
    before, rng = queried.snapshot(), queried.rng.getstate()
    first = greedy_from_cache(bb, queried.fork(), queried.counter.pos, [10, 11],
                              max_new_tokens=3, eos_ids=[62, 63])
    assert first == greedy_from_cache(bb, queried.fork(), queried.counter.pos, [10, 11],
                                     max_new_tokens=3, eos_ids=[62, 63])
    greedy_from_cache(bb, queried.fork(), queried.counter.pos, [14, 15, 16],
                      max_new_tokens=2, eos_ids=63)
    queried.verify(before)
    assert queried.rng.getstate() == rng
    queried.append(items[-1])
    control.append(items[-1])
    assert queried.audit() == control.audit()
    for a, b in zip(state_tensors(bb, queried.cache), state_tensors(bb, control.cache), strict=True):
        assert torch.equal(a, b)
    for i in bb.full_layers:
        assert torch.equal(queried.cache.layers[i].keys, control.cache.layers[i].keys)
        assert torch.equal(queried.cache.layers[i].values, control.cache.layers[i].values)
