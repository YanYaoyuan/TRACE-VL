"""CPU-only baseline/calibrated context contracts. No Torch/model imports."""
import contextlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from executed_runtime import ExecutedRuntime


def runtime(mode, proof):
    net = SimpleNamespace(eval=Mock(), prefix=Mock(return_value=(
        SimpleNamespace(shape=(1, 12, 4)), None, None, None, {'fixed': 'packing'})),
        architecture_config=lambda: {'architecture': 'synthetic_cpu_contract'},
        generate_native=Mock(return_value={'response': 'raw', **(
            {'calibration_context': proof} if mode != 'none' else {})}))
    expected = Mock(return_value=proof)
    value = object.__new__(ExecutedRuntime)
    value.torch = SimpleNamespace(no_grad=contextlib.nullcontext)
    value.net, value.mode = net, mode
    value.bb = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    value.modules = {'core_vlm.native_calibration_evaluate':
                     SimpleNamespace(expected_context_proof=expected)}
    return value, expected, net


class RuntimeContextContracts(unittest.TestCase):
    def test_none_never_constructs_calibration_question_context(self):
        value, expected, net = runtime('none', {'must_not_be_used': True})
        expected.side_effect = AssertionError('baseline_requested_calibration_context')
        generated, architecture = value.generate_native([], {}, 8)
        expected.assert_not_called()
        self.assertIsNone(architecture['calibration_context'])
        self.assertEqual(generated, {'response': 'raw'})
        self.assertNotIn('return_context_audit', net.generate_native.call_args.kwargs)

    def test_conserved_keeps_context_proof_and_generation_audit(self):
        proof = {'synthetic_context': 'exact'}
        value, expected, net = runtime('conserved', proof)
        generated, architecture = value.generate_native([], {}, 8)
        expected.assert_called_once()
        self.assertIs(architecture['calibration_context'], proof)
        self.assertEqual(generated['calibration_context'], proof)
        self.assertTrue(net.generate_native.call_args.kwargs['return_context_audit'])

    def test_conserved_context_failure_still_blocks_generation(self):
        value, expected, net = runtime('conserved', {})
        expected.side_effect = ValueError('unique_question_boundary_missing')
        with self.assertRaisesRegex(ValueError, 'unique_question_boundary_missing'):
            value.generate_native([], {}, 8)
        net.generate_native.assert_not_called()


if __name__ == '__main__':
    unittest.main()
