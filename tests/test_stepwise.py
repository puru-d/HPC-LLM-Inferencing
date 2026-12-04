"""Protect the controls that make stage-to-stage comparisons meaningful."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import stepwise


class StepwiseTest(unittest.TestCase):
    def test_slot_sweep_changes_only_slots_and_rejects_wrong_controls(self):
        base = {'precision': 'q4_k_m', 'slots': 1, 'cache_prompt': False}
        trials = stepwise.slot_sweep_trials(base)
        self.assertEqual([c['slots'] for _, c, _ in trials], [1, 2, 4])
        for (_, before, _), (_, after, _) in zip(trials, trials[1:]):
            stepwise.require_one_change(before, after, 'slots')
        for bad in [dict(base, precision='q8_0'), dict(base, cache_prompt=True)]:
            with self.assertRaises(ValueError):
                stepwise.slot_sweep_trials(bad)

    def test_two_changes_are_rejected(self):
        before = {'precision': 'fp16', 'slots': 1, 'cache_prompt': False}
        after = dict(before, precision='q4_k_m', slots=4)
        with self.assertRaises(ValueError):
            stepwise.require_one_change(before, after, 'precision')
        changed = stepwise.require_one_change(before, dict(before, precision='q8_0'), 'precision')
        self.assertEqual(list(changed), ['precision'])

    def stage(self, name, speed, quality=40):
        return {'stage_id': name, 'quality_correct': quality,
                'workloads': {'short_unique': {'output_tps': speed},
                              'long_unique': {'output_tps': speed / 2}}}

    def test_faster_candidate_with_quality_regression_is_not_selected(self):
        stages = [self.stage('baseline', 10), self.stage('q8', 15), self.stage('q4', 25, 39)]
        chosen, scores = stepwise.select(stages, ['short_unique', 'long_unique'])
        self.assertEqual(chosen['stage_id'], 'q8')
        self.assertFalse(scores[2]['quality_eligible'])

    def test_no_improvement_retains_baseline(self):
        stages = [self.stage('baseline', 20), self.stage('slower', 15)]
        chosen, _ = stepwise.select(stages, ['short_unique', 'long_unique'])
        self.assertEqual(chosen['stage_id'], 'baseline')

    def test_cache_disabled_hit_is_rejected(self):
        cell = json.loads((ROOT / 'experiments/runs/m1-20261204-124235/02_batching/B0_one_slot/results/B0_one_slot_short_unique_c4_r1.json').read_text())
        stepwise.audit_cell(cell)
        cell['requests'][0]['final']['timings']['cache_n'] = 1
        with self.assertRaises(ValueError):
            stepwise.audit_cell(cell)

    def test_cache_preconditioning_is_identical_and_not_an_exact_request(self):
        stepwise.WORKLOADS = json.loads((ROOT / 'data/workloads.json').read_text())['workloads']
        calls = []
        def capture(payload):
            calls.append(payload)
            return {'ok': True}
        config = {'precision': 'q4_k_m', 'slots': 4, 'cache_prompt': False}
        with patch.object(stepwise.lab, 'stream_request', side_effect=capture):
            stepwise.condition_slots(config, 'cache', 'long_shared')
            first = sorted(calls, key=lambda x: x['id_slot'])
            calls.clear()
            stepwise.condition_slots(dict(config, cache_prompt=True), 'cache', 'long_shared')
            second = sorted(calls, key=lambda x: x['id_slot'])
        self.assertEqual(first, second)
        self.assertEqual([p['id_slot'] for p in first], [0, 1, 2, 3])
        self.assertTrue(all(len(p['prompt']) == 960 for p in first))
        self.assertNotEqual(first[0]['prompt'], stepwise.WORKLOADS['long_shared'][0])

    def test_queue_gauges_come_from_samples(self):
        cell = json.loads((ROOT / 'experiments/runs/m1-20261204-124235/02_batching/B0_one_slot/results/B0_one_slot_short_unique_c4_r1.json').read_text())
        cell['workload'] = 'short_unique'
        cell['monitor']['samples'] = [{'server_metrics': {'requests_processing': 1, 'requests_deferred': 3}},
                                      {'server_metrics': {'requests_processing': 1, 'requests_deferred': 2}}]
        summary = stepwise.summarise([cell])['short_unique']
        self.assertEqual(summary['requests_deferred_max'], 3)
        self.assertEqual(summary['requests_processing_max'], 1)
        self.assertEqual(summary['requests'], 12)


if __name__ == '__main__':
    unittest.main()
