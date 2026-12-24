import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_data import Groups, partition


class ProtocolTests(unittest.TestCase):
    def test_groups_merge_transitively(self):
        groups = Groups()
        groups.join('a', 'b')
        groups.join('b', 'c')
        self.assertEqual(groups.find('a'), groups.find('c'))

    def test_partition_is_repeatable_and_group_disjoint(self):
        def rows():
            return [{'group': f'{c}-{g}', 'class_id': c} for c in range(3)
                    for g in range(10) for _ in range(3)]
        a, b = partition(rows(), 2026), partition(rows(), 2026)
        self.assertEqual(a, b)
        train = {r['group'] for r in a if r['split'] == 'train'}
        validation = {r['group'] for r in a if r['split'] == 'validation'}
        self.assertFalse(train & validation)
        self.assertEqual(len(validation), 6)
        self.assertEqual({r['class_id'] for r in a if r['split'] == 'validation'}, {0, 1, 2})

    def test_single_group_stays_in_training(self):
        self.assertEqual(partition([{'group': 'only'}], 1)[0]['split'], 'train')
