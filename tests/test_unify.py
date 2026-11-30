import unittest
from arxiv_figures.unify import index_records, verify_images


class UnifiedLayoutTests(unittest.TestCase):
    def fixture(self):
        digest = 'a' * 64
        source = f'batches/batch-004/images/aa/{digest}.png'
        target = f'images/aa/{digest}.png'
        record = {'pixel_sha256': digest, 'archive': {'path_in_repo': source},
                  'versioned_id': '2607.12345v1', 'width': 500, 'height': 400}
        remote = [{'path': source, 'size': 100, 'sha256': 'b' * 64}]
        return record, remote, target

    def test_move_plan_preserves_hash_and_creates_unified_relative_filename(self):
        record, remote, target = self.fixture()
        moves, expected, metadata = index_records([record], remote)
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0]['target'], target)
        self.assertEqual(metadata[0]['file_name'], target.removeprefix('images/'))
        verify_images({target: remote[0]}, expected)

    def test_mismatched_destination_is_rejected(self):
        record, remote, target = self.fixture()
        remote.append({'path': target, 'size': 100, 'sha256': 'c' * 64})
        with self.assertRaises(ValueError):
            index_records([record], remote)

    def test_untracked_remote_image_is_rejected(self):
        record, remote, target = self.fixture()
        remote.append({'path': 'extra.png', 'size': 100, 'sha256': 'b' * 64})
        with self.assertRaises(ValueError):
            index_records([record], remote)

    def test_hash_change_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_images({'images/a.png': {'size': 1, 'sha256': 'bad'}},
                          {'images/a.png': {'size': 1, 'sha256': 'good'}})
