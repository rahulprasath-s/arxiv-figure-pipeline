from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_vfig_pilot as v


class VfigGenerationTests(unittest.TestCase):
    def test_extracts_one_document_without_repair(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>x &amp; y</text></svg>'
        self.assertEqual(v.extract_svg('```svg\n' + svg + '\n```'), (svg, 'xml_well_formed'))
        self.assertEqual(v.extract_svg(svg + svg)[1], 'missing_or_ambiguous_svg_document')
        self.assertEqual(v.extract_svg('<svg>truncated')[1], 'missing_or_ambiguous_svg_document')
        self.assertEqual(v.extract_svg('<svg><text></svg>')[1], 'invalid_xml')
        self.assertEqual(v.extract_svg('<!DOCTYPE svg><svg></svg>')[1], 'dtd_or_entity_rejected')

    def test_saves_raw_failure_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            row = {'pilot_number': 17, 'image_id': 'a' * 64}
            record = v.save_result(output, row, '<svg>unfinished', 10, 1, 10)
            self.assertTrue(record['token_budget_reached'])
            self.assertEqual((output / record['raw_text_file']).read_text(), '<svg>unfinished')
            self.assertNotIn('svg_file', record)
            with self.assertRaises(FileExistsError):
                v.save_result(output, row, '<svg/>', 2, 1, 10)
            self.assertEqual((output / record['raw_text_file']).read_text(), '<svg>unfinished')

    def test_existing_or_overlapping_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                v.output_directory(root, [])
            with self.assertRaises(ValueError):
                v.output_directory(root / 'model/results', [root / 'model'])
            self.assertEqual(v.output_directory(root / 'new', [root / 'model']), (root / 'new').resolve())
