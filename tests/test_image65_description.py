import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import trial_image65_description as r


class Image65DescriptionTests(unittest.TestCase):
    def test_numeric_spelling_and_precision_are_preserved(self):
        for before,after in [('28.9%','28.9%'),('60.0%','60.0%'),('data_values: [2.91]','2.91'),
                             ('data_values: [3.04]','3.04'),('data_values: [3.750]','3.750')]:
            self.assertEqual(r.normalize_printed_value(before),after)

    def test_ambiguous_values_and_code_are_rejected(self):
        for value in ['data_values: [2.91, 3.04]','unknown','2.91 +/- .2','data_values: [nan]',
                      '__import__("os").system("echo unsafe")',2.91]:
            with self.assertRaises(ValueError):r.normalize_printed_value(value)

    def test_only_value_format_changes_and_source_object_stays_unchanged(self):
        panel={'title':'Panel b','y_label':'Neutrality Score','orientation':'vertical','uncertain':[],
               'rows':[{'category':c,'printed_value':v,'colour':col} for c,v,col in
                       [('A','data_values: [2.91]','gray'),('B','data_values: [3.04]','gray'),('C','data_values: [3.75]','red')]]}
        before=copy.deepcopy(panel);normalized,changes=r.normalize_panel(panel)
        self.assertEqual(panel,before);self.assertEqual(len(changes),3)
        for n in range(3):
            self.assertEqual(normalized['rows'][n]['category'],before['rows'][n]['category'])
            self.assertEqual(normalized['rows'][n]['colour'],before['rows'][n]['colour'])
        for key in ['title','y_label','orientation','uncertain']:self.assertEqual(normalized[key],before[key])

    def test_wrong_orientation_is_not_silently_corrected(self):
        with self.assertRaises(ValueError):r.normalize_panel({'orientation':'horizontal','rows':[{}, {}, {}]})

    def test_description_is_the_only_prompt_difference_between_modes(self):
        package={'row':{'width':998,'height':347},'description':'A: 28.9%; B: 44.1%; C: 60.0%'}
        control=r.prompt_for('image_only',package);guided=r.prompt_for('image_plus_description',package)
        self.assertTrue(guided.startswith(control))
        self.assertNotIn(package['description'],control);self.assertIn(package['description'],guided)
        self.assertTrue(control.startswith(r.base.PROMPT))
        with self.assertRaises(ValueError):r.prompt_for('unknown',package)

    def test_summary_does_not_confuse_saved_or_truncated_with_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);folder=output/'image_only';folder.mkdir()
            text='incomplete latex';(folder/'code.tex').write_text(text);(folder/'raw.txt').write_text(text)
            record={'tex_file':'code.tex','raw_text_file':'raw.txt','tex_sha256':r.base.sha256(text.encode()),
                    'raw_text_sha256':r.base.sha256(text.encode()),'token_limit_reached':True,
                    'complete_document_markers':False}
            path=folder/'65-example.json';path.write_text(json.dumps(record));before=path.read_bytes()
            summary=r.export(output)
            self.assertFalse(summary['complete']);self.assertEqual(summary['saved_generations'],1)
            self.assertEqual(summary['token_limit_reached'],1);self.assertEqual(summary['accepted_training_pairs'],0)
            self.assertEqual(path.read_bytes(),before)


if __name__=='__main__':unittest.main()
