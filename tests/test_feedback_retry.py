import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from retry_editikz_feedback import select_cases, feedback_prompt

class FeedbackRetryTests(unittest.TestCase):
    def test_feedback_must_match_image_identity(self):
        with self.assertRaises(ValueError):
            select_cases([{'pilot_number':11,'image_id':'a'}],[{'pilot_number':11,'image_id':'b','feedback':'fix'}])
    def test_duplicate_feedback_rejected(self):
        item={'pilot_number':11,'image_id':'a','feedback':'fix'}
        with self.assertRaises(ValueError):
            select_cases([{'pilot_number':11,'image_id':'a'}],[item,item])
    def test_prompt_retains_reconstruction_and_case_feedback(self):
        prompt=feedback_prompt({'feedback':'Restore axis x to 18000.'})
        self.assertIn('<TASK_RECONSTRUCTION>',prompt)
        self.assertIn('Restore axis x to 18000.',prompt)
        self.assertIn('do not embed external raster images',prompt)
