import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import publish_keep_candidates as pub


class KeepPublicationTests(unittest.TestCase):
    def test_local_paths_removed_recursively_without_mutating_sources(self):
        original={'image_path':'/local/image','source_metadata':{'path':'/local','file_name':'ab/a.png'},
                  'caption':'scientific caption','items':[{'path':'/other','image_id':'id'}]}
        cleaned=pub.clean(original)
        self.assertNotIn('image_path',cleaned);self.assertNotIn('path',cleaned['source_metadata'])
        self.assertEqual(cleaned['source_metadata']['file_name'],'ab/a.png')
        self.assertEqual(cleaned['caption'],original['caption'])
        self.assertEqual(original['image_path'],'/local/image')
        self.assertEqual(cleaned['items'],[{'image_id':'id'}])

    def test_traversal_and_absolute_image_paths_rejected(self):
        self.assertEqual(pub.safe_name('ab/image.png'),'ab/image.png')
        for name in ['../image.png','/image.png','ab/../../image.png','ab\\image.png']:
            with self.assertRaises(ValueError):pub.safe_name(name)

    def test_streamed_digest_matches_both_hub_hash_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'file';payload=b'figure fixture';path.write_bytes(payload)
            actual=pub.digest(path)
            self.assertEqual(actual['size'],len(payload))
            self.assertEqual(actual['sha256'],hashlib.sha256(payload).hexdigest())
            self.assertEqual(actual['git_sha1'],hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest())
            self.assertEqual(path.read_bytes(),payload)

    def test_complete_tree_requires_exact_names_sizes_and_hashes(self):
        lfs=SimpleNamespace(size=4,lfs=SimpleNamespace(sha256='good'),blob_id='pointer')
        regular=SimpleNamespace(size=5,lfs=None,blob_id='git')
        expected={'images/a.png':{'size':4,'sha256':'good'},'README.md':{'size':5,'sha256':'unused','git_sha1':'git'}}
        remote={'images/a.png':lfs,'README.md':regular}
        pub.verify_tree(remote,expected)
        for bad in [dict(remote,extra=lfs),{'images/a.png':lfs},
                    dict(remote,**{'images/a.png':SimpleNamespace(size=4,lfs=SimpleNamespace(sha256='bad'))}),
                    dict(remote,**{'README.md':SimpleNamespace(size=6,lfs=None,blob_id='git')})]:
            with self.assertRaises(ValueError):pub.verify_tree(bad,expected)

    def test_workspace_cannot_overlap_raw_or_curation_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'collection'
            pub.validate_work(root,root/'publication')
            for work in [root,root.parent,root/'raw',root/'raw/images',root/'outputs/publish']:
                with self.assertRaises(ValueError):pub.validate_work(root,work)

    def test_only_transient_http_errors_are_retried(self):
        class HTTPError(Exception):
            def __init__(self,status):self.response=SimpleNamespace(status_code=status)
        count=[]
        def transient():
            count.append(1)
            if len(count)==1:raise HTTPError(429)
            return 'done'
        with patch.object(pub.time,'sleep') as sleep:
            self.assertEqual(pub.retry(transient),'done');sleep.assert_called_once_with(30)
            with self.assertRaises(HTTPError):pub.retry(lambda:(_ for _ in ()).throw(HTTPError(403)))
            self.assertEqual(sleep.call_count,1)


if __name__=='__main__':unittest.main()
