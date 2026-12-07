import json
import unittest
from project import ROOT, metrics, sha, dataset, yaml
from tracker import BallTracker


class Tests(unittest.TestCase):
    def test_track_never_marks_empty_frame(self):
        t = BallTracker(1920,25)
        self.assertEqual(t.update([(50,30,.8)]),(50,30,.8))
        self.assertIsNone(t.update([]))
        self.assertEqual(t.update([(60,30,.4),(900,30,.9)]),(60,30,.4))

    def test_weak_start_and_reacquisition(self):
        t = BallTracker(1920,25)
        self.assertIsNone(t.update([(1,2,.08)]))
        t.update([(10,10,.9)])
        for _ in range(5):
            t.update([])
        self.assertEqual(t.update([(900,10,.7)]),(900,10,.7))

    def test_scoring(self):
        rows = [dict(frame=i,m=p) for i,p in enumerate([(20,0,.5),(21,0,.9),None,(2,3,.8)])]
        labels = {i:dict(visibility='visible',center=[0,0]) for i in range(3)}
        labels[3] = dict(visibility='not_visible')
        self.assertEqual(metrics(rows,labels,'m',20),dict(correct=1,wrong=1,missed=1,absent=1,false_on_absent=1))

    @unittest.skipUnless(all((ROOT/'models'/p).is_file() for p in ('initial.pt','football.pt')), 'Local checkpoints required')
    def test_weights(self):
        for model,record in [('initial.pt','stage_one_checkpoint.json'),('football.pt','trained_checkpoint.json')]:
            expected = json.loads((ROOT/'results/original_training'/record).read_text())
            self.assertEqual(sha(ROOT/'models'/model),expected['sha256'])

    @unittest.skipUnless((ROOT/'dataset/stage_one.txt').is_file(), 'Original local dataset required')
    def test_splits(self):
        from pathlib import Path
        one = yaml.safe_load(Path(dataset(True)).read_text())
        files = Path(one['train']).read_text().splitlines()
        self.assertEqual(len(set(files)),453)
        self.assertTrue(all(Path(p).is_file() for p in files))
        for name,count in [('train',2378),('val',71)]:
            self.assertEqual(len(list((ROOT/'dataset/labels'/name).glob('*.txt'))),count)

    def test_video_results(self):
        totals = []
        for clip in ('192','194'):
            report = json.loads((ROOT/'results/comparison'/clip/'summary.json').read_text())
            video = ROOT/'samples'/(clip+'.mp4')
            if video.exists():
                self.assertEqual(report['video_sha256'],sha(video))
            self.assertEqual(report['frames'],300)
            totals.append(report['metrics']['tracked']['correct'])
        self.assertEqual(totals,[269,82])
