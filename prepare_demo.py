"""Build the offline comparison from saved predictions. Labels are used for scoring only."""
import csv
import json
from collections import Counter
from project import ROOT, cv2, sha, write, metrics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


def audit():
    counts,hashes = {},{}
    for split in ('train','val'):
        images = ROOT/'dataset/images'/split
        labels = ROOT/'dataset/labels'/split
        files = sorted(p for p in images.iterdir() if p.suffix.lower() in ('.jpg','.png','.jpeg'))
        if {p.stem for p in files}!={p.stem for p in labels.glob('*.txt')}:
            raise ValueError('Image and label identifiers differ')
        hashes[split] = set()
        stats = Counter(images=len(files))
        for p in files:
            with Image.open(p) as image:
                image.verify()
            hashes[split].add(sha(p))
            boxes = (labels/(p.stem+'.txt')).read_text().strip().splitlines()
            stats['empty' if not boxes else 'positive'] += 1
            stats['boxes'] += len(boxes)
            for line in boxes:
                cls,x,y,w,h = map(float,line.split())
                if cls!=0 or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
                    raise ValueError(str(p))
        counts[split] = dict(stats)
    counts['identical_images_across_splits'] = len(hashes['train'] & hashes['val'])
    expected = json.loads((ROOT/'results/original_training/trained_checkpoint.json').read_text())
    if sha(ROOT/'models/football.pt')!=expected['sha256']:
        raise ValueError('Checkpoint mismatch')
    counts['weights'] = {p.name:sha(p) for p in (ROOT/'models').glob('*.pt')}
    write(ROOT/'results/dataset_audit.json',counts)
    print(counts,flush=True)


def curves():
    with (ROOT/'results/original_training/results.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,title,keys in zip(axes,['Bounding box loss','Validation detection scores'],
            [['train/box_loss','val/box_loss'],['metrics/mAP50(B)','metrics/mAP50-95(B)']]):
        for key,color in zip(keys,['#047e80','#ce602c']):
            ax.plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],
                    label=key,color=color,lw=2,marker='o',ms=3)
        ax.axvline(8,ls='--',color='#697480',label='Selected epoch 8')
        ax.set(title=title,xlabel='Epoch')
        ax.grid(alpha=.17)
        ax.legend(frameon=False)
    fig.savefig(ROOT/'results/training_curves.png',dpi=160)
    plt.close(fig)


def clip(name):
    folder = ROOT/'results/comparison'/name
    summary = json.loads((folder/'summary.json').read_text())
    source = ROOT/'samples'/(name+'.mp4')
    reference = json.loads((ROOT/'samples'/(name+'.json')).read_text())
    if sha(source)!=reference['source_sha256'] or sha(source)!=summary['video_sha256']:
        raise ValueError('Video mismatch')
    labels = {r['source_frame']:r for r in reference['frames']}
    points = []
    with (folder/'tracks.csv').open() as f:
        for row in csv.DictReader(f):
            i = int(row['frame'])
            point = dict(frame=i,reference=labels[i].get('center'))
            for key in ('generic','fine_tuned','tracked'):
                point[key] = [float(row[key+'_'+k]) for k in ('x','y','confidence')] if row[key+'_x'] else None
            d = point['fine_tuned']
            point['threshold'] = d if d and d[2]>=.10 else None
            points.append(point)
    scores = dict(summary['metrics'])
    scores['threshold'] = metrics(points,labels,'threshold',summary['tolerance_pixels'])
    write(folder/'matched_threshold.json',scores['threshold'])
    clean = folder/'source.webm'
    if not clean.exists():
        cap = cv2.VideoCapture(str(source))
        writer = cv2.VideoWriter(str(clean),cv2.VideoWriter_fourcc(*'VP80'),summary['fps'],(960,540))
        try:
            for _ in points:
                ok,frame = cap.read()
                if not ok or not writer.isOpened():
                    raise RuntimeError('Video conversion failed')
                writer.write(cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA))
        finally:
            writer.release()
            cap.release()
    for path in (clean,folder/'tracking.webm'):
        cap = cv2.VideoCapture(str(path))
        count = 0
        while cap.grab():
            count += 1
        cap.release()
        if count!=len(points):
            raise ValueError(f'Incomplete video {path}')
    print(name,scores,flush=True)
    return dict(points=points,scores=scores,fps=summary['fps'])


if __name__=='__main__':
    audit()
    curves()
    data = {name:clip(name) for name in ('192','194')}
    (ROOT/'results/demo_data.js').write_text('window.clips='+json.dumps(data)+';',encoding='utf8')
