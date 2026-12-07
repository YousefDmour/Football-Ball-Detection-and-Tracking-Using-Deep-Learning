"""Training, validation, video inference and matched comparisons for the course."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'.runtime'))
os.environ.setdefault('YOLO_OFFLINE','true')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.runtime/matplotlib'))

import cv2
import torch
import yaml
from ultralytics import YOLO
from tracker import BallTracker


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def dataset(stage_one=False):
    # Resolve at runtime so the project can be moved to another computer.
    config = ROOT/'.runtime'/('stage_one.yaml' if stage_one else 'football.yaml')
    config.parent.mkdir(exist_ok=True)
    train = 'images/train'
    if stage_one:
        names = (ROOT/'dataset/stage_one.txt').read_text().splitlines()
        subset = config.with_suffix('.txt')
        subset.write_text('\n'.join(str(ROOT/'dataset/images/train'/name) for name in names),encoding='utf8')
        train = str(subset)
    config.write_text(yaml.safe_dump(dict(path=(ROOT/'dataset').as_posix(),
        train=train,val='images/val',names={0:'ball'})),encoding='utf8')
    return str(config)


def detect(model, image, size, device, cls):
    result = model.predict(image,imgsz=size,device=device,classes=[cls],conf=.05,
                           iou=.7,verbose=False)[0]
    return [((x+r)/2,(y+b)/2,score) for x,y,r,b,score,_ in result.boxes.data.cpu().tolist()]


def metrics(rows, labels, method, tolerance):
    result = dict(correct=0,wrong=0,missed=0,absent=0,false_on_absent=0)
    for row in rows:
        ref = labels.get(row['frame'])
        if not ref:
            continue
        point = row[method]
        if ref['visibility']=='visible':
            key = 'missed' if point is None else ('correct' if math.dist(point[:2],ref['center'])<=tolerance else 'wrong')
            result[key] += 1
        elif ref['visibility']=='not_visible':
            result['absent'] += 1
            result['false_on_absent'] += int(point is not None)
    return result


def video_run(path, out, args, reference=None):
    labels = {}
    if reference:
        data = json.loads(reference.read_text(encoding='utf8'))
        if sha(path)!=data['source_sha256']:
            raise ValueError('Reference belongs to another video')
        labels = {r['source_frame']:r for r in data['frames']}
    custom = YOLO(str(args.weights))
    generic = YOLO(str(ROOT/'models/yolov8n.pt')) if reference else None
    cls = 32 if args.coco else 0
    if custom.names.get(cls)!=('sports ball' if args.coco else 'ball'):
        raise ValueError('Expected class 0 ball or use demo --coco with COCO weights')
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width,height = (int(cap.get(k)) for k in (3,4))
    if not cap.isOpened() or fps<=0 or min(width,height)<2:
        cap.release()
        raise ValueError('Cannot read video or frame rate')
    out.mkdir(parents=True,exist_ok=False)
    size = (960,max(2,2*round(480*height/width)))
    writer = cv2.VideoWriter(str(out/'tracking.webm'),cv2.VideoWriter_fourcc(*'VP80'),fps,size)
    tracker = BallTracker(width,fps)
    methods = (['generic'] if generic else [])+['fine_tuned','tracked']
    rows = []
    started = time.perf_counter()
    try:
        if not writer.isOpened():
            raise RuntimeError('OpenCV VP8 encoder unavailable')
        while args.frames==0 or len(rows)<args.frames:
            ok,image = cap.read()
            if not ok:
                break
            candidates = detect(custom,image,args.size,args.device,cls)
            point = tracker.update(candidates)
            row = dict(frame=len(rows),fine_tuned=max(candidates,key=lambda d:d[2],default=None),tracked=point)
            if generic:
                raw = detect(generic,image,args.size,args.device,32)
                row['generic'] = max(raw,key=lambda d:d[2],default=None)
            rows.append(row)
            view = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
            status = 'No reliable detection'
            if point:
                x,y,score = point
                cv2.circle(view,(round(x*size[0]/width),round(y*size[1]/height)),13,(0,195,255),2,cv2.LINE_AA)
                status = f'Ball observed   {score:.2f}'
            cv2.rectangle(view,(0,0),(size[0],38),(33,40,30),-1)
            cv2.putText(view,f'Frame {len(rows)-1}     {status}',(14,26),0,.65,(255,255,255),1,cv2.LINE_AA)
            writer.write(view)
            if len(rows)%100==0:
                print(path.name,len(rows),flush=True)
    finally:
        cap.release()
        writer.release()
    if not rows:
        raise ValueError('Empty video')
    with (out/'tracks.csv').open('w',newline='') as stream:
        table = csv.writer(stream)
        table.writerow(['frame','seconds']+[m+'_'+k for m in methods for k in ('x','y','confidence')])
        for row in rows:
            table.writerow([row['frame'],row['frame']/fps]+[v for m in methods for v in (row[m] or ('','',''))])
    tolerance = 20*width/1920
    report = dict(video=path.name,video_sha256=sha(path),weights_sha256=sha(args.weights),
                  frames=len(rows),fps=fps,width=width,height=height,input_size=args.size,device=str(args.device),
                  elapsed_including_encoding=time.perf_counter()-started,
                  tracked_frames=sum(r['tracked'] is not None for r in rows))
    if reference:
        report.update(tolerance_pixels=tolerance,metrics={m:metrics(rows,labels,m,tolerance) for m in methods})
    write(out/'summary.json',report)
    print(report,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['demo','compare','train','stage-one','validate'])
    parser.add_argument('--video',type=Path,default=ROOT/'samples/192.mp4')
    parser.add_argument('--weights',type=Path,default=ROOT/'models/football.pt')
    parser.add_argument('--coco',action='store_true',help='Run demo with a standard COCO sports ball detector')
    parser.add_argument('--initial',type=Path,default=ROOT/'models/initial.pt')
    parser.add_argument('--device',default='0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--frames',type=int,default=None,help='0 processes the whole video')
    parser.add_argument('--size',type=int,default=960)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--batch',type=int)
    parser.add_argument('--fraction',type=float,default=1.,help='Training fraction for quick pipeline checks')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.coco:
        if args.action!='demo':
            parser.error('--coco applies to demo only')
        if args.weights==ROOT/'models/football.pt':
            args.weights = ROOT/'models/yolov8n.pt'
    first = args.action=='stage-one'
    if args.epochs is None:
        args.epochs = 15 if first else 20
    if args.batch is None:
        args.batch = 4 if first else 8
    if args.frames is None:
        args.frames = 300 if args.action=='compare' else 0
    if args.frames<0 or min(args.epochs,args.batch,args.size)<=0 or not 0<args.fraction<=1:
        parser.error('Invalid frame count, epochs, batch or input size')
    out = (args.output or ROOT/'runs'/(args.action+'-'+time.strftime('%Y%m%d-%H%M%S'))).resolve()
    if out.exists():
        parser.error('Choose a fresh output folder to preserve prior results')
    for path in ([ROOT/'models/yolov8n.pt'] if first else [args.initial] if args.action=='train' else [args.weights]):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.action=='demo':
        video_run(args.video,out,args)
    elif args.action=='compare':
        for name in ('192','194'):
            video_run(ROOT/'samples'/(name+'.mp4'),out/name,args,ROOT/'samples'/(name+'.json'))
    else:
        common = dict(data=dataset(first),imgsz=args.size,batch=args.batch,device=args.device,
                      workers=0,project=str(out.parent),name=out.name,plots=True)
        if first:
            YOLO(str(ROOT/'models/yolov8n.pt')).train(**common,epochs=args.epochs,patience=0,
                optimizer='AdamW',seed=42,lr0=.001,warmup_epochs=3,amp=False,scale=.2,
                mosaic=0.,close_mosaic=10,fraction=args.fraction)
        elif args.action=='train':
            YOLO(str(args.initial)).train(**common,epochs=args.epochs,patience=7,optimizer='AdamW',
                seed=42,lr0=.0003,warmup_epochs=1,amp=False,scale=.2,mosaic=.1,close_mosaic=5,
                fraction=args.fraction)
        else:
            result = YOLO(str(args.weights)).val(**common)
            write(Path(result.save_dir)/'metrics.json',{k:float(v) for k,v in result.results_dict.items()})


if __name__=='__main__':
    main()
