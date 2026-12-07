# Football Ball Detection and Tracking Using Deep Learning

Neural Networks course project · Experimental report

## Research question

Does fine-tuning a compact detector improve football localization in wide broadcast footage? Does associating detections over time further improve the selected center? The experiment separates the learned image detector from a deterministic temporal rule.

## Data and learning

The final training split contains 2,378 images, including 90 empty labels and 2,321 ball boxes. The validation split contains 71 images with one ball each. A byte-level audit found no identical images across splits. Related frames and augmented examples are correlated.

YOLOv8n uses convolutions and C2f blocks to learn visual features, combines features at different spatial resolutions and predicts boxes and class scores. Fine-tuning specializes the detector to one class. The unfused model contains 3,138,003 parameters. Training combines bounding-box regression, classification and distribution focal loss. The latter models distances to box boundaries across discrete bins. Gradients update the network through AdamW.

| Setting | First stage | Expanded stage |
|---|---:|---:|
| Starting weights | COCO YOLOv8n | First-stage checkpoint |
| Training images | 453 | 2,378 |
| Input size | 960 | 960 |
| Batch size | 4 | 8 |
| Initial learning rate | 0.001 | 0.0003 |
| Epoch budget | 15 | 20 |
| Epochs completed | 15 | 15 |
| Best validation epoch by mAP50–95 | 12 | 8 |
| Best mAP50–95 | 20.64% | 22.15% |

The expanded dataset includes 378 motion-blurred derivatives. Other settings also changed between stages, so the gain cannot be attributed to blur alone. Both stages used seed 42. The expanded run stopped after seven epochs without an improvement.

## Validation

A fresh evaluation of the saved expanded checkpoint yielded precision 77.57%, recall 45.07%, mAP50 48.87% and mAP50–95 22.15%. The precision and recall describe the validation operating point. AP summarizes a confidence sweep. The stricter overlap thresholds penalize small localization offsets strongly for a tiny ball. Validation was used for checkpoint selection.

## Tracking experiment

The generic model uses COCO sports ball class 32. The specialized model uses class 0. Both run at input size 960 with a 0.05 detection floor. The first two methods select the strongest detection. The threshold control rejects scores below 0.10. The tracker starts at 0.10, predicts a search center from previous velocity, ranks nearby measurements by confidence minus a distance penalty and resets after a short gap. It never reports a predicted point without an image detection. It uses no future frames.

Each clip contributes its first 300 frames at 25 FPS. A center within 20 pixels of the reference at 1920 × 1080 is correct. All 600 reference frames have a visible ball. Each cell reports correct / wrong / missing.

| Method | SNMOT-192 | SNMOT-194 | Correct across both |
|---|---:|---:|---:|
| Generic YOLOv8n | 211 / 47 / 42 | 54 / 50 / 196 | 265 / 600 (44.2%) |
| Fine-tuned detector | 245 / 53 / 2 | 86 / 168 / 46 | 331 / 600 (55.2%) |
| Fine-tuned at 0.10 | 244 / 47 / 9 | 80 / 87 / 133 | 324 / 600 (54.0%) |
| Fine-tuned with tracking | 269 / 8 / 23 | 82 / 101 / 117 | 351 / 600 (58.5%) |

## Interpretation

Fine-tuning added 66 correct frames relative to the generic model. Temporal association added another 20 overall. On clip 194 it lost four correct frames relative to the raw specialized detector while reducing wrong positions by 67 and increasing missing frames by 71. This tradeoff matters if later match statistics depend on reliable positions.

Both clips belong to the same match and were used in earlier development. Results describe these clips only. The video score measures center localization and differs from box AP. Visible-only frames cannot measure false detections when the ball is absent. No real-time throughput claim follows from prerecorded playback.

## Next experiment

Freeze thresholds before testing on unseen matches. Include absent-ball frames, different kits and camera distances. Report per-match correct, wrong and missing counts, false marks during absence, reacquisition delay and end-to-end processing speed.

## Evidence

See results/original_training for logs, results/validation for fresh curves, results/dataset_audit.json for counts, and results/comparison for frame-level outputs. Data sources and reuse notes are in data.md.
