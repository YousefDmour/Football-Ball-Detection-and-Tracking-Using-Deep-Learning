# Data, attribution and reuse

This local course package adapts prior experiments in AI-Powered Football Coach. The saved weights and training logs come from the hard-negative pilot 003 and expanded pilot 008. The compact tracker and comparison interface are course-specific implementations. Do not describe all prior work as newly completed for this course.

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) supplies the architecture, pretrained COCO weights and training software. Check the applicable software and weight terms before redistribution.
- [SoccerNet Tracking](https://www.soccer-net.org/tasks/tracking) supplies football sequences and annotations. The original preparation records cite [SN-Tracking-2023](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023), revision 3777f456d908570e10b19e7354744640e77c351e.
- The training set includes 197 reviewed images from the local Barcelona–Bayern footage, SoccerNet examples, hard negatives and motion-blur derivatives. The 453 first-stage images are included in the expanded count. See dataset/stage_one.txt and dataset/blur_pairs.json.
- Validation images come from sequences 151, 152 and 153. Video comparisons use sequences 192 and 194 from game 11. Reference JSON files contain source hashes and per-frame visibility and center annotations.
- YOLO label lines contain class, center x, center y, width and height. Coordinates are normalized to image dimensions. An empty label file is a negative example.
- The two checkpoint manifests preserve historical relative paths. The local equivalents are models/initial.pt and models/football.pt. The YAML logs use portable path descriptions. project.py generates the active dataset YAML.

Keep footage, annotations, model files and derived videos local unless you have redistribution permission. Check course rules for reusing graduation-project material. Cite the original dataset, model, your earlier work and any collaborators.
