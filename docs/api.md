# Demonstrator JSON contract

`scripts/demo.py --image <path> --output <directory>` saves input.png, annotated.png and result.json. It is a finite command, not a server. Requires the CUDA environment and frozen weights/configuration.

Each result contains image, image_size `[width,height]`, signs, sign_count, inference_ms, detector, classifier and coordinate_convention.

Each sign contains box_xyxy `[x1,y1,x2,y2]` in original-image pixel coordinates with exclusive upper bounds, class_id in 0..42, class_name, score, detector_score and classifier_score. Boxes are clipped to the image; empty boxes are discarded. score is detector_score multiplied by classifier_score, not a calibrated safety probability. sign_count equals the number of returned signs after the frozen detector confidence, NMS and combined-score thresholds. No detected signs produces an empty list and count zero.

inference_ms excludes file reading and initial model loading. A first invocation includes cold framework effects; use the separate warmed benchmark for comparisons. Batch-generated test JSON contains the essential business fields image, signs and sign_count; it is not a latency benchmark.

Dataset loaders exposed for training accept only `train` and `validation`. Official-test reading is confined to the explicit final evaluation stage, guarded by hashes and a lock.
