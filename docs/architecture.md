# Architecture

Independent implementation; all original project models are trained here.

## Components

Original GTSRB training crops -> saved track-group split -> common RGB 64x64 preprocessing -> custom SignCNN or official ImageNet MobileNetV3 Small -> 43 logits. Cross entropy operates on logits; softmax is used only for exported confidences. SignCNN uses three convolution/BN/ReLU/pooling blocks followed by a compact head. Layer shapes and counts are derived and checked in code.

Original GTSDB scenes -> saved scene-group split -> one-class sign localization using YOLOv8n or Faster R-CNN with MobileNetV3 FPN -> confidence filtering and class-agnostic IoU/NMS -> crop -> selected classifier -> 43-type signs and JSON. The one-class detector avoids requiring every rare GTSDB sign type in validation. The classifier supplies the type, and the end-to-end 43-class pipeline is evaluated separately.

Classical reference: fixed HSV segmentation and connected-contour shape filtering, without learned parameters. Measure detection performance on validation only.

Experiments use the same saved split and metric definitions. Proposed engineering targets before training: classifier macro F1 >=0.90; localization AP50 >=0.80 and recall >=0.80; pipeline mean latency <=50 ms on this laptop GPU; deployed weight files <=50 MB combined. These are proposals, not instructor-approved thresholds or embedded-board claims.

## Artifacts

data/manifests holds splits/audit; results holds configurations, histories, weights and measurements; output holds figures and demo outputs; deliverables holds reports and defense materials. A frozen manifest pins splits, models, thresholds and selection before the final test. Official test evaluation has an exclusive lock and stored predictions; re-rendering reports must not rerun test inference.
