# no training: the same sonar models also give their low-score boxes (0.01 instead of 0.05). The tracker may find missed divers among them
set -e
CUT=0.01 BOXDIR=fusion_boxes_c01 bash scripts/queue_folds.sh
D=third_party/OpenPCDet/data
python scripts/past_frames.py --data $D/diver3d --train $D/fusion_boxes_c01/train.json --out third_party/OpenPCDet/output/lowscore_s666 sonar_low=$D/fusion_boxes_c01/val.json
