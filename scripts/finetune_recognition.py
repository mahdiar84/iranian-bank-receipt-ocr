"""
Generates a PaddleOCR recognition fine-tuning config for Persian receipts,
and prints the exact commands to run the training.

IMPORTANT - read this before running anything:

  The `paddleocr` pip package (in requirements.txt) is INFERENCE-only.
  Training/fine-tuning happens in Baidu's separate PaddleOCR *training*
  repo (github.com/PaddlePaddle/PaddleOCR), using its tools/train.py and
  a YAML config. This script only generates that YAML - it does not, and
  cannot, run training itself here (no GPU / no network in this
  environment). You run the printed commands on your own machine.

  Persian has no dedicated PaddleOCR language model - it shares the
  "arabic" recognition model group with Arabic/Uyghur/Urdu (same script
  family). We fine-tune arabic_PP-OCRv4_rec on your Persian receipt
  crops - this is the standard approach and is what `lang="fa"` in
  app/ocr/paddle_ocr_engine.py already resolves to under the hood.

Usage:
    python scripts/finetune_recognition.py \
        --train-list labels/train_lines/rec_train_list.txt \
        --val-list labels/val_lines/rec_val_list.txt \
        --dict-path labels/persian_dict.txt \
        --output-dir training/arabic_rec_finetune \
        --config-out training/persian_receipt_rec.yml
"""

import argparse
from pathlib import Path

CONFIG_TEMPLATE = """\
Global:
  debug: false
  use_gpu: true
  epoch_num: 100
  log_smooth_window: 20
  print_batch_step: 10
  save_model_dir: {save_model_dir}
  save_epoch_step: 5
  eval_batch_step: [0, 500]
  cal_metric_during_train: true
  pretrained_model: {pretrained_model}
  checkpoints:
  save_inference_dir:
  use_visualdl: false
  infer_img:
  character_dict_path: {dict_path}
  max_text_length: &max_text_length 48
  infer_mode: false
  use_space_char: true
  distributed: false
  save_res_path: {save_model_dir}/predicts.txt

Optimizer:
  name: Adam
  beta1: 0.9
  beta2: 0.999
  lr:
    name: Piecewise
    decay_epochs: [40, 70]
    values: [0.0005, 0.0001, 0.00002]
    warmup_epoch: 3
  regularizer:
    name: L2
    factor: 3.0e-05

Architecture:
  model_type: rec
  algorithm: SVTR_LCNet
  Transform:
  Backbone:
    name: MobileNetV1Enhance
    scale: 0.5
    last_conv_stride: [1, 2]
    last_pool_type: avg
  Head:
    name: MultiHead
    head_list:
      - CTCHead:
          Neck:
            name: svtr
            dims: 64
            depth: 2
            hidden_dims: 120
            use_guide: true
          Head:
            fc_decay: 0.00001
      - SARHead:
          enc_dim: 512
          max_text_length: *max_text_length

Loss:
  name: MultiLoss
  loss_config_list:
    - CTCLoss:
    - SARLoss:

PostProcess:
  name: CTCLabelDecode

Metric:
  name: RecMetric
  main_indicator: acc

Train:
  dataset:
    name: SimpleDataSet
    data_dir: {data_root}
    label_file_list: [{train_list}]
    transforms:
      - DecodeImage:
          img_mode: BGR
          channel_first: false
      - RecAug:
      - MultiLabelEncode:
      - KeepKeys:
          keep_keys: [image, label_ctc, label_sar, length, valid_ratio]
  loader:
    shuffle: true
    batch_size_per_card: 64
    drop_last: true
    num_workers: 4

Eval:
  dataset:
    name: SimpleDataSet
    data_dir: {data_root}
    label_file_list: [{val_list}]
    transforms:
      - DecodeImage:
          img_mode: BGR
          channel_first: false
      - MultiLabelEncode:
      - KeepKeys:
          keep_keys: [image, label_ctc, label_sar, length, valid_ratio]
  loader:
    shuffle: false
    drop_last: false
    batch_size_per_card: 64
    num_workers: 2
"""


def main():
    parser = argparse.ArgumentParser(description="Generate a PaddleOCR recognition fine-tuning config.")
    parser.add_argument("--train-list", required=True, help="rec_train_list.txt from build_paddleocr_labels.py")
    parser.add_argument("--val-list", required=True, help="rec_val_list.txt from build_paddleocr_labels.py")
    parser.add_argument("--dict-path", required=True, help="character dictionary produced alongside the lists")
    parser.add_argument("--data-root", default=".", help="root that the label file paths are relative to")
    parser.add_argument("--output-dir", default="training/arabic_rec_finetune",
                         help="where PaddleOCR should save checkpoints during training")
    parser.add_argument("--config-out", default="training/persian_receipt_rec.yml")
    parser.add_argument(
        "--pretrained-model",
        default="./pretrain_models/arabic_PP-OCRv4_rec_train/best_accuracy",
        help="path to the downloaded pretrained arabic rec model (see printed instructions)",
    )
    args = parser.parse_args()

    config = CONFIG_TEMPLATE.format(
        save_model_dir=args.output_dir,
        pretrained_model=args.pretrained_model,
        dict_path=args.dict_path,
        data_root=args.data_root,
        train_list=args.train_list,
        val_list=args.val_list,
    )

    config_out = Path(args.config_out)
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(config, encoding="utf-8")

    print(f"[OK] Config written to {config_out}\n")
    print("=" * 70)
    print("RUN THESE ON YOUR OWN MACHINE (GPU strongly recommended):")
    print("=" * 70)
    print(f"""
# 1. Clone the PaddleOCR TRAINING repo (separate from the `paddleocr` pip package)
git clone https://github.com/PaddlePaddle/PaddleOCR.git
cd PaddleOCR
pip install -r requirements.txt

# 2. Download the pretrained Arabic-script PP-OCRv4 recognition model
#    (covers Persian - see this script's module docstring for why)
mkdir -p pretrain_models
wget -P pretrain_models https://paddleocr.bj.bcebos.com/PP-OCRv4/multilingual/arabic_PP-OCRv4_rec_train.tar
tar -xf pretrain_models/arabic_PP-OCRv4_rec_train.tar -C pretrain_models

# 3. Copy the generated config + your label/crop files into this repo,
#    keeping the relative paths inside {args.train_list} and
#    {args.val_list} valid from wherever --data-root points.
cp {config_out} configs/rec/persian_receipt_rec.yml

# 4. Train
python tools/train.py -c configs/rec/persian_receipt_rec.yml

# 5. Export the fine-tuned model for inference
python tools/export_model.py \\
    -c configs/rec/persian_receipt_rec.yml \\
    -o Global.pretrained_model={args.output_dir}/best_accuracy \\
       Global.save_inference_dir=./inference/persian_receipt_rec

# 6. Point app/ocr/paddle_ocr_engine.py at the fine-tuned model:
#    PaddleOCR(rec_model_dir="./inference/persian_receipt_rec", rec_char_dict_path="{args.dict_path}", ...)
""")
    print("[NOTE] Start with epoch_num=100 in the config; watch the eval accuracy in the training log "
          "and stop early if it plateaus or starts dropping (overfitting) - re-run scripts/evaluate_ocr.py "
          "against your held-out test set after export to get real numbers, not just training-log accuracy.")


if __name__ == "__main__":
    main()
