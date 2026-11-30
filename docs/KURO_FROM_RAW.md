# Train và chẩn đoán Kuro Siwo trên máy mới

Cần Linux hoặc WSL2, GPU NVIDIA có CUDA, `git`, `uv` và quyền truy cập
Hugging Face để lấy dữ liệu và ImageNet weights. Chạy lần lượt trong cùng một
terminal, từ thư mục gốc của checkout chứa hướng dẫn này. Nếu chưa có repo,
chạy `git clone https://github.com/tungvoi38/final_cv.git` và `cd final_cv`.
Ba seed Full20 cần
khoảng 31 GB cho riêng checkpoint theo epoch. Tính thêm 7,53 GB cho raw
data và dung lượng cho best checkpoints, MLflow và OOF nếu chạy bước 4.

## 1. Cài môi trường và tải dữ liệu

```bash
set -euo pipefail
uv venv --python 3.12 .venv-unet
source .venv-unet/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements-unet.txt
uv pip install -e .
uv pip check
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU required"'

export HF_HOME="$PWD/data/raw/.hf"
unset HF_HUB_OFFLINE
mkdir -p outputs
export RAW="$PWD/data/raw/kuro_siwo/geobench_kuro_siwo.tortilla"
python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from scripts.shared.dataset_kuro import REVISION, verify_raw

raw = Path(os.environ["RAW"])
if not raw.exists():
    hf_hub_download("aialliance/kuro_siwo", raw.name, repo_type="dataset",
                    revision=REVISION, local_dir=raw.parent)
verify_raw(raw)
print(raw)
PY
```

Nếu Hub yêu cầu đăng nhập, dùng `hf auth login` với tài khoản của bạn. Lần train
đầu tự tải backbone ImageNet qua SMP. Có thể đặt `HF_HUB_OFFLINE=1` sau khi tải
xong backbone nếu cần chạy các seed còn lại offline.

## 2. Train Full20 và đánh giá trên validation

```bash
export OUT="$(mktemp -d "$PWD/outputs/kuro-fresh-XXXXXXXX")"
export OUTPUT_ROOT="$OUT"
export FULL_NEW="$OUT/full20"
mkdir -p "$FULL_NEW"
for seed in 42 43 44; do
  run_id="full20-seed$seed"
  python -u -m scripts.SCRIPT_PROJECT.train_model --repo . --raw "$RAW" \
    --out "$FULL_NEW" --run-id "$run_id" --seed "$seed" --epochs 20 --batch-size 2 --workers 2 \
    --optimizer adamw --loss ce_dice --encoder-lr 3e-5 --decoder-lr 1e-4 --weight-decay 0.01 \
    --head a3 --sar-delta --sar-pre-variability --sampling event_sqrt \
    --selection pooled_miou --averaging sma 2>&1 | tee "$FULL_NEW/$run_id.log"
done
python -m scripts.SCRIPT_PROJECT.evaluate_erm individual evaluate \
  --fresh-root "$FULL_NEW" --out "$OUT/online-validation"
python -m scripts.SCRIPT_PROJECT.evaluate_fresh_eoa \
  --runs "$FULL_NEW" --out "$OUT/eoa-validation"
```

Training lưu cả Online và SMA ở mỗi epoch, cùng MLflow cục bộ. Bảng
`online-validation/mean_std.csv` dùng best Online của cùng lần train.
`eoa-validation/validation_comparison.csv` so sánh EoA và Flip TTA với
ngưỡng mặc định và ngưỡng chọn trên validation. Nếu cần một run ERM độc lập,
xem [Vanilla ERM](../scripts/SCRIPT_PROJECT/README.md#02-vanilla-erm).

## 3. Chạy chẩn đoán trên test

```bash
python -m scripts.SCRIPT_PROJECT.audit_checkpoint_instability \
  --run "$FULL_NEW" --fresh-selection "$OUT/eoa-validation/selection.json" \
  --out "$OUT/checkpoints"
python -m scripts.SCRIPT_PROJECT.analyze_eoa --fresh \
  --validation-dir "$OUT/eoa-validation" --out "$OUT/threshold"
printf 'Kết quả: %s\n' "$OUT"
```

| Muốn xem | Tệp trong `$OUT` |
| --- | --- |
| Validation/Test theo epoch, Spearman và độ dao động top 5 | `checkpoints/epoch_metrics.csv`, `summary.csv`, `seed-*.png`, `rank_scatter.png` trong `checkpoints/` |
| Biến động qua seed và vị trí checkpoint EoA | `checkpoints/best_across_seeds.csv`, `variability_reduction.csv`, `eoa_stability.csv` trong `checkpoints/` |
| Độ nhạy ngưỡng và đường precision–recall | `threshold/` |

Xếp hạng và ngưỡng được khóa trên validation trước khi mở test. Điểm test
chỉ dùng hậu nghiệm. Nếu dừng giữa chừng ở chẩn đoán checkpoint, chạy lại
lệnh với cùng đường dẫn để dùng tiếp các điểm test đã lưu.

## 4. Tùy chọn — tạo OOF để chạy chẩn đoán ngưỡng từ source

```bash
export AUDIT="$OUT/oof-audit" PILOT_NEW="$OUT/oof-pilot" OOF_NEW="$OUT/oof-eoa"
python -m scripts.SCRIPT_PROJECT.prepare_crossfit_audit \
  --raw "$RAW" --runs "$FULL_NEW" --out "$AUDIT"
python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla plan --audit "$AUDIT" --raw "$RAW" --out "$PILOT_NEW"
for fold in 1 2 3; do
  python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla train --out "$PILOT_NEW" --fold "$fold"
  python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla export-oof --out "$PILOT_NEW" --fold "$fold"
done
for stage in fit export-validation evaluate; do
  python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla "$stage" --out "$PILOT_NEW"
done
python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla_eoa plan --pilot "$PILOT_NEW" --audit "$AUDIT" --out "$OOF_NEW"
for fold in 1 2 3; do
  for seed in 43 44; do
    python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla_eoa train --out "$OOF_NEW" --fold "$fold" --seed "$seed"
  done
  python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla_eoa export-oof --out "$OOF_NEW" --fold "$fold"
done
for stage in fit export-validation evaluate; do
  python -m scripts.SCRIPT_PROJECT.run_crossfit_ccla_eoa "$stage" --out "$OOF_NEW"
done
python -m scripts.SCRIPT_PROJECT.audit_ccla_scalar_bias --run "$OOF_NEW" --out "$OUT/oof-scalar"
```

Manifest fold và vùng validation được sinh từ metadata của raw archive.
Các bảng, biểu đồ và checkpoint ở hướng dẫn này thuộc **run mới**. Các
lệnh replay cố định theo run ID, checkpoint hash hoặc prediction cũ thuộc
[hướng dẫn dành cho run lưu trữ](KURO_REPRODUCTION.md).
