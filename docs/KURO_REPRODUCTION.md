# Chạy lại báo cáo Kuro Siwo

**Muốn lấy bảng và biểu đồ?** Chạy mục 1 và 2 trên máy nghiên cứu. Các lệnh dùng
kết quả đã lưu và chạy trên CPU. Mục 3 dành cho máy mới hoặc người muốn train lại.

## 1. Chuẩn bị

Mở Bash và dán khối lệnh này. Giữ nguyên terminal cho các bước sau.

```bash
cd /home/phun/tung/test/final_cv
source .venv/bin/activate
set -euo pipefail

export KURO_ROOT=/DATA/phun/kuro_siwo
export FULL="$KURO_ROOT/eoa/a3-pre-variability-eoa-full20-dBl4IU"
export OOF="$KURO_ROOT/a3-ccla-crossfit-eoa-i6QSLo"
export HIST="$KURO_ROOT/a3-best-methods-test-bhrsk8"
export ARTIFACTS="$(realpath ../artifacts)"
export RUNS="$(realpath ../run)"

python -m scripts.SCRIPT_PROJECT.check_reproduction \
  --kuro-root "$KURO_ROOT" --runs "$RUNS" --artifacts "$ARTIFACTS"
```

Nếu preflight báo thiếu file, đối chiếu đường dẫn trong mục 3. Thêm
`--verify-large-files` vào lệnh trên để kiểm SHA-256 của raw archive và checkpoint.

## 2. Tạo bảng và biểu đồ

```bash
mkdir -p outputs
OUT="$(mktemp -d "$PWD/outputs/kuro-report-XXXXXXXX")"
printf 'Thư mục kết quả: %s\n' "$OUT"

python -m scripts.SCRIPT_PROJECT.audit_historical_test \
  --results "$HIST/results" --out "$OUT/historical"
python -m scripts.SCRIPT_PROJECT.audit_ccla_scalar_bias \
  --run "$OOF" --out "$OUT/oof_scalar"
python -m scripts.SCRIPT_PROJECT.analyze_threshold_sensitivity \
  --oof-run "$OOF" --test-run "$HIST" \
  --prior-audit "$OUT/historical" --out "$OUT/threshold"
python -m scripts.SCRIPT_PROJECT.evaluate_oof_source_reference \
  --threshold-results "$OUT/threshold" --out "$OUT/source_reference"
python -m scripts.SCRIPT_PROJECT.analyze_sar_threshold_robustness \
  --threshold-results "$OUT/threshold" --out "$OUT/sar"
python -m scripts.SCRIPT_PROJECT.bootstrap_events \
  --run "$FULL" --artifacts "$ARTIFACTS" \
  --ablation "$RUNS/a3-11ch-ablation-yd6pBu/results/ablation.csv" --out "$OUT/bootstrap"

find "$OUT" -maxdepth 2 -name REPORT.md -print
```

| Muốn xem | Mở trong thư mục kết quả |
| --- | --- |
| So sánh các phương pháp trên historical test | `historical/REPORT.md`, `historical/summary.csv` |
| Chọn ngưỡng từ OOF | `oof_scalar/` |
| Độ nhạy theo ngưỡng | `threshold/REPORT.md` |
| So sánh ngưỡng OOF và đặc trưng SAR | `source_reference/`, `sar/REPORT.md` |
| Khoảng tin cậy theo event | `bootstrap/` |

Để xem bảng validation đã lưu của Vanilla ERM và EoA + Flip TTA, chạy:

```bash
head -n 10 "$ARTIFACTS/vanilla-erm-validation-vFYh6v/vanilla-erm-vanilla-erm-validation-vFYh6v/mean_std.csv"
head -n 10 "$ARTIFACTS/a3-eoa-flip-tta-q8H1dB/results/validation_comparison.csv"
```

## 3. Chuyển máy hoặc train lại

| Trường hợp | Cần chuẩn bị |
| --- | --- |
| Chạy mục 2 trên máy mới | Checkout có hướng dẫn này, môi trường theo [runbook](../scripts/SCRIPT_PROJECT/README.md#environment-and-paths), cây `/DATA/phun/kuro_siwo` và hai thư mục `artifacts/`, `run/` ngang cấp repo. |
| Di chuyển MLflow | Giữ `mlflow.db` cùng `mlflow_artifacts/` và các URI `file://` mà DB tham chiếu. Preflight tra run IDs và metrics bằng SQLite chỉ đọc. |
| Train từ raw data | GPU CUDA, raw archive đã pin, cache ImageNet tại `$KURO_ROOT/.hf` và hai manifest OOF gốc tại `$RUNS/a3-ccla-crossfit-audit-1nLYTP`. Xem [training và cross-fitting](../scripts/SCRIPT_PROJECT/README.md#02-vanilla-erm). |

Trên máy mới, sửa dòng `cd` ở mục 1 và kích hoạt đúng venv bạn đã cài.
Các file lịch sử chứa đường dẫn tuyệt đối. Giữ cấu trúc và tên run gốc, rồi làm
theo [hướng dẫn gắn lại đường dẫn](../scripts/SCRIPT_PROJECT/README.md#đường-dẫn-nhúng-trong-json-đổi-biến-shell-chưa-đủ)
nếu ổ lưu trữ đổi vị trí. Full20 cần khoảng 31 GB chỉ cho các checkpoint theo epoch.

## Phạm vi đã kiểm

- Sáu phân tích CPU ở mục 2 đã chạy trên máy nghiên cứu. Tám CSV của historical
  test audit khớp từng byte với bản lưu. Các phân tích historical test dùng để chẩn đoán.
- Đã train thử Vanilla ERM và SMA từ raw data với ngân sách rút gọn, đánh giá lại
  trên 1.000 patch validation và tạo khóa bias EoA mới. Đã kiểm cả hai OOF planner
  bằng inventory sinh lại từ checkpoint full20 đã lưu.
- Chưa kiểm chứng chạy trọn luồng trên máy mới. Audit Vanilla lịch sử cần loader
  khớp hash tại `0db9983:scripts/kuro_dataset.py`. Full20 còn thiếu bản trainer/SMA
  khớp hash, và chẩn đoán test 20 epoch chỉ có sáu cặp quan sát lịch sử.
  Xem [bàn giao nghiên cứu](KURO_SIWO_RESEARCH_HANDOFF.md) để truy vết các run.
