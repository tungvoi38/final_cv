# Project runbook

Trình tự report: **Data Preparation → Vanilla ERM → Model Stabilization →
Threshold Diagnosis → OOF Cross-Fitting → Decision Optimization → Evaluation**.
Các lệnh dưới đây chạy bằng Bash, từ repo root, sau khi kích hoạt môi trường.
Chúng là hướng dẫn tái lập; refactor không tự chạy training/inference.

## Environment and paths

### Chọn việc cần tái lập trước

| Bạn có gì / muốn làm gì | Có thể chạy |
|---|---|
| Chỉ có checkout | Cài môi trường, `--help`, synthetic tests; chưa tái lập được bảng kết quả |
| Có raw archive đúng checksum | Bước 01 và các vòng training mới ở bước 02/03; chưa đủ để audit theo selection lịch sử |
| Có bộ run/checkpoint/log/config gốc | Audit/evaluate từng bước tương ứng sau khi kiểm đường dẫn nhúng và source locks |
| Có OOF/test caches, locks và bảng kết quả gốc | Bước 06/07; một số phân tích vẫn cần raw archive và metadata |

Đây là runbook cho nhiều nhánh công việc, **không phải một script chạy từ đầu đến
cuối chỉ với checkout**. Bước 05 còn cần ba audit files bên ngoài repo. Training
mới không tự tạo lại selection/calibration và các locks lịch sử. Máy khác có thể
chạy code với đủ inputs; chưa có bằng chứng tái lập toàn bộ metrics trên máy mới.

### Vào đúng checkout

Chép hoặc clone đúng commit/source snapshot được bàn giao, gồm cả file untracked
nếu dùng bản chưa commit. Cài sẵn `git`, `uv`, Python 3.12 và driver GPU phù hợp
với bản PyTorch định dùng. Trong **Bash của Linux/WSL2**, sửa đường dẫn sau:

```bash
export REPO="/home/your_name/projects/Final_project"
cd "$REPO"
test -f pyproject.toml
test -f scripts/SCRIPT_PROJECT/train_model.py
```

Ví dụ repo trên ổ D: trong WSL dùng `/mnt/d/.../Final_project`, không dùng
`D:\...`. Luôn đặt đường dẫn trong dấu `"..."` khi có khoảng trắng. Lệnh Bash,
heredoc và `export` bên dưới không thể dán nguyên khối vào PowerShell.

Linux/WSL2, Python 3.12, CUDA GPU cho training/inference. CPU đủ cho thống kê từ
confusion matrices. Cài đúng environment snapshot của run cũ nếu có. Khi không
có, môi trường sau phục vụ chạy code, không bảo đảm exact historical retraining:

```bash
uv venv --python 3.12 .venv-unet
source .venv-unet/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements-unet.txt
uv pip install .
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
```

Chọn GPU phù hợp trước khi chạy. Training mới cần ImageNet weights trong cache
Hugging Face; chế độ offline không tự tải weights. Dùng cache và snapshot của run
gốc để tái lập initialization. Inference từ checkpoint không cần weights khởi tạo.
Không dùng `uv run --locked` cho môi trường U-Net này: lock hạ tầng không chứa
toàn bộ dependencies nghiên cứu. Windows native chỉ phục vụ kiểm tra CPU phù hợp;
để chạy nguyên runbook này, mở WSL2/Linux. Sau cài đặt chạy `uv pip check`.
`requirements-unet.txt` là bộ phiên bản đã kiểm tra CPU, chưa phải lock CUDA hay
snapshot đầy đủ của experiment gốc. Giữ bản torch CUDA đã chọn và lưu `pip freeze`.

Nếu máy chỉ kiểm tra CPU, thay lệnh cài torch CUDA bằng:

```bash
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
# Sau đó cài requirements-unet.txt và package như trên; không chạy inference CUDA.
```

Khi `HF_HUB_OFFLINE=1`, phải có sẵn cache weights nếu muốn train từ đầu. Có thể
chỉ định cache đã chép từ máy gốc bằng `export HF_HOME="/duong/dan/hf_cache"`
trước khi khởi chạy Python. Không tắt offline rồi coi weights tải mới là snapshot
đã xác minh của run cũ.

### Các đường dẫn bạn cần sửa

Đổi các giá trị bên dưới sang vị trí thực trên máy bạn. Không cần có tất cả inputs
nếu chỉ chạy một bước. Giữ nguyên tên thư mục run bên trong bộ artifact đã chép.
Tên thư mục cha có thể khác; tên thư mục run và cấu trúc bên trong phải giữ nguyên.

```bash
set -euo pipefail
export KURO_ROOT="/mnt/storage/kuro_siwo"       # SỬA: nơi chứa bộ dữ liệu/runs đã chép
export RAW="$KURO_ROOT/raw/geobench_kuro_siwo.tortilla"
export FULL="$KURO_ROOT/eoa/a3-pre-variability-eoa-full20-dBl4IU"
export SELECTION="$FULL/comparison/selection.json"
export PILOT="$KURO_ROOT/a3-ccla-crossfit-pilot-k4h5Au"
export OOF="$KURO_ROOT/a3-ccla-crossfit-eoa-i6QSLo"
export HIST="$KURO_ROOT/a3-best-methods-test-bhrsk8"
export ARTIFACTS="/mnt/storage/artifacts"      # SỬA: giữ nguyên các thư mục con
export ABLATION="/mnt/storage/run/a3-11ch-ablation-yd6pBu/results/ablation.csv" # SỬA
export OUTPUT_ROOT="$REPO/outputs"            # SỬA nếu cần ổ khác đủ dung lượng
mkdir -p "$OUTPUT_ROOT"
export OUT="$(mktemp -d "$OUTPUT_ROOT/report-XXXXXXXX")"
uv pip freeze > "$OUT/environment.txt"
git rev-parse HEAD > "$OUT/source_commit.txt"
git diff --binary > "$OUT/source_changes.patch"
```

Trước experiment chính thức, dùng commit đã review hoặc lưu toàn bộ source checkout;
`git diff` không chứa các file mới còn untracked. Snapshot ở trên bổ sung provenance,
không thay thế source snapshot đầy đủ.

Không đổi tên thư mục run cũ: nhiều locks kiểm tra `run_id == directory.name`.
Nếu artifact chứa absolute paths, mount lại đường dẫn gốc hoặc dùng tùy chọn
relocation vốn có của CLI; không sửa JSON cũ tại chỗ. Các output con trong lệnh
dưới phải chưa tồn tại. `OUT` mới giúp giữ nguyên toàn bộ kết quả cũ.

| Biến | Nội dung cần có | Bước dùng |
|---|---|---|
| `RAW` | File `.tortilla` nguyên gốc, không phải thư mục | 01, training; các evaluator có thể lấy raw từ JSON thay vì biến này |
| `FULL`, `SELECTION` | Full20 run tree, `comparison/selection.json`, các seed directories/checkpoints/histories/logs được tham chiếu | 02/03/07 |
| `PILOT`, `OOF` | Frozen config, fold manifests, checkpoint/cache/fit/results nguyên cấu trúc | 05/06/07; `PILOT_NEW`/`OOF_NEW` dùng khi tạo run mới |
| `HIST` | Benchmark tree gồm frozen config, cache, locks, `results/` | 07 |
| `ARTIFACTS` | Toàn bộ các thư mục kết quả được lệnh phân tích tham chiếu | 03/04/07 |
| `ABLATION` | File CSV, không phải thư mục `results` | 04/07 |
| `OUT` | Thư mục cha mới do `mktemp` tạo; các output con phải chưa tồn tại | Mọi bước xuất kết quả |

### Đường dẫn nhúng trong JSON: đổi biến shell chưa đủ

Các biến trên **không được tự động đọc bởi mọi CLI**. Chúng chỉ có tác dụng khi
được truyền qua cờ lệnh hoặc `os.environ` trong snippet. Cụ thể:

| Lệnh | Khả năng đổi vị trí đầu vào |
|---|---|
| `train_model` | Nhận `--raw`, `--out`, `--repo` trực tiếp; dùng cho run mới |
| `evaluate_erm individual audit/evaluate` | Không có `--selection`/`--raw`; đọc selection từ calibration JSON trong repo, rồi đọc các đường dẫn trong selection |
| `evaluate_eoa calibrated` | Có `--selection`; chỉ đổi vị trí **file selection nguyên byte**, không đổi các checkpoint/raw paths bên trong |
| `evaluate_erm ensemble` | Có `--selection`; checkpoint/raw vẫn lấy từ nội dung selection |
| `analyze_eoa` | Selection lấy từ recipe trong repo; `--validation-dir` không thay thế selection/raw |
| `audit_historical_test`, `analyze_threshold_sensitivity` | Có cờ chọn run/results nhưng vẫn đọc raw/manifest/cache paths từ frozen configs/locks |
| Các stage cross-fit/benchmark sau `plan` | Dùng đường dẫn đã khóa lúc plan; `--out` không phải cơ chế relocate cả study |

Các extension trong RESEARCH còn có đường dẫn tương đối với checkout được viết
trong code, ví dụ `../artifacts/...`; xem [giới hạn đường dẫn research](../SCRIPT_RESEARCH/README.md).
`ARTIFACTS` chỉ áp dụng cho những lệnh thực sự nhận `--artifacts`.

Để dùng bộ lịch sử trên máy khác, chép nguyên cây dữ liệu/artifacts và **mount tại
đúng absolute paths mà JSON ghi**. Ví dụ nếu tất cả `/DATA/phun/kuro_siwo/...`
đã được chép nguyên cấu trúc vào `$KURO_ROOT`, có thể tạo bind mount dưới đây.
Đây là lệnh thiết lập filesystem cần quyền admin, người vận hành tự thực hiện;
chỉ dùng đích trống, chưa mount, không che dữ liệu đang có:

```bash
export LEGACY_ROOT=/DATA/phun/kuro_siwo
test -d "$KURO_ROOT"
sudo mkdir -p "$LEGACY_ROOT"
if mountpoint -q "$LEGACY_ROOT" || [ -n "$(ls -A "$LEGACY_ROOT")" ]; then
  echo "Dừng: đích đã mount hoặc không trống; kiểm tra mapping hiện có trước." >&2
  exit 1
fi
sudo mount --bind "$KURO_ROOT" "$LEGACY_ROOT"
sudo mount -o remount,bind,ro "$LEGACY_ROOT"
test -r "$LEGACY_ROOT/raw/geobench_kuro_siwo.tortilla"
test -r "$LEGACY_ROOT/eoa/a3-pre-variability-eoa-full20-dBl4IU/comparison/selection.json"
```

Mount này không sửa JSON hoặc hash; output mới vẫn ghi dưới `$OUT`. Mount tạm mất
sau reboot. Sau khi các tiến trình dùng mount đã kết thúc, người vận hành có thể
`sudo umount "$LEGACY_ROOT"`. Nếu JSON còn tham chiếu prefix khác, phải cung cấp
mapping tương ứng. Bind mount giữ đường dẫn chuẩn tốt hơn symlink vì một số lệnh
dùng `Path.resolve()`. Không có quyền mount và CLI không có cơ chế relocation thì
nhánh lịch sử đó chưa chạy được trên máy hiện tại; sửa các biến shell không đủ.

### Kiểm tra trước khi chạy tác vụ tốn tài nguyên

Chạy kiểm tra nhỏ dưới đây trong cùng Bash session, sau khi sửa các biến. Nó chỉ
kiểm tra vị trí top-level và đọc selection, không tải dữ liệu/weights hay inference.
Biến nào báo thiếu thì chỉ bỏ qua nếu không chạy bước phụ thuộc nó:

```bash
python - <<'PY'
import json, os
from pathlib import Path
for key in ('RAW', 'FULL', 'SELECTION', 'OOF', 'HIST', 'ARTIFACTS', 'ABLATION'):
    p = Path(os.environ[key])
    print(key, 'OK' if p.exists() else 'MISSING', p)
p = Path(os.environ['SELECTION'])
if p.is_file():
    selection = json.loads(p.read_text())
    refs = [selection['protocol']['training']['raw']]
    refs += [m['checkpoint'] for kind in ('online', 'sma') for m in selection[kind]]
    for value in refs:
        q = Path(value)
        print('EMBEDDED', 'OK' if q.is_file() else 'MISSING', q)
PY
python -m scripts.SCRIPT_PROJECT.train_model --help
python -m scripts.SCRIPT_PROJECT.evaluate_erm individual audit --help
```

Đây chưa phải xác minh toàn bộ manifest/cache/hash hay dung lượng GPU/ổ đĩa.
Bước 01 xác minh raw; mỗi evaluator tiếp tục kiểm checksum và protocol riêng.
Đặc biệt, source locks lịch sử có thể từ chối checkout đã refactor dù mount đúng:
khi đó cần đúng source snapshot của run, không xóa guard hoặc thay hash.
Nếu không có snapshot đó, chỉ ghi nhận phần đã chạy được, không tuyên bố exact replay.

| Lỗi thường gặp | Xử lý |
|---|---|
| `No module named scripts` | `cd "$REPO"`, kích hoạt đúng venv; dùng `python -m ...` |
| `FileNotFoundError` chứa `/DATA/...` | Kiểm tra đường dẫn nhúng và mount, không chỉ `$RAW` |
| Checkpoint/selection/source hash mismatch | Kiểm bản copy, snapshot source và protocol; không sửa hash cho qua |
| Output đã tồn tại | Tạo `OUT` mới; không xóa đè kết quả đã có |
| `CUDA GPU is required` | Kiểm driver, bản torch CUDA và `CUDA_VISIBLE_DEVICES` trước Python |
| Thiếu pretrained weights khi offline | Cung cấp đúng cache khởi tạo hoặc snapshot đã xác minh |
| Thiếu audit manifests của OOF | Lấy ba file gốc nêu ở bước 05; checkout không tự sinh được |

## 01. Data Preparation

Code: `scripts.shared.dataset_kuro`; QC trong `notebooks/kuro_preprocess.ipynb`.
Input: archive 7,529,588,233 bytes, revision
`25997dc683df721de44fe6f68a4ce1b36f4562eb`. SHA-256:
`4830fe6f23bf9750dee0c765850724b55026bf5d47cb67162d3ef7dcb04c3bbd`.
Nếu chưa có archive, dùng `notebooks/kuro_download.ipynb`; không dùng GEOID
`repository download` để thay thế dataset Kuro.

Lệnh CPU kiểm checksum, event isolation, xuất metadata và audit footprint bằng
primitive đã có. Nó không fit normalization, không đổi split, không cache raster:

```bash
python - <<'PY'
import os
from pathlib import Path
from scripts.shared.dataset_kuro import RawArchive, write_json
from scripts.shared.splits import development, footprint_neighbors
archive = RawArchive(os.environ['RAW'])
out = Path(os.environ['OUT']) / '01_data'
archive.save_metadata(out)
rows, events = development(archive.frame)
pairs = [(i, int(j)) for i, near in enumerate(footprint_neighbors(rows)) for j in near if j > i]
write_json(out / 'development_overlap.json', {
    'scope': 'different-event development patch footprints; excludes within-event overlap',
    'event_counts': {k: len(v) for k, v in events.items()},
    'pairs': [{'first': str(rows.iloc[i]['tortilla:id']), 'second': str(rows.iloc[j]['tortilla:id']),
               'first_split': rows.iloc[i]['tortilla:data_split'],
               'second_split': rows.iloc[j]['tortilla:data_split']} for i, j in pairs],
    'parent_scene_independence': 'unverified',
})
print(archive.audit)
PY
```

Output: `01_data/manifest.json`, `preprocess_config.json`, `development_overlap.json`.
Preprocessing giữ 3 thời điểm VV/VH + DEM, fixed external normalization, mask 255;
11ch thêm delta và pre-variability trong trainer. Official split là 4000/1000/2000
patch và 27/6/10 event. Cross-fitting dùng 959 validation patch đã lọc footprint;
không áp scope đó tự động cho baseline official. Audit historical test ở bước 07
kiểm tra riêng train–test, val–test và overlap nội bộ test từ metadata đã lưu.

## 02. Vanilla ERM

Vanilla chính thức lấy **raw online** best-validation checkpoints của ba seed
42/43/44 từ run full20, không phải SMA weights. Audit đọc hashes/tensors bằng CPU;
`evaluate` cần GPU, xuất checkpoint raw và metrics vào thư mục mới:

```bash
python -m scripts.SCRIPT_PROJECT.evaluate_erm individual audit
python -m scripts.SCRIPT_PROJECT.evaluate_erm individual evaluate --out "$OUT/02_vanilla"
```

Input mặc định: selection/config trong `configs/experiments/unet_a3_eoa_flip_tta.json`
và artifacts được selection tham chiếu. Output: `metrics_by_seed.csv`, `mean_std.csv`,
per-seed `best.pt`, `frozen_config.json`, `validation_events.csv`, copied training logs.
Để không inference lại, dùng chính các bảng này từ run đã có trong handoff.

Training từ đầu là lựa chọn tốn tài nguyên, **chỉ chạy khi chủ động cần run mới**:

```bash
export VANILLA_NEW="$(mktemp -d "$OUTPUT_ROOT/vanilla-XXXXXXXX")"
for seed in 42 43 44; do
  run_id="$(basename "$VANILLA_NEW")-seed$seed"
  python -u -m scripts.SCRIPT_PROJECT.train_model --repo . --raw "$RAW" \
    --out "$VANILLA_NEW" --run-id "$run_id" --epochs 20 --batch-size 2 --workers 2 --seed "$seed" \
    --optimizer adamw --loss ce_dice --encoder-lr 3e-5 --decoder-lr 1e-4 --weight-decay 0.01 \
    --head a3 --sar-delta --sar-pre-variability --sampling event_sqrt \
    --selection pooled_miou --averaging none 2>&1 | tee "$VANILLA_NEW/$run_id.log"
done
python -m scripts.SCRIPT_PROJECT.evaluate_erm individual audit --fresh-root "$VANILLA_NEW"
python -m scripts.SCRIPT_PROJECT.evaluate_erm individual evaluate --fresh-root "$VANILLA_NEW" --out "$OUT/02_fresh_vanilla"
```

Đây là standalone ERM; số cũ đến từ trajectory online trong run duy trì SMA.
Không ghi đè kết quả cũ hay mặc định xem training mới là exact replay. Fresh audit
vẫn cần original selection làm reference và kiểm config/manifest; thiếu reference
thì phần audit này chưa thể chạy. `--resume` chỉ được hỗ trợ cho SMA, không cho ERM này.

## 03. Model Stabilization

Code: `shared/model_sma.py`, `evaluate_eoa`, `evaluate_erm ensemble`,
`evaluate_eoa_flip_tta`, `report_runs ablation`. Reuse checkpoints trước:

```bash
python -m scripts.SCRIPT_PROJECT.evaluate_eoa calibrated --selection "$SELECTION" \
  --split validation --out "$OUT/03_eoa_flip"
python -m scripts.SCRIPT_PROJECT.evaluate_eoa calibrated --selection "$SELECTION" \
  --no-tta --split validation --out "$OUT/03_eoa"
python -m scripts.SCRIPT_PROJECT.evaluate_erm ensemble --selection "$SELECTION" \
  --split validation --out "$OUT/03_online_ensemble"
python -m scripts.SCRIPT_PROJECT.report_runs ablation --artifacts "$ARTIFACTS" --out "$OUT/03_ablation"
python -m scripts.SCRIPT_PROJECT.audit_checkpoint_instability --run "$FULL" --out "$OUT/03_checkpoint20"
```

Hai lệnh calibrated dùng GPU, giữ +0.95 và đúng best-SMA selection; không phải
uncalibrated EoA. Ablation dùng bảng có sẵn, không inference trừ khi thêm
`--infer-validation`. Audit checkpoint chỉ đọc histories/checkpoints và historical
observations có sẵn; output `epoch_metrics.csv`, `top5.csv`, `summary.csv`,
`best_across_seeds.csv`, figures. Có thể thêm `--historical-epochs file1.csv file2.csv`
theo schema mô tả bởi `--help`; không lấy test để chọn epoch.

Audit này cố định **20 epochs**, không truyền run 15 epochs vào. Handoff ghi bộ
diagnostic 15 epochs tại
`../artifacts/eoa_checkpoint_selection_a3-eoa-20261122-103709-e87dffdb/diagnostics_DIAGNOSTIC_ONLY`.
Generator đầy đủ của bộ 15 epochs không có trong checkout; dùng artifacts gốc.
Handoff 20 epochs chỉ ghi 120 validation rows và 6 historical test pairs.
Top-5 range/Spearman thiếu dữ liệu phải để trống, không nội suy thành kết quả đủ 20 epochs.

Nếu cần tạo SMA runs mới, giữ đúng recipe và đổi duy nhất averaging so với block
ERM ở trên; dùng thư mục mới:

```bash
export SMA_NEW="$(mktemp -d "$OUTPUT_ROOT/sma-XXXXXXXX")"
for seed in 42 43 44; do
  run_id="$(basename "$SMA_NEW")-seed$seed"
  python -u -m scripts.SCRIPT_PROJECT.train_model --repo . --raw "$RAW" \
    --out "$SMA_NEW" --run-id "$run_id" --epochs 20 --batch-size 2 --workers 2 --seed "$seed" \
    --optimizer adamw --loss ce_dice --encoder-lr 3e-5 --decoder-lr 1e-4 --weight-decay 0.01 \
    --head a3 --sar-delta --sar-pre-variability --sampling event_sqrt \
    --selection pooled_miou --averaging sma 2>&1 | tee "$SMA_NEW/$run_id.log"
done
python - <<'PY'
import json, os
from pathlib import Path
selection = json.loads(Path(os.environ['SELECTION']).read_text())
Path(os.environ['SMA_NEW'], 'protocol.json').write_text(json.dumps(selection['protocol'], indent=2))
PY
python -m scripts.SCRIPT_PROJECT.evaluate_eoa validation --protocol "$SMA_NEW/protocol.json" \
  --runs "$SMA_NEW/$(basename "$SMA_NEW")-seed42" "$SMA_NEW/$(basename "$SMA_NEW")-seed43" \
         "$SMA_NEW/$(basename "$SMA_NEW")-seed44" --out "$SMA_NEW/comparison"
```

Protocol lấy từ selection 11ch đã có, không dùng nhầm JSON 7ch/15ep làm recipe
11ch/20ep. Kiểm tra source hash có thể từ chối protocol cũ sau refactor: giữ nguyên
guard; dùng checkout phù hợp hoặc chuẩn bị protocol mới được review. Không sửa
frozen config chỉ để lệnh chạy qua. `comparison/selection.json` khóa online/SMA
riêng; không tự gán +0.95 của run cũ cho model mới.

## 04. Decision Threshold Diagnosis

Flood margin là `z_flood - max(z_background, z_water)`. Global Bias và Event Oracle
khác nguồn nhãn; AP gom exact ties. Không đổi metric để làm đẹp report.

Với archived validation sweep của best-SMA, lệnh sau thực hiện **historical test
inference** để tạo PR/bias diagnostics; bỏ qua nếu artifacts đã có:

```bash
python -m scripts.SCRIPT_PROJECT.analyze_eoa \
  --validation-dir "$ARTIFACTS/a3-eoa-flip-tta-q8H1dB/results" --out "$OUT/04_flood_diagnostics"
```

Output gồm PR curves, bias curves, `test_paper_metrics.csv` và các bảng
`DIAGNOSTIC_ONLY`. Đây là analysis trên test đã xem nhiều lần, không phải final test
mới. Thống kê cross-split, events 411/445 và pure-label-shift dùng cached workflow
ở bước 07. `diagnose_event_gap` phân rã prevalence/conditional shift từ raw
và saved metrics; `analyze_sar_threshold_robustness` đọc threshold outputs.

```bash
python -m scripts.SCRIPT_PROJECT.diagnose_event_gap --raw "$RAW" \
  --artifacts "$ARTIFACTS" --ablation "$ABLATION" --out "$OUT/04_event_gap"
```

Lệnh event-gap dùng CPU đọc raster và kết quả cũ; không model inference. Output
gồm prevalence/conditional-shift decomposition, event-level features và figures.

## 05. OOF Cross-Fitting

27 train events, ba folds 18/9 event, seed 42/43/44, fixed SMA epoch 20, EoA+Flip.
`run_crossfit_ccla`/`run_crossfit_ccla_eoa` là **orchestrator dùng chung**: CLI đã
đổi tên, run identity lịch sử vẫn giữ nguyên. CCLA fit/report nằm trong SCRIPT_RESEARCH.
Runner lịch sử yêu cầu predictor/validation artifacts ngay cả khi downstream chỉ
dùng scalar OOF; không bỏ dependency này trong structural refactor.

Ưu tiên reuse `$OOF`: `frozen_config.json`, fold `split_manifest.json`, cache
`manifest.json`, logits/labels/masks/SAR, `fit/oof_patch_curves.npz`, `results/`.
Các reader xác minh hashes, patch order, coverage 4000 patch đúng một lần.

Để tái tạo, phải có audit directory gốc chứa cả ba file:
`proposed_train_crossfit_manifest.json`, `proposed_validation_scope.json`,
`full_train_epoch20_checkpoints.csv`. Generator của audit này **không có trong repo**;
thiếu chúng thì bước plan bị chặn. Không tự sinh split thay thế.

```bash
read -r -p 'Đường dẫn audit directory gốc: ' AUDIT
test -f "$AUDIT/proposed_train_crossfit_manifest.json"
test -f "$AUDIT/proposed_validation_scope.json"
test -f "$AUDIT/full_train_epoch20_checkpoints.csv"
export PILOT_NEW="$OUT/05_pilot"
export OOF_NEW="$OUT/05_eoa"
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
```

Seed 42 được reuse từ pilot, không train lần thứ hai. Các lệnh train/export cần
GPU; fit/statistics dùng CPU nhưng import đầy đủ dependencies. Existing-code hash
locks không cho resume plan cũ bằng source mới. Đọc [migration audit](../../docs/SCRIPTS_REFACTOR.md).

## 06. Decision Threshold Optimization

| Method | Nguồn chọn operating point | Pipeline |
|---|---|---|
| No Bias | Không fit, b=0 | EoA evaluator / cached comparisons |
| Global Bias | Validation pooled Flood IoU, historical +0.95 | Frozen calibration JSON |
| OOF Scalar F1 | Pooled OOF Flood F1, historical +1.50 | `audit_ccla_scalar_bias` |
| OOF Source Reference | OOF event-macro Flood IoU, historical +3.70 | OOF fit + `evaluate_oof_source_reference` |
| IW-IoU Margin / Margin+SAR | Source labels + target **unlabeled** features | `adapt_iw_iou`, shared OOF benchmark |
| Event Oracle | Target labels | Diagnostics only |

Các giá trị trên là locks lịch sử, không phải defaults cần ép cho run mới.
Lệnh CPU kiểm optimum trên OOF đã có, xuất `scalar_bias_lock.json`, metrics,
paired bootstrap và source hashes:

```bash
python -m scripts.SCRIPT_PROJECT.audit_ccla_scalar_bias --run "$OOF" --out "$OUT/06_oof_scalar"
```

Historical full-test IW-IoU dùng benchmark **fixed epoch 20** trong SCRIPT_RESEARCH
vì suite còn chứa CCLA/Graph Cut. Reuse `$HIST/results` cho report chính; không đổi
suite hay bỏ comparator khỏi lock. Để chạy lại standalone IW-IoU **six-validation-event**
experiment với best-SMA caches (protocol khác), cung cấp cache gốc:

```bash
read -r -p 'Mean-logit validation cache: ' CACHE
read -r -p 'SAR cache: ' SAR_CACHE
read -r -p 'Extra-feature cache: ' EXTRA_CACHE
read -r -p 'Historical oracle reference CSV: ' ORACLE_REFERENCE
python -m scripts.SCRIPT_PROJECT.adapt_iw_iou --cache "$CACHE" --sar-cache "$SAR_CACHE" \
  --extra-cache "$EXTRA_CACHE" --oracle-reference "$ORACLE_REFERENCE" --out "$OUT/06_iw_validation"
```

Đây là adaptation từ cache, không training backbone. Oracle được đọc để scoring
sau lock; không biến thành nguồn chọn bias triển khai. Không trộn bảng này với
fixed-epoch OOF/test results.

## 07. Evaluation and Analysis

Reuse saved confusion matrices, locks và predictions. Lệnh threshold cần raw
archive để đọc lại labels cho unlabeled historical test cache; không inference.

```bash
python -m scripts.SCRIPT_PROJECT.audit_historical_test --results "$HIST/results" --out "$OUT/07_historical_audit"
python -m scripts.SCRIPT_PROJECT.analyze_threshold_sensitivity \
  --oof-run "$OOF" --test-run "$HIST" --prior-audit "$OUT/07_historical_audit" --out "$OUT/07_threshold"
python -m scripts.SCRIPT_PROJECT.evaluate_oof_source_reference \
  --threshold-results "$OUT/07_threshold" --out "$OUT/07_source_reference"
python -m scripts.SCRIPT_PROJECT.analyze_sar_threshold_robustness \
  --threshold-results "$OUT/07_threshold" --out "$OUT/07_sar"
python -m scripts.SCRIPT_PROJECT.bootstrap_events --run "$FULL" --artifacts "$ARTIFACTS" \
  --ablation "$ABLATION" --out "$OUT/07_selected_checkpoint_bootstrap"
```

Outputs: `REPORT.md`, `summary.csv`, per-event CSV, paired-bootstrap intervals,
threshold confusion NPZ, PR/IoU–Bias figures và 411/445 case studies, provenance JSON.
Pooled metrics cộng confusion trước khi chia; macro/std/worst tính theo event;
population std `ddof=0`; bootstrap 10,000 paired whole-event draws, seed 42.
Giữ nguyên các conventions undefined-class của từng evaluator lịch sử; không
thay chúng bằng proposed GEOID metrics. AP yêu cầu continuous margins/ranks,
không thể suy từ confusion matrices tại một threshold.

Phân tích bổ sung, chỉ inference khi thiếu identity/in-sample caches:

```bash
python -m scripts.SCRIPT_PROJECT.analyze_model_threshold_robustness \
  --threshold-results "$OUT/07_threshold" --selection "$SELECTION" --out "$OUT/07_model"
python -m scripts.SCRIPT_PROJECT.ablate_bias_crossfitting cache-in-sample \
  --threshold-results "$OUT/07_threshold" --in-sample "$OUT/07_in_sample"
python -m scripts.SCRIPT_PROJECT.ablate_bias_crossfitting evaluate \
  --threshold-results "$OUT/07_threshold" --in-sample "$OUT/07_in_sample" --out "$OUT/07_crossfit_ablation"
```

Dùng existing in-sample directory để bỏ qua `cache-in-sample`. `--splits validation`
giới hạn model robustness ở validation; default cũng phân tích historical test.
Không diễn giải OOF-vs-in-sample là causal effect riêng của cross-fitting: 18/27
source-training events và domain coverage khác nhau.

## Traceability and remaining infrastructure

Mỗi bảng/figure phải đi cùng config/report JSON, input hashes, selection/bias lock,
checkpoint hashes và cache manifest. Giữ `environment.txt`, Git SHA và diff của
run mới. Không copy metrics từ handoff rồi coi như đã kiểm chứng trong checkout này.

`repository` gom hạ tầng GEOID với các lệnh con `check`, `report`, `download`,
`inspect`, `preflight`. `preflight` kiểm tra cấu hình bằng `--dry-run`; training
GEOID vẫn chưa được triển khai. Stub `evaluate.py` chỉ báo lỗi đã được xóa.
`report_runs runs` tổng hợp run directories; `report_runs ablation` tạo báo cáo
ablation. CI và notebooks đã dùng lệnh mới. Tất cả CLI có `--help`.

Thiếu historical artifacts, exact source snapshots, full 20-epoch test observations
và external audit manifests là giới hạn tái lập thật sự. Xem danh sách trạng thái
và kiểm tra đã chạy tại [audit](../../docs/SCRIPTS_REFACTOR.md).
