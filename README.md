# MELoRA trên GLUE và dữ liệu tiếng Việt

Đây là mã nguồn đồ án NLP so sánh LoRA và MELoRA trên GLUE và hai tập dữ liệu tiếng Việt. Các thí nghiệm dùng RoBERTa-base hoặc XLM-R base, huấn luyện adapter và classifier, sau đó đánh giá checkpoint đã chọn trên tập riêng.

MELoRA chia phần cập nhật trọng số thành nhiều block, mỗi block là một mini-LoRA. Trong README này, `R` là rank của LoRA, `k` là rank của mỗi mini-LoRA và `n` là số block. Giới hạn rank của MELoRA là `n × k`.

## Thí nghiệm

| Phần | Model | Dataset | Cấu hình |
| --- | --- | --- | --- |
| GLUE — theo hướng Table 2 và Table 4 | RoBERTa-base | SST-2, STS-B, CoLA | 12 cấu hình/task, seed 42 |
| GLUE — mở rộng Table 4 | XLM-R base | SST-2, STS-B, CoLA | 7 cấu hình/task, seed 42 |
| Tiếng Việt | XLM-R base | UIT-VSFC, Vietnamese Sentiment Analysis | 7 cấu hình/dataset, seed 42 |

Tổng cộng 57 run GLUE và 14 run tiếng Việt. Các cấu hình trùng giữa hai bảng GLUE được chạy một lần. Đây là thiết lập điều chỉnh của nhóm, không phải tái lập nguyên vẹn paper.

Nhóm đã đánh giá 14 run tiếng Việt trên official test. Toàn bộ luồng 57 run GLUE bên dưới chưa được kiểm chứng end-to-end.

## Cấu trúc chính

| Đường dẫn | Mục đích |
| --- | --- |
| `src/peft-0.5.0/` | Fork PEFT có hỗ trợ MELoRA. |
| `src/project_train.py`, `src/project_evaluate.py` | Train và đánh giá GLUE. |
| `extended_benmark/` | Đọc dữ liệu, train và đánh giá tiếng Việt. |
| `scripts/run_main.sh` | Chạy một cấu hình GLUE. |
| `scripts/run_extended.sh` | Chạy một cấu hình tiếng Việt. |
| `scripts/setup_glue.sh` | Cài các dependency và fork PEFT. |
| `tests/` | Kiểm tra adapter, dữ liệu, checkpoint và evaluator. |
| `outputs/` | Cache, checkpoint và kết quả local; không đưa lên Git. |

## Cài đặt môi trường

Khuyến nghị Python 3.10, GPU NVIDIA tương thích CUDA 12.4 và một môi trường Conda riêng. Trên Windows, dùng Git Bash. Lần đầu cần Internet để tải model và dataset.

Chạy trong Bash:

```bash
git clone https://github.com/BaryuH/MELoRA-CS221-Project.git
cd MELoRA-CS221-Project

conda create -n melora-repro python=3.10 pip -y
conda activate melora-repro
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
bash scripts/setup_glue.sh
```

Nếu đã clone repo, chỉ cần vào thư mục repo và tiếp tục. Chạy các lệnh bên dưới từ thư mục gốc, trong môi trường `melora-repro`.

Kiểm tra GPU và PEFT:

```bash
export CUDA_VISIBLE_DEVICES=0
python -c "import torch, peft; from peft import MELoraConfig; print('torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG CÓ'); print('PEFT:', peft.__file__)"
python -m pip check
```

Kiểm tra `available: True`, tên GPU và đường dẫn PEFT trong `src/peft-0.5.0/`. `CUDA_VISIBLE_DEVICES=0` chọn GPU số 0; đổi nếu cần. `setup_glue.sh` cài fork PEFT của repo, không phải PEFT từ PyPI.

Có thể xem phiên bản code và thư viện đang dùng:

```bash
git rev-parse HEAD
git status --short
python -m pip freeze
```

Run tiếng Việt trước đây dùng source commit `3ea4934a13bfdb5d9645a8495d0a190224f55ed2`. Chạy lại trên commit hoặc phần cứng khác có thể cho kết quả khác.

## Kiểm tra và chuẩn bị output

Tạo thư mục mới cho lần chạy và kiểm tra code:

```bash
mkdir -p outputs
export RUN_ROOT="outputs/reproduction-$(date +%Y%m%d-%H%M%S)"
mkdir "$RUN_ROOT"
printf 'RUN_ROOT=%s\n' "$RUN_ROOT"
git rev-parse HEAD > "$RUN_ROOT/project-commit.txt"
git status --short > "$RUN_ROOT/git-status.txt"
git diff > "$RUN_ROOT/project-diff.patch"
python -m pip freeze > "$RUN_ROOT/packages.txt"

python -m pytest -q
```

Ghi lại đường dẫn `RUN_ROOT` được in ra. Nếu mở Bash mới, kích hoạt lại môi trường, vào thư mục repo và đặt lại biến theo đường dẫn đã ghi, ví dụ `export RUN_ROOT=outputs/reproduction-20261208-120000`, rồi chọn lại `CUDA_VISIBLE_DEVICES`.

Không ghi đè output cũ. Các lệnh bên dưới chạy lần lượt: pilot, GLUE, tiếng Việt, chọn cấu hình trên dev và đánh giá cuối.

## Chạy pilot

Pilot chạy 8 optimizer steps trên từng backbone GLUE và từng dataset tiếng Việt. Đây là bước kiểm tra đường chạy, không dùng làm kết quả benchmark.

```bash
set -euo pipefail
DATA_REV=bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c
ROBERTA_REV=e2da8e2f811d1448a5b465c236feacd80ffbac7b
XLM_REV=e73636d4f797dec63c3081bb6ed5c7b0bb3f2089

for backbone in roberta xlm; do
  if [[ "$backbone" == roberta ]]; then
    model=FacebookAI/roberta-base; rev=$ROBERTA_REV
  else
    model=FacebookAI/xlm-roberta-base; rev=$XLM_REV
  fi
  bash scripts/run_main.sh --task sst2 --method melora --model "$model" \
    --model-revision "$rev" --dataset-revision "$DATA_REV" \
    --rank 8 --num-blocks 8 --seed 42 --max-steps 8 \
    --output-dir "$RUN_ROOT/pilot/glue-$backbone"
done

for dataset in vsfc review; do
  bash scripts/run_extended.sh --dataset "$dataset" --model xlm-roberta-base \
    --model-revision "$XLM_REV" --method melora --rank 8 --num-blocks 8 \
    --seed 42 --epochs 30 --max-steps 8 \
    --output-dir "$RUN_ROOT/pilot/vn-$dataset"
done
```

Kiểm tra `selection.json`, `best_adapter/` và `resolved_config.json` của từng pilot. Trong config, xem `runtime.training_seconds`, `peak_allocated_bytes` và `peak_reserved_bytes`. Kiểm tra dung lượng và quota GPU trước khi chạy main; pilot 8 bước không bảo đảm mọi cấu hình đều vừa VRAM hoặc dự đoán chính xác tổng thời gian.

Nếu OOM, có thể giảm `--batch-size` và tăng `--gradient-accumulation-steps` để giữ effective batch khi khả thi. Áp dụng cùng thay đổi cho các run so sánh và ghi lại cấu hình mới.

## Chạy GLUE

GLUE gồm SST-2, STS-B và CoLA. Runner chọn checkpoint trên internal-dev; official validation được giữ cho bước đánh giá cuối.

| Task | Epochs | Effective batch | Metric chọn checkpoint |
| --- | ---: | ---: | --- |
| SST-2 | 60 | 128 | Accuracy |
| STS-B | 40 | 128 | Pearson |
| CoLA | 80 | 64 | Matthews correlation |

Các run dùng seed `42`, split seed `2026`, `alpha=16`, dropout `0.05`, FP16 và max length `256`.

| Backbone | Cấu hình |
| --- | --- |
| RoBERTa-base | LoRA `R=8,16`; MELoRA `(k,n)=(1,2),(1,4),(1,8),(8,2),(8,4),(8,8),(4,2),(4,4),(2,4),(2,8)` |
| XLM-R base | LoRA `R=8,16`; MELoRA `(k,n)=(4,2),(2,4),(8,2),(4,4),(2,8)` |

Sau khi pilot đạt và kiểm tra tài nguyên, chạy 57 run GLUE:

```bash
set -euo pipefail
DATA_REV=bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c
ROBERTA_REV=e2da8e2f811d1448a5b465c236feacd80ffbac7b
XLM_REV=e73636d4f797dec63c3081bb6ed5c7b0bb3f2089

while read -r backbone method rank blocks; do
  if [[ "$backbone" == roberta ]]; then
    model=FacebookAI/roberta-base; rev=$ROBERTA_REV
  else
    model=FacebookAI/xlm-roberta-base; rev=$XLM_REV
  fi
  for task in sst2 stsb cola; do
    run="$RUN_ROOT/glue/$backbone-$task-$method-r$rank-n$blocks-s42"
    if [[ -f "$run/selection.json" ]]; then
      python -m src.project_artifacts --verify "$run"
      continue
    fi
    bash scripts/run_main.sh --task "$task" --method "$method" --model "$model" \
      --model-revision "$rev" --dataset-revision "$DATA_REV" \
      --rank "$rank" --num-blocks "$blocks" --lora-alpha 16 \
      --seed 42 --split-seed 2026 --precision fp16 --output-dir "$run"
    python -m src.project_artifacts --verify "$run"
  done
done <<'MATRIX'
roberta lora 8 1
roberta lora 16 1
roberta melora 1 2
roberta melora 1 4
roberta melora 1 8
roberta melora 8 2
roberta melora 8 4
roberta melora 8 8
roberta melora 4 2
roberta melora 4 4
roberta melora 2 4
roberta melora 2 8
xlm lora 8 1
xlm lora 16 1
xlm melora 4 2
xlm melora 2 4
xlm melora 8 2
xlm melora 4 4
xlm melora 2 8
MATRIX
```

Lệnh dừng khi gặp lỗi. Run đã hoàn thành được kiểm tra rồi bỏ qua; run dở không bị ghi đè. Nếu bị gián đoạn, có thể chạy lại chính lệnh của run đó với cùng tham số và thêm `--resume-from-checkpoint auto` nếu có checkpoint hợp lệ. Resume chưa được xác minh đầy đủ cho mọi trường hợp.

## Chạy thí nghiệm tiếng Việt

Hai dataset là [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) (`vsfc`) và [Vietnamese Sentiment Analysis](https://huggingface.co/datasets/anotherpolarbear/vietnamese-sentiment-analysis) (`review`). UIT-VSFC dùng validation gốc; review tạo dev từ train và loại các dòng train trùng test. Cả hai chọn checkpoint theo macro-F1 trên dev.

Mỗi dataset chạy LoRA `R=8` và MELoRA `(k,n)=(8,2),(8,4),(8,8),(4,2),(2,4),(1,8)`. Các run dùng XLM-R base, seed `42`, 30 epoch, batch `8 × 4`, max length `256` và FP16.

```bash
set -euo pipefail
XLM_REV=e73636d4f797dec63c3081bb6ed5c7b0bb3f2089

while read -r method rank blocks; do
  for dataset in vsfc review; do
    run="$RUN_ROOT/vietnamese/$dataset-$method-r$rank-n$blocks-s42"
    if [[ -f "$run/selection.json" ]]; then
      python -m src.project_artifacts --verify "$run"
      continue
    fi
    bash scripts/run_extended.sh --dataset "$dataset" --model xlm-roberta-base \
      --model-revision "$XLM_REV" --method "$method" --rank "$rank" \
      --num-blocks "$blocks" --lora-alpha 16 --seed 42 --split-seed 2026 \
      --epochs 30 --batch-size 8 --gradient-accumulation-steps 4 \
      --max-length 256 --precision fp16 --output-dir "$run"
    python -m src.project_artifacts --verify "$run"
  done
done <<'MATRIX'
lora 8 1
melora 8 2
melora 8 4
melora 8 8
melora 4 2
melora 2 4
melora 1 8
MATRIX
```

Với `alpha=16`, scaling là `16/R` cho LoRA và `16/k` cho MELoRA. Vì vậy các cấu hình cùng trần rank có scaling khác nhau.

## Chọn cấu hình GLUE

Trước khi đánh giá final, chọn `n` cho bảng theo hướng Table 2 bằng điểm internal-dev. Đoạn sau kiểm tra đủ 57 run GLUE và 14 run tiếng Việt, sau đó chọn `n` có điểm dev cao nhất cho mỗi task và `k`; nếu hòa chọn `n` nhỏ hơn.

```bash
python - <<'PY'
import json, os
from pathlib import Path
from src.project_artifacts import verify_selection

root = Path(os.environ["RUN_ROOT"])
glue = sorted((root / "glue").glob("*/selection.json"))
vn = sorted((root / "vietnamese").glob("*/selection.json"))
if len(glue) != 57 or len(vn) != 14:
    raise SystemExit(f"Chưa đủ run: GLUE {len(glue)}/57, tiếng Việt {len(vn)}/14")
for path in glue + vn:
    verify_selection(path.parent)

chosen = []
for task in ("sst2", "stsb", "cola"):
    for k in (1, 8):
        candidates = []
        for n in (2, 4, 8):
            run = root / "glue" / f"roberta-{task}-melora-r{k}-n{n}-s42"
            _, selection = verify_selection(run)
            candidates.append((selection["best_metric"], -n, run))
        score, neg_n, run = max(candidates, key=lambda item: (item[0], item[1]))
        chosen.append({"task": task, "k": k, "n": -neg_n,
                       "dev_score": score, "run": str(run)})
path = root / "glue-table2-dev-selection.json"
with path.open("x", encoding="utf-8") as f:
    json.dump(chosen, f, ensure_ascii=False, indent=2)
    f.write("\n")
print("Đã xác thực 71 selection và khóa lựa chọn dev:", path)
print(json.dumps(chosen, ensure_ascii=False, indent=2))
PY
```

Giữ file `glue-table2-dev-selection.json` cùng output. Nếu file đã được tạo thành công, không tạo lại sau khi xem final.

## Đánh giá

Sau khi đã chọn cấu hình trên dev, chạy evaluator cho các run. GLUE dùng official validation; tiếng Việt dùng official test. Không dùng điểm cuối để chọn lại rank, checkpoint hoặc seed.

```bash
set -euo pipefail
test -f "$RUN_ROOT/glue-table2-dev-selection.json"

for run in "$RUN_ROOT"/glue/*; do
  python -m src.project_artifacts --verify "$run"
  if [[ ! -f "$run/final_eval/metrics.json" ]]; then
    python -m src.project_evaluate --run-dir "$run"
  fi
done

for run in "$RUN_ROOT"/vietnamese/*; do
  python -m src.project_artifacts --verify "$run"
  if [[ ! -f "$run/test_eval/metrics.json" ]]; then
    python -m extended_benmark.evaluate --run-dir "$run"
  fi
done
```

Lệnh trên bỏ qua các kết quả đánh giá đã hoàn thành. Kết quả GLUE nằm trong `final_eval/`, kết quả tiếng Việt nằm trong `test_eval/`.

## Tổng hợp kết quả

Tạo CSV chứa cấu hình và metrics của từng run:

```bash
python - <<'PY'
import csv, json, os
from pathlib import Path
from src.project_artifacts import verify_selection

root = Path(os.environ["RUN_ROOT"])
rows = []
for family, folder, evaluation, expected in (
    ("glue", "glue", "final_eval", 57),
    ("vietnamese", "vietnamese", "test_eval", 14),
):
    runs = sorted((root / folder).glob("*/selection.json"))
    if len(runs) != expected:
        raise SystemExit(f"{family}: có {len(runs)}, cần {expected} run")
    for selection_path in runs:
        run = selection_path.parent
        config, selection = verify_selection(run)
        metrics = json.loads((run / evaluation / "metrics.json").read_text(encoding="utf-8"))
        if metrics["selection_sha256"] != selection["selection_sha256"]:
            raise SystemExit(f"Metrics không khớp selection: {run}")
        rows.append({
            "family": family, "run": str(run), "model": config.get("model_id", config["model"]),
            "dataset": config.get("dataset", config.get("task")), "method": config["method"],
            "rank": config["rank"], "blocks": config["num_blocks"],
            "seed": config["seed"], "dev_metric": selection["metric"],
            "dev_score": selection["best_metric"],
            "final_metrics_json": json.dumps(metrics, ensure_ascii=False),
        })
path = root / "all-results.csv"
with path.open("x", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Đã ghi {len(rows)} run vào {path}")
PY
```

Trong `all-results.csv`, accuracy nằm trên thang 0–1; nhân 100 khi báo phần trăm. STS-B dùng Pearson/Spearman, CoLA dùng Matthews; hai metric này không phải accuracy. File `glue-table2-dev-selection.json` ghi cấu hình đã chọn cho bảng theo hướng Table 2.

## Output

Mỗi run có các file chính:

| File/thư mục | Nội dung |
| --- | --- |
| `resolved_config.json` | Model, dataset, hyperparameter, seed, tham số trainable và thông tin runtime. |
| `selection.json` | Checkpoint và điểm trên dev; kèm hash để kiểm tra. |
| `best_adapter/` | Adapter và classifier đã chọn. |
| `history.jsonl`, `checkpoints/` | Log training và checkpoint. |
| `final_eval/` hoặc `test_eval/` | Metrics và predictions của tập đánh giá cuối. |
| `all-results.csv` | Bảng tổng hợp từng run, nằm trong `RUN_ROOT`. |

`n × k` là trần rank, không phải rank thực đã đo. Khi báo kết quả, giữ dataset/split, seed, cấu hình, scaling và giới hạn của một seed. Best accuracy quan sát trên test không phải quy tắc chọn model.

## Tùy chỉnh

Các tùy chọn được truyền vào `scripts/run_main.sh` hoặc `scripts/run_extended.sh`:

| Tham số | Ý nghĩa |
| --- | --- |
| `--task` / `--dataset` | Task GLUE hoặc dataset tiếng Việt. |
| `--method` | `lora` hoặc `melora`. |
| `--rank` | Rank LoRA `R` hoặc rank mỗi mini-LoRA `k`. |
| `--num-blocks` | Số block `n`; LoRA dùng `1`. |
| `--epochs`, `--max-steps` | Số epoch hoặc giới hạn optimizer steps; `--max-steps` ghi đè epoch. |
| `--batch-size`, `--gradient-accumulation-steps` | Micro-batch và số bước tích lũy gradient. |
| `--output-dir` | Thư mục mới dành riêng cho run. |

Xem đầy đủ tùy chọn bằng `python -m src.project_train --help` hoặc `python -m extended_benmark.train --help`.

## Lỗi thường gặp

| Tình huống | Cách xử lý |
| --- | --- |
| Không thấy GPU hoặc lỗi FP16 | Kiểm tra driver, wheel PyTorch, môi trường Conda và `CUDA_VISIBLE_DEVICES`; không chạy main trên CPU. |
| HTTP 429 hoặc không tải được model/dataset | Kiểm tra mạng, giới hạn dịch vụ và cache; giữ run lỗi, thử lại trong run ID mới khi nguồn sẵn sàng. Không bỏ kiểm tra revision/hash. |
| Đã tồn tại output directory | Không xóa hay ghi đè run cũ. Với run đã seal, đoạn lặp xác thực rồi bỏ qua; với run dở, xem hướng dẫn resume ở mục Chạy GLUE hoặc tạo lần thử mới. |
| Hash/manifest không khớp | Dừng đánh giá, kiểm tra source, dữ liệu, split và artifacts; không tự sửa hash hoặc selection. |
| OOM | Làm theo ghi chú sau pilot; đo lại và công bố thay đổi batch/precision thay vì gộp âm thầm với kết quả cũ. |

Hai script `scripts/run_glue_suite.sh` và `scripts/run_extended_suite.sh` dùng profile cũ với ma trận và seed khác; không thay thế hai block chạy main ở trên.

## Nguồn

- [Paper MELoRA — ACL Anthology](https://aclanthology.org/2024.acl-long.168/) và [PDF](https://aclanthology.org/2024.acl-long.168.pdf).
- [Repository tác giả](https://github.com/ChasonShi/MELoRA), source tham chiếu commit `7915f57c386873938fd72960911c6371497a7709`; xem `LICENSE-MELORA`.
- [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) và [Vietnamese Sentiment Analysis](https://huggingface.co/datasets/anotherpolarbear/vietnamese-sentiment-analysis).
- [EXPERIMENTS.md](EXPERIMENTS.md) chứa mô tả bảng tham chiếu; kết quả, config và predictions của một lượt chạy nằm trong `RUN_ROOT`.

Đây là repository đồ án độc lập; khi tái sử dụng code upstream, giữ nguồn và license tương ứng.

## Citation

```bibtex
@inproceedings{ren-etal-2024-melora,
    title = "{MEL}o{RA}: Mini-Ensemble Low-Rank Adapters for Parameter-Efficient Fine-Tuning",
    author = "Ren, Pengjie and Shi, Chengshun and Wu, Shiguang and Zhang, Mengqi and Ren, Zhaochun and de Rijke, Maarten and Chen, Zhumin and Pei, Jiahuan",
    editor = "Ku, Lun-Wei and Martins, Andre and Srikumar, Vivek",
    booktitle = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = aug,
    year = "2024",
    address = "Bangkok, Thailand",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.acl-long.168/",
    doi = "10.18653/v1/2024.acl-long.168",
    pages = "3052--3064",
    abstract = "Parameter-efficient fine-tuning (PEFT) is a popular method for tailoring pre-trained large language models (LLMs), especially as the models' scale and the diversity of tasks increase. Low-rank adaptation (LoRA) is based on the idea that the adaptation process is intrinsically low-dimensional, i.e., significant model changes can be represented with relatively few parameters. However, decreasing the rank encounters challenges with generalization errors for specific tasks when compared to full-parameter fine-tuning. We present MELoRA, a mini-ensemble low-rank adapters that uses fewer trainable parameters while maintaining a higher rank, thereby offering improved performance potential.The core idea is to freeze original pretrained weights and train a group of mini LoRAs with only a small number of parameters. This can capture a significant degree of diversity among mini LoRAs, thus promoting better generalization ability. We conduct a theoretical analysis and empirical studies on various NLP tasks. Our experimental results show that, compared to LoRA, MELoRA achieves better performance with 8 times fewer trainable parameters on natural language understanding tasks and 36 times fewer trainable parameters on instruction following tasks, which demonstrates the effectiveness of MELoRA."
}
```
