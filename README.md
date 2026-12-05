# MELoRA Reproduction và mở rộng trên tiếng Việt

Đồ án cuối kỳ NLP của cô Quý tìm hiểu và so sánh **LoRA** với **MELoRA** theo hai phần:

| Phần      | Backbone                                  | Dataset                                                      | Thiết lập so sánh                             |
| --------- | ----------------------------------------- | ------------------------------------------------------------ | --------------------------------------------- |
| Reproduce | RoBERTa-base                              | SST-2, MRPC, STS-B, CoLA                                     | LoRA và MELoRA trên từng task                 |
| Mở rộng   | PhoBERT base, PhoBERT base v2, XLM-R base | UIT-VSFC và `anotherpolarbear/vietnamese-sentiment-analysis` | LoRA và MELoRA trên từng cặp backbone–dataset |

Trong từng cặp so sánh, giữ nhất quán dữ liệu, split, tokenizer, seed và ngân sách huấn luyện. Training chọn checkpoint bằng tập development; đánh giá final là bước riêng sau khi khóa cấu hình.

**Cập nhật 02/12/2026 — ưu tiên chạy nhanh:** dùng `bash scripts/run_glue_suite.sh quick`. Bản này giữ nguồn train/split, chỉ chạy seed42 và giới hạn optimizer steps, không chạy đủ epoch paper. `main` hiện là5epochs/3seeds (24run), vẫn dài hơn quick và không phải lệnh ưu tiên cho hạn gấp.

**Thứ tự:** hoàn thành và xem bảng kết quả bốn task GLUE trước, sau đó mới chạy hai dataset tiếng Việt. Đây là adapted reproduction: tách internal-dev10% theo nhóm văn bản, dùng3seeds, MELoRA n2 cố định và head LR bằng0,5 lần adapter LR. Không gọi là exact reproduction hay gán best-n của paper cho cấu hình n2.

## Method Overview

LoRA đóng băng trọng số pretrained $W$ và học cập nhật hạng thấp $\Delta W = BA$. MELoRA chia các chiều đặc trưng thành nhiều block và học một mini-LoRA trên mỗi block; các cập nhật tạo thành ma trận block diagonal, không phải trung bình dự đoán của nhiều model. Xem [Figure 1–2 trong paper](https://aclanthology.org/2024.acl-long.168.pdf) để đối chiếu.

Trong cấu hình so sánh ban đầu, LoRA có rank `R=8`; MELoRA có `n=2` block, mỗi block rank `k=8`. Hai cấu hình có cùng số tham số adapter, nhưng giới hạn rank của MELoRA là `n × k = 16`, không đảm bảo rank thực tế bằng 16. Cả hai gắn adapter vào `query` và `value` của RoBERTa.

## Cấu trúc chính

| Đường dẫn                              | Mục đích                                                                                         |
| -------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `src/peft-0.5.0/`                      | Fork PEFT của tác giả có MELoRA; cài editable khi setup                                          |
| `src/project_data.py`                  | Đọc GLUE, chia fit/internal-dev theo nhóm văn bản, tạo manifest và tính metric                   |
| `src/project_train.py`                 | Runner chung cho LoRA/MELoRA; chọn checkpoint theo internal-dev                                  |
| `src/project_evaluate.py`              | Đánh giá checkpoint đã chọn trên official validation, tách khỏi training                         |
| `src/project_artifacts.py`             | Khóa hash config/adapter/selection, kiểm tra trước khi truy cập dữ liệu đánh giá cuối            |
| `src/run_glue_lora.py`                 | Runner dựa trên source tác giả, được dùng bởi launcher smoke                                     |
| `extended_benmark/`                    | Chuẩn bị dữ liệu, huấn luyện và đánh giá cuối cho các thí nghiệm tiếng Việt                      |
| `scripts/setup_glue.sh`                | Cài dependencies và fork PEFT vào môi trường hiện tại                                            |
| `scripts/run_main.sh`                  | Chạy một task và một phương pháp với runner của dự án                                            |
| `scripts/run_glue_suite.sh`            | Chạy tuần tự 8 pilot hoặc 24 main run theo protocol GLUE đã chốt (tự động skip run đã seal)      |
| `scripts/run_extended.sh`              | Chạy một cặp backbone–dataset tiếng Việt và một phương pháp                                      |
| `scripts/run_extended_suite.sh`        | Chạy tuần tự 12 pilot hoặc 36 main run cho toàn bộ ma trận tiếng Việt (tự động skip run đã seal) |
| `scripts/run_glue.sh`                  | Smoke test runner gốc, không dùng làm kết quả main                                               |
| `scripts/requirements-glue.txt`        | Các dependency trực tiếp được pin cho pipeline                                                   |
| `environments.txt`                     | Snapshot package từ môi trường Windows CUDA 12.4 đã thử                                          |
| `tests/`                               | Kiểm tra adapter, checkpoint, dữ liệu và evaluation                                              |
| `notebooks/kaggle_t4_probe.ipynb`      | Kiểm tra phần cứng và phép toán CUDA trên Kaggle T4                                              |
| `scripts/kaggle_t4_pilot.py`           | Pilot Kaggle một T4, Python 3.10/cu124, hai method và internal-dev                               |
| `scripts/kaggle_pilot_launcher.py`     | Điều phối pilot với khóa OS và trạng thái bền vững; không tự gửi lại submit bất định             |
| `scripts/kaggle_extended_benchmark.py` | Payload Kaggle T4 cho pilot tiếng Việt và các run 5 epoch theo backbone                          |
| `scripts/kaggle_extended_launcher.py`  | Nộp/theo dõi từng job tiếng Việt, giữ state và khóa chống nộp trùng                              |
| `outputs/`                             | Manifest, checkpoint và kết quả cục bộ; không đưa vào Git                                        |

## USAGE — Hướng dẫn chạy

### 1. Cài đặt môi trường

GPU mục tiêu là **Kaggle T4** hoặc **RTX 4090 24 GB** với stack CUDA 12.4. Hai môi trường này cần được kiểm tra riêng trước main; các smoke đã thực hiện trên RTX 4060 local không chứng minh tốc độ hay khả năng chạy trên GPU mục tiêu.

Chạy từ thư mục gốc repository; cần Bash và Python 3.10. Ví dụ dưới dùng wheel PyTorch CUDA 12.4, đã smoke trên Windows với RTX 4060. PyTorch 2.4.1 khác với 2.0.1 trong hướng dẫn gốc của tác giả; chọn wheel phù hợp driver và hệ điều hành.

```bash
conda create -n MELoRA python=3.10
conda activate MELoRA
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
bash scripts/setup_glue.sh
```

`setup_glue.sh` cài `scripts/requirements-glue.txt`, cài editable `src/peft-0.5.0/` và chạy `pip check`. Nó cũng chấp nhận PyTorch 2.0.1 cho stack lịch sử. `environments.txt` ghi lại môi trường Windows CUDA đã quan sát; chưa kiểm tra dựng mới hoàn toàn chỉ từ file này, và không mặc định tương thích Kaggle/Linux.

Lần đầu tải model và GLUE từ Hugging Face cần kết nối internet. Dịch vụ có thể trả HTTP 429 khi giới hạn lượt truy cập. Nếu dùng GPU, kiểm tra PyTorch thấy đúng thiết bị:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Nếu môi trường cấp nhiều GPU, chọn một GPU cho từng run bằng `export CUDA_VISIBLE_DEVICES=0` trước khi chạy các lệnh bên dưới. Chạy pilot trên đúng GPU mục tiêu để đo VRAM và thời gian; giữ cùng GPU, precision và effective batch giữa LoRA và MELoRA khi so sánh.

Pilot Kaggle cần CLI và credential cục bộ đã cấu hình, internet trên Kaggle và quota GPU. Từ Windows, chạy `.tools/MELoRA/python.exe scripts/kaggle_pilot_launcher.py`: lần đầu tạo một kernel private và gửi pilot, các lần sau chỉ kiểm tra hoặc thu output. Trạng thái và khóa nằm trong `.tools/kaggle-benchmark/`. Nếu phase là `SUBMITTING` sau lỗi, không xóa state hay gửi lại: kiểm tra kernel ID trước; nếu vẫn không xác định được, dừng xử lý. `COLLECTED` chỉ có nghĩa là tải output thành công, không khẳng định pilot đạt; cần kiểm tra `pilot/status.json`, logs và checkpoints. Mỗi job vẫn phải chờ cấp GPU riêng. Pilot này chưa được kiểm chứng trên Kaggle.

Nếu kernel báo lỗi, launcher lưu log một lần vào thư mục state và ghi `FAILED_LOG_CAPTURED`. `FAILED_COLLECTING_LOG` hoặc `FAILED_LOG_UNAVAILABLE` cần kiểm tra thủ công; launcher không tự thử lại hay gửi job thay thế.

### 2. Kiểm tra trước khi training

```bash
python -m pytest -q
```

Các kiểm tra bao gồm forward/gradient block-diagonal, trường hợp một block tương đương LoRA, cập nhật classifier, lưu/nạp checkpoint và split/metric. Giữ smoke và pilot giới hạn trước khi chạy GPU dài.

`pytest.ini` chỉ thu test của project và chọn đúng fork PEFT. Kiểm tra bổ sung bao gồm loại overlap, chặn NaN/Inf và từ chối weights/config/selection đã thay đổi. Các phép đo GPU vẫn cần chạy trên phần cứng mục tiêu.

### 3. Chạy thử LoRA và MELoRA

Mỗi lệnh dưới đây chạy **một optimization step** trên MRPC và internal-dev, với hai thư mục output khác nhau. Đây là smoke test, không phải điểm benchmark. Thay tên thư mục nếu đã tồn tại: runner từ chối ghi đè.

```bash
bash scripts/run_main.sh --task mrpc --method lora \
  --output-dir outputs/runs/mrpc-lora-smoke \
  --model-revision e2da8e2f811d1448a5b465c236feacd80ffbac7b \
  --dataset-revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c \
  --seed 42 --max-steps 1 --batch-size 8 \
  --gradient-accumulation-steps 1 --max-length 32

bash scripts/run_main.sh --task mrpc --method melora \
  --output-dir outputs/runs/mrpc-melora-smoke \
  --model-revision e2da8e2f811d1448a5b465c236feacd80ffbac7b \
  --dataset-revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c \
  --seed 42 --max-steps 1 --batch-size 8 \
  --gradient-accumulation-steps 1 --max-length 32
```

Training seed mặc định là `42`; split seed mặc định là `2026` và không đổi theo training seed. Cố định seed hỗ trợ tái lập nhưng không đảm bảo kết quả GPU bit-identical trên mọi môi trường. Runner không yêu cầu W&B.

### 4. Chọn task và tùy chỉnh

| `--task` | Bài toán                               | Metric chọn checkpoint trên internal-dev |
| -------- | -------------------------------------- | ---------------------------------------- |
| `sst2`   | Phân loại cảm xúc                      | Accuracy                                 |
| `mrpc`   | Nhận diện cặp câu diễn đạt tương đương | Accuracy; báo thêm F1                    |
| `stsb`   | Hồi quy độ tương đồng ngữ nghĩa        | Pearson; báo thêm Spearman               |
| `cola`   | Phân loại tính chấp nhận ngữ pháp      | Matthews correlation                     |

Đổi `--task` và `--method {lora,melora}` trong lệnh trên; giữ cùng model/data revisions, seed, split và ngân sách giữa hai phương pháp khi so sánh. Các tùy chọn `--epochs`, `--batch-size`, `--gradient-accumulation-steps`, `--max-length` và `--learning-rate` được liệt kê đầy đủ qua `python -m src.project_train --help`. `--max-steps` ghi đè số epoch; bỏ cờ này chỉ sau khi đã chọn ngân sách từ pilot.

`scripts/run_glue.sh` là đường kiểm tra riêng của runner gốc; nó không tạo internal-dev và không áp dụng protocol main. Các script PhoBERT cũ trong ví dụ upstream không thuộc pipeline hiện tại.

### 4a. Bản chạy nhanh cho hạn gấp

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/run_glue_suite.sh quick
```

| Task  | Max optimizer steps / phương pháp | Số seeds |
| ----- | --------------------------------: | -------: |
| SST-2 |                             1.000 |        1 |
| MRPC  |                               100 |        1 |
| STS-B |                               150 |        1 |
| CoLA  |                               300 |        1 |

Tổng8run,3.100optimizer steps cho cả LoRA/MELoRA. Bản main hiện tại5epochs/3seeds có khoảng19.700steps; bản đủ epoch paper trước đây khoảng242.000steps. `--max-steps` ghi đè horizon epochs; LR, nguồn data/split, rank/mini-rank, scaling và chọn checkpoint trên internal-dev giữ nguyên. Không chọn một subset cố định, nhưng cap có thể dừng trước khi model gặp hết mọi mẫu, nhất là variant T4. Local/4090 quick giữ effective batch128/128/128/64 và length256. Cùng task, hai phương pháp luôn cùng budget. Đây là ngân sách ban đầu để tiết kiệm chi phí, chưa có bằng chứng hội tụ hoặc đủ chất lượng trên mọi task. Số bước ít hơn không phải dự đoán speedup tương ứng.

Kết quả ở `outputs/glue/quick/`; chỉ đánh giá official validation sau khi hoàn tất cả8run và khóa checkpoint. Ghi **step-limited adapted reproduction, seed42**, không gọi là đủ epoch paper hoặc mean±SD. Đọc `global_step` và `actual_epochs` trong `resolved_config.json` để báo thời lượng training thực. Với thời gian còn lại có thể mở rộng budget trước final evaluation, nhưng không chọn budget theo điểm final.

`scripts/kaggle_glue_benchmark.py` cũng dùng các caps trên sau pilot4steps. Nó giữ variant T4 đang có: microbatch4, accumulation8, effective batch32, length128, FP16. Vì khác effective batch/length với local quick, không gộp hai variant vào cùng một bảng mà không công bố thiết lập. Các script Kaggle pin source1beecda có các kiểm tra leakage/provenance mới. Launcher pilot riêng vẫn chỉ chạy pilot, không tự chuyển sang quick benchmark. Không có job Kaggle nào được tự submit khi cập nhật source.

Job đã submit/đang chạy vẫn dùng script và budget lúc submit. Pull code không rút ngắn job đó; không xóa state của launcher để gửi lại cùng ID. Muốn dùng quick phải chạy một job/output mới sau khi xử lý job cũ theo quy trình hiện có.

### 4b. Bản main đủ epoch theo paper và pilot trên GPU

| Task  | Epochs mặc định (= paper Table 7) | Paper Table 7 | LR adapter | Effective batch | Max length |
| ----- | --------------------------------: | ------------: | ---------: | --------------: | ---------: |
| SST-2 |                                60 |            60 |       5e-4 |             128 |        256 |
| MRPC  |                                30 |            30 |       4e-4 |             128 |        256 |
| STS-B |                                40 |            40 |       4e-4 |             128 |        256 |
| CoLA  |                                80 |            80 |       4e-4 |              64 |        256 |

Main dùng ngân sách **epoch đầy đủ theo paper** 60/30/40/80 (SST-2/MRPC/STS-B/CoLA; vẫn có thể truyền `--epochs` để rút ngắn), FP16, microbatch 8, accumulation 16 (hoặc 8 cho CoLA) và seeds 42/43/44. LoRA `R=8` và MELoRA `n=2, k=8`, cùng `alpha=16`, `query/value`, cùng adapter count (`294.912`); hỗ trợ tuỳ chỉnh `--rank`, `--num-blocks`, `--lora-alpha`, `--max-train-samples` và `--resume-from-checkpoint auto`. Chọn checkpoint theo internal-dev metric từng task. Runner giữ tối đa 2 checkpoint (`best` + `last`) và tự chia sẻ cache dữ liệu qua `MELORA_DATA_CACHE`. `--precision fp32` phục vụ CPU smoke hoặc một protocol FP32 công bố riêng.

Chạy8pilot100steps trên đúng GPU, xem `resolved_config.json` từng run để đọc `runtime.training_seconds`, peak allocated/reserved bytes và throughput trong training metrics:

```bash
export CUDA_VISIBLE_DEVICES=0
# Đặt cache trên SSD còn trống nếu chạy máy4090; tránh ổ / gần đầy.
export HF_HOME=/mnt/F/melora-work/huggingface
bash scripts/run_glue_suite.sh pilot
```

Chưa có timing RTX4090 nên không cam kết đủ24run trong1–2ngày. Chỉ dùng lệnh sau nếu có ngân sách cho24run5epochs; với hạn gấp dùng `quick` ở trên:

```bash
bash scripts/run_glue_suite.sh main
```

Ba phase dùng đường dẫn khác nhau dưới `outputs/glue/{pilot,quick,main}/`. Launcher giữ cơ chế skip selection hợp lệ và `RESUME_INCOMPLETE=1` của repo mới. Không đổi cap/config trong cùng thư mục run; dùng OUTPUT_ROOT mới nếu thay protocol. Có thể đặt `OUTPUT_ROOT` để đổi root. Script không tự chấm official validation và không tự chạy tiếng Việt. Hoàn thành đủ8run quick hoặc24run main trước khi đánh giá cuối; không dùng pilot làm kết quả benchmark. Không có budget gate tự động: phải xem và quyết định từ pilot trước lệnh main.

GLUE loại train trùng official validation theo Unicode NFC/khoảng trắng trước khi chia internal-dev10%; cặp câu đảo thứ tự được xem là cùng nhóm khi audit. Văn bản model và official validation giữ nguyên. Manifest ghi train/dev/final IDs, group hashes và dòng bị loại. Split theo nhóm nên tỷ lệ dev xấp xỉ10%, không nhất thiết đúng tuyệt đối hoặc phân tầng nhãn. Chưa tự loại duplicate nội bộ/conflicting labels; các bản ghi cùng input ở cùng một phía để tránh leakage. Counts thực dùng lấy từ manifest, không dùng số của phiên bản pipeline cũ.

### 5. Mở rộng tiếng Việt

Ví dụ kiểm tra ngắn UIT-VSFC với PhoBERT-base và MELoRA; thay `--method lora` để chạy đối chứng trong thư mục khác:

```bash
bash scripts/run_extended.sh --dataset vsfc --model phobert-base --method melora \
  --model-revision 01daacda68afe13d83023d16ec647239e344a1e6 \
  --output-dir outputs/runs/vsfc-phobert-melora-smoke \
  --seed 42 --epochs 0.05 --batch-size 4 --gradient-accumulation-steps 8
```

Chọn `--dataset vsfc` hoặc `review`, và model trong bảng:

| `--model`          | Backbone                      | `--model-revision`                         |
| ------------------ | ----------------------------- | ------------------------------------------ |
| `phobert-base`     | `vinai/phobert-base`          | `01daacda68afe13d83023d16ec647239e344a1e6` |
| `phobert-base-v2`  | `vinai/phobert-base-v2`       | `86cd7fd4c148980922ac11a2cf5e257f2ba639e1` |
| `xlm-roberta-base` | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |

UIT-VSFC dùng split train/validation/test gốc. Dataset `review` dùng nhãn 1–5 ánh xạ sang 0–4 và chia 10% train theo nhóm văn bản, phân tầng xấp xỉ; các bản ghi train trùng test sau chuẩn hóa Unicode NFC và khoảng trắng được loại trước khi chia. Manifest lưu hash, sample ID, mapping và bản ghi bị loại; việc kiểm tra trùng có xem đầu vào test nhưng không dùng nhãn test để chọn model.

PhoBERT dùng `pyvi==0.1.1` để tách từ; đây là lựa chọn khác VnCoreNLP trong hướng dẫn PhoBERT và cần ghi khi báo cáo. XLM-R dùng văn bản gốc. Hai phương pháp trong một cặp phải dùng cùng preprocessing. Chọn checkpoint bằng macro-F1 trên dev, báo thêm accuracy. Sau khi khóa cấu hình và checkpoint mới đánh giá test:

```bash
python -m extended_benmark.evaluate --run-dir outputs/runs/RUN_ID
```

Evaluator lưu `test_eval/metrics.json` và `test_eval/predictions.jsonl`; không dùng test để điều chỉnh hyperparameter.

Stage 2 dùng mặc định `5` epochs (D023), `max_length=256` (D024 — đưa truncation về `0%` trên cả PhoBERT v1/v2 và XLM-R, đồng thời nằm trong giới hạn 256 token của PhoBERT) và `--precision {fp16,fp32}` mặc định FP16. Có thể chạy toàn bộ ma trận tiếng Việt (12 pilot hoặc 36 main run, tự động bỏ qua run đã hoàn tất) bằng `bash scripts/run_extended_suite.sh {pilot|main}`. Không chạy stage 2 trước khi hoàn thành/xem stage 1.

Kaggle extended dùng pilot 12 cặp dataset–backbone–phương pháp trước main; mỗi cặp pilot chạy 8 bước với seed 42. Sau khi thu và kiểm tra pilot cùng quota, main chia theo backbone, mỗi job gồm 12 run tuần tự (2 dataset × 2 phương pháp × 3 seed). Job chỉ chọn checkpoint bằng dev, chưa chạy đánh giá test. State/khóa của launcher nằm trong `.tools/kaggle-extended-benchmark/`; không xóa state hay nộp lại khi submit chưa xác định.

### 6. Output và đánh giá cuối GLUE

Runner lưu trong `--output-dir`: `resolved_config.json`, `sample_manifest.json`, `checkpoints/`, `selection.json` và `best_adapter/` gồm adapter và classifier đã chọn. Đường dẫn run là duy nhất; không ghi đè run cũ.

Chỉ sau khi khóa protocol và checkpoint, đánh giá **official validation** bằng lệnh sau; không dùng tập này để chọn hyperparameter:

```bash
python -m src.project_evaluate --run-dir outputs/runs/RUN_ID
```

Kết quả nằm trong `final_eval/metrics.json` và `final_eval/predictions.jsonl`; evaluator không ghi đè thư mục `final_eval` đã tồn tại. Cả hai evaluator dùng thư mục tạm trong run rồi chỉ công bố thư mục kết quả khi hoàn tất. Nếu download, prediction hoặc kiểm tra logits lỗi, dữ liệu tạm được dọn để có thể thử lại; kết quả đã hoàn tất được giữ nguyên. Official validation không phải hidden test. Đường evaluation này đã được kiểm tra bằng fixture, chưa chạy trên validation thật.

`selection.json` bây giờ khóa nội dung resolved config, tất cả file trong `best_adapter` và thông tin metric/global step. Trước khi tải/tokenize final/test, cả hai evaluator kiểm tra hash, phương pháp LoRA/MELoRA và backbone. Điểm final lưu `selection_sha256` để truy vết. Nếu copy nhầm adapter, sửa config/selection hoặc thêm weights khác thì evaluation dừng. Run cũ thiếu provenance mới bị từ chối: chạy lại training theo protocol mới, không tự tạo selection để hợp thức hóa artifact chưa xác minh. Hash phát hiện thay đổi ngoài ý muốn, không phải chữ ký chống sửa có chủ đích. Sau seal không chỉnh config hoặc weights.

## Nguồn chính

- [Paper trên ACL Anthology](https://aclanthology.org/2024.acl-long.168/).
- [PDF](https://aclanthology.org/2024.acl-long.168.pdf).
- [Repository của tác giả](https://github.com/ChasonShi/MELoRA).

Đây là repository đồ án độc lập. Khi tái sử dụng code upstream, giữ các thông tin nguồn và license tương ứng.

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
