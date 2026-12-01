# MELoRA Reproduction và mở rộng trên tiếng Việt

Đồ án cuối kỳ NLP tìm hiểu và so sánh **LoRA** với **MELoRA** theo hai phần:

| Phần | Backbone | Dataset | Thiết lập so sánh |
| --- | --- | --- | --- |
| Reproduce | RoBERTa-base | SST-2, MRPC, STS-B, CoLA | LoRA và MELoRA trên từng task |
| Mở rộng | PhoBERT base, PhoBERT base v2, XLM-R base | UIT-VSFC và `anotherpolarbear/vietnamese-sentiment-analysis` | LoRA và MELoRA trên từng cặp backbone–dataset |

Trong từng cặp so sánh, giữ nhất quán dữ liệu, split, tokenizer, seed và ngân sách huấn luyện. Training chọn checkpoint bằng tập development; đánh giá final là bước riêng sau khi khóa cấu hình.

## Method Overview

LoRA đóng băng trọng số pretrained $W$ và học cập nhật hạng thấp $\Delta W = BA$. MELoRA chia các chiều đặc trưng thành nhiều block và học một mini-LoRA trên mỗi block; các cập nhật tạo thành ma trận block diagonal, không phải trung bình dự đoán của nhiều model. Xem [Figure 1–2 trong paper](https://aclanthology.org/2024.acl-long.168.pdf) để đối chiếu.

Trong cấu hình so sánh ban đầu, LoRA có rank `R=8`; MELoRA có `n=2` block, mỗi block rank `k=8`. Hai cấu hình có cùng số tham số adapter, nhưng giới hạn rank của MELoRA là `n × k = 16`, không đảm bảo rank thực tế bằng 16. Cả hai gắn adapter vào `query` và `value` của RoBERTa.

## Cấu trúc chính

| Đường dẫn | Mục đích |
| --- | --- |
| `src/peft-0.5.0/` | Fork PEFT của tác giả có MELoRA; cài editable khi setup |
| `src/project_data.py` | Đọc GLUE, chia fit/internal-dev theo nhóm văn bản, tạo manifest và tính metric |
| `src/project_train.py` | Runner chung cho LoRA/MELoRA; chọn checkpoint theo internal-dev |
| `src/project_evaluate.py` | Đánh giá checkpoint đã chọn trên official validation, tách khỏi training |
| `src/run_glue_lora.py` | Runner dựa trên source tác giả, được dùng bởi launcher smoke |
| `extended_benmark/` | Chuẩn bị dữ liệu, huấn luyện và đánh giá cuối cho các thí nghiệm tiếng Việt |
| `scripts/setup_glue.sh` | Cài dependencies và fork PEFT vào môi trường hiện tại |
| `scripts/run_main.sh` | Chạy một task và một phương pháp với runner của dự án |
| `scripts/run_extended.sh` | Chạy một cặp backbone–dataset tiếng Việt và một phương pháp |
| `scripts/run_glue.sh` | Smoke test runner gốc, không dùng làm kết quả main |
| `scripts/requirements-glue.txt` | Các dependency trực tiếp được pin cho pipeline |
| `environments.txt` | Snapshot package từ môi trường Windows CUDA 12.4 đã thử |
| `tests/` | Kiểm tra adapter, checkpoint, dữ liệu và evaluation |
| `notebooks/kaggle_t4_probe.ipynb` | Kiểm tra phần cứng và phép toán CUDA trên Kaggle T4 |
| `scripts/kaggle_t4_pilot.py` | Pilot Kaggle một T4, Python 3.10/cu124, hai method và internal-dev |
| `scripts/kaggle_pilot_launcher.py` | Điều phối pilot với khóa OS và trạng thái bền vững; không tự gửi lại submit bất định |
| `outputs/` | Manifest, checkpoint và kết quả cục bộ; không đưa vào Git |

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
python -m pytest tests/test_upstream_melora_cpu.py tests/test_checkpoint_cpu.py tests/test_project_data.py tests/test_project_evaluate.py tests/test_vietnam_data.py tests/test_vietnam_evaluate.py -q
```

Các kiểm tra bao gồm forward/gradient block-diagonal, trường hợp một block tương đương LoRA, cập nhật classifier, lưu/nạp checkpoint và split/metric. Giữ smoke và pilot giới hạn trước khi chạy GPU dài.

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

| `--task` | Bài toán | Metric chọn checkpoint trên internal-dev |
| --- | --- | --- |
| `sst2` | Phân loại cảm xúc | Accuracy |
| `mrpc` | Nhận diện cặp câu diễn đạt tương đương | Accuracy; báo thêm F1 |
| `stsb` | Hồi quy độ tương đồng ngữ nghĩa | Pearson; báo thêm Spearman |
| `cola` | Phân loại tính chấp nhận ngữ pháp | Matthews correlation |

Đổi `--task` và `--method {lora,melora}` trong lệnh trên; giữ cùng model/data revisions, seed, split và ngân sách giữa hai phương pháp khi so sánh. Các tùy chọn `--epochs`, `--batch-size`, `--gradient-accumulation-steps`, `--max-length` và `--learning-rate` được liệt kê đầy đủ qua `python -m src.project_train --help`. `--max-steps` ghi đè số epoch; bỏ cờ này chỉ sau khi đã chọn ngân sách từ pilot.

`scripts/run_glue.sh` là đường kiểm tra riêng của runner gốc; nó không tạo internal-dev và không áp dụng protocol main. Các script PhoBERT cũ trong ví dụ upstream không thuộc pipeline hiện tại.

### 5. Mở rộng tiếng Việt

Ví dụ kiểm tra ngắn UIT-VSFC với PhoBERT-base và MELoRA; thay `--method lora` để chạy đối chứng trong thư mục khác:

```bash
bash scripts/run_extended.sh --dataset vsfc --model phobert-base --method melora \
  --model-revision 01daacda68afe13d83023d16ec647239e344a1e6 \
  --output-dir outputs/runs/vsfc-phobert-melora-smoke \
  --seed 42 --epochs 0.05 --batch-size 4 --gradient-accumulation-steps 8
```

Chọn `--dataset vsfc` hoặc `review`, và model trong bảng:

| `--model` | Backbone | `--model-revision` |
| --- | --- | --- |
| `phobert-base` | `vinai/phobert-base` | `01daacda68afe13d83023d16ec647239e344a1e6` |
| `phobert-base-v2` | `vinai/phobert-base-v2` | `86cd7fd4c148980922ac11a2cf5e257f2ba639e1` |
| `xlm-roberta-base` | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |

UIT-VSFC dùng split train/validation/test gốc. Dataset `review` dùng nhãn 1–5 ánh xạ sang 0–4 và chia 10% train theo nhóm văn bản, phân tầng xấp xỉ; các bản ghi train trùng test sau chuẩn hóa Unicode NFC và khoảng trắng được loại trước khi chia. Manifest lưu hash, sample ID, mapping và bản ghi bị loại; việc kiểm tra trùng có xem đầu vào test nhưng không dùng nhãn test để chọn model.

PhoBERT dùng `pyvi==0.1.1` để tách từ; đây là lựa chọn khác VnCoreNLP trong hướng dẫn PhoBERT và cần ghi khi báo cáo. XLM-R dùng văn bản gốc. Hai phương pháp trong một cặp phải dùng cùng preprocessing. Chọn checkpoint bằng macro-F1 trên dev, báo thêm accuracy. Sau khi khóa cấu hình và checkpoint mới đánh giá test:

```bash
python -m extended_benmark.evaluate --run-dir outputs/runs/RUN_ID
```

Evaluator lưu `test_eval/metrics.json` và `test_eval/predictions.jsonl`; không dùng test để điều chỉnh hyperparameter.

### 6. Output và đánh giá cuối GLUE

Runner lưu trong `--output-dir`: `resolved_config.json`, `sample_manifest.json`, `checkpoints/`, `selection.json` và `best_adapter/` gồm adapter và classifier đã chọn. Đường dẫn run là duy nhất; không ghi đè run cũ.

Chỉ sau khi khóa protocol và checkpoint, đánh giá **official validation** bằng lệnh sau; không dùng tập này để chọn hyperparameter:

```bash
python -m src.project_evaluate --run-dir outputs/runs/RUN_ID
```

Kết quả nằm trong `final_eval/metrics.json` và `final_eval/predictions.jsonl`; evaluator không ghi đè thư mục `final_eval` đã tồn tại. Official validation không phải hidden test. Đường evaluation này đã được kiểm tra bằng fixture, chưa chạy trên validation thật.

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
