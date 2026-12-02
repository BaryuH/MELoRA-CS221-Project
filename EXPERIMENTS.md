# Tổng kết các bảng thực nghiệm

Tài liệu làm việc cho báo cáo MELoRA, tổng hợp thiết kế và bằng chứng hiện có. Các tệp trong `docs/` chỉ có ở môi trường làm việc local và không được đưa lên remote.

## Phạm vi và ký hiệu

- Dataset GLUE trong hai bảng: **SST-2, STS-B, CoLA**; không đưa MRPC vào.
- `R`: rank LoRA; `k`: rank mỗi mini-adapter MELoRA; `n`: số mini-adapter. `n × k` là **trần rank**, không phải rank thực đã đo.
- `paper-reported`: số tác giả công bố; `locally-measured`: số có run và artifact nhóm; `theoretical`: tính từ cấu hình; `not-run`: chưa có run hoặc đánh giá tương ứng được xác minh.
- Tách adapter params khỏi classifier head và tổng trainable. Không suy ra VRAM hay thời gian từ số adapter params.

## Bảng 1 — Ngân sách tham số

**Câu hỏi:** MELoRA có cải thiện chất lượng khi cùng ngân sách adapter, hoặc giữ chất lượng khi dùng ít adapter params hơn LoRA không?

**Backbone:** RoBERTa-base. **Nguồn tham chiếu:** [paper Table 2](https://aclanthology.org/2024.acl-long.168.pdf). Các giá trị dưới đây đều là **paper-reported**, không phải kết quả nhóm.

| Method | Cấu hình | Params paper | SST-2 accuracy | STS-B Pearson | CoLA Matthews |
| --- | --- | ---: | ---: | ---: | ---: |
| LoRA | `R=8` | 295K | 94,38 | 91,36 | 62,43 |
| MELoRA | `k=1`, tìm `n` | 37K | 94,95 | 91,08 | 64,07 |
| MELoRA | `k=8`, tìm `n` | 295K | 95,41 | 91,93 | 64,09 |

Paper tìm `n` trong `{2,4,8}` và báo kết quả tốt nhất nhưng không ghi `n` cho từng ô. Nhóm phải ghi `n`, checkpoint và quy tắc chọn thực tế; không chọn cấu hình trên final evaluation. **Theo người dùng:** bảng 1 đang chạy với cấu hình trong code, số epoch paper công bố và một seed `42`. Chưa có kết quả hoặc artifacts của lượt đang chạy trong tài liệu này.

## Bảng 2 — Nhiều trần rank và ngân sách tham số

**Câu hỏi:** Với cùng trần rank, giảm adapter params ảnh hưởng chất lượng thế nào? Với cùng adapter params, trần rank cao hơn có cải thiện chất lượng không?

**Backbone nhóm:** RoBERTa-base và XLM-R base. Các số sau là **paper-reported** cho RoBERTa-base từ [paper Table 4](https://aclanthology.org/2024.acl-long.168.pdf); paper không báo số XLM-R trong bảng này.

| Method | `k × n` | Trần rank | Params paper | SST-2 accuracy | STS-B Pearson | CoLA Matthews |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | `8 × 1` | 8 | 295K | 94,50 | 90,71 | 62,34 |
| MELoRA | `4 × 2` | 8 | 147K | 94,33 | 90,71 | 62,70 |
| MELoRA | `2 × 4` | 8 | 73K | 94,11 | 90,60 | 61,84 |
| LoRA | `16 × 1` | 16 | 590K | 94,70 | 90,81 | 63,28 |
| MELoRA | `8 × 2` | 16 | 295K | 94,61 | 90,82 | 63,10 |
| MELoRA | `4 × 4` | 16 | 147K | 94,54 | 90,63 | 61,72 |
| MELoRA | `2 × 8` | 16 | 73K | 94,18 | 90,41 | 61,36 |

Kết quả final của nhóm cho bảng này: **chưa có trong hồ sơ đã xác minh**. Chạy XLM-R là mở rộng ngoài paper; đếm params từ model thực, không gán mặc định số paper cho XLM-R. Giữ kết quả Table 2 và Table 4 riêng: baseline paper ở hai bảng khác nhau.

### Kế hoạch và ước lượng bảng 2

**Chốt tạm:** seed `42`, SST-2 `60` epoch, STS-B `40` epoch, CoLA `80` epoch cho cả RoBERTa-base và XLM-R base; 7 cấu hình ở bảng trên × 3 dataset = **21 run/backbone**, tổng **42 run**, chưa tính pilot. Chọn checkpoint bằng internal-dev, không dùng final để chọn. Chỉ tái sử dụng checkpoint bảng 1 nếu config, ngân sách, quy tắc chọn và split tương thích.

**Thời gian:** chưa có ước lượng đáng tin cậy cho ngân sách bảng 2. Sau khi khóa epoch, dùng log của lượt đang chạy hoặc pilot riêng từng backbone để ước lượng; tính thêm setup, final evaluation và overhead. Kiểm tra quota trước khi lập lịch.

## Ngân sách huấn luyện

[Paper Table 7](https://aclanthology.org/2024.acl-long.168.pdf) công bố cấu hình GLUE tổng quát; không ghi riêng trong Table 4 số epoch của từng run. Số paper dưới đây là **paper-reported**. Theo người dùng, bảng 1 đang chạy với số epoch này và một seed `42`; bảng 2 tạm chọn cùng ngân sách.

| Dataset | Paper: epochs | Paper: effective batch | Paper: learning rate | Bảng 1: epoch đang chạy | Bảng 2: epoch tạm chốt |
| --- | ---: | ---: | ---: | ---: | ---: |
| SST-2 | 60 | 128 | `5e-4` | 60 | 60 |
| STS-B | 40 | 128 | `4e-4` | 40 | 40 |
| CoLA | 80 | 64 | `4e-4` | 80 | 80 |

Paper ghi max length `256` cho ba task. Số batch, learning rate và cấu hình còn lại của lượt chạy nhóm cần căn cứ config/log, không tự cho là giống paper. Khi điều chỉnh epoch, rank hoặc target modules vì tài nguyên, ghi rõ sai khác và gọi đúng là **adapted reproduction**.

Giữ protocol dự kiến `alpha=16`: LoRA scaling `16/R`, MELoRA `16/k`. Các cặp cùng trần rank có scaling khác nhau; không kết luận chỉ cấu trúc hoặc số params gây ra chênh lệch quality.

## Phần mở rộng tiếng Việt


Hai dataset: UIT-VSFC và `anotherpolarbear/vietnamese-sentiment-analysis`. Ba backbone: PhoBERT base, PhoBERT base v2 và XLM-R base; mỗi cặp so LoRA/MELoRA. Theo hồ sơ local, 36 checkpoint của 3 backbone đã xác thực selection; macro-F1 hiện là **internal-dev**, chưa phải kết quả test cuối. Artifacts nằm trong `outputs/` local và không được đưa lên remote.

## Quy tắc điền bảng nhóm

1. Ghi split, seed, checkpoint, run ID, backbone/revision và config thực; không trộn internal-dev với final.
2. Báo SST-2 accuracy, STS-B Pearson/Spearman, CoLA Matthews; giữ đúng đơn vị và thang điểm. Không gộp các metric khác ý nghĩa thành một điểm duy nhất.
3. Báo số đếm adapter/head/total và thời gian/VRAM khi đo cùng điều kiện; chưa có dữ liệu thì ghi `not-run` hoặc chưa xác minh, không tự tạo điểm.
4. Nếu có nhiều seed, báo từng seed và mean ± sample SD; một seed không chứng minh độ ổn định.
