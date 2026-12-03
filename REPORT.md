# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (trọng số tiền huấn luyện trên COCO; các vòng so sánh dùng chung cấu hình 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): Bộ test cố định gồm **30 ảnh** (10 ảnh/đoạn từ 3 đoạn ghi `R04`, `R05`, `R06`; trong đó có 4 ảnh không chứa vật đạt tiêu chí: `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`), tổng cộng **110 box**:
  - `car`: **101** box
  - `truck`: **4** box
  - `pedestrian`: **5** box
  - Mã SHA-256 chốt bộ test (`labels/test.sha256`): `c8c1b08dc46785371a46bc8df6a38c6dfd6db2d09a1cd347d4e214dd2d75670d`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Chạy `python3 tools/al.py init --seed 42` để chọn **20 ảnh** từ tập `data/pool/images/` (258 ảnh thuộc 7 đoạn ghi `R01`, `R02`, `R03`, `R07`, `R08`, `R09`, `R10`). Thuật toán chia đều số ảnh theo từng đoạn ghi (3 ảnh cho mỗi đoạn `R01`, `R02`, `R03`, `R07`, `R08`, `R09` và 2 ảnh cho `R10`) và ràng buộc khoảng cách thời gian tối thiểu 3 giây giữa hai khung hình cùng đoạn, giúp tập khởi tạo vòng 0 (51 box: 40 `car`, 6 `truck`, 5 `pedestrian`, gồm 3 ảnh trống `d19_039.jpg`, `d19_195.jpg`, `d19_278.jpg`) có độ đa dạng bối cảnh cao trước khi đưa vào vòng lặp active learning.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Tuân thủ [GUIDELINE.md](docs/GUIDELINE.md) cho bộ test và tất cả các vòng train: chỉ gán box cao từ 16 px trở lên (480 × 300), bỏ xe buýt (ví dụ xe buýt ở `d19_093.jpg`), bỏ người đang đạp xe (ví dụ ở `d19_253.jpg`), bỏ khung rơ-moóc (ví dụ ở `d19_258.jpg`), bỏ phản chiếu trên kính lái/capo và biển báo (biển cảnh báo người đi bộ ở `d19_288.jpg`, biển tốc độ ở `d19_057.jpg`). Không đặt thêm quy ước ngoài bảng hướng dẫn. Lưu ý khi đối chiếu kết quả cuối: bộ test đã chốt có một số trường hợp ranh giới bị gán lệch nhẹ (như cụm 5 người cạnh cốp xe ở `d19_266.jpg` hay pickup có thùng chuyên dụng `SVS` ở `d19_070.jpg` được gán là `car`), nhưng vẫn giữ nguyên bản `labels/test.xml` đã chốt để bảo đảm công bằng phép đo giữa các vòng.

## 2. Kết quả từng phase

Bảng tổng hợp từ [results/summary.md](results/summary.md) sau khi chạy `python3 tools/al.py summary`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.573 | 0.796 | 0.709 | 0.750 | 0.789 | 0.239 | 0.691 |
| round0 | 20 | 0.637 | 0.838 | 0.755 | 0.794 | 0.850 | 0.510 | 0.551 |
| round1 | 35 | 0.778 | 0.817 | 0.773 | 0.794 | 0.835 | 0.733 | 0.767 |
| round2 | 50 | 0.731 | 0.817 | 0.809 | 0.813 | 0.859 | 0.812 | 0.521 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 5 / 2 / 4 / 6 | `d19_288.jpg` (uncertainty `0.9307`, ngược sáng gắt, bóng cây loang lổ, biển báo vàng bên trái giống dáng người và xe tải bị cây che); `d19_238.jpg` (`0.9299`, người đi bộ đứng sát cột đèn tín hiệu và cụm xe ở xa bên phải); `d19_258.jpg` (`0.9131`, rơ-moóc khung lưới tối màu giữa làn gây chồng box và nhầm `car`/`truck`). |
| round2 | 15 / 15 | 39 / 3 / 0 / 7 / 4 | `d19_012.jpg` (uncertainty `0.9506`, ngược sáng mạnh trên mặt đường kết hợp bóng cây đậm che dãy xe đỗ mép trái gây nhầm `truck`/sót `car`); `d19_107.jpg` (`0.8123`, nắng chiều ngược sáng kèm xe nâng công trình trên vỉa hè trái); `d19_093.jpg` (`0.7890`, xe buýt lớn khiến model nhận nhầm `truck`); `d19_057.jpg` (`0.5000`, 0 pre-label, xe ở quá xa dưới 16 px nên duyệt 0 box). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp):
  - So với `baseline` (0 ảnh train: `mAP50 = 0.573`, `Precision = 0.796`, `Recall = 0.709`, `F1 = 0.750`), cả 3 pha huấn luyện đều nâng rõ rệt `mAP50`, `Recall` và `F1`. Tại `round2` (50 ảnh train), `mAP50` đạt `0.731` (+0.158 so với `baseline`, đỉnh tại `round1` với `0.778`), `Precision` tăng lên `0.817` (+0.021), `Recall` tăng đều qua từng vòng từ `0.709` → `0.755` → `0.773` → `0.809` (+0.100) và `F1` đạt đỉnh `0.813` (+0.063).
  - Xét từng lớp từ `baseline` → `round2`: `car` tăng `AP50` từ `0.789` → `0.859` (`TP` 72 → 82, `FN` 29 → 19); `truck` tăng `AP50` từ `0.239` → `0.812` (`TP` 3 → 4, `FN` 1 → 0, `FP` 12 → 10); `pedestrian` dao động từ `0.691` (`baseline`) → `0.551` (`round0`) → `0.767` (`round1`) → `0.521` (`round2`, giữ nguyên `TP=3`, `FP=5`, `FN=2`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất: `truck`** (+0.573 `AP50` từ `0.239` lên `0.812`, `Recall` đạt `1.000` từ `round1`). Lý do: `baseline` COCO phân mảnh giữa nhiều nhãn xe cộ nên bỏ sót hoặc tự tin thấp với các xe tải/xe chuyên dụng đặc trưng của bài lab. Sau khi được bổ sung 9 box `truck` ở `round1` và 4 box `truck` ở `round2` (đồng thời xóa các pre-label `truck` gán nhầm lên rơ-moóc ở `d19_258.jpg` và xe buýt ở `d19_093.jpg`), model học đúng ranh giới lớp `truck` nên bắt đủ 4/4 GT với độ tin cậy cao (ví dụ `0.893` ở `d19_024.jpg`). Tuy vậy `Precision` của `truck` ở `round2` vẫn thấp (`0.286`, `10 FP`) do thỉnh thoảng vẫn nhầm xe buýt (`d19_084.jpg`) hoặc pickup gắn giá cao (`d19_070.jpg`) thành `truck`.
  - **Cải thiện kém nhất: `pedestrian`** (-0.170 `AP50` từ `0.691` xuống `0.521` ở `round2`, dù `round1` đạt `0.767`). Nguyên nhân gồm hai phía: (1) dữ liệu huấn luyện cho `pedestrian` rất ít — tổng cộng chỉ có **13 box** qua cả 50 ảnh train (5 ở `round0`, 5 ở `round1`, 3 ở `round2`) nên model chưa ổn định trước người đi xe đạp hoặc người đứng trong bóng tối; (2) bộ test chỉ có **5 GT** `pedestrian`, nên thứ hạng confidence của một vài ca `FP` ảnh hưởng cực mạnh đến `AP50`. Ở `round1`, 3 dự đoán độ tin cậy cao nhất đều là `TP` trong `d19_253.jpg` (`0.755`, `0.666`, `0.652`) nên `AP50 = 0.767`; sang `round2`, dự đoán `pedestrian` có độ tin cậy cao nhất (`0.791` ở `d19_266.jpg`) lại rơi vào cụm người đứng cạnh cốp xe vốn bị gán nhãn `car` trong `labels/test.xml`, và dự đoán nhầm người đi xe đạp (`0.584` ở `d19_253.jpg`) xếp trên `TP` thứ ba (`0.546`), làm `AP50 pedestrian` tụt mạnh xuống `0.521` dù `TP/FP/FN` (`3/5/2`) không đổi.
- **Lỗi theo ID ảnh** (xét trên `results/round2/metrics.json` và `results/round2/test_predictions.csv` ở ngưỡng conf ≥ 0,25):
  - **Bỏ sót (FN)**:
    - `car` (`FN = 19`): ví dụ `d19_115.jpg` bỏ sót xe phía trước bị xe Ford bạc chắn gần hết thân (`[200, 128, 258, 172]`) và xe rất nhỏ ở xa bên trái sát ngưỡng 16 px (`[89, 153, 104, 169]`). Giả thuyết: phần nhìn thấy bị che khuất nhiều hoặc kích thước quá nhỏ (~16 px) làm tín hiệu đặc trưng yếu dưới ngưỡng `0.25`.
    - `pedestrian` (`FN = 2`): ví dụ `d19_042.jpg` bỏ sót người đứng bên phải (`[368, 131, 380, 165]`, cao 34 px). Giả thuyết: người đứng hoàn toàn trong vùng bóng râm đậm dưới tán cây cạnh biển báo STOP nên độ tương phản thấp, đồng thời số mẫu người trong bóng râm ở tập train ít.
    - `truck`: `N/A (FN = 0)` trong `results/round2/metrics.json`.
  - **Nhận nhầm (FP)**:
    - `pedestrian` (`FP = 5`): ví dụ `d19_253.jpg` dự đoán nhầm người đang đạp xe màu vàng ở rìa phải (`[440.6, 124.0, 465.4, 182.1]`, conf `0.5835`) là `pedestrian` (theo guideline, người đang đạp xe không gán). Giả thuyết: đặc trưng thân người phía trên giống người đi bộ và tập train thiếu mẫu âm (cyclist) để phân biệt. Ngoài ra `d19_266.jpg` có 3 box `pedestrian` (`0.7912`, `0.6222`, `0.3653`) trùng vào vị trí bị gán là `car` trong test.
    - `car` (`FP = 5`): ví dụ `d19_024.jpg` sinh thêm 1 box `car` (`[113.5, 148.3, 144.8, 169.2]`, conf `0.5698`) đè lên phần đầu/cabin của xe tải thùng trắng vốn đã được nhận diện đúng là `truck` (`0.893`). Giả thuyết: đầu xe tải nhìn chính diện/chéo góc có hình dáng giống đầu xe bán tải hoặc van lớn, và NMS chỉ lọc theo từng lớp nên không loại bỏ box trùng khác lớp.
    - `truck` (`FP = 10`): ví dụ `d19_267.jpg` nhận nhầm hàng thùng rác trên vỉa hè phải thành `truck` (`[386.3, 151.2, 452.5, 211.7]`, conf `0.3888`), hoặc `d19_084.jpg` nhận nhầm xe buýt trắng lớn thành `truck` (`conf = 0.2663`). Giả thuyết: hình khối hộp vuông vức của thùng rác cỡ lớn hay thân xe buýt gây kích hoạt đặc trưng của xe tải thùng khi chưa có đủ mẫu âm tương ứng.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh vòng 0 (`--seed 42`) phân bố đều theo các đoạn ghi, mật độ trung bình **2.55 box/ảnh** (51 box / 20 ảnh), có 3 ảnh trống và nhiều khung hình đường thoáng, ít che khuất.
  - Ảnh do active learning chọn ở `round1` và `round2` tập trung vào các mẫu có độ bất định cao (`0.72`–`0.95` ở nhóm đầu): mật độ đối tượng cao hơn hẳn (**4.53 box/ảnh** ở `round1`, không có ảnh trống; **3.27 box/ảnh** ở `round2`), giàu tình huống khó như giao lộ đông xe, ngược sáng/bóng râm đậm (`d19_288.jpg`, `d19_012.jpg`, `d19_107.jpg`), xe bị che khuất một phần, và các đối tượng ranh giới dễ nhầm lớp như xe buýt/rơ-moóc/pickup (`d19_258.jpg`, `d19_093.jpg`). Riêng `d19_057.jpg` (0 pre-label, `uncertainty = 0.5000`) được chọn vào `round2` theo cơ chế kiểm tra ảnh trống để tránh bỏ sót hoàn toàn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Quy mô bộ test nhỏ (30 ảnh từ chỉ 3 đoạn `R04`, `R05`, `R06`, các khung hình trong cùng đoạn tương đồng cao về ánh sáng và bối cảnh) và mất cân bằng lớp rất lớn (`101 car`, nhưng chỉ có `4 truck` và `5 pedestrian`). Vì `mAP50` lấy trung bình đều theo 3 lớp, chỉ 1–2 ca thay đổi thứ hạng confidence hoặc lỗi nhãn test ở lớp hiếm (`truck`, `pedestrian`) đã khiến `mAP50` dao động mạnh (như `round2` đạt `Recall = 0.809`, `F1 = 0.813`, `AP50 car = 0.859` và `AP50 truck = 0.812` cao nhất toàn quá trình, nhưng `mAP50` giảm từ `0.778` xuống `0.731` do `AP50 pedestrian`). Do đó không thể chỉ dựa vào con số `mAP50` trên 30 ảnh này để kết luận `round2` tổng thể kém hơn `round1`.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2 (`round2`, 50 ảnh train)** theo đúng phạm vi chuẩn của bài lab (giữ lại `selections/round3.txt` và `prelabels/round3.xml` sinh ra từ `round2`; vòng 3 là phần tự chọn), dành thời gian kiểm tra toàn bộ kết quả, đối chiếu lỗi trên ảnh và hoàn thiện báo cáo.
  - Nếu có thêm hai giờ: (1) gán nhãn và huấn luyện tiếp vòng 3 với 15 ảnh trong `selections/round3.txt`, đồng thời bổ sung thêm ảnh chứa `pedestrian` trong bóng râm và người đi xe đạp (mẫu âm khó) để giảm lỗi như ở `d19_042.jpg` và `d19_253.jpg`; (2) rà soát lại độ nhất quán toàn bộ nhãn train (`round0`–`round2`) đối với các trường hợp ranh giới `car`/`truck` và cân nhắc chọn mẫu ưu tiên lớp thiểu số thay vì chỉ dùng điểm bất định thuần túy.
