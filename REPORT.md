# Báo cáo Day 18

Mã số: 2A202603130
Link fork GitHub: https://github.com/phattiendo/K5-L2-DAY18-VoTienPhat-2A202603130-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (macOS, Intel Core i7-9750H, CPU; không dùng MPS do PyTorch 2.2.2 trên AMD Radeon Pro thiếu `torchvision::nms` và bị phân kỳ loss)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Toàn bộ 24 ảnh `test_real` (`results/test_labels.xml`) và 30 ảnh `real_train` (`results/train_labels.xml`) đã được rà thủ công từng ảnh và kiểm chứng lại qua `results/test_labels.jpg` và `results/train_labels.jpg`. Kết quả thống kê từ lệnh `python scripts/lab.py labels`:

- **Tập `test_real` (24 ảnh):** tổng sau rà gồm **105 `car`, 26 `person`**; so với nhãn gán sẵn của YOLO26x: **giữ nguyên 115, chỉnh 10, thêm 6, xóa 18**.
- **Tập `real_train` (30 ảnh):** tổng sau rà gồm **141 `car`, 14 `person`**; so với nhãn gán sẵn của YOLO26x: **giữ nguyên 143, chỉnh 2, thêm 10, xóa 32** (trong đó 1 box `person` ở `r058.jpg` bị cắt cụt phần thân trên nên khi kéo lại đủ đầu có IoU < 0,5 với box cũ và được thống kê thành 1 xóa + 1 thêm).

Các nhóm lỗi gán nhãn phổ biến của YOLO26x đã phát hiện và xử lý:
1. **Gán nhầm nắp ca-pô xe gắn camera thành `car`:** xuất hiện dày đặc ở cạnh dưới (`y ≈ 268–300`) trong 16 ảnh train (`r045.jpg`, `r047.jpg`, `r050.jpg`, `r058.jpg`, `r068.jpg`...) và 2 ảnh test (`r019.jpg`, `r030.jpg`); toàn bộ đã bị xóa.
2. **Gán người đang đi xe đạp thành `person`:** vi phạm quy tắc bỏ người đi xe đạp/xe máy, xuất hiện ở `r011.jpg` (2 người đi xe đạp vàng), `r012.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`; toàn bộ đã được xóa.
3. **Nhận nhầm vật thể nền và vẽ box trùng lặp:** YOLO26x gán biển hiệu xanh đầu tòa nhà thành `car` ở `r031.jpg`, bụi cây tối bên phải ở `r077.jpg`, chân biển báo ở `r027.jpg`, trụ ven đường ở `r030.jpg`; đồng thời vẽ 2 box chồng lên cùng một xe bị che một phần ở `r028.jpg`, `r032.jpg`, `r058.jpg`, `r075.jpg`.
4. **Cắt cụt đầu người có khối che mặt và bỏ sót vật thể nhỏ/trong bóng râm:** do dữ liệu che mặt bằng ô màu xám/nâu, YOLO26x cắt cụt phần đầu người đi bộ ở `r024.jpg`, `r025.jpg`, `r026.jpg`, `r058.jpg` (đã kéo sát lên đỉnh đầu), đồng thời bỏ sót người đi bộ đứng trong bóng tối ở `r011.jpg`, `r015.jpg`, `r021.jpg`, `r068.jpg` và bỏ sót xe tải trắng cỡ lớn sau hàng cây ở `r053.jpg`, xe tải/van ở `r016.jpg`, xe bán tải trong bóng râm ở `r050.jpg`.

**Trường hợp khó quyết định:** ở `r028.jpg`, phương tiện màu trắng bị cắt nửa ở sát mép trái (`xtl=0..27`) có thân cao và cửa sổ chữ nhật giống xe van chở khách cỡ nhỏ (minibus/van) hơn là xe buýt đô thị cỡ lớn, lại có 2 box trùng nhau; sau khi phóng to đối chiếu chiều cao ngang nhóm SUV đỗ cùng bãi, quyết định giữ 1 box `car` hợp nhất và xóa box trùng. Ngoài ra ở `r029.jpg`, xe con trắng đi ngược chiều ở xa (`187,150,201,161`) nằm sát ngưỡng diện tích 12×12 pixel (154 px²) nhưng nhìn rõ hình dáng trên làn chính nên được bổ sung nhãn `car`, còn xe xa hơn ở `r018.jpg` (~10×10 px < 144 px²) được bỏ đúng quy tắc.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 67.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.8 | 64.3 | 35.3 | 86.0 |
| synth_only | 32.6 | 49.8 | 15.4 | 99.8 |

Mô hình `synth_only` (train trên toàn bộ 448 ảnh CARLA) đạt gần như tuyệt đối **99.8 AP50** trên `test_synth` nhưng tụt mạnh xuống còn **32.6 AP50** trên `test_real` (Recall chỉ 28.2%, `person` AP50 chỉ 15.4), tạo ra **domain gap lên tới 67.2 điểm AP50**. Ngược lại, `real_only` chỉ dùng 30 ảnh thật vẫn đạt **49.8 AP50** thật (`car` 64.3), nhưng do tập train thật chỉ có đúng 14 nhãn `person` (tỉ lệ `car:person` là 10:1) nên lớp `person` mới dừng ở 35.3.

Quan sát trực quan `results/synth_only_misses.jpg` cho thấy lỗi bỏ sót có hệ thống: ở **`r015`**, `synth_only` bỏ sót cả hai ô tô trắng lớn đỗ sát lề phải bị cắt biên và toàn bộ 4 người đi bộ nhỏ trong bóng râm vỉa hè bên trái; ở **`r011`**, mô hình chỉ tìm được chiếc xe con giữa đường nhưng bỏ sót xe tải thùng Penske, các xe nhỏ ở xa và cả 3 người đi bộ trên vỉa hè; tương tự ở **`r026`** và **`r028`**, mô hình chỉ bắt được vật thể lớn gần camera mà bỏ sót hầu hết xe đỗ dày đặc và người đứng trong bóng tối.

Những khác biệt lớn gây ra domain gap giữa ảnh thật và ảnh mô phỏng CARLA gồm:
1. **Ánh sáng, màu sắc và chất lượng ảnh:** ảnh thật chụp ban ngày tại California có dải tương phản gắt, bóng cây đổ đậm, chói nắng kính lái và độ mờ chuyển động; trong khi 448 ảnh CARLA chia đều 4 điều kiện (224 ảnh ban đêm mưa/sương mù rất tối và 112 ảnh ban ngày mưa phủ xám), bề mặt render 3D phẳng và ít nhiễu.
2. **Bố cục cảnh và kích thước vật thể:** ảnh thật có mật độ xe đỗ/di chuyển rất dày, nhiều xe bị che khuất một phần và người đi bộ thường nhỏ (cao 20–45 px) đi trên vỉa hè; ngược lại ảnh CARLA có trung vị chiều cao `person` tới 70 px đứng đơn độc giữa lòng đường trống, và gần một nửa tập synthetic (217 ảnh `n_car=0` cùng nhiều ảnh có box mảnh 4–9 px) là cảnh một chiếc xe buýt CARLA lớn chắn ngang toàn bộ khung hình.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trước khi trộn dữ liệu, quá trình khảo sát `data/synth.csv` và duyệt trực quan toàn bộ 116 ảnh synthetic ban ngày có ô tô phát hiện 217 ảnh `n_car=0` bị xe buýt CARLA chắn ngang đường và 28 ảnh có xe buýt kèm box mảnh bị che (như `m021`, `m045`, `train-s-03-0020`) hoặc box nóc/ca-pô xe gắn camera khổng lồ (`mix-s-04-0023`, `train-s-03-0054`, `val-s-01-0001`). 28 ID ảnh lỗi này được đưa vào `experiments/synth_exclude.txt`. Toàn bộ phép biến đổi dùng sẵn trong `scripts/augment.py` (không chỉnh sửa mã nguồn script). Các thử nghiệm được triển khai tuần tự, thay đổi có kiểm soát từng yếu tố (seed `0`):

1. **`exp1_mix200` (30 thật + 200 synth chưa lọc, 400 bước, 480px, freeze 10):**
   - *Giả thuyết:* trộn thêm 200 ảnh CARLA vào `real_only` sẽ bổ sung nhiều mẫu `person` và tăng AP50 thật.
   - *Kết quả:* AP50 thật **45.3** (-4.5 so với `real_only`); `car` tăng lên **69.8** (+5.5) nhưng `person` tụt sâu xuống **20.8** (-14.5).
   - *Phân tích & quyết định:* tỉ lệ 200 synthetic chưa lọc áp đảo 30 ảnh thật (87% synthetic, gồm nhiều cảnh đêm/mưa và xe buýt) kéo biểu diễn lớp `person` lệch sang hình mẫu avatar 3D lớn giữa đường. Lượt sau sẽ lọc chỉ lấy synthetic ban ngày sạch có ô tô và cân bằng tỉ lệ thật:synthetic về 1:1.

2. **`exp2_synth_day90` (90 thật [`real=3`] + 90 synth lọc [`night=0, min_car=1, exclude`], 400 bước, 480px, freeze 10):**
   - *Giả thuyết:* giảm synthetic từ 200 xuống 90 ảnh ban ngày sạch có ô tô, loại 28 ảnh xe buýt/box lỗi qua `synth_exclude.txt` và lặp ảnh thật 3 lần (90:90) sẽ giữ được mức tăng ở `car` và phục hồi `person`.
   - *Kết quả:* AP50 thật tăng lên **52.2** (+2.4 so với `real_only`, +6.9 so với `exp1_mix200`); `car` **69.2**, `person` phục hồi **35.3**, Recall **58.8%**.
   - *Soát ảnh & quyết định:* `results/exp2_synth_day90_batch.jpg` cho thấy lô huấn luyện đã sạch hoàn toàn cảnh đêm và xe buýt chắn đường, box khớp sát. Tuy nhiên `results/exp2_synth_day90_misses.jpg` cho thấy mô hình vẫn bỏ sót người đi bộ nhỏ trong bóng râm (`r015`, `r032`) và khung người lớn gần camera (`r024`) do chưa có biến đổi kích thước/ánh sáng. Lượt sau chỉ bật augmentation đơn giản.

3. **`exp3_simple_aug` (giữ nguyên nền `exp2_synth_day90`, chỉ bật augmentation đơn giản `fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, translate=0.1, scale=0.5`):**
   - *Giả thuyết:* lật ngang, biến đổi màu HSV và thu phóng/dịch chuyển sẽ giúp mô hình tổng quát hóa tốt hơn với bóng râm và đa kích thước vật thể.
   - *Kết quả:* AP50 thật nhảy vọt lên **58.5** (+6.3 so với `exp2`, +8.7 so với `real_only`); `car` **72.9**, `person` tăng mạnh lên **44.1** (+8.8), Recall **62.6%**, Precision **75.2%**.
   - *Soát ảnh & quyết định:* `results/exp3_simple_aug_batch.jpg` xác nhận sau thu phóng (`scale=0.5`) và biến đổi HSV, cả xe và người trên ảnh thật (`r060`, `r069`, `r077`) lẫn CARLA (`train-s-03-0019`) vẫn rõ nét, box bám chặt vật thể. Lượt sau thử thêm augmentation nâng cao ghép ảnh (`mosaic`, `mixup`).

4. **`exp4_adv_mosaic` (từ `exp3_simple_aug`, thêm `mosaic=0.8, mixup=0.1`):**
   - *Giả thuyết:* ghép 4 ảnh trộn bối cảnh thật–mô phỏng và tăng mật độ vật thể nhỏ sẽ cải thiện khả năng phát hiện xe/người ở xa.
   - *Kết quả:* AP50 thật đạt **58.2**; `car` tiếp tục tăng lên **74.4** (+1.5), Recall **64.1%** và Precision **77.8%**, nhưng `person` giảm nhẹ còn **42.1**.
   - *Soát ảnh & quyết định:* trong `results/exp4_adv_mosaic_batch.jpg` (ô `train-s-03-0019` trộn với `r069`), `mixup` làm mờ nhòe bóng mờ người nhỏ, đồng thời 400 bước (18 epoch) chưa đủ hội tụ dưới `mosaic` mạnh (`box_loss` cuối còn 1.13). Trong `results/exp4_adv_mosaic_misses.jpg`, hai người đi bộ lớn ở `r024` đã được phát hiện chính xác. Lượt sau thử nhánh augmentation nâng cao offline dán vật thể (`paste_car`, `paste_person`).

5. **`exp5_offline_paste` (từ `exp3_simple_aug`, thêm `offline: copies=2, apply_to="real", paste_car=3, paste_person=3, brightness=0.15, contrast=0.15` → 90+90+60 = 240 ảnh):**
   - *Giả thuyết:* dán thêm xe và người kích thước nhỏ–vừa từ simulator lên nền đường thật sẽ khắc phục tình trạng khan hiếm mẫu `person` trên nền thật.
   - *Kết quả:* AP50 thật đạt **57.4** (`car` 73.7, `person` 41.0); Recall đạt cao nhất đến thời điểm này (**64.9%**) nhưng Precision tụt từ 75.2% xuống **70.8%**.
   - *Soát ảnh & quyết định:* `results/exp5_offline_paste_augmented.jpg` cho thấy vật thể dán nằm đúng đường chân trời (`r045`, `r055`, `r065`) nhưng hơi thiếu bóng đổ tiếp đất; đặc biệt soát `results/exp5_offline_paste_batch.jpg` phát hiện ảnh `r061_c2.jpg` bị dán một xe nhỏ đè lên ngay cửa bên của chiếc minivan thật cỡ lớn (do diện tích đè < 30%), đồng thời tập 90 ảnh synthetic vẫn lẫn cảnh trời mưa xám (`m040`, `m048`). Vì vậy lượt sau bỏ dán lên ảnh thật, lọc chặt chỉ giữ ảnh synthetic trời quang, dùng đổi phong cách lên ảnh synthetic và tăng độ phân giải lên 640px cùng 800 bước.

6. **`exp6_clear47_fda640` (120 thật [`real=4`] + 47 synth trời quang sạch [`night=0, rain=0, fog=0, min_car=1, exclude`] + 47 bản sao FDA [`offline: copies=1, apply_to="synth", style="fda"`], `mosaic=0.5` không `mixup`, `imgsz=640`, `iterations=800`, `freeze=10`):**
   - *Giả thuyết:* chỉ lấy 47 ảnh synthetic ban ngày trời quang sát miền California nhất, chuyển phong cách bằng FDA, nâng độ phân giải 640px và 800 bước để hội tụ sâu sẽ giúp phát hiện vượt trội vật thể nhỏ.
   - *Kết quả:* AP50 thật lập mốc mới **60.0** (+10.2 so với `real_only`); `car` nhảy vọt lên **78.3** (+14.0), Recall **64.9%**, Precision **75.2%**, nhưng `person` mới đạt **41.8**.
   - *Soát ảnh & quyết định:* `results/exp6_clear47_fda640_augmented.jpg` và `results/exp6_clear47_fda640_batch.jpg` (`train-s-03-0060_c1`, `train-s-03-0057_c1`) cho thấy FDA tạo ra quầng màu xanh lam/lục tần số thấp khá gắt lên mặt đường và người đi bộ; phân tích lỗi trên `results/exp6_clear47_fda640_misses.jpg` cũng chỉ ra nhiều người đi bộ thật ở `r011`, `r015`, `r026`, `r032` bị lỡ chỉ vì confidence thấp (0.12–0.17). Trước khi thay FDA bằng histogram matching, chạy một lượt kiểm chứng mở khóa toàn bộ backbone (`freeze=0`).

7. **`exp7_day97_640_f0` (90 thật [`real=3`] + toàn bộ 97 synth ban ngày sạch, không offline, `mosaic=0.5`, `imgsz=640`, `iterations=800`, `freeze=0`):**
   - *Giả thuyết:* tăng gấp đôi số ảnh synthetic ban ngày sạch (97 vs 47) để tăng đa dạng `person` và mở khóa backbone (`freeze=0`) để mạng thích nghi sâu hơn với góc nhìn camera hành trình thật.
   - *Kết quả:* AP50 thật đạt **58.3** (`car` 75.3, `person` 41.3); Precision cao nhất (**80.6%**) nhưng Recall tụt còn **60.3%**.
   - *Phân tích & quyết định:* với chỉ 30 ảnh thật gốc, mở khóa toàn bộ backbone (`freeze=0`) khiến mạng overfit vào tập train (`mAP50` tập train lên 0.993) và giảm khả năng tổng quát hóa sang ảnh thật mới so với `freeze=10`. Lượt cuối quay lại `freeze=10` trên nền `exp6` và giải quyết trực tiếp điểm yếu của `person`.

8. **`exp8_clear47_hist640` (từ nền `exp6_clear47_fda640` với `freeze=10`, 120 thật + 47 synth trời quang sạch + 47 bản sao offline `style="hist"` kèm `paste_person=2` lên `apply_to="synth"`, `mosaic=0.25`, `imgsz=640`, `iterations=800`):**
   - *Giả thuyết:* thay FDA bằng khớp lược đồ màu (`style="hist"`) để loại bỏ quầng màu giả, dán thêm 0–2 người đi bộ cỡ nhỏ lên chính nền đường synthetic thoáng (tránh dán đè lên xe lớn như `r061_c2`), và giảm `mosaic` về `0.25` để giữ rõ hình thái người nhỏ.
   - *Kết quả:* AP50 thật bứt phá mạnh lên **65.2** (**+15.4 điểm AP50** so với `real_only` và +5.2 so với `exp6`); `car` đạt **78.8** (+14.5), `person` tăng nhảy vọt lên **51.5** (+16.2 so với `real_only`, +9.7 so với `exp6`), Recall **68.7%** và Precision **76.3%**.
   - *Soát ảnh:* `results/exp8_clear47_hist640_augmented.jpg` cho thấy `style="hist"` tái tạo ánh sáng nắng gắt và bóng đổ sâu trên mặt đường giống ảnh thật hơn hẳn FDA, không có quầng màu tần số thấp; `results/exp8_clear47_hist640_batch.jpg` xác nhận các người đi bộ dán thêm (`train-s-03-0057_c1`) nằm gọn gàng trên lề đường thoáng với box chính xác. Trên `results/exp8_clear47_hist640_misses.jpg`, `r011` và `r024` không còn nằm trong nhóm 6 ảnh bỏ sót nhiều nhất, còn `r015` và `r026` bắt thêm được nhiều người đi bộ nhỏ trong bóng râm và xe ở xa.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.8 | 64.3 | 35.3 | 57.3 | 73.5 | 86.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.6 | 49.8 | 15.4 | 28.2 | 92.5 | 99.8 |
| exp8_clear47_hist640 | 120+47+47 | 800 | 640 | 10 | 65.2 | 78.8 | 51.5 | 68.7 | 76.3 | 97.3 |
| exp6_clear47_fda640 | 120+47+47 | 800 | 640 | 10 | 60.0 | 78.3 | 41.8 | 64.9 | 75.2 | 96.8 |
| exp3_simple_aug | 90+90+0 | 400 | 480 | 10 | 58.5 | 72.9 | 44.1 | 62.6 | 75.2 | 98.8 |
| exp7_day97_640_f0 | 90+97+0 | 800 | 640 | 0 | 58.3 | 75.3 | 41.3 | 60.3 | 80.6 | 98.6 |
| exp4_adv_mosaic | 90+90+0 | 400 | 480 | 10 | 58.2 | 74.4 | 42.1 | 64.1 | 77.8 | 99.2 |
| exp5_offline_paste | 90+90+60 | 400 | 480 | 10 | 57.4 | 73.7 | 41.0 | 64.9 | 70.8 | 99.6 |
| exp2_synth_day90 | 90+90+0 | 400 | 480 | 10 | 52.2 | 69.2 | 35.3 | 58.8 | 73.3 | 99.1 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 45.3 | 69.8 | 20.8 | 53.4 | 79.5 | 99.8 |

**Cấu hình được chọn:** `exp8_clear47_hist640` (`experiments/exp8_clear47_hist640.json`), đạt **65.2 điểm AP50** trên tập `test_real` — cải thiện **+15.4 điểm AP50** so với baseline `real_only` (49.8), đồng thời tăng mạnh ở cả hai lớp (`car`: 64.3 → 78.8 [+14.5]; `person`: 35.3 → 51.5 [+16.2]), Recall tăng từ 57.3% lên 68.7% và Precision tăng từ 73.5% lên 76.3%, trong khi vẫn giữ **97.3 AP50** trên `test_synth`. Kết quả khẳng định việc thu hẹp domain gap hiệu quả đòi hỏi phối hợp đồng bộ bốn yếu tố: (1) lọc chặt dữ liệu synthetic sát miền mục tiêu (ban ngày trời quang, loại cảnh xe buýt chắn đường và box lỗi qua `synth_exclude.txt`), (2) đồng bộ màu sắc bằng `histogram matching` kèm dán thêm `person` cỡ nhỏ trên nền synthetic thoáng, (3) kết hợp augmentation online vừa phải (`fliplr`, `hsv`, `translate`, `scale`, `mosaic=0.25`) và giữ `freeze=10` để bảo toàn đặc trưng nền COCO, và (4) nâng độ phân giải `imgsz=640` cùng 800 bước để phát hiện vật thể nhỏ.

**Giới hạn của bằng chứng:** việc đánh giá và lựa chọn cấu hình qua 8 lượt thử nghiệm liên tiếp trên cùng một tập `test_real` chỉ gồm **24 ảnh** (105 `car` và đặc biệt chỉ có **26 `person`**) tiềm ẩn hai rủi ro thống kê lớn: thứ nhất là **sai số mẫu cao**, chỉ cần mô hình bắt đúng hoặc bỏ sót thêm 1–2 người đi bộ đã có thể làm `person` AP50 dao động 3–4 điểm; thứ hai là **thiên lệch lựa chọn (selection bias / overfitting gián tiếp lên tập so sánh)** khi các quyết định tinh chỉnh siêu tham số đều bám theo điểm số của 24 ảnh này. Ngoài ra, toàn bộ các lượt đều chạy ở một seed duy nhất (`seed=0`), và cả tập `real_train` lẫn CARLA đều thiếu mẫu phủ định là người đi xe đạp nên mô hình vẫn dễ phát sinh dự đoán dương tính giả cho người đi xe đạp khi gặp bối cảnh mới ngoài 24 ảnh thật này; hiệu quả thực sự cần được kiểm chứng thêm trên tập chấm riêng độc lập và lặp nhiều seed.
