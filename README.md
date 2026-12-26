# listest-lab

Ước lượng danh sách k ứng viên (k-list estimation): bộ ước lượng xuất ra
k ứng viên cho tham số θ, mất mát là bình phương khoảng cách từ θ tới
ứng viên gần nhất. Lab tính rủi ro Bayes exact bằng số học Fraction trên
các mô hình rời rạc nhỏ có mơ hồ (alias), đối chiếu oracle danh sách tối
ưu với các chiến lược ngây thơ và các cận dưới kiểu cổ điển. Thư viện
chuẩn Python thuần, không phụ thuộc ngoài.

Nguồn cảm hứng: Neri Merhav, *Lower Bounds for List Estimation*,
arXiv:2612.38721 (nộp 23/12/2026). Lab chỉ đọc abstract; hình thức hoá
dưới đây là của lab, không tái lập chứng minh Chazan–Zakai–Ziv, Van
Trees hay minimax cục bộ của tác giả.

## Hình thức hoá

θ rời rạc trên lưới hữu hạn, prior hữu tỉ, kênh quan sát hữu tỉ. Danh
sách oracle cho một posterior được tính bằng quy hoạch động trên các ô
liên tục của support đã sắp xếp (ứng viên tối ưu của một ô là trung bình
posterior với mất mát bình phương, trung vị với mất mát tuyệt đối), mọi
số exact Fraction. Ba kênh: **alias** (Y = θ mod m, có thể lật residue
với xác suất p), **lock-or-guess** (Y = θ với xác suất 1−p, ngược lại Y
đều trên mọi giá trị — máy thu hoặc khoá được hoặc đoán mù), và **CRT**
(nhiều residue theo các mô-đun nguyên tố cùng nhau). Ngoài ra: phân bổ
lưới trên [0,1]^d theo chiều, hằng số lượng tử Gaussian D_k bằng lặp
Lloyd–Max (float), cận pigeonhole cho alias cách đều, và bản "cấy ghép"
rời rạc của cận entropy-power.

## Phát hiện chính (benchmark 10 bảng, ~28 giây)

- **Quan sát residue gần như vô ích ở k cố định; danh sách mới là thứ
  quyết định**: n=64 sạch, rủi ro k=1 đi 341,25 (m=1, không quan sát)
  → 341 (m=2) → 340 (m=4) → 336 (m=8) → 320 (m=16) → 256 (m=32) → 0
  (m=64). Ở k=4: 21,25 / 21 / 20 / 16 / 0. Biết θ mod 8 gần như không
  giảm MSE của một ước lượng duy nhất, vì các alias còn lại cách nhau
  đúng bằng phần thông tin đã biết. Rủi ro bằng 0 **đúng khi k·m ≥ n**
  (kiểm mọi m, k lũy thừa của 2): danh sách và độ phân giải residue
  thay thế nhau theo tích.
- **Vách đá tại k = số alias**: kênh alias n=64, m=8 (8 alias cách 8):
  rủi ro oracle k=1..8 là 336 / 80 / 36 / 16 / 12 / 8 / 4 / 0. Tỉ lệ
  giảm lớn nhất ở những ứng viên đầu, nhưng chỉ ứng viên thứ 8 mới
  xoá sạch mơ hồ.
- **Ứng viên phải nằm giữa các alias, không nằm trên alias**: chiến lược
  top-k posterior / lấy k lift đầu tiên của residue tốn 1120 / 728 /
  240 tại k=1/2/4 so oracle 336 / 80 / 16 — tệ gấp 15 lần tại k=4.
  Giới hạn ứng viên trên support (oracle bị giới hạn) tốn đúng gấp đôi
  oracle tự do tại k=4..7 (32 so 16 tại k=4). Lloyd (k-means) khởi tạo
  theo quantile chạm oracle trên kênh này mọi k.
- **Cận pigeonhole yếu ở k nhỏ, sắc dần**: một ứng viên nằm trong
  khoảng <m/2 của tối đa một alias nên rủi ro ≥ (A−k)/A · m²/4. Tại
  A=8, m=8 cận cho 14 / 12 / 10 / 8 / 6 / 4 / 2 so oracle
  336 / 80 / 36 / 16 / 12 / 8 / 4: chỉ 4,2% của oracle tại k=1, đúng
  50% tại k=4..7. Cận đếm alias bị bỏ sót nhưng không thấy chúng ở xa
  bao nhiêu — đúng chỗ cận kiểu kiểm định giả thuyết cần hình học
  lưới.
- **Danh sách xoá ngưỡng thay vì chỉ dịch ngưỡng**: kênh lock-or-guess
  n=32 (phương sai prior 85,25): k=1 vượt nửa phương sai prior tại
  p≈0,30 và đạt 63,94 tại p=1/2; k=2 tại p=1/2 chỉ 13,28 và ngay cả
  p=1 (mất khoá hoàn toàn) cũng chỉ 21,25 — không bao giờ chạm nửa
  phương sai prior. k=4 tại p=1/2: 2,87. Đây là bản rời rạc của hiệu
  ứng ngưỡng mà abstract mô tả: danh sách đẩy ngưỡng xuống SNR thấp
  hơn, ở đây đẩy hẳn ra ngoài miền p∈[0,1].
- **Nhiễu residue làm danh sách đầy đủ mong manh nhất theo tỉ lệ**:
  alias n=64, m=8, p lật 0→0,9: k=1 chỉ 336→341,25 (+1,6%), k=4
  16→21,25 (+33%), k=8 từ 0 lên 5,20. Danh sách vừa đủ phủ alias sạch
  không còn dư địa cho alias lạ.
- **Hằng số Gaussian D_k tiến chậm tới thang k⁻²**: D_1..D_16 bằng
  1 / 0,36338 (=1−2/π exact) / 0,19017 / 0,11748 / … / 0,00950;
  k²D_k tăng đơn điệu 1 → 1,45 → 1,88 → 2,21 (k=8) → 2,43 (k=16),
  còn xa hằng số Panter–Dite √3π/2≈2,72. Cận dạng σ²/k² vì thế lỏng
  gấp k²D_k lần trong mô hình vị trí Gaussian — đúng vai trò của D_k
  trong cận minimax cục bộ D_k/J_1 của abstract.
- **Chiều d giết danh sách theo k^(−2/d)**: phân bổ lưới tối ưu trên
  [0,1]^d exact: tại k=16 rủi ro d=1..4 là 1/3072 / 1/96 / 3/64 /
  1/12; tại k=64, d=4 phân bổ tốt nhất là (2,3,3,3) dùng 54/64 điểm,
  rủi ro 7/144. Lưới lập phương r^d cho đúng (d/12)·k^(−2/d).
- **CRT: thêm mô-đun không giảm rủi ro k=1 bao nhiêu**: n=60, moduli
  [4] → 298,7; [6] → 297; [4,3] → 288; [6,5] → 225 (k=2 về 0);
  [4,3,5] → 0. Số alias giảm nhưng khoảng cách alias tăng tương ứng,
  phương sai alias ≈ n²/12 gần như không đổi cho tới khi alias còn
  rất ít.
- **Mất mát khác nhau chọn danh sách khác nhau**: posterior hai mode
  {0:4, 2:1, 10:1, 12:4}/10, k=2: bình phương chọn (2/5, 58/5) rủi ro
  16/25; tuyệt đối chọn (0, 12) rủi ro 2/5; phủ ε=1 chọn (1, 11) phủ
  hết. Trên alias, phủ ε=3 với k=2 bỏ sót 3/4 khối lượng, ε=4 bỏ sót
  1/2, k=4 phủ hết.
- **Cận entropy-power không cấy ghép được sang entropy rời rạc**:
  (1/(2πe))·2^(2(H−log₂k)) với H entropy rời rạc không hiệp biến theo
  thang đo: 8 alias cách s có H=3 bit mọi s, cận cố định 3,7472 trong
  khi rủi ro exact là 336 (s=8), 21/4 (s=1), 21/400 (s=1/10) — vi phạm
  từ s=1/2. Khối điểm H=0 rủi ro 0 nhưng cận cho 0,0585. Cận gốc cần
  entropy vi phân của posterior liên tục.
- **Prior lệch, chi phí danh sách, ngẫu nhiên hoá**: prior hình học
  trên alias giảm rủi ro k=1 từ 84 xuống 27,97 (32/4); chi phí λ mỗi
  ứng viên trên kênh 64/8: k tối ưu nhảy 8 → 4 → 4 → 2 → 1 khi
  λ=1/4/16/64/256 (không có k=3,5,6,7 tối ưu ở các λ này); census 45
  danh sách lưới nguyên, mọi trộn 50/50 hai danh sách đều không thắng
  danh sách tốt nhất — ngẫu nhiên hoá không giúp rủi ro Bayes.

## Chạy

    python3 -m unittest discover -s tests   # 25 test
    python3 -m benchmarks.bench             # 10 bảng

## Giới hạn

Chỉ kiểm cơ chế trên mô hình rời rạc nhỏ và lượng tử Gaussian một
chiều; không tái lập cận CZZ/Van Trees/minimax của bài báo, không có
ước lượng tần số liên tục, Fisher information hay giới hạn tiệm cận.
D_k là số float từ lưới Simpson + Lloyd–Max (đối chiếu D_2 = 1−2/π).
Hướng mở: đọc toàn văn đối chiếu dạng cận CZZ danh sách, kênh tần số
có mơ hồ pha liên tục, danh sách thích ứng hai vòng quan sát, mất mát
tổng quát minimax vài điểm kiểm tra, lượng tử vector d=2 tối ưu thật
(lục giác) so phân bổ lưới.

## English summary

Exact small-model lab for k-list estimation (squared distance to the
nearest of k candidates), inspired by arXiv:2612.38721 (abstract only).
Oracle lists by DP over contiguous posterior cells with Fraction
arithmetic. Findings: residue observations barely reduce single-estimate
MSE at fixed k (341.25 → 336 for mod-8 at n=64) while risk is exactly
zero iff k·m ≥ n; top-k/lift lists cost 15× the oracle at k=4 because
candidates must sit between aliases; a pigeonhole lower bound reaches
only 4.2% of the oracle at k=1 but exactly 50% for k≥4; lists eliminate
the lock-or-guess threshold entirely (k=2 never reaches half the prior
variance even at p=1); Gaussian D_k has k²D_k rising 1 → 2.43 by k=16,
well below the Panter–Dite constant; grid allocation on [0,1]^d follows
k^(−2/d); and the entropy-power bound does not transplant to discrete
entropy (not scale-covariant). 25 tests, 10 benchmark tables, standard
library only.
