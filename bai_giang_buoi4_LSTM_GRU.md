# BÀI GIẢNG BUỔI 4: LSTM VÀ GRU

**Học phần:** Deep Learning trong NLP
**Buổi trước:** Buổi 3 — Recurrent Neural Network (RNN), BPTT, Vanishing Gradient
**Buổi tiếp theo:** Buổi 5 — Attention Mechanism và Transformer

---

## I. MỤC TIÊU BÀI HỌC

### 1.1 Về kiến thức 

1. **Phân tích** được cơ chế gating trong LSTM như một giải pháp có chủ ý và có nguyên tắc cho vấn đề vanishing gradient — không phải một sửa chữa kỹ thuật tùy tiện mà là một thiết kế kiến trúc dựa trên lý luận về luồng thông tin.
2. **Trình bày** đầy đủ và chính xác công thức toán học của tất cả các thành phần trong LSTM cell: forget gate, input gate, output gate, cell state, và hidden state — bao gồm cả lý do chọn các hàm activation cụ thể ($\sigma$ vs $\tanh$).
3. **Giải thích** tại sao cell state trong LSTM giải quyết được vanishing gradient theo nghĩa kỹ thuật — thông qua phân tích luồng gradient qua "constant error carousel."
4. **Mô tả** kiến trúc GRU như một sự đơn giản hóa có cơ sở của LSTM, phân tích hai gates (update gate, reset gate) và sự thống nhất của chúng với ba gates của LSTM.
5. **So sánh** hệ thống ba kiến trúc RNN – LSTM – GRU theo nhiều tiêu chí: khả năng học long-range dependency, số tham số, tốc độ, và hiệu năng thực nghiệm.

### 1.2 Về kỹ năng 

1. Xây dựng và huấn luyện mô hình BiLSTM cho bài toán Named Entity Recognition (NER) với BIO tagging scheme bằng PyTorch.
2. So sánh thực nghiệm RNN vs LSTM trên cùng bài toán, giải thích sự khác biệt về kết quả.
3. Đọc hiểu và triển khai code LSTM/GRU từ tài liệu chính thức và paper nghiên cứu.

### 1.3 Về thái độ 

1. Nhận thức rằng mỗi kiến trúc (Vanilla RNN → LSTM → GRU → Transformer) là một **bước tiến logic** trong lịch sử — mỗi thiết kế mới giải quyết một vấn đề cụ thể của thiết kế trước. Lịch sử AI là lịch sử của các giải pháp kỹ thuật được xây dựng trên nền tảng hiểu biết lý thuyết.
2. Tư duy phê phán: không phải kiến trúc phức tạp hơn là tốt hơn. GRU với ít tham số hơn LSTM có thể phù hợp hơn trong nhiều tình huống thực tế.

---

## II. ÔN TẬP NHANH RNN VÀ VẤN ĐỀ PHỤ THUỘC DÀI HẠN

*[Phần này dành khoảng 15 phút đầu buổi để kết nối kiến thức từ Buổi 3]*

### 2.1 Nhắc lại kiến trúc Vanilla RNN

Công thức cập nhật của Vanilla RNN tại bước thời gian $t$:

$$
\mathbf{h}_t = \tanh\left(\mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{W}_{xh} \mathbf{x}_t + \mathbf{b}_h\right)
$$

Trong đó tất cả bộ tham số $\{\mathbf{W}_{hh}, \mathbf{W}_{xh}, \mathbf{b}_h\}$ được **chia sẻ** qua tất cả các bước thời gian. Đây vừa là ưu điểm (ít tham số, generalize theo độ dài) vừa là nguồn gốc của vấn đề gradient.

### 2.2 Vấn đề Vanishing Gradient — Nhắc lại cốt lõi

Khi lan truyền gradient ngược qua $k$ bước thời gian (BPTT), ta nhận được tích ma trận:

$$
\frac{\partial \mathbf{h}_{t+k}}{\partial \mathbf{h}_t} = \prod_{j=1}^{k} \frac{\partial \mathbf{h}_{t+j}}{\partial \mathbf{h}_{t+j-1}} = \prod_{j=1}^{k} \mathbf{W}_{hh}^T \cdot \text{diag}\left(\tanh'\left(\mathbf{a}_{t+j-1}\right)\right)
$$

Vì $|\tanh'(x)| \leq 1$ và thường rất nhỏ ở vùng bão hòa, **mỗi bước nhân thêm một hệ số $< 1$**. Sau $k$ bước:

$$
\left\|\frac{\partial \mathbf{h}_{t+k}}{\partial \mathbf{h}_t}\right\| \approx \left(\gamma \cdot \lambda_{\max}(\mathbf{W}_{hh})\right)^k
$$

Nếu $\gamma \cdot \lambda_{\max} < 1$: gradient $\to 0$ theo hàm mũ — **vanishing**.
Nếu $\gamma \cdot \lambda_{\max} > 1$: gradient $\to \infty$ theo hàm mũ — **exploding**.

**Hậu quả thực tiễn:** Vanilla RNN chỉ có thể học phụ thuộc ngắn (short-range dependencies). Với chuỗi dài hơn ~10–20 bước, gradient từ cuối chuỗi không đủ mạnh để cập nhật tham số ảnh hưởng đến đầu chuỗi.

### 2.3 Tại sao không thể giải quyết đơn giản?

Người ta đã thử nhiều cách để giải quyết vanishing gradient trong RNN mà không thay đổi kiến trúc cơ bản:

- **Gradient clipping:** Giải quyết được **exploding** gradient, nhưng **không** giải quyết được **vanishing** gradient — vì clipping chỉ giảm gradient lớn, không khuếch đại gradient nhỏ.
- **Khởi tạo $\mathbf{W}_{hh}$ là ma trận đơn vị (identity initialization):** Trì hoãn vấn đề nhưng không giải quyết triệt để.
- **Dùng ReLU thay vì $\tanh$:** Giảm bão hòa nhưng gây exploding gradient nghiêm trọng hơn khi $\mathbf{W}_{hh}$ có eigenvalue $> 1$.

**Kết luận:** Không thể giải quyết triệt để vanishing gradient **mà không thay đổi kiến trúc cơ bản**. Cần một cơ chế mới để kiểm soát luồng thông tin và gradient — đó là nhu cầu dẫn đến LSTM.

---

## III. ĐỘNG LỰC RA ĐỜI CỦA LSTM

### 3.1 Ý tưởng "Cell State" — Đường cao tốc thông tin

Hochreiter & Schmidhuber (1997) đặt ra câu hỏi căn bản: **Làm thế nào để thông tin quan trọng từ đầu chuỗi vẫn có thể được truy cập sau nhiều bước, mà không bị suy giảm theo hàm mũ?**

Câu trả lời của họ có tính thiên tài trong sự đơn giản: **Tạo ra một "đường truyền thông tin" riêng biệt** — gọi là **cell state** $\mathbf{C}_t$ — chạy song song với hidden state $\mathbf{h}_t$, nhưng được thiết kế đặc biệt để thông tin chảy qua mà **không bị nhân với ma trận trọng số nhiều lần liên tiếp**.

**Trực giác hình học:** Hãy tưởng tượng hai làn đường trên một con phố:

- **Làn đường thường (Hidden State $\mathbf{h}_t$):** Xe cộ phải dừng lại ở nhiều ngã tư, xử lý thông tin mới tại mỗi giao lộ — tương ứng với phép nhân và biến đổi phi tuyến $\tanh$.
- **Làn đường cao tốc (Cell State $\mathbf{C}_t$):** Xe chạy thẳng với rất ít điểm dừng, chỉ cộng thêm thông tin mới hoặc bỏ bớt thông tin cũ theo cách có kiểm soát — tương ứng với các phép **cộng** (addition) thay vì nhân ma trận.

Đây là ý tưởng mà Hochreiter gọi là **"Constant Error Carousel" (CEC)**: một vòng xoay không đổi cho phép gradient chảy qua mà không suy giảm.

### 3.2 Cơ chế kiểm soát dòng thông tin — Gates

Nhưng nếu cell state chỉ là "đường cao tốc" không kiểm soát, thông tin sẽ tích lũy vô hạn và không bao giờ được xóa — cũng là vấn đề. LSTM giải quyết điều này bằng **cơ chế cổng (gating mechanism)**: các "van" có thể mở hoặc đóng có chọn lọc để quyết định:

1. **Thông tin nào từ quá khứ cần bị quên đi?** → Forget Gate
2. **Thông tin mới nào từ input hiện tại cần được thêm vào?** → Input Gate
3. **Thông tin nào từ cell state cần được đưa ra ngoài?** → Output Gate

Mỗi gate là một vector có giá trị trong $(0, 1)$ — được tính từ sigmoid function. Giá trị gần 0 có nghĩa "đóng cổng" (chặn thông tin), giá trị gần 1 có nghĩa "mở cổng" (cho thông tin qua).

**Điểm then chốt về mặt tính toán:** Các gates **được học từ dữ liệu** — mô hình tự học cách mở/đóng mỗi gate tùy theo ngữ cảnh cụ thể, thay vì được thiết kế cứng nhắc bởi người dùng.

---

## IV. KIẾN TRÚC LSTM CHI TIẾT

### 4.1 Cấu trúc tổng thể của một LSTM Cell

Một LSTM cell tại bước thời gian $t$ nhận vào:

- $\mathbf{x}_t \in \mathbb{R}^{d_e}$: input vector (embedding của token hiện tại)
- $\mathbf{h}_{t-1} \in \mathbb{R}^{d_h}$: hidden state từ bước trước
- $\mathbf{C}_{t-1} \in \mathbb{R}^{d_h}$: cell state từ bước trước

Và tạo ra:

- $\mathbf{h}_t \in \mathbb{R}^{d_h}$: hidden state mới
- $\mathbf{C}_t \in \mathbb{R}^{d_h}$: cell state mới

**Sơ đồ cấu trúc LSTM Cell (mô tả dạng text):**

```
                    ┌──────────────────────────────────────────────────┐
                    │                  LSTM CELL                        │
                    │                                                    │
C_{t-1} ───────────┼──→ [×f_t] ───────────────────→ [+] ──→ C_t ────→│──→ C_t
                    │              ↑                   ↑                │
                    │         [Forget Gate]       [i_t × g_t]           │
                    │              │                   │                │
[h_{t-1}, x_t] ───→│──────────────┼───────────────────┼───────────────→│
                    │              │         ↑          │       ↑        │
                    │              │    [Input Gate] [Candidate]│        │
                    │              │                            │        │
                    │                                    [Output Gate]   │
                    │                                           │        │
                    │                                    C_t → tanh → × │──→ h_t
                    └──────────────────────────────────────────────────┘
```

### 4.2 Các Cổng (Gates) — Phân tích Chi tiết

Để viết công thức ngắn gọn, ta định nghĩa vector kết hợp:

$$
\tilde{\mathbf{z}} = \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} \in \mathbb{R}^{d_h + d_e}
$$

#### 4.2.1 Forget Gate ($\mathbf{f}_t$) — Cổng Quên

$$
\boxed{\mathbf{f}_t = \sigma\left(\mathbf{W}_f \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_f\right)}
$$

- $\mathbf{W}_f \in \mathbb{R}^{d_h \times (d_h + d_e)}$: ma trận trọng số của forget gate
- $\mathbf{b}_f \in \mathbb{R}^{d_h}$: bias của forget gate
- $\sigma$: sigmoid function, đảm bảo $\mathbf{f}_t \in (0, 1)^{d_h}$

**Chức năng:** $\mathbf{f}_t$ là một vector "bộ lọc" áp lên cell state cũ $\mathbf{C}_{t-1}$. Nhân từng phần tử (element-wise): $\mathbf{f}_t \odot \mathbf{C}_{t-1}$.

- $f_{t,i} \approx 0$: "Quên" thông tin ở chiều $i$ của cell state — xóa thông tin cũ không còn cần thiết.
- $f_{t,i} \approx 1$: "Giữ" thông tin ở chiều $i$ của cell state — bảo tồn thông tin quan trọng.

**Ví dụ ngôn ngữ học:** Khi mô hình đang xử lý một đoạn văn và gặp dấu chấm hết câu (kết thúc ý), forget gate sẽ học cách "quên" chủ ngữ của câu vừa kết thúc (không còn cần theo dõi "agreement" với động từ nữa), nhường chỗ cho chủ ngữ của câu tiếp theo.

#### 4.2.2 Input Gate ($\mathbf{i}_t$) — Cổng Đầu Vào

$$
\boxed{\mathbf{i}_t = \sigma\left(\mathbf{W}_i \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_i\right)}
$$

$$
\boxed{\tilde{\mathbf{C}}_t = \tanh\left(\mathbf{W}_C \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_C\right)}
$$

- $\mathbf{i}_t \in (0, 1)^{d_h}$: "bộ lọc" quyết định **bao nhiêu** thông tin mới được thêm vào
- $\tilde{\mathbf{C}}_t \in (-1, 1)^{d_h}$: "ứng cử viên" cho cell state mới — **nội dung** thông tin mới
- $\tanh$ cho $\tilde{\mathbf{C}}_t$: đảm bảo giá trị trong $(-1, 1)$, có thể mang thông tin cả tích cực lẫn tiêu cực

**Tại sao cần cả $\mathbf{i}_t$ và $\tilde{\mathbf{C}}_t$ riêng biệt?** Đây là sự phân ly giữa hai câu hỏi: (1) "Thông tin mới nào tồn tại từ input hiện tại?" (câu trả lời là $\tilde{\mathbf{C}}_t$) và (2) "Bao nhiêu trong số đó thực sự quan trọng để lưu vào cell state?" (câu trả lời là $\mathbf{i}_t$). Sự phân ly này tăng tính biểu đạt cho mô hình.

**Ví dụ ngôn ngữ học:** Khi gặp từ "đột nhiên" trong một câu chuyện, input gate sẽ học cách thêm thông tin "có sự kiện bất ngờ sắp xảy ra" vào cell state, trong khi thông tin về cú pháp bình thường vẫn tiếp tục được truyền.

#### 4.2.3 Cập nhật Cell State ($\mathbf{C}_t$)

$$
\boxed{\mathbf{C}_t = \mathbf{f}_t \odot \mathbf{C}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{C}}_t}
$$

Đây là **phương trình trung tâm** của LSTM. Nó thực hiện hai việc đồng thời:

1. **Xóa bớt:** $\mathbf{f}_t \odot \mathbf{C}_{t-1}$ — giữ lại phần thông tin cũ mà forget gate cho phép.
2. **Thêm vào:** $\mathbf{i}_t \odot \tilde{\mathbf{C}}_t$ — thêm vào phần thông tin mới mà input gate lựa chọn.

**Đây là nơi gradient "sống":** Phép cộng (+) không bị saturate và không nhân gradient với một hệ số nhỏ — đây là cốt lõi tại sao LSTM giải quyết được vanishing gradient (sẽ phân tích kỹ ở Phần 4.5).

#### 4.2.4 Output Gate ($\mathbf{o}_t$) — Cổng Đầu Ra

$$
\boxed{\mathbf{o}_t = \sigma\left(\mathbf{W}_o \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_o\right)}
$$

$$
\boxed{\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{C}_t)}
$$

- $\mathbf{o}_t \in (0, 1)^{d_h}$: "bộ lọc" quyết định **phần nào** của cell state được lộ ra ngoài qua hidden state
- $\tanh(\mathbf{C}_t)$: đưa cell state về dạng có thể diễn giải (bounded trong $(-1, 1)$)

**Phân ly quan trọng:** Cell state $\mathbf{C}_t$ là **bộ nhớ nội tại (internal memory)** — nó lưu trữ thông tin dài hạn nhưng không trực tiếp "nhìn thấy" từ bên ngoài. Hidden state $\mathbf{h}_t$ là **thông tin được phép tiết lộ (exposed information)** — chỉ là một phần được lọc của cell state, phù hợp với nhu cầu của bước hiện tại.

**Ví dụ ngôn ngữ học:** Cell state có thể đang lưu trữ thông tin "chủ ngữ là số nhiều, giống cái, người thứ ba." Output gate sẽ chỉ "lộ" phần thông tin cần thiết cho bước tiếp theo — ví dụ khi dự đoán từ tiếp theo là động từ, cần lộ thông tin số nhưng không cần lộ thông tin giống.

### 4.3 Tóm tắt tất cả công thức LSTM

Dưới đây là hệ thống đầy đủ 6 phương trình của LSTM cell, theo thứ tự tính toán:

$$
\mathbf{f}_t = \sigma\left(\mathbf{W}_f \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_f\right) \quad \text{(1) Forget Gate}
$$

$$
\mathbf{i}_t = \sigma\left(\mathbf{W}_i \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_i\right) \quad \text{(2) Input Gate}
$$

$$
\tilde{\mathbf{C}}_t = \tanh\left(\mathbf{W}_C \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_C\right) \quad \text{(3) Candidate Cell State}
$$

$$
\mathbf{C}_t = \mathbf{f}_t \odot \mathbf{C}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{C}}_t \quad \text{(4) Cell State Update}
$$

$$
\mathbf{o}_t = \sigma\left(\mathbf{W}_o \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_o\right) \quad \text{(5) Output Gate}
$$

$$
\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{C}_t) \quad \text{(6) Hidden State Output}
$$

**Tổng số tham số của LSTM:**

Mỗi trong 4 ma trận trọng số ($\mathbf{W}_f, \mathbf{W}_i, \mathbf{W}_C, \mathbf{W}_o$) có kích thước $d_h \times (d_h + d_e)$, mỗi bias vector có $d_h$ phần tử:

$$
N_{\text{LSTM}} = 4 \times \left[d_h \times (d_h + d_e) + d_h\right] = 4 \times d_h \times (d_h + d_e + 1)
$$

So sánh: Vanilla RNN chỉ có $d_h \times (d_h + d_e) + d_h$ tham số — LSTM có **nhiều hơn 4 lần**. Đây là cái giá phải trả cho khả năng học long-range dependency.

### 4.4 Vai trò của Cell State — Phân tích sâu

Cell state $\mathbf{C}_t$ không phải là "hidden state phụ" — nó là **cơ chế cốt lõi** của LSTM, và là điểm khác biệt hoàn toàn với Vanilla RNN.

**Ba vai trò của cell state:**

**Vai trò 1 — Bộ nhớ dài hạn (Long-Term Memory):** Cell state có thể duy trì thông tin trong hàng trăm bước thời gian mà không suy giảm, miễn là forget gate giữ giá trị gần 1. Điều này là không thể với Vanilla RNN vì hidden state bị nhân với $\mathbf{W}_{hh}$ tại mỗi bước.

**Vai trò 2 — "Highway" cho gradient (Gradient Highway):** Như sẽ phân tích ở Phần 4.5, phép cộng trong công thức cập nhật cell state tạo ra một "đường thẳng" cho gradient chảy ngược mà không bị nhân với các hệ số nhỏ.

**Vai trò 3 — Phân tách bộ nhớ và output:** Cell state lưu trữ thông tin một cách "riêng tư" — không phải tất cả thông tin trong bộ nhớ đều phải được sử dụng ngay. Hidden state chỉ "trích xuất" phần cần thiết cho bước hiện tại thông qua output gate. Đây là một mô hình hóa tự nhiên hơn so với Vanilla RNN, nơi hidden state vừa là bộ nhớ vừa là output.

### 4.5 Phân tích luồng gradient qua Cell State

Đây là phần kỹ thuật quan trọng nhất để hiểu **tại sao LSTM giải quyết được vanishing gradient**.

**Gradient flow trong Vanilla RNN:**

$$
\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \mathbf{W}_{hh}^T \cdot \text{diag}\left(\tanh'\left(\mathbf{a}_{t-1}\right)\right)
$$

Mỗi bước nhân gradient với một ma trận. Qua $k$ bước, gradient phải đi qua tích $k$ ma trận → suy giảm hoặc bùng nổ theo hàm mũ.

**Gradient flow qua Cell State trong LSTM:**

Tính $\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}}$ từ công thức $\mathbf{C}_t = \mathbf{f}_t \odot \mathbf{C}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{C}}_t$:

$$
\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}} = \text{diag}(\mathbf{f}_t)
$$

Đây là **ma trận đường chéo** với các phần tử là giá trị forget gate $\mathbf{f}_t$. Điều này có nghĩa là:

1. **Không có phép nhân với ma trận $\mathbf{W}$ nào:** Gradient chảy qua cell state **không bị nhân với $\mathbf{W}_{hh}$** — nguồn gốc của vanishing gradient trong RNN.
2. **Gradient có thể bằng 1 khi forget gate = 1:** Nếu $\mathbf{f}_t = \mathbf{1}$ (mở hoàn toàn), gradient chảy nguyên vẹn — không bị suy giảm!
3. **Adaptive control:** Forget gate là **học được từ dữ liệu** — mô hình học cách duy trì gradient $\approx 1$ khi cần học long-range dependency.

**Chuỗi gradient qua $k$ bước cell state:**

$$
\frac{\partial \mathbf{C}_{t+k}}{\partial \mathbf{C}_t} = \prod_{j=1}^{k} \frac{\partial \mathbf{C}_{t+j}}{\partial \mathbf{C}_{t+j-1}} = \prod_{j=1}^{k} \text{diag}(\mathbf{f}_{t+j})
$$

Tích của $k$ ma trận đường chéo vẫn là ma trận đường chéo. Gradient tại chiều $i$ là:

$$
\left(\frac{\partial \mathcal{L}}{\partial \mathbf{C}_t}\right)_i \propto \prod_{j=1}^{k} f_{t+j, i}
$$

Nếu mô hình học được $f_{t+j,i} \approx 1$ cho tất cả $j$ → tích $\approx 1$ → **không vanishing!**

Đây chính là **"Constant Error Carousel"** của Hochreiter & Schmidhuber: khi forget gate duy trì giá trị 1, gradient "quay vòng" không đổi qua cell state, cho phép học phụ thuộc tùy ý dài.

> **Lưu ý học thuật:** Nói chính xác hơn, LSTM không "loại bỏ" vanishing gradient hoàn toàn — mà tạo ra một **cơ chế kiểm soát động (dynamic control mechanism)** để mô hình có thể học cách duy trì gradient khi cần. Với forget gate hoàn toàn đóng ($\mathbf{f}_t \approx 0$), gradient vẫn bị cắt — đây là cố ý, tương ứng với quyết định "quên" thông tin.

---

## V. BiLSTM (BIDIRECTIONAL LSTM)

### 5.1 Cơ chế hoạt động

Vanilla RNN và LSTM chỉ xử lý sequence theo một chiều: từ trái sang phải (past → present). Tại mỗi bước $t$, hidden state $\mathbf{h}_t$ chỉ chứa thông tin từ $w_1, w_2, \ldots, w_t$ — không có thông tin về $w_{t+1}, w_{t+2}, \ldots, w_T$.

Nhưng trong nhiều bài toán NLP, **ngữ cảnh phía sau** cũng quan trọng không kém phía trước. Xét ví dụ:

> "Anh **ấy** đang chạy với tốc độ cao trên đường."

Để hiểu đại từ "ấy" là danh từ giống đực, người dịch hoặc máy tính cần thông tin từ cả phía trước ("Anh") lẫn phía sau ("[không có thêm thông tin giới tính]"). Nhưng trong NER, ví dụ:

> "**Paris** là thủ đô của nước Pháp."

Để biết "Paris" là một địa danh (LOC), rất hữu ích khi biết các từ sau ("thủ đô", "nước Pháp") xác nhận đây là tên địa lý.

**BiLSTM (Bidirectional LSTM)** giải quyết bằng cách chạy **hai LSTM riêng biệt** trên cùng một sequence:

- LSTM xuôi (Forward LSTM): $\overrightarrow{\mathbf{h}}_t$ — xử lý từ $w_1$ đến $w_T$
- LSTM ngược (Backward LSTM): $\overleftarrow{\mathbf{h}}_t$ — xử lý từ $w_T$ đến $w_1$

Tại mỗi vị trí $t$, **nối (concatenate)** hai hidden states:

$$
\mathbf{h}_t^{\text{bi}} = \left[\overrightarrow{\mathbf{h}}_t ; \overleftarrow{\mathbf{h}}_t\right] \in \mathbb{R}^{2d_h}
$$

Kết quả: $\mathbf{h}_t^{\text{bi}}$ chứa thông tin từ **cả hai phía** của vị trí $t$ — đây là biểu diễn đầy đủ ngữ cảnh nhất có thể từ LSTM.

```
Forward LSTM:
x_1 → [→LSTM] → x_2 → [→LSTM] → x_3 → [→LSTM] → x_4 → [→LSTM] → x_5
         h→_1            h→_2            h→_3            h→_4            h→_5

Backward LSTM:
x_5 → [←LSTM] → x_4 → [←LSTM] → x_3 → [←LSTM] → x_2 → [←LSTM] → x_1
         h←_5            h←_4            h←_3            h←_2            h←_1

BiLSTM output:
h_1 = [h→_1; h←_1]   h_2 = [h→_2; h←_2]   ...   h_5 = [h→_5; h←_5]
```

**Lưu ý quan trọng:** Forward và Backward LSTM có **tham số độc lập** hoàn toàn. Tổng số tham số của BiLSTM là gấp đôi LSTM một chiều (cùng $d_h$).

### 5.2 Vì sao BiLSTM hữu ích trong NLP?

**Lý do kỹ thuật:** Biểu diễn $\mathbf{h}_t^{\text{bi}}$ của một token $w_t$ phụ thuộc vào toàn bộ chuỗi đầu vào — đây là **full-context representation** tốt nhất có thể từ kiến trúc RNN-based. Trong khi LSTM một chiều tại vị trí $t$ chỉ "nhìn thấy" context bên trái, BiLSTM nhìn thấy toàn bộ context.

**Ứng dụng đặc biệt hiệu quả:**

- **NER:** Nhãn của một token phụ thuộc cả vào các từ trước (xác định loại entity) và từ sau (xác nhận ranh giới entity).
- **POS Tagging:** POS của một từ đôi khi chỉ rõ khi biết cả hai phía.
- **Dependency Parsing:** Phân tích phụ thuộc cú pháp cần thông tin toàn cục về câu.
- **Relation Extraction:** Mối quan hệ giữa hai entity phụ thuộc vào toàn bộ ngữ cảnh giữa và xung quanh chúng.

### 5.3 Ứng dụng thực tế nổi bật

**BiLSTM-CRF** là kiến trúc chuẩn (de-facto standard) cho NER và sequence labeling trong giai đoạn 2016–2018, trước khi BERT xuất hiện. Kiến trúc: BiLSTM tạo ra biểu diễn ngữ cảnh → CRF layer áp đặt ràng buộc nhãn (ví dụ: I-PER phải theo sau B-PER) → đạt SOTA trên CoNLL-2003 benchmark.

**ELMo (Embeddings from Language Models)** — Peters et al. (2018) — là pre-trained BiLSTM language model tạo ra contextualized word embeddings. ELMo là bước đi trước BERT và là minh chứng mạnh mẽ nhất về sức mạnh của BiLSTM trước khi Transformer vượt trội.

---

## VI. GRU (GATED RECURRENT UNIT)

### 6.1 Động lực đơn giản hóa LSTM

LSTM giải quyết vanishing gradient nhưng đưa vào 4× tham số so với Vanilla RNN, và 3 gates riêng biệt với các phép tính phức tạp. Câu hỏi tự nhiên: **Liệu có thể đơn giản hóa LSTM mà không hy sinh quá nhiều khả năng biểu đạt?**

Cho et al. (2014) khi thiết kế kiến trúc Encoder-Decoder cho Machine Translation đã đề xuất **GRU (Gated Recurrent Unit)** — một phiên bản tinh gọn hơn với chỉ **hai gates** thay vì ba.

Ý tưởng cơ bản: **Hợp nhất** một số chức năng của các gates trong LSTM. Cụ thể:

- **Không có cell state riêng biệt:** GRU chỉ có hidden state $\mathbf{h}_t$ — không có $\mathbf{C}_t$ tách biệt.
- **Update Gate thay thế cả Forget Gate và Input Gate:** Một gate duy nhất quyết định cả "quên bao nhiêu" và "thêm bao nhiêu".
- **Reset Gate thay thế một phần vai trò của Output Gate:** Quyết định bao nhiêu thông tin từ hidden state cũ được dùng trong tính toán.

### 6.2 Kiến trúc GRU và Công thức Toán học

GRU tại bước thời gian $t$ nhận $\mathbf{x}_t$ và $\mathbf{h}_{t-1}$, tạo ra $\mathbf{h}_t$.

#### Update Gate ($\mathbf{z}_t$) — Cổng Cập Nhật

$$
\boxed{\mathbf{z}_t = \sigma\left(\mathbf{W}_z \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_z\right)}
$$

Update Gate kiểm soát **bao nhiêu thông tin từ hidden state cũ được giữ lại** và **bao nhiêu thông tin mới được thêm vào**. Đây là sự kết hợp của Forget Gate và Input Gate trong LSTM.

- $z_{t,i} \approx 1$: Giữ nguyên thông tin từ $\mathbf{h}_{t-1}$ ở chiều $i$ (tương tự forget gate mở).
- $z_{t,i} \approx 0$: Cập nhật hoàn toàn bằng thông tin mới (tương tự input gate mở).

#### Reset Gate ($\mathbf{r}_t$) — Cổng Đặt Lại

$$
\boxed{\mathbf{r}_t = \sigma\left(\mathbf{W}_r \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_r\right)}
$$

Reset Gate kiểm soát **bao nhiêu thông tin từ hidden state cũ được đưa vào tính toán candidate state**.

- $r_{t,i} \approx 0$: "Đặt lại" — gần như bỏ qua hidden state cũ, tính candidate state gần như chỉ từ input hiện tại. Hữu ích khi bắt đầu một context mới hoàn toàn khác.
- $r_{t,i} \approx 1$: Sử dụng đầy đủ hidden state cũ trong tính toán — tiếp tục dựa vào ngữ cảnh lịch sử.

#### Candidate Hidden State ($\tilde{\mathbf{h}}_t$)

$$
\boxed{\tilde{\mathbf{h}}_t = \tanh\left(\mathbf{W}_h \begin{bmatrix} \mathbf{r}_t \odot \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_h\right)}
$$

Reset gate $\mathbf{r}_t$ được áp dụng trực tiếp lên $\mathbf{h}_{t-1}$ **trước khi** đưa vào tính toán $\tilde{\mathbf{h}}_t$. Điều này cho phép mô hình "chọn lọc" những phần của lịch sử nào liên quan đến việc tính toán thông tin mới.

#### Cập nhật Hidden State ($\mathbf{h}_t$)

$$
\boxed{\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t + \mathbf{z}_t \odot \mathbf{h}_{t-1}}
$$

Đây là phương trình cập nhật cuối cùng — một **nội suy tuyến tính** (linear interpolation) giữa:

- Thông tin mới $\tilde{\mathbf{h}}_t$: với trọng số $(1 - \mathbf{z}_t)$
- Thông tin cũ $\mathbf{h}_{t-1}$: với trọng số $\mathbf{z}_t$

**Trực giác thiết kế:** Khi $\mathbf{z}_t = 1$: $\mathbf{h}_t = \mathbf{h}_{t-1}$ — giữ nguyên hoàn toàn, bỏ qua input mới. Khi $\mathbf{z}_t = 0$: $\mathbf{h}_t = \tilde{\mathbf{h}}_t$ — cập nhật hoàn toàn từ input mới. Và với các giá trị trung gian, GRU tự học cân bằng phù hợp.

### 6.3 So sánh GRU và LSTM — Chi tiết

**Về mặt kiến trúc:**

| Thành phần                 | LSTM                                         | GRU                                     |
| ---------------------------- | -------------------------------------------- | --------------------------------------- |
| **Cell state**         | Có ($\mathbf{C}_t$ riêng biệt)          | Không (chỉ$\mathbf{h}_t$)           |
| **Gates**              | 3 (Forget, Input, Output)                    | 2 (Update, Reset)                       |
| **Bộ nhớ dài hạn** | Trong$\mathbf{C}_t$                        | Trong$\mathbf{h}_t$ (qua Update Gate) |
| **Output**             | $\mathbf{h}_t$ (lọc từ $\mathbf{C}_t$) | $\mathbf{h}_t$ (trực tiếp)          |

**Về mặt tính toán:**

| Tiêu chí                                 | LSTM                         | GRU                           |
| ------------------------------------------ | ---------------------------- | ----------------------------- |
| **Số phép tính matrix-vector**    | 8 (4 gates × 2 vectors)     | 6 (3 operations × 2 vectors) |
| **Số tham số (với $d_e, d_h$)** | $4(d_h^2 + d_h d_e + d_h)$ | $3(d_h^2 + d_h d_e + d_h)$  |
| **Tốc độ training**               | Chậm hơn ~25–33%          | Nhanh hơn                    |
| **Bộ nhớ GPU**                     | Nhiều hơn                  | Ít hơn                      |

**Về hiệu năng thực nghiệm:**

Chung và nhiều nghiên cứu khác cho thấy: GRU và LSTM **thường cho kết quả tương đương** trên hầu hết các benchmark NLP. Không có winner rõ ràng trên toàn bộ bài toán:

- GRU đôi khi tốt hơn với **dataset nhỏ** (ít tham số → ít overfit).
- LSTM đôi khi tốt hơn với **chuỗi rất dài** hoặc **task phức tạp** đòi hỏi bộ nhớ tinh tế hơn.
- Trong thực tế, nên thử cả hai và chọn dựa trên validation performance.

---

## VII. SO SÁNH RNN – LSTM – GRU (BẢNG TỔNG HỢP)

| Tiêu chí                                | Vanilla RNN                                                | LSTM                                                                  | GRU                                                                                        |
| ----------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **Năm ra đời**                   | 1986 (Rumelhart) / 1990 (Elman)                            | 1997 (Hochreiter & Schmidhuber)                                       | 2014 (Cho et al.)                                                                          |
| **Cấu trúc cơ bản**             | Hidden state duy nhất, cập nhật tuyến tính +$\tanh$ | Cell state + Hidden state, 3 gates (Forget, Input, Output)            | Hidden state duy nhất, 2 gates (Update, Reset)                                            |
| **Bộ nhớ dài hạn**              | ❌ Yếu — vanishing gradient cản trở                    | ✅ Tốt — Cell state + Forget Gate cho phép nhớ hàng trăm bước | ✅ Tốt — Update Gate cho phép nhớ dài hạn (tuy kém LSTM một chút về lý thuyết) |
| **Vanishing Gradient**              | ❌ Nghiêm trọng                                          | ✅ Giải quyết tốt qua CEC                                          | ✅ Giải quyết tốt (cơ chế tương tự)                                                |
| **Exploding Gradient**              | ❌ Có (dùng gradient clipping)                           | ⚠️ Ít hơn, nhưng vẫn cần clipping                              | ⚠️ Ít hơn, nhưng vẫn cần clipping                                                   |
| **Số gates**                       | 0                                                          | 3                                                                     | 2                                                                                          |
| **Số tham số**                    | $d_h(d_h + d_e + 1) + d_o(d_h+1)$                        | $4d_h(d_h + d_e + 1) + d_o(d_h+1)$                                  | $3d_h(d_h + d_e + 1) + d_o(d_h+1)$                                                       |
| **Tốc độ training**              | ✅ Nhanh nhất                                             | ❌ Chậm nhất (~4× RNN)                                             | ⚠️ Trung bình (~3× RNN, nhanh hơn LSTM ~25–33%)                                      |
| **Bộ nhớ GPU**                    | ✅ Ít nhất                                               | ❌ Nhiều nhất (lưu cả$\mathbf{C}_t$)                            | ⚠️ Trung bình                                                                           |
| **Song song hóa**                  | ❌ Không (tuần tự theo thời gian)                      | ❌ Không (tuần tự theo thời gian)                                 | ❌ Không (tuần tự theo thời gian)                                                      |
| **Triển khai**                     | Đơn giản nhất                                          | Phức tạp nhất                                                      | Trung bình                                                                                |
| **Khả năng diễn giải**          | Trung bình                                                | Khó (cell state ẩn)                                                 | Dễ hơn LSTM một chút                                                                   |
| **Hiệu năng NLP benchmark**       | Kém nhất                                                 | Tốt nhất hoặc tương đương GRU                                 | Tốt, thường sánh ngang LSTM                                                            |
| **Phù hợp khi**                   | Chuỗi ngắn, prototype nhanh                              | Cần nhớ dài hạn, task phức tạp                                  | Dataset nhỏ, cần training nhanh, kết quả tốt                                          |
| **Ví dụ ứng dụng điển hình** | Language model đơn giản                                 | NER, MT, Speech Recognition, Complex LM                               | MT, Summarization, QA với dataset vừa                                                    |

---

## VIII. ỨNG DỤNG LSTM/GRU TRONG NLP

### 8.1 Language Modeling

LSTM Language Model là kiến trúc nền tảng cho nhiều hệ thống NLP trước kỷ nguyên Transformer. Mô hình học xác suất $P(w_t \mid w_1, \ldots, w_{t-1})$ bằng cách dự đoán từ tiếp theo tại mỗi bước.

**Đóng góp quan trọng:** Merity et al. (2017) đề xuất **AWD-LSTM** (ASGD Weight-Dropped LSTM) với nhiều kỹ thuật regularization tiên tiến (DropConnect, variational dropout, AR/TAR regularization) đạt SOTA trên Penn Treebank với perplexity = 57.3 — kết quả cạnh tranh ngay cả với một số Transformer nhỏ.

### 8.2 Named Entity Recognition (NER)

**BiLSTM-CRF** là kiến trúc landmark cho NER, được đề xuất bởi Lample et al. (2016):

1. **Character-level embedding:** CNN hoặc BiLSTM trên ký tự của từ → bắt được thông tin hình thái học (prefix, suffix, capitalization).
2. **Word-level BiLSTM:** Kết hợp word embedding (pre-trained) + character embedding → tạo biểu diễn ngữ cảnh đầy đủ.
3. **CRF layer:** Thay vì softmax độc lập tại mỗi vị trí, CRF học các transition scores giữa các nhãn → đảm bảo tính nhất quán (B-PER không thể đi sau I-LOC).

Kết quả: F1 = 90.94 trên CoNLL-2003 (English NER) — SOTA trong nhiều năm trước BERT.

### 8.3 Machine Translation

**Seq2Seq với LSTM + Attention** (Bahdanau et al., 2015) là bước đột phá trong Machine Translation:

- **Encoder:** BiLSTM đọc câu nguồn → tạo ra chuỗi hidden states $\{\mathbf{h}_1^{\text{enc}}, \ldots, \mathbf{h}_T^{\text{enc}}\}$
- **Decoder:** LSTM sinh từng từ đích, tại mỗi bước "chú ý" (attend) đến các hidden states encoder thông qua Attention Mechanism
- **Lợi ích:** Giải quyết information bottleneck của Seq2Seq thuần túy; BLEU tăng đáng kể với câu dài

### 8.4 Text Classification

Với văn bản dài (đoạn văn, bài báo), BiLSTM thường vượt trội hơn LSTM một chiều và FNN:

- BiLSTM tạo biểu diễn ngữ cảnh đầy đủ cho mỗi từ
- **Hierarchical BiLSTM:** BiLSTM trên từ → BiLSTM trên câu → Classifier; phù hợp cho phân loại tài liệu dài

### 8.5 Speech Recognition

**Acoustic Modeling với LSTM:** DeepSpeech (Baidu Research, 2014) sử dụng Deep BiRNN/BiLSTM kết hợp với CTC (Connectionist Temporal Classification) loss để nhận dạng giọng nói end-to-end, không cần HMM alignment. Đây là một trong những ứng dụng thực tế sớm nhất và thành công nhất của LSTM ở quy mô lớn.

---

## IX. VÍ DỤ MINH HỌA TRỰC QUAN

### Phân tích câu dài và cách LSTM giữ thông tin quan trọng

Xét câu phức tạp trong văn bản tiếng Việt:

> "**Những sinh viên** xuất sắc nhất của khoa Công nghệ Thông tin, những người đã dành bốn năm miệt mài nghiên cứu về trí tuệ nhân tạo và xử lý ngôn ngữ tự nhiên, cuối cùng **đã bảo vệ** thành công luận văn của mình."

Khoảng cách giữa chủ ngữ ("Những sinh viên") và động từ ("đã bảo vệ") là khoảng **20 từ**. Đây là một long-range dependency điển hình: động từ "bảo vệ" phải phù hợp với chủ ngữ số nhiều.

**Theo dõi trạng thái LSTM qua các bước:**

**Bước 1–2: Xử lý "Những sinh viên"**

- Forget Gate: mở rộng (ít thông tin từ trước để quên)
- Input Gate: mở mạnh — thêm thông tin vào cell state:
  - `[số lượng = nhiều, đối tượng = người, vai trò = chủ ngữ tiềm năng]`
- Cell State $\mathbf{C}_2$: Ghi nhận thông tin chủ ngữ số nhiều
- Forget Gate đặc biệt: Học cách **giữ** thông tin "số nhiều" này lâu dài

**Bước 3–5: Xử lý "xuất sắc nhất của khoa"**

- Forget Gate: ≈ 1 cho chiều mã hóa "chủ ngữ số nhiều" → **giữ nguyên thông tin này**
- Input Gate: thêm thông tin về đặc điểm của chủ ngữ (học giỏi, ngành học)
- Cell State $\mathbf{C}_5$: Vẫn còn rõ thông tin "chủ ngữ số nhiều" + thêm thông tin mới

**Bước 6–10: Xử lý mệnh đề quan hệ "những người đã dành..."**

- Forget Gate: Phức tạp hơn — cần giữ thông tin chủ ngữ gốc, có thể bỏ chi tiết không quan trọng
- Update Gate (nếu là GRU): Học giữ thông tin quan trọng qua mệnh đề chen

**Bước 11–19: Xử lý "bốn năm miệt mài nghiên cứu về... tự nhiên"**

- Đây là phần "kiểm tra" của LSTM: Forget Gate phải liên tục quyết định **giữ** thông tin "chủ ngữ số nhiều" qua nhiều bước không liên quan
- Vanilla RNN: Gradient của thông tin "chủ ngữ" tại đây đã suy giảm đến gần 0 → không học được sự phụ thuộc này
- LSTM: Nếu Forget Gate đã học đúng ($f \approx 1$ cho chiều mã hóa chủ ngữ), thông tin vẫn còn nguyên trong $\mathbf{C}_{19}$

**Bước 20–21: Xử lý "cuối cùng đã bảo vệ"**

- Tại đây, mô hình cần biết chủ ngữ là số nhiều để dự đoán/hiểu đúng "bảo vệ"
- Output Gate: Trích xuất thông tin "số nhiều" từ cell state → ảnh hưởng đến hidden state → ảnh hưởng đến dự đoán
- **LSTM thành công:** Cell state vẫn còn thông tin "chủ ngữ số nhiều" → dự đoán đúng
- **Vanilla RNN thất bại:** Hidden state đã "quên" chủ ngữ qua 18 bước → dự đoán sai hoặc không chắc chắn

### Trực quan hóa giá trị Gate

Mặc dù khó trực quan hóa chính xác (cần tools như LSTM Visualizer), nghiên cứu phân tích (Karpathy et al., 2015; Strobelt et al., 2018) đã chỉ ra rằng:

- Một số "neurons" trong LSTM cell state **chuyên biệt hóa** cho các chức năng ngôn ngữ cụ thể: một số track vị trí trong câu, một số track nội dung trong ngoặc đơn, một số track thì của động từ.
- Forget Gate thường gần 1 trong phần lớn thời gian (giữ thông tin) và đột ngột giảm xuống gần 0 tại các điểm ranh giới ngữ nghĩa (dấu chấm, chuyển chủ đề).

---

## X. THỰC HÀNH TRÊN LỚP

> **Môi trường:** Google Colab (GPU) hoặc máy có CUDA.
> **Cài đặt:** `pip install torch seqeval`

### 10.1 Pipeline đầy đủ: BiLSTM cho Named Entity Recognition

```python
# ============================================================
# BUỔI 4 — THỰC HÀNH: BiLSTM CHO NAMED ENTITY RECOGNITION
# Deep Learning trong NLP
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter, defaultdict
import numpy as np
import random
import time

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
```

```python
# ============================================================
# BƯỚC 1: DỮ LIỆU NER VÀ BIO TAGGING SCHEME
# ============================================================
# BIO Scheme:
#   B-TYPE: Beginning of entity type TYPE
#   I-TYPE: Inside entity type TYPE
#   O:      Outside any entity

# Dataset NER mẫu tiếng Việt
# Mỗi ví dụ là danh sách [(word, tag)]
raw_ner_data = [
    [("Nguyễn", "B-PER"), ("Văn", "I-PER"), ("An", "I-PER"),
     ("làm", "O"), ("việc", "O"), ("tại", "O"),
     ("Hà", "B-LOC"), ("Nội", "I-LOC"), (".", "O")],

    [("Công", "B-ORG"), ("ty", "I-ORG"), ("FPT", "I-ORG"),
     ("tuyển", "O"), ("dụng", "O"), ("kỹ", "O"), ("sư", "O"),
     ("phần", "O"), ("mềm", "O"), (".", "O")],

    [("Trần", "B-PER"), ("Thị", "I-PER"), ("Lan", "I-PER"),
     ("học", "O"), ("tại", "O"),
     ("Đại", "B-ORG"), ("học", "I-ORG"), ("Bách", "I-ORG"),
     ("Khoa", "I-ORG"), (".", "O")],

    [("Chính", "O"), ("phủ", "O"),
     ("Việt", "B-LOC"), ("Nam", "I-LOC"),
     ("họp", "O"), ("tại", "O"),
     ("Hà", "B-LOC"), ("Nội", "I-LOC"), (".", "O")],

    [("Anh", "O"), ("Lê", "B-PER"), ("Minh", "I-PER"), ("Tuấn", "I-PER"),
     ("đang", "O"), ("nghiên", "O"), ("cứu", "O"),
     ("về", "O"), ("AI", "B-MISC"), ("tại", "O"),
     ("Stanford", "B-ORG"), ("University", "I-ORG"), (".", "O")],

    [("Sông", "O"), ("Mê", "B-LOC"), ("Kông", "I-LOC"),
     ("chảy", "O"), ("qua", "O"),
     ("Campuchia", "B-LOC"), ("và", "O"),
     ("Việt", "B-LOC"), ("Nam", "I-LOC"), (".", "O")],

    [("Vingroup", "B-ORG"),
     ("do", "O"), ("ông", "O"),
     ("Phạm", "B-PER"), ("Nhật", "I-PER"), ("Vượng", "I-PER"),
     ("sáng", "O"), ("lập", "O"), (".", "O")],

    [("Hà", "B-PER"), ("Nội", "I-PER"),
     ("là", "O"), ("thủ", "O"), ("đô", "O"),
     ("của", "O"),
     ("Việt", "B-LOC"), ("Nam", "I-LOC"), (".", "O")],

    [("Apple", "B-ORG"), ("ra", "O"), ("mắt", "O"),
     ("iPhone", "B-MISC"), ("tại", "O"),
     ("San", "B-LOC"), ("Francisco", "I-LOC"), (".", "O")],

    [("Bộ", "B-ORG"), ("Giáo", "I-ORG"), ("dục", "I-ORG"),
     ("và", "I-ORG"), ("Đào", "I-ORG"), ("tạo", "I-ORG"),
     ("ban", "O"), ("hành", "O"), ("chính", "O"), ("sách", "O"),
     ("mới", "O"), (".", "O")],
]

# Xáo trộn và chia train/test
random.shuffle(raw_ner_data)
split = int(0.8 * len(raw_ner_data))
train_data = raw_ner_data[:split]
test_data  = raw_ner_data[split:]

print(f"Train sentences: {len(train_data)}")
print(f"Test  sentences: {len(test_data)}")
print(f"\nVí dụ câu đầu tiên trong train:")
for word, tag in train_data[0]:
    print(f"  {word:<15} {tag}")
```

```python
# ============================================================
# BƯỚC 2: XÂY DỰNG VOCABULARY CHO WORDS VÀ TAGS
# ============================================================

class NERVocabulary:
    """Vocabulary cho bài toán NER — quản lý cả word vocab và tag vocab."""

    # Special tokens
    PAD = '<PAD>'   # index 0: padding
    UNK = '<UNK>'   # index 1: unknown word

    def __init__(self):
        # Word vocabulary
        self.word2idx = {self.PAD: 0, self.UNK: 1}
        self.idx2word = {0: self.PAD, 1: self.UNK}

        # Tag vocabulary — KHÔNG có UNK cho tags vì tags là closed set
        # PAD tag vẫn cần cho padding
        self.tag2idx  = {self.PAD: 0}
        self.idx2tag  = {0: self.PAD}

    def build(self, data: list):
        """Xây dựng cả word và tag vocabulary từ training data."""
        word_counter = Counter()
        tag_set = set()

        for sentence in data:
            for word, tag in sentence:
                word_counter[word.lower()] += 1
                tag_set.add(tag)

        # Thêm words vào vocabulary
        for word in word_counter:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        # Thêm tags vào vocabulary (theo thứ tự alphabet để nhất quán)
        for tag in sorted(tag_set):
            idx = len(self.tag2idx)
            self.tag2idx[tag] = idx
            self.idx2tag[idx] = tag

        print(f"Word vocabulary size: {len(self.word2idx)}")
        print(f"Tag vocabulary:       {list(self.tag2idx.items())}")

    def encode_sentence(self, sentence: list, max_len: int = 50):
        """
        Mã hóa câu [(word, tag)] thành (word_indices, tag_indices, length).
        """
        words = [w.lower() for w, _ in sentence]
        tags  = [t for _, t in sentence]

        # Cắt nếu quá dài
        words = words[:max_len]
        tags  = tags[:max_len]
        length = len(words)

        # Chuyển thành index
        word_ids = [self.word2idx.get(w, self.word2idx[self.UNK])
                    for w in words]
        tag_ids  = [self.tag2idx[t] for t in tags]

        # Padding về max_len
        pad_count = max_len - length
        word_ids += [0] * pad_count   # 0 = PAD
        tag_ids  += [0] * pad_count   # 0 = PAD tag

        return word_ids, tag_ids, length

    @property
    def n_words(self): return len(self.word2idx)

    @property
    def n_tags(self): return len(self.tag2idx)


vocab = NERVocabulary()
vocab.build(train_data)
```

```python
# ============================================================
# BƯỚC 3: PYTORCH DATASET
# ============================================================

class NERDataset(Dataset):
    """Dataset cho NER — trả về (word_ids, tag_ids, length) cho mỗi câu."""

    def __init__(self, data: list, vocab: NERVocabulary, max_len: int = 50):
        self.samples = []
        for sentence in data:
            word_ids, tag_ids, length = vocab.encode_sentence(sentence, max_len)
            self.samples.append({
                'words':  torch.tensor(word_ids, dtype=torch.long),
                'tags':   torch.tensor(tag_ids,  dtype=torch.long),
                'length': length
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


MAX_LEN    = 50
BATCH_SIZE = 4

train_dataset = NERDataset(train_data, vocab, MAX_LEN)
test_dataset  = NERDataset(test_data,  vocab, MAX_LEN)

def ner_collate(batch):
    """Collate function: stack tensors, extract lengths."""
    words   = torch.stack([b['words']  for b in batch])
    tags    = torch.stack([b['tags']   for b in batch])
    lengths = torch.tensor([b['length'] for b in batch], dtype=torch.long)
    return {'words': words, 'tags': tags, 'lengths': lengths}

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          shuffle=True,  collate_fn=ner_collate)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE,
                          shuffle=False, collate_fn=ner_collate)
```

```python
# ============================================================
# BƯỚC 4: ĐỊNH NGHĨA MÔ HÌNH BiLSTM-NER
# ============================================================

class BiLSTM_NER(nn.Module):
    """
    BiLSTM model cho Named Entity Recognition.

    Kiến trúc:
        Embedding Layer
            ↓
        BiLSTM (xử lý hai chiều)
            ↓
        Dropout
            ↓
        Linear Layer (từng vị trí → số lớp tag)
            ↓
        Output: tag scores tại mỗi vị trí

    Note: Phiên bản đầy đủ sẽ thêm CRF layer;
          ở đây dùng CrossEntropyLoss để đơn giản hóa.
    """

    def __init__(self,
                 vocab_size:  int,
                 embed_dim:   int,
                 hidden_dim:  int,
                 n_tags:      int,
                 n_layers:    int   = 1,
                 dropout:     float = 0.3,
                 pad_idx:     int   = 0):
        super(BiLSTM_NER, self).__init__()

        self.hidden_dim = hidden_dim

        # ---- Embedding Layer ----
        # padding_idx=0: embedding của PAD token luôn là 0
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx
        )

        # ---- BiLSTM Layer ----
        # bidirectional=True: chạy cả forward và backward LSTM
        # Output dimension = hidden_dim * 2 (vì concat hai chiều)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=True,   # ← Key parameter!
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )

        # ---- Dropout ----
        self.dropout = nn.Dropout(dropout)

        # ---- Linear Classifier ----
        # Input: hidden_dim * 2 (do bidirectional)
        # Output: n_tags (số lượng tag trong BIO scheme)
        self.fc = nn.Linear(hidden_dim * 2, n_tags)

    def forward(self, words: torch.Tensor,
                lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            words:   (batch_size, seq_len) — word indices
            lengths: (batch_size,)         — độ dài thực của mỗi câu

        Returns:
            logits: (batch_size, seq_len, n_tags) — tag scores tại mỗi vị trí
        """
        # Embedding: (B, T) → (B, T, embed_dim)
        embedded = self.dropout(self.embedding(words))

        # Pack padded sequences để LSTM chỉ xử lý token thực (không phải PAD)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(),
            batch_first=True, enforce_sorted=False
        )

        # BiLSTM forward pass
        # packed_output chứa hidden states của TẤT CẢ vị trí
        # (B, T, hidden_dim*2) sau khi unpack
        # hidden: (n_layers*2, B, hidden_dim) — *2 vì bidirectional
        packed_output, (hidden, cell) = self.lstm(packed)

        # Unpack: (B, T_max, hidden_dim*2)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=MAX_LEN
        )

        # Apply dropout sau LSTM
        output = self.dropout(output)

        # Linear layer: (B, T, hidden_dim*2) → (B, T, n_tags)
        logits = self.fc(output)

        return logits


# ---- Khởi tạo mô hình ----
EMBED_DIM  = 64
HIDDEN_DIM = 128  # Mỗi chiều LSTM; output sẽ là 256 chiều (bidirectional)
N_LAYERS   = 1
DROPOUT    = 0.3

model_bilstm = BiLSTM_NER(
    vocab_size=vocab.n_words,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    n_tags=vocab.n_tags,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
    pad_idx=0
).to(device)

# Thống kê tham số
total_params = sum(p.numel() for p in model_bilstm.parameters())
print(f"\nCấu trúc mô hình BiLSTM-NER:")
print(model_bilstm)
print(f"\nTổng tham số: {total_params:,}")
print(f"  → LSTM params ≈ 4 × hidden_dim × (hidden_dim + embed_dim + 1) × 2 layers × 2 directions")
expected = 4 * HIDDEN_DIM * (HIDDEN_DIM + EMBED_DIM + 1) * N_LAYERS * 2
print(f"  → Ước tính LSTM params: {expected:,}")
```

```python
# ============================================================
# BƯỚC 5: TRAINING FUNCTIONS
# ============================================================

def train_ner(model, loader, optimizer, criterion, device, clip=5.0):
    """
    Training một epoch cho NER.
    Lưu ý đặc biệt: cần mask loss trên PAD tokens để không train trên padding.
    """
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for batch in loader:
        words   = batch['words'].to(device)    # (B, T)
        tags    = batch['tags'].to(device)     # (B, T)
        lengths = batch['lengths']

        optimizer.zero_grad()

        # Forward pass: (B, T, n_tags)
        logits = model(words, lengths)

        # Reshape cho CrossEntropyLoss:
        # logits: (B*T, n_tags)
        # tags:   (B*T,)
        B, T, C = logits.shape
        logits_flat = logits.view(B * T, C)
        tags_flat   = tags.view(B * T)

        # CrossEntropyLoss với ignore_index=0 để bỏ qua PAD tokens
        # PAD tag có index 0 — không tính loss cho các vị trí này
        loss = criterion(logits_flat, tags_flat)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        # Đếm token thực (không đếm PAD) để tính loss trung bình đúng
        n_real_tokens = (tags != 0).sum().item()
        total_loss   += loss.item() * n_real_tokens
        total_tokens += n_real_tokens

    return total_loss / max(total_tokens, 1)


def evaluate_ner(model, loader, criterion, device, vocab):
    """
    Đánh giá mô hình NER. Tính loss và entity-level F1 score.
    """
    model.eval()
    total_loss   = 0.0
    total_tokens = 0

    all_preds = []   # Danh sách các câu dự đoán (list of list of tags)
    all_golds = []   # Danh sách các câu nhãn đúng

    with torch.no_grad():
        for batch in loader:
            words   = batch['words'].to(device)
            tags    = batch['tags'].to(device)
            lengths = batch['lengths']

            logits = model(words, lengths)

            B, T, C = logits.shape
            loss = criterion(logits.view(B * T, C), tags.view(B * T))

            n_real = (tags != 0).sum().item()
            total_loss   += loss.item() * n_real
            total_tokens += n_real

            # Chuyển predictions thành tag strings (bỏ qua PAD)
            preds = logits.argmax(dim=-1).cpu().numpy()  # (B, T)
            golds = tags.cpu().numpy()                   # (B, T)

            for i, length in enumerate(lengths.numpy()):
                pred_tags = [vocab.idx2tag[preds[i, j]] for j in range(length)]
                gold_tags = [vocab.idx2tag[golds[i, j]] for j in range(length)]
                all_preds.append(pred_tags)
                all_golds.append(gold_tags)

    avg_loss = total_loss / max(total_tokens, 1)

    # Tính token-level accuracy (đơn giản)
    correct = 0
    total   = 0
    for pred_seq, gold_seq in zip(all_preds, all_golds):
        for p, g in zip(pred_seq, gold_seq):
            if g != '<PAD>':
                correct += (p == g)
                total   += 1
    token_acc = correct / max(total, 1)

    return avg_loss, token_acc, all_preds, all_golds


def print_predictions(sentences, preds, golds, n=3):
    """In kết quả dự đoán NER so với nhãn đúng."""
    print("\n" + "="*60)
    print("PHÂN TÍCH DỰ ĐOÁN NER:")
    print("="*60)
    for i, (sentence, pred_seq, gold_seq) in enumerate(
            zip(sentences, preds, golds)):
        if i >= n:
            break
        print(f"\nCâu {i+1}:")
        print(f"  {'Word':<15} {'Gold':>8} {'Pred':>8} {'Match':>6}")
        print(f"  {'-'*40}")
        for (word, _), gold, pred in zip(sentence, gold_seq, pred_seq):
            match = "✓" if gold == pred else "✗"
            print(f"  {word:<15} {gold:>8} {pred:>8} {match:>6}")
```

```python
# ============================================================
# BƯỚC 6: CHẠY TRAINING VÀ SO SÁNH RNN vs LSTM
# ============================================================

# ---- Hàm train và evaluate một mô hình bất kỳ ----
def train_model(model, model_name, n_epochs=40):
    """Training loop đầy đủ cho một model NER."""

    # CrossEntropyLoss với ignore_index=0 để bỏ qua PAD tokens
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5, verbose=False
    )

    history = defaultdict(list)
    best_acc  = 0.0
    best_preds = None
    best_golds = None

    print(f"\n{'='*55}")
    print(f"Training: {model_name}")
    print(f"{'='*55}")
    print(f"{'Epoch':>6} {'TrainLoss':>12} {'TestLoss':>12} {'TestAcc':>10}")
    print(f"{'-'*45}")

    for epoch in range(1, n_epochs + 1):
        train_loss = train_ner(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc, preds, golds = evaluate_ner(
            model, test_loader, criterion, device, vocab
        )
        scheduler.step(test_loss)

        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        if test_acc > best_acc:
            best_acc   = test_acc
            best_preds = preds
            best_golds = golds

        if epoch % 10 == 0 or epoch == 1:
            print(f"{epoch:>6} {train_loss:>12.4f} {test_loss:>12.4f} "
                  f"{test_acc:>10.4f}")

    print(f"\n✓ Best Test Accuracy: {best_acc:.4f}")
    return history, best_acc, best_preds, best_golds


# ---- Train BiLSTM ----
history_bilstm, acc_bilstm, preds_bilstm, golds_bilstm = train_model(
    model_bilstm, "BiLSTM-NER"
)

# Print predictions
print_predictions(test_data, preds_bilstm, golds_bilstm, n=2)
```

```python
# ============================================================
# BƯỚC 7: SO SÁNH RNN vs LSTM vs BiLSTM
# ============================================================

# ---- Định nghĩa mô hình RNN (Vanilla) để so sánh ----
class VanillaRNN_NER(nn.Module):
    """Vanilla RNN cho NER — để so sánh với BiLSTM."""
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_tags,
                 n_layers=1, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.RNN(                   # Thay LSTM bằng RNN
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            nonlinearity='tanh'
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, n_tags)  # Không ×2 vì không bidirectional

    def forward(self, words, lengths):
        embedded = self.dropout(self.embedding(words))
        packed   = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        output, _     = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=MAX_LEN
        )
        return self.fc(self.dropout(output))


# ---- Định nghĩa mô hình LSTM một chiều để so sánh ----
class LSTM_NER(nn.Module):
    """Uni-directional LSTM cho NER — để so sánh với BiLSTM."""
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_tags,
                 n_layers=1, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=False,   # ← Khác BiLSTM ở đây
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, n_tags)  # Không ×2

    def forward(self, words, lengths):
        embedded = self.dropout(self.embedding(words))
        packed   = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        output, _     = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=MAX_LEN
        )
        return self.fc(self.dropout(output))


# ---- Khởi tạo và train từng model ----
model_rnn = VanillaRNN_NER(
    vocab.n_words, EMBED_DIM, HIDDEN_DIM, vocab.n_tags,
    N_LAYERS, DROPOUT
).to(device)

model_lstm = LSTM_NER(
    vocab.n_words, EMBED_DIM, HIDDEN_DIM, vocab.n_tags,
    N_LAYERS, DROPOUT
).to(device)

history_rnn,  acc_rnn,  _, _ = train_model(model_rnn,  "Vanilla RNN-NER")
history_lstm, acc_lstm, _, _ = train_model(model_lstm, "Uni-LSTM-NER")

# ---- Bảng tổng kết so sánh ----
print("\n" + "="*55)
print("TỔNG KẾT SO SÁNH:")
print("="*55)

models_info = [
    ("Vanilla RNN", model_rnn,       acc_rnn),
    ("LSTM (uni)",  model_lstm,      acc_lstm),
    ("BiLSTM",      model_bilstm,    acc_bilstm),
]

print(f"\n{'Model':<15} {'Params':>10} {'Best Acc':>12}")
print("-"*40)
for name, model, acc in models_info:
    params = sum(p.numel() for p in model.parameters())
    print(f"{name:<15} {params:>10,} {acc:>12.4f}")
```

```python
# ============================================================
# BƯỚC 8: VISUALIZE LEARNING CURVES
# ============================================================

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Loss curves
for name, history, color in [
    ("Vanilla RNN", history_rnn,    'red'),
    ("LSTM (uni)",  history_lstm,   'orange'),
    ("BiLSTM",      history_bilstm, 'blue'),
]:
    epochs = range(1, len(history['train_loss']) + 1)
    axes[0].plot(epochs, history['train_loss'], '--', color=color,
                 alpha=0.6, linewidth=1.2, label=f'{name} Train')
    axes[0].plot(epochs, history['test_loss'],  '-',  color=color,
                 linewidth=2.0, label=f'{name} Test')

axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('Training Loss: RNN vs LSTM vs BiLSTM', fontsize=13,
                   fontweight='bold')
axes[0].legend(fontsize=9, ncol=2)
axes[0].grid(True, alpha=0.3)

# Accuracy curves
for name, history, color in [
    ("Vanilla RNN", history_rnn,    'red'),
    ("LSTM (uni)",  history_lstm,   'orange'),
    ("BiLSTM",      history_bilstm, 'blue'),
]:
    epochs = range(1, len(history['test_acc']) + 1)
    axes[1].plot(epochs, [a * 100 for a in history['test_acc']],
                 '-', color=color, linewidth=2.0, label=name)

axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Token Accuracy (%)', fontsize=12)
axes[1].set_title('Test Accuracy: RNN vs LSTM vs BiLSTM', fontsize=13,
                   fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(0, 105)

plt.tight_layout()
plt.savefig('ner_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n📊 Nhận xét:")
print(f"  - BiLSTM cải thiện so với LSTM:      "
      f"{(acc_bilstm - acc_lstm)*100:+.1f}%")
print(f"  - LSTM cải thiện so với Vanilla RNN: "
      f"{(acc_lstm - acc_rnn)*100:+.1f}%")
```

```python
# ============================================================
# BƯỚC 9 (NÂNG CAO): THAY LSTM BẰNG GRU — CHỈ 1 THAY ĐỔI
# ============================================================

class BiGRU_NER(nn.Module):
    """
    BiGRU cho NER — cấu trúc GIỐNG HỆT BiLSTM-NER
    nhưng thay nn.LSTM bằng nn.GRU.
    Điều này minh họa tính modular của PyTorch.
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_tags,
                 n_layers=1, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(                   # ← Thay LSTM bằng GRU
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, n_tags)

    def forward(self, words, lengths):
        embedded = self.dropout(self.embedding(words))
        packed   = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        # GRU trả về (output, hidden) — không có cell state
        # Đây là điểm khác biệt với LSTM: (output, (hidden, cell))
        packed_out, hidden = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=MAX_LEN
        )
        return self.fc(self.dropout(output))


model_bigru = BiGRU_NER(
    vocab.n_words, EMBED_DIM, HIDDEN_DIM, vocab.n_tags,
    N_LAYERS, DROPOUT
).to(device)

history_bigru, acc_bigru, _, _ = train_model(model_bigru, "BiGRU-NER")

# So sánh LSTM vs GRU
params_lstm = sum(p.numel() for p in model_bilstm.parameters())
params_gru  = sum(p.numel() for p in model_bigru.parameters())
print(f"\n📊 LSTM vs GRU:")
print(f"  BiLSTM — Tham số: {params_lstm:,}, Best Acc: {acc_bilstm:.4f}")
print(f"  BiGRU  — Tham số: {params_gru:,},  Best Acc: {acc_bigru:.4f}")
print(f"  GRU có ít hơn {params_lstm - params_gru:,} tham số "
      f"({(1 - params_gru/params_lstm)*100:.1f}%)")
```

---

## XI. HẠN CHẾ CỦA LSTM/GRU VÀ ĐỘNG LỰC PHÁT TRIỂN ATTENTION VÀ TRANSFORMER

### 11.1 Hạn chế 1 — Tính tuần tự không thể song song hóa

LSTM và GRU giải quyết được vanishing gradient, nhưng **không giải quyết được hạn chế về tính tuần tự** của kiến trúc RNN. Để tính $\mathbf{h}_t$, **bắt buộc phải có $\mathbf{h}_{t-1}$** — tức là phải tính tuần tự từ $t=1$ đến $t=T$.

**Hậu quả thực tiễn về hiệu năng:**

- Training một LSTM trên câu dài $T = 512$ token đòi hỏi 512 bước tuần tự trước khi backpropagation có thể bắt đầu.
- GPU hiện đại có hàng nghìn CUDA cores chạy song song — nhưng LSTM chỉ sử dụng được một phần nhỏ khả năng song song đó.
- Trong khi một Transformer có thể xử lý tất cả $T$ token **song song** trong một forward pass, LSTM phải tuần tự qua $T$ bước.

**Số liệu minh họa:** Đối với chuỗi $T = 512$:

- Transformer: ~1 bước ma trận $512 \times 512$ song song
- LSTM: ~512 bước ma trận $d_h \times d_h$ tuần tự

Với GPU hiện đại có hàng nghìn cores, sự khác biệt về thời gian training có thể **hàng chục lần**.

### 11.2 Hạn chế 2 — Chi phí tính toán tăng tuyến tính

Dù LSTM giải quyết được vanishing gradient về mặt lý thuyết, trong thực tế với chuỗi **rất dài** (hàng nghìn token), việc học long-range dependencies vẫn khó. Thông tin từ token đầu tiên vẫn phải "di chuyển" qua hàng nghìn cell state updates để ảnh hưởng đến token cuối — mỗi bước có thể tích lũy một chút sai số.

### 11.3 Hạn chế 3 — Bộ nhớ (Memory) cố định

Hidden state và cell state có **kích thước cố định** $d_h$, bất kể chuỗi dài hay ngắn. Toàn bộ thông tin về chuỗi đã đọc phải được nén vào vector này — một information bottleneck rõ ràng. Trong Seq2Seq, context vector chỉ là $\mathbf{h}_T$ — một vector duy nhất phải "đại diện" cho toàn bộ câu nguồn.

### 11.4 Từ các hạn chế đến Attention Mechanism

Bahdanau et al. (2015) nhận ra rằng thay vì ép toàn bộ thông tin vào một context vector, **decoder nên được phép "nhìn trực tiếp" vào tất cả hidden states của encoder** và chọn lọc thông tin phù hợp tại mỗi bước decoding. Đây là bản chất của **Attention Mechanism**.

**Insight then chốt:** Thay vì truyền thông tin qua một chuỗi dài các hidden state updates (từng bước), Attention tạo ra **kết nối trực tiếp** giữa mọi cặp vị trí — khoảng cách thông tin giữa bất kỳ hai vị trí nào trong chuỗi là **1 bước**, không phải $|i - j|$ bước.

### 11.5 Từ Attention đến Transformer

Vaswani et al. (2017) tiến thêm một bước: **"Attention Is All You Need"** — loại bỏ hoàn toàn RNN và chỉ dùng **Self-Attention**. Kết quả:

1. **Song song hóa hoàn toàn:** Tất cả token trong sequence được xử lý đồng thời.
2. **Khoảng cách thông tin O(1):** Mọi cặp token đều có kết nối trực tiếp, không phụ thuộc độ dài chuỗi.
3. **Khả năng scale:** Transformer scale tốt hơn nhiều với dữ liệu và tính toán lớn.

> **Tóm lại:** LSTM/GRU là bước tiến không thể thiếu trong lịch sử NLP — giải quyết vanishing gradient và cho phép học long-range dependencies. Nhưng hạn chế về tính tuần tự và information bottleneck tạo ra nhu cầu về Attention và Transformer. Đây chính là chủ đề của **Buổi 5 và Buổi 6**.

---

## XII. CÂU HỎI THẢO LUẬN TRÊN LỚP

**Câu 1 — Về "Constant Error Carousel":**

Hochreiter đặt tên cell state là "Constant Error Carousel" — vòng xoay lỗi không đổi. Theo bạn, cái tên này thể hiện điều gì về thiết kế của LSTM? Nếu Forget Gate có giá trị = 0 (đóng hoàn toàn), thì gradient từ loss tại bước $t+k$ sẽ không thể lan về bước $t$ qua cell state — điều này có nghĩa là gì về trade-off giữa "nhớ" và "học"?

**Câu 2 — Về thiết kế Gates:**

Trong LSTM, tất cả các gates đều sử dụng **sigmoid** ($\sigma$) làm activation, trong khi candidate cell state và output đều dùng **$\tanh$**. Tại sao không dùng $\tanh$ cho tất cả, hoặc sigmoid cho tất cả? Phân tích vai trò của khoảng giá trị: $\sigma \in (0,1)$ và $\tanh \in (-1, 1)$ trong ngữ cảnh của từng thành phần.

**Câu 3 — Về GRU vs LSTM:**

GRU không có cell state riêng biệt — thông tin dài hạn được lưu trực tiếp trong hidden state thông qua Update Gate. Theo bạn, điều này có tạo ra bất kỳ hạn chế nào so với LSTM không? Cụ thể: liệu GRU có thể "đồng thời" vừa lưu thông tin dài hạn vừa cung cấp hidden state hữu ích cho bước hiện tại không? (Gợi ý: phân tích công thức cập nhật khi $z_t = 1$)

**Câu 4 — Về BiLSTM:**

BiLSTM xử lý sequence theo hai chiều, nhưng có một hạn chế quan trọng trong ứng dụng thực tế: **không thể dùng BiLSTM cho text generation (language modeling)**. Tại sao? Điều gì trong cơ chế của BiLSTM làm cho nó không phù hợp cho các bài toán autoregressive (dự đoán từng token một theo thứ tự)? GPT (generative) dùng kiến trúc nào thay thế?

**Câu 5 — Về ứng dụng kỹ nghệ:**

Bạn được giao nhiệm vụ xây dựng hệ thống tóm tắt văn bản (text summarization) cho báo điện tử tiếng Việt vào năm 2023. Bạn có ba lựa chọn: (A) BiLSTM + Attention (Seq2Seq), (B) PhoBERT + pointer network, (C) ViT5 (Vietnamese T5). Hãy so sánh ba lựa chọn về mặt: tài nguyên tính toán, lượng dữ liệu cần thiết, chất lượng dự kiến, và thời gian phát triển. Bạn chọn gì và tại sao?

---

## XIII. BÀI TẬP VỀ NHÀ

### 13.1 Bài tập lý thuyết

**Bài 1 (2 điểm) — Phân tích Toán học LSTM:**

Cho LSTM với $d_h = 2$, $d_e = 2$. Tại bước $t$, giả sử:

$$
\mathbf{C}_{t-1} = \begin{pmatrix} 0.8 \\ -0.3 \end{pmatrix}, \quad \mathbf{h}_{t-1} = \begin{pmatrix} 0.5 \\ 0.1 \end{pmatrix}, \quad \mathbf{x}_t = \begin{pmatrix} 1.0 \\ 0.0 \end{pmatrix}
$$

Giả sử (sau khi tính các phép nhân ma trận và bias), ta có các giá trị **trước khi qua activation**:

$$
\mathbf{a}_f = \begin{pmatrix} 2.0 \\ -2.0 \end{pmatrix}, \quad \mathbf{a}_i = \begin{pmatrix} 1.5 \\ 0.5 \end{pmatrix}, \quad \mathbf{a}_C = \begin{pmatrix} 1.0 \\ -1.0 \end{pmatrix}, \quad \mathbf{a}_o = \begin{pmatrix} 0.5 \\ 2.0 \end{pmatrix}
$$

(a) Tính $\mathbf{f}_t$, $\mathbf{i}_t$, $\tilde{\mathbf{C}}_t$, $\mathbf{o}_t$ (làm tròn đến 4 chữ số).

(b) Tính $\mathbf{C}_t$ và $\mathbf{h}_t$.

(c) Với kết quả forget gate: chiều nào của cell state được giữ lại nhiều hơn? Chiều nào bị quên nhiều hơn? Nêu ý nghĩa ngôn ngữ học tiềm năng.

(d) Tính $\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}}$ (Jacobian). Đây là ma trận gì? Eigenvalues của nó bằng bao nhiêu?

---

**Bài 2 (2 điểm) — Phân tích GRU:**

(a) Viết đầy đủ 4 phương trình của GRU cell tương tự như LSTM.

(b) Chứng minh rằng khi $\mathbf{z}_t = \mathbf{0}$ và $\mathbf{r}_t = \mathbf{1}$, GRU degenerates thành một dạng giống Vanilla RNN. Cụ thể, phương trình cập nhật $\mathbf{h}_t$ trở thành dạng nào?

(c) Chứng minh rằng khi $\mathbf{z}_t = \mathbf{1}$ (update gate mở hoàn toàn), $\mathbf{h}_t = \mathbf{h}_{t-1}$ — tức là input hiện tại hoàn toàn bị bỏ qua. Đây là tình huống nào trong ngôn ngữ tự nhiên?

(d) Tính số tham số của một BiGRU với $d_e = 256$, $d_h = 512$, 2 layers. So sánh với BiLSTM cùng cấu hình.

---

**Bài 3 (1 điểm) — Đọc và tóm tắt paper:**

Đọc Section 2 và 3 của bài báo gốc GRU: "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation" (Cho et al., 2014). Trả lời: (a) Tại sao tác giả thiết kế GRU trong bối cảnh Machine Translation, không phải NER hay Text Classification? (b) Vai trò của GRU trong kiến trúc Encoder-Decoder là gì? (c) Theo bảng kết quả trong paper, GRU vượt trội hơn LSTM ở metric nào?

---

### 13.2 Bài tập lập trình

**Bài 4 (3 điểm) — Stacked BiLSTM với Character Embeddings:**

Cài đặt **phiên bản đầy đủ hơn** của BiLSTM-NER theo kiến trúc Lample et al. (2016):

(a) **Character-level CNN Embedding:** Với mỗi từ, áp dụng Conv1D trên chuỗi ký tự của từ đó để tạo character embedding. Cụ thể:

```python
# Ví dụ: từ "Nguyễn" → one-hot chars → Conv1D → MaxPool → char_embed
char_embed = nn.Sequential(
    nn.Embedding(n_chars, char_embed_dim),  # char embedding
    # Cần permute để dùng Conv1d: (B, L, d) → (B, d, L)
    nn.Conv1d(char_embed_dim, char_hidden, kernel_size=3, padding=1),
    nn.ReLU(),
    # MaxPool trên chiều L để có fixed-size vector
)
```

(b) **Kết hợp word embedding + character embedding** trước khi đưa vào BiLSTM.

(c) Train trên tập dữ liệu lớn hơn (đề xuất: sử dụng một phần dataset VLSP2016-NER công khai nếu có, hoặc tự tạo 100+ câu).

(d) So sánh với mô hình chỉ dùng word embedding. Character embedding có cải thiện kết quả không?

---

**Bài 5 (2 điểm) — Language Modeling với LSTM:**

Huấn luyện **character-level language model** bằng LSTM (tương tự thí nghiệm nổi tiếng của Karpathy):

(a) Chuẩn bị một corpus tiếng Việt (có thể dùng 1–2 chương của một cuốn tiểu thuyết, khoảng 10,000–50,000 ký tự).

(b) Xây dựng mô hình LSTM 2-layer character-level LM:

- Input: one-hot encoding của ký tự hiện tại (hoặc character embedding)
- Hidden: 2-layer LSTM, $d_h = 256$
- Output: softmax distribution trên tất cả ký tự

(c) Train với Truncated BPTT ($\tau = 100$), temperature sampling để sinh văn bản.

(d) Sau training, sinh 200 ký tự văn bản mẫu bắt đầu từ một seed khác nhau (temperature = 0.8, 1.0, 1.5). Nhận xét về chất lượng và tính đa dạng.

---

### 13.3 Câu hỏi mở mang tính nghiên cứu

**Câu hỏi 1 — Peephole LSTM:**

Một biến thể của LSTM gọi là **Peephole LSTM** (Gers & Schmidhuber, 2000) thêm kết nối từ cell state $\mathbf{C}_{t-1}$ trực tiếp vào các gates (không chỉ từ hidden state $\mathbf{h}_{t-1}$):

$$
\mathbf{f}_t = \sigma\left(\mathbf{W}_f \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{W}_{cf} \odot \mathbf{C}_{t-1} + \mathbf{b}_f\right)
$$

Tại sao thiết kế này có thể hữu ích? Theo bạn, loại thông tin nào trong $\mathbf{C}_{t-1}$ quan trọng để các gates "biết" khi ra quyết định? Tìm hiểu về kết quả thực nghiệm: Peephole LSTM có thực sự tốt hơn LSTM chuẩn không?

**Câu hỏi 2 — Neural Turing Machine và Memory Networks:**

LSTM giải quyết bộ nhớ ngắn hạn và trung hạn, nhưng vẫn bị giới hạn bởi kích thước cố định của cell state. Một hướng nghiên cứu song song là **Neural Turing Machine** (Graves et al., 2014) và **Memory Networks** (Weston et al., 2015) — các kiến trúc với external memory có kích thước thay đổi. Tìm hiểu về kiến trúc NTM và so sánh triết lý của nó với LSTM về cách xử lý bộ nhớ dài hạn.

---

## XIV. TÀI LIỆU THAM KHẢO

### 14.1 Paper gốc về LSTM và GRU

1. **Hochreiter, S., & Schmidhuber, J. (1997).** Long short-term memory. *Neural Computation, 9*(8), 1735–1780. — **Paper gốc của LSTM** — bài báo landmark. Section 2 (Vanishing Gradient), Section 3 (LSTM Architecture) là bắt buộc đọc. Đây là một trong những bài báo AI được trích dẫn nhiều nhất mọi thời đại.
2. **Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014).** Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*, 1724–1734. — **Paper gốc của GRU** và Seq2Seq architecture.
3. **Gers, F. A., Schmidhuber, J., & Cummins, F. (2000).** Learning to forget: Continual prediction with LSTM. *Neural Computation, 12*(10), 2451–2471. — Giới thiệu **Forget Gate** (LSTM gốc 1997 không có forget gate!). Một bổ sung quan trọng.
4. **Bengio, Y., Simard, P., & Frasconi, P. (1994).** Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks, 5*(2), 157–166. — Nền tảng lý thuyết về vanishing gradient — giải thích tại sao LSTM cần được thiết kế như vậy.
5. **Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., & Dyer, C. (2016).** Neural architectures for named entity recognition. *NAACL 2016*, 260–270. — **BiLSTM-CRF cho NER** — kiến trúc tiêu chuẩn cho sequence labeling trước BERT.
6. **Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014).** Empirical evaluation of gated recurrent neural networks on sequence modeling. *NIPS 2014 Workshop*. — So sánh thực nghiệm LSTM, GRU, và Vanilla RNN — paper trả lời trực tiếp câu hỏi "GRU hay LSTM tốt hơn?"
7. **Bahdanau, D., Cho, K., & Bengio, Y. (2015).** Neural machine translation by jointly learning to align and translate. *ICLR 2015*. — **Attention Mechanism** trên Seq2Seq LSTM — cầu nối quan trọng sang Buổi 5.

### 14.2 Sách giáo khoa

1. **Goodfellow, I., Bengio, Y., & Courville, A. (2016).** *Deep Learning*. MIT Press, **Chapter 10** (Sequence Modeling: Recurrent and Recursive Nets), đặc biệt Section 10.10 (LSTM) và 10.11 (các biến thể). Miễn phí tại [deeplearningbook.org](https://www.deeplearningbook.org).
2. **Jurafsky, D., & Martin, J. H. (2023).** *Speech and Language Processing* (3rd ed. draft), **Chapter 9** (RNN and LSTMs), **Chapter 10** (Transformers and Pretrained Language Models — đọc trước). Miễn phí tại [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3).

### 14.3 Nguồn học tập chất lượng cao

1. **Stanford CS224N — Lecture 6:** "Vanishing Gradients and Fancy RNNs." Video và slides đi sâu vào LSTM, GRU, và các biến thể. Đặc biệt slides về gradient flow rất hữu ích. Tại [web.stanford.edu/class/cs224n](http://web.stanford.edu/class/cs224n).
2. **Christopher Olah: Understanding LSTM Networks** (2015) — Bài viết visualize LSTM cơ chế tốt nhất hiện nay, được trích dẫn rộng rãi**.** Tại [colah.github.io/posts/2015-08-Understanding-LSTMs](http://colah.github.io/posts/2015-08-Understanding-LSTMs).
3. **Andrej Karpathy: The Unreasonable Effectiveness of Recurrent Neural Networks** — Minh họa trực quan về khả năng của LSTM qua character-level language modeling (sinh code C, văn học Shakespeare). Tại [karpathy.github.io/2015/05/21/rnn-effectiveness](http://karpathy.github.io/2015/05/21/rnn-effectiveness).
4. **Strobelt, H., et al. (2018). LSTMVis: A Tool for Visual Analysis of Hidden State Dynamics in Recurrent Neural Networks.** — Công cụ visualize hidden state của LSTM trên văn bản thực. Tại [lstm.seas.harvard.edu](http://lstm.seas.harvard.edu). Rất hữu ích để build intuition về cách LSTM hoạt động.
5. **PyTorch Documentation — nn.LSTM và nn.GRU:** Tài liệu API chi tiết, đặc biệt phần giải thích inputs/outputs và `pack_padded_sequence`. Tại [pytorch.org/docs](https://pytorch.org/docs).
6. **VinAI Research — PhoBERT và các công trình NLP tiếng Việt:** Để tham khảo các benchmarks NLP tiếng Việt (VLSP NER, UIT-VSFC Sentiment, PhoNER). Tại [github.com/VinAIResearch](https://github.com/VinAIResearch).

---

*Bài giảng Buổi 4 kết thúc tại đây.*
*Buổi 5: **Attention Mechanism** — Từ Seq2Seq Attention đến Self-Attention và nền tảng cho Transformer.*

---

**© Tài liệu giảng dạy học phần "Deep Learning trong NLP"**
*Vui lòng không phân phối ngoài phạm vi lớp học mà không có sự đồng ý của giảng viên.*
