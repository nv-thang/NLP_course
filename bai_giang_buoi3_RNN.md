# BÀI GIẢNG BUỔI 3: MẠNG HỒI QUY — RECURRENT NEURAL NETWORK (RNN)

**Học phần:** Deep Learning trong NLP
**Buổi trước:** Buổi 2 — Word Embedding (Word2Vec, GloVe, FastText)
**Buổi tiếp theo:** Buổi 4 — LSTM, GRU và Bidirectional RNN

---

## I. MỤC TIÊU BÀI HỌC

### 1.1 Về kiến thức

1. **Phân tích** được bản chất tuần tự (sequential) của dữ liệu văn bản và giải thích tại sao các kiến trúc Feedforward Neural Network không đủ để xử lý ngôn ngữ tự nhiên một cách thỏa đáng.
2. **Mô tả** được cơ chế hoạt động cốt lõi của RNN — bao gồm hidden state, parameter sharing theo thời gian, và khả năng mô hình hóa phụ thuộc ngữ cảnh.
3. **Trình bày** được thuật toán Backpropagation Through Time (BPTT) — nguyên lý, độ phức tạp, và phiên bản cắt ngắn (Truncated BPTT).
4. **Giải thích** được bằng cả trực giác lẫn toán học hai vấn đề nghiêm trọng của RNN: Vanishing Gradient và Exploding Gradient, cùng với lý do tại sao chúng cản trở việc học phụ thuộc dài hạn.
5. **Phân loại** được các biến thể kiến trúc RNN theo cấu trúc đầu vào/đầu ra và liên hệ từng biến thể với bài toán NLP tương ứng.

### 1.2 Về kỹ năng

1. Xây dựng được pipeline phân loại văn bản đầy đủ (tiền xử lý → embedding → RNN → classifier) bằng PyTorch.
2. Hiểu và giải thích được từng dòng code trong mô hình RNN, không chỉ đơn thuần copy-paste API.
3. Nhận biết được các dấu hiệu của vanishing/exploding gradient khi theo dõi training và biết cách ứng phó cơ bản.

### 1.3 Về thái độ 

1. Nhìn nhận RNN không chỉ là một kiến trúc cụ thể mà còn là một **triết lý xử lý dữ liệu tuần tự** — triết lý này vẫn còn hiện diện ẩn trong các kiến trúc hiện đại hơn như Transformer.
2. Hiểu rằng các hạn chế của RNN (vanishing gradient, khó học long-range dependency) chính là **động lực lịch sử** thúc đẩy sự ra đời của LSTM, GRU, và sau đó là Attention Mechanism.

---

## II. BÀI TOÁN DỮ LIỆU CHUỖI TRONG NLP

### 2.1 Sequence Data là gì?

Dữ liệu chuỗi (sequence data) là loại dữ liệu trong đó **thứ tự của các phần tử mang ý nghĩa quan trọng** và không thể hoán đổi tùy ý mà không làm thay đổi ý nghĩa của toàn bộ chuỗi.

Phân biệt rõ hai loại dữ liệu:

**Dữ liệu phi chuỗi (non-sequential):** Thứ tự không quan trọng hoặc không có thứ tự tự nhiên. Ví dụ: ảnh RGB — pixel (100, 200) và pixel (200, 100) đều là các điểm ảnh độc lập; một bảng dữ liệu thống kê về chiều cao và cân nặng của sinh viên — ta có thể đảo thứ tự các hàng mà không ảnh hưởng đến mô hình.

**Dữ liệu chuỗi (sequential):** Thứ tự là bản chất, không thể bỏ qua. Ví dụ tiêu biểu trong nhiều lĩnh vực:

- **Ngôn ngữ tự nhiên:** "Con chó cắn người" ≠ "Người cắn con chó" — cùng ba từ, thứ tự khác, nghĩa hoàn toàn khác.
- **Chuỗi thời gian tài chính:** Giá cổ phiếu ngày hôm nay phụ thuộc vào giá các ngày trước đó.
- **Tín hiệu âm thanh và giọng nói:** Âm vị được nhận biết dựa vào ngữ cảnh các âm xung quanh.
- **Chuỗi DNA trong sinh học:** Thứ tự các nucleotide quyết định protein được mã hóa.
- **Hành vi người dùng:** Lịch sử click của người dùng trên web theo trình tự thời gian.

Điểm chung quan trọng: **phần tử tại vị trí $t$ phụ thuộc (theo nghĩa thống kê) vào các phần tử trước đó** $t-1, t-2, \ldots$

### 2.2 Vì sao văn bản là dữ liệu tuần tự?

Văn bản là một trong những dạng sequence data phức tạp nhất, vì phụ thuộc ngữ cảnh trong ngôn ngữ tự nhiên xuất hiện ở nhiều tầng:

**Tầng từ vựng (lexical):** Ý nghĩa của một từ phụ thuộc vào từ bên cạnh nó. Từ "bank" trong tiếng Anh có nghĩa hoàn toàn khác trong "river bank" và "blood bank". Trong tiếng Việt, "đánh" trong "đánh bóng", "đánh giá", "đánh đàn" mang các nghĩa khác nhau.

**Tầng ngữ pháp (syntactic):** Cấu trúc ngữ pháp của câu mang tính tuyến tính và phân cấp. Chủ ngữ ở đầu câu quyết định dạng chia động từ ở cuối câu (trong nhiều ngôn ngữ). Mệnh đề quan hệ có thể cách xa antecedent (từ được bổ nghĩa) hàng chục từ.

**Tầng ngữ nghĩa (semantic):** Trong văn bản dài, đại từ ở câu thứ 10 có thể chỉ về một thực thể được giới thiệu ở câu thứ 2 (coreference). Chủ đề của một đoạn văn được thiết lập dần dần qua nhiều câu liên tiếp.

**Tầng ngữ dụng (pragmatic):** Ý nghĩa thực của một câu có thể phụ thuộc vào toàn bộ ngữ cảnh hội thoại trước đó. "Bạn có thể mở cửa sổ không?" là câu hỏi lịch sự nhờ giúp đỡ, không phải hỏi về khả năng thể chất.

> **Kết luận quan trọng:** Xử lý ngôn ngữ tự nhiên đòi hỏi mô hình có khả năng **nhớ ngữ cảnh** (contextual memory) — duy trì và cập nhật thông tin từ các phần đã đọc để hiểu đúng phần đang xử lý. Đây chính là lý do RNN ra đời.

### 2.3 Hạn chế của Feedforward Neural Network đối với Sequence

Hãy nhớ lại Buổi 1: Feedforward Neural Network (FNN) nhận một vector đầu vào có **kích thước cố định** và tạo ra một vector đầu ra có **kích thước cố định**. Đây là hạn chế căn bản khi áp dụng cho sequence data.

**Hạn chế 1 — Kích thước đầu vào cố định:**

Các câu văn trong thực tế có độ dài khác nhau: từ 3–5 từ (câu ngắn) đến hàng trăm từ (câu phức tạp). FNN yêu cầu input vector có chiều cố định. Để giải quyết, người ta thường dùng mean pooling (lấy trung bình embedding của tất cả từ) — nhưng cách này hoàn toàn **bỏ qua thứ tự từ**:

Câu "Con chó cắn người" và "Người cắn con chó" có cùng mean embedding → FNN không phân biệt được.

**Hạn chế 2 — Không có cơ chế nhớ (memory):**

FNN xử lý toàn bộ input cùng một lúc như một vector tĩnh. Nó không có khái niệm "đang xử lý từ thứ $t$ và nhớ những từ trước đó." Mỗi token trong sequence được xử lý độc lập, không có thông tin về ngữ cảnh.

**Hạn chế 3 — Không chia sẻ tham số theo vị trí:**

Nếu ta cố tình dùng FNN lớn để xử lý sequence bằng cách nối tất cả token embeddings lại thành một vector khổng lồ, mô hình sẽ học một bộ tham số riêng biệt cho mỗi vị trí. Điều này có nghĩa là mô hình phải học lại rằng "một đại từ nhân xưng ở vị trí 1" và "một đại từ nhân xưng ở vị trí 50" có cùng vai trò ngữ pháp — rất lãng phí tham số và khó generalize.

**Hạn chế 4 — Không xử lý được chuỗi dài tùy ý:**

Ngay cả khi có thể padding về độ dài tối đa, FNN không thể generalize tốt sang chuỗi dài hơn chuỗi trong training data.

Những hạn chế này dẫn đến nhu cầu về một kiến trúc mới — một kiến trúc có thể **xử lý chuỗi từng bước, nhớ thông tin từ các bước trước, và chia sẻ tham số theo thời gian**. Đó chính là **Recurrent Neural Network**.

---

## III. Ý TƯỞNG CỐT LÕI CỦA RNN

### 3.1 Hidden State — Trạng thái ẩn

Ý tưởng trung tâm của RNN là đưa vào một **hidden state** (trạng thái ẩn) $\mathbf{h}_t \in \mathbb{R}^{d_h}$ — một vector được cập nhật tại mỗi bước thời gian $t$ và đóng vai trò là **"bộ nhớ"** của mô hình, tóm tắt toàn bộ thông tin từ các bước trước đó đến bước hiện tại.

**Trực giác:** Hãy tưởng tượng bạn đang đọc một cuốn tiểu thuyết. Khi đọc từng trang, não bạn liên tục cập nhật một "trạng thái hiểu biết" — bạn nhớ tên nhân vật, các sự kiện đã xảy ra, mối quan hệ giữa các nhân vật. Khi gặp đại từ "anh ấy" ở trang 200, bạn biết ngay "anh ấy" là ai vì đã tích lũy ngữ cảnh từ 199 trang trước. Hidden state của RNN cố gắng mô hình hóa chính xác cơ chế tích lũy ngữ cảnh này.

Tại mỗi bước thời gian $t$:

- **Input:** Token tại vị trí $t$, được biểu diễn bằng embedding vector $\mathbf{x}_t \in \mathbb{R}^{d_e}$
- **Hidden state trước:** $\mathbf{h}_{t-1} \in \mathbb{R}^{d_h}$ — tóm tắt ngữ cảnh từ $x_1$ đến $x_{t-1}$
- **Hidden state mới:** $\mathbf{h}_t \in \mathbb{R}^{d_h}$ — tóm tắt ngữ cảnh từ $x_1$ đến $x_t$
- **Output (nếu cần):** $\mathbf{y}_t$ — dự đoán tại bước $t$

### 3.2 Cơ chế nhớ thông tin theo thời gian

Cơ chế nhớ của RNN không phải là một bộ nhớ hiển (explicit memory) với địa chỉ và nội dung rõ ràng — mà là **bộ nhớ ngầm (implicit memory)** được mã hóa trong các trọng số của mạng và thể hiện qua giá trị của hidden state.

Thông tin được "nhớ" theo cơ chế sau:

- Tại mỗi bước $t$, hidden state mới $\mathbf{h}_t$ được tính từ **hai nguồn**: (1) token hiện tại $\mathbf{x}_t$ và (2) hidden state trước $\mathbf{h}_{t-1}$.
- Vì $\mathbf{h}_{t-1}$ chứa thông tin từ $\mathbf{h}_{t-2}$, và $\mathbf{h}_{t-2}$ chứa thông tin từ $\mathbf{h}_{t-3}$, v.v., nên theo lý thuyết $\mathbf{h}_t$ chứa thông tin từ toàn bộ lịch sử $x_1, x_2, \ldots, x_t$.
- Quá trình này tạo ra **một chuỗi phụ thuộc (dependency chain)** xuyên suốt toàn bộ sequence.

### 3.3 Mô hình hóa phụ thuộc ngữ cảnh

Nhờ cơ chế hidden state, RNN có thể mô hình hóa xác suất có điều kiện của một từ dựa trên toàn bộ ngữ cảnh trước đó — điều mà n-gram LM không thể thực hiện tốt:

$$
P(w_1, w_2, \ldots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, w_2, \ldots, w_{t-1})
$$

Trong n-gram LM (bigram): $P(w_t \mid w_{t-1})$ — chỉ nhìn 1 từ trước.

Trong trigram LM: $P(w_t \mid w_{t-2}, w_{t-1})$ — chỉ nhìn 2 từ trước.

Trong RNN LM: $P(w_t \mid \mathbf{h}_{t-1})$ trong đó $\mathbf{h}_{t-1}$ lý thuyết mã hóa thông tin từ toàn bộ $w_1, \ldots, w_{t-1}$.

Đây là bước tiến vượt bậc về mặt lý thuyết — RNN không bị giới hạn bởi cửa sổ ngữ cảnh cố định.

---

## IV. KIẾN TRÚC RNN CƠ BẢN

### 4.1 Sơ đồ Unrolled RNN theo thời gian

Có hai cách vẽ sơ đồ RNN: dạng **folded** (gấp lại, với vòng lặp hồi quy) và dạng **unrolled** (trải ra theo thời gian). Dạng unrolled trực quan hơn để hiểu cơ chế hoạt động.

**Dạng Folded (có vòng lặp):**

```
        ┌────────────────────────┐
        │                        │ (tự kết nối)
        ▼                        │
x_t ──→ [ RNN Cell ] ──→ h_t ───┘
                  │
                  ▼
                 y_t
```

**Dạng Unrolled (theo thời gian $t = 1, 2, \ldots, T$):**

```
h_0     h_1          h_2          h_3              h_T
 │       ▲            ▲            ▲                ▲
 │       │            │            │                │
 └──→ [Cell] ──→ [Cell] ──→ [Cell] ──→ ... ──→ [Cell]
        ▲            ▲            ▲                ▲
        │            │            │                │
       x_1          x_2          x_3              x_T
        │            │            │                │
       y_1          y_2          y_3              y_T
```

**Quan sát quan trọng từ sơ đồ:**

1. **Mỗi "Cell" là cùng một bộ tham số** — không phải các lớp khác nhau. RNN "unrolled" về thời gian thực chất là cùng một mạng được áp dụng lặp đi lặp lại.
2. **Thông tin chỉ chảy theo một chiều**: từ $h_0$ → $h_1$ → $h_2$ → ... → $h_T$ (left-to-right trong vanilla RNN). Đây là **causal** (nhân quả): chỉ quá khứ ảnh hưởng đến hiện tại.
3. **$h_0$** thường được khởi tạo bằng vector zero $\mathbf{0}$ — "bắt đầu với bộ nhớ trống".

### 4.2 Công thức cập nhật trạng thái

Công thức tính toán của RNN cơ bản (Vanilla RNN / Elman RNN):

$$
\mathbf{h}_t = f\left( \mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{W}_{xh} \mathbf{x}_t + \mathbf{b}_h \right)
$$

$$
\mathbf{y}_t = g\left( \mathbf{W}_{hy} \mathbf{h}_t + \mathbf{b}_y \right)
$$

Trong đó:

| Ký hiệu            | Kích thước      | Ý nghĩa                                                              |
| -------------------- | ------------------ | ---------------------------------------------------------------------- |
| $\mathbf{x}_t$     | $d_e \times 1$   | Embedding vector của token tại bước$t$                           |
| $\mathbf{h}_{t-1}$ | $d_h \times 1$   | Hidden state từ bước trước                                        |
| $\mathbf{h}_t$     | $d_h \times 1$   | Hidden state tại bước$t$ (output của cell)                       |
| $\mathbf{W}_{xh}$  | $d_h \times d_e$ | Ma trận trọng số: input → hidden                                   |
| $\mathbf{W}_{hh}$  | $d_h \times d_h$ | Ma trận trọng số: hidden → hidden (recurrent weights)              |
| $\mathbf{W}_{hy}$  | $d_o \times d_h$ | Ma trận trọng số: hidden → output                                  |
| $\mathbf{b}_h$     | $d_h \times 1$   | Bias của hidden layer                                                 |
| $\mathbf{b}_y$     | $d_o \times 1$   | Bias của output layer                                                 |
| $f(\cdot)$         | —                 | Activation function của hidden layer (thường là$\tanh$)          |
| $g(\cdot)$         | —                 | Activation function của output layer (softmax, sigmoid, hoặc linear) |

**Viết gọn hơn** bằng cách nối $\mathbf{h}_{t-1}$ và $\mathbf{x}_t$ thành một vector:

$$
\mathbf{h}_t = f\left( \mathbf{W} \begin{bmatrix} \mathbf{h}_{t-1} \\ \mathbf{x}_t \end{bmatrix} + \mathbf{b}_h \right)
$$

trong đó $\mathbf{W} = [\mathbf{W}_{hh} \mid \mathbf{W}_{xh}]$ là ma trận kết hợp kích thước $d_h \times (d_h + d_e)$.

### 4.3 Trọng số chia sẻ theo thời gian (Parameter Sharing)

Một trong những thiết kế quan trọng nhất của RNN chính là **parameter sharing across time steps**: bộ tham số $\{\mathbf{W}_{xh}, \mathbf{W}_{hh}, \mathbf{W}_{hy}, \mathbf{b}_h, \mathbf{b}_y\}$ được **dùng chung cho tất cả các bước thời gian $t = 1, 2, \ldots, T$**.

**Tại sao điều này quan trọng?**

1. **Giảm số tham số cần học:** Thay vì học $T$ bộ tham số khác nhau cho $T$ bước thời gian, RNN chỉ cần học một bộ tham số duy nhất. Điều này giảm đáng kể nguy cơ overfitting và giảm yêu cầu dữ liệu.
2. **Khả năng generalize theo độ dài:** Vì cùng một bộ tham số được dùng ở mọi vị trí, mô hình có thể xử lý các chuỗi dài hơn hoặc ngắn hơn so với training data mà không cần điều chỉnh kiến trúc.
3. **Tính translation invariance theo thời gian:** Một pattern quan trọng (ví dụ: một cụm tính từ-danh từ) sẽ được nhận diện bất kể nó xuất hiện ở đầu, giữa, hay cuối câu — vì cùng một phép biến đổi được áp dụng tại mọi vị trí.

**So sánh với FNN:** Trong FNN, mỗi layer học một phép biến đổi hoàn toàn khác nhau. Nếu mô hình hóa câu 20 từ bằng FNN, mỗi trong 20 "vị trí" sẽ cần tham số riêng → không thể generalize và lãng phí tham số.

**Tổng số tham số của Vanilla RNN:**

$$
N_{\text{params}} = d_h \times d_e + d_h \times d_h + d_h + d_o \times d_h + d_o
$$

$$
= d_h(d_e + d_h + 1) + d_o(d_h + 1)
$$

Với $d_e = 300$ (embedding), $d_h = 256$ (hidden), $d_o = 10$ (output classes):
$N_{\text{params}} = 256 \times (300 + 256 + 1) + 10 \times (256 + 1) = 256 \times 557 + 10 \times 257 = 142{,}592 + 2{,}570 = 145{,}162$ — rất nhỏ gọn.

### 4.4 Hàm kích hoạt (Activation Function)

Trong Vanilla RNN, hàm kích hoạt $f(\cdot)$ của hidden state thường là $\tanh$ (hyperbolic tangent):

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

**Tại sao $\tanh$ được ưa chuộng hơn ReLU cho hidden state của RNN?**

1. **Bounded output:** $\tanh$ trả về giá trị trong $(-1, 1)$. Điều này quan trọng vì hidden state được nhân với $\mathbf{W}_{hh}$ lặp đi lặp lại qua nhiều bước thời gian. Nếu dùng ReLU (không bounded), giá trị hidden state có thể tăng trưởng theo cấp số nhân qua các bước, gây **exploding gradient** nghiêm trọng.
2. **Zero-centered:** $\tanh$ có giá trị trung bình bằng 0 (khác với sigmoid có giá trị trung bình 0.5), giúp gradient không bị thiên lệch (biased) về một phía trong quá trình backpropagation.
3. **Gradient không bằng 0 gần gốc:** Trong vùng $x$ gần 0, $\tanh'(x) \approx 1$, đảm bảo gradient không biến mất ngay lập tức (dù vẫn bị vanishing với chuỗi dài, như sẽ thảo luận ở Phần VI).

---

## V. LAN TRUYỀN NGƯỢC QUA THỜI GIAN — BACKPROPAGATION THROUGH TIME (BPTT)

### 5.1 Nguyên lý hoạt động

BPTT (Backpropagation Through Time) là thuật toán tính gradient để huấn luyện RNN. Về bản chất, BPTT **unfold RNN theo thời gian** và áp dụng backpropagation tiêu chuẩn lên đồ thị tính toán (computational graph) đã được unfold.

**Quy trình tổng quát:**

**Bước 1 — Forward Pass:** Tính toán $\mathbf{h}_t$ và $\mathbf{y}_t$ cho tất cả $t = 1, \ldots, T$ từ trái sang phải. Lưu lại tất cả các intermediate values ($\mathbf{h}_t$, $\mathbf{x}_t$) để dùng trong backward pass.

**Bước 2 — Tính Loss:** Tính loss function $\mathcal{L}_t$ tại mỗi bước (nếu cần output tại mỗi bước) hoặc chỉ tại bước cuối. Tổng loss:

$$
\mathcal{L} = \sum_{t=1}^{T} \mathcal{L}_t
$$

Ví dụ với language modeling (dự đoán từ tiếp theo), $\mathcal{L}_t = -\log P(w_{t+1} \mid \mathbf{h}_t)$.

**Bước 3 — Backward Pass (BPTT):** Tính gradient của $\mathcal{L}$ theo tất cả tham số bằng cách lan truyền gradient ngược từ $t = T$ về $t = 1$.

Gradient của loss theo hidden state tại bước $t$:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{h}_t} = \frac{\partial \mathcal{L}_t}{\partial \mathbf{h}_t} + \frac{\partial \mathcal{L}}{\partial \mathbf{h}_{t+1}} \cdot \frac{\partial \mathbf{h}_{t+1}}{\partial \mathbf{h}_t}
$$

Thành phần đầu là contribution trực tiếp từ loss tại bước $t$. Thành phần thứ hai là gradient "chảy ngược" từ bước $t+1$ — đây chính là nguồn gốc của chuỗi phụ thuộc mà sẽ gây ra vấn đề vanishing/exploding gradient.

Gradient theo recurrent weight matrix $\mathbf{W}_{hh}$:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}_{hh}} = \sum_{t=1}^{T} \frac{\partial \mathcal{L}_t}{\partial \mathbf{W}_{hh}}
$$

Vì $\mathbf{W}_{hh}$ được dùng chia sẻ ở mọi bước, gradient theo $\mathbf{W}_{hh}$ là **tổng của gradient từ tất cả các bước thời gian** — đây là hệ quả trực tiếp của parameter sharing.

**Chuỗi nhân gradient qua $k$ bước thời gian** (từ $t+k$ về $t$):

$$
\frac{\partial \mathbf{h}_{t+k}}{\partial \mathbf{h}_t} = \prod_{j=1}^{k} \frac{\partial \mathbf{h}_{t+j}}{\partial \mathbf{h}_{t+j-1}} = \prod_{j=1}^{k} \mathbf{W}_{hh}^T \cdot \text{diag}\left(f'(\mathbf{h}_{t+j-1})\right)
$$

Đây là tích của $k$ ma trận — cội nguồn của cả vanishing gradient lẫn exploding gradient, sẽ được phân tích kỹ trong Phần VI.

### 5.2 Độ phức tạp tính toán

**Time complexity:** $O(T \cdot d_h^2)$ cho mỗi iteration (forward + backward), trong đó $T$ là độ dài chuỗi và $d_h$ là chiều hidden state. Phép nhân ma trận $\mathbf{W}_{hh} \mathbf{h}_{t-1}$ tốn $O(d_h^2)$ và phải thực hiện $T$ lần.

**Space complexity:** $O(T \cdot d_h)$ vì cần lưu tất cả $T$ hidden states trong forward pass để dùng trong backward pass. Đây là **chi phí bộ nhớ đáng kể** khi $T$ lớn (câu dài, đoạn văn).

**Vấn đề về tính tuần tự (sequential bottleneck):** Forward pass của RNN phải tính $\mathbf{h}_1 \to \mathbf{h}_2 \to \ldots \to \mathbf{h}_T$ theo thứ tự — không thể song song hóa! Đây là hạn chế tốc độ căn bản so với Transformer (sẽ học ở buổi sau), vốn có thể xử lý toàn bộ sequence song song.

### 5.3 Truncated BPTT

Với chuỗi rất dài ($T$ lớn), full BPTT gặp hai vấn đề nghiêm trọng:

1. **Memory:** Phải lưu toàn bộ $T$ hidden states → tốn nhiều RAM/VRAM.
2. **Vanishing gradient:** Gradient từ cuối chuỗi lan về đầu chuỗi qua $T$ bước nhân → gradient biến mất.

**Truncated BPTT** (Williams & Peng, 1990) giải quyết bằng cách:

- Chia chuỗi dài thành các **chunk** có độ dài cố định $\tau$ (thường $\tau = 35$ cho language modeling).
- Thực hiện forward pass qua toàn bộ chunk, nhưng backward pass chỉ lan truyền gradient **$k$ bước về trước** ($k \leq \tau$).
- Hidden state được truyền giữa các chunk (forward pass), nhưng **gradient không được truyền qua ranh giới chunk** (backward pass).

```
Chuỗi dài:  [x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12]

Full BPTT:  gradient chảy từ x12 tất cả về x1 (12 bước)

Truncated BPTT (τ=4):
Chunk 1: [x1 x2 x3 x4]  → gradient lan từ x4 về x1 (4 bước)
Chunk 2: [x5 x6 x7 x8]  → gradient lan từ x8 về x5 (4 bước), 
                            h4 được forward pass nhưng gradient STOP tại đây
Chunk 3: [x9 x10 x11 x12] → tương tự
```

**Đánh đổi của Truncated BPTT:** Nhanh hơn và tiết kiệm bộ nhớ hơn, nhưng mô hình không thể học các phụ thuộc dài hơn $k$ bước qua backward pass. Trong thực tế, đây không phải vấn đề quá lớn vì vanilla RNN vốn đã khó học long-range dependencies do vanishing gradient (như sẽ thảo luận tiếp theo).

---

## VI. VẤN ĐỀ CỦA RNN

### 6.1 Vanishing Gradient — Gradient Biến Mất

#### Phân tích toán học

Nhớ lại công thức chuỗi nhân gradient qua $k$ bước:

$$
\frac{\partial \mathbf{h}_{t+k}}{\partial \mathbf{h}_t} = \prod_{j=1}^{k} \mathbf{W}_{hh}^T \cdot \text{diag}\left(f'(\mathbf{h}_{t+j-1})\right)
$$

Đây là tích của $k$ ma trận. Phân tích eigenvalue cho thấy: nếu eigenvalue lớn nhất của $\mathbf{W}_{hh}$ (ký hiệu $\lambda_{\max}$) thỏa mãn $\lambda_{\max} < 1$, thì norm của tích ma trận này **giảm theo hàm mũ** với $k$:

$$
\left\| \frac{\partial \mathbf{h}_{t+k}}{\partial \mathbf{h}_t} \right\| \approx (\lambda_{\max})^k \to 0 \text{ khi } k \to \infty
$$

Thêm vào đó, đạo hàm của $\tanh$ bị chặn bởi 1:

$$
\tanh'(x) = 1 - \tanh^2(x) \leq 1
$$

và thực tế thường nhỏ hơn nhiều khi $|x|$ lớn (ở vùng "bão hòa" của $\tanh$). Vì vậy, mỗi bước nhân gradient với một hệ số $< 1$, và sau $k$ bước:

$$
\text{gradient} \propto \left( \gamma \cdot \lambda_{\max} \right)^k \ll 1 \quad \text{khi } k \text{ lớn}
$$

trong đó $\gamma = \max_x |\tanh'(x)| = 1$ nhưng hiệu dụng thường $< 1$.

#### Hậu quả thực tiễn

Khi gradient từ bước $t+k$ lan về bước $t$ gần bằng 0, mô hình **không thể học được** rằng token tại vị trí $t$ có ảnh hưởng đến loss tại vị trí $t+k$. Nói cách khác:

- Mô hình chỉ học được các **short-range dependencies** — phụ thuộc giữa các từ gần nhau.
- Các **long-range dependencies** — phụ thuộc giữa các từ cách nhau nhiều bước — bị "lãng quên" trong hidden state và không thể học được qua gradient.

**Ví dụ cụ thể về long-range dependency trong tiếng Việt:**

> "Những sinh viên vừa tốt nghiệp chương trình đào tạo kỹ sư phần mềm mà chúng tôi đã giới thiệu trong bài báo năm ngoái **đã** nhận được việc làm tốt."

Chủ ngữ "Những sinh viên" ở đầu câu quyết định dạng chia của động từ "**đã** nhận" ở cuối câu, cách nhau hàng chục từ. RNN vanilla gặp khó khăn nghiêm trọng với loại phụ thuộc như thế này.

#### Trực giác hình học

Hãy tưởng tượng một quả bóng lăn xuống một sườn núi rất thoải (gradient rất nhỏ). Dù sườn núi thực sự dốc ở phía xa, quả bóng không thể "cảm nhận" được độ dốc từ xa — nó chỉ phản ứng với địa hình ngay dưới chân. Vanishing gradient là khi "tín hiệu phản hồi" từ lỗi tại bước $t+k$ không đủ mạnh để "chỉ đường" cho tham số tại bước $t$.

### 6.2 Exploding Gradient — Gradient Bùng Nổ

#### Phân tích toán học

Ngược lại với vanishing gradient, nếu eigenvalue lớn nhất của $\mathbf{W}_{hh}$ thỏa mãn $\lambda_{\max} > 1$:

$$
\left\| \frac{\partial \mathbf{h}_{t+k}}{\partial \mathbf{h}_t} \right\| \approx (\lambda_{\max})^k \to \infty \text{ khi } k \to \infty
$$

Gradient tăng theo cấp số nhân, gây ra bước cập nhật cực lớn:

$$
\mathbf{W} \leftarrow \mathbf{W} - \eta \cdot \nabla_{\mathbf{W}} \mathcal{L}
$$

Khi $\|\nabla_{\mathbf{W}} \mathcal{L}\|$ rất lớn, cập nhật tham số "nhảy" sang vùng hoàn toàn khác của parameter space → training mất ổn định.

#### Dấu hiệu nhận biết

- Loss đột ngột tăng vọt hoặc thành `NaN` trong quá trình training.
- Gradient norm khi monitoring thấy các spike bất thường.
- Tham số mạng trở thành `inf` hoặc `NaN`.

#### Giải pháp: Gradient Clipping

Exploding gradient có giải pháp đơn giản và hiệu quả: **Gradient Clipping** (Pascanu et al., 2013).

**Gradient norm clipping:** Nếu norm của gradient vượt quá ngưỡng $\theta$, rescale toàn bộ gradient:

$$
\mathbf{g} \leftarrow \begin{cases} \mathbf{g} & \text{nếu } \|\mathbf{g}\| \leq \theta \\ \frac{\theta}{\|\mathbf{g}\|} \cdot \mathbf{g} & \text{nếu } \|\mathbf{g}\| > \theta \end{cases}
$$

Trong đó $\mathbf{g}$ là vector gradient của toàn bộ tham số, và $\theta$ là ngưỡng clipping (thường từ 1 đến 5).

Cách này **bảo toàn hướng** của gradient (không thay đổi chiều tốt nhất để cập nhật) nhưng giới hạn độ lớn — an toàn hơn nhiều so với clipping từng thành phần riêng lẻ (value clipping).

Trong PyTorch: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)`

### 6.3 Khó học phụ thuộc dài hạn (Long-Range Dependencies)

Đây là hậu quả tổng hợp của cả hai vấn đề trên — và là lý do căn bản nhất khiến Vanilla RNN không đủ mạnh cho nhiều bài toán NLP thực tế.

**Vấn đề về "bộ nhớ" bị giới hạn:**

Qua nhiều bước thời gian, hidden state $\mathbf{h}_t$ liên tục bị ghi đè bởi thông tin mới từ $\mathbf{x}_t$. Thông tin từ các bước rất xa (như $\mathbf{x}_1$ khi $t$ lớn) dần bị "xóa" khỏi hidden state — không phải vì mô hình "chọn quên", mà vì cơ chế cập nhật tuyến tính không có khả năng kiểm soát thông tin nào cần giữ và thông tin nào cần bỏ.

**Thí nghiệm tư duy:**

Huấn luyện RNN trên bài toán: "Nhớ màu sắc xuất hiện ở đầu câu và lặp lại nó ở cuối câu."

Ví dụ: Input = "Chiếc xe màu **đỏ** đang chạy trên đường dài và người lái xe mệt mỏi dừng lại vì __" → Output = "**đỏ**"

Khi câu ngắn (khoảng cách = 5 từ): RNN học được tốt.
Khi câu dài (khoảng cách = 20–30 từ): Accuracy sụt giảm mạnh.
Khi khoảng cách = 50+ từ: Vanilla RNN gần như không học được.

> **Đây chính là động lực ra đời của LSTM (Long Short-Term Memory)** — được thiết kế đặc biệt để giải quyết vấn đề long-range dependency thông qua cơ chế **gating**: kiểm soát có chọn lọc thông tin nào được giữ lại, thông tin nào được cập nhật, và thông tin nào được đưa ra output. LSTM và GRU sẽ là chủ đề chính của Buổi 4.

---

## VII. CÁC BIẾN THỂ RNN THEO CẤU TRÚC ĐẦU VÀO/ĐẦU RA

Sức mạnh của RNN nằm ở tính linh hoạt về cấu trúc. Tùy thuộc vào bài toán, ta có thể sắp xếp đầu vào và đầu ra theo nhiều cách khác nhau.

### 7.1 One-to-One (Vanilla Neural Network)

```
x ──→ [RNN] ──→ y
```

Một input, một output — đây thực chất không khác FNN. Không khai thác tính tuần tự. Thường không được gọi là "RNN mode" thực sự.

**Ứng dụng:** Image classification, binary classification với single input vector.

### 7.2 One-to-Many (Sequence Generation)

```
x ──→ [Cell] ──→ y_1
        ↓
      [Cell] ──→ y_2
        ↓
      [Cell] ──→ y_3
        ↓
       ...
```

Một input duy nhất sinh ra một chuỗi output. Input $x$ thường là seed vector (có thể là embedding của một từ, một vector đặc trưng ảnh, v.v.). Từ bước thứ hai trở đi, $x_t$ thường là output $y_{t-1}$ từ bước trước (autoregressive generation).

**Ứng dụng NLP:**

- **Image Captioning:** Input = feature vector của ảnh (từ CNN), output = chuỗi từ mô tả ảnh.
- **Music Generation:** Input = seed note/chord, output = chuỗi nốt nhạc.
- **Story Generation:** Input = first word/topic vector, output = toàn bộ câu chuyện.

### 7.3 Many-to-One (Sequence Classification)

```
x_1 ──→ [Cell]
           ↓
x_2 ──→ [Cell]
           ↓
x_3 ──→ [Cell]
           ↓
          ...
           ↓
x_T ──→ [Cell] ──→ y
```

Chuỗi input, một output duy nhất ở cuối. Hidden state cuối cùng $\mathbf{h}_T$ "tóm tắt" toàn bộ sequence và được đưa vào classifier.

**Ứng dụng NLP:**

- **Sentiment Analysis:** Đọc toàn bộ review → "Tích cực" / "Tiêu cực"
- **Text Classification:** Phân loại topic của bài báo
- **Question Answering (Yes/No):** Đọc câu hỏi → trả lời có/không
- **Spam Detection:** Phân loại email là spam hay không

### 7.4 Many-to-Many — Cùng độ dài (Synced)

```
x_1 ──→ [Cell] ──→ y_1
           ↓
x_2 ──→ [Cell] ──→ y_2
           ↓
x_3 ──→ [Cell] ──→ y_3
           ↓
          ...
           ↓
x_T ──→ [Cell] ──→ y_T
```

Chuỗi input và chuỗi output có cùng độ dài. Mỗi bước thời gian đều tạo ra một output.

**Ứng dụng NLP:**

- **Part-of-Speech Tagging (POS):** Mỗi từ → POS tag (danh từ, động từ, tính từ...)
- **Named Entity Recognition (NER):** Mỗi từ → nhãn entity (B-PER, I-PER, O...)
- **Chunking:** Mỗi từ → chunk tag
- **Language Modeling (token-level):** Mỗi token → xác suất phân phối của token tiếp theo

### 7.5 Many-to-Many — Khác độ dài (Encoder-Decoder / Seq2Seq)

```
ENCODER:                    DECODER:
x_1 ──→ [Cell]             [Cell] ──→ y_1
           ↓                  ↑  ↓
x_2 ──→ [Cell]      c ────→ [Cell] ──→ y_2
           ↓                     ↓
x_3 ──→ [Cell] → c          [Cell] ──→ y_3
```

Input sequence và output sequence có độ dài khác nhau, thông qua một **context vector** $\mathbf{c}$ (thường là $\mathbf{h}_T$ của Encoder) làm cầu nối.

**Ứng dụng NLP:**

- **Machine Translation:** "I love NLP" (3 từ Anh) → "Tôi yêu NLP" (3 từ Việt, có thể khác độ dài)
- **Text Summarization:** Bài báo dài → Tóm tắt ngắn
- **Question Answering:** Câu hỏi + Context → Câu trả lời
- **Dialogue Systems:** Utterance của user → Response của bot

---

## VIII. ỨNG DỤNG CỦA RNN TRONG NLP

### 8.1 Language Modeling (Mô hình ngôn ngữ)

Language Modeling là bài toán "kinh điển" nhất của RNN. Mục tiêu: ước lượng xác suất của chuỗi từ, hay equivalently, dự đoán từ tiếp theo trong chuỗi.

**Cách hoạt động:**

- Input tại bước $t$: embedding của từ $w_t$
- Output tại bước $t$: phân phối xác suất $P(w_{t+1} \mid w_1, \ldots, w_t)$
- Loss: Cross-entropy trung bình trên toàn bộ chuỗi
- Metric đánh giá: **Perplexity** — $\text{PPL} = e^{-\frac{1}{T}\sum_t \log P(w_{t+1}|w_1,\ldots,w_t)}$ — giá trị thấp hơn là tốt hơn

**Ứng dụng downstream:** Tự động hoàn thành văn bản, spell checking, speech recognition, đánh giá chất lượng câu trong MT.

### 8.2 Text Classification (Phân loại văn bản)

Sử dụng cấu trúc **Many-to-One**: đọc toàn bộ văn bản, lấy hidden state cuối $\mathbf{h}_T$ làm feature vector, đưa qua linear classifier.

Cải tiến phổ biến: thay vì chỉ dùng $\mathbf{h}_T$, dùng **mean pooling** hoặc **max pooling** trên toàn bộ sequence hidden states $\{\mathbf{h}_1, \ldots, \mathbf{h}_T\}$ — giảm nguy cơ thông tin ở đầu chuỗi bị "quên" bởi hidden state cuối.

### 8.3 POS Tagging (Gán nhãn từ loại)

Sử dụng cấu trúc **Many-to-Many (synced)**. Mỗi từ được gán một POS tag dựa trên cả từ đó lẫn ngữ cảnh xung quanh.

**Ví dụ:**

```
Input:  Tôi    đang   học    sâu     máy
POS:    PRON   ADV    VERB   ADJ/ADV NOUN
```

RNN tự nhiên phù hợp cho POS tagging vì POS của một từ phụ thuộc mạnh vào các từ trước đó (ví dụ: sau danh từ thường là động từ).

### 8.4 Named Entity Recognition (NER)

Tương tự POS tagging, NER cũng dùng Many-to-Many (synced) với **BIO tagging scheme**:

- **B-TYPE:** Beginning of an entity of type TYPE
- **I-TYPE:** Inside an entity of type TYPE
- **O:** Outside any entity

**Ví dụ:**

```
Input:   Nguyễn  Văn   An   làm  việc  tại  Hà    Nội
Tags:    B-PER   I-PER I-PER O    O     O    B-LOC I-LOC
```

Trong thực tế, **BiLSTM-CRF** (Bidirectional LSTM + Conditional Random Field) là kiến trúc chuẩn cho NER trong giai đoạn 2016–2018, đạt kết quả SOTA trước khi bị BERT vượt qua.

### 8.5 Machine Translation — Encoder cơ bản

Sử dụng Encoder-Decoder (Seq2Seq). Kiến trúc Seq2Seq cơ bản với RNN:

**Encoder:** RNN đọc câu nguồn từ trái sang phải, hidden state cuối cùng $\mathbf{c} = \mathbf{h}_T^{\text{enc}}$ là **context vector** tóm tắt câu nguồn.

**Decoder:** RNN khác (tham số độc lập) sinh câu đích từng từ một. Hidden state ban đầu của decoder được khởi tạo từ context vector $\mathbf{c}$.

**Hạn chế của Seq2Seq cơ bản:** Toàn bộ thông tin câu nguồn (có thể rất dài) phải được nén vào một vector $\mathbf{c}$ duy nhất có chiều cố định — **information bottleneck** nghiêm trọng. Đây chính là động lực ra đời của **Attention Mechanism** (sẽ học ở Buổi 5).

---

## IX. VÍ DỤ MINH HỌA TRỰC QUAN HOẠT ĐỘNG CỦA RNN TRÊN MỘT CÂU

Hãy theo dõi chi tiết cách RNN xử lý câu: **"Bộ phim này rất hay"** cho bài toán phân tích cảm xúc.

### Thiết lập

- Vocabulary: {"bộ": 1, "phim": 2, "này": 3, "rất": 4, "hay": 5}
- Embedding dimension $d_e = 4$, Hidden dimension $d_h = 3$
- Activation: $\tanh$

Giả sử (đơn giản hóa) các embedding vectors sau khi Word2Vec training:

```
v("bộ")   = [0.1,  0.2, -0.1,  0.3]
v("phim") = [0.5,  0.4,  0.2,  0.1]
v("này")  = [0.2, -0.1,  0.3,  0.2]
v("rất")  = [0.3,  0.6,  0.1, -0.2]
v("hay")  = [0.8,  0.7,  0.5,  0.3]
```

Giả sử (giả định) sau training, $\mathbf{W}_{hh}$, $\mathbf{W}_{xh}$, $\mathbf{b}_h$ đã được học. Khởi tạo:

```
h_0 = [0, 0, 0]  (vector zero)
```

### Forward Pass từng bước

**Bước $t=1$: Xử lý từ "Bộ"**

```
Input:       x_1 = v("bộ") = [0.1, 0.2, -0.1, 0.3]
Prev state:  h_0 = [0, 0, 0]

Tính:  pre_act = W_hh · h_0 + W_xh · x_1 + b_h
       h_1 = tanh(pre_act)

Kết quả (giả định): h_1 = [0.09, 0.18, -0.09]
```

Ý nghĩa ngữ nghĩa của $h_1$: Tóm tắt ngữ cảnh chỉ từ "Bộ" — thông tin rất hạn chế. Hidden state phản ánh đặc trưng hình thái và vị trí của từ này trong không gian embedding.

**Bước $t=2$: Xử lý từ "phim"**

```
Input:       x_2 = v("phim") = [0.5, 0.4, 0.2, 0.1]
Prev state:  h_1 = [0.09, 0.18, -0.09]

Tính:  pre_act = W_hh · h_1 + W_xh · x_2 + b_h
       h_2 = tanh(pre_act)

Kết quả (giả định): h_2 = [0.42, 0.35, 0.14]
```

Ý nghĩa: $h_2$ bây giờ mã hóa thông tin của cả "bộ phim" — một cụm danh từ liên quan đến lĩnh vực điện ảnh/giải trí. Mô hình bắt đầu "hiểu" topic của câu.

**Bước $t=3$: Xử lý từ "này"**

```
Input:       x_3 = v("này") = [0.2, -0.1, 0.3, 0.2]
Prev state:  h_2 = [0.42, 0.35, 0.14]

h_3 = tanh(W_hh · h_2 + W_xh · x_3 + b_h)

Kết quả (giả định): h_3 = [0.38, 0.28, 0.19]
```

Ý nghĩa: "này" là từ chỉ định — h_3 cập nhật thêm thông tin rằng đây là một bộ phim cụ thể đang được nhắc đến.

**Bước $t=4$: Xử lý từ "rất"**

```
Input:       x_4 = v("rất") = [0.3, 0.6, 0.1, -0.2]
Prev state:  h_3 = [0.38, 0.28, 0.19]

h_4 = tanh(W_hh · h_3 + W_xh · x_4 + b_h)

Kết quả (giả định): h_4 = [0.45, 0.52, 0.16]
```

Ý nghĩa: "rất" là từ intensifier — h_4 bắt đầu "dự đoán" rằng từ tiếp theo sẽ là tính từ mang tính chất mạnh (tích cực hoặc tiêu cực).

**Bước $t=5$: Xử lý từ "hay"**

```
Input:       x_5 = v("hay") = [0.8, 0.7, 0.5, 0.3]
Prev state:  h_4 = [0.45, 0.52, 0.16]

h_5 = tanh(W_hh · h_4 + W_xh · x_5 + b_h)

Kết quả (giả định): h_5 = [0.72, 0.68, 0.47]
```

Ý nghĩa: "hay" là tính từ tích cực mạnh — kết hợp với "rất" từ bước trước và ngữ cảnh "bộ phim này", h_5 nên mã hóa thông tin cảm xúc **tích cực mạnh**.

### Phân loại cuối cùng

```
Sentiment output:
  y = softmax(W_hy · h_5 + b_y)
  y = [P(tiêu cực), P(tích cực)]
  y ≈ [0.08, 0.92]  → Tích cực (confidence 92%)
```

### Nhận xét sư phạm

Quan sát qua ví dụ này:

1. **Thông tin lan truyền:** $h_5$ chứa thông tin từ tất cả 5 từ, không chỉ từ "hay". Sự kết hợp "rất hay" → "rất tích cực" được mã hóa qua hai bước liên tiếp.
2. **Ngữ cảnh ảnh hưởng đến output:** Nếu câu là "Bộ phim này rất **dở**", chỉ thay đổi $h_5$ do $x_5 = v(\text{"dở"})$ khác, toàn bộ ngữ cảnh trước (h_4) vẫn giữ nguyên → output sẽ là "tiêu cực". Đây là cách ngữ cảnh bối cảnh ảnh hưởng đến phán quyết cuối cùng.
3. **Tín hiệu negation:** Nếu câu là "Bộ phim này **không** hay", từ "không" sẽ tạo ra một $h_4'$ rất khác với $h_4$ (không có "không"), và mặc dù "hay" có embedding tích cực, ngữ cảnh phủ định từ $h_4'$ sẽ "lật ngược" output → "tiêu cực". Đây là một khả năng mà FNN + mean pooling không thể làm được.

---

## X. THỰC HÀNH TRÊN LỚP

> **Môi trường:** Google Colab (GPU runtime) hoặc máy có CUDA.
> **Cài đặt:** `pip install torch torchtext`

### 10.1 Pipeline đầy đủ: RNN cho Phân loại Cảm xúc

```python
# ============================================================
# BUỔI 3 — THỰC HÀNH: RNN CHO PHÂN LOẠI CẢM XÚC VĂN BẢN
# Deep Learning trong NLP
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import numpy as np
import random
import time

# Fix seed để kết quả tái lập được
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Thiết bị đang sử dụng: {device}")
```

```python
# ============================================================
# BƯỚC 1: CHUẨN BỊ DỮ LIỆU
# ============================================================

# Dataset mẫu tiếng Việt — trong thực tế thay bằng dataset lớn hơn
# Nhãn: 1 = tích cực, 0 = tiêu cực
raw_data = [
    # Tích cực (label=1)
    ("bộ phim này thực sự tuyệt vời và cảm động vô cùng", 1),
    ("diễn xuất của các diễn viên rất xuất sắc và chuyên nghiệp", 1),
    ("cốt truyện hấp dẫn và kịch bản được viết rất tốt", 1),
    ("tôi rất thích bộ phim này và sẽ xem lại nhiều lần", 1),
    ("âm nhạc và hình ảnh đẹp làm tăng thêm cảm xúc", 1),
    ("đây là một trong những bộ phim hay nhất tôi từng xem", 1),
    ("diễn viên chính diễn xuất rất thuyết phục và sâu sắc", 1),
    ("nội dung ý nghĩa và thông điệp tích cực cho người xem", 1),
    ("phim này xứng đáng được đánh giá cao và nhiều giải thưởng", 1),
    ("tôi vô cùng bị cuốn hút từ đầu đến cuối phim", 1),
    ("kịch bản sáng tạo và cách kể chuyện rất độc đáo thú vị", 1),
    ("bộ phim để lại ấn tượng sâu sắc và khó quên trong tôi", 1),
    ("cảnh quay đẹp và kỹ xảo ấn tượng vượt trội so với phim thường", 1),
    ("đây là tác phẩm điện ảnh đỉnh cao của năm nay", 1),
    ("tôi rất hài lòng với trải nghiệm xem phim tuyệt vời này", 1),
    # Tiêu cực (label=0)
    ("bộ phim này thực sự rất chán và nhàm chán đến ngủ gật", 0),
    ("diễn xuất của diễn viên quá kém và không thuyết phục chút nào", 0),
    ("cốt truyện lộn xộn và kịch bản không có chiều sâu gì cả", 0),
    ("tôi rất thất vọng và hối tiếc vì đã bỏ tiền xem phim này", 0),
    ("âm nhạc ồn ào và khó chịu làm người xem mất tập trung", 0),
    ("đây là bộ phim dở tệ nhất mà tôi từng xem trong đời", 0),
    ("diễn viên không có cảm xúc và diễn rất giả tạo thiếu tự nhiên", 0),
    ("nội dung vô nghĩa và thông điệp không rõ ràng khó hiểu", 0),
    ("phim này không xứng đáng với số tiền và thời gian bỏ ra", 0),
    ("tôi đã phải bỏ ra giữa chừng vì quá chán không xem được", 0),
    ("kịch bản đơn điệu và cách kể chuyện rất cũ kỹ lỗi thời", 0),
    ("bộ phim không để lại ấn tượng gì và rất dễ quên ngay", 0),
    ("cảnh quay xấu và kỹ xảo kém chất lượng rất thấp tệ hại", 0),
    ("đây là tác phẩm thất bại hoàn toàn và không nên xem", 0),
    ("tôi rất không hài lòng và cảm thấy lãng phí thời gian quý báu", 0),
]

# Xáo trộn và chia train/test (80/20)
random.shuffle(raw_data)
split = int(0.8 * len(raw_data))
train_data = raw_data[:split]
test_data  = raw_data[split:]

print(f"Kích thước tập train: {len(train_data)}")
print(f"Kích thước tập test:  {len(test_data)}")
print(f"Ví dụ train (3 đầu): {train_data[:3]}")
```

```python
# ============================================================
# BƯỚC 2: XÂY DỰNG VOCABULARY
# ============================================================

class Vocabulary:
    """
    Xây dựng và quản lý từ điển (vocabulary) cho mô hình.
    Hỗ trợ các special tokens: PAD, UNK.
    """
    PAD_TOKEN = '<PAD>'  # Token padding (chỉ số 0)
    UNK_TOKEN = '<UNK>'  # Token unknown (chỉ số 1)

    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        # Khởi tạo với special tokens
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self.word_freq = Counter()

    def build_vocab(self, sentences: list):
        """Xây dựng vocab từ danh sách câu."""
        for sentence in sentences:
            self.word_freq.update(sentence.lower().split())

        for word, freq in self.word_freq.items():
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

        print(f"Vocabulary size: {len(self.word2idx)} từ")
        print(f"  - Special tokens: 2 (<PAD>, <UNK>)")
        print(f"  - Regular words: {len(self.word2idx) - 2}")

    def encode(self, sentence: str, max_len: int = 50) -> list:
        """
        Chuyển câu thành danh sách chỉ số.
        Cắt ngắn nếu quá dài, trả về UNK nếu từ không có trong vocab.
        """
        tokens = sentence.lower().split()[:max_len]
        return [self.word2idx.get(t, self.word2idx[self.UNK_TOKEN])
                for t in tokens]

    def __len__(self):
        return len(self.word2idx)

# Xây dựng vocab chỉ từ training data (QUAN TRỌNG: không dùng test data)
vocab = Vocabulary(min_freq=1)
train_sentences = [text for text, _ in train_data]
vocab.build_vocab(train_sentences)
```

```python
# ============================================================
# BƯỚC 3: PYTORCH DATASET VÀ DATALOADER
# ============================================================

class SentimentDataset(Dataset):
    """
    PyTorch Dataset cho bài toán phân loại cảm xúc.
    Xử lý padding để các câu trong cùng batch có cùng độ dài.
    """
    def __init__(self, data: list, vocab: Vocabulary, max_len: int = 50):
        self.samples = []
        for text, label in data:
            indices = vocab.encode(text, max_len)
            self.samples.append({
                'indices': indices,
                'length': len(indices),      # Độ dài thực của câu (trước padding)
                'label': label
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch: list):
    """
    Custom collate function để xử lý padding động (dynamic padding).
    Thay vì padding về max_len cố định, padding về độ dài lớn nhất trong batch.
    Điều này tiết kiệm tính toán khi batch có nhiều câu ngắn.
    """
    lengths = [item['length'] for item in batch]
    max_len_in_batch = max(lengths)

    padded_sequences = []
    for item in batch:
        seq = item['indices']
        # Thêm 0 (PAD token index) vào cuối cho đủ độ dài
        pad_count = max_len_in_batch - len(seq)
        padded_sequences.append(seq + [0] * pad_count)

    return {
        'sequences': torch.tensor(padded_sequences, dtype=torch.long),
        'lengths':   torch.tensor(lengths, dtype=torch.long),
        'labels':    torch.tensor([item['label'] for item in batch],
                                  dtype=torch.long)
    }


# Tạo Dataset và DataLoader
BATCH_SIZE = 8
MAX_LEN    = 50

train_dataset = SentimentDataset(train_data, vocab, MAX_LEN)
test_dataset  = SentimentDataset(test_data,  vocab, MAX_LEN)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

# Kiểm tra một batch
sample_batch = next(iter(train_loader))
print(f"\nKiểm tra một batch:")
print(f"  sequences shape: {sample_batch['sequences'].shape}")  # (B, T)
print(f"  lengths:         {sample_batch['lengths']}")
print(f"  labels:          {sample_batch['labels']}")
```

```python
# ============================================================
# BƯỚC 4: ĐỊNH NGHĨA MÔ HÌNH RNN
# ============================================================

class SentimentRNN(nn.Module):
    """
    Mô hình RNN cho phân loại cảm xúc văn bản.

    Kiến trúc: Embedding → RNN → Mean/Last Pooling → Linear Classifier

    Args:
        vocab_size:    Kích thước từ điển
        embed_dim:     Chiều của word embedding
        hidden_dim:    Chiều của hidden state RNN
        output_dim:    Số lớp phân loại (2 cho binary sentiment)
        n_layers:      Số lớp RNN xếp chồng (stacked RNN)
        dropout:       Tỉ lệ dropout để regularization
        pad_idx:       Chỉ số của PAD token (để embedding PAD = 0)
        pooling:       Phương pháp pooling: 'last' hoặc 'mean'
    """
    def __init__(
        self,
        vocab_size:  int,
        embed_dim:   int,
        hidden_dim:  int,
        output_dim:  int,
        n_layers:    int   = 1,
        dropout:     float = 0.3,
        pad_idx:     int   = 0,
        pooling:     str   = 'last'
    ):
        super(SentimentRNN, self).__init__()
        self.pooling = pooling
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # ---- Layer 1: Embedding ----
        # Chuyển word index → dense vector
        # padding_idx=0 đảm bảo embedding của PAD luôn là vector 0
        # → không đóng góp vào tính toán mean pooling
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx
        )

        # ---- Layer 2: RNN ----
        # batch_first=True: input shape là (batch, seq_len, embed_dim)
        # thay vì (seq_len, batch, embed_dim) — thuận tiện hơn khi debug
        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            # dropout chỉ áp dụng giữa các RNN layers (không phải layer cuối)
            nonlinearity='tanh'   # 'tanh' hoặc 'relu'
        )

        # ---- Layer 3: Dropout (regularization) ----
        self.dropout = nn.Dropout(dropout)

        # ---- Layer 4: Linear Classifier ----
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, sequences, lengths):
        """
        Forward pass của mô hình.

        Args:
            sequences: (batch_size, seq_len) — dãy word indices (đã padding)
            lengths:   (batch_size,)         — độ dài thực của mỗi câu

        Returns:
            logits: (batch_size, output_dim)
        """
        # sequences: (B, T)
        embedded = self.dropout(self.embedding(sequences))
        # embedded: (B, T, embed_dim)

        # PackedSequence: xử lý padding hiệu quả hơn
        # → RNN chỉ tính toán trên các token thực, bỏ qua PAD
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),         # lengths phải ở CPU
            batch_first=True,
            enforce_sorted=False   # Không cần sort theo độ dài
        )

        # output: chứa hidden states tại mỗi bước thời gian
        # hidden: hidden state cuối cùng của từng RNN layer
        # output shape (packed), hidden shape: (n_layers, B, hidden_dim)
        packed_output, hidden = self.rnn(packed)

        # Unpack để lấy output (hidden states ở mọi bước)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True
        )
        # output: (B, T, hidden_dim)

        if self.pooling == 'last':
            # Lấy hidden state của bước cuối cùng (không phải PAD token)
            # hidden[-1]: hidden state của RNN layer cuối, shape (B, hidden_dim)
            representation = hidden[-1]

        elif self.pooling == 'mean':
            # Mean pooling chỉ trên các token thực (không kể PAD)
            # Cần mask để không tính trung bình trên PAD tokens
            mask = (sequences != 0).float().unsqueeze(2)
            # mask: (B, T, 1) — 1 ở vị trí token thực, 0 ở PAD
            representation = (output * mask).sum(dim=1) / mask.sum(dim=1)
            # representation: (B, hidden_dim)

        representation = self.dropout(representation)
        logits = self.fc(representation)
        # logits: (B, output_dim)
        return logits


# ---- Khởi tạo mô hình ----
EMBED_DIM  = 64
HIDDEN_DIM = 128
OUTPUT_DIM = 2      # Binary: tích cực / tiêu cực
N_LAYERS   = 1
DROPOUT    = 0.3

model = SentimentRNN(
    vocab_size=len(vocab),
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    output_dim=OUTPUT_DIM,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
    pad_idx=0,
    pooling='last'   # Thử 'mean' để so sánh
).to(device)

# Thống kê tham số
total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters()
                       if p.requires_grad)
print(f"\nCấu trúc mô hình:")
print(model)
print(f"\nTổng tham số:    {total_params:,}")
print(f"Tham số trainable: {trainable_params:,}")
```

```python
# ============================================================
# BƯỚC 5: TRAINING LOOP
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device,
                    clip_value=5.0):
    """
    Huấn luyện mô hình qua một epoch.

    Args:
        clip_value: Ngưỡng gradient clipping để tránh exploding gradient.
                    Đây là kỹ thuật BẮT BUỘC khi huấn luyện RNN.

    Returns:
        avg_loss: Loss trung bình trên toàn bộ epoch
        accuracy: Accuracy trên toàn bộ epoch
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        sequences = batch['sequences'].to(device)
        lengths   = batch['lengths'].to(device)
        labels    = batch['labels'].to(device)

        # ---- Forward pass ----
        optimizer.zero_grad()           # Reset gradient từ step trước
        logits = model(sequences, lengths)  # (B, output_dim)
        loss = criterion(logits, labels)

        # ---- Backward pass ----
        loss.backward()                 # Tính gradient (BPTT)

        # Gradient Clipping — QUAN TRỌNG cho RNN training
        # Nếu không có bước này, loss có thể trở thành NaN
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=clip_value
        )

        optimizer.step()               # Cập nhật tham số

        # ---- Theo dõi metrics ----
        total_loss    += loss.item() * labels.size(0)
        preds          = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    """Đánh giá mô hình trên một tập dữ liệu (không cập nhật gradient)."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():  # Tắt autograd → tiết kiệm bộ nhớ
        for batch in loader:
            sequences = batch['sequences'].to(device)
            lengths   = batch['lengths'].to(device)
            labels    = batch['labels'].to(device)

            logits = model(sequences, lengths)
            loss   = criterion(logits, labels)

            total_loss    += loss.item() * labels.size(0)
            preds          = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples
```

```python
# ============================================================
# BƯỚC 6: CHẠY TRAINING
# ============================================================

# Loss function: CrossEntropyLoss cho multi-class classification
# = LogSoftmax + NLLLoss — numerically stable
criterion = nn.CrossEntropyLoss()

# Optimizer: Adam với weight decay (L2 regularization)
optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)

# Learning rate scheduler: giảm LR khi val_loss không cải thiện
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, verbose=True
)

# Training configuration
N_EPOCHS = 30
CLIP_VALUE = 5.0

# Lưu lịch sử training để vẽ learning curves
history = {
    'train_loss': [], 'train_acc': [],
    'test_loss':  [], 'test_acc':  []
}

best_test_acc = 0.0
best_epoch    = 0

print(f"{'Epoch':>6} {'Train Loss':>12} {'Train Acc':>12} "
      f"{'Test Loss':>12} {'Test Acc':>12} {'Time':>8}")
print("=" * 64)

for epoch in range(1, N_EPOCHS + 1):
    start_time = time.time()

    # Training
    train_loss, train_acc = train_one_epoch(
        model, train_loader, optimizer, criterion, device, CLIP_VALUE
    )

    # Evaluation
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    # LR Scheduling dựa trên test_loss
    scheduler.step(test_loss)

    # Lưu lịch sử
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(test_acc)

    elapsed = time.time() - start_time

    # In kết quả
    print(f"{epoch:>6} {train_loss:>12.4f} {train_acc:>12.4f} "
          f"{test_loss:>12.4f} {test_acc:>12.4f} {elapsed:>7.1f}s")

    # Lưu model tốt nhất
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        best_epoch = epoch
        torch.save(model.state_dict(), 'best_rnn_model.pt')

print(f"\n✓ Best test accuracy: {best_test_acc:.4f} tại epoch {best_epoch}")
```

```python
# ============================================================
# BƯỚC 7: PHÂN TÍCH VÀ VISUALIZE KẾT QUẢ
# ============================================================

import matplotlib.pyplot as plt

def plot_training_curves(history):
    """Vẽ learning curves để phân tích quá trình training."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss',
                 markersize=4, linewidth=1.5)
    axes[0].plot(epochs, history['test_loss'],  'r-s', label='Test Loss',
                 markersize=4, linewidth=1.5)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Cross-Entropy Loss', fontsize=12)
    axes[0].set_title('Training và Test Loss', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[1].plot(epochs, [a * 100 for a in history['train_acc']],
                 'b-o', label='Train Accuracy', markersize=4, linewidth=1.5)
    axes[1].plot(epochs, [a * 100 for a in history['test_acc']],
                 'r-s', label='Test Accuracy', markersize=4, linewidth=1.5)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training và Test Accuracy', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig('rnn_training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()

plot_training_curves(history)
```

```python
# ============================================================
# BƯỚC 8: INFERENCE — DỰ ĐOÁN CÂU MỚI
# ============================================================

def predict_sentiment(text: str, model, vocab: Vocabulary,
                      device, max_len: int = 50) -> dict:
    """
    Dự đoán cảm xúc cho một câu văn bản mới.

    Returns:
        dict với 'label', 'confidence', và xác suất từng lớp
    """
    model.eval()
    with torch.no_grad():
        # Tokenize và encode
        indices = vocab.encode(text, max_len)
        seq_tensor = torch.tensor([indices], dtype=torch.long).to(device)
        len_tensor = torch.tensor([len(indices)], dtype=torch.long)

        # Forward pass
        logits = model(seq_tensor, len_tensor)
        probs  = torch.softmax(logits, dim=1)[0]

        pred_idx = probs.argmax().item()
        labels   = {0: 'Tiêu cực 😞', 1: 'Tích cực 😊'}

    return {
        'text':       text,
        'label':      labels[pred_idx],
        'confidence': probs[pred_idx].item(),
        'prob_neg':   probs[0].item(),
        'prob_pos':   probs[1].item(),
    }


# Load model tốt nhất
model.load_state_dict(torch.load('best_rnn_model.pt',
                                  map_location=device))

# Test inference trên các câu mới
test_sentences = [
    "bộ phim này thực sự tuyệt vời và rất cảm động",
    "tôi thấy phim rất chán và nhàm chán không thích",
    "diễn xuất khá ổn nhưng cốt truyện hơi nhàm",     # Trường hợp trung gian
    "hoàn toàn không có gì hay ho và rất phí tiền",
    "một kiệt tác điện ảnh đáng xem nhiều lần",
]

print("\n" + "="*65)
print("KẾT QUẢ PHÂN LOẠI CẢM XÚC:")
print("="*65)
for sent in test_sentences:
    result = predict_sentiment(sent, model, vocab, device)
    print(f"\n📝 Input:  '{result['text']}'")
    print(f"   → Nhãn: {result['label']} "
          f"(confidence: {result['confidence']:.2%})")
    print(f"   → P(tiêu cực): {result['prob_neg']:.3f} | "
          f"P(tích cực): {result['prob_pos']:.3f}")
```

```python
# ============================================================
# BƯỚC 9 (BONUS): SO SÁNH POOLING STRATEGIES
# ============================================================
# Thí nghiệm: So sánh 'last' pooling vs 'mean' pooling
# → Quan sát xem pooling nào cho kết quả tốt hơn trên dataset này

results_comparison = {}

for pooling_type in ['last', 'mean']:
    print(f"\n{'='*50}")
    print(f"Huấn luyện với pooling = '{pooling_type}'")
    print(f"{'='*50}")

    model_temp = SentimentRNN(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
        pooling=pooling_type
    ).to(device)

    opt_temp = optim.Adam(model_temp.parameters(), lr=1e-3)

    best_acc = 0.0
    for ep in range(20):
        train_loss, train_acc = train_one_epoch(
            model_temp, train_loader, opt_temp, criterion, device
        )
        _, test_acc = evaluate(model_temp, test_loader, criterion, device)
        if test_acc > best_acc:
            best_acc = test_acc

    results_comparison[pooling_type] = best_acc
    print(f"Best Test Accuracy ({pooling_type}): {best_acc:.4f}")

print(f"\n📊 So sánh pooling strategies:")
for k, v in results_comparison.items():
    print(f"  {k:>6}: {v:.4f}")
```

---

## XI. SO SÁNH RNN VỚI FEEDFORWARD NEURAL NETWORK

| Tiêu chí                      | Feedforward Neural Network (FNN)                                                                                     | Recurrent Neural Network (RNN)                                                                                                |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| **Cấu trúc**            | Dữ liệu chạy một chiều qua các layer độc lập; không có kết nối quay lại                                | Có kết nối hồi quy (recurrent connections); hidden state từ bước trước được đưa trở lại vào cell             |
| **Xử lý sequence**      | Không có cơ chế tự nhiên; phải dùng padding/truncating và xử lý toàn bộ sequence như một vector tĩnh | Xử lý sequence từng bước một; tự nhiên phù hợp với dữ liệu tuần tự bất kể độ dài                          |
| **Input size**            | Cố định (phải biết trước số chiều đầu vào)                                                               | Linh hoạt; xử lý được chuỗi có độ dài tùy ý                                                                      |
| **Bộ nhớ ngữ cảnh**   | Không có; mỗi forward pass độc lập, không nhớ thông tin từ các input trước                              | Có (implicit); hidden state tích lũy ngữ cảnh qua các bước thời gian                                                 |
| **Parameter sharing**     | Không; mỗi layer học tham số độc lập                                                                          | Có; cùng một bộ tham số được áp dụng tại mọi bước thời gian                                                    |
| **Thứ tự từ**          | Bị mất nếu dùng mean pooling; chỉ giữ được nếu flatten toàn bộ sequence                                  | Được bảo toàn một cách tự nhiên qua chuỗi xử lý tuần tự                                                         |
| **Bài toán phù hợp**  | Classification, regression với input cố định; ít phù hợp với sequence                                        | POS Tagging, NER, Language Modeling, Machine Translation, Sentiment Analysis                                                  |
| **Hướng xử lý**       | Một chiều (input → output)                                                                                        | Một chiều mặc định; có thể mở rộng thành BiRNN (hai chiều)                                                         |
| **Thuật toán training** | Standard Backpropagation                                                                                             | Backpropagation Through Time (BPTT)                                                                                           |
| **Vấn đề gradient**    | Vanishing gradient theo chiều sâu (số layer) — giải quyết bởi BatchNorm, ResNet                               | Vanishing/Exploding gradient theo chiều dài chuỗi — nghiêm trọng hơn, giải quyết bởi Gradient Clipping và LSTM/GRU |
| **Tốc độ training**    | Nhanh; có thể song song hóa hoàn toàn                                                                           | Chậm hơn; phải xử lý tuần tự theo bước thời gian — không thể song song hóa                                      |
| **Số tham số**          | Phụ thuộc số layer và chiều hidden; thường lớn nếu input dài                                               | Nhỏ gọn do parameter sharing; không phụ thuộc độ dài sequence                                                         |
| **Inference latency**     | Thấp; một lần forward qua các layer                                                                              | Cao hơn; phải chạy qua T bước — tỉ lệ tuyến tính với độ dài sequence                                            |

---

## XII. HẠN CHẾ CỦA RNN VÀ ĐỘNG LỰC PHÁT TRIỂN LSTM/GRU

Nhìn lại toàn bộ những gì đã học trong buổi này, chúng ta có thể tóm gọn các hạn chế của Vanilla RNN thành ba điểm cốt lõi — và từ đó thấy rõ tại sao các kiến trúc tiếp theo ra đời là tất yếu.

### Hạn chế 1: Không học được long-range dependencies

Vanishing gradient khiến tín hiệu training không thể truyền ngược hiệu quả qua nhiều bước thời gian. Mô hình "quên" thông tin từ đầu chuỗi khi xử lý cuối chuỗi. Đây là giới hạn căn bản nhất và không thể giải quyết triệt để chỉ bằng các thủ thuật như gradient clipping hay learning rate tuning.

### Hạn chế 2: Không có cơ chế kiểm soát thông tin

Cơ chế cập nhật của Vanilla RNN là tuyến tính và không có khả năng lựa chọn: tại mỗi bước, toàn bộ hidden state đều được cập nhật theo cùng một công thức. Mô hình không thể quyết định "thông tin này quan trọng, cần giữ lâu dài" hay "thông tin này chỉ cần cho bước hiện tại, không cần nhớ tiếp."

### Hạn chế 3: Xử lý tuần tự, không song song hóa được

RNN phải xử lý từng bước thời gian theo thứ tự — không thể song song hóa forward pass. Điều này làm cho training và inference chậm hơn đáng kể so với các kiến trúc có thể xử lý toàn bộ sequence song song.

### Bước tiến: Long Short-Term Memory (LSTM)

LSTM (Hochreiter & Schmidhuber, 1997) là giải pháp trực tiếp cho hai hạn chế đầu tiên. LSTM thêm vào ba thành phần mới:

**Forget Gate ($\mathbf{f}_t$):** Kiểm soát bao nhiêu thông tin từ cell state cũ $\mathbf{C}_{t-1}$ cần được giữ lại. Giá trị gần 0 → "quên" gần hết; giá trị gần 1 → "giữ" gần hết.

**Input Gate ($\mathbf{i}_t$):** Kiểm soát bao nhiêu thông tin mới từ input hiện tại cần được thêm vào cell state.

**Output Gate ($\mathbf{o}_t$):** Kiểm soát bao nhiêu thông tin từ cell state được đưa ra làm hidden state output.

Điều quan trọng nhất: **Cell State** $\mathbf{C}_t$ là một "đường cao tốc" cho thông tin chảy qua nhiều bước thời gian với ít phép biến đổi phi tuyến — giải quyết được vanishing gradient và cho phép học long-range dependencies.

### Bước tiến: Gated Recurrent Unit (GRU)

GRU (Cho et al., 2014) là phiên bản đơn giản hóa của LSTM với chỉ hai gate:

**Update Gate ($\mathbf{z}_t$):** Kết hợp chức năng của Forget Gate và Input Gate — quyết định bao nhiêu thông tin từ hidden state cũ được giữ lại và bao nhiêu thông tin mới được thêm vào.

**Reset Gate ($\mathbf{r}_t$):** Quyết định bao nhiêu thông tin từ hidden state cũ được dùng để tính giá trị hidden state ứng cử viên (candidate).

GRU ít tham số hơn LSTM, training nhanh hơn, và trong nhiều bài toán cho kết quả tương đương.

> **Kết luận cho Buổi 3:** Vanilla RNN đặt nền móng triết học quan trọng — xử lý sequence bằng hidden state và parameter sharing. Tuy nhiên, các hạn chế về vanishing gradient và long-range dependency là không thể vượt qua bằng kiến trúc này. LSTM và GRU, chủ đề của **Buổi 4**, giải quyết những hạn chế này bằng cơ chế gating tinh tế — cho phép mô hình học có chọn lọc những gì cần nhớ, những gì cần quên.

---

## XIII. CÂU HỎI THẢO LUẬN TRÊN LỚP

**Câu 1 — Về bản chất của hidden state:**

Hidden state $\mathbf{h}_t$ được mô tả là "bộ nhớ" của RNN. Tuy nhiên, đây là bộ nhớ kiểu gì? So sánh nó với bộ nhớ RAM của máy tính (explicit, addressable, persistent) và bộ nhớ ngắn hạn của não người (working memory). Trong ba loại này, bộ nhớ của RNN gần với loại nào hơn? Điều đó có ý nghĩa gì cho thiết kế và hạn chế của nó?

**Câu 2 — Về parameter sharing:**

RNN chia sẻ tham số $\mathbf{W}_{hh}$ và $\mathbf{W}_{xh}$ ở mọi bước thời gian. Điều này ngụ ý rằng cùng một phép biến đổi được áp dụng cho từ "tôi" ở vị trí 1 và từ "tôi" ở vị trí 50 trong câu. Đây là ưu điểm hay hạn chế? Liệu có bài toán NLP nào mà phép biến đổi tại vị trí 1 nên khác với tại vị trí 50 không? Gợi ý: nghĩ về positional information và tại sao Transformer phải thêm positional encoding.

**Câu 3 — Về Vanishing Gradient trong ngữ cảnh NLP:**

Vanishing gradient có nghĩa là RNN khó học long-range dependencies. Tuy nhiên, trên thực tế, liệu TẤT CẢ các bài toán NLP đều đòi hỏi long-range dependencies không? Hãy phân loại: (a) các bài toán NLP mà RNN vanilla có thể đủ tốt, và (b) các bài toán đòi hỏi bắt buộc phải học long-range dependencies. Từ đó rút ra kết luận về khi nào nên dùng Vanilla RNN và khi nào phải dùng LSTM/Transformer.

**Câu 4 — Về Truncated BPTT:**

Truncated BPTT cắt ngắn gradient flow để tiết kiệm bộ nhớ và giải quyết vanishing gradient. Tuy nhiên, điều này có nghĩa là mô hình không thể học phụ thuộc dài hơn $k$ bước qua backward pass. Liệu hidden state (forward pass) có thể bù lại không? Tức là: mặc dù gradient không chảy xa, nhưng hidden state vẫn mang thông tin xa — liệu đó có đủ để học long-range dependencies không? Thảo luận về sự khác biệt giữa "mang thông tin" và "học từ thông tin đó."

**Câu 5 — Về kiến trúc Seq2Seq và information bottleneck:**

Trong Seq2Seq với RNN Encoder-Decoder, toàn bộ câu nguồn được nén vào một context vector $\mathbf{c}$ duy nhất. Hãy phân tích: câu nguồn dài bao nhiêu từ thì vấn đề information bottleneck bắt đầu trở nên nghiêm trọng? Bạn đề xuất giải pháp nào? Và tại sao Attention Mechanism, chứ không phải LSTM, mới là giải pháp thực sự cho vấn đề này?

---

## XIV. BÀI TẬP VỀ NHÀ

### 14.1 Bài tập lý thuyết

**Bài 1 (2 điểm) — Phân tích toán học Vanilla RNN:**

Cho Vanilla RNN với $d_h = 2$, $d_e = 2$, $\tanh$ activation. Giả sử:

$$
\mathbf{W}_{hh} = \begin{pmatrix} 0.5 & 0.1 \\ -0.2 & 0.8 \end{pmatrix}, \quad \mathbf{W}_{xh} = \begin{pmatrix} 0.3 & 0.4 \\ 0.1 & -0.3 \end{pmatrix}, \quad \mathbf{b}_h = \begin{pmatrix} 0 \\ 0 \end{pmatrix}
$$

Input sequence: $\mathbf{x}_1 = [1, 0]^T$, $\mathbf{x}_2 = [0, 1]^T$, $\mathbf{x}_3 = [1, 1]^T$. Khởi tạo $\mathbf{h}_0 = [0, 0]^T$.

(a) Tính $\mathbf{h}_1$, $\mathbf{h}_2$, $\mathbf{h}_3$ (làm tròn đến 4 chữ số thập phân).

(b) Tính $\frac{\partial \mathbf{h}_2}{\partial \mathbf{h}_1}$ (Jacobian matrix). Đây là một ma trận $d_h \times d_h$.

(c) Từ kết quả (b), tính $\left\| \frac{\partial \mathbf{h}_3}{\partial \mathbf{h}_1} \right\|_F$ (Frobenius norm). Nhận xét: gradient từ $t=3$ về $t=1$ bị khuếch đại hay suy giảm?

---

**Bài 2 (2 điểm) — Phân tích BPTT:**

Xét một language model đơn giản với RNN. Tại bước thời gian $T=5$, loss là:

$$
\mathcal{L} = -\sum_{t=1}^{5} \log P(w_{t+1} \mid w_1, \ldots, w_t)
$$

(a) Viết ra dạng tường minh của $\frac{\partial \mathcal{L}}{\partial \mathbf{W}_{hh}}$ dưới dạng tổng của 5 thành phần (từ $t=1$ đến $t=5$). Giải thích tại sao thành phần $t=1$ thường có đóng góp nhỏ nhất trong vanilla RNN.

(b) Nếu dùng Truncated BPTT với $\tau = 2$: có bao nhiêu thành phần trong tổng gradient của $\mathbf{W}_{hh}$ bị cắt bỏ hoàn toàn? Liệu điều này có ảnh hưởng đến chất lượng ngôn ngữ model không? Giải thích.

---

**Bài 3 (1 điểm) — Phân tích số tham số:**

So sánh số tham số của ba kiến trúc sau cho bài toán phân loại văn bản (binary):

- **FNN:** Embedding($|V|=10{,}000$, $d=100$) + Linear($100 \to 64$) + Linear($64 \to 2$)
- **RNN:** Embedding($|V|=10{,}000$, $d=100$) + RNN($d_h=64$) + Linear($64 \to 2$)
- **Stacked RNN:** Như trên nhưng RNN có 3 layers.

Tính số tham số của mỗi kiến trúc. Kiến trúc nào có nhiều tham số nhất? Kết quả có khớp với trực giác của bạn không?

---

### 14.2 Bài tập lập trình

**Bài 4 (3 điểm) — Mở rộng mô hình và thực nghiệm:**

Dựa trên code demo trong Phần X, thực hiện các thí nghiệm sau và báo cáo kết quả dưới dạng bảng (Jupyter Notebook):

(a) **Stacked RNN:** Tăng `n_layers` từ 1 lên 2 và 3. Quan sát: accuracy có tăng không? Thời gian training có tăng không? Mô hình có bắt đầu overfit không?

(b) **Effect of hidden_dim:** Thử `hidden_dim` = 32, 64, 128, 256. Với dataset nhỏ này, `hidden_dim` nào cho kết quả tốt nhất?

(c) **Gradient Clipping experiment:** Thử không có clipping (`clip_value = ∞`) và với `clip_value` = 1.0, 5.0, 10.0. Quan sát loss curve: không có clipping có gây instability không? Vẽ `grad_norm` theo epoch cho mỗi cấu hình.

(d) **Dataset lớn hơn:** Thu thập thêm ít nhất 50 câu tiếng Việt (25 tích cực, 25 tiêu cực) từ internet (review phim, review sản phẩm). Train lại và so sánh kết quả với dataset gốc 30 câu. Nhận xét về tầm quan trọng của lượng dữ liệu.

---

**Bài 5 (2 điểm) — Bidirectional RNN:**

Trong nhiều bài toán NLP (đặc biệt NER, POS Tagging), ngữ cảnh phía sau cũng quan trọng không kém phía trước. Bidirectional RNN (BiRNN) xử lý sequence theo cả hai chiều và nối kết quả lại.

Trong PyTorch, chỉ cần thêm `bidirectional=True` vào `nn.RNN`. Tuy nhiên, có một số thay đổi cần chú ý:

(a) Nếu `hidden_dim=128` và `bidirectional=True`, output của RNN có chiều bao nhiêu? Tại sao? Điều chỉnh `Linear` layer phù hợp.

(b) Khi dùng `pooling='last'` với BiRNN, cần lấy hidden state của chiều nào? Forward direction lấy $\mathbf{h}_T^{\to}$, backward direction lấy $\mathbf{h}_1^{\leftarrow}$. Viết code để concatenate hai vector này làm representation.

(c) So sánh BiRNN với RNN một chiều (cùng total hidden_dim để số tham số tương đương). BiRNN cho kết quả tốt hơn không?

---

### 14.3 Câu hỏi mở mang tính nghiên cứu

**Câu hỏi 1 — RNN và ngôn ngữ học:**

Theo Chomsky, ngôn ngữ tự nhiên có cấu trúc phân cấp (hierarchical) chứ không đơn thuần là tuần tự (sequential). Ví dụ: câu "Con mèo [mà tôi nuôi [từ khi còn nhỏ]] đã lớn" có cấu trúc cây phụ thuộc, không phải chuỗi phẳng. Liệu RNN (xử lý tuần tự) có thể học được cấu trúc phân cấp này không? Tìm hiểu về các thực nghiệm đánh giá khả năng của RNN trên tác vụ "subject-verb agreement" trong tiếng Anh và Việt. Kết luận của bạn là gì?

**Câu hỏi 2 — Echo State Networks:**

Bên cạnh LSTM và GRU, một hướng nghiên cứu khác để giải quyết hạn chế của RNN là **Echo State Networks (ESN)** và rộng hơn là **Reservoir Computing**: không train $\mathbf{W}_{hh}$ mà khởi tạo ngẫu nhiên và cố định, chỉ train $\mathbf{W}_{hy}$. Tìm hiểu về phương pháp này: (a) Tại sao nó có thể hoạt động? (b) Ưu điểm về mặt tính toán là gì? (c) Hạn chế so với LSTM là gì?

---

## XV. TÀI LIỆU THAM KHẢO HỌC THUẬT

### 15.1 Paper nền tảng về RNN

1. **Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986).** Learning representations by back-propagating errors. *Nature, 323*(6088), 533–536. — Bài báo gốc giới thiệu Backpropagation, nền tảng cho BPTT.
2. **Elman, J. L. (1990).** Finding structure in time. *Cognitive Science, 14*(2), 179–211. — Elman RNN — kiến trúc Vanilla RNN phổ biến nhất, được đặt theo tên tác giả này.
3. **Williams, R. J., & Peng, J. (1990).** An efficient gradient-based algorithm for on-line training of recurrent network trajectories. *Neural Computation, 2*(4), 490–501. — Giới thiệu Truncated BPTT.
4. **Bengio, Y., Simard, P., & Frasconi, P. (1994).** Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks, 5*(2), 157–166. — Phân tích lý thuyết về vanishing gradient — bài báo cực kỳ quan trọng để hiểu sâu hạn chế của RNN.
5. **Hochreiter, S., & Schmidhuber, J. (1997).** Long short-term memory. *Neural Computation, 9*(8), 1735–1780. — LSTM paper gốc — giải quyết triệt để vanishing gradient. **Đọc bắt buộc cho Buổi 4.**
6. **Pascanu, R., Mikolov, T., & Bengio, Y. (2013).** On the difficulty of training recurrent neural networks. *ICML 2013*, 1310–1318. — Phân tích đầy đủ về vanishing và exploding gradient trong RNN, giới thiệu gradient clipping.
7. **Cho, K., van Merriënboer, B., Gulcehre, C., et al. (2014).** Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*, 1724–1734. — Giới thiệu GRU và kiến trúc Seq2Seq (Encoder-Decoder) — **Đọc bắt buộc cho Buổi 4.**

### 15.2 Sách giáo khoa

1. **Jurafsky, D., & Martin, J. H. (2023).** *Speech and Language Processing* (3rd ed. draft). Miễn phí tại [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3). — Tài liệu đọc. Cách trình bày rất rõ ràng về RNN language model và Seq2Seq.
2. **Goodfellow, I., Bengio, Y., & Courville, A. (2016).** *Deep Learning*. MIT Press, **Chapter 10** (Sequence Modeling: Recurrent and Recursive Nets). Miễn phí tại [deeplearningbook.org](https://www.deeplearningbook.org). — Trình bày toán học đầy đủ và chặt chẽ nhất về RNN, BPTT, và các vấn đề gradient.
3. **Goldberg, Y. (2017).** *Neural Network Methods for Natural Language Processing*. Morgan & Claypool, Chapters 14–16. — Trình bày RNN từ góc nhìn NLP, phù hợp với level cao học.

### 15.3 Nguồn học tập chất lượng cao

1. **Stanford CS224N — NLP with Deep Learning:** Lectures 5, 6 (RNN Language Models, Vanishing Gradients, LSTMs). Video, slides và assignment notes miễn phí tại [web.stanford.edu/class/cs224n](http://web.stanford.edu/class/cs224n). — Đây là tài liệu bổ sung, đặc biệt các slides về gradient flow trực quan.
2. **Andrej Karpathy: The Unreasonable Effectiveness of RNNs** (2015) — Blog post nổi tiếng với nhiều ví dụ thú vị về khả năng của RNN (character-level LM tạo code C, văn học Shakespeare, công thức LaTeX). Tại [karpathy.github.io/2015/05/21/rnn-effectiveness](http://karpathy.github.io/2015/05/21/rnn-effectiveness).
3. **Christopher Olah: Understanding LSTM Networks** (2015) — Bài viết visualize cơ chế của LSTM và GRU trực quan và được trích dẫn rộng rãi. Tại [colah.github.io/posts/2015-08-Understanding-LSTMs](http://colah.github.io/posts/2015-08-Understanding-LSTMs). — **Đọc trước Buổi 4.**
4. **PyTorch RNN Documentation:** [pytorch.org/docs/stable/nn.html#recurrent-layers](https://pytorch.org/docs/stable/nn.html#recurrent-layers) — Tham khảo API đầy đủ cho `nn.RNN`, `nn.LSTM`, `nn.GRU`, và các utility functions như `pack_padded_sequence`.
5. **Paperswithcode — RNN benchmarks:** Xem kết quả SOTA của RNN-based models trên các benchmark NLP tại [paperswithcode.com](https://paperswithcode.com). So sánh với kết quả của Transformer để thấy khoảng cách hiệu suất.

---

*Bài giảng Buổi 3 kết thúc tại đây.*
*Buổi 4: **LSTM, GRU và Bidirectional RNN** — Giải pháp cho Vanishing Gradient và Long-Range Dependencies.*

---

**© Tài liệu giảng dạy học phần "Deep Learning trong NLP"**
*Vui lòng không phân phối ngoài phạm vi lớp học mà không có sự đồng ý của giảng viên.*
