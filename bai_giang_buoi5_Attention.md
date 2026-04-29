# BÀI GIẢNG BUỔI 5: ATTENTION MECHANISM

**Học phần:** Deep Learning trong NLP
**Buổi trước:** Buổi 4 — LSTM, GRU và BiLSTM
**Buổi tiếp theo:** Buổi 6 — Transformer Architecture

---

## I. MỤC TIÊU BÀI HỌC 

### 1.1 Về kiến thức 

1. **Phân tích** được hạn chế cốt lõi của kiến trúc Encoder-Decoder truyền thống (Seq2Seq thuần túy) — đặc biệt là **information bottleneck** từ fixed-length context vector — và giải thích tại sao hạn chế này trở nên nghiêm trọng khi câu nguồn dài.
2. **Giải thích** được ý tưởng then chốt của Attention Mechanism: thay vì dùng một context vector tĩnh, decoder được phép "nhìn lại" toàn bộ encoder states và **động** tính toán context vector riêng biệt cho mỗi bước decoding.
3. **Trình bày** đầy đủ và chính xác công thức toán học của Bahdanau Attention (additive) và Luong Attention (multiplicative) — bao gồm cách tính alignment score, attention weights, và context vector.
4. **Phân tích** cơ chế Self-Attention: vai trò của Query, Key, Value; công thức Scaled Dot-Product Attention; và ý nghĩa hình học của việc đo độ tương đồng giữa các vị trí trong cùng một chuỗi.
5. **Lý giải** tại sao Attention Mechanism là nền tảng không thể thiếu dẫn đến sự ra đời của kiến trúc Transformer.

### 1.2 Về kỹ năng 

1. Xây dựng được mô hình Seq2Seq với Attention bằng PyTorch — bao gồm Encoder BiLSTM, Attention Module, Decoder LSTM, và hàm loss phù hợp.
2. Trực quan hóa Attention weight matrix để phân tích alignment giữa từ nguồn và từ đích.
3. Đọc hiểu và tái hiện các công thức Attention từ paper gốc.

### 1.3 Về thái độ 

1. Nhận thức Attention Mechanism không đơn thuần là một kỹ thuật kỹ thuật số — mà là một **triết lý mô hình hóa mới**: thay vì ép thông tin vào một bottleneck cố định, cho phép mô hình học cách **phân phối sự chú ý** một cách linh hoạt và có diễn giải.
2. Đánh giá cao tính **interpretability** (khả năng diễn giải) mà Attention mang lại — một tài sản quý trong NLP so với các lớp ẩn của deep network thông thường.

---

## II. HẠN CHẾ CỦA ENCODER-DECODER TRUYỀN THỐNG

### 2.1 Kiến trúc Seq2Seq thuần túy — Nhắc lại

Kiến trúc Encoder-Decoder (Sutskever et al., 2014; Cho et al., 2014) là bước đột phá lớn: lần đầu tiên một mạng neural đơn nhất có thể thực hiện dịch máy end-to-end, không cần alignment thủ công. Kiến trúc cơ bản:

**Encoder:** Một LSTM (hoặc GRU) đọc câu nguồn $x_1, x_2, \ldots, x_T$ từ trái sang phải, tạo ra chuỗi hidden states. Hidden state cuối cùng $\mathbf{h}_T^{\text{enc}}$ được dùng làm **context vector** $\mathbf{c}$:

$$
\mathbf{c} = \mathbf{h}_T^{\text{enc}}
$$

**Decoder:** Một LSTM khác nhận $\mathbf{c}$ làm hidden state ban đầu, sau đó sinh câu đích $y_1, y_2, \ldots, y_{T'}$ từng từ một theo cơ chế autoregressive:

$$
\mathbf{s}_t = \text{LSTM}(\mathbf{s}_{t-1}, [y_{t-1}; \mathbf{c}])
$$

$$
P(y_t \mid y_{<t}, \mathbf{x}) = \text{softmax}(\mathbf{W}_o \mathbf{s}_t)
$$

Kiến trúc này gọi là **"many-to-one-to-many"**: encoder nén toàn bộ câu nguồn vào một vector, decoder mở rộng vector đó thành câu đích.

### 2.2 Vấn đề Fixed-Length Context Vector — Information Bottleneck

Hạn chế cốt lõi xuất phát trực tiếp từ thiết kế: **toàn bộ thông tin của câu nguồn có độ dài tùy ý phải được nén vào một vector $\mathbf{c}$ có chiều cố định $d_h$**.

Điều này tạo ra một **information bottleneck** (nút cổ chai thông tin) nghiêm trọng:

Xét câu tiếng Anh dài 30 từ: *"The economic policies implemented by the central bank last quarter, which were widely criticized by international financial institutions, have finally begun to show positive effects on the domestic inflation rate."*

Để dịch câu này sang tiếng Việt, decoder cần truy cập nhiều phần thông tin khác nhau tại các thời điểm khác nhau:

- Khi dịch "chính sách kinh tế": cần thông tin về "economic policies"
- Khi dịch "ngân hàng trung ương": cần thông tin về "central bank"
- Khi dịch "tỷ lệ lạm phát trong nước": cần thông tin về "domestic inflation rate"

Tất cả những thông tin này phải được encoder nén vào vector $\mathbf{c}$ có kích thước, giả sử, 512 chiều. Đây là một yêu cầu phi thực tế đối với câu dài và phức tạp.

**Bằng chứng thực nghiệm:** Sutskever et al. (2014) nhận thấy rằng kết quả dịch máy của mô hình Seq2Seq thuần túy **sụt giảm đáng kể khi độ dài câu nguồn tăng** — một dấu hiệu rõ ràng của information bottleneck. BLEU score giảm gần như tuyến tính với độ dài câu.

### 2.3 Vấn đề mất thông tin trong LSTM — "Serial Dilution"

Ngay cả LSTM (với khả năng nhớ tốt hơn Vanilla RNN) cũng phải liên tục cập nhật cell state và hidden state tại mỗi bước. Thông tin về từ đầu tiên $x_1$ phải "sống sót" qua $T-1$ bước cập nhật để xuất hiện trong $\mathbf{h}_T^{\text{enc}}$.

Gọi hiện tượng này là **"serial dilution"** (pha loãng nối tiếp): mỗi bước cập nhật có thể ghi đè hoặc làm nhạt đi thông tin cũ. Dù forget gate của LSTM giúp bảo tồn thông tin tốt hơn RNN, nhưng với câu rất dài (50+ từ), thông tin ở đầu câu vẫn bị "pha loãng" đáng kể trong $\mathbf{h}_T^{\text{enc}}$.

### 2.4 Vấn đề phi tuyến tính của bài toán Alignment

Trong dịch máy, mapping giữa từ nguồn và từ đích thường **không tuyến tính**. Ví dụ, khi dịch Anh-Việt, thứ tự tính từ-danh từ đảo ngược (Anh: *big dog* → Việt: *chó lớn*). Decoder cần biết: "khi sinh từ thứ 1 trong câu đích, cần nhìn vào từ thứ 2 trong câu nguồn."

Seq2Seq thuần túy không có cơ chế nào để encoder "đánh dấu" hay decoder "định vị" thông tin cần thiết — tất cả phải được học ngầm trong $\mathbf{c}$.

### 2.5 Tóm tắt các hạn chế

| Hạn chế               | Biểu hiện                                         | Hậu quả                             |
| ----------------------- | --------------------------------------------------- | ------------------------------------- |
| Fixed-length bottleneck | Câu nguồn dài →$\mathbf{c}$ không đủ chứa | BLEU giảm với câu dài             |
| Serial dilution         | Thông tin từ đầu câu bị pha loãng            | Dịch sai các yếu tố ở đầu câu |
| Thiếu alignment        | Không biết từ nào nguồn → từ nào đích     | Lỗi thứ tự từ trong câu dịch    |
| Không interpretable    | Context vector là hộp đen                        | Khó debug và phân tích lỗi       |

---

## III. Ý TƯỞNG CỐT LÕI CỦA ATTENTION

### 3.1 Inspiration từ nhận thức học con người

Khi con người dịch hoặc đọc hiểu một câu dài, não không xử lý toàn bộ câu như một khối thông tin duy nhất và rồi "trả lời." Thay vào đó, có một quá trình **chú ý có chọn lọc (selective attention)**: tại mỗi thời điểm, não tập trung vào phần thông tin liên quan nhất đến nhiệm vụ hiện tại, trong khi các phần khác được xử lý ở mức độ nền.

Ví dụ: Khi dịch từng từ trong câu *"The red car parked outside the school"*, ở bước dịch từ "đỏ" (tương ứng với "red"), não tập trung chủ yếu vào từ "red" trong câu nguồn, không phải "car" hay "school."

**Bahdanau et al. (2015)** đưa ý tưởng này vào kiến trúc Seq2Seq: cho phép decoder, tại **mỗi bước sinh từ**, động tính toán một context vector riêng bằng cách **"nhìn lại" toàn bộ encoder hidden states và gán trọng số cao hơn cho các phần liên quan nhất.**

### 3.2 Dynamic Context Vector — Ý tưởng then chốt

Thay vì một context vector tĩnh duy nhất $\mathbf{c}$, Attention Mechanism tạo ra **context vector động** $\mathbf{c}_t$ **khác nhau tại mỗi bước decoding** $t$:

$$
\mathbf{c}_t = \sum_{j=1}^{T} \alpha_{tj} \mathbf{h}_j^{\text{enc}}
$$

Trong đó:

- $\alpha_{tj}$ là **attention weight** — tỷ lệ "chú ý" mà decoder bước $t$ dành cho encoder hidden state tại vị trí $j$
- $\sum_{j=1}^{T} \alpha_{tj} = 1$ (attention weights tạo thành phân phối xác suất)
- $\mathbf{h}_j^{\text{enc}}$ là encoder hidden state tại vị trí $j$

**Trực giác:** $\mathbf{c}_t$ là **trung bình có trọng số** của tất cả encoder hidden states, trong đó trọng số $\alpha_{tj}$ phản ánh "mức độ liên quan" của từ nguồn $j$ đến việc sinh từ đích tại bước $t$.

### 3.3 Cơ chế "tập trung" — Từ Alignment Score đến Attention Weight

Làm thế nào để tính $\alpha_{tj}$? Quy trình gồm hai bước:

**Bước 1 — Tính Alignment Score (điểm căn chỉnh):** Đo mức độ "tương thích" giữa decoder state hiện tại $\mathbf{s}_{t-1}$ và encoder hidden state $\mathbf{h}_j^{\text{enc}}$:

$$
e_{tj} = \text{score}(\mathbf{s}_{t-1}, \mathbf{h}_j^{\text{enc}})
$$

Hàm $\text{score}(\cdot, \cdot)$ là "trái tim" của Attention — cách tính $e_{tj}$ khác nhau dẫn đến các loại Attention khác nhau (Bahdanau, Luong, v.v.).

**Bước 2 — Chuẩn hóa bằng Softmax:** Chuyển alignment scores thành phân phối xác suất:

$$
\alpha_{tj} = \frac{\exp(e_{tj})}{\sum_{k=1}^{T} \exp(e_{tk})}
$$

Kết quả: $\alpha_{tj} \in (0, 1)$ và $\sum_j \alpha_{tj} = 1$ — attention weights là một **phân phối xác suất rời rạc** trên các từ nguồn.

**Tổng hợp:** Context vector là tổng có trọng số:

$$
\mathbf{c}_t = \sum_{j=1}^{T} \alpha_{tj} \mathbf{h}_j^{\text{enc}}
$$

---

## IV. ATTENTION TRONG MACHINE TRANSLATION

### 4.1 Kiến trúc Encoder-Decoder với Attention

Kiến trúc đầy đủ của Seq2Seq + Attention theo Bahdanau et al. (2015):

```
CÂU NGUỒN: x_1   x_2   x_3   ...  x_T
               ↓     ↓     ↓         ↓
ENCODER: [BiLSTM]─[BiLSTM]─[BiLSTM]─...─[BiLSTM]
               ↓     ↓     ↓         ↓
  Enc States: h_1   h_2   h_3   ...  h_T
               │     │     │         │
               └─────┴─────┴────...──┘
                           │ ← Attention
                    ┌──────↓──────┐
                    │  Context c_t│ ← khác nhau mỗi bước t
                    └──────┬──────┘
                           ↓
DECODER:         ─[LSTM]─[LSTM]─[LSTM]─...
                      ↓     ↓     ↓
   Dec Output:       y_1   y_2   y_3   ...
```

**Điểm khác biệt quan trọng so với Seq2Seq thuần túy:**

1. **Encoder là BiLSTM:** Bahdanau dùng BiLSTM thay vì LSTM một chiều để encoder hidden state $\mathbf{h}_j$ chứa thông tin từ cả hai phía của từ $x_j$:

$$
\mathbf{h}_j = [\overrightarrow{\mathbf{h}}_j; \overleftarrow{\mathbf{h}}_j] \in \mathbb{R}^{2d_h}
$$

2. **Context vector khác nhau mỗi bước:** Thay vì một $\mathbf{c}$ cố định, decoder sử dụng $\mathbf{c}_t$ tại mỗi bước $t$.
3. **Context vector được đưa vào decoder:** $\mathbf{c}_t$ thường được nối với decoder input trước khi đưa vào LSTM:

$$
\mathbf{s}_t = \text{LSTM}(\mathbf{s}_{t-1}, [y_{t-1}; \mathbf{c}_t])
$$

### 4.2 Quy trình tính Attention Step-by-Step

Để sinh từ đích $y_t$, thực hiện theo 5 bước:

**Bước 1 — Lấy decoder state hiện tại:** $\mathbf{s}_{t-1}$ (trước khi sinh $y_t$)

**Bước 2 — Tính alignment scores:** Với mỗi encoder position $j = 1, \ldots, T$:

$$
e_{tj} = \text{score}(\mathbf{s}_{t-1}, \mathbf{h}_j)
$$

**Bước 3 — Chuẩn hóa bằng Softmax:**

$$
\alpha_{tj} = \text{softmax}(e_{tj}) = \frac{\exp(e_{tj})}{\sum_{k=1}^{T} \exp(e_{tk})}
$$

**Bước 4 — Tính context vector:**

$$
\mathbf{c}_t = \sum_{j=1}^{T} \alpha_{tj} \mathbf{h}_j
$$

**Bước 5 — Sinh từ đích:**

$$
\mathbf{s}_t = \text{LSTM}(\mathbf{s}_{t-1}, [y_{t-1}; \mathbf{c}_t])
$$

$$
P(y_t) = \text{softmax}(\mathbf{W}_o \mathbf{s}_t)
$$

### 4.3 Trực quan hóa Attention

Attention weights $\alpha_{tj}$ tạo thành một **ma trận** $\mathbf{A} \in \mathbb{R}^{T' \times T}$ trong đó:

- Hàng $t$ = bước decoding thứ $t$ (sinh từ đích thứ $t$)
- Cột $j$ = vị trí encoder thứ $j$ (từ nguồn thứ $j$)
- $A_{tj} = \alpha_{tj}$ = "bao nhiêu chú ý" decoder bước $t$ dành cho encoder position $j$

**Ví dụ minh họa ma trận Attention (Anh → Việt):**

```
               I   love  NLP   very  much
               ↓     ↓    ↓      ↓     ↓
Tôi          [0.85 0.05 0.05  0.03  0.02]   ← "Tôi" chú ý chủ yếu vào "I"
yêu          [0.05 0.82 0.08  0.03  0.02]   ← "yêu" chú ý chủ yếu vào "love"
NLP          [0.03 0.05 0.87  0.03  0.02]   ← "NLP" chú ý vào "NLP"
rất          [0.02 0.03 0.05  0.85  0.05]   ← "rất" chú ý vào "very"
nhiều        [0.02 0.03 0.05  0.05  0.85]   ← "nhiều" chú ý vào "much"
```

Ma trận này gần như là **ma trận đơn vị** (identity-like) vì cặp Anh-Việt có cấu trúc ngữ pháp gần nhau. Với các cặp ngôn ngữ có thứ tự từ khác nhau (Anh-Đức, Anh-Nhật), ma trận Attention sẽ cho thấy các "đường chéo lệch" hoặc cấu trúc phức tạp hơn — đây là một trong những visualization đẹp nhất và có tính diễn giải nhất trong NLP.

---

## V. CÁC LOẠI ATTENTION

### 5.1 Bahdanau Attention (Additive Attention)

Đây là attention được đề xuất trong bài báo gốc của Bahdanau, Cho và Bengio (2015), còn được gọi là **Additive Attention** vì alignment score được tính bằng phép **cộng** (thông qua một mạng feedforward nhỏ).

#### Công thức toán học

$$
e_{tj} = \mathbf{v}_a^T \tanh\left(\mathbf{W}_a \mathbf{s}_{t-1} + \mathbf{U}_a \mathbf{h}_j\right)
$$

Trong đó:

- $\mathbf{s}_{t-1} \in \mathbb{R}^{d_s}$: decoder hidden state tại bước $t-1$
- $\mathbf{h}_j \in \mathbb{R}^{d_h}$: encoder hidden state tại vị trí $j$
- $\mathbf{W}_a \in \mathbb{R}^{d_a \times d_s}$: ma trận chiếu decoder state
- $\mathbf{U}_a \in \mathbb{R}^{d_a \times d_h}$: ma trận chiếu encoder state
- $\mathbf{v}_a \in \mathbb{R}^{d_a}$: vector học được để chiếu về scalar
- $d_a$: chiều của attention hidden layer (hyperparameter)

Đây thực chất là một **mạng feedforward 2 lớp nhỏ**:

- Lớp 1: $\mathbf{W}_a \mathbf{s}_{t-1} + \mathbf{U}_a \mathbf{h}_j$ — cộng hai phép chiếu tuyến tính (do đó gọi là "additive")
- Activation: $\tanh$
- Lớp 2: $\mathbf{v}_a^T (\cdot)$ — chiếu về một số thực duy nhất

**Tổng số tham số riêng của attention module:** $d_a \times d_s + d_a \times d_h + d_a = d_a(d_s + d_h + 1)$.

Ví dụ với $d_a = 256$, $d_s = 512$, $d_h = 512$: khoảng 262,400 tham số — không đáng kể so với toàn bộ mô hình.

#### Phân tích trực giác

Tại sao dùng mạng feedforward để tính alignment score? Vì đây là cách linh hoạt nhất để học **bất kỳ hàm nào** của cặp $(\mathbf{s}_{t-1}, \mathbf{h}_j)$. Mạng feedforward là **universal function approximator** — nó có thể học các pattern tương thích phức tạp giữa decoder state và encoder state, không bị giới hạn bởi các giả định về dạng hàm.

**Quan sát kỹ thuật quan trọng:** Phép tính $\mathbf{U}_a \mathbf{h}_j$ **không phụ thuộc vào $t$** (decoder step) — nó chỉ phụ thuộc vào $j$ (encoder position). Do đó, ta có thể **precompute** $\mathbf{U}_a \mathbf{H}$ (nhân $\mathbf{U}_a$ với toàn bộ encoder states) một lần trước khi decoding, tiết kiệm đáng kể tính toán.

#### Phiên bản tối ưu với bias

Một phiên bản phổ biến hơn trong code:

$$
e_{tj} = \mathbf{v}_a^T \tanh\left(\mathbf{W}_a \mathbf{s}_{t-1} + \mathbf{U}_a \mathbf{h}_j + \mathbf{b}_a\right)
$$

Trong đó $\mathbf{b}_a$ là bias term được học.

### 5.2 Luong Attention (Multiplicative Attention)

Luong, Pham và Manning (2015) đề xuất một cách tính alignment score đơn giản hơn và hiệu quả hơn về mặt tính toán — được gọi là **Multiplicative Attention** hoặc **Luong Attention**.

Luong đề xuất ba loại score function, theo thứ tự phức tạp tăng dần:

#### Dot-Product Attention

$$
e_{tj} = \mathbf{s}_t^T \mathbf{h}_j
$$

Đây là **phép nhân vô hướng (dot product)** trực tiếp giữa decoder state và encoder state. Không có tham số học được trong score function này — toàn bộ sức mạnh nằm ở encoder và decoder representations.

**Yêu cầu:** $d_s = d_h$ — decoder state và encoder state phải có cùng chiều.

**Ưu điểm:** Cực kỳ nhanh, không tốn thêm tham số.
**Nhược điểm:** Ít linh hoạt; yêu cầu cùng chiều; không thể học alignment pattern phức tạp.

**Lưu ý về ký hiệu Luong:** Khác với Bahdanau, Luong dùng $\mathbf{s}_t$ (hidden state **hiện tại**, sau LSTM step) thay vì $\mathbf{s}_{t-1}$ (hidden state trước đó). Đây là sự khác biệt nhỏ nhưng quan trọng về mặt kiến trúc — Bahdanau tính attention trước LSTM step, Luong tính sau.

#### General Attention

$$
e_{tj} = \mathbf{s}_t^T \mathbf{W}_a \mathbf{h}_j
$$

Thêm một ma trận trọng số $\mathbf{W}_a \in \mathbb{R}^{d_s \times d_h}$ vào giữa. Ma trận này học cách "căn chỉnh" không gian của decoder state với không gian của encoder state.

**Ưu điểm:** Linh hoạt hơn dot-product; không yêu cầu $d_s = d_h$; ít tham số hơn Bahdanau.

#### Concatenation (tương đương Bahdanau)

$$
e_{tj} = \mathbf{v}_a^T \tanh\left(\mathbf{W}_a \begin{bmatrix} \mathbf{s}_t \\ \mathbf{h}_j \end{bmatrix}\right)
$$

Đây là phiên bản "concatenate" của Bahdanau — nối hai vectors trước khi chiếu, thay vì cộng hai phép chiếu riêng biệt.

#### So sánh Bahdanau và Luong

| Đặc điểm                     | Bahdanau (Additive)                 | Luong (Multiplicative)                            |
| -------------------------------- | ----------------------------------- | ------------------------------------------------- |
| **Score function**         | MLP nhỏ (cộng hai projections)    | Dot product / bilinear                            |
| **Timing**                 | Trước LSTM step (input feeding)   | Sau LSTM step (output feeding)                    |
| **Tham số**               | $d_a(d_s + d_h)$ (cho general)    | $d_s \times d_h$ hoặc 0 (dot-product)          |
| **Tốc độ**              | Chậm hơn một chút               | Nhanh hơn (vectorizable tốt hơn)               |
| **Phức tạp kiến trúc** | Cao hơn                            | Thấp hơn                                        |
| **Hiệu năng**            | Thường tốt hơn với$d_h$ nhỏ | Tương đương hoặc tốt hơn với$d_h$ lớn |
| **Context sử dụng**      | Đưa vào LSTM input               | Đưa vào prediction sau LSTM                    |
| **Paper**                  | Bahdanau et al., 2015 (ICLR)        | Luong et al., 2015 (EMNLP)                        |

---

## VI. SELF-ATTENTION

### 6.1 Ý tưởng — Khi không cần Encoder-Decoder

Attention trong Seq2Seq tính toán sự tương thích giữa **decoder state** và **encoder states** — đây là **cross-attention** (chú ý chéo giữa hai chuỗi khác nhau).

**Self-Attention** (Lin et al., 2017; Vaswani et al., 2017) đặt câu hỏi khác: **Trong cùng một chuỗi, các vị trí khác nhau ảnh hưởng lẫn nhau như thế nào?**

Cụ thể: Khi xử lý token tại vị trí $i$, thay vì chỉ nhìn vào hidden state của vị trí đó, Self-Attention cho phép mỗi vị trí "nhìn" vào tất cả các vị trí khác trong cùng chuỗi và **thu thập thông tin liên quan**.

**Ví dụ trực quan về Self-Attention:**

Xét câu: *"Ngân hàng bên bờ sông bị lũ cuốn."*

Từ "ngân hàng" là từ đa nghĩa. Để hiểu đúng nghĩa, cần nhìn vào từ "sông" và "lũ" — những từ này cho biết "ngân hàng" ở đây là bờ sông, không phải tổ chức tài chính. Self-Attention cho phép biểu diễn của "ngân hàng" được **làm phong phú bằng thông tin từ "sông" và "lũ"** thông qua cơ chế attention.

### 6.2 Trừu tượng hóa với Query, Key, Value

Self-Attention được thiết kế dựa trên mô hình **truy vấn cơ sở dữ liệu (database retrieval)**:

**Trực giác:** Hãy tưởng tượng một thư viện. Mỗi cuốn sách có:

- Một **nhãn tra cứu (Key)** — mô tả nội dung sách để hệ thống tra cứu có thể tìm.
- **Nội dung thực (Value)** — thông tin thực sự trong cuốn sách.

Người đọc đặt một **câu hỏi (Query)** — hỏi về chủ đề cụ thể. Hệ thống tra cứu so sánh câu hỏi với tất cả các nhãn (Keys), tìm ra cuốn sách liên quan nhất (high similarity), và trả về nội dung (Value) tương ứng.

Trong Self-Attention:

- **Query ($\mathbf{Q}$):** "Tôi đang tìm kiếm thông tin gì?" — đại diện cho vị trí hiện tại đang cần thu thập thông tin.
- **Key ($\mathbf{K}$):** "Tôi có thể cung cấp thông tin gì?" — đại diện cho nội dung của mỗi vị trí được "quảng cáo" để tra cứu.
- **Value ($\mathbf{V}$):** "Thông tin thực sự của tôi là gì?" — nội dung thực tế được cung cấp khi được chọn.

**Thiết kế quan trọng:** Từ cùng một input vector $\mathbf{x}_i$, tạo ra ba vectors khác nhau qua ba phép chiếu tuyến tính riêng biệt:

$$
\mathbf{q}_i = \mathbf{W}_Q \mathbf{x}_i \in \mathbb{R}^{d_k}
$$

$$
\mathbf{k}_i = \mathbf{W}_K \mathbf{x}_i \in \mathbb{R}^{d_k}
$$

$$
\mathbf{v}_i = \mathbf{W}_V \mathbf{x}_i \in \mathbb{R}^{d_v}
$$

Trong đó $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d_k \times d_{\text{model}}}$ và $\mathbf{W}_V \in \mathbb{R}^{d_v \times d_{\text{model}}}$ là các ma trận trọng số được học.

### 6.3 Công thức Self-Attention đầy đủ

**Bước 1 — Tính alignment scores:** Với cặp vị trí $(i, j)$:

$$
e_{ij} = \mathbf{q}_i^T \mathbf{k}_j
$$

Đây là dot product giữa query của vị trí $i$ và key của vị trí $j$ — đo độ tương thích giữa "điều vị trí $i$ cần" và "điều vị trí $j$ cung cấp."

**Bước 2 — Chuẩn hóa (chi tiết ở Phần VII):**

$$
\alpha_{ij} = \text{softmax}\left(\frac{e_{ij}}{\sqrt{d_k}}\right) = \frac{\exp(e_{ij}/\sqrt{d_k})}{\sum_{l=1}^{T} \exp(e_{il}/\sqrt{d_k})}
$$

**Bước 3 — Tổng hợp values:**

$$
\mathbf{z}_i = \sum_{j=1}^{T} \alpha_{ij} \mathbf{v}_j
$$

Vector $\mathbf{z}_i$ là biểu diễn mới của vị trí $i$ — được làm phong phú bằng thông tin từ tất cả các vị trí khác trong chuỗi, được trọng số theo mức độ liên quan.

**Dạng ma trận — compact và hiệu quả:**

Xếp tất cả queries, keys, values thành ma trận:

$$
\mathbf{Q} = \mathbf{X} \mathbf{W}_Q^T \in \mathbb{R}^{T \times d_k}
$$

$$
\mathbf{K} = \mathbf{X} \mathbf{W}_K^T \in \mathbb{R}^{T \times d_k}
$$

$$
\mathbf{V} = \mathbf{X} \mathbf{W}_V^T \in \mathbb{R}^{T \times d_v}
$$

Trong đó $\mathbf{X} \in \mathbb{R}^{T \times d_{\text{model}}}$ là ma trận input (tất cả token embeddings).

Toàn bộ Self-Attention được tính bằng:

$$
\boxed{\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}}
$$

Phép tính $\mathbf{Q}\mathbf{K}^T \in \mathbb{R}^{T \times T}$ tạo ra **ma trận Attention** — tất cả $T^2$ cặp alignment scores được tính song song trong một phép nhân ma trận duy nhất! Đây là lý do tại sao Self-Attention có thể được song song hóa hoàn toàn — khác biệt căn bản so với LSTM.

### 6.4 Ý nghĩa hình học của Self-Attention

Xét không gian hình học của Q, K, V:

**Alignment score $e_{ij} = \mathbf{q}_i^T \mathbf{k}_j$ là cosin similarity (chưa chuẩn hóa):**

$$
e_{ij} = \|\mathbf{q}_i\| \|\mathbf{k}_j\| \cos\theta_{ij}
$$

Giá trị cao khi: (1) $\|\mathbf{q}_i\|$ và $\|\mathbf{k}_j\|$ lớn, VÀ (2) góc giữa $\mathbf{q}_i$ và $\mathbf{k}_j$ nhỏ (hướng giống nhau).

**Ý nghĩa của $\mathbf{W}_Q$ và $\mathbf{W}_K$:** Hai ma trận này chiếu input vào không gian Q/K nơi các vị trí "cần nhau" về mặt ngữ nghĩa được ánh xạ đến các vectors có hướng giống nhau. Mô hình học cách tổ chức không gian này để alignment score phản ánh đúng mối quan hệ ngữ nghĩa.

**Ví dụ:** Trong câu *"It is a cat. It is small."*, Self-Attention học cách $\mathbf{q}$ của "It" (câu 2) và $\mathbf{k}$ của "cat" có góc nhỏ → alignment score cao → biểu diễn "It" được cập nhật với thông tin từ "cat" → coreference resolution.

---

## VII. SCALED DOT-PRODUCT ATTENTION

### 7.1 Vấn đề với Dot-Product thuần túy ở chiều cao

Khi $d_k$ lớn, dot product $\mathbf{q}^T \mathbf{k}$ có thể trở nên rất lớn về giá trị tuyệt đối. Để thấy tại sao, xét trường hợp đơn giản nhất: $\mathbf{q}$ và $\mathbf{k}$ có các phần tử được rút từ phân phối chuẩn $\mathcal{N}(0, 1)$ độc lập.

Khi đó:

$$
\mathbb{E}[\mathbf{q}^T \mathbf{k}] = \sum_{i=1}^{d_k} \mathbb{E}[q_i k_i] = 0
$$

$$
\text{Var}[\mathbf{q}^T \mathbf{k}] = \sum_{i=1}^{d_k} \text{Var}[q_i k_i] = d_k
$$

Độ lệch chuẩn của dot product: $\sqrt{d_k}$.

**Hậu quả:** Khi $d_k = 64$, độ lệch chuẩn = 8. Khi $d_k = 512$, độ lệch chuẩn = 22.6. Với $d_k$ lớn, dot products có magnitude lớn → **đầu vào của softmax có giá trị rất lớn** → **softmax bị saturate**.

### 7.2 Phân tích toán học về Softmax Saturation

Khi đầu vào của softmax rất lớn, softmax ở trạng thái **bão hòa**: phần lớn attention weight tập trung vào một vị trí duy nhất (gần như 1), các vị trí còn lại gần như 0.

Cụ thể, với $e_1 \gg e_j$ với mọi $j > 1$:

$$
\text{softmax}(e_1) = \frac{e^{e_1}}{\sum_j e^{e_j}} \approx 1, \quad \text{softmax}(e_j) \approx 0 \text{ với } j > 1
$$

**Hậu quả với gradient:** Đạo hàm của softmax gần 0 khi đầu vào rất lớn (vùng bão hòa) → **gradient cực nhỏ** → vanishing gradient tại softmax layer → học không hiệu quả.

Cụ thể: $\frac{\partial \text{softmax}(x_i)}{\partial x_j} = \text{softmax}(x_i)(\delta_{ij} - \text{softmax}(x_j))$. Khi softmax bão hòa ($\approx 0$ hoặc $\approx 1$), tích trên gần bằng 0.

### 7.3 Giải pháp — Chia cho $\sqrt{d_k}$

Giải pháp của Vaswani et al. (2017) cực kỳ đơn giản: **chia dot product cho $\sqrt{d_k}$** trước khi đưa vào softmax:

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}
$$

**Tại sao $\sqrt{d_k}$?** Vì độ lệch chuẩn của dot product là $\sqrt{d_k}$, chia cho $\sqrt{d_k}$ chuẩn hóa phân phối về $\mathcal{N}(0, 1)$ — vùng mà softmax hoạt động hiệu quả nhất (gradient không quá nhỏ).

Sau khi scale: $\frac{e_{ij}}{\sqrt{d_k}}$ có phân phối $\mathcal{N}(0, 1)$ → softmax input trong vùng tuyến tính → gradient tốt → học hiệu quả.

**Ví dụ số học:**

| $d_k$ | Std dev trước scale | Std dev sau scale |
| ------- | --------------------- | ----------------- |
| 16      | 4.0                   | 1.0               |
| 64      | 8.0                   | 1.0               |
| 256     | 16.0                  | 1.0               |
| 512     | 22.6                  | 1.0               |

Sau khi chia cho $\sqrt{d_k}$, phân phối luôn là $\mathcal{N}(0, 1)$ bất kể $d_k$. Đây là lý do **"Scaled"** trong Scaled Dot-Product Attention.

### 7.4 Mối quan hệ với Temperature trong Softmax

Người ta thường nói về **temperature** trong softmax: $\text{softmax}(x/\tau)$ với $\tau$ là temperature.

- $\tau \to 0$: softmax bão hòa, phân phối gần như one-hot (winner-take-all)
- $\tau \to \infty$: softmax trở nên đều, mọi vị trí có attention weight bằng nhau
- $\tau = 1$: softmax tiêu chuẩn

Chia dot product cho $\sqrt{d_k}$ tương đương với tăng temperature khi $d_k$ lớn, ngăn softmax bão hòa quá sớm. Với $d_k$ nhỏ, scaling ít quan trọng hơn. Đây là lý do tại sao Bahdanau Attention (dùng MLP nhỏ) không cần scaling — MLP tự nhiên kiểm soát magnitude của output.

---

## VIII. SO SÁNH ATTENTION VỚI RNN/LSTM

### 8.1 Khả năng học phụ thuộc dài hạn

**RNN/LSTM:** Thông tin từ vị trí $j$ phải "di chuyển" qua $|t - j|$ bước (hidden state updates) để ảnh hưởng đến vị trí $t$. Với chuỗi dài, thông tin bị suy giảm (vanishing gradient) hoặc bị "pha loãng" qua nhiều bước cập nhật.

**Attention:** Bất kỳ cặp vị trí $(i, j)$ nào đều có **kết nối trực tiếp** (direct path) qua attention weight $\alpha_{ij}$. Khoảng cách thông tin giữa mọi cặp vị trí là **O(1)** — không phụ thuộc vào $|i - j|$.

**Hệ quả:** Self-Attention có thể học long-range dependencies tốt hơn LSTM vì gradient path giữa bất kỳ hai vị trí nào đều ngắn như nhau.

### 8.2 Song song hóa

**RNN/LSTM:** Sequential — bắt buộc tính $\mathbf{h}_t$ trước khi tính $\mathbf{h}_{t+1}$. Không thể song song hóa forward pass. Độ phức tạp thời gian cho chuỗi độ dài $T$: $O(T)$ sequential operations.

**Self-Attention:** Hoàn toàn song song — toàn bộ ma trận $\mathbf{Q}\mathbf{K}^T$ được tính trong một phép nhân ma trận duy nhất, và $\text{softmax}(\cdot)\mathbf{V}$ cũng là một phép nhân ma trận. $O(1)$ sequential operations — tất cả token được xử lý đồng thời!

**Tác động thực tế:** Với GPU hiện đại, training Transformer nhanh hơn LSTM nhiều lần cho cùng độ dài chuỗi. Đây là một trong những lý do chính khiến Transformer có thể scale đến mô hình rất lớn.

### 8.3 Diễn giải mô hình (Interpretability)

**RNN/LSTM:** Hidden state là vector chiều cao, khó diễn giải trực tiếp. Khó trả lời câu hỏi "Tại sao mô hình sinh ra token này?"

**Attention:** Attention weights $\alpha_{ij}$ là **ma trận số thực có thể trực quan hóa**. Dù không hoàn toàn giải thích cơ chế nội tại của mô hình, attention weights cung cấp một dạng **post-hoc explanation** có giá trị: "Mô hình đặt chú ý cao vào token nào khi sinh token hiện tại?"

**Lưu ý học thuật:** Jain & Wallace (2019) và Wiegreffe & Pinter (2019) đã tranh luận về mức độ "thực sự" của attention làm explanation. Có nghiên cứu cho thấy high attention weight không luôn luôn tương quan với high importance. Đây là lĩnh vực nghiên cứu đang hoạt động (explainability in NLP).

### 8.4 Độ phức tạp tính toán

| Loại Layer    | Time Complexity            | Space Complexity | Sequential Ops |
| -------------- | -------------------------- | ---------------- | -------------- |
| RNN            | $O(T \cdot d^2)$         | $O(d)$         | $O(T)$       |
| LSTM           | $O(T \cdot d^2)$         | $O(d)$         | $O(T)$       |
| Self-Attention | $O(T^2 \cdot d)$         | $O(T^2 + Td)$  | $O(1)$       |
| Convolution    | $O(k \cdot T \cdot d^2)$ | $O(d)$         | $O(T/k)$     |

Lưu ý: Self-Attention có $O(T^2)$ trong time và space — đây là **quadratic complexity** với độ dài chuỗi. Đây chính là hạn chế của Transformer với chuỗi rất dài (T > 512), dẫn đến nhiều nghiên cứu về **Efficient Attention** (Longformer, BigBird, Linear Attention, v.v.) — một hướng nghiên cứu sôi động hiện nay.

---

## IX. VISUALIZATION ATTENTION

### 9.1 Attention Heatmap — Công cụ phân tích không thể thiếu

Attention matrix $\mathbf{A} \in \mathbb{R}^{T' \times T}$ (decoder length × encoder length) có thể được trực quan hóa như một **heatmap**: ô $(t, j)$ tô màu theo giá trị $\alpha_{tj}$ — màu đậm = chú ý nhiều, màu nhạt = chú ý ít.

Heatmap này cho phép:

1. **Phân tích alignment:** Câu dịch có bám sát cấu trúc ngữ nghĩa không?
2. **Phát hiện lỗi:** Token nào trong câu nguồn bị bỏ qua hay được chú ý sai?
3. **So sánh ngôn ngữ:** Thấy được sự khác biệt trật tự từ giữa các ngôn ngữ.

### 9.2 Ví dụ phân tích Attention cho cặp Anh-Việt

**Câu nguồn (English):** "The student who won the scholarship will study abroad."
**Câu đích (Vietnamese):** "Sinh viên đã giành được học bổng sẽ du học nước ngoài."

```
Attention Matrix (giá trị ví dụ — lý tưởng sau khi train):

                  The  student  who  won  the  schol.  will  study  abroad
Sinh viên        [0.1   0.75   0.05 0.03 0.02  0.03   0.01  0.01   0.01 ]
đã               [0.02  0.03   0.05 0.72 0.04  0.05   0.03  0.04   0.02 ]
giành            [0.02  0.04   0.03 0.73 0.05  0.05   0.02  0.04   0.02 ]
được             [0.02  0.03   0.03 0.05 0.04  0.75   0.03  0.03   0.02 ]
học bổng         [0.02  0.03   0.02 0.04 0.03  0.79   0.02  0.03   0.02 ]
sẽ               [0.02  0.03   0.02 0.03 0.02  0.03   0.79  0.03   0.03 ]
du học           [0.02  0.02   0.02 0.02 0.02  0.03   0.04  0.79   0.04 ]
nước ngoài       [0.02  0.02   0.02 0.02 0.02  0.03   0.03  0.05   0.79 ]
```

**Phân tích heatmap:**

- *Đường chéo chính mạnh:* "Sinh viên" → "student", "học bổng" → "scholarship", "sẽ" → "will" — alignment gần như one-to-one cho các từ có nghĩa tương đương.
- *"Đã giành được" → "won":* Cụm động từ tiếng Việt "đã giành được" mapping vào một từ "won" trong tiếng Anh — ba hàng attention đều chú ý chủ yếu vào "won" với attention weights cao.
- *"nước ngoài" → "abroad":* Một từ tiếng Anh ("abroad") tương ứng hai từ tiếng Việt ("nước ngoài") — cả hai đều chú ý vào "abroad".
- *"The" (article):* Ít được chú ý bởi bất kỳ từ đích nào — tiếng Việt không có mạo từ, nên decoder học cách "bỏ qua" "The".

### 9.3 Attention trong Self-Attention — Coreference Resolution

Trong Self-Attention (không phải cross-attention), heatmap cho thấy **cặp nào trong cùng câu "nhìn" nhau**:

**Câu:** "Con mèo ngồi trên ghế vì **nó** mệt."

Attention của từ "nó" (query) với các từ khác (keys):

```
"nó" attention weights:
Con    mèo    ngồi   trên   ghế    vì     nó     mệt
0.05  [0.72]  0.04   0.03   0.06   0.04   0.02   0.04
```

Từ "nó" đặt attention cao nhất vào "mèo" → mô hình đã học coreference: "nó" = "mèo". Đây là thông tin ngữ nghĩa quý giá mà RNN khó nắm bắt.

---

## X. VAI TRÒ CỦA ATTENTION TRONG SỰ RA ĐỜI CỦA TRANSFORMER

### 10.1 Tiến trình lịch sử — Từ Attention như "add-on" đến "core mechanism"

**Giai đoạn 1 — Attention như phụ kiện (2015–2016):** Bahdanau và Luong thêm Attention vào Seq2Seq hiện có như một module bổ sung. Kiến trúc vẫn là LSTM + Attention. Kết quả cải thiện đáng kể, nhưng vẫn bị giới hạn bởi tính tuần tự của LSTM.

**Giai đoạn 2 — Self-Attention và câu hỏi mới (2016–2017):** Các nhà nghiên cứu nhận ra: nếu Attention đã cho phép kết nối trực tiếp giữa bất kỳ cặp vị trí nào, liệu ta có cần LSTM nữa không? Đây là câu hỏi tiền thân của Transformer.

**Giai đoạn 3 — "Attention Is All You Need" (2017):** Vaswani et al. đề xuất kiến trúc **Transformer** — loại bỏ hoàn toàn RNN và Convolution, chỉ dùng **Stack of Self-Attention layers** kết hợp với Feed-Forward Networks. Kết quả: BLEU cao hơn đáng kể trên WMT, training nhanh hơn nhiều lần.

### 10.2 Bốn đóng góp cốt lõi của Attention dẫn đến Transformer

**Đóng góp 1 — Direct connections giữa mọi cặp vị trí:**

Self-Attention tạo ra đồ thị có hướng đầy đủ (fully connected directed graph) giữa tất cả $T$ vị trí. Thông tin có thể chảy trực tiếp từ vị trí $i$ đến vị trí $j$ trong $O(1)$ bước — bất kể $|i - j|$.

Điều này giải quyết triệt để vấn đề long-range dependency mà LSTM chỉ giải quyết một phần.

**Đóng góp 2 — Song song hóa tự nhiên:**

Vì $\mathbf{Q}\mathbf{K}^T\mathbf{V}$ là phép nhân ma trận, toàn bộ sequence được xử lý song song trong một bước. Không còn bottleneck tuần tự của RNN. Điều này mở ra khả năng training trên corpus cực lớn với GPU/TPU cluster.

**Đóng góp 3 — Multi-Head Attention:**

Vaswani et al. đề xuất **Multi-Head Attention** — thay vì một attention head duy nhất, dùng $h$ heads song song, mỗi head học một kiểu relationship khác nhau:

$$
\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\mathbf{W}_O
$$

$$
\text{head}_i = \text{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V)
$$

Mỗi head có thể chuyên biệt hóa: head 1 học coreference, head 2 học syntactic dependency, head 3 học semantic similarity, v.v.

**Đóng góp 4 — Interpretability như nguyên tắc thiết kế:**

Bằng cách đặt Attention ở trung tâm kiến trúc, các nhà nghiên cứu có thể phân tích hoạt động bên trong của mô hình thông qua attention weights — một bước tiến quan trọng về explainability.

### 10.3 Những gì Attention cần thêm để thành Transformer

Attention alone không đủ để tạo thành Transformer. Buổi 6 sẽ trình bày các thành phần cần thiết khác:

1. **Positional Encoding:** Self-Attention không có thông tin về thứ tự từ (invariant to permutation). Cần thêm positional encoding.
2. **Feed-Forward Networks:** Sau mỗi attention layer, thêm một FFN để tăng khả năng biểu diễn phi tuyến.
3. **Residual Connections + Layer Normalization:** Để training ổn định với nhiều layers.
4. **Masking:** Decoder cần masked attention để tránh "nhìn trước" tương lai.

> **Kết luận Phần X:** Attention Mechanism là "hạt giống" và Transformer là "cây trưởng thành" mọc ra từ hạt giống đó. Hiểu sâu Attention là điều kiện tiên quyết để hiểu Transformer — và qua đó, toàn bộ kiến trúc BERT, GPT, T5, và thế giới Large Language Models hiện đại.

---

## XI. THỰC HÀNH TRÊN LỚP

> **Môi trường:** Google Colab (GPU) hoặc máy có CUDA.
> **Cài đặt:** `pip install torch matplotlib numpy`

### 11.1 Seq2Seq với Bahdanau Attention cho Dịch Máy Đơn giản

```python
# ============================================================
# BUỔI 5 — THỰC HÀNH: SEQ2SEQ + ATTENTION
# Bài toán: Dịch số nguyên từ dạng chữ tiếng Anh → tiếng Việt
# Ví dụ: "one two three" → "một hai ba"
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
```

```python
# ============================================================
# BƯỚC 1: DỮ LIỆU SONG NGỮ
# ============================================================

# Dataset dịch số: English → Vietnamese
# Đơn giản hóa nhưng đủ để minh họa alignment
translation_pairs = [
    ("one", "một"),
    ("two", "hai"),
    ("three", "ba"),
    ("four", "bốn"),
    ("five", "năm"),
    ("one two", "một hai"),
    ("two three", "hai ba"),
    ("three four", "ba bốn"),
    ("four five", "bốn năm"),
    ("one two three", "một hai ba"),
    ("two three four", "hai ba bốn"),
    ("three four five", "ba bốn năm"),
    ("one two three four", "một hai ba bốn"),
    ("two three four five", "hai ba bốn năm"),
    ("one two three four five", "một hai ba bốn năm"),
    ("five four three two one", "năm bốn ba hai một"),
    ("one three five", "một ba năm"),
    ("two four", "hai bốn"),
    ("five one three", "năm một ba"),
    ("four two one five three", "bốn hai một năm ba"),
    ("one one two", "một một hai"),
    ("three three three", "ba ba ba"),
    ("five five", "năm năm"),
    ("two one four three five", "hai một bốn ba năm"),
]

print(f"Số cặp câu: {len(translation_pairs)}")
print("\nMẫu dữ liệu (5 đầu):")
for src, tgt in translation_pairs[:5]:
    print(f"  EN: '{src}' → VI: '{tgt}'")
```

```python
# ============================================================
# BƯỚC 2: XÂY DỰNG VOCABULARY
# ============================================================

class SimpleVocab:
    """Vocabulary đơn giản cho bài toán dịch."""
    PAD = '<PAD>'    # 0
    SOS = '<SOS>'    # 1: Start Of Sentence
    EOS = '<EOS>'    # 2: End Of Sentence
    UNK = '<UNK>'    # 3: Unknown

    def __init__(self):
        self.word2idx = {
            self.PAD: 0, self.SOS: 1, self.EOS: 2, self.UNK: 3
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}

    def build(self, sentences: list):
        for sent in sentences:
            for word in sent.strip().split():
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word

    def encode(self, sentence: str, add_sos=False, add_eos=True) -> list:
        tokens = sentence.strip().split()
        indices = [self.word2idx.get(t, self.word2idx[self.UNK])
                   for t in tokens]
        if add_sos:
            indices = [self.word2idx[self.SOS]] + indices
        if add_eos:
            indices = indices + [self.word2idx[self.EOS]]
        return indices

    def decode(self, indices: list) -> str:
        words = []
        for idx in indices:
            word = self.idx2word.get(idx, self.UNK)
            if word in (self.SOS, self.PAD):
                continue
            if word == self.EOS:
                break
            words.append(word)
        return ' '.join(words)

    def __len__(self):
        return len(self.word2idx)


# Xây dựng vocabulary cho cả nguồn và đích
src_vocab = SimpleVocab()
tgt_vocab = SimpleVocab()

src_sentences = [src for src, _ in translation_pairs]
tgt_sentences = [tgt for _, tgt in translation_pairs]

src_vocab.build(src_sentences)
tgt_vocab.build(tgt_sentences)

print(f"Source vocabulary: {src_vocab.word2idx}")
print(f"\nTarget vocabulary: {tgt_vocab.word2idx}")
```

```python
# ============================================================
# BƯỚC 3: DATASET VÀ DATALOADER
# ============================================================

class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=10):
        self.data = []
        for src_sent, tgt_sent in pairs:
            src_ids = src_vocab.encode(src_sent, add_eos=True)
            tgt_ids = tgt_vocab.encode(tgt_sent, add_sos=True, add_eos=True)
            if len(src_ids) <= max_len and len(tgt_ids) <= max_len:
                self.data.append((src_ids, tgt_ids))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_translation(batch):
    """Pad sequences trong batch về cùng độ dài."""
    src_seqs = [item[0] for item in batch]
    tgt_seqs = [item[1] for item in batch]

    src_max = max(len(s) for s in src_seqs)
    tgt_max = max(len(s) for s in tgt_seqs)

    src_padded = [s + [0] * (src_max - len(s)) for s in src_seqs]
    tgt_padded = [s + [0] * (tgt_max - len(s)) for s in tgt_seqs]

    return {
        'src': torch.tensor(src_padded, dtype=torch.long),  # (B, T_src)
        'tgt': torch.tensor(tgt_padded, dtype=torch.long),  # (B, T_tgt)
        'src_len': torch.tensor([len(s) for s in src_seqs], dtype=torch.long),
    }


# Chia train/test
split_idx = int(0.8 * len(translation_pairs))
train_pairs = translation_pairs[:split_idx]
test_pairs  = translation_pairs[split_idx:]

train_dataset = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
test_dataset  = TranslationDataset(test_pairs,  src_vocab, tgt_vocab)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True,
                          collate_fn=collate_translation)
test_loader  = DataLoader(test_dataset,  batch_size=8, shuffle=False,
                          collate_fn=collate_translation)

print(f"Train samples: {len(train_dataset)}")
print(f"Test  samples: {len(test_dataset)}")
```

```python
# ============================================================
# BƯỚC 4: ENCODER (BiLSTM)
# ============================================================

class Encoder(nn.Module):
    """
    BiLSTM Encoder.
    Đọc câu nguồn và tạo ra chuỗi hidden states.
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim,
                 n_layers=1, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # BiLSTM: output dimension = hidden_dim * 2
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)

        # Chiếu hidden state của BiLSTM (2*hidden_dim) về hidden_dim
        # để decoder có thể dùng làm initial state
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell   = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, src, src_len):
        """
        Args:
            src:     (B, T_src) — word indices
            src_len: (B,)       — độ dài thực

        Returns:
            encoder_outputs: (B, T_src, hidden_dim*2) — hidden states mọi bước
            (hidden, cell):  mỗi (B, hidden_dim) — initial state cho decoder
        """
        embedded = self.dropout(self.embedding(src))  # (B, T, embed_dim)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_len.cpu(),
            batch_first=True, enforce_sorted=False
        )
        packed_output, (hidden, cell) = self.lstm(packed)

        # encoder_outputs: (B, T, hidden_dim*2)
        encoder_outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True
        )

        # Kết hợp forward và backward hidden states cho initial decoder state
        # hidden: (n_layers*2, B, hidden_dim) → lấy layer cuối
        # hidden[-2]: forward direction của layer cuối
        # hidden[-1]: backward direction của layer cuối
        hidden_combined = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (B, 2*hidden)
        cell_combined   = torch.cat([cell[-2],   cell[-1]],   dim=1)  # (B, 2*hidden)

        # Chiếu về hidden_dim cho decoder
        decoder_hidden = torch.tanh(self.fc_hidden(hidden_combined))  # (B, hidden_dim)
        decoder_cell   = torch.tanh(self.fc_cell(cell_combined))      # (B, hidden_dim)

        return encoder_outputs, (decoder_hidden.unsqueeze(0),
                                  decoder_cell.unsqueeze(0))
```

```python
# ============================================================
# BƯỚC 5: BAHDANAU ATTENTION MODULE
# ============================================================

class BahdanauAttention(nn.Module):
    """
    Bahdanau (Additive) Attention.

    Công thức:
        e_tj = v_a^T * tanh(W_a * s_{t-1} + U_a * h_j + b_a)
        α_tj = softmax(e_tj)
        c_t  = sum_j(α_tj * h_j)
    """
    def __init__(self, decoder_dim, encoder_dim, attention_dim):
        super().__init__()
        self.decoder_dim   = decoder_dim
        self.encoder_dim   = encoder_dim
        self.attention_dim = attention_dim

        # W_a: chiếu decoder state
        self.W_a = nn.Linear(decoder_dim, attention_dim, bias=False)

        # U_a: chiếu encoder states
        # (Precompute một lần cho cả sequence — optimization quan trọng)
        self.U_a = nn.Linear(encoder_dim, attention_dim, bias=False)

        # v_a: chiếu về scalar
        self.v_a = nn.Linear(attention_dim, 1, bias=False)

        # Bias term (thêm vào tanh)
        self.b_a = nn.Parameter(torch.zeros(attention_dim))

    def forward(self, decoder_hidden, encoder_outputs, mask=None):
        """
        Args:
            decoder_hidden:  (B, decoder_dim) — trạng thái decoder hiện tại s_{t-1}
            encoder_outputs: (B, T_src, encoder_dim) — tất cả encoder hidden states
            mask:            (B, T_src) — True ở vị trí PAD (để exclude khỏi attention)

        Returns:
            context:         (B, encoder_dim) — context vector c_t
            attention_weights: (B, T_src) — α_{tj} cho tất cả j
        """
        B, T_src, enc_dim = encoder_outputs.size()

        # ---- Tính alignment scores ----

        # Chiếu decoder hidden: (B, decoder_dim) → (B, attention_dim)
        # Unsqueeze để broadcast: (B, 1, attention_dim)
        dec_proj = self.W_a(decoder_hidden).unsqueeze(1)  # (B, 1, attention_dim)

        # Chiếu encoder outputs: (B, T_src, encoder_dim) → (B, T_src, attention_dim)
        enc_proj = self.U_a(encoder_outputs)               # (B, T_src, attention_dim)

        # Cộng hai projections (additive!) + bias + tanh
        # Broadcasting: (B, 1, attention_dim) + (B, T_src, attention_dim) = (B, T_src, attention_dim)
        energy = self.v_a(torch.tanh(dec_proj + enc_proj + self.b_a))
        # energy: (B, T_src, 1)

        # Squeeze chiều cuối: (B, T_src) — đây là alignment scores e_tj
        energy = energy.squeeze(2)

        # ---- Masking PAD tokens ----
        # Không muốn attention weights cao tại các vị trí PAD
        if mask is not None:
            energy = energy.masked_fill(mask, float('-inf'))
            # Đặt -inf tại PAD positions → sau softmax sẽ là 0

        # ---- Softmax để được attention weights ----
        attention_weights = F.softmax(energy, dim=1)  # (B, T_src)

        # ---- Tính context vector ----
        # Einsum: sum over T_src dimension
        # context[b, enc] = sum_j(α[b,j] * h[b,j,enc])
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (B, 1, T_src)
            encoder_outputs                  # (B, T_src, encoder_dim)
        ).squeeze(1)                         # (B, encoder_dim)

        return context, attention_weights
```

```python
# ============================================================
# BƯỚC 6: DECODER VỚI ATTENTION
# ============================================================

class AttentionDecoder(nn.Module):
    """
    LSTM Decoder với Bahdanau Attention.

    Tại mỗi bước t:
        1. Tính context vector c_t từ attention
        2. Nối [y_{t-1}; c_t] làm input cho LSTM
        3. Sinh phân phối xác suất P(y_t)
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim,
                 encoder_dim, attention_dim, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout   = nn.Dropout(dropout)

        # LSTM nhận: embed + context vector
        self.lstm = nn.LSTMCell(
            input_size=embed_dim + encoder_dim,  # nối embedding và context
            hidden_size=hidden_dim
        )

        # Attention module
        self.attention = BahdanauAttention(hidden_dim, encoder_dim, attention_dim)

        # Output projection: hidden_dim → vocab_size
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward_step(self, tgt_token, hidden, cell,
                     encoder_outputs, src_mask):
        """
        Thực hiện một bước decoding.

        Args:
            tgt_token:       (B,)  — token đích hiện tại (teacher forcing)
            hidden, cell:    (B, hidden_dim) — LSTM states
            encoder_outputs: (B, T_src, encoder_dim)
            src_mask:        (B, T_src) — mask cho PAD positions

        Returns:
            logits:   (B, vocab_size) — unnormalized scores
            hidden, cell: (B, hidden_dim) — new LSTM states
            attn_weights: (B, T_src) — attention weights cho bước này
        """
        # Embedding input token
        embedded = self.dropout(self.embedding(tgt_token))  # (B, embed_dim)

        # Tính context vector từ attention
        context, attn_weights = self.attention(hidden, encoder_outputs, src_mask)
        # context: (B, encoder_dim)

        # LSTM input = nối embedding và context
        lstm_input = torch.cat([embedded, context], dim=1)
        # lstm_input: (B, embed_dim + encoder_dim)

        # LSTMCell step
        hidden, cell = self.lstm(lstm_input, (hidden, cell))

        # Sinh output distribution
        logits = self.fc_out(self.dropout(hidden))  # (B, vocab_size)

        return logits, hidden, cell, attn_weights

    def forward(self, tgt, init_hidden, init_cell,
                encoder_outputs, src_mask):
        """
        Teacher forcing: dùng ground truth target tại mỗi bước.

        Args:
            tgt:             (B, T_tgt) — target sequence (bao gồm SOS)
            init_hidden:     (1, B, hidden_dim) — từ encoder
            init_cell:       (1, B, hidden_dim) — từ encoder

        Returns:
            all_logits:      (B, T_tgt-1, vocab_size)
            all_attn_weights: (B, T_tgt-1, T_src)
        """
        B, T_tgt = tgt.size()
        T_src    = encoder_outputs.size(1)

        # Squeeze layer dimension
        hidden = init_hidden.squeeze(0)  # (B, hidden_dim)
        cell   = init_cell.squeeze(0)    # (B, hidden_dim)

        all_logits       = []
        all_attn_weights = []

        # Teacher forcing: input = target token t, predict token t+1
        # tgt[:, 0] = SOS, tgt[:, 1:] = actual tokens + EOS
        for t in range(T_tgt - 1):
            tgt_token = tgt[:, t]  # (B,) — token tại bước t

            logits, hidden, cell, attn_w = self.forward_step(
                tgt_token, hidden, cell, encoder_outputs, src_mask
            )
            all_logits.append(logits)
            all_attn_weights.append(attn_w)

        # Stack: (T_tgt-1, B, vocab_size) → (B, T_tgt-1, vocab_size)
        all_logits       = torch.stack(all_logits, dim=1)
        all_attn_weights = torch.stack(all_attn_weights, dim=1)

        return all_logits, all_attn_weights
```

```python
# ============================================================
# BƯỚC 7: SEQ2SEQ MODEL TỔNG HỢP
# ============================================================

class Seq2SeqAttention(nn.Module):
    """Seq2Seq model hoàn chỉnh với Bahdanau Attention."""

    def __init__(self, src_vocab_size, tgt_vocab_size,
                 embed_dim=64, hidden_dim=128, attention_dim=64,
                 n_layers=1, dropout=0.3):
        super().__init__()

        encoder_output_dim = hidden_dim * 2  # BiLSTM output

        self.encoder = Encoder(
            src_vocab_size, embed_dim, hidden_dim,
            n_layers, dropout
        )
        self.decoder = AttentionDecoder(
            tgt_vocab_size, embed_dim, hidden_dim,
            encoder_output_dim, attention_dim, dropout
        )

    def create_src_mask(self, src):
        """Tạo mask: True tại vị trí PAD (index 0)."""
        return (src == 0)  # (B, T_src)

    def forward(self, src, tgt, src_len):
        """
        Args:
            src:     (B, T_src)
            tgt:     (B, T_tgt) — bao gồm SOS ở đầu
            src_len: (B,)
        """
        encoder_outputs, (hidden, cell) = self.encoder(src, src_len)
        src_mask = self.create_src_mask(src)

        logits, attn_weights = self.decoder(
            tgt, hidden, cell, encoder_outputs, src_mask
        )
        return logits, attn_weights

    def translate(self, src_sent: str, src_vocab, tgt_vocab,
                  max_len=20, device=device):
        """
        Dịch một câu mới (greedy decoding, không dùng teacher forcing).
        """
        self.eval()
        with torch.no_grad():
            # Encode source
            src_ids = src_vocab.encode(src_sent, add_eos=True)
            src     = torch.tensor([src_ids], dtype=torch.long).to(device)
            src_len = torch.tensor([len(src_ids)], dtype=torch.long)
            src_mask = self.create_src_mask(src)

            encoder_outputs, (hidden, cell) = self.encoder(src, src_len)
            hidden = hidden.squeeze(0)  # (1, hidden_dim)
            cell   = cell.squeeze(0)

            # Decode từng bước (greedy)
            tgt_token   = torch.tensor([tgt_vocab.word2idx['<SOS>']]).to(device)
            generated   = []
            all_attns   = []

            for _ in range(max_len):
                logits, hidden, cell, attn_w = self.decoder.forward_step(
                    tgt_token, hidden, cell, encoder_outputs, src_mask
                )
                # Greedy: lấy token có xác suất cao nhất
                tgt_token = logits.argmax(dim=1)  # (1,)
                token_id  = tgt_token.item()

                if token_id == tgt_vocab.word2idx['<EOS>']:
                    break
                if token_id not in (tgt_vocab.word2idx['<PAD>'],
                                    tgt_vocab.word2idx['<SOS>']):
                    generated.append(tgt_vocab.idx2word[token_id])
                    all_attns.append(attn_w.squeeze(0).cpu().numpy())

            return ' '.join(generated), np.array(all_attns), src_ids


# ---- Khởi tạo mô hình ----
EMBED_DIM     = 32
HIDDEN_DIM    = 64
ATTENTION_DIM = 32

model = Seq2SeqAttention(
    src_vocab_size=len(src_vocab),
    tgt_vocab_size=len(tgt_vocab),
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    attention_dim=ATTENTION_DIM,
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Tổng số tham số: {total_params:,}")
```

```python
# ============================================================
# BƯỚC 8: TRAINING LOOP
# ============================================================

def train_seq2seq(model, loader, optimizer, criterion, clip=1.0):
    model.train()
    epoch_loss = 0
    for batch in loader:
        src     = batch['src'].to(device)
        tgt     = batch['tgt'].to(device)
        src_len = batch['src_len']

        optimizer.zero_grad()

        # Forward pass
        # tgt[:, :-1]: input (SOS...token[-1])
        # tgt[:, 1:]: target (token[1]...EOS)
        logits, _ = model(src, tgt[:, :-1], src_len)

        # Reshape để tính loss
        # logits: (B, T_tgt-1, vocab_size) → (B*(T_tgt-1), vocab_size)
        # target: (B, T_tgt-1) → (B*(T_tgt-1),)
        B, T, V   = logits.shape
        loss = criterion(
            logits.contiguous().view(B * T, V),
            tgt[:, 1:].contiguous().view(B * T)
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(loader)


criterion = nn.CrossEntropyLoss(ignore_index=0)  # Bỏ qua PAD
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=10, factor=0.5, verbose=False
)

N_EPOCHS = 200
print(f"\nTraining Seq2Seq + Attention ({N_EPOCHS} epochs)...")
print(f"{'Epoch':>8} {'Train Loss':>12}")

for epoch in range(1, N_EPOCHS + 1):
    train_loss = train_seq2seq(model, train_loader, optimizer, criterion)
    scheduler.step(train_loss)
    if epoch % 50 == 0 or epoch == 1:
        print(f"{epoch:>8} {train_loss:>12.4f}")

print("Training hoàn thành!")
```

```python
# ============================================================
# BƯỚC 9: KIỂM TRA KẾT QUẢ VÀ VISUALIZATION ATTENTION
# ============================================================

def visualize_attention(src_sentence, model, src_vocab, tgt_vocab):
    """
    Dịch một câu và visualize attention weights như heatmap.
    """
    translation, attn_weights, src_ids = model.translate(
        src_sentence, src_vocab, tgt_vocab
    )

    # Lấy từ nguồn (bỏ EOS)
    src_words = src_sentence.split()
    tgt_words = translation.split()

    if len(attn_weights) == 0 or len(tgt_words) == 0:
        print(f"Dịch: '{src_sentence}' → '{translation}'")
        return

    # Cắt attn_weights về số từ đích
    attn_matrix = attn_weights[:len(tgt_words), :len(src_words)]

    # Vẽ heatmap
    fig, ax = plt.subplots(figsize=(max(6, len(src_words) * 1.2),
                                     max(4, len(tgt_words) * 0.8)))

    heatmap = ax.matshow(attn_matrix, cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(heatmap, ax=ax, shrink=0.8)

    # Labels
    ax.set_xticks(range(len(src_words)))
    ax.set_yticks(range(len(tgt_words)))
    ax.set_xticklabels(src_words, rotation=45, ha='left', fontsize=11)
    ax.set_yticklabels(tgt_words, fontsize=11)

    # Hiển thị giá trị trong mỗi ô
    for i in range(len(tgt_words)):
        for j in range(len(src_words)):
            if j < attn_matrix.shape[1] and i < attn_matrix.shape[0]:
                val = attn_matrix[i, j]
                color = 'white' if val > 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=9, color=color, fontweight='bold')

    ax.set_xlabel('Source (English)', fontsize=12, labelpad=10)
    ax.set_ylabel('Target (Vietnamese)', fontsize=12, labelpad=10)
    ax.set_title(f'Attention Weights\n"{src_sentence}" → "{translation}"',
                 fontsize=13, fontweight='bold', pad=15)

    plt.tight_layout()
    plt.savefig(f'attention_{src_sentence.replace(" ", "_")}.png',
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f'  Dịch: "{src_sentence}" → "{translation}"')


# Test dịch và visualize
print("\n" + "="*55)
print("KẾT QUẢ DỊCH VÀ ATTENTION VISUALIZATION:")
print("="*55)

test_sentences = [
    "one two three",
    "five four three two one",
    "one three five",
    "four two one five three",
]

for sent in test_sentences:
    print()
    visualize_attention(sent, model, src_vocab, tgt_vocab)
```

```python
# ============================================================
# BƯỚC 10: MINH HỌA SELF-ATTENTION (KHÔNG CẦN TRAINING)
# ============================================================
# Tính và visualize Self-Attention trực tiếp trên một câu

def compute_self_attention(sentence: str, vocab, d_model=16, d_k=8):
    """
    Tính Scaled Dot-Product Self-Attention cho một câu.
    Khởi tạo W_Q, W_K, W_V ngẫu nhiên để minh họa cơ chế.
    """
    tokens = sentence.split()
    T = len(tokens)

    # Giả lập: mỗi token có một embedding ngẫu nhiên (chỉ để minh họa)
    torch.manual_seed(42)
    X = torch.randn(T, d_model)  # (T, d_model)

    # Ma trận chiếu
    W_Q = torch.randn(d_model, d_k) * 0.1
    W_K = torch.randn(d_model, d_k) * 0.1
    W_V = torch.randn(d_model, d_k) * 0.1

    # Tính Q, K, V
    Q = X @ W_Q  # (T, d_k)
    K = X @ W_K  # (T, d_k)
    V = X @ W_V  # (T, d_k)

    # ---- SCALED DOT-PRODUCT ATTENTION ----
    # Bước 1: Q * K^T
    scores = Q @ K.T  # (T, T) — alignment scores trước scaling

    print(f"\nAlignment scores (trước scaling, sqrt(d_k)={d_k**0.5:.2f}):")
    print(f"  Mean: {scores.mean().item():.3f}, Std: {scores.std().item():.3f}")

    # Bước 2: Scale
    scores_scaled = scores / (d_k ** 0.5)

    print(f"Alignment scores (sau scaling):")
    print(f"  Mean: {scores_scaled.mean().item():.3f}, "
          f"Std: {scores_scaled.std().item():.3f}")

    # Bước 3: Softmax
    attn_weights = F.softmax(scores_scaled, dim=-1)  # (T, T)

    # Bước 4: Weighted sum of values
    output = attn_weights @ V  # (T, d_k)

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Heatmap attention weights
    im = axes[0].matshow(attn_weights.detach().numpy(), cmap='Oranges')
    plt.colorbar(im, ax=axes[0], shrink=0.8)
    axes[0].set_xticks(range(T))
    axes[0].set_yticks(range(T))
    axes[0].set_xticklabels(tokens, rotation=45, ha='left', fontsize=10)
    axes[0].set_yticklabels(tokens, fontsize=10)

    for i in range(T):
        for j in range(T):
            val = attn_weights[i, j].item()
            axes[0].text(j, i, f'{val:.2f}', ha='center', va='center',
                         fontsize=8, color='black' if val < 0.4 else 'white')

    axes[0].set_title('Self-Attention Weights', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Keys (vị trí được attend)', fontsize=10)
    axes[0].set_ylabel('Queries (vị trí đang query)', fontsize=10)

    # Heatmap alignment scores (để so sánh trước/sau softmax)
    im2 = axes[1].matshow(scores_scaled.detach().numpy(), cmap='RdYlBu_r')
    plt.colorbar(im2, ax=axes[1], shrink=0.8)
    axes[1].set_xticks(range(T))
    axes[1].set_yticks(range(T))
    axes[1].set_xticklabels(tokens, rotation=45, ha='left', fontsize=10)
    axes[1].set_yticklabels(tokens, fontsize=10)
    axes[1].set_title('Scaled Alignment Scores\n(trước softmax)',
                       fontsize=12, fontweight='bold')

    plt.suptitle(f'Self-Attention: "{sentence}"', fontsize=13,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('self_attention_demo.png', dpi=150, bbox_inches='tight')
    plt.show()

    return attn_weights


# Demo Self-Attention
demo_sent = "tôi yêu học máy học sâu"
print(f"\n{'='*55}")
print(f"DEMO SELF-ATTENTION: '{demo_sent}'")
print(f"{'='*55}")
attn = compute_self_attention(demo_sent, src_vocab, d_model=16, d_k=8)

print("\nChú thích: Với W_Q, W_K, W_V ngẫu nhiên, attention weights")
print("chưa có ý nghĩa ngữ nghĩa. Sau khi training Transformer,")
print("các ma trận W sẽ học để capture các mối quan hệ ngữ nghĩa thực.")
```

---

## XII. SO SÁNH CÁC LOẠI ATTENTION

| Tiêu chí                                             | Bahdanau (Additive)                                                     | Luong Dot-Product                     | Luong General                          | Scaled Dot-Product (Transformer)                        | Self-Attention                                                                                      |
| ------------------------------------------------------ | ----------------------------------------------------------------------- | ------------------------------------- | -------------------------------------- | ------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| **Công thức**                                  | $\mathbf{v}^T \tanh(\mathbf{W}_a\mathbf{s} + \mathbf{U}_a\mathbf{h})$ | $\mathbf{s}^T \mathbf{h}$           | $\mathbf{s}^T\mathbf{W}_a\mathbf{h}$ | $\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\mathbf{V}$ | $\text{softmax}(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}})\mathbf{V}$ với Q,K,V từ cùng chuỗi |
| **Loại**                                        | Cross-attention                                                         | Cross-attention                       | Cross-attention                        | Cross hoặc Self                                        | Self                                                                                                |
| **Tham số học**                                | $\mathbf{W}_a, \mathbf{U}_a, \mathbf{v}_a$                            | Không (0 params riêng)              | $\mathbf{W}_a$                       | $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$            | $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$                                                        |
| **Scaling**                                      | Không cần (MLP kiểm soát magnitude)                                 | Không (có thể cần với$d$ lớn) | Không                                 | Có (chia$\sqrt{d_k}$)                                | Có                                                                                                 |
| **Phụ thuộc chiều**                           | $d_s$ và $d_h$ có thể khác nhau                                 | $d_s = d_h$ bắt buộc              | $d_s, d_h$ tùy ý                   | $d_q = d_k$ bắt buộc                                | $d_q = d_k$ bắt buộc                                                                            |
| **Độ phức tạp**                              | $O(T \cdot d_a \cdot (d_s + d_h))$                                    | $O(T \cdot d)$                      | $O(T \cdot d^2)$                     | $O(T^2 \cdot d)$                                      | $O(T^2 \cdot d)$                                                                                  |
| **Khả năng song song (tính tất cả scores)** | Có thể precompute$\mathbf{U}_a\mathbf{H}$                           | ✅ Đầy đủ                         | ✅ Đầy đủ                          | ✅ Đầy đủ (ma trận)                                | ✅ Đầy đủ (ma trận)                                                                            |
| **Linh hoạt (expressiveness)**                  | Cao nhất trong cross-attention                                         | Thấp nhất                           | Trung bình                            | Cao (multi-head)                                        | Cao nhất (đồng thời cả chiều)                                                                 |
| **Phù hợp với**                               | Seq2Seq NMT (câu vừa)                                                 | Seq2Seq NMT (nhanh hơn)              | Seq2Seq NMT                            | Transformer encoder-decoder                             | Transformer encoder (BERT), decoder (GPT)                                                           |
| **Paper gốc**                                   | Bahdanau et al., 2015                                                   | Luong et al., 2015                    | Luong et al., 2015                     | Vaswani et al., 2017                                    | Vaswani et al., 2017                                                                                |

---

## XIII. CÂU HỎI THẢO LUẬN TRÊN LỚP

**Câu 1 — Về Information Bottleneck:**

Trong Seq2Seq thuần túy, context vector $\mathbf{c} \in \mathbb{R}^{512}$ phải đại diện cho toàn bộ câu nguồn. Giả sử câu nguồn có 100 từ và mỗi từ mang khoảng 10 "bits" thông tin ngữ nghĩa quan trọng — tổng khoảng 1000 bits. Một vector 512 chiều float32 chứa tối đa bao nhiêu bits thông tin theo lý thuyết thông tin (Shannon)? Từ đó, tính toán mức độ compression tối thiểu cần thiết. Kết quả này nói lên điều gì về giới hạn của fixed-length context vector?

**Câu 2 — Về Query, Key, Value:**

Tại sao cần ba ma trận riêng biệt $\mathbf{W}_Q$, $\mathbf{W}_K$, $\mathbf{W}_V$ thay vì chỉ dùng một ma trận $\mathbf{W}$ chung? Nếu đặt $\mathbf{W}_Q = \mathbf{W}_K = \mathbf{W}_V = \mathbf{I}$ (ma trận đơn vị), Self-Attention sẽ tính toán gì? Có trường hợp nào trong thực tế mà đặt $\mathbf{W}_Q = \mathbf{W}_K$ (nhưng $\mathbf{W}_V$ khác) là hợp lý không?

**Câu 3 — Về Softmax và Temperature:**

Scaled Dot-Product Attention chia cho $\sqrt{d_k}$ để ngăn softmax bão hòa. Tuy nhiên, trong một số ứng dụng, người ta **cố ý** muốn attention sắc nét (peaky) — đặt chú ý gần như hoàn toàn vào một hoặc hai vị trí. Bạn sẽ điều chỉnh công thức như thế nào? Đây có phải là vấn đề không? Nghĩ về trường hợp copying mechanism trong text summarization.

**Câu 4 — Về Attention như Interpretability:**

Một nhà nghiên cứu NLP cho rằng: "Attention weights là bằng chứng trực tiếp về những gì mô hình đang 'nghĩ' khi xử lý văn bản." Một nhà nghiên cứu khác phản bác: "Attention weights là sản phẩm phụ của tính toán, không phải giải thích về quá trình ra quyết định." Bạn đứng về phía nào? Hãy đưa ra ít nhất hai lập luận ủng hộ và hai lập luận phản đối việc dùng attention weights như explanation.

**Câu 5 — Về Quadratic Complexity:**

Self-Attention có độ phức tạp $O(T^2)$ — với $T = 1024$ tokens, cần tính $1024^2 \approx 10^6$ alignment scores. Đây trở thành vấn đề khi xử lý tài liệu dài (sách, bài báo khoa học). Biết rằng nhiều từ trong câu dài không liên quan đến nhau, bạn đề xuất chiến lược nào để giảm complexity mà vẫn giữ được phần lớn sức mạnh của Self-Attention? Gợi ý: Sparse Attention, Local Attention, Linformer.

---

## XIV. BÀI TẬP VỀ NHÀ

### 14.1 Bài tập lý thuyết

**Bài 1 (2 điểm) — Phân tích toán học Bahdanau Attention:**

Cho encoder BiLSTM với $d_h = 2$, tạo ra 3 encoder hidden states:

$$
\mathbf{h}_1 = \begin{pmatrix} 0.8 \\ 0.2 \end{pmatrix}, \quad \mathbf{h}_2 = \begin{pmatrix} -0.3 \\ 0.9 \end{pmatrix}, \quad \mathbf{h}_3 = \begin{pmatrix} 0.5 \\ -0.4 \end{pmatrix}
$$

Decoder state: $\mathbf{s} = \begin{pmatrix} 0.6 \\ 0.1 \end{pmatrix}$

Với các tham số attention (đã giả định sau khi train):

$$
\mathbf{W}_a = \begin{pmatrix} 1.0 & 0.5 \\ 0.5 & 1.0 \end{pmatrix}, \quad \mathbf{U}_a = \begin{pmatrix} 1.0 & 0.5 \\ 0.5 & 1.0 \end{pmatrix}, \quad \mathbf{v}_a = \begin{pmatrix} 1.0 \\ 1.0 \end{pmatrix}
$$

(a) Tính $\mathbf{W}_a \mathbf{s}$ và $\mathbf{U}_a \mathbf{h}_j$ cho $j = 1, 2, 3$.

(b) Tính alignment scores $e_j = \mathbf{v}_a^T \tanh(\mathbf{W}_a \mathbf{s} + \mathbf{U}_a \mathbf{h}_j)$ cho $j = 1, 2, 3$.

(c) Tính attention weights $\alpha_j = \text{softmax}(e_j)$.

(d) Tính context vector $\mathbf{c} = \sum_j \alpha_j \mathbf{h}_j$.

(e) Nhận xét: encoder position nào được "chú ý" nhiều nhất? Tại sao điều này có ý nghĩa khi decoder đang ở trạng thái $\mathbf{s}$?

---

**Bài 2 (2 điểm) — Scaled Dot-Product Attention:**

(a) Giả sử $d_k = 4$. Cho $\mathbf{Q} = \begin{pmatrix} 1 & 0 & 1 & 0 \end{pmatrix}$ (query của token thứ nhất) và ba keys:

$$
\mathbf{K} = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix}
$$

Tính $\mathbf{q}^T\mathbf{k}_j$ và $\frac{\mathbf{q}^T\mathbf{k}_j}{\sqrt{d_k}}$ cho $j = 1, 2, 3$.

(b) Tính attention weights $\alpha_j$ (bằng softmax).

(c) Giả sử $\mathbf{V} = \mathbf{K}$ (một trường hợp đơn giản). Tính output $\mathbf{z} = \sum_j \alpha_j \mathbf{v}_j$.

(d) So sánh alignment scores trước và sau scaling về mức độ "peakiness" của softmax (dùng entropy $H = -\sum_j \alpha_j \log \alpha_j$ để đo).

---

**Bài 3 (1 điểm) — Phân tích paper:**

Đọc Abstract, Introduction, và Section 3 của bài báo "Neural Machine Translation by Jointly Learning to Align and Translate" (Bahdanau et al., 2015). Trả lời:

(a) Tác giả mô tả hạn chế của mô hình trước đó (Cho et al., 2014) như thế nào? Họ dùng từ nào để mô tả vấn đề này?

(b) Hình Figure 1 trong bài báo cho thấy điều gì? Mô tả kiến trúc được visualize.

(c) Theo Table 1 trong bài báo, với câu có độ dài $> 30$ từ, mô hình với attention cải thiện BLEU bao nhiêu so với không có attention?

---

### 14.2 Bài tập lập trình

**Bài 4 (3 điểm) — Luong Attention và So sánh:**

Dựa trên code demo Phần XI, thực hiện:

(a) **Cài đặt Luong General Attention** thay thế cho `BahdanauAttention`:

```python
class LuongGeneralAttention(nn.Module):
    def __init__(self, decoder_dim, encoder_dim):
        super().__init__()
        self.W_a = nn.Linear(encoder_dim, decoder_dim, bias=False)
        # score(s_t, h_j) = s_t^T * W_a * h_j

    def forward(self, decoder_hidden, encoder_outputs, mask=None):
        # Gợi ý: dùng bmm cho batched matrix multiplication
        ...
```

(b) **So sánh Bahdanau vs Luong** trên dataset dịch số: train cả hai, vẽ learning curve, so sánh BLEU score (hoặc token accuracy) và thời gian training mỗi epoch.

(c) **Ablation: Ảnh hưởng của Scaling trong Self-Attention.** Tính Scaled và Unscaled Dot-Product Self-Attention trên cùng một câu với $d_k = 64, 128, 256$. Vẽ đồ thị entropy của attention weights theo $d_k$ — không scaling vs. có scaling. Nhận xét về hiện tượng entropy collapse.

---

**Bài 5 (2 điểm) — Multi-Head Attention:**

Cài đặt **Multi-Head Self-Attention** (chuẩn bị cho Transformer):

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model:   chiều của input embedding
            num_heads: số attention heads (d_model phải chia hết cho num_heads)
        """
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # chiều mỗi head

        # Một ma trận W_Q, W_K, W_V cho tất cả heads (efficient)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, x):
        """(B, T, d_model) → (B, num_heads, T, d_k)"""
        B, T, _ = x.size()
        x = x.view(B, T, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (B, num_heads, T, d_k)

    def forward(self, x, mask=None):
        # 1. Tính Q, K, V và split thành multiple heads
        # 2. Tính Scaled Dot-Product Attention cho mỗi head song song
        # 3. Concat và project output
        ...
```

Test với $d_{\text{model}} = 32$, $h = 4$ heads, chuỗi 8 tokens. Visualize attention weights của từng head — các heads khác nhau có tạo ra attention patterns khác nhau không?

---

### 14.3 Câu hỏi mở mang tính nghiên cứu

**Câu hỏi 1 — Sparse Attention:**

Self-Attention có $O(T^2)$ complexity — không thể áp dụng trực tiếp cho tài liệu dài. **Longformer** (Beltagy et al., 2020) đề xuất kết hợp *local window attention* (mỗi token chỉ attend các token trong cửa sổ $w$) và *global attention* (một số token đặc biệt attend tất cả). Tìm hiểu về Longformer và trả lời: (a) Complexity giảm từ $O(T^2)$ xuống còn gì? (b) Làm thế nào để giữ được global context trong khi chỉ dùng local attention? (c) Longformer phù hợp với loại bài toán NLP nào hơn so với BERT gốc?

**Câu hỏi 2 — Cross-lingual Attention:**

Trong **mBERT** và **XLM-R** (các multilingual models), Self-Attention có thể học được cross-lingual alignment — biểu diễn của "cat" trong tiếng Anh và "mèo" trong tiếng Việt nằm gần nhau trong embedding space. Tìm hiểu: (a) Cơ chế nào trong Self-Attention cho phép học cross-lingual alignment mà không cần dữ liệu dịch song song? (b) Liệu Attention weights có phản ánh cross-lingual alignment không? Tìm các bài báo phân tích câu hỏi này.

---

## XV. TÀI LIỆU THAM KHẢO

### 15.1 Paper gốc về Attention (Đọc theo thứ tự này)

1. **Bahdanau, D., Cho, K., & Bengio, Y. (2015).** Neural machine translation by jointly learning to align and translate. *International Conference on Learning Representations (ICLR 2015)*. — **Paper gốc của Attention Mechanism trong NMT.** Section 3 là cốt lõi. Bài báo được trích dẫn hơn 30,000 lần. Đọc bắt buộc.
2. **Luong, M. T., Pham, H., & Manning, C. D. (2015).** Effective approaches to attention-based neural machine translation. *EMNLP 2015*, 1412–1421. — Đề xuất Multiplicative Attention (dot-product, general). Phân tích so sánh rõ ràng và code thân thiện hơn. Đọc cùng với Bahdanau.
3. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** Attention is all you need. *NeurIPS 2017*. — **Paper Transformer.** Section 3 (Model Architecture) và Section 3.2 (Attention) là bắt buộc đọc trước Buổi 6.
4. **Lin, Z., Feng, M., Santos, C. N., Yu, M., Xiang, B., Zhou, B., & Bengio, Y. (2017).** A structured self-attentive sentence embedding. *ICLR 2017*. — Đề xuất Self-Attention cho sentence embedding, một trong những ứng dụng sớm nhất của self-attention trong NLP.
5. **Jain, S., & Wallace, B. C. (2019).** Attention is not explanation. *NAACL 2019*, 3543–3556. — Bài báo provocative về giới hạn của attention như explanation. Phải đọc để có tư duy phê phán.
6. **Wiegreffe, S., & Pinter, Y. (2019).** Attention is not not explanation. *EMNLP 2019*, 11–20. — Phản bác lại Jain & Wallace với các thí nghiệm mới. Đọc cùng với paper trên.

### 15.2 Sách giáo khoa

1. **Jurafsky, D., & Martin, J. H. (2023).** *Speech and Language Processing* (3rd ed. draft), **Chapter 10** (Transformers and Pretrained Language Models). Section 10.2 về Attention là bắt buộc đọc. Tại [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3).
2. **Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023).** *Dive into Deep Learning* (d2l.ai). **Chapter 11** (Attention Mechanisms and Transformers) — code ví dụ đầy đủ với PyTorch và MXNet. Miễn phí tại [d2l.ai/chapter_attention-mechanisms-and-transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers).

### 15.3 Nguồn học tập chất lượng cao

1. **Stanford CS224N — Lecture 8:** "Self-Attention and Transformers." Video và slides trình bày từ Attention đến Transformer một cách rất hệ thống và trực quan. Tại [web.stanford.edu/class/cs224n](http://web.stanford.edu/class/cs224n).
2. **The Illustrated Transformer** — Jay Alammar (2018). Blog post nổi tiếng nhất về Transformer với hàng chục animation minh họa từng bước tính toán. Tại [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer).
3. **The Illustrated Attention** — Jay Alammar (2019). Cùng phong cách với trên, tập trung vào Seq2Seq Attention. Tại [jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention).
4. **Tensor2Tensor (Google Research)** — Codebase chứa implementation Transformer gốc, nhiều biến thể Attention, và các dataset chuẩn. Tại [github.com/tensorflow/tensor2tensor](https://github.com/tensorflow/tensor2tensor).
5. **Harvard NLP: The Annotated Transformer** — Rush et al., implementation Transformer được chú thích chi tiết từng dòng code. Cực kỳ hữu ích cho Buổi 6. Tại [nlp.seas.harvard.edu/2018/04/03/attention.html](http://nlp.seas.harvard.edu/2018/04/03/attention.html).

---

*Bài giảng Buổi 5 kết thúc tại đây.*
*Buổi 6: **Transformer Architecture** — "Attention Is All You Need": Positional Encoding, Multi-Head Attention, Feed-Forward Network, Residual Connections, BERT và GPT.*

---

**© Tài liệu giảng dạy học phần "Deep Learning trong NLP"**
*Vui lòng không phân phối ngoài phạm vi lớp học mà không có sự đồng ý của giảng viên.*
