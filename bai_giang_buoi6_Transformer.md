# BÀI GIẢNG BUỔI 6: TRANSFORMER

**Học phần:** Deep Learning trong NLP
**Buổi trước:** Buổi 5 — Attention Mechanism (Bahdanau, Luong, Self-Attention)
**Buổi tiếp theo:** Buổi 7 — BERT và Pretrained Language Models

---

## I. MỤC TIÊU BÀI HỌC 

### 1.1 Về kiến thức 

1. **Phân tích** được bốn hạn chế căn bản của RNN/LSTM không thể giải quyết triệt để mà không thay đổi paradigm kiến trúc — và giải thích tại sao mỗi hạn chế đó thúc đẩy một thiết kế cụ thể trong Transformer.
2. **Mô tả** đầy đủ kiến trúc Transformer (Vaswani et al., 2017) — Encoder stack và Decoder stack — bao gồm vai trò và công thức toán học của từng thành phần: Multi-Head Self-Attention, Positional Encoding, Feed-Forward Network, Add & Norm (Residual Connection + Layer Normalization), Masked Self-Attention, và Encoder-Decoder Attention.
3. **Giải thích** sâu cơ chế Multi-Head Attention: tại sao nhiều head song song tốt hơn một head duy nhất, và mỗi head học được gì về mặt ngữ nghĩa.
4. **Phân tích** Positional Encoding với công thức sin/cos, bao gồm lý do vì sao cần mã hóa vị trí, tính chất tương đối của encoding này, và các lựa chọn thay thế.
5. **So sánh** độ phức tạp tính toán của Transformer và RNN/LSTM theo các chiều: time complexity, space complexity, và sequential operations.

### 1.2 Về kỹ năng 

1. Xây dựng được một Transformer thu nhỏ (mini-Transformer) hoàn chỉnh từ scratch bằng PyTorch — bao gồm đầy đủ các module: `MultiHeadAttention`, `PositionalEncoding`, `EncoderLayer`, `DecoderLayer`, `Transformer`.
2. Sử dụng HuggingFace Transformers để fine-tune mô hình pre-trained (BERT/DistilBERT) cho bài toán text classification với pipeline đầy đủ.
3. Visualize và giải thích Attention weights từ Transformer đã train.

### 1.3 Về thái độ 

1. Nhận thức Transformer không chỉ là một kiến trúc mạnh hơn — mà là một **paradigm shift** trong Deep Learning: từ sequential processing (RNN) sang **parallel, attention-based** processing. Đây là cột mốc quan trọng nhất trong NLP kể từ Word2Vec.
2. Hiểu rằng BERT, GPT, T5, LLaMA, và toàn bộ thế giới Large Language Models hiện đại đều xây dựng trên nền tảng Transformer — do đó, hiểu Transformer là điều kiện không thể thiếu để theo kịp nghiên cứu NLP hiện đại.

---

## II. ĐỘNG LỰC RA ĐỜI CỦA TRANSFORMER

### 2.1 Nhìn lại hành trình: RNN → LSTM → Attention → Transformer

Trước khi vào Transformer, ta cần nhìn lại **chuỗi vấn đề** đã được giải quyết từng phần và phần nào vẫn còn tồn đọng:

**RNN (1986–1997):** Giải quyết được bài toán xử lý sequence với parameter sharing và hidden state. Nhưng: vanishing gradient nghiêm trọng, không thể học long-range dependencies, không song song hóa được.

**LSTM (1997):** Giải quyết được vanishing gradient qua cell state và gating. Nhưng: vẫn tuần tự (sequential), chi phí tính toán lớn gấp 4× RNN, vẫn gặp khó khăn với very long sequences (>200 tokens).

**Seq2Seq + Attention (2015):** Giải quyết được information bottleneck của Seq2Seq, cho phép decoder truy cập trực tiếp encoder states. Nhưng: LSTM backbone vẫn tuần tự, vẫn tốn thời gian training với corpus lớn.

**Câu hỏi tự nhiên năm 2017:** *Nếu Attention đã cho phép kết nối trực tiếp giữa bất kỳ cặp vị trí nào, liệu ta có cần RNN nữa không?*

Vaswani et al. (2017) trả lời: **Không.** Và "Attention Is All You Need" (NIPS 2017) ra đời.

### 2.2 Ba hạn chế không thể giải quyết của RNN/LSTM

#### Hạn chế 1 — Sequential Bottleneck (Nút thắt tuần tự)

Bản chất của RNN/LSTM đòi hỏi tính toán tuần tự: $\mathbf{h}_t$ phải được tính trước $\mathbf{h}_{t+1}$. Điều này có nghĩa:

- **Training:** Forward và backward pass không thể song song hóa theo chiều thời gian. Với chuỗi độ dài $T$, phải thực hiện $T$ bước tuần tự.
- **Thực tế:** Với corpus hàng tỷ từ, training một LSTM lớn mất hàng tuần ngay cả với nhiều GPU — vì GPU không thể song song hóa phép tính tuần tự này.
- **So sánh với Transformer:** Transformer xử lý toàn bộ $T$ tokens **song song** trong một forward pass — training nhanh hơn hàng chục lần với cùng phần cứng.

#### Hạn chế 2 — O(T) Path Length (Đường đi thông tin dài)

Khi thông tin từ vị trí $i$ cần ảnh hưởng đến vị trí $j$ (với $|i-j|$ lớn), trong RNN thông tin phải "đi qua" $|i-j|$ bước trung gian — mỗi bước là một phép biến đổi tiềm năng làm méo thông tin.

**Trong Self-Attention:** Bất kỳ cặp vị trí $(i, j)$ nào đều được kết nối **trực tiếp** qua attention weight $\alpha_{ij}$ — khoảng cách thông tin là O(1) bất kể $|i-j|$. Đây là ưu điểm lý thuyết then chốt của Transformer.

#### Hạn chế 3 — Fixed-Capacity Memory (Bộ nhớ dung lượng cố định)

Hidden state của LSTM có kích thước cố định $d_h$, bất kể câu dài hay ngắn. Toàn bộ thông tin đã đọc phải được nén vào vector này. Transformer không có bottleneck này — nó duy trì **toàn bộ** tập các hidden states cho mọi vị trí, và tại mỗi bước có thể truy cập bất kỳ vị trí nào thông qua attention.

### 2.3 Điều kiện tiên quyết về mặt kỹ thuật

Transformer có thể ra đời năm 2017 (không phải sớm hơn) nhờ hội tụ của:

- **GPU mạnh hơn:** Phép nhân ma trận song song lớn ($T \times d_k$) trở nên khả thi.
- **Self-Attention đã được hiểu rõ:** Từ Bahdanau (2015) và Lin et al. (2017).
- **Layer Normalization:** Ổn định training sâu mà không cần BatchNorm.
- **Residual Connections:** Cho phép train networks rất sâu (từ ResNet, 2015).

---

## III. TỔNG QUAN KIẾN TRÚC TRANSFORMER

### 3.1 Kiến trúc tổng thể

Transformer được thiết kế ban đầu cho **sequence-to-sequence tasks** (dịch máy), gồm hai phần chính: **Encoder** và **Decoder**, mỗi phần là một stack của $N$ layer giống hệt nhau (Vaswani et al. dùng $N = 6$).

```
┌─────────────────────────────────────────────────────────────────┐
│                      TRANSFORMER ARCHITECTURE                     │
│                                                                   │
│   INPUT SEQUENCE                    OUTPUT SEQUENCE               │
│   (Source)                          (Target, shifted right)       │
│       ↓                                     ↓                     │
│  ┌──────────┐                         ┌──────────┐               │
│  │Embedding │                         │Embedding │               │
│  └──────────┘                         └──────────┘               │
│       ↓                                     ↓                     │
│  ┌──────────┐                         ┌──────────┐               │
│  │Positional│                         │Positional│               │
│  │Encoding  │                         │Encoding  │               │
│  └──────────┘                         └──────────┘               │
│       ↓                                     ↓                     │
│  ┌──────────────────┐           ┌────────────────────┐           │
│  │   ENCODER (×N)   │           │    DECODER (×N)    │           │
│  │                  │           │                    │           │
│  │ ┌──────────────┐ │           │ ┌────────────────┐ │           │
│  │ │  Multi-Head  │ │           │ │  Masked MHA    │ │           │
│  │ │  Self-Attn   │ │           │ │  (Self-Attn)   │ │           │
│  │ └──────────────┘ │           │ └────────────────┘ │           │
│  │ ┌──────────────┐ │           │ ┌────────────────┐ │           │
│  │ │  Add & Norm  │ │           │ │   Add & Norm   │ │           │
│  │ └──────────────┘ │  ──────→  │ └────────────────┘ │           │
│  │ ┌──────────────┐ │ (encoder  │ ┌────────────────┐ │           │
│  │ │ Feed-Forward │ │  outputs) │ │  Enc-Dec Attn  │ │           │
│  │ └──────────────┘ │           │ └────────────────┘ │           │
│  │ ┌──────────────┐ │           │ ┌────────────────┐ │           │
│  │ │  Add & Norm  │ │           │ │   Add & Norm   │ │           │
│  │ └──────────────┘ │           │ └────────────────┘ │           │
│  └──────────────────┘           │ ┌────────────────┐ │           │
│                                 │ │ Feed-Forward   │ │           │
│                                 │ └────────────────┘ │           │
│                                 │ ┌────────────────┐ │           │
│                                 │ │   Add & Norm   │ │           │
│                                 │ └────────────────┘ │           │
│                                 └────────────────────┘           │
│                                          ↓                        │
│                                   ┌──────────┐                   │
│                                   │  Linear  │                   │
│                                   └──────────┘                   │
│                                          ↓                        │
│                                   ┌──────────┐                   │
│                                   │  Softmax │                   │
│                                   └──────────┘                   │
│                                          ↓                        │
│                              Output Probabilities                 │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Encoder — Nhiệm vụ và cấu trúc

**Nhiệm vụ:** Nhận chuỗi input $\mathbf{x} = (x_1, \ldots, x_T)$ và tạo ra chuỗi **contextual representations** $\mathbf{z} = (\mathbf{z}_1, \ldots, \mathbf{z}_T)$ — mỗi $\mathbf{z}_i$ là biểu diễn của token $x_i$ trong ngữ cảnh của toàn bộ chuỗi.

**Cấu trúc một Encoder Layer:**

1. **Multi-Head Self-Attention:** Mỗi token "nhìn" tất cả token khác trong cùng chuỗi.
2. **Add & Norm:** Residual connection + Layer Normalization.
3. **Feed-Forward Network (FFN):** Hai lớp linear với ReLU ở giữa — xử lý từng vị trí độc lập.
4. **Add & Norm:** Residual connection + Layer Normalization lần hai.

**Encoder stack** gồm $N = 6$ layers giống hệt nhau (cùng cấu trúc, khác tham số).

### 3.3 Decoder — Nhiệm vụ và cấu trúc

**Nhiệm vụ:** Nhận encoder outputs $\mathbf{z}$ và chuỗi đích đã sinh ra đến thời điểm hiện tại $\mathbf{y}_{<t}$, sinh ra từ tiếp theo $y_t$.

**Cấu trúc một Decoder Layer:**

1. **Masked Multi-Head Self-Attention:** Mỗi vị trí trong chuỗi đích chỉ nhìn được các vị trí trước đó (không nhìn tương lai — causal masking).
2. **Add & Norm.**
3. **Encoder-Decoder Attention (Cross-Attention):** Query từ decoder, Key và Value từ encoder — kết nối decoder với thông tin nguồn.
4. **Add & Norm.**
5. **Feed-Forward Network.**
6. **Add & Norm.**

---

## IV. SELF-ATTENTION CHI TIẾT

### 4.1 Query, Key, Value — Từ Ý tưởng đến Toán học

**Ý tưởng trừu tượng** (nhắc lại từ Buổi 5): Mỗi token trong chuỗi đóng ba vai trò đồng thời:

- **Query ($\mathbf{Q}$):** Tôi đang tìm kiếm loại thông tin nào?
- **Key ($\mathbf{K}$):** Tôi có thể cung cấp loại thông tin nào?
- **Value ($\mathbf{V}$):** Nội dung thực sự của tôi là gì?

**Từ input đến Q, K, V:** Cùng một input vector $\mathbf{x}_i \in \mathbb{R}^{d_{\text{model}}}$ được chiếu thành ba vector qua ba phép chiếu tuyến tính độc lập:

$$
\mathbf{q}_i = \mathbf{W}^Q \mathbf{x}_i, \quad \mathbf{k}_i = \mathbf{W}^K \mathbf{x}_i, \quad \mathbf{v}_i = \mathbf{W}^V \mathbf{x}_i
$$

Trong đó:

- $\mathbf{W}^Q \in \mathbb{R}^{d_k \times d_{\text{model}}}$: ma trận chiếu query
- $\mathbf{W}^K \in \mathbb{R}^{d_k \times d_{\text{model}}}$: ma trận chiếu key
- $\mathbf{W}^V \in \mathbb{R}^{d_v \times d_{\text{model}}}$: ma trận chiếu value

**Tại sao ba phép chiếu riêng biệt?** Bởi vì Q, K, V đóng các vai trò khác nhau trong tính toán:

- $\mathbf{W}^Q$ và $\mathbf{W}^K$ cùng xác định "độ tương thích" → chúng phải chiếu vào không gian chung để dot product có ý nghĩa (cùng $d_k$).
- $\mathbf{W}^V$ xác định "nội dung được trích xuất" → có thể khác chiều ($d_v$).
- Việc tách biệt cho phép mô hình học các vai trò khác nhau từ cùng một biểu diễn.

### 4.2 Scaled Dot-Product Attention — Công thức đầy đủ

**Dạng ma trận** (hiệu quả nhất để tính toán song song):

Xếp tất cả queries, keys, values thành ma trận:

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}^{Q\top} \in \mathbb{R}^{T \times d_k}
$$

$$
\mathbf{K} = \mathbf{X}\mathbf{W}^{K\top} \in \mathbb{R}^{T \times d_k}
$$

$$
\mathbf{V} = \mathbf{X}\mathbf{W}^{V\top} \in \mathbb{R}^{T \times d_v}
$$

Scaled Dot-Product Attention:

$$
\boxed{\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\right)\mathbf{V}}
$$

**Phân tích từng bước:**

**Bước 1 — Tính Attention Scores Matrix:** $\mathbf{Q}\mathbf{K}^{\top} \in \mathbb{R}^{T \times T}$

Phần tử $(i, j)$ của ma trận này: $(\mathbf{Q}\mathbf{K}^{\top})_{ij} = \mathbf{q}_i^{\top}\mathbf{k}_j$ — alignment score giữa vị trí $i$ (query) và vị trí $j$ (key).

**Bước 2 — Scaling:** Chia cho $\sqrt{d_k}$

Như đã phân tích ở Buổi 5: với $\mathbf{q}_i, \mathbf{k}_j \sim \mathcal{N}(0,1)$, $\text{Var}[\mathbf{q}_i^\top \mathbf{k}_j] = d_k$. Chia cho $\sqrt{d_k}$ chuẩn hóa phương sai về 1, tránh softmax bão hòa.

**Bước 3 — Softmax:** Trên từng hàng (axis=−1)

Hàng $i$ của ma trận sau softmax là phân phối xác suất trên $T$ vị trí — attention weights $\alpha_{i,1}, \ldots, \alpha_{i,T}$ với $\sum_j \alpha_{ij} = 1$.

**Bước 4 — Weighted sum of Values:** Nhân với $\mathbf{V}$

Output hàng $i$: $\mathbf{z}_i = \sum_j \alpha_{ij} \mathbf{v}_j$ — biểu diễn mới của vị trí $i$, là trung bình có trọng số của tất cả values, với trọng số theo attention weights.

### 4.3 Ý nghĩa hình học

**Dot product $\mathbf{q}_i^\top \mathbf{k}_j$ là similarity measure:**

$$
\mathbf{q}_i^\top \mathbf{k}_j = \|\mathbf{q}_i\| \|\mathbf{k}_j\| \cos(\theta_{ij})
$$

Cao khi: query và key cùng hướng ($\cos\theta \approx 1$) → tương thích cao → attention weight cao → vị trí $j$ đóng góp nhiều vào biểu diễn của vị trí $i$.

**Vật lý học của các ma trận $\mathbf{W}^Q, \mathbf{W}^K$:** Chúng học cách chiếu input vào không gian "Q/K" nơi các cặp vị trí "liên quan nhau" được ánh xạ đến các vectors có hướng gần nhau. Ví dụ:

- Đại từ và antecedent của nó → Q của đại từ và K của antecedent gần hướng nhau.
- Động từ và chủ ngữ của nó → Q và K gần hướng nhau.

### 4.4 Ma trận Attention và Causal Masking

**Ma trận Attention đầy đủ** $\mathbf{A} = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\right) \in \mathbb{R}^{T \times T}$

Đây là ma trận vuông với $A_{ij}$ = "bao nhiêu chú ý" vị trí $i$ dành cho vị trí $j$.

**Causal Masking (cho Decoder Self-Attention):** Để ngăn vị trí $i$ "nhìn trộm" vị trí $j > i$ (tương lai), ta áp dụng **upper triangular mask**:

$$
\text{Masked Scores}_{ij} = \begin{cases} \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} & \text{nếu } j \leq i \\ -\infty & \text{nếu } j > i \end{cases}
$$

Sau softmax, $e^{-\infty} = 0$ → attention weights tại tương lai = 0. Vị trí $i$ chỉ attend các vị trí $\leq i$.

---

## V. MULTI-HEAD ATTENTION

### 5.1 Vì sao cần nhiều Head?

**Vấn đề với một attention head duy nhất:** Tại mỗi vị trí, một softmax distribution duy nhất phải "chọn" một tập hợp thông tin để attend. Nhưng trong ngôn ngữ tự nhiên, một token thường có **nhiều loại quan hệ đồng thời** với các token khác:

Xét từ "bank" trong câu *"I went to the bank by the river to deposit money."*:

- Quan hệ **syntactic:** "bank" là object của "went to" → attend "went"
- Quan hệ **semantic-1:** "bank" (tài chính) → attend "deposit", "money"
- Quan hệ **semantic-2:** "bank" (bờ sông) → attend "river"
- Quan hệ **positional:** "bank" gần cuối câu

Một attention head đơn lẻ phải dung hòa tất cả → không tối ưu.

**Multi-Head Attention:** Dùng $h$ attention heads song song, mỗi head chuyên về một loại quan hệ:

- Head 1 → học syntactic dependencies
- Head 2 → học semantic similarity
- Head 3 → học coreference
- Head $h$ → học positional patterns
- v.v.

### 5.2 Công thức Multi-Head Attention

Mỗi head $i$ có tham số riêng $\mathbf{W}_i^Q, \mathbf{W}_i^K, \mathbf{W}_i^V$ với chiều giảm xuống $d_k = d_v = d_{\text{model}}/h$:

$$
\text{head}_i = \text{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V)
$$

Trong đó:

- $\mathbf{W}_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$: ma trận chiếu query của head $i$
- $\mathbf{W}_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$: ma trận chiếu key của head $i$
- $\mathbf{W}_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$: ma trận chiếu value của head $i$

Nối tất cả heads và chiếu lại:

$$
\boxed{\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\mathbf{W}^O}
$$

Trong đó $\mathbf{W}^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$ là ma trận chiếu output.

### 5.3 Thiết kế tham số và Lợi ích

**Kiểm tra số chiều:** Với $h = 8$ heads và $d_{\text{model}} = 512$:

- $d_k = d_v = 512 / 8 = 64$ (mỗi head)
- Output mỗi head: $T \times 64$
- Sau Concat: $T \times 512$ (8 heads × 64 dim)
- Sau nhân $\mathbf{W}^O$: $T \times 512$ ✓

**Tổng số tham số của Multi-Head Attention:**

$$
N_{\text{MHA}} = h \times (d_{\text{model}} \times d_k + d_{\text{model}} \times d_k + d_{\text{model}} \times d_v) + hd_v \times d_{\text{model}}
$$

$$
= 3 \times d_{\text{model}}^2 + d_{\text{model}}^2 = 4 d_{\text{model}}^2
$$

Với $d_{\text{model}} = 512$: $4 \times 512^2 = 1,048,576 \approx 1$M tham số chỉ riêng MHA — khá lớn nhưng cần thiết.

**Lợi ích biểu diễn:** Mỗi head hoạt động trong không gian $d_k = 64$ chiều — không gian nhỏ hơn, tập trung hơn, dễ học các pattern cụ thể hơn. Đồng thời $h = 8$ heads song song → mô hình học được $8$ loại relationship khác nhau đồng thời.

### 5.4 Efficient Implementation — Reshape Trick

Trong thực tế, không cần loop qua từng head riêng biệt. Các head được tính song song bằng cách **reshape và transpose**:

```python
# Thay vì: 8 lần nhân ma trận riêng
# Dùng một phép nhân ma trận lớn rồi reshape:
Q = X @ W_Q  # (B, T, d_model) @ (d_model, d_model) = (B, T, d_model)
Q = Q.view(B, T, h, d_k).transpose(1, 2)  # (B, h, T, d_k)
# Tương tự cho K, V
# Tính attention cho tất cả heads song song: (B, h, T, T) → (B, h, T, d_k)
```

---

## VI. POSITIONAL ENCODING

### 6.1 Vì sao Self-Attention cần Positional Encoding?

Self-Attention là **permutation equivariant** (bất biến với hoán vị): nếu hoán đổi thứ tự các tokens trong input, attention weights cũng hoán đổi tương ứng nhưng **output không thay đổi về giá trị** (chỉ thay đổi thứ tự).

**Bằng chứng:** Xét hai câu:

- "Con chó cắn người"
- "Người cắn con chó"

Hai câu có cùng tập từ, chỉ khác thứ tự. Self-Attention thuần túy sẽ tạo ra cùng tập embeddings (chỉ khác thứ tự) → mô hình không phân biệt được hai câu.

Đây là vấn đề nghiêm trọng: **thứ tự từ mang ý nghĩa ngữ pháp và ngữ nghĩa quan trọng**. Cần một cơ chế để inject thông tin vị trí vào mô hình.

**Giải pháp của Vaswani et al. (2017): Positional Encoding** — thêm một vector encoding vị trí vào embedding của mỗi token trước khi đưa vào Transformer:

$$
\text{Input}_t = \text{Embedding}(x_t) + \text{PE}(t)
$$

### 6.2 Công thức Sinusoidal Positional Encoding

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

Trong đó:

- $pos \in \{0, 1, \ldots, T-1\}$: vị trí của token trong chuỗi
- $i \in \{0, 1, \ldots, d_{\text{model}}/2 - 1\}$: chỉ số chiều
- Chiều chẵn ($2i$): dùng $\sin$; chiều lẻ ($2i+1$): dùng $\cos$
- Tần số: $\omega_i = \frac{1}{10000^{2i/d_{\text{model}}}}$ giảm dần theo $i$

### 6.3 Phân tích ý nghĩa trực giác

**Tại sao sin/cos?** Vaswani et al. chọn hàm sin/cos vì những tính chất đặc biệt:

**Tính chất 1 — Giá trị bounded:** $\sin, \cos \in [-1, 1]$ — đảm bảo PE không làm "áp đảo" token embedding.

**Tính chất 2 — Unique encoding:** Mỗi vị trí $pos$ có một vector PE duy nhất — mô hình có thể phân biệt bất kỳ hai vị trí nào.

**Tính chất 3 — Relative positions qua công thức lượng giác:**

$$
\sin(pos + k) = \sin(pos)\cos(k) + \cos(pos)\sin(k)
$$

$$
\cos(pos + k) = \cos(pos)\cos(k) - \sin(pos)\sin(k)
$$

$PE(pos + k)$ có thể được biểu diễn như tổ hợp tuyến tính của $PE(pos)$ với hệ số $\cos(k)$ và $\sin(k)$ — **không phụ thuộc vào $pos$**, chỉ phụ thuộc vào khoảng cách tương đối $k$. Điều này cho phép mô hình học về **relative positions** từ absolute positional encodings.

**Tính chất 4 — Multi-scale:** Chiều nhỏ ($i$ nhỏ) → tần số cao → phân biệt tốt các vị trí gần nhau. Chiều lớn ($i$ lớn) → tần số thấp → phân biệt tốt các vị trí xa nhau. Giống như đồng hồ: kim giây cho vị trí trong phút, kim phút cho vị trí trong giờ.

**Ví dụ minh họa với $d_{\text{model}} = 4$:**

Với $pos = 0$: $PE(0) = [\sin(0), \cos(0), \sin(0), \cos(0)] = [0, 1, 0, 1]$

Với $pos = 1$: $PE(1) = [\sin(1), \cos(1), \sin(0.0001), \cos(0.0001)] \approx [0.841, 0.540, 0.0001, 1.0]$

Với $pos = 100$: $PE(100)$ sẽ rất khác $PE(1)$ ở các chiều đầu (tần số cao), nhưng gần giống ở các chiều cuối (tần số thấp, chưa "quay" nhiều).

### 6.4 Các lựa chọn thay thế Positional Encoding

**Learned Positional Embedding (BERT, GPT):** Thay vì sin/cos cố định, học một embedding vector cho mỗi vị trí như một tham số bình thường. Ưu điểm: linh hoạt hơn, có thể học patterns phức tạp hơn. Nhược điểm: không generalize sang sequence dài hơn training data.

**Relative Positional Encoding (Transformer-XL, T5):** Mã hóa khoảng cách **tương đối** giữa các cặp vị trí thay vì vị trí tuyệt đối — tổng quát hóa tốt hơn với sequence dài.

**Rotary Positional Embedding (RoPE, dùng trong LLaMA):** Dùng phép quay ma trận để encoding vị trí vào Q và K — cho phép generalize tốt ra ngoài training length.

---

## VII. KIẾN TRÚC ENCODER LAYER

### 7.1 Tổng quan cấu trúc

Một Encoder Layer nhận input $\mathbf{X} \in \mathbb{R}^{T \times d_{\text{model}}}$ và tạo ra output cùng shape. Gồm hai sub-layer chính, mỗi sub-layer được bọc bởi **Add & Norm**:

$$
\text{Sub-layer 1:} \quad \mathbf{X}' = \text{LayerNorm}(\mathbf{X} + \text{MultiHeadAttention}(\mathbf{X}))
$$

$$
\text{Sub-layer 2:} \quad \mathbf{X}'' = \text{LayerNorm}(\mathbf{X}' + \text{FFN}(\mathbf{X}'))
$$

### 7.2 Add & Norm — Residual Connection + Layer Normalization

**Residual Connection (He et al., 2016):** Cộng input trực tiếp vào output của sub-layer:

$$
\mathbf{y} = \mathbf{x} + f(\mathbf{x})
$$

**Lợi ích của Residual Connection:**

1. **Gradient highway:** Gradient có thể chảy thẳng qua phép cộng mà không bị biến đổi → giải quyết vanishing gradient khi train rất sâu.
2. **Khởi tạo thuận lợi:** Khi khởi tạo, $f(\mathbf{x}) \approx 0$ → $\mathbf{y} \approx \mathbf{x}$ → identity mapping ban đầu → stable training.
3. **Ensemble effect:** Residual network có thể được hiểu như ensemble của nhiều networks ngắn hơn.

**Layer Normalization (Ba et al., 2016):**

$$
\text{LayerNorm}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sigma + \epsilon} \cdot \boldsymbol{\gamma} + \boldsymbol{\beta}
$$

Trong đó $\mu$ và $\sigma$ được tính trên **chiều feature** (thay vì batch như BatchNorm), $\boldsymbol{\gamma}$ và $\boldsymbol{\beta}$ là tham số learnable.

**Tại sao LayerNorm thay vì BatchNorm cho Transformer?**

- LayerNorm tính normalization trên từng sample độc lập → không phụ thuộc batch size → phù hợp với sequence của nhiều độ dài khác nhau.
- BatchNorm không hoạt động tốt với variable-length sequences và batch size nhỏ.

**Pre-norm vs Post-norm:** Vaswani et al. (2017) dùng **Post-norm** (LayerNorm sau residual: `LayerNorm(x + sublayer(x))`). Tuy nhiên, nhiều nghiên cứu sau (GPT-3, LLaMA) chuyển sang **Pre-norm** (LayerNorm trước sublayer: `x + sublayer(LayerNorm(x))`) vì training ổn định hơn với models rất sâu.

### 7.3 Feed-Forward Network (FFN)

Mỗi vị trí trong chuỗi được xử lý qua cùng một FFN (nhưng **độc lập** với nhau — point-wise):

$$
\text{FFN}(\mathbf{x}) = \max(0, \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2
$$

Trong đó:

- $\mathbf{W}_1 \in \mathbb{R}^{d_{\text{model}} \times d_{ff}}$: chiều mở rộng (thường $d_{ff} = 4 \times d_{\text{model}} = 2048$)
- $\mathbf{W}_2 \in \mathbb{R}^{d_{ff} \times d_{\text{model}}}$: chiều nén về lại
- $\max(0, \cdot)$: ReLU activation

**Phân tách vai trò:**

- **Multi-Head Attention** học các **interaction giữa các tokens** (cross-position information mixing)
- **FFN** học các **biến đổi phi tuyến tại từng vị trí** (per-position nonlinear transformation)

**Số tham số của FFN:** $d_{\text{model}} \times d_{ff} + d_{ff} \times d_{\text{model}} = 2 \times d_{\text{model}} \times d_{ff}$

Với $d_{\text{model}} = 512, d_{ff} = 2048$: $2 \times 512 \times 2048 = 2,097,152 \approx 2$M tham số — gần gấp đôi MHA. Phần lớn tham số của Transformer nằm ở FFN.

**Tại sao $d_{ff} = 4 \times d_{\text{model}}$?** Đây là hyperparameter heuristic. Mở rộng lên $4\times$ trước khi nén xuống tạo "bottleneck architecture" hiệu quả — similar với Inception modules trong computer vision. Gần đây nhiều mô hình dùng **SwiGLU activation** thay ReLU cho FFN (LLaMA, PaLM).

---

## VIII. KIẾN TRÚC DECODER LAYER

### 8.1 Tổng quan cấu trúc

Decoder Layer phức tạp hơn Encoder, gồm **ba sub-layer**:

$$
\mathbf{Y}' = \text{LayerNorm}(\mathbf{Y} + \text{MaskedMHA}(\mathbf{Y}))
$$

$$
\mathbf{Y}'' = \text{LayerNorm}(\mathbf{Y}' + \text{CrossAttn}(\mathbf{Y}', \mathbf{Z}))
$$

$$
\mathbf{Y}''' = \text{LayerNorm}(\mathbf{Y}'' + \text{FFN}(\mathbf{Y}''))
$$

Trong đó $\mathbf{Y}$ là decoder input (target sequence), $\mathbf{Z}$ là encoder output.

### 8.2 Masked Multi-Head Self-Attention

Giống hệt Encoder Self-Attention, nhưng áp dụng **causal mask** (upper triangular masking):

$$
\text{MaskedAttn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

Trong đó mask matrix:

$$
\mathbf{M}_{ij} = \begin{cases} 0 & \text{nếu } j \leq i \\ -\infty & \text{nếu } j > i \end{cases}
$$

**Lý do cần causal masking:** Trong quá trình training với teacher forcing, toàn bộ target sequence được đưa vào cùng một lúc (song song). Nếu không mask, vị trí $i$ có thể "nhìn" vị trí $j > i$ → mô hình sẽ "gian lận" (cheat) bằng cách copy trực tiếp từ tương lai → không học được gì.

Trong inference, decoder không có vấn đề này vì sinh từng từ một (autoregressive) — tại bước $t$, chỉ có $y_1, \ldots, y_{t-1}$ được cung cấp.

### 8.3 Encoder-Decoder Attention (Cross-Attention)

Đây là kết nối giữa Encoder và Decoder:

$$
\text{CrossAttn}(\mathbf{Q}_{\text{dec}}, \mathbf{K}_{\text{enc}}, \mathbf{V}_{\text{enc}}) = \text{softmax}\left(\frac{\mathbf{Q}_{\text{dec}}\mathbf{K}_{\text{enc}}^{\top}}{\sqrt{d_k}}\right)\mathbf{V}_{\text{enc}}
$$

**Điểm then chốt:**

- **Query ($\mathbf{Q}$)**: từ **Decoder** output của sub-layer trước — "Decoder đang tìm kiếm gì?"
- **Key ($\mathbf{K}$) và Value ($\mathbf{V}$)**: từ **Encoder** output $\mathbf{Z}$ — "Encoder cung cấp gì?"

**Đây chính là cơ chế Attention của Bahdanau (2015) được generalize:** Decoder "nhìn vào" toàn bộ encoder outputs và chọn lọc thông tin liên quan, nhưng giờ đây được tính toán song song và với Multi-Head.

**Tính toán $\mathbf{K}_{\text{enc}}$ và $\mathbf{V}_{\text{enc}}$:** Vì encoder outputs $\mathbf{Z}$ không thay đổi trong suốt quá trình decoding, $\mathbf{K}_{\text{enc}} = \mathbf{Z}\mathbf{W}^K$ và $\mathbf{V}_{\text{enc}} = \mathbf{Z}\mathbf{W}^V$ chỉ cần tính **một lần** trước khi decode — tiết kiệm đáng kể tính toán.

### 8.4 Masking trong Training vs Inference

| Giai đoạn         | Encoder        | Decoder Self-Attn                        | Decoder Cross-Attn                |
| ------------------- | -------------- | ---------------------------------------- | --------------------------------- |
| **Training**  | No mask (full) | Causal mask (upper triangle)             | No mask (nhìn toàn bộ encoder) |
| **Inference** | No mask        | No cần mask (chỉ có tokens đã sinh) | No mask                           |

---

## IX. SO SÁNH TRANSFORMER VỚI RNN/LSTM

| Tiêu chí                                    | Vanilla RNN                          | LSTM                                          | Transformer                                               |
| --------------------------------------------- | ------------------------------------ | --------------------------------------------- | --------------------------------------------------------- |
| **Xử lý sequence**                    | Tuần tự (sequential)               | Tuần tự (sequential)                        | Song song hoàn toàn (parallel)                          |
| **Long-range dependency**               | ❌ Vanishing gradient                | ⚠️ Cải thiện nhưng vẫn giới hạn       | ✅ O(1) path length giữa mọi cặp vị trí              |
| **Thông tin giữa vị trí $(i,j)$** | O(                                   | i-j                                           | ) bước                                                  |
| **Sequential operations**               | O(T) — không tránh được        | O(T) — không tránh được                 | O(1) — hoàn toàn song song                             |
| **Time complexity/layer**               | O(T·d²)                            | O(T·d²)                                     | O(T²·d)                                                 |
| **Space complexity**                    | O(d)                                 | O(d)                                          | O(T²) — attention matrix                                |
| **Số tham số**                        | d(d+d_e+1)                           | 4d(d+d_e+1)                                   | 4d²_model + 2·d_model·d_ff                             |
| **Tốc độ training**                  | Chậm (tuần tự)                    | Chậm nhất (4× RNN)                         | Nhanh nhất (GPU-friendly)                                |
| **Tốc độ inference (câu ngắn)**    | Nhanh                                | Nhanh                                         | Chậm hơn (T² attention)                                |
| **Tốc độ inference (câu dài)**     | Tuyến tính theo T                  | Tuyến tính theo T                           | Quadratic theo T (bottleneck)                             |
| **Positional information**              | Tự nhiên (thứ tự xử lý)        | Tự nhiên                                    | Phải thêm Positional Encoding                           |
| **Interpretability**                    | Khó (hidden state)                  | Khó (hidden state + cell)                    | Trung bình (attention weights visualizable)              |
| **Scalability**                         | Kém (tuần tự)                     | Kém (tuần tự)                              | Xuất sắc (GPT-3: 175B params)                           |
| **Hiệu năng NLP hiện đại**         | Baseline                             | Tốt (pre-Transformer)                        | SOTA cho hầu hết tasks                                  |
| **Phù hợp với**                      | Bài toán đơn giản, chuỗi ngắn | Tasks cần nhớ dài hạn, resource hạn chế | Hầu hết NLP tasks, đặc biệt khi có nhiều dữ liệu |
| **Ví dụ mô hình**                   | Elman RNN (1990)                     | BiLSTM-CRF (2016)                             | BERT, GPT, T5, LLaMA                                      |

---

## X. PHÂN TÍCH ĐỘ PHỨC TẠP TÍNH TOÁN

### 10.1 Time Complexity

**Per attention layer:**

$$
\text{Time}_{\text{Transformer}} = O(T^2 \cdot d)
$$

Phép nhân $\mathbf{Q}\mathbf{K}^{\top}$: $T \times d_k$ nhân $d_k \times T$ = $O(T^2 \cdot d_k)$. Với $h$ heads và $d_k = d/h$: $O(h \cdot T^2 \cdot d/h) = O(T^2 \cdot d)$.

**Per RNN/LSTM layer:**

$$
\text{Time}_{\text{RNN}} = O(T \cdot d^2)
$$

$T$ bước, mỗi bước nhân ma trận $d \times d$. Không thể song song hóa theo $T$.

**So sánh:** Transformer có $T^2$ (quadratic in sequence length) so với RNN có $T$ (linear). Với $T < d$ (câu ngắn hơn chiều embedding): Transformer nhanh hơn. Với $T > d$ (câu rất dài): RNN có thể nhanh hơn về tổng số phép tính, nhưng Transformer vẫn nhanh hơn về **wall clock time** do song song hóa GPU.

**Breakeven point:** $T^2 \cdot d < T \cdot d^2 \Leftrightarrow T < d$. Với $d = 512$: Transformer có ít phép tính hơn khi $T < 512$. Hầu hết NLP tasks có $T < 512$ → Transformer hiệu quả hơn.

### 10.2 Sequential Operations

| Model                           | Sequential Operations | Ý nghĩa thực tế                              |
| ------------------------------- | --------------------- | ------------------------------------------------ |
| RNN/LSTM                        | O(T)                  | Phải đợi T bước mới xong một forward pass |
| Transformer Encoder             | **O(1)**        | Toàn bộ T tokens xử lý song song             |
| Transformer Decoder (inference) | **O(T)**        | Sinh từng token một (autoregressive)           |

Đây là ưu điểm then chốt: **O(1) sequential operations cho Encoder** → tất cả GPU cores được tận dụng → training nhanh hơn nhiều lần.

### 10.3 Memory Consumption

**Attention Matrix:** $\mathbf{A} \in \mathbb{R}^{T \times T}$ cần $O(T^2)$ memory. Đây là **bottleneck** của Transformer với chuỗi dài.

Ví dụ:

- $T = 512$: $512 \times 512 = 262{,}144$ floats × 4 bytes = 1MB (ok)
- $T = 4096$ (document-level): $4096^2 \approx 16.8$M floats = 67MB/head × 12 heads = 804MB **chỉ cho attention matrices** — rất tốn kém.
- $T = 16384$ (long document): ~13GB chỉ cho attention → không khả thi với GPU thông thường.

**Đây là lý do** có nhiều nghiên cứu về **Efficient Attention**: Longformer ($O(T)$), Linformer ($O(T \log T)$), Flash Attention (IO-aware optimization), v.v.

### 10.4 Flash Attention — Giải pháp thực tế

**Flash Attention** (Dao et al., 2022) không giảm FLOPS nhưng tái cấu trúc tính toán để tối ưu **IO-bound bottleneck** giữa HBM (High Bandwidth Memory) và SRAM của GPU:

- Tính attention theo từng **tile** nhỏ vừa vào SRAM → giảm số lần đọc/ghi HBM đắt tiền.
- Không materialze toàn bộ attention matrix vào HBM → giảm memory $O(T^2)$ xuống $O(T)$.
- Kết quả: **2-4× nhanh hơn** attention chuẩn với cùng kết quả toán học chính xác.

Flash Attention (và Flash Attention 2) hiện là standard trong training LLM (GPT-4, LLaMA-2, Mistral, v.v.).

---

## XI. ỨNG DỤNG TRANSFORMER TRONG NLP

### 11.1 Machine Translation — Ứng dụng gốc

Transformer được thiết kế cho MT và đạt SOTA ngay trong paper đầu tiên: **BLEU 28.4** trên WMT 2014 En-De, vượt ensemble các mô hình trước đó.

**Đặc điểm của Transformer cho MT:**

- Encoder xử lý câu nguồn toàn bộ song song
- Decoder sinh câu đích từng từ một (autoregressive)
- Cross-attention cho phép decoder attend linh hoạt đến mọi phần câu nguồn
- Hiệu quả đặc biệt với câu dài (không bị information bottleneck)

**Hệ thống thực tế:** Google Translate chuyển hoàn toàn sang Transformer năm 2017 và tiếp tục nâng cấp với Transformer lớn hơn.

### 11.2 Text Classification

**Phương pháp 1 — Dùng [CLS] token (BERT-style):** Thêm một token đặc biệt `[CLS]` ở đầu chuỗi. Sau Encoder, biểu diễn của `[CLS]` chứa thông tin của toàn bộ câu → đưa qua linear classifier.

**Phương pháp 2 — Pooling:** Lấy mean pooling hoặc max pooling trên tất cả encoder outputs → feature vector → classifier.

**Ứng dụng:** Sentiment analysis, spam detection, news categorization, intent classification trong chatbot.

### 11.3 Question Answering (QA)

**Extractive QA (SQuAD-style):** Cho cặp (question, context passage), tìm span trong passage trả lời câu hỏi.

Với BERT-style encoder: encode `[CLS] Question [SEP] Context [SEP]` → tại mỗi vị trí trong context, dự đoán xác suất là **start** hoặc **end** của answer span.

**Generative QA:** Dùng Encoder-Decoder Transformer (T5, BART) — sinh câu trả lời token by token, không nhất thiết phải là span trong context.

### 11.4 Text Summarization

**Extractive:** Chọn các câu quan trọng từ văn bản gốc.
**Abstractive (sinh mới):** Encoder-Decoder Transformer (BART, T5, Pegasus) sinh tóm tắt mới, không bị giới hạn bởi các câu có sẵn.

**Pegasus** (Zhang et al., 2020) — một Transformer được pre-train đặc biệt cho summarization: mask toàn bộ câu quan trọng (thay vì mask từ như BERT) và học cách generate lại → pre-training task gần với downstream summarization task nhất.

### 11.5 Language Modeling và Text Generation

**GPT (Decoder-only Transformer):** Chỉ dùng Decoder stack (với Masked Self-Attention) để model ngôn ngữ autoregressive: $P(x_t \mid x_1, \ldots, x_{t-1})$.

Từ GPT-1 (117M params) → GPT-2 (1.5B) → GPT-3 (175B) → GPT-4 (unknown, estimated >1T) — tất cả đều là Decoder-only Transformer, chỉ khác nhau về scale.

---

## XII. VAI TRÒ CỦA TRANSFORMER TRONG SỰ RA ĐỜI CỦA BERT VÀ GPT

### 12.1 Từ Supervised Transformer đến Pre-trained Transformer

Transformer gốc (2017) vẫn là **task-specific** model — được train từ đầu cho từng task. Bước đột phá tiếp theo là **pre-training**: train một Transformer lớn trên corpus khổng lồ với self-supervised objective, sau đó fine-tune cho downstream tasks.

### 12.2 BERT — Encoder-only, Bidirectional

**BERT (Devlin et al., 2018):** Bidirectional Encoder Representations from Transformers.

**Kiến trúc:** Chỉ dùng **Encoder stack** của Transformer (không có Decoder). Vì không cần sinh văn bản autoregressive, không cần causal masking → encoder có thể attend **hai chiều** (bidirectional) tự do.

**Pre-training objectives:**

1. **Masked Language Model (MLM):** Ngẫu nhiên mask 15% tokens → dự đoán token bị mask từ context hai chiều.
2. **Next Sentence Prediction (NSP):** Phân loại xem hai câu có liên tiếp nhau không.

**Fine-tuning:** Thêm một classification head nhỏ lên BERT, fine-tune toàn bộ với labeled data → SOTA trên 11 NLP tasks.

**Cầu nối từ Transformer:** BERT = Encoder của Transformer + Pre-training + Bidirectionality. Toàn bộ cơ chế Self-Attention, Multi-Head, FFN, Positional Encoding, Add & Norm từ Transformer được giữ nguyên.

### 12.3 GPT — Decoder-only, Unidirectional, Generative

**GPT (Radford et al., 2018):** Generative Pre-trained Transformer.

**Kiến trúc:** Chỉ dùng **Decoder stack** với Masked Self-Attention (causal). Không có Encoder → không có Cross-Attention.

**Pre-training:** Causal Language Modeling (CLM) — dự đoán token tiếp theo: $P(x_t \mid x_1, \ldots, x_{t-1})$.

**Lý do chọn unidirectional:** Phù hợp với **text generation** (sinh văn bản từ trái sang phải). BERT phù hợp hơn cho **understanding** (classify, extract), GPT phù hợn hơn cho **generation** (MT, summarization, dialogue).

**GPT-3 và In-Context Learning:** GPT-3 (2020) với 175B parameters thể hiện **emergent capability**: có thể thực hiện nhiều tasks chỉ với vài ví dụ trong prompt (few-shot learning), không cần fine-tune — một đột phá không ai dự đoán trước.

### 12.4 T5 — Encoder-Decoder, Text-to-Text

**T5 (Raffel et al., 2020):** Text-to-Text Transfer Transformer.

**Triết lý:** Chuyển tất cả NLP tasks thành text-to-text format:

- Translation: "translate English to French: Hello" → "Bonjour"
- Summarization: "summarize: [article]" → "[summary]"
- Classification: "sentiment: This is great" → "positive"

**Kiến trúc:** Full Encoder-Decoder Transformer (giống bản gốc Vaswani et al., 2017). Cho thấy rằng kiến trúc gốc vẫn cực kỳ mạnh khi được scale đúng cách.

### 12.5 Cây phả hệ Transformer

```
Transformer (Vaswani et al., 2017)
        │
        ├─── Encoder-only → BERT (2018) → RoBERTa → ALBERT → DeBERTa → ...
        │
        ├─── Decoder-only → GPT (2018) → GPT-2 → GPT-3 → ChatGPT → GPT-4
        │                              → LLaMA → Mistral → Gemma → ...
        │
        └─── Encoder-Decoder → T5 → BART → mT5 → ...
                                        → PEGASUS (Summarization)
```

> **Kết luận Phần XII:** Mọi mô hình NLP tiên tiến từ 2018 đến nay đều là một **biến thể của Transformer**. Hiểu kiến trúc Transformer (đặc biệt Self-Attention, Multi-Head, Positional Encoding, Residual + LayerNorm) là chìa khóa để hiểu toàn bộ thế giới LLM hiện đại. **Buổi 7** sẽ đi sâu vào BERT và GPT — hai dòng mô hình quan trọng nhất.

---

## XIII. THỰC HÀNH TRÊN LỚP

> **Môi trường:** Google Colab (GPU/TPU) hoặc máy có CUDA.
> **Phần A:** Cài đặt mini-Transformer từ scratch (~90 phút)
> **Phần B:** Fine-tune BERT với HuggingFace (~60 phút)

### Phần A: Cài đặt Mini-Transformer từ scratch

```python
# ============================================================
# BUỔI 6 — THỰC HÀNH PHẦN A: MINI-TRANSFORMER TỪ SCRATCH
# Mục tiêu: Hiểu từng module bằng cách tự cài đặt
# Bài toán: Language Modeling trên corpus nhỏ
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import math
import time

SEED = 42
torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
```

```python
# ============================================================
# MODULE 1: SCALED DOT-PRODUCT ATTENTION
# ============================================================

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

    Đây là building block cơ bản nhất của Transformer.
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None):
        """
        Args:
            Q: (batch, heads, seq_q, d_k)   — Query matrix
            K: (batch, heads, seq_k, d_k)   — Key matrix
            V: (batch, heads, seq_v, d_v)   — Value matrix (seq_v == seq_k)
            mask: (batch, 1, seq_q, seq_k)  — Optional mask, True = masked out

        Returns:
            output:  (batch, heads, seq_q, d_v)
            weights: (batch, heads, seq_q, seq_k)
        """
        d_k = Q.size(-1)  # chiều của key/query

        # ---- Bước 1: Tính alignment scores QK^T / sqrt(d_k) ----
        # Q:    (B, H, T_q, d_k)
        # K^T:  (B, H, d_k, T_k)
        # scores: (B, H, T_q, T_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # ---- Bước 2: Áp dụng mask (nếu có) ----
        # mask = True tại các vị trí cần che (PAD hoặc future tokens)
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))

        # ---- Bước 3: Softmax để có attention weights ----
        # Softmax trên chiều cuối (seq_k) → phân phối xác suất trên keys
        weights = F.softmax(scores, dim=-1)

        # Xử lý trường hợp tất cả -inf (NaN sau softmax)
        # Thay NaN bằng 0 để tránh lỗi
        weights = torch.nan_to_num(weights, nan=0.0)

        weights = self.dropout(weights)

        # ---- Bước 4: Weighted sum of values ----
        # weights: (B, H, T_q, T_k)
        # V:       (B, H, T_k, d_v)
        # output:  (B, H, T_q, d_v)
        output = torch.matmul(weights, V)

        return output, weights


# Test Scaled Dot-Product Attention
print("Test ScaledDotProductAttention:")
sdpa = ScaledDotProductAttention(dropout=0.0)
B, H, T, d_k = 2, 4, 5, 8
Q = torch.randn(B, H, T, d_k)
K = torch.randn(B, H, T, d_k)
V = torch.randn(B, H, T, d_k)
out, w = sdpa(Q, K, V)
print(f"  Q, K, V shape: {Q.shape}")
print(f"  Output shape:  {out.shape}")   # (2, 4, 5, 8)
print(f"  Weights shape: {w.shape}")     # (2, 4, 5, 5)
print(f"  Weights sum (should be ≈1): {w[0,0].sum(dim=-1)}")
```

```python
# ============================================================
# MODULE 2: MULTI-HEAD ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention:
    MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W^O
    head_i = Attention(Q W^Q_i, K W^K_i, V W^V_i)

    Sử dụng reshape trick để tính tất cả heads song song.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) phải chia hết cho num_heads ({num_heads})"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads   # chiều mỗi head

        # Một ma trận lớn thay vì num_heads ma trận nhỏ (hiệu quả hơn)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout   = nn.Dropout(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, T, d_model) → (B, num_heads, T, d_k)

        Reshape để tính tất cả heads song song thay vì dùng loop.
        """
        B, T, _ = x.size()
        # Reshape: (B, T, d_model) → (B, T, num_heads, d_k)
        x = x.view(B, T, self.num_heads, self.d_k)
        # Transpose: (B, T, num_heads, d_k) → (B, num_heads, T, d_k)
        return x.transpose(1, 2)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, num_heads, T, d_k) → (B, T, d_model)

        Ngược lại với split_heads: ghép tất cả heads lại.
        """
        B, _, T, _ = x.size()
        # Transpose lại: (B, num_heads, T, d_k) → (B, T, num_heads, d_k)
        x = x.transpose(1, 2).contiguous()
        # Reshape: (B, T, num_heads, d_k) → (B, T, d_model)
        return x.view(B, T, self.d_model)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query:  (B, T_q, d_model)
            key:    (B, T_k, d_model)
            value:  (B, T_v, d_model)  # T_v == T_k
            mask:   (B, 1, T_q, T_k) hoặc None

        Returns:
            output:        (B, T_q, d_model)
            attn_weights:  (B, num_heads, T_q, T_k)
        """
        # ---- Chiếu và chia heads ----
        # Mỗi phép: (B, T, d_model) → Linear → (B, T, d_model) → split → (B, H, T, d_k)
        Q = self.split_heads(self.W_Q(query))   # (B, H, T_q, d_k)
        K = self.split_heads(self.W_K(key))     # (B, H, T_k, d_k)
        V = self.split_heads(self.W_V(value))   # (B, H, T_v, d_k)

        # ---- Scaled Dot-Product Attention (tất cả heads song song) ----
        attn_output, attn_weights = self.attention(Q, K, V, mask)
        # attn_output: (B, H, T_q, d_k)

        # ---- Ghép heads lại và chiếu output ----
        combined = self.combine_heads(attn_output)  # (B, T_q, d_model)
        output   = self.W_O(combined)               # (B, T_q, d_model)

        return output, attn_weights


# Test Multi-Head Attention
print("\nTest MultiHeadAttention:")
mha = MultiHeadAttention(d_model=64, num_heads=4, dropout=0.0)
B, T, d = 2, 10, 64
X = torch.randn(B, T, d)
out, w = mha(X, X, X)  # Self-attention: Q=K=V=X
print(f"  Input shape:   {X.shape}")
print(f"  Output shape:  {out.shape}")   # (2, 10, 64)
print(f"  Weights shape: {w.shape}")     # (2, 4, 10, 10)
total_params = sum(p.numel() for p in mha.parameters())
print(f"  Số tham số: {total_params:,} (≈ 4 × d² = {4*64**2:,})")
```

```python
# ============================================================
# MODULE 3: POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding:
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Được precompute một lần, không có tham số học được.
    """
    def __init__(self, d_model: int, max_len: int = 5000,
                 dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # ---- Precompute positional encoding table ----
        # PE: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # position: (max_len, 1) — các vị trí 0, 1, ..., max_len-1
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term: (d_model/2,) — các tần số 1/10000^(2i/d_model)
        # Dùng exp(log) để tính ổn định hơn: 10000^(2i/d_model) = exp(2i * log(10000) / d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Chiều chẵn: sin
        pe[:, 0::2] = torch.sin(position * div_term)
        # Chiều lẻ: cos
        pe[:, 1::2] = torch.cos(position * div_term)

        # Thêm batch dimension: (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # register_buffer: không phải parameter nhưng là part của module state
        # → sẽ được move cùng với model.to(device), saved trong state_dict
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            x + PE: (B, T, d_model)
        """
        # Cộng PE vào embedding (chỉ lấy T vị trí đầu)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# Visualize Positional Encoding
import matplotlib.pyplot as plt

pe_module = PositionalEncoding(d_model=64, max_len=100, dropout=0.0)
pe_values = pe_module.pe[0].numpy()  # (100, 64)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Heatmap của PE
im = axes[0].imshow(pe_values, aspect='auto', cmap='RdBu_r',
                     vmin=-1, vmax=1)
plt.colorbar(im, ax=axes[0])
axes[0].set_xlabel('Dimension', fontsize=11)
axes[0].set_ylabel('Position', fontsize=11)
axes[0].set_title('Sinusoidal Positional Encoding\n(50 positions × 64 dims)',
                   fontsize=12, fontweight='bold')

# Plot PE tại các chiều khác nhau
positions = np.arange(100)
for dim, color, label in [(0, 'blue', 'dim 0 (sin, high freq)'),
                            (2, 'red',  'dim 2 (sin, med freq)'),
                            (10,'green','dim 10 (sin, low freq)'),
                            (1, 'cyan', 'dim 1 (cos, high freq)')]:
    axes[1].plot(positions, pe_values[:, dim], color=color,
                 label=label, linewidth=1.5)
axes[1].set_xlabel('Position', fontsize=11)
axes[1].set_ylabel('Encoding Value', fontsize=11)
axes[1].set_title('PE values at different dimensions\n(High freq ↔ Low freq)',
                   fontsize=12, fontweight='bold')
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('positional_encoding.png', dpi=150, bbox_inches='tight')
plt.show()
print("Positional Encoding visualization saved.")
```

```python
# ============================================================
# MODULE 4: FEEDFORWARD NETWORK
# ============================================================

class FeedForwardNetwork(nn.Module):
    """
    Point-wise Feed-Forward Network:
    FFN(x) = max(0, xW1 + b1)W2 + b2

    Áp dụng CÙNG một FFN tại mỗi vị trí (point-wise/position-wise).
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # Thường d_ff = 4 * d_model (mở rộng rồi nén)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout  = nn.Dropout(dropout)
        self.relu     = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, d_model) → FFN → (B, T, d_model)
        Mỗi vị trí được xử lý độc lập với cùng bộ tham số.
        """
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


# ============================================================
# MODULE 5: ENCODER LAYER
# ============================================================

class EncoderLayer(nn.Module):
    """
    Một Encoder Layer = MHA + AddNorm + FFN + AddNorm

    Sub-layer 1: x' = LayerNorm(x + MHA(x, x, x))
    Sub-layer 2: x''= LayerNorm(x' + FFN(x'))
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn       = FeedForwardNetwork(d_model, d_ff, dropout)

        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                src_mask: torch.Tensor = None):
        """
        Args:
            x:        (B, T, d_model)
            src_mask: (B, 1, 1, T) — mask cho PAD tokens

        Returns:
            out: (B, T, d_model)
        """
        # ---- Sub-layer 1: Multi-Head Self-Attention + Add & Norm ----
        # Post-norm: LayerNorm(x + sublayer(x))
        attn_out, _ = self.self_attn(x, x, x, src_mask)  # Self-attention: Q=K=V=x
        x = self.norm1(x + self.dropout(attn_out))       # Residual + LayerNorm

        # ---- Sub-layer 2: FFN + Add & Norm ----
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))        # Residual + LayerNorm

        return x


# ============================================================
# MODULE 6: DECODER LAYER
# ============================================================

class DecoderLayer(nn.Module):
    """
    Một Decoder Layer = MaskedMHA + AddNorm + CrossMHA + AddNorm + FFN + AddNorm

    Sub-layer 1: y'  = LayerNorm(y + MaskedMHA(y, y, y))
    Sub-layer 2: y'' = LayerNorm(y' + CrossAttn(y', enc_out, enc_out))
    Sub-layer 3: y'''= LayerNorm(y'' + FFN(y''))
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 dropout: float = 0.1):
        super().__init__()
        # Masked Self-Attention (Decoder)
        self.masked_self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # Cross-Attention (Encoder-Decoder)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        # Feed-Forward Network
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)

        # Layer Normalization (3 sub-layers)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, y, enc_output, tgt_mask=None, src_mask=None):
        """
        Args:
            y:          (B, T_tgt, d_model)  — target sequence
            enc_output: (B, T_src, d_model)  — encoder output
            tgt_mask:   (B, 1, T_tgt, T_tgt) — causal mask
            src_mask:   (B, 1, 1, T_src)     — source PAD mask

        Returns:
            out: (B, T_tgt, d_model)
        """
        # ---- Sub-layer 1: Masked Self-Attention ----
        # Q=K=V = y; tgt_mask ngăn vị trí nhìn về tương lai
        masked_attn_out, _ = self.masked_self_attn(y, y, y, tgt_mask)
        y = self.norm1(y + self.dropout(masked_attn_out))

        # ---- Sub-layer 2: Encoder-Decoder Cross-Attention ----
        # Q = y (decoder); K = V = enc_output (encoder)
        cross_attn_out, cross_weights = self.cross_attn(
            y, enc_output, enc_output, src_mask
        )
        y = self.norm2(y + self.dropout(cross_attn_out))

        # ---- Sub-layer 3: Feed-Forward Network ----
        ffn_out = self.ffn(y)
        y = self.norm3(y + self.dropout(ffn_out))

        return y, cross_weights
```

```python
# ============================================================
# MODULE 7: TRANSFORMER HOÀN CHỈNH
# ============================================================

def create_padding_mask(seq: torch.Tensor, pad_idx: int = 0):
    """
    Tạo mask cho PAD tokens.
    Returns: (B, 1, 1, T) — True tại PAD positions → sẽ bị masked
    """
    return (seq == pad_idx).unsqueeze(1).unsqueeze(2)

def create_causal_mask(size: int, device):
    """
    Tạo upper triangular causal mask cho Decoder Self-Attention.
    Returns: (1, 1, size, size) — True ở upper triangle (future positions)
    """
    mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
    return mask.unsqueeze(0).unsqueeze(0)


class Transformer(nn.Module):
    """
    Full Transformer: Encoder + Decoder

    Dùng cho sequence-to-sequence tasks (MT, summarization, v.v.)
    """
    def __init__(self,
                 src_vocab_size: int,
                 tgt_vocab_size: int,
                 d_model: int       = 256,
                 num_heads: int     = 8,
                 num_enc_layers: int = 3,
                 num_dec_layers: int = 3,
                 d_ff: int          = 512,
                 max_len: int       = 100,
                 dropout: float     = 0.1,
                 pad_idx: int       = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model

        # ---- Embedding layers ----
        self.src_embedding = nn.Embedding(src_vocab_size, d_model,
                                           padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model,
                                           padding_idx=pad_idx)

        # ---- Positional Encoding ----
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # ---- Encoder Stack ----
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_enc_layers)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)

        # ---- Decoder Stack ----
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_dec_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)

        # ---- Output Projection ----
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

        # ---- Initialize weights ----
        self._init_weights()

    def _init_weights(self):
        """Xavier initialization cho linear layers."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor):
        """Encoder forward pass."""
        src_mask = create_padding_mask(src, self.pad_idx).to(src.device)

        # Embedding + Positional Encoding
        # Scale embedding bởi sqrt(d_model) (trick từ Vaswani et al.)
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        # Encoder stack
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        x = self.encoder_norm(x)

        return x, src_mask

    def decode(self, tgt: torch.Tensor, enc_output: torch.Tensor,
               src_mask: torch.Tensor):
        """Decoder forward pass."""
        T_tgt = tgt.size(1)

        # Masks
        tgt_pad_mask    = create_padding_mask(tgt, self.pad_idx).to(tgt.device)
        causal_mask     = create_causal_mask(T_tgt, tgt.device)
        # Kết hợp PAD mask và causal mask
        tgt_mask = tgt_pad_mask | causal_mask

        # Embedding + Positional Encoding
        y = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        y = self.pos_encoding(y)

        # Decoder stack
        all_cross_weights = []
        for layer in self.decoder_layers:
            y, cross_w = layer(y, enc_output, tgt_mask, src_mask)
            all_cross_weights.append(cross_w)
        y = self.decoder_norm(y)

        return y, all_cross_weights

    def forward(self, src: torch.Tensor, tgt: torch.Tensor):
        """
        Full forward pass.
        Args:
            src: (B, T_src) — source sequence
            tgt: (B, T_tgt) — target sequence (shifted right, includes SOS)
        Returns:
            logits: (B, T_tgt, tgt_vocab_size)
        """
        enc_output, src_mask = self.encode(src)
        dec_output, _ = self.decode(tgt, enc_output, src_mask)
        logits = self.output_projection(dec_output)
        return logits


# ---- Khởi tạo mô hình ----
SRC_VOCAB = 100
TGT_VOCAB = 100

model = Transformer(
    src_vocab_size=SRC_VOCAB,
    tgt_vocab_size=TGT_VOCAB,
    d_model=128,
    num_heads=4,
    num_enc_layers=2,
    num_dec_layers=2,
    d_ff=256,
    max_len=50,
    dropout=0.1
).to(device)

# Thống kê tham số
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nMô hình Transformer:")
print(model)
print(f"\nTổng tham số:     {total:,}")
print(f"Trainable params: {trainable:,}")

# Test forward pass
B, T_src, T_tgt = 4, 10, 8
src = torch.randint(1, SRC_VOCAB, (B, T_src)).to(device)
tgt = torch.randint(1, TGT_VOCAB, (B, T_tgt)).to(device)
logits = model(src, tgt)
print(f"\nTest forward pass:")
print(f"  src shape:    {src.shape}")
print(f"  tgt shape:    {tgt.shape}")
print(f"  logits shape: {logits.shape}")  # (4, 8, 100)
```

```python
# ============================================================
# MODULE 8: TRAINING LOOP (Language Modeling Demo)
# ============================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_step(model, src, tgt, optimizer, criterion, clip=1.0):
    model.train()
    optimizer.zero_grad()

    # Teacher forcing: input = tgt[:, :-1], target = tgt[:, 1:]
    # VD: tgt = [SOS, A, B, C, EOS] → input=[SOS,A,B,C], target=[A,B,C,EOS]
    tgt_input  = tgt[:, :-1]   # Bỏ EOS
    tgt_target = tgt[:, 1:]    # Bỏ SOS

    # Forward pass
    logits = model(src, tgt_input)  # (B, T-1, vocab)

    # Reshape cho CrossEntropy
    B, T, V = logits.shape
    loss = criterion(
        logits.contiguous().view(B * T, V),
        tgt_target.contiguous().view(B * T)
    )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()

    return loss.item()


# Demo training với random data (thực tế thay bằng dataset thật)
print(f"\nDemo training loop:")
optimizer = optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9)
criterion = nn.CrossEntropyLoss(ignore_index=0)

for step in range(5):
    src = torch.randint(1, SRC_VOCAB, (4, 10)).to(device)
    tgt = torch.randint(1, TGT_VOCAB, (4, 9)).to(device)
    loss = train_step(model, src, tgt, optimizer, criterion)
    print(f"  Step {step+1}: loss = {loss:.4f}")

print("\n[Với dataset thực và nhiều epoch hơn, model sẽ học được task thực sự]")
```

### Phần B: Fine-tune BERT với HuggingFace

```python
# ============================================================
# BUỔI 6 — THỰC HÀNH PHẦN B: FINE-TUNE BERT VỚI HUGGINGFACE
# Bài toán: Phân loại cảm xúc văn bản (Sentiment Analysis)
# ============================================================
# Cài đặt: pip install transformers datasets accelerate

print("Phần B: Fine-tune BERT cho Sentiment Analysis")
print("="*55)
```

```python
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from torch.utils.data import Dataset as TorchDataset
import torch
import numpy as np

# ============================================================
# BƯỚC 1: CHUẨN BỊ DỮ LIỆU
# ============================================================

# Dataset sentiment đơn giản tiếng Việt
vi_sentiment_data = {
    'train': [
        ("Bộ phim này thực sự tuyệt vời, tôi rất thích!", 1),
        ("Diễn xuất xuất sắc và cốt truyện hấp dẫn không thể rời mắt.", 1),
        ("Trải nghiệm xem phim tuyệt hảo, sẽ xem lại nhiều lần.", 1),
        ("Âm nhạc hay, hình ảnh đẹp, kịch bản sâu sắc và ý nghĩa.", 1),
        ("Đây là một kiệt tác điện ảnh, tôi vô cùng ấn tượng.", 1),
        ("Cốt truyện sáng tạo và nhân vật được xây dựng rất tốt.", 1),
        ("Phim hay nhất tôi từng xem trong năm nay, đáng đồng tiền.", 1),
        ("Diễn viên diễn rất tốt, câu chuyện cảm động và ý nghĩa.", 1),
        ("Bộ phim rất chán, tôi đã ngủ gật giữa chừng.", 0),
        ("Diễn xuất kém, cốt truyện nhàm chán và lãng phí thời gian.", 0),
        ("Hoàn toàn thất vọng, không xứng với số tiền bỏ ra.", 0),
        ("Phim này dở tệ, tôi hối tiếc khi bỏ tiền mua vé xem.", 0),
        ("Kịch bản lỗi thời và diễn viên diễn như gỗ không có cảm xúc.", 0),
        ("Không có gì đặc sắc, hoàn toàn là phim thương mại kém chất.", 0),
        ("Tôi phải bỏ ra giữa chừng vì quá chán và nhàm không thể chịu.", 0),
        ("Một bộ phim thất bại về mọi mặt từ kịch bản đến diễn xuất.", 0),
    ],
    'test': [
        ("Phim hay và cảm động, tôi đã khóc khi xem cảnh cuối.", 1),
        ("Rất tệ, không khuyên ai xem phim này cả.", 0),
        ("Xuất sắc về mọi mặt, một trải nghiệm điện ảnh khó quên.", 1),
        ("Nhàm chán từ đầu đến cuối, mất thời gian vô ích.", 0),
    ]
}

print(f"Training samples: {len(vi_sentiment_data['train'])}")
print(f"Test samples:     {len(vi_sentiment_data['test'])}")
```

```python
# ============================================================
# BƯỚC 2: TOKENIZATION VỚI BERT TOKENIZER
# ============================================================

# Dùng multilingual BERT (hỗ trợ tiếng Việt)
# Nếu không có internet, thay bằng: 'bert-base-uncased' và dùng tiếng Anh
MODEL_NAME = "bert-base-multilingual-cased"

print(f"\nLoading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Test tokenization
sample_text = "Bộ phim này thực sự tuyệt vời!"
tokens = tokenizer(sample_text, return_tensors='pt')
print(f"\nVí dụ tokenization:")
print(f"  Input text: '{sample_text}'")
print(f"  Token IDs:  {tokens['input_ids'][0].tolist()}")
print(f"  Tokens:     {tokenizer.convert_ids_to_tokens(tokens['input_ids'][0].tolist())}")
print(f"  Giải thích: [CLS] = {tokenizer.cls_token_id}, [SEP] = {tokenizer.sep_token_id}")


class SentimentDataset(TorchDataset):
    """Dataset cho fine-tuning BERT."""
    def __init__(self, data, tokenizer, max_len=128):
        self.texts  = [item[0] for item in data]
        self.labels = [item[1] for item in data]
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # Tokenize với truncation và padding
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        return {
            'input_ids':      encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels':         torch.tensor(self.labels[idx], dtype=torch.long)
        }


train_dataset = SentimentDataset(vi_sentiment_data['train'], tokenizer)
test_dataset  = SentimentDataset(vi_sentiment_data['test'],  tokenizer)
print(f"\nDataset created:")
print(f"  Train: {len(train_dataset)} samples")
print(f"  Test:  {len(test_dataset)} samples")
```

```python
# ============================================================
# BƯỚC 3: TẢI MÔ HÌNH BERT VÀ THÊM CLASSIFICATION HEAD
# ============================================================

print(f"\nLoading model: {MODEL_NAME}")

# AutoModelForSequenceClassification tự động thêm:
# - BERT encoder
# - Dropout
# - Linear layer: d_model → num_labels
# Toàn bộ được fine-tune cùng nhau
model_bert = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,           # Binary: positive/negative
    ignore_mismatched_sizes=True  # Bỏ qua cảnh báo về classifier head mới
)

bert_params = sum(p.numel() for p in model_bert.parameters())
trainable   = sum(p.numel() for p in model_bert.parameters() if p.requires_grad)
print(f"  Tổng tham số:   {bert_params:,}")
print(f"  Trainable:      {trainable:,}")
print(f"  Kiến trúc:\n{model_bert.classifier}")  # Linear(768, 2)
```

```python
# ============================================================
# BƯỚC 4: TRAINING VỚI HUGGINGFACE TRAINER
# ============================================================

def compute_metrics(eval_pred):
    """Tính accuracy từ predictions."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {'accuracy': accuracy}


# Training arguments
training_args = TrainingArguments(
    output_dir='./bert_sentiment',
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    learning_rate=2e-5,              # LR nhỏ hơn so với from-scratch (thường 1e-4 to 5e-5)
    weight_decay=0.01,
    evaluation_strategy='epoch',
    save_strategy='no',
    load_best_model_at_end=False,
    logging_dir='./logs',
    logging_steps=5,
    report_to='none',                # Tắt W&B logging
    # Nếu không có GPU: fp16=False (mặc định)
    fp16=torch.cuda.is_available(),  # Mixed precision nếu có GPU
)

# Trainer
trainer = Trainer(
    model=model_bert,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
    data_collator=DataCollatorWithPadding(tokenizer),
)

print("\nBắt đầu fine-tuning BERT...")
print("(Với dataset thực > 10,000 samples, kết quả sẽ tốt hơn đáng kể)")
trainer.train()
```

```python
# ============================================================
# BƯỚC 5: ĐÁNH GIÁ VÀ INFERENCE
# ============================================================

# Evaluate trên test set
eval_results = trainer.evaluate()
print(f"\nKết quả đánh giá:")
print(f"  Test Loss:     {eval_results['eval_loss']:.4f}")
print(f"  Test Accuracy: {eval_results['eval_accuracy']:.4f}")

# Inference với pipeline đơn giản hơn
from transformers import pipeline

# Tạo pipeline classification từ mô hình đã fine-tune
classifier = pipeline(
    'text-classification',
    model=model_bert,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1
)

# Test trên các câu mới
test_texts = [
    "Bộ phim này thực sự tuyệt vời và cảm động vô cùng!",
    "Rất thất vọng, không đáng xem chút nào.",
    "Diễn xuất xuất sắc, tôi rất ấn tượng với cốt truyện.",
    "Chán và nhàm, tôi đã phải bỏ ra giữa chừng.",
]

print(f"\n{'='*55}")
print("KẾT QUẢ PHÂN LOẠI CẢM XÚC VỚI BERT:")
print(f"{'='*55}")
for text in test_texts:
    result = classifier(text, truncation=True)[0]
    label  = "POSITIVE 😊" if result['label'] == 'LABEL_1' else "NEGATIVE 😞"
    score  = result['score']
    print(f"\n  Input: '{text}'")
    print(f"  → {label} (confidence: {score:.2%})")
```

---

## XIV. VISUALIZATION ATTENTION

### 14.1 Extracting Attention Weights từ BERT

```python
# ============================================================
# VISUALIZATION: ATTENTION WEIGHTS TỪ BERT
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns

def visualize_bert_attention(text: str, model, tokenizer,
                              layer_idx: int = -1, head_idx: int = 0):
    """
    Trích xuất và visualize attention weights từ BERT.

    Args:
        text:      Câu cần phân tích
        layer_idx: Layer cần visualize (-1 = layer cuối)
        head_idx:  Head cần visualize
    """
    model.eval()

    # Tokenize
    inputs = tokenizer(text, return_tensors='pt',
                       truncation=True, max_length=64)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # Forward pass với output_attentions=True
    with torch.no_grad():
        outputs = model.bert(
            **inputs,
            output_attentions=True  # Trả về attention weights tất cả layers
        )

    # Lấy attention weights của layer và head cụ thể
    # outputs.attentions: tuple of (B, num_heads, T, T) cho mỗi layer
    all_attentions = outputs.attentions  # 12 layers

    # Layer cuối nếu layer_idx = -1
    attn_matrix = all_attentions[layer_idx][0]  # (num_heads, T, T)
    head_attn   = attn_matrix[head_idx].numpy() # (T, T)

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ---- Heatmap attention weights của head được chọn ----
    ax = axes[0]
    im = ax.imshow(head_attn, cmap='Blues', vmin=0, vmax=head_attn.max())
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(tokens, fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f'BERT Attention Weights\nLayer {layer_idx}, Head {head_idx}',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Keys (source positions)', fontsize=10)
    ax.set_ylabel('Queries (target positions)', fontsize=10)

    # ---- Average attention across all heads ----
    avg_attn = attn_matrix.numpy().mean(axis=0)  # (T, T)
    ax2 = axes[1]
    im2 = ax2.imshow(avg_attn, cmap='Oranges', vmin=0, vmax=avg_attn.max())
    ax2.set_xticks(range(len(tokens)))
    ax2.set_yticks(range(len(tokens)))
    ax2.set_xticklabels(tokens, rotation=45, ha='right', fontsize=9)
    ax2.set_yticklabels(tokens, fontsize=9)
    plt.colorbar(im2, ax=ax2, shrink=0.8)
    ax2.set_title(f'Average Attention (all {attn_matrix.shape[0]} heads)\nLayer {layer_idx}',
                  fontsize=12, fontweight='bold')

    plt.suptitle(f'"{text}"', fontsize=11, style='italic', y=1.02)
    plt.tight_layout()
    plt.savefig('bert_attention.png', dpi=150, bbox_inches='tight')
    plt.show()

    return head_attn, tokens


# Visualize BERT attention
sample = "Sinh viên học sâu học máy tại trường đại học."
print(f"\nVisualize BERT Attention cho: '{sample}'")
try:
    attn, tokens = visualize_bert_attention(
        sample, model_bert, tokenizer,
        layer_idx=0,   # Layer đầu tiên
        head_idx=0     # Head đầu tiên
    )
    print(f"\nTokens: {tokens}")
    print("\nNhận xét:")
    print("  - Hàng đầu ([CLS]) thường attend nhiều token → aggregate global info")
    print("  - Các token thực từ → attend lẫn nhau theo quan hệ ngữ pháp")
    print("  - Các head khác nhau capture các quan hệ khác nhau")
except Exception as e:
    print(f"  (Cần model với output_attentions support: {e})")
```

### 14.2 Phân tích Attention Pattern — Ý nghĩa ngôn ngữ học

Nghiên cứu về BERT attention (Clark et al., 2019 — "What Does BERT Look At?") phát hiện các pattern quan trọng:

**Head chuyên về ngữ pháp:**

- Một số heads chuyên theo dõi **subject-verb agreement**: attention cao từ động từ đến chủ ngữ.
- Một số heads theo dõi **direct objects**: attention cao từ động từ đến tân ngữ.
- Một số heads chuyên về **coreference**: attention cao từ pronoun đến antecedent.

**Head chuyên về tokens đặc biệt:**

- Nhiều heads có attention cao đến `[CLS]` hoặc `[SEP]` — được hiểu là "garbage collection" heads: khi không tìm được thông tin liên quan, default attend vào special tokens.

**Pattern theo layer:**

- **Lower layers:** Attention thường follow syntactic structure gần hơn (adjacent tokens, punctuation).
- **Higher layers:** Attention capture semantic relationships phức tạp hơn, long-range dependencies.

**Bài học cho ứng dụng:** Khi visualize attention, nên xem nhiều heads và nhiều layers — không nên kết luận từ một head đơn lẻ.

---

## XV. CÂU HỎI THẢO LUẬN TRÊN LỚP

**Câu 1 — Về Positional Encoding:**

Transformer với Sinusoidal PE không thể generalize tốt sang sequences dài hơn training data. Nếu model được train với max_len = 512 và inference với câu 600 tokens, điều gì xảy ra với PE? So sánh với Learned PE (BERT): learned PE sẽ "hallucinate" vector cho position 513–600 hay sẽ gặp lỗi? Đề xuất một giải pháp (gợi ý: RoPE, ALiBi).

**Câu 2 — Về Multi-Head Attention:**

Với $h = 8$ heads và $d_{\text{model}} = 512$ ($d_k = 64$), mỗi head chỉ "thấy" thông tin trong 64 chiều — thay vì 512 chiều nếu dùng một head duy nhất. Tại sao "thấy" ít chiều hơn mà lại tốt hơn? Phân tích trade-off giữa: (a) depth of representation per head (64 dims) và (b) diversity of representation across heads (8 patterns). Kết nối với khái niệm "specialization" trong ensemble learning.

**Câu 3 — Về Masking trong Decoder:**

Trong training Transformer MT, toàn bộ target sequence được đưa vào decoder cùng một lúc (teacher forcing) với causal masking. Trong inference, decoder sinh token một. Tại sao training nhanh hơn inference về số lần forward pass? Có bao nhiêu forward passes của decoder để sinh câu $T'$ từ trong training vs inference?

**Câu 4 — Về Quadratic Complexity:**

Self-Attention có $O(T^2 d)$ time và $O(T^2)$ space. Cho biết: (a) Với $T = 1000, d = 512$, tính số FLOPs của một attention layer. (b) Với $T = 4000$ (document), GPU A100 có 40GB VRAM, mỗi float32 chiếm 4 bytes, bao nhiêu heads và layers có thể fit? (c) Flash Attention giải quyết vấn đề memory bằng cách nào mà không thay đổi kết quả toán học?

**Câu 5 — Về Pre-norm vs Post-norm:**

Vaswani et al. (2017) dùng **Post-norm** (LayerNorm sau residual). Tuy nhiên, nhiều LLMs hiện đại (GPT-3, LLaMA) dùng **Pre-norm** (LayerNorm trước sublayer). Phân tích: (a) Gradient flow khác nhau thế nào giữa hai thiết kế? (b) Tại sao Pre-norm ổn định hơn khi train very deep networks (>12 layers)? (c) Có trade-off gì không? (gợi ý: tìm "On Layer Normalization in the Transformer Architecture")

---

## XVI. BÀI TẬP VỀ NHÀ

### 16.1 Bài tập lý thuyết

**Bài 1 (2 điểm) — Phân tích toán học Multi-Head Attention:**

(a) Với $d_{\text{model}} = 512$, $h = 8$ heads, tính đầy đủ số tham số của Multi-Head Attention:

- Số tham số cho $\mathbf{W}^Q_i, \mathbf{W}^K_i, \mathbf{W}^V_i$ cho mỗi head
- Số tham số cho $\mathbf{W}^O$
- Tổng cộng, so sánh với công thức $4d_{\text{model}}^2$

(b) Cho input $\mathbf{X} \in \mathbb{R}^{5 \times 4}$ (5 tokens, d_model=4), $h = 2$ heads, $d_k = 2$:

$$
\mathbf{W}^Q_1 = \begin{pmatrix}1&0\\0&1\\0&0\\0&0\end{pmatrix}, \quad \mathbf{W}^K_1 = \begin{pmatrix}1&0\\0&1\\0&0\\0&0\end{pmatrix}, \quad \mathbf{W}^V_1 = \begin{pmatrix}0&0\\0&0\\1&0\\0&1\end{pmatrix}
$$

Token embeddings: $\mathbf{x}_1 = [1,0,0,0]^T$, $\mathbf{x}_2 = [0,1,0,0]^T$

Tính $\mathbf{q}_1 = \mathbf{W}^Q_1 \mathbf{x}_1$, $\mathbf{k}_1, \mathbf{k}_2$, alignment scores $e_{11}$ và $e_{12}$, attention weights $\alpha_{11}$ và $\alpha_{12}$, và output $\mathbf{z}_1$.

(c) Từ kết quả (b), giải thích: token 1 "chú ý" vào token nào nhiều hơn? Kết quả có hợp lý không?

---

**Bài 2 (2 điểm) — Phân tích Positional Encoding:**

(a) Tính $PE(0, :)$, $PE(1, :)$, $PE(10, :)$ với $d_{\text{model}} = 4$. Nhận xét sự khác biệt giữa PE của các vị trí gần và xa.

(b) Chứng minh tính chất tương đối: $PE(pos + k)$ có thể biểu diễn như tổ hợp tuyến tính của $PE(pos)$ với hệ số chỉ phụ thuộc vào $k$ (không phụ thuộc $pos$). Dùng công thức $\sin(a+b) = \sin a \cos b + \cos a \sin b$.

(c) Tại sao tính chất trên quan trọng cho language modeling? Nó ảnh hưởng như thế nào đến khả năng của Transformer trong việc học relative positional relationships?

---

**Bài 3 (1 điểm) — Đọc và phân tích paper "Attention Is All You Need":**

Đọc Sections 1, 2, 3, và 4 của paper Vaswani et al. (2017). Trả lời:

(a) Theo Table 1 trong paper, với chuỗi độ dài $T = 2048$ và $d = 512$: layer nào có ít sequential operations hơn: Self-Attention hay Recurrent? Layer nào có ít per-layer complexity hơn?

(b) Vaswani et al. dùng **label smoothing** trong training với $\epsilon_{ls} = 0.1$. Kỹ thuật này là gì và tại sao nó giúp ích?

(c) Transformer gốc dùng **learning rate warmup**: tăng LR tuyến tính trong $warmup\_steps$ bước đầu, sau đó giảm theo $d^{-0.5} \cdot \text{step}^{-0.5}$. Tại sao cần warmup? Không có warmup, điều gì có thể xảy ra?

---

### 16.2 Bài tập lập trình

**Bài 4 (3 điểm) — Hoàn thiện và thử nghiệm Mini-Transformer:**

Dựa trên code Phần A, thực hiện:

(a) **Thêm Pre-norm variant:** Sửa `EncoderLayer` để hỗ trợ cả post-norm (gốc) và pre-norm. So sánh training stability (loss curve, gradient norm) giữa hai variant trên language modeling task.

(b) **Thêm Label Smoothing:** Cài đặt `LabelSmoothingLoss`:

```python
class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size, smoothing=0.1, ignore_index=0):
        # Thay vì one-hot target, dùng: (1-ε)·one_hot + ε/vocab_size
        ...
```

So sánh với CrossEntropyLoss thuần: có giảm overfitting không?

(c) **Implement Greedy Decoding:** Viết hàm `greedy_decode(model, src, max_len, sos_idx, eos_idx)` để sinh câu đích từng token một (autoregressive inference).

(d) **Thử nghiệm trên task thực:** Dùng mini-Transformer đã build để train trên dataset dịch số (từ Buổi 5). So sánh kết quả với Seq2Seq+LSTM từ Buổi 4.

---

**Bài 5 (2 điểm) — Attention Analysis với BERT:**

(a) **Probing BERT attention:** Với 10 câu tiếng Việt khác nhau, visualize attention weights của BERT (mBERT) tại các layers 1, 6, 12 và heads 0, 4, 8. Tìm ít nhất 2 head có attention pattern đặc biệt (ví dụ: attend về vị trí tiếp theo, attend về [SEP], attend ngược lại).

(b) **Attention entropy:** Tính entropy của attention distribution tại mỗi head:

$$
H_{\text{head}} = -\sum_j \alpha_j \log \alpha_j
$$

Head nào có entropy cao nhất (gần uniform)? Head nào có entropy thấp nhất (concentrated)? Ý nghĩa là gì?

(c) **Fine-tuning analysis:** So sánh attention patterns của mBERT trước và sau fine-tuning trên sentiment dataset. Các heads có thay đổi đáng kể không? Điều này nói lên gì về cách fine-tuning hoạt động trong Transformer?

---

### 16.3 Câu hỏi mở

**Câu hỏi 1 — Efficient Transformers:**

Transformer chuẩn có $O(T^2)$ memory cho attention. **Longformer** (Beltagy et al., 2020) kết hợp local window attention (sliding window size $w$) và global attention (a few special tokens attend to all). Tìm hiểu: (a) Time và space complexity của Longformer là bao nhiêu? (b) Tại sao Longformer phù hợp cho document-level NLP (QA, summarization) hơn BERT? (c) Implement một toy version của local window attention bằng PyTorch.

**Câu hỏi 2 — Vision Transformer (ViT):**

Transformer không chỉ thành công trong NLP. **ViT** (Dosovitskiy et al., 2021) áp dụng Transformer cho image recognition bằng cách chia ảnh thành patches (16×16 pixels) và xử lý như sequence of tokens. Tìm hiểu: (a) Sự khác biệt và tương đồng giữa ViT và BERT về mặt kiến trúc và pre-training. (b) Tại sao ViT cần nhiều dữ liệu hơn CNN để đạt kết quả tốt (gợi ý: inductive bias)? (c) Điều gì này nói lên về tính tổng quát của kiến trúc Transformer?

---

## XVII. TÀI LIỆU THAM KHẢO

### 17.1 Paper gốc và các Paper quan trọng nhất

1. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** Attention is all you need. *NeurIPS 2017*. — **Paper gốc của Transformer** — bắt buộc đọc toàn bộ. Section 3 (Model Architecture) là cốt lõi. Được trích dẫn >100,000 lần.
2. **Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019).** BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL 2019*, 4171–4186. — **Paper gốc BERT** — Buổi 7. Đọc trước để chuẩn bị.
3. **Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018).** Improving language understanding by generative pre-training. *OpenAI Blog*. — **Paper gốc GPT** — Buổi 7. Đọc trước.
4. **Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016).** Layer normalization. *arXiv:1607.06450*. — Paper gốc của Layer Normalization — thành phần Add & Norm trong Transformer.
5. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** Deep residual learning for image recognition. *CVPR 2016*. — Residual connections — nền tảng cho Add & Norm trong Transformer.
6. **Clark, K., Khandelwal, U., Levy, O., & Manning, C. D. (2019).** What does BERT look at? An analysis of BERT's attention. *ACL Workshop BlackboxNLP*. — Phân tích attention patterns trong BERT — đọc cùng với Phần XIV.
7. **Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022).** FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *NeurIPS 2022*. — Thuật toán cải thiện memory và speed của attention — tiêu chuẩn trong training LLMs hiện đại.
8. **Huang, X., et al. (2020).** Improve transformer models with better relative position embeddings. *EMNLP 2020 Findings*. — Relative Position Encodings — một trong nhiều cải tiến từ PE gốc.

### 17.2 Sách giáo khoa

1. **Jurafsky, D., & Martin, J. H. (2023).** *Speech and Language Processing* (3rd ed. draft), **Chapter 10** (Transformers and Pretrained Language Models). Section 10.1–10.4 là bắt buộc. Tại [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3).
2. **Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023).** *Dive into Deep Learning* (d2l.ai). **Chapter 11** (Attention Mechanisms and Transformers) — implementation đầy đủ với giải thích. Tại [d2l.ai/chapter_attention-mechanisms-and-transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers).
3. **Goodfellow, I., Bengio, Y., & Courville, A. (2016).** *Deep Learning*. MIT Press. Chapter 10.4 (Attention Mechanisms) — nền tảng toán học. Tại [deeplearningbook.org](https://www.deeplearningbook.org).

### 17.3 Nguồn học tập chất lượng cao

1. **The Illustrated Transformer** — Jay Alammar (2018). Animation trực quan nhất về từng bước tính toán của Transformer. Tại [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer).
2. **The Annotated Transformer** — Harvard NLP (Rush et al.). Implementation Transformer được chú thích từng dòng code, tái hiện đúng paper gốc. Tại [nlp.seas.harvard.edu/2018/04/03/attention.html](http://nlp.seas.harvard.edu/2018/04/03/attention.html).
3. **Stanford CS224N — Lectures 8–9:** "Self-Attention and Transformers" và "Pretraining." Video, slides, và assignment notes. Tại [web.stanford.edu/class/cs224n](http://web.stanford.edu/class/cs224n).
4. **HuggingFace Transformers Documentation:** Reference đầy đủ cho tất cả pre-trained models, tokenizers, và training pipelines. Tại [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers).
5. **Lilian Weng: "The Transformer Family Version 2.0"** — Blog post toàn diện về Transformer và các biến thể (Sparse Transformer, Longformer, Reformer, v.v.). Tại [lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2).

---

*Bài giảng Buổi 6 kết thúc tại đây.*
*Buổi 7: **BERT và Pretrained Language Models** — Pre-training objectives, Fine-tuning, BERT vs GPT vs T5, và ứng dụng trong Vietnamese NLP (PhoBERT, ViT5).*

---

**© Tài liệu giảng dạy học phần "Deep Learning trong NLP"**
*Vui lòng không phân phối ngoài phạm vi lớp học mà không có sự đồng ý của giảng viên.*
