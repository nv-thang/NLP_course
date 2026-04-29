# BÀI GIẢNG BUỔI 7: PRETRAINED LANGUAGE MODELS — BERT VÀ GPT

**Học phần:** Deep Learning trong NLP
**Buổi trước:** Buổi 6 — Transformer Architecture

## I. MỤC TIÊU BÀI HỌC

### 1.1 Về kiến thức

1. **Phân tích** được vì sao Transfer Learning trong NLP là một bước ngoặt paradigm: tại sao việc pre-train trên corpus lớn với self-supervised objectives lại tốt hơn căn bản so với training từ đầu trên labeled data nhỏ.
2. **Phân biệt** rõ ràng hai paradigm language modeling: **Causal LM** (autoregressive, trái sang phải) và **Masked LM** (bidirectional, ngữ cảnh hai chiều) — về mặt công thức xác suất, kiến trúc phù hợp, và loại bài toán downstream tốt nhất.
3. **Trình bày** đầy đủ kiến trúc và pre-training objectives của BERT: Masked Language Modeling (MLM) với 80/10/10 masking strategy, Next Sentence Prediction (NSP), WordPiece tokenization, biểu diễn [CLS] và [SEP].
4. **Trình bày** đầy đủ kiến trúc và pre-training objective của GPT: Causal Language Modeling (CLM), BPE tokenization, cơ chế autoregressive generation với temperature và sampling strategies.
5. **So sánh** hệ thống BERT và GPT theo 8 tiêu chí quan trọng — phân tích khi nào dùng loại nào là phù hợp nhất.
6. **Giải thích** Zero-shot và Few-shot learning: tại sao GPT-3 có thể thực hiện nhiều tasks mà không cần fine-tuning, và ý nghĩa lý thuyết của emergent capabilities.

### 1.2 Về kỹ năng

1. Fine-tune **BERT/DistilBERT** cho bài toán Text Classification và Token Classification (NER) bằng HuggingFace Transformers — pipeline đầy đủ từ preprocessing đến evaluation.
2. Sử dụng **GPT-2** để sinh văn bản có kiểm soát với các sampling strategies: greedy, beam search, top-k, top-p (nucleus sampling).
3. Đọc hiểu và triển khai từ paper gốc BERT/GPT sang code thực tế.

### 1.3 Về thái độ 

1. Nhận thức rằng BERT (2018) và GPT (2018) là **hai nhánh chính** của kiến trúc Transformer và dẫn đến hai hướng phát triển hoàn toàn khác nhau: BERT → RoBERTa, ALBERT, DeBERTa, ELECTRA (understanding models); GPT → GPT-2, GPT-3, ChatGPT, LLaMA (generative models).
2. Tư duy phê phán: Pretrained LMs không phải là giải pháp hoàn hảo — bias, hallucination, computational cost, context window limitations là những vấn đề thực tiễn cần được nhận thức rõ.

---

## II. ĐỘNG LỰC CỦA TRANSFER LEARNING TRONG NLP

### 2.1 Kỷ nguyên trước Pretrained Models — Vấn đề "Data Hunger"

Trước năm 2018, pipeline NLP điển hình cho một bài toán mới (ví dụ: sentiment analysis cho tiếng Việt) là:

1. Thu thập 10,000–100,000 câu labeled (tốn kém, mất nhiều thời gian)
2. Thiết kế features thủ công hoặc dùng word embeddings (Word2Vec/GloVe) được pre-train riêng
3. Train model từ đầu trên labeled data đó
4. Kết quả: thường chỉ đạt accuracy trung bình do thiếu data

**Vấn đề căn bản:** NLP tasks đòi hỏi kiến thức ngôn ngữ rất sâu (ngữ pháp, ngữ nghĩa, thế giới quan) để giải quyết. Nhưng labeled data cho bất kỳ task cụ thể nào đều rất ít so với lượng kiến thức ngôn ngữ cần thiết.

**Nghịch lý:** Unlabeled text (không có nhãn) có sẵn với số lượng **hàng tỷ câu** trên internet — nhưng làm thế nào để học từ data không có nhãn?

### 2.2 Insight then chốt — Self-Supervised Learning

**Key insight:** Văn bản tự nhiên chứa supervising signal của chính nó. Cụ thể:

- Nếu che một từ trong câu và yêu cầu model dự đoán từ đó → model phải hiểu ngữ nghĩa, ngữ pháp, và ngữ cảnh để đoán đúng.
- Nếu yêu cầu model dự đoán từ tiếp theo trong chuỗi → model phải học cách sử dụng ngôn ngữ một cách tự nhiên.

Đây là **self-supervised learning**: label được tạo ra tự động từ bản thân dữ liệu, không cần human annotation.

**Ví dụ:**

*Câu gốc:* "Hôm nay trời **[MASK]** rất đẹp và dễ chịu."
*Câu hỏi cho model:* "[MASK]" là từ nào?
*Trả lời đúng:* "nắng" hoặc "trong" → Model phải hiểu ngữ cảnh thời tiết, tính từ mô tả thời tiết.

Để trả lời đúng, model bắt buộc phải học:

- "trời" + adjective → thường là tính từ thời tiết
- "đẹp và dễ chịu" → gợi ý thời tiết tốt → "nắng" hợp lý hơn "mưa"
- Từ vựng tiếng Việt về thời tiết

→ Quá trình này, lặp lại trên hàng tỷ câu, xây dựng nên **biểu diễn ngôn ngữ phong phú** mà không cần một nhãn nào.

### 2.3 Transfer Learning và Fine-tuning

**Transfer Learning** trong NLP hoạt động theo nguyên tắc:

**Giai đoạn 1 — Pre-training (học chung):**

- Train một model lớn trên corpus khổng lồ (hàng chục GB văn bản) với self-supervised objective
- Model học được: ngữ pháp, ngữ nghĩa, thế giới quan, cách sử dụng ngôn ngữ
- Chi phí: rất cao (hàng tuần, hàng triệu USD)
- Làm một lần, dùng mãi

**Giai đoạn 2 — Fine-tuning (học cụ thể):**

- Lấy pre-trained model làm điểm khởi đầu
- Thêm một/hai layer nhỏ cho task cụ thể
- Train trên labeled data nhỏ (vài nghìn ví dụ là đủ)
- Model **không học từ đầu** — chỉ điều chỉnh từ kiến thức đã có
- Chi phí: rất thấp (vài phút đến vài giờ)

**Tại sao fine-tuning hiệu quả?** Vì các layer thấp (low-level) của language model đã học các đặc trưng ngôn ngữ tổng quát (morphology, syntax, basic semantics) — những đặc trưng này có giá trị cho mọi NLP task. Chỉ cần fine-tune các layer cao (high-level) để thích nghi với task cụ thể.

**Hệ quả thực tiễn:**

- Team nhỏ không có GPU cluster cũng có thể đạt kết quả SOTA
- Labeled data ít (vài trăm đến vài nghìn mẫu) vẫn có kết quả tốt
- Fine-tuning BERT 3 epochs trên 10,000 câu thường vượt train-from-scratch trên 1,000,000 câu

### 2.4 Lịch sử Transfer Learning trong NLP

**2013–2017 — Feature-based Transfer:**

- Word2Vec, GloVe, FastText: pre-train word embeddings, dùng như fixed features
- ELMo (2018): pre-train BiLSTM, dùng hidden states như contextual features
- Hạn chế: representations được fix, không được fine-tuned end-to-end

**2018 — Fine-tuning paradigm:**

- **GPT (OpenAI, tháng 6/2018):** Fine-tune toàn bộ Decoder-only Transformer
- **BERT (Google, tháng 10/2018):** Fine-tune toàn bộ Encoder-only Transformer với bidirectional context
- Cả hai đều fine-tune **toàn bộ mô hình** (không chỉ top layers) → kết quả vượt trội

**2019–2020 — Scaling:**

- RoBERTa, ALBERT, DistilBERT (cải tiến BERT)
- GPT-2 (1.5B params), T5 (11B params)

**2020–nay — Large Language Models:**

- GPT-3 (175B), PaLM (540B), LLaMA, Mistral...
- In-context learning, instruction tuning, RLHF

---

## III. NGÔN NGỮ HỌC MÁY — LANGUAGE MODELING

### 3.1 Bài toán Language Modeling

**Language Model (LM)** là model học phân phối xác suất trên các chuỗi từ. Mục tiêu: gán xác suất cho mọi chuỗi từ trong ngôn ngữ — chuỗi "tự nhiên" nhận xác suất cao, chuỗi "kỳ lạ" nhận xác suất thấp.

**Ứng dụng cổ điển của LM:**

- Speech recognition: trong nhiều câu candidates, chọn câu có xác suất cao nhất
- Machine translation: trong nhiều câu dịch candidates, chọn câu tự nhiên nhất
- Text generation: sinh câu mới bằng cách lấy mẫu từ phân phối LM

**Công thức chuỗi xác suất:** Theo chain rule của xác suất:

$$
P(w_1, w_2, \ldots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, \ldots, w_{t-1})
$$

Một Language Model là bất kỳ mô hình nào ước lượng các xác suất điều kiện $P(w_t \mid w_1, \ldots, w_{t-1})$.

**Đánh giá LM — Perplexity:**

$$
\text{PPL}(W) = \exp\left(-\frac{1}{T}\sum_{t=1}^{T} \log P(w_t \mid w_{1:t-1})\right)
$$

Perplexity thấp = model dự đoán tốt hơn. Một LM hoàn hảo có PPL = 1. Random model trên vocab size $V$ có PPL = $V$.

### 3.2 Causal Language Modeling (CLM)

**Còn gọi:** Autoregressive Language Modeling, Left-to-Right LM.

**Định nghĩa:** Model ước lượng xác suất của token $w_t$ dựa trên **tất cả các token trước đó** (past context):

$$
P_{\theta}(w_t \mid w_1, \ldots, w_{t-1}) = \text{softmax}(\mathbf{W}_o \mathbf{h}_{t-1})
$$

Trong đó $\mathbf{h}_{t-1}$ là hidden state của token tại vị trí $t-1$ (chứa thông tin tích lũy từ $w_1$ đến $w_{t-1}$).

**Training objective — Cross-Entropy Loss trên toàn bộ sequence:**

$$
\mathcal{L}_{\text{CLM}}(\theta) = -\sum_{t=1}^{T} \log P_{\theta}(w_t \mid w_1, \ldots, w_{t-1})
$$

**Đặc điểm kiến trúc:** CLM yêu cầu **unidirectional** (one-directional) processing — tại thời điểm $t$, model **không được nhìn** vào các token tương lai $w_{t+1}, \ldots, w_T$. Đây là lý do Decoder của Transformer dùng **causal masking** (upper triangular mask).

**Mô hình phù hợp:** Decoder-only Transformer (GPT family), Transformer Decoder.

**Phù hợp cho:** Text generation, story completion, code generation, dialogue — tất cả các tasks cần sinh văn bản theo thứ tự tự nhiên.

### 3.3 Masked Language Modeling (MLM)

**Còn gọi:** Bidirectional Language Modeling, Cloze Task.

**Ý tưởng:** Thay vì predict left-to-right, randomly mask một số tokens và predict **các tokens bị mask** dựa trên **toàn bộ ngữ cảnh hai chiều** (cả trái và phải):

$$
P_{\theta}(\tilde{w} \mid \text{context}) = \text{softmax}(\mathbf{W}_o \mathbf{h}_{\text{[MASK]}})
$$

Trong đó $\mathbf{h}_{\text{[MASK]}}$ là hidden state của vị trí [MASK] sau khi Encoder đã xử lý toàn bộ chuỗi (cả hai chiều).

**Training objective:**

$$
\mathcal{L}_{\text{MLM}}(\theta) = -\sum_{i \in \mathcal{M}} \log P_{\theta}(w_i \mid \tilde{\mathbf{w}})
$$

Trong đó $\mathcal{M}$ là tập indices của các tokens bị mask, $\tilde{\mathbf{w}}$ là chuỗi với các vị trí đó được thay bằng [MASK].

**Mô hình phù hợp:** Encoder-only Transformer (BERT family).

**Phù hợp cho:** Text classification, NER, QA extractive, text similarity — các tasks cần **hiểu** toàn bộ ngữ cảnh của một đoạn văn trước khi phân tích.

### 3.4 So sánh trực quan CLM và MLM

```
CAUSAL LM (GPT) — Nhìn sang phải bị cấm:
  Câu: "Tôi yêu    học    máy    học    sâu"
         ↓
  w1=Tôi: predict từ đầu (chỉ có [SOS])
  w2=yêu: P(yêu | Tôi)
  w3=học:  P(học  | Tôi yêu)
  w4=máy:  P(máy  | Tôi yêu học)  ... và cứ thế
                                
  h_t chứa context "Tôi → ... → w_{t-1}" chỉ từ bên trái
  Tốt cho GENERATION nhưng biểu diễn mỗi token thiếu context phải

MASKED LM (BERT) — Nhìn cả hai chiều:
  Câu: "Tôi yêu  [MASK]  máy    học    sâu"
         ←←←←←    ↑     →→→→→→
  
  h_[MASK] chứa context từ CẢ HAI PHÍA: "Tôi yêu" VÀ "máy học sâu"
  → Biết đây là "học" vì: "yêu [?] máy học" → [?] rất có thể là "học"
  
  Tốt cho UNDERSTANDING nhưng không thể dùng cho generation trực tiếp
```

---

## IV. BERT — BIDIRECTIONAL ENCODER REPRESENTATIONS FROM TRANSFORMERS

### 4.1 Kiến trúc tổng quan

BERT (Devlin et al., 2018) là một **Encoder-only Transformer** — chỉ sử dụng phần Encoder của kiến trúc Transformer gốc (Vaswani et al., 2017), không có Decoder.

**Hai phiên bản chính:**

|                                              | BERT-Base        | BERT-Large       |
| -------------------------------------------- | ---------------- | ---------------- |
| **Encoder layers**                     | 12               | 24               |
| **Hidden size** ($d_{\text{model}}$) | 768              | 1024             |
| **Attention heads**                    | 12               | 16               |
| **FFN size** ($d_{ff}$)              | 3072             | 4096             |
| **Total parameters**                   | 110M             | 340M             |
| **Training time**                      | 4 ngày, 16 TPUs | 4 ngày, 64 TPUs |

**Đặc điểm kiến trúc cốt lõi:**

- **Bidirectional:** Mỗi token có thể attend tất cả tokens khác trong cùng chuỗi — không có causal masking trong Encoder.
- **Deep:** 12–24 layers của Multi-Head Self-Attention + FFN.
- **Large hidden size:** 768 chiều (Base) cho mỗi token representation.

### 4.2 Masked Language Modeling (MLM) — Pre-training Objective 1

**Quy trình masking của BERT — 80/10/10 Strategy:**

Trong mỗi training example, 15% tokens được chọn ngẫu nhiên để xử lý. Trong số đó:

- **80%** được thay bằng token đặc biệt `[MASK]`: "học" → "[MASK]"
- **10%** được thay bằng một từ ngẫu nhiên trong vocabulary: "học" → "bàn"
- **10%** giữ nguyên không thay đổi: "học" → "học"

**Tại sao không đơn giản là mask 100%?**

Lý do kỹ thuật tinh tế: Nếu luôn luôn thay bằng [MASK], model biết rằng vị trí nào cần predict thì vị trí đó sẽ có [MASK] → model học cách exploit token [MASK] thay vì học biểu diễn thực sự. Trong downstream tasks, [MASK] không bao giờ xuất hiện → **train-inference mismatch**.

- **10% random word:** Buộc model không thể tin tưởng hoàn toàn vào token gốc tại bất kỳ vị trí nào → model phải dùng context để kiểm tra lại mọi token → học biểu diễn robust hơn.
- **10% unchanged:** Tạo ra "soft target" — model phải predict token gốc từ chính nó và context → giảm thiểu representation drift.

**Công thức loss:**

$$
\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \log P_{\theta}(w_i \mid \tilde{\mathbf{w}})
$$

Chỉ tính loss tại các vị trí được chọn $\mathcal{M}$ — không tính tại các vị trí không được chọn (khác với CLM tính tại mọi vị trí).

**Ưu điểm của MLM:** Mỗi prediction sử dụng context **hai chiều** → biểu diễn phong phú hơn CLM một chiều.

**Nhược điểm của MLM:** Chỉ predict 15% tokens mỗi step → training không hiệu quả bằng CLM (predict 100% tokens mỗi step) → cần nhiều bước hơn để hội tụ.

### 4.3 Next Sentence Prediction (NSP) — Pre-training Objective 2

**Động lực:** Nhiều NLP tasks (Question Answering, Natural Language Inference) đòi hỏi hiểu mối quan hệ **giữa hai câu**. MLM chỉ học từng câu riêng lẻ — NSP bổ sung khả năng này.

**Cách hoạt động:**

Training data: các cặp câu (A, B) với nhãn:

- **IsNext (50%):** B là câu tiếp theo của A trong văn bản gốc
- **NotNext (50%):** B là câu được lấy ngẫu nhiên từ nơi khác

Input format: `[CLS] Câu A [SEP] Câu B [SEP]`

Model phải phân loại: IsNext hay NotNext, dựa trên biểu diễn của `[CLS]` token:

$$
P(\text{IsNext}) = \text{sigmoid}(\mathbf{W}_{\text{NSP}} \cdot \mathbf{h}_{[\text{CLS}]})
$$

**Tổng loss BERT pre-training:**

$$
\mathcal{L}_{\text{BERT}} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}
$$

**Lưu ý quan trọng:** RoBERTa (Liu et al., 2019) sau đó chỉ ra rằng NSP **không cần thiết** và thậm chí gây hại cho performance — training chỉ với MLM cho kết quả tốt hơn. Tuy nhiên, việc hiểu NSP vẫn quan trọng để đọc hiểu paper gốc BERT.

### 4.4 WordPiece Tokenization

**Vấn đề với word-level tokenization:**

- Vocabulary quá lớn: tiếng Anh có >100,000 từ phổ biến
- Không xử lý được **out-of-vocabulary (OOV) words**: "unhappiness", "COVID-19"
- Không nắm được morphology: "running", "ran", "runs" có gốc chung "run"

**Vấn đề với character-level tokenization:**

- Chuỗi quá dài: câu 20 từ → 80–100 characters
- Mỗi character mang ít thông tin ngữ nghĩa

**WordPiece — Giải pháp dung hòa:**

WordPiece phân chia từ thành **subword units** — các đơn vị con từ thường xuyên xuất hiện trong corpus. Từ hiếm/lạ được chia thành nhiều pieces, từ thông thường giữ nguyên.

**Thuật toán WordPiece:**

1. Bắt đầu với vocabulary chỉ chứa từng ký tự riêng lẻ.
2. Lặp: tìm cặp (symbol_1, symbol_2) mà việc merge chúng tăng likelihood của corpus nhiều nhất → merge.
3. Dừng khi đạt vocabulary size mong muốn (thường 30,000).

**Ký hiệu `##`:** Trong WordPiece của BERT, tiền tố `##` đánh dấu subword **không phải đầu từ**:

```
"unhappiness" → ["un", "##hap", "##pi", "##ness"]
"playing"     → ["play", "##ing"]
"COVID-19"    → ["CO", "##VI", "##D", "-", "19"]
"Transformer" → ["Trans", "##former"]
```

**Ví dụ tokenize câu tiếng Việt (với mBERT):**

```
"Tôi học học sâu tại trường đại học."
→ ["[CLS]", "Tôi", "học", "học", "sâu", "tại", "trường", "đại", "học", ".", "[SEP]"]
```

Tiếng Việt đã tách sẵn từ bằng khoảng trắng nên WordPiece ít bị chia nhỏ hơn. Tuy nhiên với từ kỹ thuật hoặc tên riêng, vẫn bị split:

```
"Transformer" → ["Trans", "##former"]
"gradient"    → ["grad", "##ient"]
```

### 4.5 Input Representation — [CLS], [SEP] và Segment Embeddings

**BERT Input = Token Embeddings + Segment Embeddings + Positional Embeddings**

```
Input: "[CLS] Con mèo ngồi [SEP] trên ghế [SEP]"
        ↓
Token Embeddings:   E[CLS] E[Con] E[mèo] E[ngồi] E[SEP] E[trên] E[ghế] E[SEP]
Segment Embeddings: E_A    E_A    E_A    E_A     E_A   E_B    E_B   E_B
Position Embeddings:E_0    E_1    E_2    E_3     E_4   E_5    E_6   E_7
                    ───────────────────────────────────────────────────────────
Final Input:         Tổng của ba loại embedding tại mỗi vị trí
```

**[CLS] token — Classification token:**

- Luôn ở vị trí đầu tiên của input
- Biểu diễn của [CLS] sau khi qua tất cả Encoder layers được dùng như **aggregate sequence representation**
- Trong fine-tuning, [CLS] representation được đưa vào classifier head
- Sau pre-training, [CLS] học cách "thu thập" thông tin toàn cục của chuỗi thông qua Self-Attention

**[SEP] token — Separator token:**

- Đặt ở cuối mỗi câu
- Giúp model biết ranh giới giữa câu A và câu B trong NSP
- Một số nghiên cứu sau (ALBERT) bỏ NSP nhưng vẫn giữ [SEP] vì nó hữu ích về mặt tokenization

**Segment Embeddings:**

- $E_A$: token thuộc câu A (segment 0)
- $E_B$: token thuộc câu B (segment 1)
- Không bắt buộc cho tasks chỉ có một câu (thường dùng toàn $E_A$)

**BERT dùng Learned Positional Embeddings** (không phải sinusoidal như Transformer gốc) — mỗi vị trí có một vector riêng được học trong quá trình pre-training, tối đa 512 vị trí.

### 4.6 Fine-tuning BERT cho Downstream Tasks

**Nguyên tắc fine-tuning BERT:** Thêm một layer nhỏ (classification head) lên trên BERT pre-trained, sau đó train **toàn bộ** (BERT + head) trên labeled data của task cụ thể.

**Task 1 — Sentence Classification (Sentiment, Topic):**

```
Input:  [CLS] câu đầu vào [SEP]
BERT:   Encoder 12 layers
Output: h[CLS] ∈ R^768

Classification head:
  h[CLS] → Dropout → Linear(768, num_classes) → Softmax → P(class)

Loss: CrossEntropy(P(class), y_true)
```

**Task 2 — Token Classification (NER, POS Tagging):**

```
Input:  [CLS] w_1 w_2 ... w_T [SEP]
BERT:   Encoder 12 layers
Output: h_1, h_2, ..., h_T ∈ R^768 (tại mỗi word position)

Classification head (tại mỗi vị trí):
  h_i → Dropout → Linear(768, num_labels) → Softmax → P(tag_i)

Loss: CrossEntropy tại mỗi vị trí (trừ [CLS] và [SEP])
```

*Lưu ý:* Với WordPiece tokenization, một word có thể bị split thành nhiều subwords. Thường chỉ lấy prediction của **subword đầu tiên** (hoặc pooling) để represent cả word.

**Task 3 — Extractive Question Answering (SQuAD-style):**

```
Input:  [CLS] câu hỏi [SEP] passage [SEP]
BERT:   Encoder 12 layers
Output: h_1, h_2, ..., h_T ∈ R^768

QA head: Hai vector w_start, w_end ∈ R^768 được học
  P(start_i) = softmax(h_i · w_start) for each position i in passage
  P(end_j)   = softmax(h_j · w_end)   for each position j in passage

Answer span: [argmax_i P(start_i), argmax_j P(end_j)] với j ≥ i

Loss: CrossEntropy(P(start), start_true) + CrossEntropy(P(end), end_true)
```

**Task 4 — Natural Language Inference / Text Pair Classification:**

```
Input:  [CLS] premise [SEP] hypothesis [SEP]
BERT:   Encoder (có thể attend ACROSS [SEP] — đây là ưu điểm của BERT)
Output: h[CLS]

Classification head: h[CLS] → Linear(768, 3) → Softmax
  Classes: {Entailment, Contradiction, Neutral}
```

**Hyperparameters fine-tuning điển hình:**

| Hyperparameter | Giá trị điển hình                          |
| -------------- | ----------------------------------------------- |
| Learning rate  | 2e-5, 3e-5, 5e-5 (nhỏ hơn training từ đầu) |
| Batch size     | 16, 32                                          |
| Epochs         | 2–4 (ít epoch hơn vì đã có kiến thức)  |
| Warmup ratio   | 0.1 (10% steps đầu warm up LR)                |
| Weight decay   | 0.01                                            |
| Dropout        | 0.1 (giữ nguyên từ pre-trained)              |

---

## V. GPT — GENERATIVE PRETRAINED TRANSFORMER

### 5.1 Kiến trúc tổng quan — Decoder-only

GPT (Radford et al., 2018) là một **Decoder-only Transformer** — sử dụng phần Decoder của Transformer gốc nhưng **bỏ phần Cross-Attention** (vì không có Encoder để attend). Chỉ giữ lại **Masked Self-Attention** (causal) và Feed-Forward Network.

```
GPT Architecture (mỗi layer):
  Input x
    ↓
  Causal (Masked) Self-Attention
    ↓
  Add & Norm
    ↓
  Feed-Forward Network
    ↓
  Add & Norm
    ↓
  Output x'

[Không có Cross-Attention — đây là điểm khác biệt với Decoder đầy đủ]
```

**Bốn phiên bản chính của GPT:**

|                           | GPT-1            | GPT-2         | GPT-3 | GPT-4      |
| ------------------------- | ---------------- | ------------- | ----- | ---------- |
| **Năm**            | 2018             | 2019          | 2020  | 2023       |
| **Layers**          | 12               | 48            | 96    | Unknown    |
| **Hidden size**     | 768              | 1600          | 12288 | Unknown    |
| **Parameters**      | 117M             | 1.5B          | 175B  | >1T (est.) |
| **Training tokens** | 1B (BooksCorpus) | 40B (WebText) | 300B  | Unknown    |
| **Context length**  | 512              | 1024          | 2048  | 8K–128K   |

### 5.2 Causal Language Modeling — Pre-training Objective

GPT được pre-train với **Causal Language Modeling (CLM)** — dự đoán token tiếp theo trong chuỗi:

$$
\mathcal{L}_{\text{CLM}}(\theta) = -\sum_{t=1}^{T} \log P_{\theta}(w_t \mid w_1, \ldots, w_{t-1})
$$

**Tại sao CLM phù hợp với Decoder-only?** Vì Masked Self-Attention trong Decoder đảm bảo rằng khi xử lý vị trí $t$, model **chỉ thấy** vị trí $1, 2, \ldots, t-1$ — đây là điều kiện tiên quyết để CLM hợp lệ (không "gian lận" bằng cách nhìn token tương lai).

**Ưu điểm quan trọng của CLM so với MLM:**

*Efficiency:* CLM tính loss tại **tất cả $T$ vị trí** trong một step, trong khi MLM chỉ tính loss tại **15% vị trí** được mask → CLM hiệu quả hơn 6× về số lần tính gradient mỗi token.

*Natural generation:* CLM tương thích tự nhiên với text generation — model đã được train để dự đoán token tiếp theo, đúng là cái cần khi generate.

*Unified objective:* CLM là objective **duy nhất**, không cần NSP hay các objective phụ.

### 5.3 Cơ chế sinh văn bản Autoregressive

**Autoregressive generation:** Sinh văn bản bằng cách lặp lại:

```
Cho prompt: "Trí tuệ nhân tạo sẽ"
Bước 1: P(w | "Trí tuệ nhân tạo sẽ") → chọn token → "thay"
Bước 2: P(w | "Trí tuệ nhân tạo sẽ thay") → chọn token → "đổi"
Bước 3: P(w | "Trí tuệ nhân tạo sẽ thay đổi") → chọn token → "thế"
...
```

Vấn đề chính: **Cách chọn token tiếp theo** từ phân phối xác suất. Có nhiều chiến lược:

**Chiến lược 1 — Greedy Decoding:**

$$
w_t = \arg\max_{w} P_{\theta}(w \mid w_{1:t-1})
$$

Luôn chọn token có xác suất cao nhất. Đơn giản nhưng thường tạo ra văn bản lặp lại và thiếu sáng tạo.

**Chiến lược 2 — Beam Search (với $k$ beams):**
Duy trì $k$ chuỗi candidates song song, tại mỗi bước mở rộng tất cả candidates và giữ lại $k$ chuỗi có log-probability tổng cao nhất. Tốt hơn greedy nhưng vẫn có xu hướng tạo ra văn bản "an toàn" và nhàm chán.

**Chiến lược 3 — Temperature Sampling:**

$$
P_T(w_t) = \frac{\exp(\log P_{\theta}(w_t) / T)}{\sum_{w'} \exp(\log P_{\theta}(w') / T)}
$$

- $T < 1$: phân phối sắc nét hơn → conservative, deterministic hơn
- $T = 1$: phân phối gốc
- $T > 1$: phân phối phẳng hơn → creative, random hơn, nhưng có thể incoherent

**Chiến lược 4 — Top-k Sampling:**

$$
P_k(w_t) = P_{\theta}(w_t) \text{ nếu } w_t \in \text{Top-k tokens}, \quad 0 \text{ ngược lại}
$$

Chỉ sample từ $k$ tokens có xác suất cao nhất. Giảm khả năng sinh ra tokens rất hiếm và kỳ lạ.

**Chiến lược 5 — Nucleus Sampling / Top-p Sampling (Holtzman et al., 2020):**

$$
\mathcal{V}_p = \text{smallest set } V' \text{ s.t. } \sum_{w \in V'} P_{\theta}(w \mid w_{1:t-1}) \geq p
$$

Chọn **tập tokens nhỏ nhất** có tổng xác suất $\geq p$ (thường $p = 0.9$ hoặc $0.95$), sau đó sample từ tập này.

**Tại sao Top-p tốt hơn Top-k?** Top-k cố định $k$ bất kể phân phối: khi phân phối sharp (rõ ràng), $k=40$ vẫn lấy cả 40 tokens kể cả các tokens kém; khi phân phối flat (nhiều tokens tương đương), $k=40$ quá ít. Top-p adaptive: khi phân phối sharp → tập nhỏ; khi flat → tập lớn.

### 5.4 BPE Tokenization (Byte Pair Encoding)

GPT và hầu hết các mô hình OpenAI dùng **BPE (Byte Pair Encoding)** thay vì WordPiece.

**Thuật toán BPE:**

1. Bắt đầu với vocabulary là tập tất cả ký tự riêng lẻ.
2. Đếm tần suất tất cả các **cặp** ký tự/subwords liền kề trong corpus.
3. Merge cặp **phổ biến nhất** thành một symbol mới.
4. Cập nhật corpus với merge đã thực hiện.
5. Lặp lại bước 2–4 cho đến khi đạt target vocabulary size.

**Ví dụ BPE step-by-step:**

```
Corpus:  "low low low lowest newest newest new new"
Initial:  {l:1, o:1, w:3, e:5, s:2, t:1, n:4, ...}
Merge "e" + "w" → "ew"  (xuất hiện 5 lần: "new","new","newest","newest")
Merge "ew" + "s" → "ews" (xuất hiện 2 lần: "newest","newest")
...
Sau đủ merges: "lowest" → ["low", "est"], "newest" → ["new", "est"]
```

**GPT-2 dùng Byte-level BPE:** Encode mỗi ký tự như một byte (UTF-8) → vocabulary có thể đại diện cho **mọi chuỗi Unicode** mà không bao giờ gặp OOV token. Vocabulary size = 50,257 (GPT-2).

**So sánh WordPiece và BPE:**

|                           | WordPiece (BERT)    | BPE (GPT)                     |
| ------------------------- | ------------------- | ----------------------------- |
| **Merge criterion** | Maximize likelihood | Maximize frequency            |
| **OOV handling**    | [UNK] token         | Không có OOV (byte-level)   |
| **Vocab size**      | 30,000 (BERT)       | 50,257 (GPT-2)                |
| **Subword prefix**  | `##` prefix       | Không có prefix đặc biệt |
| **Tiếng Việt**    | Hoạt động tốt   | Hoạt động tốt             |

### 5.5 Fine-tuning GPT cho Downstream Tasks

Khác với BERT dùng [CLS] representation, GPT-1 fine-tune bằng cách thêm linear head trên token cuối cùng của input:

**Text Classification với GPT:**

```
Input: "câu đầu vào [EOS]"
GPT xử lý toàn bộ sequence
Output: h_T (hidden state của [EOS] — token cuối)

Head: h_T → Linear(d_model, num_classes) → Softmax
```

**GPT-3 và beyond — In-Context Learning:** Thay vì fine-tune, dùng prompt với ví dụ:

```
ZERO-SHOT:
"Classify sentiment: 'This movie is terrible.' → "

FEW-SHOT:
"Classify sentiment:
'I love this!' → positive
'This is awful.' → negative
'Best movie ever!' → positive
'Waste of time.' → negative
'Bộ phim này hay quá!' → "
```

---

## VI. SO SÁNH BERT VỚI GPT

| Tiêu chí                                               | BERT                                          | GPT (1/2/3)                             |
| -------------------------------------------------------- | --------------------------------------------- | --------------------------------------- |
| **Kiến trúc**                                    | Encoder-only Transformer                      | Decoder-only Transformer                |
| **Pre-training objective**                         | Masked LM (MLM) + NSP                         | Causal LM (CLM)                         |
| **Hướng xử lý ngữ cảnh**                     | Bidirectional — nhìn cả hai phía          | Unidirectional — chỉ nhìn sang trái |
| **Tokenization**                                   | WordPiece (vocab=30K)                         | BPE / Byte-level BPE (vocab=50K)        |
| **Token đặc biệt**                              | [CLS], [SEP], [MASK]                          | [EOS] (end of sequence)                 |
| **Max context length**                             | 512 tokens                                    | 512→1024→2048→128K                   |
| **Khả năng sinh văn bản**                      | ❌ Không tự nhiên (không phải objective) | ✅ Rất mạnh (native objective)        |
| **NLU tasks (classification, NER, QA extractive)** | ✅ Mạnh hơn do bidirectional                | ⚠️ Yếu hơn BERT                     |
| **NLG tasks (MT, summarization, dialogue)**        | ❌ Không phù hợp                           | ✅ Mạnh hơn                           |
| **Few-shot / Zero-shot**                           | ❌ Kém (cần fine-tune)                      | ✅ Xuất sắc với GPT-3+               |
| **Inference: per-token cost**                      | O(T) — encode full sequence                  | O(T) — sequential autoregressive       |
| **Fine-tuning paradigm**                           | Add classification head + fine-tune all       | Same hoặc prompting                    |
| **Representative models**                          | BERT, RoBERTa, ALBERT, DeBERTa, PhoBERT       | GPT-2, GPT-3, ChatGPT, LLaMA, Mistral   |
| **Năm ra đời**                                  | Tháng 10/2018                                | Tháng 6/2018                           |
| **Công ty**                                       | Google                                        | OpenAI                                  |

**Khi nào dùng BERT?**

- Cần classify document/sentence (sentiment, topic, intent)
- Cần tag tokens (NER, POS tagging)
- Cần extractive QA (tìm span trong passage)
- Resource hạn chế, cần fine-tune nhanh với ít data
- Cần biểu diễn câu cho downstream tasks (sentence embedding)

**Khi nào dùng GPT?**

- Cần sinh văn bản tự do (creative writing, dialogue, code generation)
- Cần few-shot/zero-shot performance (ít data fine-tuning)
- Cần abstractive summarization, MT
- Muốn dùng prompting thay fine-tuning
- Cần model đa năng cho nhiều tasks khác nhau

---

## VII. FINE-TUNING PRETRAINED MODELS

### 7.1 Classification — Sentiment Analysis

Input format: `[CLS] văn bản [SEP]`
Model: BERT + Linear(768, num_classes)
Prediction: softmax(W · h[CLS])

**Kỹ thuật quan trọng trong fine-tuning:**

**Learning Rate Warmup:** Bắt đầu với LR rất nhỏ, tăng dần trong vài trăm bước đầu, sau đó decay. Tránh "catastrophic forgetting" — overwrite quá mạnh knowledge từ pre-training trong bước đầu.

**Gradual Unfreezing (không phổ biến trong BERT nhưng hữu ích):** Fine-tune từ layer trên xuống layer dưới — layer trên adapt nhanh hơn.

**Layer-wise LR Decay:** Các layer thấp hơn dùng LR nhỏ hơn (đã học generic features, cần ít thay đổi hơn), các layer cao dùng LR lớn hơn (cần adapt nhiều hơn cho task cụ thể).

### 7.2 Named Entity Recognition — Token Classification

**Challenge với WordPiece:** Một word có thể bị split thành nhiều subwords. Ví dụ:

```
"Nguyễn Văn An" → ["Nguyễn", "Văn", "An"] (may mắn, không bị split)
"COVID-19"       → ["CO", "##VI", "##D", "-", "19"]
```

BIO tags gốc: `B-PER O O` cho "Nguyễn Văn An đến trường"

Với WordPiece, cần strategy xử lý:

- **First subword:** Chỉ predict tag tại subword đầu tiên của mỗi word, bỏ qua `##` tokens
- **Max pooling / Mean pooling:** Pool hidden states của tất cả subwords của một word

### 7.3 Question Answering

Như đã trình bày ở Phần 4.6: BERT đặc biệt hiệu quả cho extractive QA vì biểu diễn bidirectional cho phép câu hỏi và passage "cross-attend" nhau qua [SEP].

**BERT đạt 88.5 F1 trên SQuAD 1.1** (2018) — vượt human baseline lần đầu tiên trong lịch sử QA benchmark.

### 7.4 Text Similarity và Semantic Search

**Problem:** BERT encoder tạo ra biểu diễn [CLS] của một câu — nhưng biểu diễn này **không phù hợp trực tiếp** cho semantic similarity (cosine similarity giữa hai [CLS] vectors không tương quan tốt với semantic similarity).

**Giải pháp — Sentence-BERT (SBERT):** Fine-tune BERT với **siamese network** trên Natural Language Inference (NLI) data:

```
Sentence A → BERT → mean pool → u
Sentence B → BERT → mean pool → v

Similarity: cosine(u, v) hoặc |u - v| cho classification
```

Sau fine-tuning, cosine similarity giữa sentence embeddings tương quan cao với semantic similarity — cho phép semantic search hiệu quả.

---

## VIII. ZERO-SHOT, FEW-SHOT LEARNING

### 8.1 Khái niệm và Định nghĩa

**Zero-shot Learning:** Model thực hiện task **mà không cần bất kỳ labeled example nào** cho task đó. Chỉ dựa vào mô tả task trong prompt và kiến thức từ pre-training.

**Few-shot Learning:** Model thực hiện task với **rất ít labeled examples** (1–32 examples), thường được cung cấp trực tiếp trong prompt (không cần gradient update).

**In-Context Learning (ICL):** Cơ chế mà GPT-3 và các LLM lớn sử dụng — học từ ví dụ trong context mà **không update parameters**. Ví dụ trong prompt hoạt động như "implicit gradient signal" hướng dẫn model.

### 8.2 Ví dụ minh họa

**Zero-shot sentiment classification với GPT-3:**

```
Prompt: "The following is a sentiment classification task.
Classify the sentiment of the text as 'positive' or 'negative'.

Text: 'Bộ phim này thực sự xuất sắc, diễn xuất tuyệt vời!'
Sentiment: "

GPT-3 output: "positive"
```

Không cần bất kỳ labeled example nào — model hiểu task từ mô tả ngôn ngữ tự nhiên.

**Few-shot translation không cần fine-tune:**

```
Prompt: "Translate English to Vietnamese:
English: 'Hello, how are you?'
Vietnamese: 'Xin chào, bạn khỏe không?'

English: 'I love machine learning.'
Vietnamese: 'Tôi yêu học máy.'

English: 'The weather is beautiful today.'
Vietnamese: "

GPT output: "'Thời tiết hôm nay thật đẹp.'"
```

Chỉ với 2 ví dụ translation, GPT có thể thực hiện translation nhiều câu khác nhau mà không cần fine-tune MT dataset.

### 8.3 Tại sao Zero/Few-shot hoạt động với LLM lớn?

**Emergent abilities:** Khi scale model lên đủ lớn (GPT-3: 175B params), các khả năng mới **tự xuất hiện** mà không được training explicitly:

- Arithmetic reasoning (GPT-3 có thể làm toán)
- Code generation (đặc biệt mạnh với Codex và GPT-4)
- Logical inference
- Translation sang ngôn ngữ chưa thấy nhiều trong training

**Task recognition from context:** LLMs lớn đã thấy hàng tỷ ví dụ về "pattern matching" và "instruction following" trong pre-training corpus → có thể nhận diện task pattern từ prompt và áp dụng.

**Prompt engineering:** Cách viết prompt ảnh hưởng lớn đến kết quả. Chain-of-Thought (CoT) prompting: cung cấp reasoning steps trong ví dụ → model học cách "suy luận từng bước" thay vì đưa ra đáp án trực tiếp.

### 8.4 Ý nghĩa thực tiễn

**Cho nghiên cứu:** Zero/few-shot learning mở ra khả năng đánh giá model trên nhiều tasks mà không cần annotate data cho từng task — tiết kiệm chi phí annotation đáng kể.

**Cho ứng dụng:** Teams nhỏ không có data và compute lớn vẫn có thể xây dựng NLP applications bằng prompting API (GPT-3.5/4 via OpenAI API).

**Giới hạn:** Zero/few-shot thường kém hơn fine-tuned models khi có đủ labeled data. Cần cân nhắc trade-off: convenience (zero-shot) vs performance (fine-tuned).

---

## IX. HẠN CHẾ CỦA PRETRAINED LANGUAGE MODELS

### 9.1 Chi phí tính toán — Environmental và Financial Cost

**Pre-training cost:**

- BERT-Large: ~$7,000 USD trên cloud (2018)
- GPT-3 (175B): ~$4.6 triệu USD (2020)
- PaLM (540B): ước tính >$10 triệu USD

**Carbon footprint:** Training một LLM lớn thải ra lượng CO₂ tương đương nhiều chuyến bay xuyên Đại Tây Dương. Đây là mối quan ngại về sustainable AI.

**Inference cost:** GPT-4 ước tính tốn ~$0.003 per 1K tokens — với hàng triệu requests/ngày, chi phí trở nên rất đáng kể.

**Hệ quả thực tiễn:** Nghiên cứu deep learning trở nên khó tiếp cận với institutions không có compute budget lớn → tạo ra bất bình đẳng trong nghiên cứu.

### 9.2 Bias — Định kiến từ Training Data

**Nguồn gốc:** LLMs học từ internet text — internet phản ánh các định kiến của con người (gender bias, racial bias, political bias).

**Biểu hiện cụ thể:**

- BERT có xu hướng associate "doctor" với "he" và "nurse" với "she"
- GPT có thể sinh văn bản có nội dung phân biệt chủng tộc khi prompted phù hợp
- Mô hình tiếng Việt có thể reflect định kiến trong văn hóa Việt Nam

**Phát hiện bias:** Cider score, WEAT test (Word Embedding Association Test), probing tasks.

**Giải pháp:** Debiasing techniques (data filtering, adversarial training, RLHF), bias evaluation benchmarks, responsible AI guidelines.

### 9.3 Hallucination — Bịa đặt tự tin

**Định nghĩa:** LLMs có thể sinh ra **thông tin sai nhưng nghe có vẻ đúng** — tự tin về sự kiện không tồn tại, trích dẫn sai, số liệu sai.

**Ví dụ:**

- "Albert Einstein won the Nobel Prize for the theory of relativity." (Sai — ông được giải vì photoelectric effect)
- Sinh ra references cho papers không tồn tại (fabricated citations)
- Khi hỏi về sự kiện sau knowledge cutoff, model "bịa" thông tin

**Nguyên nhân:** LLMs tối ưu hóa language plausibility, không phải factual accuracy. Model học nói "những gì nghe tự nhiên" từ training data, không phải "những gì đúng."

**Giải pháp:** Retrieval-Augmented Generation (RAG), factual grounding, uncertainty quantification, RLHF với human feedback về accuracy.

### 9.4 Giới hạn độ dài ngữ cảnh (Context Window)

**Vấn đề quadratic complexity:** Như đã phân tích ở Buổi 6, Self-Attention có $O(T^2)$ memory → giới hạn context window.

| Model      | Context Length  |
| ---------- | --------------- |
| BERT       | 512 tokens      |
| GPT-2      | 1,024 tokens    |
| GPT-3      | 2,048 tokens    |
| GPT-4      | 8K–128K tokens |
| Claude 3   | 200K tokens     |
| Gemini 1.5 | 1M tokens       |

**Hệ quả:** Với BERT (512 tokens), không thể directly process documents dài (sách, bài báo dài). Cần chunking strategies.

**Giải pháp phát triển:** Flash Attention (giảm memory), Sparse Attention, RoPE (context extrapolation), Ring Attention (distributed attention).

### 9.5 Các hạn chế khác

**Knowledge cutoff:** LLM chỉ biết thông tin đến thời điểm training → outdated với sự kiện mới.

**Lack of grounding:** LLMs xử lý text thuần — không có perception thực (thị giác, thính giác) trừ khi được kết hợp với vision models.

**Reasoning limitations:** Dù impressive, LLMs vẫn gặp khó khăn với complex multi-step reasoning, mathematical proofs, causal reasoning.

---

## X. THỰC HÀNH TRÊN LỚP

> **Môi trường:** Google Colab (GPU recommended)
> **Cài đặt:** `pip install transformers datasets evaluate accelerate seqeval`

### Phần A: Fine-tune BERT cho Sentiment Analysis

```python
# ============================================================
# BUỔI 7 — THỰC HÀNH PHẦN A:
# FINE-TUNE BERT/DISTILBERT CHO SENTIMENT ANALYSIS
# Pipeline đầy đủ: Data → Tokenize → Model → Train → Evaluate
# ============================================================

import torch
import numpy as np
import random
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
import evaluate

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
print(f"PyTorch version: {torch.__version__}")
```

```python
# ============================================================
# BƯỚC 1: CHUẨN BỊ DỮ LIỆU TIẾNG VIỆT
# ============================================================

# Dataset sentiment đa dạng hơn (có thể mở rộng thêm)
train_texts = [
    "Bộ phim này thực sự tuyệt vời và cảm động, tôi đã khóc khi xem.",
    "Diễn xuất xuất sắc, kịch bản sâu sắc, hình ảnh đẹp không thể phê phán.",
    "Đây là một kiệt tác điện ảnh của thế kỷ, tôi rất ấn tượng.",
    "Câu chuyện ý nghĩa và nhân vật được xây dựng rất chân thực, xuất sắc.",
    "Âm nhạc hay, hình ảnh tuyệt đẹp, trải nghiệm xem phim khó quên.",
    "Phim hay nhất tôi từng xem, sẽ xem lại nhiều lần nữa trong tương lai.",
    "Cốt truyện sáng tạo độc đáo và đầy bất ngờ, giữ khán giả đến phút cuối.",
    "Tôi thực sự yêu bộ phim này, khuyên tất cả mọi người nên xem ngay.",
    "Diễn viên diễn tốt hết mình, tôi bị cuốn hút từ đầu đến cuối phim.",
    "Một tác phẩm điện ảnh đáng xem, không hổ danh giải thưởng lớn năm nay.",
    "Bộ phim này thật sự rất chán và nhàm, tôi đã ngủ gật giữa chừng.",
    "Diễn xuất kém cỏi, cốt truyện lỗi thời và hoàn toàn lãng phí thời gian.",
    "Thất vọng hoàn toàn, không xứng với số tiền bỏ ra để mua vé xem phim.",
    "Phim này dở tệ nhất từ trước đến nay, tôi hối tiếc khi đi xem.",
    "Kịch bản cẩu thả lỗi nặng và diễn viên diễn như gỗ vô hồn vô cảm.",
    "Không có gì đặc sắc cả, hoàn toàn là phim thương mại kém chất lượng.",
    "Tôi phải bỏ ra giữa chừng vì quá chán không thể chịu đựng được nữa.",
    "Một bộ phim thất bại về mọi mặt, không nên xem khi không muốn phí tiền.",
    "Câu chuyện vô nghĩa và thiếu logic, khán giả không thể hiểu đạo diễn muốn gì.",
    "Tệ nhất trong số các phim tôi từng xem, đừng bao giờ xem phim này.",
]
train_labels = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

test_texts = [
    "Phim hay và cảm động, tôi đã khóc khi xem cảnh kết thúc tuyệt đẹp.",
    "Rất tệ, không khuyên ai xem phim này dù được tặng vé miễn phí.",
    "Xuất sắc về mọi mặt, một trải nghiệm điện ảnh thực sự khó quên mãi.",
    "Nhàm chán từ đầu đến cuối, mất thời gian vô ích không học được gì.",
    "Bộ phim đẹp và ý nghĩa, xứng đáng là phim hay nhất năm của điện ảnh.",
    "Diễn viên diễn rất kém, tôi không thể tin được lại có phim tệ như vậy.",
]
test_labels = [1, 0, 1, 0, 1, 0]

# Tạo HuggingFace Dataset
raw_datasets = DatasetDict({
    'train': Dataset.from_dict({'text': train_texts, 'label': train_labels}),
    'test':  Dataset.from_dict({'text': test_texts,  'label': test_labels}),
})

print(f"Dataset:\n{raw_datasets}")
print(f"\nMẫu example:")
for i in range(3):
    example = raw_datasets['train'][i]
    label_name = "POSITIVE" if example['label'] == 1 else "NEGATIVE"
    print(f"  [{label_name}] {example['text'][:60]}...")
```

```python
# ============================================================
# BƯỚC 2: TOKENIZATION
# ============================================================

# DistilBERT: phiên bản nhẹ hơn BERT (40% ít params, 60% tốc độ)
# Dùng distilbert-base-multilingual-cased cho tiếng Việt
MODEL_NAME = "distilbert-base-multilingual-cased"

print(f"\nLoading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Khám phá tokenizer
sample = "Tôi yêu học sâu và trí tuệ nhân tạo rất nhiều!"
encoding = tokenizer(sample)
tokens   = tokenizer.convert_ids_to_tokens(encoding['input_ids'])
print(f"\nVí dụ tokenization:")
print(f"  Text:   '{sample}'")
print(f"  Tokens: {tokens}")
print(f"  IDs:    {encoding['input_ids']}")
print(f"\nSpecial tokens:")
print(f"  [CLS] id: {tokenizer.cls_token_id}")
print(f"  [SEP] id: {tokenizer.sep_token_id}")
print(f"  [MASK] id: {tokenizer.mask_token_id}")
print(f"  Vocab size: {tokenizer.vocab_size:,}")


def tokenize_function(examples):
    """
    Tokenize batch of texts.
    truncation=True: cắt nếu > max_length
    padding=False: sẽ pad dynamically trong DataCollator
    """
    return tokenizer(
        examples['text'],
        truncation=True,
        max_length=128,
        padding=False,    # Dynamic padding — hiệu quả hơn fixed padding
    )


# Áp dụng tokenization song song (batched=True)
tokenized_datasets = raw_datasets.map(
    tokenize_function,
    batched=True,
    desc="Tokenizing"
)
print(f"\nTokenized dataset:")
print(tokenized_datasets)
print(f"\nFeatures: {tokenized_datasets['train'].features}")
```

```python
# ============================================================
# BƯỚC 3: LOAD MODEL VÀ ĐỊNH NGHĨA METRICS
# ============================================================

# Load pre-trained model với classification head
# num_labels=2: Binary classification (positive/negative)
print(f"\nLoading model: {MODEL_NAME}")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1},
)

# In thông tin model
total_params    = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters()
                       if p.requires_grad)
print(f"\nModel info:")
print(f"  Total params:     {total_params:,}")
print(f"  Trainable params: {trainable_params:,}")
print(f"  Classification head: {model.classifier}")

# Định nghĩa metrics
accuracy_metric = evaluate.load("accuracy")
f1_metric       = evaluate.load("f1")


def compute_metrics(eval_pred):
    """Tính accuracy và F1 score."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_metric.compute(
        predictions=predictions, references=labels
    )['accuracy']
    f1 = f1_metric.compute(
        predictions=predictions, references=labels, average='macro'
    )['f1']
    return {'accuracy': accuracy, 'f1': f1}
```

```python
# ============================================================
# BƯỚC 4: TRAINING VỚI HUGGINGFACE TRAINER
# ============================================================

# Data collator: tự động pad sequences trong batch về cùng độ dài
# Dynamic padding tiết kiệm compute hơn fixed padding
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Training arguments
training_args = TrainingArguments(
    output_dir="./sentiment_bert",

    # Training hyperparameters
    num_train_epochs=5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,
    learning_rate=3e-5,           # Typical BERT fine-tuning LR
    weight_decay=0.01,            # L2 regularization
    warmup_ratio=0.1,             # 10% steps đầu warmup LR
    lr_scheduler_type="linear",   # Linear decay sau warmup

    # Evaluation
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    # Logging
    logging_dir="./logs",
    logging_strategy="epoch",
    report_to="none",             # Tắt W&B

    # Mixed precision (nhanh hơn trên GPU)
    fp16=torch.cuda.is_available(),

    # Seed
    seed=SEED,
)

# Tạo Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['test'],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

print("\nBắt đầu fine-tuning DistilBERT...")
print("="*55)
train_result = trainer.train()

print(f"\nKết quả training:")
print(f"  Training loss: {train_result.training_loss:.4f}")
print(f"  Training time: {train_result.metrics['train_runtime']:.1f}s")
```

```python
# ============================================================
# BƯỚC 5: ĐÁNH GIÁ VÀ PHÂN TÍCH CHI TIẾT
# ============================================================

# Final evaluation
print("\nĐánh giá trên test set:")
eval_results = trainer.evaluate()
print(f"  Eval Loss:     {eval_results['eval_loss']:.4f}")
print(f"  Accuracy:      {eval_results['eval_accuracy']:.4f}")
print(f"  F1 Score:      {eval_results['eval_f1']:.4f}")

# Chi tiết predictions
predictions_output = trainer.predict(tokenized_datasets['test'])
logits     = predictions_output.predictions
true_labels = predictions_output.label_ids
pred_labels = np.argmax(logits, axis=-1)

# In chi tiết từng sample
label_map = {0: "NEG", 1: "POS"}
print(f"\n{'='*65}")
print("CHI TIẾT PREDICTIONS:")
print(f"{'='*65}")
print(f"{'Text':40s} {'True':5s} {'Pred':5s} {'Conf':8s} {'OK':3s}")
print("-"*65)

softmax = torch.nn.Softmax(dim=-1)
for i, (text, true, pred) in enumerate(
        zip(test_texts, true_labels, pred_labels)):
    probs      = softmax(torch.tensor(logits[i])).numpy()
    confidence = probs[pred]
    correct    = "✓" if true == pred else "✗"
    print(f"{text[:38]:40s} {label_map[true]:5s} {label_map[pred]:5s} "
          f"{confidence:7.1%} {correct:3s}")
```

```python
# ============================================================
# BƯỚC 6: INFERENCE PIPELINE — SỬ DỤNG MODEL ĐÃ TRAIN
# ============================================================

from transformers import pipeline

# Tạo pipeline từ model đã fine-tune
sentiment_pipeline = pipeline(
    "text-classification",
    model=trainer.model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1,
)

# Test với câu mới
new_texts = [
    "Bộ phim tuyệt vời nhất mà tôi từng được xem trong đời!",
    "Dở tệ, không nên xem, lãng phí tiền và thời gian vô ích.",
    "Phim ổn, không hay cũng không dở, xem cho qua thời gian.",  # Ambiguous case
    "Kịch bản thông minh, diễn xuất xuất sắc, âm nhạc hay tuyệt.",
    "Tôi chưa bao giờ xem một bộ phim tệ đến như thế này.",
]

print(f"\n{'='*60}")
print("INFERENCE VỚI PIPELINE:")
print(f"{'='*60}")
for text in new_texts:
    result = sentiment_pipeline(text, truncation=True)[0]
    label  = "POSITIVE 😊" if result['label'] == 'POSITIVE' else "NEGATIVE 😞"
    score  = result['score']
    print(f"\n  Input: '{text}'")
    print(f"  → {label} (confidence: {score:.1%})")
```

### Phần B: GPT-2 Text Generation

```python
# ============================================================
# BUỔI 7 — THỰC HÀNH PHẦN B: GPT-2 TEXT GENERATION
# Minh họa Causal LM và các sampling strategies
# ============================================================

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

print("Phần B: GPT-2 Text Generation")
print("="*55)

# Load GPT-2 nhỏ nhất (117M params) — đủ để demo
GPT_MODEL = "gpt2"   # Hoặc "gpt2-medium", "gpt2-large"
print(f"Loading: {GPT_MODEL}")

gpt_tokenizer = AutoTokenizer.from_pretrained(GPT_MODEL)
gpt_model     = AutoModelForCausalLM.from_pretrained(GPT_MODEL)
gpt_model     = gpt_model.eval()

if torch.cuda.is_available():
    gpt_model = gpt_model.cuda()

gpt_params = sum(p.numel() for p in gpt_model.parameters())
print(f"Parameters: {gpt_params:,}")
print(f"Context length: {gpt_model.config.n_ctx} tokens")
```

```python
# ============================================================
# SO SÁNH CÁC DECODING STRATEGIES
# ============================================================

def generate_text(prompt: str, strategy: str, max_new_tokens=80,
                  **kwargs) -> str:
    """
    Generate text từ prompt với strategy được chỉ định.
    """
    inputs = gpt_tokenizer(prompt, return_tensors='pt')
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    prompt_len = inputs['input_ids'].shape[1]

    with torch.no_grad():
        if strategy == "greedy":
            outputs = gpt_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,           # Greedy
                pad_token_id=gpt_tokenizer.eos_token_id,
            )
        elif strategy == "beam":
            outputs = gpt_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=kwargs.get('num_beams', 5),
                early_stopping=True,
                no_repeat_ngram_size=2,    # Tránh lặp lại n-gram
                pad_token_id=gpt_tokenizer.eos_token_id,
            )
        elif strategy == "temperature":
            outputs = gpt_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=kwargs.get('temperature', 1.0),
                pad_token_id=gpt_tokenizer.eos_token_id,
            )
        elif strategy == "top_k":
            outputs = gpt_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_k=kwargs.get('top_k', 40),
                temperature=kwargs.get('temperature', 1.0),
                pad_token_id=gpt_tokenizer.eos_token_id,
            )
        elif strategy == "top_p":
            outputs = gpt_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_p=kwargs.get('top_p', 0.9),
                temperature=kwargs.get('temperature', 1.0),
                pad_token_id=gpt_tokenizer.eos_token_id,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    # Decode chỉ phần generated (bỏ prompt)
    generated_ids = outputs[0][prompt_len:]
    return gpt_tokenizer.decode(generated_ids, skip_special_tokens=True)


# Prompt để test
PROMPT = "Artificial intelligence will change the world by"

print(f"\nPrompt: '{PROMPT}'")
print("="*65)

strategies = [
    ("Greedy",              "greedy", {}),
    ("Beam Search (k=5)",   "beam",   {"num_beams": 5}),
    ("Temperature T=0.7",   "temperature", {"temperature": 0.7}),
    ("Temperature T=1.5",   "temperature", {"temperature": 1.5}),
    ("Top-k (k=40)",        "top_k",  {"top_k": 40, "temperature": 1.0}),
    ("Top-p (p=0.9)",       "top_p",  {"top_p": 0.9, "temperature": 1.0}),
]

for name, strategy, params in strategies:
    generated = generate_text(PROMPT, strategy, max_new_tokens=50, **params)
    print(f"\n[{name}]")
    print(f"  {generated.strip()}")
```

```python
# ============================================================
# PHÂN TÍCH PROBABILITY DISTRIBUTION TẠI MỖI BƯỚC
# ============================================================

def show_token_probabilities(prompt: str, top_n: int = 10):
    """
    Hiển thị phân phối xác suất của token tiếp theo.
    Minh họa Causal LM prediction.
    """
    inputs = gpt_tokenizer(prompt, return_tensors='pt')
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = gpt_model(**inputs)
        logits  = outputs.logits[:, -1, :]  # Lấy logits của vị trí cuối cùng

    # Softmax để có xác suất
    probs = torch.nn.functional.softmax(logits, dim=-1)
    top_probs, top_ids = torch.topk(probs[0], top_n)

    print(f"\nPrompt: '{prompt}'")
    print(f"Top-{top_n} next token predictions:")
    print(f"{'Token':20s} {'Probability':12s} {'Bar':20s}")
    print("-"*55)
    for prob, token_id in zip(top_probs, top_ids):
        token = gpt_tokenizer.decode([token_id.item()])
        bar = "█" * int(prob.item() * 100)
        print(f"  '{token:18s}'  {prob.item():10.4f}  {bar}")

    # Entropy của phân phối
    import math
    entropy = -sum(p * math.log(p + 1e-10)
                   for p in top_probs.cpu().numpy())
    print(f"\n  Entropy (top-{top_n}): {entropy:.3f} nats")
    print(f"  (Entropy cao = phân phối flat = nhiều lựa chọn tốt)")


# Demo: các prompt khác nhau cho phân phối khác nhau
prompts_to_analyze = [
    "The capital of France is",         # Rất rõ ràng → entropy thấp
    "She went to the",                  # Nhiều lựa chọn → entropy cao
    "The neural network was trained",   # Ngữ cảnh kỹ thuật
]

for p in prompts_to_analyze:
    show_token_probabilities(p, top_n=8)
    print()
```

```python
# ============================================================
# PHÂN TÍCH: SO SÁNH BERT vs GPT EMBEDDINGS
# ============================================================

from transformers import AutoModel
import torch
import torch.nn.functional as F

def get_bert_embedding(text: str, bert_tokenizer, bert_model) -> torch.Tensor:
    """Lấy [CLS] embedding từ BERT."""
    inputs = bert_tokenizer(text, return_tensors='pt',
                            truncation=True, max_length=128)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    return outputs.last_hidden_state[:, 0, :]  # [CLS] token

def cosine_similarity_matrix(embeddings, texts):
    """Tính và in ma trận cosine similarity."""
    n = len(embeddings)
    print(f"\n{'':30s}", end="")
    for t in texts:
        print(f"{t[:12]:>15s}", end="")
    print()

    for i, t_i in enumerate(texts):
        print(f"{t_i[:28]:30s}", end="")
        for j, t_j in enumerate(texts):
            sim = F.cosine_similarity(embeddings[i], embeddings[j]).item()
            print(f"{sim:15.3f}", end="")
        print()


# Load BERT encoder (chỉ encoder, không có classifier head)
bert_encoder_name = "distilbert-base-multilingual-cased"
bert_encoder_tok  = AutoTokenizer.from_pretrained(bert_encoder_name)
bert_encoder_model = AutoModel.from_pretrained(bert_encoder_name).eval()

# Các câu để so sánh
test_sentences = [
    "The bank by the river",     # Bank = bờ sông
    "The financial bank",         # Bank = ngân hàng
    "The river flows slowly",     # Liên quan bờ sông
    "Money and finance",          # Liên quan ngân hàng
]

print("\nSo sánh BERT embeddings (cosine similarity):")
print("BERT là bidirectional → phân biệt được ngữ cảnh 'bank'")

embeddings = [
    get_bert_embedding(s, bert_encoder_tok, bert_encoder_model)
    for s in test_sentences
]

cosine_similarity_matrix(embeddings, test_sentences)
print("\nNhận xét:")
print("  - 'bank by river' ↔ 'river flows': similarity CAO → cùng nghĩa bờ sông")
print("  - 'financial bank' ↔ 'money finance': similarity CAO → cùng nghĩa tài chính")
print("  - 'bank by river' ↔ 'financial bank': similarity THẤP hơn → BERT phân biệt ngữ nghĩa!")
```

---

## XI. VAI TRÒ CỦA PRETRAINED MODELS TRONG SỰ PHÁT TRIỂN CỦA LLMs

### 11.1 Từ BERT/GPT đến Large Language Models

BERT và GPT-1 (2018) chứng minh rằng **pre-training + fine-tuning** là một paradigm mạnh mẽ. Những năm sau đó chứng kiến một cuộc chạy đua về **scale**:

**Scaling Hypothesis (Kaplan et al., 2020):** Hiệu năng của LLM cải thiện theo **power law** khi tăng model size, dataset size, và compute — không có dấu hiệu plateau rõ ràng trong phạm vi đã được thử nghiệm. Đây là động lực để build ngày càng lớn hơn.

$$
\text{Loss} \propto \left(\frac{N}{N_c}\right)^{-\alpha_N}, \quad \text{Loss} \propto \left(\frac{D}{D_c}\right)^{-\alpha_D}
$$

Trong đó $N$ = tham số, $D$ = tokens, $\alpha_N \approx 0.076$, $\alpha_D \approx 0.095$.

### 11.2 Các bước tiến từ 2019 đến nay

**2019 — Cải tiến BERT:**

- **RoBERTa:** Training BERT lâu hơn, data lớn hơn, bỏ NSP → +3% trên nhiều benchmarks
- **ALBERT:** Chia sẻ tham số giữa layers, factorized embedding → nhỏ hơn, nhanh hơn
- **DistilBERT:** Knowledge distillation từ BERT-Base → 40% ít tham số, 97% performance

**2019–2020 — Encoder-Decoder Pre-training:**

- **T5 (Text-to-Text Transfer Transformer):** Chuyển tất cả tasks thành text-to-text, 11B params
- **BART:** Denoising Autoencoder pre-training, mạnh cho summarization và generation

**2020 — GPT-3 và In-Context Learning:**

- 175B params — quantum leap về scale
- **Emergent abilities:** Few-shot, zero-shot, chain-of-thought reasoning
- Không cần fine-tune cho nhiều tasks — prompting thay thế

**2021–2022 — Instruction Tuning và RLHF:**

- **InstructGPT:** Fine-tune GPT-3 với Reinforcement Learning from Human Feedback (RLHF) → model "helpful, harmless, and honest"
- **ChatGPT (2022):** InstructGPT + dialogue → conversational AI đột phá

**2023 trở đi — Open Source LLMs:**

- **LLaMA (Meta):** Open-source, efficient, 7B–65B → democratize LLM research
- **Mistral, Gemma, Phi:** Efficient small models với performance gần LLM lớn
- **Multimodal LLMs:** GPT-4V, LLaVA — text + vision

### 11.3 Hai nhánh phát triển từ BERT và GPT

```
                        BERT (2018)
                    [Encoder-only, MLM]
                           │
              ┌────────────┼────────────┐
              │            │            │
         RoBERTa      DistilBERT    ALBERT
         (2019)        (2019)       (2019)
              │            │            │
          DeBERTa      ELECTRA      XLNet
          (2020)        (2019)      (2019)
              │
          PhoBERT (Vietnamese)
          mBERT, XLM-R (Multilingual)
      
  → Tốt cho: Classification, NER, QA, Similarity


                        GPT (2018)
                   [Decoder-only, CLM]
                           │
              ┌────────────┼────────────┐
              │            │            │
            GPT-2         T5          BART
            (2019)       (2020)       (2019)
              │
            GPT-3 (175B, 2020) ← Emergent capabilities
              │
         InstructGPT (2022) ← RLHF alignment
              │
           ChatGPT (2022) ← Conversational
              │
           GPT-4 (2023) ← Multimodal
              │
      LLaMA → Mistral → Gemma...
      (Open source ecosystem)
  
  → Tốt cho: Generation, Dialogue, Zero/few-shot
```

### 11.4 Cầu nối sang Buổi 8

**Buổi 8** sẽ đi vào chi tiết **Large Language Models** hiện đại:

1. **Instruction Tuning và RLHF:** Làm thế nào để biến language model thành assistant hữu ích và an toàn.
2. **Efficient Fine-tuning:** LoRA, Adapters, Prompt Tuning — fine-tune LLM lớn với rất ít tham số.
3. **Retrieval-Augmented Generation (RAG):** Kết hợp LLM với external knowledge để giảm hallucination.
4. **Vietnamese NLP:** PhoBERT, ViT5, và các mô hình chuyên biệt cho tiếng Việt.
5. **LLM Evaluation:** BLEU, ROUGE, BERTScore, và human evaluation.

> **Kết luận Phần XI:** BERT và GPT không chỉ là hai mô hình — chúng là hai **triết lý** về how to build language AI: BERT đại diện cho "understanding first" (encode toàn bộ context trước khi decide), GPT đại diện cho "generation as understanding" (predict next token is sufficient for all tasks). Cả hai triết lý đều đúng và bổ sung cho nhau, dẫn đến landscape LLM phong phú như ngày nay.

---

## XII. CÂU HỎI THẢO LUẬN TRÊN LỚP

**Câu 1 — Về MLM 80/10/10 Strategy:**

Tại sao BERT dùng 80/10/10 strategy cho masking thay vì đơn giản là mask 100% về [MASK] token? Phân tích từng phần: (a) 80% → [MASK]: mục đích chính. (b) 10% → random word: tại sao giúp model học tốt hơn? (c) 10% → unchanged: tại sao giúp model học biểu diễn tốt tại mọi vị trí? Hãy thiết kế một experiment để test xem strategy 100%→[MASK] có thực sự kém hơn không.

**Câu 2 — Về Bidirectionality:**

BERT Encoder xử lý bidirectional nhưng tại sao không thể dùng BERT trực tiếp cho text generation? Khi sinh từ thứ $t$, model cần gì mà BERT không cung cấp? Nếu muốn dùng BERT cho generation, cần thay đổi gì trong kiến trúc? So sánh với cách GPT-2 giải quyết vấn đề này.

**Câu 3 — Về In-Context Learning:**

GPT-3 với 175B params có thể thực hiện few-shot translation chỉ với 2–3 examples trong prompt, mà không cần update bất kỳ parameter nào. Đây có phải là "learning" thực sự không? Phân biệt "in-context learning" (ICL) với "gradient-based learning" về mặt cơ chế. Nếu GPT-3 "không học" trong ICL, tại sao nó lại tốt hơn khi có nhiều examples hơn?

**Câu 4 — Về Hallucination:**

Tại sao LLMs "hallucinate" — sinh ra thông tin sai với độ tự tin cao? Phân tích từ góc nhìn training objective: nếu model chỉ được train để maximize $P(w_t \mid w_{1:t-1})$ (language plausibility), có cơ chế nào reward/penalize factual accuracy không? Làm thế nào RLHF giúp giảm hallucination? Và tại sao không thể loại bỏ hoàn toàn?

**Câu 5 — Về Bias:**

Một công ty muốn deploy BERT-based model để screen CVs (hồ sơ xin việc) — phân loại CV là "promising" hay "not promising." Liệt kê ít nhất 3 loại bias có thể có trong model này từ: (a) pre-training data, (b) fine-tuning data, (c) label collection process. Đề xuất ít nhất 2 kỹ thuật để detect bias và 2 kỹ thuật để mitigate. Bias hoàn toàn có thể loại bỏ không?

---

## XIII. BÀI TẬP VỀ NHÀ

### 13.1 Bài tập lý thuyết

**Bài 1 (2 điểm) — Phân tích toán học MLM:**

Một câu tiếng Việt: "Hôm nay **học** sinh đến **trường** rất đúng **giờ**."

15% tokens được mask. Giả sử 3 tokens được chọn: "học", "trường", "giờ".

(a) Theo strategy 80/10/10, viết ra 3 phiên bản có thể của input sentence sau masking (mỗi token được xử lý độc lập).

(b) Viết công thức loss $\mathcal{L}_{\text{MLM}}$ cụ thể cho câu này với vocabulary $V = \{\text{học, trường, giờ, ...}\}$.

(c) Tại sao MLM chỉ tính loss tại 15% tokens thay vì 100%? Nếu tính loss tại 100% tokens, objective sẽ trở thành gì? Đây có phải là bad idea không?

(d) **MLM vs CLM về sample efficiency:** Nếu corpus có $N$ tokens, MLM tính gradient trên $0.15N$ predictions/epoch còn CLM tính trên $N$ predictions/epoch. Tính số epochs cần thiết để CLM và MLM có cùng số tổng predictions, biết MLM cần 40 epochs để converge còn CLM cần 10 epochs.

---

**Bài 2 (2 điểm) — Phân tích kiến trúc BERT vs GPT:**

(a) BERT-Base có 12 layers, hidden size 768, 12 attention heads. GPT-2 Medium có 24 layers, hidden size 1024, 16 attention heads. Tính chính xác:

- Số tham số của một Encoder Layer trong BERT-Base (bao gồm MHA + FFN với $d_{ff} = 3072$, cộng LayerNorm)
- Tổng số tham số của BERT-Base (không tính embedding layer)
- Tương tự cho GPT-2 Medium (mỗi Decoder Layer, $d_{ff} = 4096$)

(b) BERT có Segment Embeddings, GPT không. Tại sao GPT không cần Segment Embeddings? Điều này có hạn chế gì với GPT khi xử lý bài toán cần phân biệt hai câu (như NLI)?

(c) Giải thích tại sao [CLS] token của BERT trở thành aggregate sequence representation sau fine-tuning, mặc dù trong pre-training MLM, [CLS] không được mask và không trực tiếp tham gia vào MLM loss.

---

**Bài 3 (1 điểm) — Phân tích paper gốc:**

Đọc Sections 1, 3, và 4 của paper "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (Devlin et al., 2019). Trả lời:

(a) Tác giả phân biệt "feature-based" và "fine-tuning" approaches như thế nào? Ví dụ về hai approaches này là gì?

(b) Theo Table 1 trong paper, BERT-Large có bao nhiêu tham số? Con số này đến từ đâu (tính approximate)?

(c) Theo Table 4 (GLUE results), BERT-Large cải thiện so với model tốt nhất trước đó (best published at the time) bao nhiêu điểm trên GLUE average? Task nào được cải thiện nhiều nhất?

---

### 13.2 Bài tập lập trình

**Bài 4 (3 điểm) — Fine-tune PhoBERT cho Vietnamese NLP:**

**PhoBERT** (Nguyen & Nguyen, 2020) là BERT pre-trained trên corpus tiếng Việt lớn (20GB văn bản).

(a) **NER với PhoBERT:**

```python
# Model: "vinai/phobert-base" (cần cài: pip install transformers)
# Task: NER với VLSP2016 hoặc dataset tự tạo
# Yêu cầu: BIO tagging, token classification, report F1 per entity type
```

Thu thập ít nhất 50 câu tiếng Việt với NER annotations (PER, ORG, LOC), fine-tune PhoBERT, báo cáo F1 score per entity type và overall.

(b) **So sánh PhoBERT vs mBERT:**

Fine-tune cả hai models trên cùng task và dataset. Tạo bảng so sánh:

- Accuracy / F1 score
- Training time per epoch
- Inference time per sample
- Số tham số
- Kết luận: khi nào dùng PhoBERT, khi nào dùng mBERT?

(c) **Analyze Attention Patterns của PhoBERT:**

Visualize attention weights của PhoBERT trên câu tiếng Việt có coreference:

```
"Anh Nam đến trường. Anh ấy học rất chăm chỉ."
```

Kiểm tra xem PhoBERT có học coreference resolution không (attention từ "ấy" đến "Nam").

---

**Bài 5 (2 điểm) — Prompt Engineering với GPT-2:**

(a) **Implement Perplexity Evaluator:**

```python
def compute_perplexity(text: str, model, tokenizer) -> float:
    """
    Tính perplexity của một đoạn text.
    PPL = exp(-1/T * sum(log P(w_t | w_<t)))
    """
    ...
```

Tính perplexity của 10 câu tiếng Anh "tự nhiên" và 10 câu "kỳ lạ" (sai ngữ pháp hoặc vô nghĩa). Vẽ histogram so sánh. Perplexity có phân biệt tốt không?

(b) **Temperature Exploration:**

Với prompt cố định "The future of AI is", generate 5 đoạn văn với temperatures $T \in \{0.3, 0.7, 1.0, 1.3, 1.8\}$. Tính perplexity và lexical diversity (ratio of unique tokens to total tokens) của output. Vẽ đồ thị $T$ vs perplexity và $T$ vs diversity. Nhận xét về trade-off.

---

### 13.3 Câu hỏi mở mang tính nghiên cứu

**Câu hỏi 1 — ELECTRA vs BERT:**

**ELECTRA** (Clark et al., 2020) đề xuất một pre-training objective hoàn toàn mới: thay vì MLM (predict masked tokens), ELECTRA dùng **replaced token detection** — một small generator sinh tokens để thay thế vài tokens trong câu, và discriminator phải phát hiện token nào là "fake" (replaced) vs "real".

Tìm hiểu: (a) Tại sao replaced token detection hiệu quả hơn MLM về mặt sample efficiency? (b) ELECTRA-Small (14M params) đạt performance tốt hơn BERT-Base (110M params) trên GLUE — tại sao? (c) Có nhược điểm gì của ELECTRA so với BERT không?

**Câu hỏi 2 — Constitutional AI và RLHF:**

ChatGPT sử dụng **RLHF (Reinforcement Learning from Human Feedback)** để align GPT-3.5 với human values. Tìm hiểu: (a) Pipeline RLHF gồm những giai đoạn nào? Reward model được train như thế nào? (b) **Constitutional AI** (Anthropic, 2022) đề xuất gì để scale RLHF mà không cần nhiều human feedback? (c) Tại sao RLHF có thể dẫn đến **reward hacking** — và làm thế nào để giảm thiểu?

---

## XIV. TÀI LIỆU THAM KHẢO

### 14.1 Paper gốc về BERT, GPT và các mô hình quan trọng

1. **Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019).** BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT 2019*, 4171–4186. — **Paper gốc của BERT**. Bắt buộc đọc toàn bộ Sections 1–4. Được trích dẫn >80,000 lần.
2. **Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018).** Improving language understanding by generative pre-training. *OpenAI Blog*. — **Paper gốc GPT-1**. Ngắn hơn BERT (12 trang), đọc toàn bộ.
3. **Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019).** Language models are unsupervised multitask learners. *OpenAI Blog*. — **GPT-2**. Đặc biệt đọc Section về zero-shot task performance.
4. **Brown, T. B., et al. (2020).** Language models are few-shot learners. *NeurIPS 2020*. — **GPT-3**. Sections 2–4 về few-shot learning và emergent abilities. Được trích dẫn >20,000 lần chỉ sau 3 năm.
5. **Liu, Y., et al. (2019).** RoBERTa: A robustly optimized BERT pretraining approach. *arXiv:1907.11692*. — Chỉ ra NSP không cần thiết, MLM với more data và longer training đủ.
6. **Nguyen, D. Q., & Nguyen, A. T. (2020).** PhoBERT: Pre-trained language models for Vietnamese. *EMNLP Findings 2020*. — **PhoBERT** — BERT cho tiếng Việt. Đặc biệt quan trọng cho ứng dụng NLP tiếng Việt.
7. **Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019).** DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *NeurIPS EMC² Workshop 2019*. — Knowledge distillation cho BERT — dùng trong thực hành Phần A.
8. **Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020).** The curious case of neural text degeneration. *ICLR 2020*. — Paper gốc của **Top-p (Nucleus) Sampling** — phân tích vì sao greedy và beam search generate degenerate text.
9. **Ouyang, L., et al. (2022).** Training language models to follow instructions with human feedback. *NeurIPS 2022*. — **InstructGPT** — RLHF cho language model alignment, precursor của ChatGPT.

### 14.2 Sách giáo khoa

1. **Jurafsky, D., & Martin, J. H. (2023).** *Speech and Language Processing* (3rd ed. draft). Tại [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3).
2. **Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023).** *Dive into Deep Learning* (d2l.ai). **Chapter 15** (Natural Language Processing: Pretraining) và **Chapter 16** (Natural Language Processing: Applications). Code examples đầy đủ với PyTorch. Tại [d2l.ai](https://d2l.ai).
3. **Tunstall, L., Von Werra, L., & Wolf, T. (2022).** *Natural Language Processing with Transformers* (O'Reilly). Cuốn sách thực hành nhất về HuggingFace Transformers — từ fine-tuning BERT đến GPT-2 generation đến LLMs hiện đại. Code tại [github.com/nlp-with-transformers/notebooks](https://github.com/nlp-with-transformers/notebooks).

### 14.3 Nguồn học tập chất lượng cao

1. **The Illustrated BERT, ELMo, and co.** — Jay Alammar (2018). Animation trực quan nhất về BERT — biểu diễn [CLS], input formatting, fine-tuning cho từng task. **Đọc bắt buộc trước buổi học.** Tại [jalammar.github.io/illustrated-bert](http://jalammar.github.io/illustrated-bert).
2. **HuggingFace Course** — Course miễn phí về NLP với HuggingFace Transformers. Tại [huggingface.co/learn/nlp-course](https://huggingface.co/learn/nlp-course).
3. **Stanford CS224N — Lecture 10:** "Pretraining." Video và notes về BERT, GPT, và fine-tuning. Tại [web.stanford.edu/class/cs224n](http://web.stanford.edu/class/cs224n).
4. **VinAI Research** — Papers và pre-trained models cho tiếng Việt: PhoBERT, PhoNLP, ViT5. Tại [github.com/VinAIResearch](https://github.com/VinAIResearch).

---

*Bài giảng Buổi 7 - Kết thúc*

---

**© Tài liệu giảng dạy học phần "Deep Learning trong NLP"**
*Vui lòng không phân phối ngoài phạm vi lớp học mà không có sự đồng ý của giảng viên.*
