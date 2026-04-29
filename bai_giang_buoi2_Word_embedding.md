# BÀI GIẢNG BUỔI 2: WORD EMBEDDING

**Học phần:** Deep Learning trong NLP
**Buổi trước:** Buổi 1 — Tổng quan Deep Learning trong NLP, kiến trúc cơ bản, pipeline hiện đại

---

## I. MỤC TIÊU BÀI HỌC

Sau khi hoàn thành buổi học này, sinh viên sẽ đạt được:

### 1.1 Về kiến thức

1. **Phân tích** được những hạn chế cốt lõi của biểu diễn từ rời rạc (one-hot encoding, bag-of-words) và lý giải tại sao chúng không phù hợp cho các bài toán ngữ nghĩa hiện đại.
2. **Giải thích** được khái niệm Word Embedding và distributed representation — bao gồm bản chất hình học, ý nghĩa của semantic space, và nguyên lý cosine similarity.
3. **Trình bày** được cơ chế huấn luyện của ba kiến trúc embedding phổ biến nhất: Word2Vec (CBOW & Skip-gram), GloVe, và FastText — bao gồm công thức xác suất, hàm loss, và chiến lược tối ưu (Negative Sampling).
4. **Phân biệt** được ưu và nhược điểm của từng phương pháp, từ đó biết cách lựa chọn phù hợp với bài toán và ngôn ngữ cụ thể.
5. **Mô tả** được các phương pháp đánh giá embedding (intrinsic và extrinsic) và hiểu giới hạn của từng loại đánh giá.

### 1.2 Về kỹ năng

1. Huấn luyện mô hình Word2Vec trên corpus thực tế sử dụng thư viện `gensim`.
2. Truy vấn các từ gần nhất theo cosine similarity và kiểm chứng analogy tasks.
3. Trực quan hóa embedding space bằng PCA và t-SNE để phân tích cấu trúc ngữ nghĩa.
4. Tích hợp pre-trained word embeddings vào mô hình phân loại văn bản với PyTorch.

### 1.3 Về thái độ

1. Nhận thức được rằng embedding là một trong những đóng góp nền tảng nhất của Deep Learning cho NLP — không đơn thuần là một trick kỹ thuật, mà là một cách mô hình hóa ngôn ngữ về mặt triết học.
2. Tư duy phê phán khi sử dụng pre-trained embeddings: hiểu rằng embeddings học được từ dữ liệu có thể mang theo bias xã hội và hạn chế theo domain.

---

## II. HẠN CHẾ CỦA BIỂU DIỄN TỪ RỜI RẠC

### 2.1 One-Hot Encoding — Nhắc lại và mở rộng

Trong NLP truyền thống, cách đơn giản nhất để biểu diễn một từ là one-hot encoding. Với một vocabulary có kích thước $|V|$, mỗi từ $w$ được ánh xạ thành một vector nhị phân $\mathbf{e}_w \in \{0,1\}^{|V|}$ trong đó chỉ đúng một phần tử bằng 1 tại chỉ số tương ứng với vị trí của từ đó trong từ điển, tất cả còn lại bằng 0.

**Ví dụ cụ thể:** Giả sử vocabulary gồm 5 từ: `{tôi, yêu, học, máy, tính}`.

| Từ   | Vector One-Hot  |
| ----- | --------------- |
| tôi  | [1, 0, 0, 0, 0] |
| yêu  | [0, 1, 0, 0, 0] |
| học  | [0, 0, 1, 0, 0] |
| máy  | [0, 0, 0, 1, 0] |
| tính | [0, 0, 0, 0, 1] |

Biểu diễn này có tính rõ ràng và dễ cài đặt. Tuy nhiên, khi vocabulary tăng lên con số thực tế — thường từ 50,000 đến 500,000 từ cho tiếng Anh, hay tiếng Việt — các vấn đề căn bản ngay lập tức xuất hiện.

### 2.2 Vấn đề Sparsity (Thưa)

Với vocabulary $|V| = 100{,}000$, mỗi vector one-hot có 100,000 chiều trong đó 99,999 phần tử bằng 0. Đây là dạng **sparse vector** cực độ với mật độ (density) chỉ $\frac{1}{|V|}$.

**Hậu quả thực tiễn:**

- **Bộ nhớ:** Ma trận BoW cho 1 triệu câu với vocabulary 100K từ có kích thước $10^{11}$ phần tử — không thể lưu trữ dense trên bất kỳ phần cứng thực tế nào.
- **Tính toán:** Nhân ma trận thưa kém hiệu quả. Trong quá trình training mô hình, gradient lan truyền qua các chiều zero không mang thông tin — lãng phí tính toán.
- **Khó generalize:** Mô hình học từ dữ liệu mà không có cơ chế chia sẻ thống kê giữa các từ liên quan.

### 2.3 Không thể biểu diễn ngữ nghĩa

Đây là hạn chế nghiêm trọng nhất về mặt ngữ nghĩa học (semantics). Xét hai câu:

> "Tôi thích ăn **phở**."
> "Tôi thích ăn **bún bò**."

Từ ngữ nghĩa học, "phở" và "bún bò" đều là món ăn Việt Nam, có thể thay thế nhau trong một số ngữ cảnh. Tuy nhiên với one-hot encoding:

$$
\cos(\mathbf{e}_{\text{phở}}, \mathbf{e}_{\text{bún bò}}) = \frac{\mathbf{e}_{\text{phở}} \cdot \mathbf{e}_{\text{bún bò}}}{|\mathbf{e}_{\text{phở}}| \cdot |\mathbf{e}_{\text{bún bò}}|} = \frac{0}{1 \cdot 1} = 0
$$

Tương tự, cosine similarity giữa bất kỳ hai từ khác nhau nào cũng bằng 0, có nghĩa là mô hình hoàn toàn không phân biệt được từ đồng nghĩa, từ gần nghĩa, hay từ không liên quan.

### 2.4 Không nắm bắt quan hệ giữa các từ

One-hot encoding không thể mã hóa bất kỳ loại quan hệ nào giữa các từ:

- **Quan hệ đồng nghĩa:** "xe hơi" ≈ "ô tô" — không biểu diễn được.
- **Quan hệ tương phản:** "tốt" ↔ "xấu" — không biểu diễn được.
- **Quan hệ phân cấp:** "động vật" ⊃ "chó" ⊃ "chó sói" — không biểu diễn được.
- **Quan hệ hình thái:** "chạy" → "chạy nhanh", "đã chạy" — không biểu diễn được.
- **Quan hệ phân tích:** "vua" - "đàn ông" + "phụ nữ" = "nữ hoàng" — hoàn toàn không thể với one-hot.

Đây chính là nhu cầu dẫn đến sự ra đời của Word Embedding — một triết lý hoàn toàn khác về biểu diễn ngôn ngữ.

---

## III. KHÁI NIỆM WORD EMBEDDING

### 3.1 Distributed Representation — Triết lý nền tảng

**Distributed representation** (biểu diễn phân tán) là ý tưởng then chốt: thay vì mỗi từ chiếm một chiều duy nhất trong không gian vector, mỗi từ được biểu diễn bằng một **dense vector có chiều thấp** $\mathbf{v}_w \in \mathbb{R}^d$ (với $d \ll |V|$, thường $d \in [50, 300]$) trong đó **mỗi chiều đóng góp một phần nhỏ vào việc biểu diễn ý nghĩa của từ**.

> **Trực giác:** Thay vì nói "từ này là mục số 12,847 trong từ điển", distributed representation nói "từ này có tính danh từ cao (0.9), liên quan đến thực phẩm (0.8), mang tính cụ thể (0.7), thường xuất hiện trong ngữ cảnh ẩm thực (0.85)..." — mỗi chiều trong vector mã hóa một khía cạnh ngữ nghĩa tiềm ẩn.

Tên gọi "distributed" xuất phát từ chính đặc tính này: ý nghĩa của một từ được **phân tán** trên toàn bộ các chiều của vector, và ngược lại, mỗi chiều trong vector đóng góp vào ý nghĩa của **nhiều từ** khác nhau.

Điều này hoàn toàn đối lập với one-hot, nơi ý nghĩa của mỗi từ được "tập trung" tại đúng một chiều duy nhất.

### 3.2 Semantic Space — Không gian ngữ nghĩa

Khi mỗi từ được biểu diễn bằng một vector trong $\mathbb{R}^d$, toàn bộ từ vựng hình thành nên một **semantic space** (không gian ngữ nghĩa) — một không gian hình học trong đó **vị trí và hướng của các vector mang ý nghĩa ngôn ngữ học**.

**Nguyên lý nền tảng — Distributional Hypothesis** (Firth, 1957):

> *"You shall know a word by the company it keeps."*
> (Bạn hiểu được một từ qua những từ xuất hiện cùng nó.)

Nói cách khác: các từ xuất hiện trong các ngữ cảnh tương tự nhau sẽ có ý nghĩa tương tự nhau. Đây là giả thuyết thống kê cốt lõi mà tất cả các phương pháp word embedding khai thác.

**Ví dụ:** Các từ "chó", "mèo", "thỏ", "hamster" thường xuất hiện trong các câu có chung ngữ cảnh: "nuôi", "thú cưng", "cho ăn", "thú y", "dễ thương"... Do đó, mô hình sẽ học được rằng các từ này có nghĩa gần nhau và đặt chúng gần nhau trong semantic space.

### 3.3 Ý nghĩa hình học của vector từ

Trong semantic space được học tốt, các quan hệ ngôn ngữ được mã hóa dưới dạng **hình học vector**:

**a) Sự gần gũi (Proximity) = Sự tương đồng nghĩa:**

Các từ đồng nghĩa hoặc gần nghĩa nằm gần nhau trong không gian:

- "ô tô", "xe hơi", "automobile" → gần nhau
- "vui", "hạnh phúc", "phấn khởi" → gần nhau
- "buồn", "đau khổ", "u sầu" → gần nhau, nhưng ở một vùng khác của không gian

**b) Hướng (Direction) = Quan hệ ngữ nghĩa:**

Các quan hệ ngữ nghĩa nhất quán được mã hóa bằng các **vector sai biệt** (offset vectors) có hướng giống nhau:

$$
\mathbf{v}_{\text{king}} - \mathbf{v}_{\text{man}} \approx \mathbf{v}_{\text{queen}} - \mathbf{v}_{\text{woman}}
$$

$$
\mathbf{v}_{\text{Paris}} - \mathbf{v}_{\text{France}} \approx \mathbf{v}_{\text{Tokyo}} - \mathbf{v}_{\text{Japan}}
$$

$$
\mathbf{v}_{\text{chạy}} - \mathbf{v}_{\text{đi}} \approx \mathbf{v}_{\text{bơi nhanh}} - \mathbf{v}_{\text{bơi}}
$$

**c) Cụm (Cluster) = Nhóm ngữ nghĩa:**

Các từ thuộc cùng một danh mục ngữ nghĩa hình thành các cụm (clusters) trong không gian: cụm động vật, cụm màu sắc, cụm quốc gia, cụm số đếm, v.v.

### 3.4 Similarity và Cosine Similarity

Để đo độ tương đồng giữa hai word vectors $\mathbf{u}$ và $\mathbf{v}$ trong $\mathbb{R}^d$, **cosine similarity** là thước đo phổ biến nhất:

$$
\text{cosine\_sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{|\mathbf{u}| \cdot |\mathbf{v}|} = \frac{\sum_{i=1}^{d} u_i v_i}{\sqrt{\sum_{i=1}^{d} u_i^2} \cdot \sqrt{\sum_{i=1}^{d} v_i^2}}
$$

**Tại sao dùng cosine thay vì Euclidean distance?**

Cosine similarity đo **góc** giữa hai vector, không phụ thuộc vào độ lớn (magnitude). Điều này quan trọng vì các từ xuất hiện nhiều (high-frequency words) thường có vector có magnitude lớn hơn, nhưng điều đó không nhất thiết có nghĩa là chúng "gần" nhau về ngữ nghĩa. Cosine similarity chuẩn hóa ảnh hưởng của magnitude, tập trung vào hướng — yếu tố mang ý nghĩa ngữ nghĩa.

| Giá trị cosine similarity | Ý nghĩa                                                                     |
| --------------------------- | ----------------------------------------------------------------------------- |
| 1.0                         | Hai vector hoàn toàn trùng hướng — từ giống hệt nhau về ngữ nghĩa |
| 0.7 – 0.9                  | Rất gần nghĩa (đồng nghĩa, cùng danh mục)                             |
| 0.4 – 0.6                  | Liên quan đến nhau nhưng không đồng nghĩa                             |
| 0.0 – 0.3                  | Ít liên quan                                                                |
| < 0                         | Nghĩa đối lập (có thể xảy ra, nhưng ít phổ biến)                   |

**Ví dụ định lượng (giả định):**

```
sim("vua", "nữ hoàng")    ≈ 0.82  ← Rất gần (cùng chủ đề hoàng gia)
sim("vua", "tổng thống")  ≈ 0.71  ← Gần (cùng chủ đề lãnh đạo)
sim("vua", "ô tô")        ≈ 0.12  ← Không liên quan
sim("vui", "buồn")        ≈ -0.15 ← Đối lập (có thể âm)
```

---

## IV. WORD2VEC

Word2Vec (Mikolov et al., Google, 2013) là bước ngoặt thực sự đưa word embedding từ ý tưởng học thuật vào ứng dụng rộng rãi. Đây không phải là một mô hình ngôn ngữ (language model) theo nghĩa truyền thống, mà là một **cơ chế học biểu diễn** (representation learning) sử dụng mạng neural đơn giản. Word2Vec bao gồm hai kiến trúc: CBOW và Skip-gram.

### 4.1 Kiến trúc CBOW (Continuous Bag of Words)

#### Ý tưởng

CBOW (Continuous Bag of Words) học cách **dự đoán một từ mục tiêu (target word) từ các từ ngữ cảnh xung quanh nó (context words)**.

**Trực giác:** Bài toán fill-in-the-blank. Cho câu: "Con ___ đang ăn thức ăn trong bát", não bộ có thể điền "chó", "mèo", hoặc "thỏ" — và từ đó suy ra đặc tính của từ còn thiếu. CBOW bắt chước quá trình này.

Với cửa sổ ngữ cảnh (context window) kích thước $c$, tại vị trí $t$ trong câu, CBOW nhận đầu vào là $2c$ context words $\{w_{t-c}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+c}\}$ và dự đoán target word $w_t$.

**Ví dụ cụ thể:**

Câu: `"Deep learning đã cách mạng hóa lĩnh vực xử lý ngôn ngữ tự nhiên"`

Với $c = 2$, khi target word là "hóa" (index 4):

- Context words: ["cách", "mạng", "lĩnh", "vực"]
- Nhiệm vụ: Dự đoán "hóa" từ 4 context words này.

#### Mô hình xác suất

CBOW tối đa hóa log-likelihood sau đây trên toàn bộ corpus:

$$
\mathcal{L} = \sum_{t=1}^{T} \log P(w_t \mid w_{t-c}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+c})
$$

Xác suất điều kiện được mô hình hóa bằng softmax:

$$
P(w_t \mid \text{context}) = \frac{\exp(\mathbf{v}'_{w_t} \cdot \hat{\mathbf{h}})}{\sum_{w \in V} \exp(\mathbf{v}'_w \cdot \hat{\mathbf{h}})}
$$

Trong đó:

- $\hat{\mathbf{h}}$ là trung bình (mean) của các context word embeddings: $\hat{\mathbf{h}} = \frac{1}{2c} \sum_{j} \mathbf{v}_{w_j}$
- $\mathbf{v}_w \in \mathbb{R}^d$ là **input embedding** (embedding khi từ đóng vai trò context word)
- $\mathbf{v}'_w \in \mathbb{R}^d$ là **output embedding** (embedding khi từ đóng vai trò target word)
- Đây là điểm tinh tế quan trọng: Word2Vec duy trì **hai bộ embedding riêng biệt** cho mỗi từ. Sau khi huấn luyện, thường chỉ input embedding $\mathbf{v}_w$ được giữ lại làm word embedding chính thức.

#### Kiến trúc mạng

```
Input Layer          Projection Layer       Output Layer
(Context words)      (Embedding Average)    (Softmax)

w_{t-2} ──→ [v_{t-2}] ─┐
w_{t-1} ──→ [v_{t-1}] ─┤
                         ├──→ mean(h) ──→ [Softmax] ──→ P(w | context)
w_{t+1} ──→ [v_{t+1}] ─┤
w_{t+2} ──→ [v_{t+2}] ─┘
```

Mạng neural của CBOW rất đơn giản — thực chất chỉ có một hidden layer tuyến tính (không có activation function phi tuyến). Điều này là cố ý: sự đơn giản giúp mô hình có thể huấn luyện nhanh trên corpus cực lớn.

#### Ưu điểm và hạn chế của CBOW

**Ưu điểm:**

- Huấn luyện nhanh hơn Skip-gram do tổng hợp nhiều context words vào một dự đoán.
- Cho kết quả tốt hơn với các frequent words (từ xuất hiện nhiều).
- Phù hợp với corpus nhỏ đến trung bình.

**Hạn chế:**

- Kém hiệu quả hơn Skip-gram với từ hiếm và corpus lớn.
- Mất thông tin về thứ tự từ (do lấy trung bình embedding của context words).
- Khó mô hình hóa polysemy (đa nghĩa) vì mỗi từ chỉ có một vector.

### 4.2 Kiến trúc Skip-gram

#### Ý tưởng

Skip-gram đảo ngược bài toán của CBOW: **dự đoán các context words từ một target word trung tâm**.

**Trực giác:** Nếu bạn biết từ "Paris", bạn có thể dự đoán rằng nó thường xuất hiện cùng các từ như "Pháp", "Eiffel", "kinh đô", "thủ đô", "du lịch"... Skip-gram khai thác khả năng dự đoán này để học embedding.

Với cùng cửa sổ ngữ cảnh $c$, Skip-gram nhận một target word $w_t$ và cố gắng dự đoán từng context word xung quanh:

$$
\mathcal{L} = \sum_{t=1}^{T} \sum_{\substack{j=-c \\ j \neq 0}}^{c} \log P(w_{t+j} \mid w_t)
$$

Xác suất điều kiện:

$$
P(w_O \mid w_I) = \frac{\exp(\mathbf{v}'_{w_O} \cdot \mathbf{v}_{w_I})}{\sum_{w=1}^{|V|} \exp(\mathbf{v}'_w \cdot \mathbf{v}_{w_I})}
$$

Cùng câu ví dụ: `"Deep learning đã cách mạng hóa lĩnh vực xử lý ngôn ngữ tự nhiên"`

Với $c = 2$, khi target word là "hóa":

- Training pair 1: ("hóa", "cách")
- Training pair 2: ("hóa", "mạng")
- Training pair 3: ("hóa", "lĩnh")
- Training pair 4: ("hóa", "vực")

Mỗi cặp (target, context) là một training example độc lập.

#### So sánh Chi tiết CBOW và Skip-gram

| Đặc điểm                              | CBOW                           | Skip-gram                          |
| ----------------------------------------- | ------------------------------ | ---------------------------------- |
| **Hướng dự đoán**              | Context → Target              | Target → Context                  |
| **Số training examples**           | $T$ ví dụ (1 per position) | $T \times 2c$ ví dụ            |
| **Tốc độ training**              | Nhanh hơn                     | Chậm hơn                         |
| **Hiệu suất với frequent words** | Tốt hơn                      | Tương đương                   |
| **Hiệu suất với rare words**     | Kém hơn                      | Tốt hơn (nhiều training signal) |
| **Phù hợp với corpus size**      | Nhỏ → Trung bình            | Trung bình → Lớn                |

#### Khi nào dùng Skip-gram?

Skip-gram vượt trội hơn CBOW trong các tình huống:

1. **Corpus lớn (hàng tỷ token):** Số lượng training examples nhiều hơn $2c$ lần giúp mô hình hội tụ tốt hơn.
2. **Vocabulary chứa nhiều từ hiếm (rare words):** Mỗi từ hiếm được dùng làm center word và sinh ra $2c$ training examples, tăng tín hiệu học cho những từ này.
3. **Cần chất lượng analogy cao:** Skip-gram thường tạo ra embedding có cấu trúc tuyến tính tốt hơn, phù hợp cho analogy tasks.

Trong thực tế, **Skip-gram with Negative Sampling (SGNS)** là cấu hình phổ biến nhất và được sử dụng trong phần lớn ứng dụng.

### 4.3 Negative Sampling

#### Vì sao cần Negative Sampling?

Tính toán softmax đầy đủ trong Word2Vec đòi hỏi tổng trên toàn bộ vocabulary:

$$
P(w_O \mid w_I) = \frac{\exp(\mathbf{v}'_{w_O} \cdot \mathbf{v}_{w_I})}{\sum_{w=1}^{|V|} \exp(\mathbf{v}'_w \cdot \mathbf{v}_{w_I})}
$$

Với $|V| = 100{,}000$ từ, mỗi bước gradient descent phải tính $100{,}000$ phép dot product và cập nhật $100{,}000 \times d$ tham số — **cực kỳ tốn kém về mặt tính toán**. Với corpus hàng tỷ token, full softmax là không khả thi.

**Negative Sampling** (Mikolov et al., 2013) giải quyết vấn đề bằng cách thay đổi formulation bài toán: thay vì dự đoán xác suất của **một từ cụ thể trong toàn bộ vocabulary**, mô hình học phân biệt giữa **positive pairs** (cặp từ thực sự xuất hiện cùng nhau) và **negative pairs** (cặp từ giả tạo, được sample ngẫu nhiên).

#### Cách hoạt động

**Bước 1 — Positive pair:** Từ corpus, lấy các cặp (target, context) thực sự xuất hiện cạnh nhau. Đây là **positive examples**: nhãn $y = 1$.

**Bước 2 — Negative sampling:** Với mỗi positive pair, sample $k$ từ ngẫu nhiên từ vocabulary (không phải context words của target). Đây là **negative examples**: nhãn $y = 0$. Giá trị $k$ thường là 5–20 cho corpus nhỏ, 2–5 cho corpus lớn.

**Bước 3 — Binary classification:** Thay vì softmax multiclass, bài toán trở thành **binary logistic regression** — dự đoán xác suất một cặp là positive:

$$
P(y=1 \mid w_I, w_O) = \sigma(\mathbf{v}'_{w_O} \cdot \mathbf{v}_{w_I})
$$

Trong đó $\sigma(x) = \frac{1}{1 + e^{-x}}$ là sigmoid function.

**Objective function của Negative Sampling:**

$$
\mathcal{L}_{\text{NS}} = \log \sigma(\mathbf{v}'_{w_O} \cdot \mathbf{v}_{w_I}) + \sum_{i=1}^{k} \mathbb{E}_{w_i \sim P_n(w)} \left[ \log \sigma(-\mathbf{v}'_{w_i} \cdot \mathbf{v}_{w_I}) \right]
$$

Mục tiêu: **tối đa hóa** xác suất positive pair và **tối thiểu hóa** xác suất các negative pairs.

**Noise distribution $P_n(w)$:**

Negative words không được sample theo phân phối đều mà theo phân phối có hiệu chỉnh:

$$
P_n(w) = \frac{f(w)^{3/4}}{\sum_{w'} f(w')^{3/4}}
$$

Trong đó $f(w)$ là tần suất xuất hiện của từ $w$ trong corpus. Lũy thừa $3/4$ (thay vì 1) giúp **tăng xác suất sample các từ hiếm** hơn so với phân phối tần suất thuần túy, cải thiện chất lượng embedding cho rare words.

#### Ảnh hưởng tới quá trình huấn luyện

Negative Sampling biến đổi cơ bản hiệu suất của Word2Vec:

1. **Tốc độ tăng mạnh:** Mỗi bước gradient chỉ cập nhật $(k+1)$ vector thay vì $|V|$ vector — giảm phức tạp tính toán từ $O(|V|)$ xuống $O(k)$ với $k \ll |V|$.
2. **Chất lượng không giảm đáng kể:** Thực nghiệm cho thấy SGNS đạt chất lượng embedding tương đương hoặc tốt hơn full softmax trên các benchmark chuẩn.
3. **Hyperparameter $k$ quan trọng:** $k$ quá nhỏ → mô hình không học đủ "negative signal". $k$ quá lớn → chậm, ít cải thiện thêm. $k = 5$ là điểm cân bằng tốt cho corpus vừa và lớn.

---

## V. GloVe (GLOBAL VECTORS FOR WORD REPRESENTATION)

### 5.1 Ý tưởng — Từ local context đến global statistics

Word2Vec học từ **local context windows** — mỗi lần chỉ nhìn vào một cửa sổ nhỏ xung quanh từ mục tiêu. Điều này có nghĩa là nó bỏ qua thống kê toàn cục (global statistics) của corpus — thông tin về tần suất đồng xuất hiện giữa các từ trên toàn bộ dữ liệu.

**GloVe** (Pennington, Socher & Manning, Stanford, 2014) đặt câu hỏi: **Có thể học được embedding tốt hơn nếu khai thác thống kê đồng xuất hiện trên toàn corpus không?**

### 5.2 Ma trận đồng xuất hiện (Co-occurrence Matrix)

**Định nghĩa:** Ma trận đồng xuất hiện $X \in \mathbb{R}^{|V| \times |V|}$ trong đó $X_{ij}$ là số lần từ $j$ xuất hiện trong cửa sổ ngữ cảnh của từ $i$ trên toàn bộ corpus.

**Ví dụ đơn giản:**

Corpus: `"tôi yêu học máy học sâu và học NLP"`
Với window size $c = 1$:

|                | tôi | yêu | học | máy | sâu | và | NLP |
| -------------- | ---- | ---- | ---- | ---- | ---- | --- | --- |
| **tôi** | 0    | 1    | 0    | 0    | 0    | 0   | 0   |
| **yêu** | 1    | 0    | 1    | 0    | 0    | 0   | 0   |
| **học** | 0    | 1    | 0    | 1    | 0    | 0   | 0   |
| **máy** | 0    | 0    | 2    | 0    | 0    | 0   | 0   |
| **sâu** | 0    | 0    | 1    | 1    | 0    | 1   | 0   |
| **và**  | 0    | 0    | 1    | 0    | 1    | 0   | 1   |
| **NLP**  | 0    | 0    | 0    | 0    | 0    | 1   | 0   |

Ma trận này tóm tắt **toàn bộ thống kê đồng xuất hiện của corpus**. GloVe học embedding từ ma trận này.

**Insight của GloVe — Tỉ lệ co-occurrence:**

GloVe không dùng trực tiếp $X_{ij}$ mà quan sát rằng **tỉ lệ** co-occurrence mang nhiều thông tin hơn giá trị tuyệt đối. Xét ví dụ từ bài báo gốc:

|                                                                   | $w_k$ = "rắn" (solid) | $w_k$ = "khí" (gas) | $w_k$ = "nước" (water) | $w_k$ = "ẩm ướt" (fashion) |
| ----------------------------------------------------------------- | ------------------------ | ---------------------- | -------------------------- | ------------------------------- |
| $P(w_k \mid \text{ice})$                                        | lớn                     | nhỏ                   | lớn                       | nhỏ                            |
| $P(w_k \mid \text{steam})$                                      | nhỏ                     | lớn                   | lớn                       | nhỏ                            |
| **Tỉ lệ** $P(w_k\mid\text{ice})/P(w_k\mid\text{steam})$ | **>> 1**           | **<< 1**         | **≈ 1**             | **≈ 1**                  |

Tỉ lệ $P(w_k \mid w_i) / P(w_k \mid w_j)$ phân biệt rõ ràng giữa "ice" và "steam" thông qua từ "rắn", trong khi "nước" (liên quan đến cả hai) và "thời trang" (không liên quan đến cả hai) không phân biệt được. GloVe muốn embedding vectors phản ánh thông tin tỉ lệ này.

### 5.3 Objective function của GloVe

GloVe tối thiểu hóa hàm mục tiêu sau:

$$
J = \sum_{i,j=1}^{|V|} f(X_{ij}) \left( \mathbf{v}_i^T \mathbf{v}_j + b_i + \tilde{b}_j - \log X_{ij} \right)^2
$$

Trong đó:

- $\mathbf{v}_i, \mathbf{v}_j \in \mathbb{R}^d$: word vectors cần học
- $b_i, \tilde{b}_j$: bias terms
- $X_{ij}$: co-occurrence count (chỉ tính với $X_{ij} > 0$)
- $f(X_{ij})$: hàm trọng số để giảm ảnh hưởng quá mức của các cặp cực kỳ frequent

Hàm trọng số:

$$
f(X_{ij}) = \begin{cases} (X_{ij}/X_{\max})^\alpha & \text{nếu } X_{ij} < X_{\max} \\ 1 & \text{nếu } X_{ij} \geq X_{\max} \end{cases}
$$

Thường dùng $X_{\max} = 100$ và $\alpha = 3/4$.

### 5.4 So sánh GloVe và Word2Vec

| Tiêu chí                       | Word2Vec (Skip-gram)                | GloVe                                              |
| -------------------------------- | ----------------------------------- | -------------------------------------------------- |
| **Nguồn thông tin**      | Local context window                | Global co-occurrence matrix                        |
| **Loại training**         | Online (stochastic SGD, từng cặp) | Batch (trên toàn bộ matrix)                     |
| **Interpretability**       | Khó diễn giải                    | Công thức có nền tảng thống kê rõ ràng    |
| **Xử lý corpus lớn**    | Tốt (SGD efficient)                | Tốn bộ nhớ hơn (lưu matrix)                   |
| **Chất lượng analogy**  | Tốt                                | Tương đương hoặc tốt hơn một chút        |
| **Training time**          | Nhanh (với NS)                     | Nhanh (sau khi build matrix)                       |
| **Từ hiếm (rare words)** | Kém (ít training signal)          | Kém (count thấp, bị giảm trọng số bởi$f$) |

**Kết luận thực tiễn:** Trong nhiều benchmark, GloVe và Word2Vec cho kết quả tương đương. Lựa chọn thường phụ thuộc vào corpus, task và framework đang dùng hơn là sự khác biệt cơ bản giữa hai phương pháp.

---

## VI. FASTTEXT

### 6.1 Biểu diễn Subword — Ý tưởng then chốt

Cả Word2Vec lẫn GloVe đều học embedding ở cấp độ **từ** (word-level). Điều này tạo ra hai vấn đề lớn:

1. **OOV problem (Out-of-Vocabulary):** Từ không có trong vocabulary khi training sẽ không có embedding — mô hình không thể xử lý.
2. **Rare word problem:** Từ xuất hiện quá ít trong corpus sẽ có embedding chất lượng kém do thiếu training signal.

**FastText** (Bojanowski et al., Facebook AI Research, 2017) giải quyết cả hai vấn đề bằng cách biểu diễn từ ở cấp độ **subword** — cụ thể là character n-gram.

**Cơ chế:** Mỗi từ được phân tách thành tập hợp các character n-gram (với $n$ thường từ 3 đến 6). Embedding của một từ là **tổng (hoặc trung bình) embedding của tất cả các character n-gram cấu thành nó**.

**Ví dụ chi tiết:**

Từ `"học"` với character n-gram từ 3 đến 4 (kèm ký tự đặc biệt `<` và `>` để đánh dấu đầu/cuối từ):

```
Trigrams (n=3):  <họ, học, ọc>
4-grams (n=4):   <học, họọc, ọc>  (với dấu)
Toàn bộ từ:      <học>
```

Embedding của "học":

$$
\mathbf{v}_{\text{học}} = \sum_{g \in \mathcal{G}_{\text{học}}} \mathbf{z}_g
$$

Trong đó $\mathcal{G}_{\text{học}}$ là tập tất cả character n-gram của từ "học" và $\mathbf{z}_g$ là embedding của n-gram $g$.

### 6.2 Xử lý OOV words và từ hiếm

**OOV words:** Giả sử từ "blockchain" không có trong vocabulary lúc training. Với FastText, dù "blockchain" không có trong vocabulary, embedding của nó vẫn có thể được tính từ các subword n-gram của nó: `<blo, loc, ock, kch, cha, hai, ain, in>`, `<bloc, lock, ockc, kcha, chai, ain>`, v.v. Nếu các n-gram này đã được thấy trong corpus (ví dụ trong các từ như "block", "chain"), model có thể tạo ra một embedding có ý nghĩa cho "blockchain".

**Rare words:** Từ xuất hiện rất ít (ví dụ: "phượng hoàng" chỉ xuất hiện 10 lần) vẫn có thể có embedding tốt nếu các character n-gram của nó xuất hiện nhiều hơn trong các từ khác.

### 6.3 Lợi ích cho các ngôn ngữ giàu hình thái — Tiếng Việt

FastText đặc biệt hiệu quả cho các ngôn ngữ hình thái học (morphologically rich languages).

**Tiếng Việt** là ngôn ngữ đơn lập (isolating language) với đặc thù riêng: từ thường là đơn tiết hoặc song tiết, nhiều từ ghép được tạo từ các morpheme riêng lẻ có nghĩa. FastText khai thác cấu trúc này:

- "học sinh", "học bổng", "học phí", "học vấn" → chia sẻ subword "học" → embedding phản ánh quan hệ ngữ nghĩa.
- "máy tính", "máy bay", "máy móc" → chia sẻ subword "máy" → gần nhau trong embedding space.
- Dấu trong tiếng Việt (huyền, sắc, hỏi, ngã, nặng) → tạo ra các subword patterns đặc trưng có thể được khai thác.

**So sánh với tiếng Anh:** Tiếng Anh giàu hình thái hơn tiếng Việt về mặt inflection (un-, -ing, -tion, -ly...), nên FastText cũng rất hiệu quả: "unhappy", "unhappiness", "unhappily" chia sẻ subword "un" và "happi", giúp mô hình hiểu quan hệ hình thái.

---

## VII. ĐÁNH GIÁ WORD EMBEDDING

Đánh giá chất lượng word embedding là một bài toán không tầm thường. Không có một thước đo duy nhất phản ánh đầy đủ "chất lượng" của embedding, vì chất lượng phụ thuộc vào task downstream cuối cùng.

### 7.1 Intrinsic Evaluation (Đánh giá nội tại)

Đánh giá trực tiếp chất lượng của các vector, không thông qua một task cụ thể.

#### a) Word Similarity Tasks

Sử dụng các dataset chuẩn chứa các cặp từ cùng với điểm tương đồng do con người đánh giá. Mô hình tính cosine similarity giữa hai embedding và so sánh với human judgment bằng Spearman correlation.

**Các dataset phổ biến:**

- **WordSim-353** (Finkelstein et al., 2001): 353 cặp từ tiếng Anh với human similarity scores
- **SimLex-999** (Hill et al., 2015): 999 cặp từ, phân biệt rõ similarity vs. relatedness
- **MEN** (Bruni et al., 2014): 3,000 cặp từ

**Ví dụ entry trong WordSim-353:**

| Từ 1    | Từ 2    | Human Score | Model cosine sim |
| -------- | -------- | ----------- | ---------------- |
| cat      | dog      | 7.26 / 10   | 0.84             |
| computer | keyboard | 7.62 / 10   | 0.79             |
| tiger    | cat      | 7.35 / 10   | 0.75             |
| doctor   | nurse    | 7.00 / 10   | 0.71             |

Spearman correlation ($\rho$) giữa hai cột trên là metric đánh giá.

#### b) Analogy Tasks

Bài toán analogy kiểm tra khả năng mã hóa quan hệ ngữ nghĩa theo hướng tuyến tính trong embedding space.

**Dạng bài toán:** "A là B thì C là gì?" — Tìm từ $d$ sao cho:

$$
\mathbf{v}_d \approx \mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c
$$

**Các loại analogy phổ biến:**

| Loại quan hệ         | Ví dụ                         | Kết quả mong đợi |
| ---------------------- | ------------------------------- | -------------------- |
| Quốc gia — Thủ đô | Pháp : Paris :: Nhật : ?      | Tokyo                |
| Giới tính            | Vua : Hoàng hậu :: Ông : ?   | Bà                  |
| Thì (Tense)           | Chạy : Đã chạy :: Nhảy : ? | Đã nhảy           |
| So sánh hơn          | Tốt : Tốt hơn :: Xấu : ?    | Xấu hơn            |
| Quốc gia — Tiền tệ | Mỹ : Đô la :: Việt Nam : ?  | Đồng               |

**Google Analogy Dataset** (Mikolov et al., 2013) chứa 19,544 câu hỏi analogy chia thành 14 loại (9 semantic, 5 syntactic).

**Cách đánh giá:** Accuracy = tỉ lệ câu hỏi mà kết quả top-1 của phép tính vector đúng với đáp án.

### 7.2 Extrinsic Evaluation (Đánh giá ngoại tại)

Đánh giá embedding thông qua hiệu suất trên một task NLP downstream cụ thể. Đây là cách đánh giá **có ý nghĩa thực tế hơn** vì phản ánh trực tiếp giá trị ứng dụng.

**Các task downstream phổ biến:**

- **Sentiment Analysis:** Thay đổi embedding → quan sát thay đổi F1 score.
- **Named Entity Recognition:** Embedding tốt → NER model hội tụ nhanh hơn và đạt F1 cao hơn.
- **Text Classification:** Accuracy/F1 trên test set.
- **Machine Translation:** BLEU score.

### 7.3 Intrinsic vs. Extrinsic — Lựa chọn nào tốt hơn?

|                                             | Intrinsic                                                | Extrinsic                                                   |
| ------------------------------------------- | -------------------------------------------------------- | ----------------------------------------------------------- |
| **Tốc độ đánh giá**             | Nhanh (vài giây)                                       | Chậm (phải train full model)                              |
| **Tính diễn giải**                 | Dễ phân tích lỗi                                     | Khó biết lỗi từ embedding hay từ model                 |
| **Độ tương quan với ứng dụng** | Trung bình — không phải lúc nào cũng tương quan | Cao — phản ánh trực tiếp giá trị                     |
| **Phụ thuộc task**                  | Ít                                                      | Nhiều (embedding tốt cho task A có thể kém cho task B) |

**Thực tiễn:** Dùng intrinsic evaluation để so sánh nhanh giữa các cấu hình embedding trong giai đoạn phát triển; dùng extrinsic evaluation để chọn embedding cuối cùng cho production.

> **Cảnh báo quan trọng:** Embedding có điểm cao trên analogy task không nhất thiết tốt hơn trên sentiment analysis hay NER. Luôn đánh giá trên task thực tế trước khi kết luận.

---

## VIII. VISUALIZATION WORD EMBEDDING

### 8.1 Vấn đề: Embedding sống trong không gian chiều cao

Word embeddings thường có chiều $d = 100$ đến $d = 768$. Con người không thể trực quan hóa không gian chiều cao. Để **kiểm tra chất lượng embedding**, **phát hiện lỗi**, và **truyền đạt kết quả**, chúng ta cần chiếu (project) vectors xuống 2D hoặc 3D.

### 8.2 PCA (Principal Component Analysis)

PCA là phương pháp giảm chiều tuyến tính phổ biến nhất. PCA tìm các hướng (principal components) có phương sai lớn nhất trong dữ liệu và chiếu embedding xuống không gian của $k$ principal components đầu tiên (thường $k=2$ để visualize).

**Ưu điểm của PCA:**

- Nhanh, deterministic (cùng dữ liệu luôn cho cùng kết quả).
- Bảo toàn cấu trúc global tốt (khoảng cách xa giữa các cụm).
- Phù hợp để xem cấu trúc tổng thể của embedding space.

**Nhược điểm:**

- Tuyến tính — không bắt được cấu trúc cục bộ phức tạp.
- 2 principal components thường chỉ giải thích ~10-20% phương sai — mất nhiều thông tin.

### 8.3 t-SNE (t-distributed Stochastic Neighbor Embedding)

t-SNE (van der Maaten & Hinton, 2008) là phương pháp giảm chiều **phi tuyến** chuyên biệt cho visualization. Nguyên lý: bảo toàn cấu trúc **cục bộ** (local neighborhood structure) — các từ gần nhau trong không gian $d$ chiều sẽ vẫn gần nhau trong không gian 2D.

**Thuật toán (trực quan):**

1. Trong không gian $d$ chiều: tính xác suất $p_{ij}$ — "xác suất để từ $i$ chọn từ $j$ là hàng xóm" theo phân phối Gaussian.
2. Trong không gian 2D: tính xác suất $q_{ij}$ tương tự theo phân phối t-Student (đuôi nặng hơn để giải quyết vấn đề "crowding").
3. Tối thiểu hóa KL divergence $KL(P \| Q)$ bằng gradient descent.

**Ưu điểm của t-SNE:**

- Bộc lộ cấu trúc cụm (cluster structure) cực kỳ rõ ràng trong hình visualize.
- Bảo toàn tốt local neighborhood.
- Hình ảnh trực quan và dễ diễn giải.

**Nhược điểm cần lưu ý:**

- Không deterministic (kết quả khác nhau mỗi lần chạy nếu không fix seed).
- Khoảng cách giữa các cụm trong hình 2D **không có ý nghĩa định lượng** — không được dùng t-SNE plot để so sánh khoảng cách giữa các cụm.
- Nhạy cảm với hyperparameter `perplexity` (thường từ 5 đến 50).
- Chậm với số lượng điểm lớn (O($n^2$)); với $n > 10{,}000$ nên dùng t-SNE trên PCA-compressed vectors.

### 8.4 Ý nghĩa của việc trực quan hóa

Visualization không chỉ là công cụ trình bày — nó có giá trị phân tích thực sự:

1. **Kiểm tra chất lượng:** Nếu các từ thuộc cùng danh mục (màu sắc, quốc gia, nghề nghiệp) tự nhiên tạo thành cụm trong t-SNE plot → embedding chất lượng tốt.
2. **Phát hiện bias:** Nếu các từ liên quan đến giới tính ("cô ấy", "vú em", "nội trợ") nằm gần nhau và tách xa khỏi các từ liên quan đến sự nghiệp ("giám đốc", "kỹ sư", "nhà khoa học") → embedding có gender bias rõ ràng.
3. **Debug model:** Nếu embedding của "không tốt" và "tốt" nằm gần nhau → embedding chưa học được phủ định.
4. **Khám phá dữ liệu:** Visualize embedding của một domain-specific corpus để khám phá cấu trúc ngữ nghĩa tiềm ẩn.

---

## IX. ỨNG DỤNG CỦA WORD EMBEDDING TRONG NLP

### 9.1 Text Classification (Phân loại văn bản)

Word embeddings thường được sử dụng như **feature representation** thay thế cho TF-IDF. Các chiến lược phổ biến:

- **Average embeddings:** Tính trung bình embedding của tất cả từ trong văn bản, dùng làm feature cho classifier (logistic regression, SVM, hoặc neural network đơn giản). Nhanh, hiệu quả với corpus nhỏ.
- **Weighted average (TF-IDF weighted):** Trung bình có trọng số TF-IDF để giảm ảnh hưởng của stopwords.
- **Embedding + CNN/LSTM:** Dùng embedding làm input cho convolutional hoặc recurrent layers để học các n-gram patterns hoặc cấu trúc tuần tự.

### 9.2 Named Entity Recognition (NER)

Embedding đóng vai trò trung tâm trong các kiến trúc NER hiện đại:

- BiLSTM-CRF sử dụng embedding (word + character) làm input. Word embedding cung cấp thông tin ngữ nghĩa; character embedding bổ sung thông tin hình thái học.
- Pre-trained embeddings được khởi tạo từ các embedding đã train trên large corpus, sau đó fine-tune trong quá trình huấn luyện NER.
- Đã được chứng minh giúp cải thiện F1 đáng kể so với one-hot hay hand-crafted features.

### 9.3 Machine Translation

Trong NMT (Neural Machine Translation) với kiến trúc Encoder-Decoder:

- Source sentence embeddings là input cho Encoder.
- Target vocabulary embeddings là input cho Decoder (và có thể được chia sẻ với output layer — weight tying).
- Pre-trained cross-lingual embeddings (như MUSE, VecMap) có thể cải thiện dịch thuật cho các cặp ngôn ngữ ít tài nguyên.

### 9.4 Information Retrieval (Tìm kiếm thông tin)

- **Semantic search:** Thay vì exact keyword matching, dùng cosine similarity giữa query embedding và document embedding để tìm kiếm dựa trên ý nghĩa.
- **Document ranking:** Embeddings như paragraph vectors (Doc2Vec) biểu diễn toàn bộ document và dùng cho semantic ranking.
- **Query expansion:** Tìm từ đồng nghĩa trong embedding space để mở rộng query, tăng recall.


---
**© Tài liệu giảng dạy học phần "Deep Learning trong NLP"**
*Vui lòng không phân phối ngoài phạm vi lớp học mà không có sự đồng ý của giảng viên.*
---
