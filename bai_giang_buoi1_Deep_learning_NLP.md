# BÀI GIẢNG BUỔI 1: TỪ NLP TRUYỀN THỐNG ĐẾN DEEP LEARNING: NỀN TẢNG, ĐỘNG LỰC VÀ BỨC TRANH TỔNG THỂ

**Học phần:** Deep Learning trong NLP

---

## I. MỤC TIÊU BÀI HỌC

Sau khi hoàn thành buổi học này, sinh viên sẽ đạt được các chuẩn đầu ra sau:

### 1.1 Về kiến thức

1. Phân tích và giải thích được những hạn chế cốt lõi của các phương pháp NLP truyền thống, bao gồm vấn đề sparsity của bag-of-words, sự phụ thuộc vào feature engineering thủ công, và khả năng nắm bắt ngữ nghĩa hạn chế.
2. Trình bày được các phương pháp biểu diễn ngôn ngữ (language representation) trong Deep Learning, từ one-hot encoding đến distributed representation và neural language modeling.
3. Mô tả được tổng quan kiến trúc các mô hình Deep Learning trong NLP theo tiến trình lịch sử: Feedforward Neural Network, RNN/LSTM/GRU, Attention Mechanism, Transformer, và Pretrained Language Models.
4. Phân biệt rõ ràng sự khác biệt về triết lý thiết kế, ưu và nhược điểm giữa cách tiếp cận Machine Learning truyền thống và Deep Learning trong các bài toán NLP.

### 1.2 Về kỹ năng

5. Xây dựng được một pipeline NLP hiện đại với Deep Learning cho bài toán phân loại văn bản sử dụng PyTorch.
6. Đọc hiểu và viết được code Python cơ bản để huấn luyện một mô hình neural network đơn giản.
7. Phân tích và lựa chọn kiến trúc phù hợp cho từng bài toán NLP cụ thể.

### 1.3 Về thái độ

8. Nhận thức được tầm quan trọng của việc hiểu nền tảng toán học đằng sau các mô hình Deep Learning, không chỉ dừng lại ở việc sử dụng thư viện.
9. Hình thành tư duy so sánh và phản biện khi đánh giá các hướng tiếp cận khác nhau trong nghiên cứu NLP.

---

## II. ĐỘNG LỰC CHUYỂN TỪ NLP TRUYỀN THỐNG SANG DEEP LEARNING

Để hiểu tại sao Deep Learning đã trở thành nền tảng của NLP hiện đại, chúng ta cần nhìn lại những giới hạn căn bản của các phương pháp truyền thống. Đây không phải là sự phủ nhận hoàn toàn — nhiều kỹ thuật truyền thống vẫn có giá trị trong các bài toán cụ thể — mà là nhận thức rõ ràng về những rào cản khiến NLP truyền thống khó vượt qua một ngưỡng hiệu suất nhất định.

### 2.1 Hạn chế của Feature Engineering

Trong NLP truyền thống, bước quan trọng nhất — và tốn kém nhất — chính là feature engineering: quá trình chuyển đổi văn bản thô (raw text) thành các vector số học mà thuật toán Machine Learning có thể xử lý. Công việc này đòi hỏi chuyên gia ngôn ngữ học và chuyên gia máy tính phải cộng tác chặt chẽ trong nhiều tuần hoặc nhiều tháng.

Xét một bài toán phân tích cảm xúc (sentiment analysis) đơn giản. Để một mô hình SVM hoặc Naive Bayes hoạt động tốt, người ta phải thủ công xây dựng các feature như: số lượng từ tích cực/tiêu cực dựa trên lexicon có sẵn (SentiWordNet, AFINN), độ dài câu, sự xuất hiện của dấu chấm than, chữ hoa, emoji, các bigram đặc trưng ("không thích", "rất tệ"), negation scope ("không" phủ định từ nào), v.v. Mỗi feature được thiết kế dựa trên trực giác và kinh nghiệm của con người.

Vấn đề căn bản ở đây là tính đặc thù theo miền (domain-specific). Các feature hoạt động tốt cho review phim có thể hoàn toàn vô nghĩa trong bài toán phân tích cảm xúc về sản phẩm y tế hay tin tức tài chính. Mỗi khi chuyển sang một domain mới, quá trình feature engineering phải bắt đầu lại gần như từ đầu. Điều này tạo ra cái mà các nhà nghiên cứu gọi là "knowledge acquisition bottleneck" — nút thắt cổ chai tri thức.

> **Ví dụ minh họa: Feature Engineering trong bài toán NER**
>
> Giả sử bạn cần xây dựng hệ thống Named Entity Recognition (NER) để nhận diện tên người, địa danh, tổ chức trong văn bản tiếng Việt bằng CRF. Bạn sẽ phải thiết kế thủ công hàng chục feature như:
>
> • Chữ cái đầu có viết hoa không? (is_capitalized)
>
> • Từ có trong danh sách tên riêng đã biết không? (in_gazetteer)
>
> • Từ trước/sau là gì? (prev_word, next_word)
>
> • Prefix và suffix của từ (tiền tố/hậu tố 2-3 ký tự)
>
> • Từ có chứa số không? (has_digit)
>
> • POS tag của từ và các từ lân cận là gì?
>
> Với Deep Learning (BiLSTM-CRF hoặc BERT fine-tuning), mô hình tự học tất cả những đặc trưng này từ dữ liệu, thậm chí khám phá ra những pattern mà con người không nghĩ đến.

### 2.2 Vấn đề Sparsity của Bag-of-Words

Bag-of-Words (BoW) và các biến thể của nó như TF-IDF là nền tảng của NLP truyền thống trong hơn hai thập kỷ. Ý tưởng đơn giản: mỗi văn bản được biểu diễn bằng một vector có chiều bằng kích thước từ điển (vocabulary size), trong đó mỗi phần tử cho biết tần suất xuất hiện của từ tương ứng.

Tuy nhiên, phương pháp này mắc phải một vấn đề nghiêm trọng gọi là curse of dimensionality kết hợp với high sparsity. Xét một vocabulary có 100,000 từ — con số khiêm tốn cho tiếng Anh hay tiếng Việt. Mỗi văn bản trở thành một vector 100,000 chiều. Nhưng một đoạn văn trung bình chỉ chứa khoảng 200-500 từ khác nhau, tức là hơn 99.5% các phần tử trong vector này bằng 0. Đây là sparse matrix với mật độ cực thấp.

Vấn đề thứ hai, nghiêm trọng hơn về mặt ngữ nghĩa, là **BoW hoàn toàn bỏ qua thứ tự từ và ngữ cảnh.** Hai câu "Con mèo đuổi con chó" và "Con chó đuổi con mèo" có cùng BoW representation mặc dù ý nghĩa hoàn toàn ngược nhau. Hơn nữa, BoW không phân biệt được nghĩa đa nghĩa (polysemy): từ "ngân hàng" trong "ngân hàng máu" và "ngân hàng Vietcombank" có cùng một vector đại diện.

> **Minh họa định lượng: Sparsity problem**
>
> Giả sử corpus tiếng Việt có vocabulary V = 50,000 từ.
>
> Một câu trung bình dài 20 từ → vector BoW có 50,000 chiều.
>
> Số phần tử khác 0 tối đa = 20 → sparsity = (50,000 - 20) / 50,000 ≈ 99.96%
>
> Hậu quả thực tế:
>
> • Bộ nhớ: Ma trận BoW cho 1 triệu câu cần lưu trữ 10^11 số thực (rất tốn kém).
>
> • Tính toán: Nhân ma trận thưa rất kém hiệu quả.
>
> • Khó generalize: Mô hình học được rằng từ 'tốt' và 'tuyệt' tích cực, nhưng không biết chúng gần nghĩa nhau vì chúng ở hai chiều hoàn toàn độc lập trong không gian vector.

### 2.3 Không nắm bắt được ngữ nghĩa và ngữ cảnh

Ngôn ngữ tự nhiên vốn là một hiện tượng có tính phụ thuộc ngữ cảnh sâu sắc. Ý nghĩa của một từ, một câu không phải là cố định mà được xác định bởi văn cảnh xung quanh. Đây là thách thức lớn nhất mà các phương pháp truyền thống khó vượt qua.

Xét hiện tượng đa nghĩa (polysemy): từ 'bank' trong tiếng Anh có thể là 'ngân hàng' hoặc 'bờ sông'. Trong NLP truyền thống, cả hai dùng chung một từ điển entry và thường xuyên được biểu diễn như nhau. Các hệ thống Word Sense Disambiguation (WSD) truyền thống cố gắng giải quyết vấn đề này nhưng đòi hỏi hand-crafted rules và lexical resources rất tốn kém.

Tương tự, trong machine translation, hiện tượng long-range dependency là một thách thức căn bản. Để dịch chính xác một câu phức hợp trong tiếng Đức, hệ thống cần hiểu rằng động từ ở cuối câu liên kết với chủ ngữ ở đầu câu — một phụ thuộc có thể kéo dài qua hàng chục từ. Các n-gram model (bigram, trigram) chỉ nhìn được một cửa sổ rất hẹp, trong khi HMM và CRF tuy có cơ chế xử lý chuỗi nhưng vẫn bị giới hạn bởi markov assumption.

| **Thách thức NLP** | **Phương pháp truyền thống**       | **Hạn chế cụ thể**                                                        |
| -------------------------- | --------------------------------------------- | ----------------------------------------------------------------------------------- |
| Sparsity                   | Bag-of-Words, TF-IDF                          | Vector thưa, không gian chiều cao, không học được similarity giữa các từ |
| Feature Engineering        | SVM + hand-crafted features, CRF              | Tốn thời gian, domain-specific, cần domain expert                                |
| Ngữ nghĩa                | WordNet, Lexicon-based                        | Knowledge base không đầy đủ, không tự học được, khó cập nhật          |
| Ngữ cảnh                 | n-gram LM, HMM                                | Cửa sổ ngữ cảnh hẹp, không xử lý long-range dependency                      |
| Đa ngôn ngữ             | Mỗi ngôn ngữ cần hệ thống riêng        | Không transfer learning, không tái sử dụng được                             |
| Scaling                    | Hiệu suất bão hòa khi có thêm dữ liệu | Không có cơ chế học biểu diễn phân tán (distributed representation)        |

---

## III. BIỂU DIỄN NGÔN NGỮ TRONG DEEP LEARNING

Một trong những đóng góp cốt lõi của Deep Learning cho NLP là cách tiếp cận mới về biểu diễn ngôn ngữ. Thay vì dùng các vector thưa, rời rạc và do con người thiết kế, Deep Learning học được các biểu diễn dày đặc (dense representation) trực tiếp từ dữ liệu. Đây là nền tảng triết lý của toàn bộ bước tiến trong NLP hiện đại.

### 3.1 One-Hot Encoding — Điểm khởi đầu

One-hot encoding là cách biểu diễn ngôn ngữ đơn giản và phổ biến nhất trong các hệ thống sớm. Với một vocabulary có kích thước |V|, mỗi từ được biểu diễn bằng một vector nhị phân có chiều |V| trong đó chỉ đúng một phần tử có giá trị 1, tất cả còn lại bằng 0.

Ví dụ: Với vocabulary = {"tôi", "yêu", "học", "NLP", "rất", "thích"}, từ "yêu" được biểu diễn là [0, 1, 0, 0, 0, 0]. Cách biểu diễn này có tính rõ ràng và dễ cài đặt, nhưng mang theo tất cả vấn đề của BoW đã đề cập ở phần II. Đặc biệt, khoảng cách cosine giữa bất kỳ hai từ nào cũng bằng 0 (trực giao), có nghĩa là mô hình hoàn toàn không biết được rằng "yêu" và "thích" gần nghĩa hơn "yêu" và "học".

### 3.2 Distributed Representation — Cách mạng trong biểu diễn

Distributed representation, còn gọi là dense embedding, là ý tưởng cốt lõi được Hinton đề xuất từ thập niên 1980 nhưng thực sự bùng nổ với Word2Vec (Mikolov et al., 2013). Thay vì mỗi từ chiếm duy nhất một chiều trong không gian vector, mỗi từ được biểu diễn bằng một vector dày đặc (dense vector) có chiều thấp hơn nhiều (thường từ 50 đến 300 chiều), trong đó mỗi chiều mang một phần thông tin về ý nghĩa.

Điều kỳ diệu của distributed representation là **các từ có ngữ nghĩa tương đồng sẽ có vector gần nhau trong không gian embedding.** Hơn nữa, không gian vector này thể hiện các quan hệ ngữ nghĩa theo hướng (direction). Ví dụ nổi tiếng nhất: vector("king") - vector("man") + vector("woman") ≈ vector("queen"). Tương tự: vector("Paris") - vector("France") + vector("Italy") ≈ vector("Rome").

Nguyên lý đằng sau là Distributional Hypothesis của Firth (1957): "You shall know a word by the company it keeps" — bạn hiểu được một từ qua những từ xuất hiện cùng nó. Word2Vec khai thác nguyên lý này thông qua hai kiến trúc: Skip-gram (dự đoán context words từ một từ đầu vào) và CBOW — Continuous Bag of Words (dự đoán một từ từ context words xung quanh).

> **So sánh One-Hot vs Distributed Representation**
>
> **One-Hot Encoding:**
>
> • Chiều: |V| (thường 50,000 - 500,000)
>
> • Mật độ: Thưa (sparse), chỉ 1 phần tử ≠ 0
>
> • Khoảng cách: Mọi cặp từ đều vuông góc (cosine = 0)
>
> • Học: Không học được — do con người định nghĩa
>
> • Bộ nhớ: Rất tốn (|V| × |corpus|)
>
> **Distributed Representation (Word Embeddings):**
>
> • Chiều: d (thường 50 - 768, cố định trước)
>
> • Mật độ: Dày đặc (dense), mọi phần tử đều ≠ 0
>
> • Khoảng cách: Phản ánh quan hệ ngữ nghĩa
>
> • Học: Học được từ dữ liệu qua gradient descent
>
> • Bộ nhớ: Compact (|V| × d, với d << |V|)

### 3.3 Vector Semantics

Vector semantics là lĩnh vực nghiên cứu cách biểu diễn ý nghĩa của từ và câu bằng vector trong không gian số học. Từ GloVe (Global Vectors for Word Representation, Pennington et al., 2014) đến fastText (Bojanowski et al., 2017), các phương pháp này cải tiến liên tục.

GloVe kết hợp hai hướng tiếp cận: phân tích co-occurrence matrix toàn cục (như LSA) và học local context window (như Word2Vec). Kết quả là các embedding phản ánh tốt hơn cả tần suất toàn cục lẫn quan hệ cục bộ. fastText đi xa hơn khi biểu diễn từ dưới dạng tổng hợp của các subword n-gram (ký tự), giúp xử lý tốt hơn các từ hiếm gặp (rare words) và các từ ngoài từ điển (OOV — Out-of-Vocabulary words), đặc biệt quan trọng cho các ngôn ngữ hình thái phức tạp.

Tuy nhiên, Word2Vec, GloVe, fastText đều có một hạn chế chung: mỗi từ chỉ có một vector duy nhất bất kể ngữ cảnh. Điều này không giải quyết được vấn đề đa nghĩa (polysemy). Bước nhảy vọt tiếp theo chính là contextualized word embeddings — biểu diễn phụ thuộc vào ngữ cảnh — được hiện thực hóa bởi ELMo, BERT và các mô hình Transformer sau này.

### 3.4 Neural Language Modeling

Language model (LM) là bài toán ước lượng xác suất của một chuỗi từ: P(w₁, w₂, ..., wₙ). Trong NLP truyền thống, n-gram LM sử dụng Markov assumption bậc n-1, tức là xác suất của một từ chỉ phụ thuộc vào n-1 từ đứng trước. Điều này đơn giản hóa tính toán nhưng bỏ qua các phụ thuộc xa hơn.

Neural Language Model (NLM) được Bengio et al. đề xuất năm 2003 đánh dấu một bước ngoặt. Thay vì dùng lookup table để đếm xác suất, NLM sử dụng mạng neural để học một hàm xác suất liên tục (smooth probability function). Đặc biệt, NLM tự nhiên học được word embeddings như một phụ sản phẩm trong quá trình huấn luyện — đây là nguồn gốc của Word2Vec.

Ngày nay, neural language modeling đã trở nên tinh vi hơn nhiều với kiến trúc Transformer. GPT học LM theo hướng autoregressive (dự đoán từ tiếp theo), trong khi BERT sử dụng Masked Language Modeling (MLM — dự đoán các từ bị che giấu). Cả hai đều học được biểu diễn ngôn ngữ cực kỳ phong phú từ lượng dữ liệu khổng lồ, và là nền tảng của toàn bộ generation các mô hình NLP hiện đại.

---

## IV. TỔNG QUAN CÁC KIẾN TRÚC DEEP LEARNING TRONG NLP

Lịch sử phát triển của Deep Learning trong NLP là một hành trình giải quyết dần các hạn chế của kiến trúc trước đó. Mỗi thế hệ kiến trúc ra đời đều xuất phát từ một vấn đề cụ thể chưa được giải quyết thỏa đáng. Hiểu được chuỗi tiến hóa này là chìa khóa để nắm bắt bức tranh tổng thể của NLP hiện đại.

### 4.1 Feedforward Neural Network (FNN)

Feedforward Neural Network là kiến trúc deep learning đơn giản nhất, còn gọi là Multi-Layer Perceptron (MLP). Dữ liệu đầu vào (input) truyền thẳng qua các hidden layers và đến output layer, không có vòng lặp. Mỗi neuron trong một layer kết nối với tất cả neuron trong layer tiếp theo (fully connected).

Trong NLP, FNN được áp dụng đầu tiên cho các bài toán phân loại văn bản, trong đó văn bản được biểu diễn bằng một vector cố định (ví dụ: trung bình của word embeddings) và được đưa vào FNN để phân loại. Kiến trúc này đơn giản và hiệu quả cho nhiều bài toán, nhưng không xử lý tốt tính tuần tự (sequential nature) của văn bản vì nó xử lý input như một vector tĩnh, không có thứ tự.

> **Ứng dụng FNN trong NLP**
>
> • Text classification: Phân loại cảm xúc, phát hiện spam, phân loại chủ đề
>
> • Language modeling: Bengio et al. (2003) — đây là ứng dụng lịch sử quan trọng nhất
>
> • Sentence-level features: Kết hợp với TF-IDF hoặc average embeddings
>
> • Hạn chế chính: Không xử lý tốt dữ liệu tuần tự; input phải có kích thước cố định

### 4.2 Recurrent Neural Network (RNN), LSTM, GRU

Để xử lý bản chất tuần tự (sequential) của ngôn ngữ, Recurrent Neural Network (RNN) được đề xuất. RNN giải quyết vấn đề bằng cách đưa vào một hidden state hₜ được cập nhật tại mỗi bước thời gian, "nhớ" thông tin từ các từ đã xử lý trước đó: hₜ = f(hₜ₋₁, xₜ). Đây là một cơ chế bộ nhớ (memory mechanism) đơn giản nhưng có ý nghĩa lớn.

Tuy nhiên, RNN cơ bản mắc phải hai vấn đề nghiêm trọng khi chuỗi dài: vanishing gradient và exploding gradient. Khi backpropagation qua nhiều bước thời gian (BPTT — Backpropagation Through Time), gradient có xu hướng bị triệt tiêu (vanishing) hoặc bùng nổ (exploding), khiến mô hình không học được các phụ thuộc xa (long-range dependencies).

 **Long Short-Term Memory (LSTM)** , được Hochreiter & Schmidhuber đề xuất năm 1997, giải quyết triệt để vấn đề vanishing gradient thông qua cơ chế  **gating (cổng)** . LSTM có ba loại cổng: Forget Gate (quyết định thông tin nào từ cell state cũ cần quên), Input Gate (quyết định thông tin mới nào cần thêm vào), và Output Gate (quyết định phần nào của cell state được đưa vào output). Cell state hoạt động như một "conveyor belt" — thông tin quan trọng có thể truyền qua nhiều bước mà không bị suy giảm.

**Gated Recurrent Unit (GRU)** (Cho et al., 2014) là phiên bản đơn giản hóa của LSTM với chỉ hai cổng (Reset Gate và Update Gate), hiệu suất tương đương LSTM trong nhiều bài toán nhưng tính toán nhẹ hơn. Kiến trúc Bidirectional LSTM (BiLSTM) xử lý chuỗi theo cả hai chiều (trái → phải và phải → trái), đặc biệt hiệu quả cho các bài toán như NER, POS Tagging khi ngữ cảnh phía sau cũng quan trọng không kém phía trước.

> **Ưu và nhược điểm của RNN/LSTM/GRU**
>
> **Ưu điểm:**
>
> ✓ Xử lý được chuỗi có độ dài thay đổi (variable-length sequences)
>
> ✓ Chia sẻ tham số qua các bước thời gian (parameter sharing) → mô hình gọn
>
> ✓ LSTM/GRU giải quyết được long-range dependency ở mức độ nhất định
>
> **Nhược điểm:**
>
> ✗ Không thể song song hóa (parallelization) — phải xử lý tuần tự từng từ
>
> ✗ Với chuỗi rất dài (> 500 tokens), vẫn khó duy trì thông tin từ đầu chuỗi
>
> ✗ Tốc độ training chậm hơn Transformer đáng kể

### 4.3 Attention Mechanism

Attention mechanism ra đời như một giải pháp cho hạn chế của kiến trúc Encoder-Decoder (Seq2Seq) trong machine translation. Trong Seq2Seq thuần RNN, toàn bộ thông tin của câu nguồn phải được nén vào một vector context cố định (fixed-size context vector) trước khi decoder tạo ra câu đích. Đây là một nút thắt cổ chai rõ ràng, đặc biệt với câu dài.

Bahdanau et al. (2015) đề xuất một cơ chế đơn giản nhưng cực kỳ hiệu quả: thay vì chỉ dùng một context vector, mỗi bước decoding, mô hình được phép "nhìn lại" (attend to) tất cả các hidden states của encoder và tính trọng số chú ý (attention weights) α_{t,i} cho mỗi hidden state hᵢ. Trọng số này cho biết từ nguồn nào quan trọng nhất cho việc tạo ra từ đích tại bước t. Context vector tại mỗi bước là tổ hợp tuyến tính có trọng số của tất cả encoder hidden states: cₜ = Σᵢ α_{t,i} hᵢ.

Ngoài hiệu suất cải thiện rõ rệt, attention còn mang lại khả năng diễn giải (interpretability): ma trận attention weights có thể được visualize để thấy mô hình đang "chú ý" vào đâu khi dịch mỗi từ — một tính chất quan trọng cho nghiên cứu và debugging.

### 4.4 Transformer

**"Attention Is All You Need"** — tên bài báo của Vaswani et al. (2017) đã thực sự nói lên tất cả. Transformer loại bỏ hoàn toàn RNN và CNN, chỉ dùng attention mechanism, và đạt được hiệu suất vượt trội trong khi có thể song song hóa hoàn toàn quá trình training.

Kiến trúc Transformer bao gồm Encoder stack và Decoder stack. Mỗi Encoder layer có hai thành phần chính: Multi-Head Self-Attention (cho phép mỗi vị trí trong câu attend to tất cả các vị trí khác, từ đó xây dựng biểu diễn ngữ cảnh phong phú) và Position-wise Feed-Forward Network. Residual connections và Layer Normalization được sử dụng sau mỗi thành phần để ổn định quá trình training.

Self-Attention là trái tim của Transformer. Với mỗi từ trong câu, self-attention tính toán ba vector: Query (Q), Key (K), và Value (V). Điểm attention được tính bằng dot product của Q và K, chia cho căn bậc hai của chiều key để ổn định gradient, sau đó qua softmax để chuẩn hóa thành phân phối xác suất. Cuối cùng, output là tổ hợp tuyến tính có trọng số của V. Multi-head attention chạy h lần self-attention song song, mỗi "head" học được một khía cạnh quan hệ khác nhau.

Một điểm quan trọng: vì Transformer không có cơ chế tuần tự tự nhiên như RNN, Positional Encoding được thêm vào input embedding để cung cấp thông tin về vị trí tương đối và tuyệt đối của từng từ trong chuỗi.

### 4.5 Pretrained Language Models (PLMs)

Pretrained Language Models đại diện cho paradigm shift mạnh mẽ nhất trong lịch sử NLP: thay vì huấn luyện mô hình từ đầu (from scratch) cho mỗi bài toán, ta pre-train một mô hình lớn trên lượng dữ liệu văn bản khổng lồ để học biểu diễn ngôn ngữ tổng quát, sau đó fine-tune (tinh chỉnh) trên dữ liệu đặc thù của từng bài toán.

ELMo (Peters et al., 2018) là bước đầu tiên với contextualized embeddings từ BiLSTM. GPT (Radford et al., 2018) sử dụng Transformer decoder với unsupervised pre-training và supervised fine-tuning. Nhưng BERT (Devlin et al., 2018) là cột mốc thực sự thay đổi toàn bộ ngành với hai đột phá: (1) biểu diễn ngữ cảnh hai chiều thực sự (bidirectional), và (2) pre-training tasks gồm Masked Language Modeling và Next Sentence Prediction, cho phép fine-tune hiệu quả trên hầu hết mọi downstream NLP task.

Sau BERT là làn sóng các mô hình lớn hơn và mạnh hơn: RoBERTa, XLNet, T5, GPT-2, GPT-3, và ngày nay là các Large Language Models (LLMs) như GPT-4, Claude, LLaMA. Xu hướng scaling (tăng số tham số) kết hợp với lượng dữ liệu training khổng lồ và kỹ thuật alignment (RLHF) đã tạo ra các mô hình ngôn ngữ có khả năng gần với con người trong nhiều tác vụ.

| **Kiến trúc** | **Năm ra đời** | **Đặc điểm nổi bật**           | **Bài toán phù hợp**         |
| --------------------- | ----------------------- | ------------------------------------------ | -------------------------------------- |
| FNN/MLP               | 1980s-2000s             | Đơn giản, không xử lý tuần tự      | Text classification (input cố định) |
| RNN                   | 1986                    | Hidden state, xử lý tuần tự            | Sequence labeling cơ bản             |
| LSTM/GRU              | 1997/2014               | Gating, long-range memory                  | Machine translation, NER, LM           |
| Attention             | 2015                    | Soft alignment, interpretable              | MT (Seq2Seq + Attention)               |
| Transformer           | 2017                    | Full parallelization, self-attention       | Mọi NLP task (SOTA)                   |
| BERT/GPT              | 2018-nay                | Pre-training + fine-tuning, contextualized | Universal NLP backbone                 |

---

## V. PIPELINE NLP HIỆN ĐẠI VỚI DEEP LEARNING

Pipeline NLP hiện đại với Deep Learning khác biệt căn bản so với pipeline truyền thống ở chỗ: nhiều bước xử lý thủ công được thay thế bởi các thành phần học được từ dữ liệu. Dưới đây là mô tả chi tiết từng bước trong một pipeline hiện đại điển hình, từ dữ liệu thô đến ứng dụng cuối.

### Bước 1: Thu thập và tiền xử lý dữ liệu

Dữ liệu thô được thu thập từ nhiều nguồn: web crawling, databases, APIs. Tiền xử lý trong pipeline hiện đại đã đơn giản hơn nhiều so với truyền thống. Thay vì phải thực hiện stemming/lemmatization thủ công, tokenization phức tạp, hoặc loại bỏ stopwords, các mô hình Transformer hiện đại sử dụng Subword Tokenization — điển hình là BPE (Byte Pair Encoding), WordPiece, hoặc SentencePiece.

Subword tokenization chia từ thành các đơn vị subword, giúp xử lý từ hiếm và OOV words một cách tự nhiên. Ví dụ: từ "unhappiness" được chia thành ["un", "##happi", "##ness"] trong WordPiece của BERT. Điều này đặc biệt quan trọng cho các ngôn ngữ hình thái phức tạp như tiếng Việt, tiếng Ả Rập, hay tiếng Thổ Nhĩ Kỳ.

### Bước 2: Biểu diễn đầu vào (Input Representation)

Sau khi tokenize, mỗi token được chuyển thành một vector thông qua embedding layer. Trong pipeline hiện đại, embedding thường là một trong ba dạng: (1) Pre-trained word embeddings (Word2Vec, GloVe, fastText) được load và có thể fine-tune, (2) Contextual embeddings từ PLMs (BERT, RoBERTa) tự động tạo embedding phụ thuộc ngữ cảnh, hoặc (3) Learned from scratch — embedding được khởi tạo ngẫu nhiên và học cùng mô hình.

### Bước 3: Mô hình hóa (Modeling)

Đây là trái tim của pipeline. Tùy bài toán và tài nguyên, có thể chọn một trong các chiến lược: (1) Feature-based với PLMs: dùng output của PLM như feature cho một classifier nhẹ (logistic regression, SVM). (2) Fine-tuning PLMs: thêm một classification head lên PLM và fine-tune toàn bộ hoặc một phần tham số. (3) Prompt-based learning: với LLMs lớn, thiết kế prompt phù hợp để kích hoạt khả năng few-shot hoặc zero-shot của mô hình.

### Bước 4: Huấn luyện (Training)

Quá trình training bao gồm: thiết lập loss function phù hợp với bài toán (cross-entropy cho classification, MSE cho regression, CTC cho speech), chọn optimizer (Adam và các biến thể như AdamW đặc biệt phổ biến cho Transformer), learning rate scheduling (warmup + cosine decay hoặc linear decay), và các kỹ thuật regularization (dropout, weight decay, early stopping). Với PLMs, learning rate cho các layer pretrained thường nhỏ hơn nhiều so với các layer mới thêm vào (differential learning rates).

### Bước 5: Đánh giá và phân tích lỗi

Đánh giá mô hình NLP đòi hỏi sự cẩn thận về data leakage và distribution shift. Các metric phổ biến: Accuracy, F1-score (macro/micro/weighted), BLEU/ROUGE cho generation, Perplexity cho language modeling. Phân tích lỗi (error analysis) là bước không thể bỏ qua — hiểu mô hình sai ở đâu, với loại dữ liệu nào, để từ đó quyết định hướng cải thiện.

### Bước 6: Deployment và Monitoring

Pipeline production bao gồm model serving (TorchServe, TensorFlow Serving, FastAPI), tối ưu hóa inference (quantization, pruning, ONNX export), và monitoring (theo dõi data drift, model drift, latency). Với PLMs lớn, các kỹ thuật như Knowledge Distillation (học từ teacher model lớn sang student model nhỏ hơn) rất quan trọng để đưa mô hình vào production thực tế.

> **Sơ đồ Pipeline NLP hiện đại**
>
> Raw Text
>
> ↓
>
> [1] Data Collection & Cleaning (loại noise, normalize encoding)
>
> ↓
>
> [2] Subword Tokenization (BPE / WordPiece / SentencePiece)
>
> ↓
>
> [3] Input Representation (Token Embeddings + Positional Embeddings + Segment Embeddings)
>
> ↓
>
> [4] Pretrained Language Model (BERT / RoBERTa / PhoBERT cho tiếng Việt)
>
> ↓
>
> [5] Task-specific Head (Classifier / Sequence Tagger / Generator)
>
> ↓
>
> [6] Fine-tuning với task-specific data
>
> ↓
>
> [7] Evaluation & Error Analysis
>
> ↓
>
> [8] Deployment (ONNX / Quantization / Distillation)
>
> ↓
>
> Production System

---

## VI. SO SÁNH ML TRUYỀN THỐNG vs DEEP LEARNING TRONG NLP

Bảng so sánh dưới đây tổng hợp những khác biệt căn bản giữa hai paradigm. Lưu ý rằng đây không phải là cuộc chiến "ai thắng ai" — trong thực tế, lựa chọn phương pháp phụ thuộc vào bài toán cụ thể, lượng dữ liệu, tài nguyên tính toán, và yêu cầu về khả năng diễn giải.

| **Tiêu chí**        | **ML Truyền Thống**                                                                                             | **Deep Learning**                                                                                                         |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Feature Engineering         | Thủ công, cần domain expert, tốn thời gian. Ví dụ: TF-IDF + POS tags + dependency parse features cho sentiment.  | Tự động học features từ dữ liệu (representation learning). Mô hình tự khám phá các đặc trưng quan trọng.       |
| Biểu diễn dữ liệu       | Sparse, high-dimensional (BoW, TF-IDF). Vector không mang ngữ nghĩa, các từ đồng nghĩa không liên quan nhau.  | Dense, low-dimensional embeddings. Không gian vector phản ánh quan hệ ngữ nghĩa. Cosine similarity có ý nghĩa.         |
| Lượng dữ liệu cần      | Hoạt động tốt với ít dữ liệu. Logistic Regression + TF-IDF có thể đạt F1 tốt với chỉ vài trăm ví dụ. | Cần nhiều dữ liệu để học. Tuy nhiên, với Pre-trained LMs, có thể fine-tune hiệu quả với ít dữ liệu (few-shot). |
| Xử lý ngữ cảnh          | Hạn chế. n-gram giới hạn cửa sổ ngữ cảnh. HMM/CRF có Markov assumption hẹp.                                   | Mạnh mẽ. Transformer/BERT xây dựng biểu diễn phụ thuộc toàn bộ ngữ cảnh câu/đoạn.                                |
| Khả năng diễn giải      | Tốt. Trọng số feature trong SVM/LR dễ inspect. Decision tree hoàn toàn transparent.                               | Hạn chế ("black box"). Attention weights cung cấp một phần giải thích. Cần XAI techniques.                              |
| Tài nguyên tính toán    | Thấp. Chạy được trên CPU thông thường. Training nhanh với dataset nhỏ.                                       | Cao. GPU/TPU gần như bắt buộc cho training. Inference cũng nặng hơn với mô hình lớn.                                 |
| Transfer Learning           | Hạn chế. Phần lớn không có cơ chế chuyển giao tri thức hiệu quả giữa các domain.                          | Rất mạnh. Pre-train → Fine-tune là paradigm chủ đạo. Một BERT model dùng được cho hàng trăm downstream tasks.     |
| Đa ngôn ngữ              | Mỗi ngôn ngữ cần pipeline riêng. Rất tốn kém để xây dựng cho ngôn ngữ ít tài nguyên.                   | Multilingual models (mBERT, XLM-R) xử lý 100+ ngôn ngữ với một mô hình duy nhất.                                       |
| Hiệu suất trên benchmark | Cạnh tranh trên bài toán nhỏ, ít dữ liệu. Bão hòa nhanh khi thêm dữ liệu.                                  | Đạt SOTA trên hầu hết benchmark NLP. Tiếp tục cải thiện khi scale dữ liệu và mô hình.                             |
| Thời gian phát triển     | Nhanh hơn cho prototype. Feature engineering có thể lặp nhanh với domain expert.                                   | Chậm hơn do phải xử lý data pipeline, GPU setup, hyperparameter tuning phức tạp hơn.                                    |
| Robustness                  | Nhạy cảm với feature selection. Ít robustness với noise và adversarial examples.                                  | Robust hơn với noise nhờ representation phong phú, nhưng dễ bị adversarial attacks tinh vi.                              |

> **Khi nào nên dùng ML Truyền Thống?**
>
> • Dữ liệu labeled rất ít (< 1000 mẫu) và không có PLM phù hợp cho domain.
>
> • Yêu cầu tốc độ inference cực nhanh trên CPU (real-time embedded systems).
>
> • Yêu cầu khả năng diễn giải cao (regulated industries: y tế, pháp lý, tài chính).
>
> • Bài toán đơn giản mà ML truyền thống đã giải quyết tốt (spam filter, keyword matching).
>
> • Tài nguyên tính toán cực kỳ hạn chế (IoT devices, edge computing).

---

## VII. VÍ DỤ MINH HỌA THỰC TẾ CHO TỪNG HƯỚNG TIẾP CẬN

Phần này trình bày ba bài toán NLP kinh điển và so sánh cách hai paradigm tiếp cận chúng trong thực tế, từ thiết kế đặc trưng đến kiến trúc mô hình.

### 7.1 Bài toán phân tích cảm xúc (Sentiment Analysis)

#### Hướng tiếp cận ML Truyền Thống:

Bước 1: Thu thập corpus review sản phẩm (ví dụ: 10,000 review Shopee) với nhãn tích cực/tiêu cực/trung tính. Bước 2: Tiền xử lý gồm lowercase, loại dấu câu, loại stopwords, tokenize. Bước 3: Feature engineering — TF-IDF (unigram + bigram) với vocabulary khoảng 50,000 từ, thêm các lexicon-based features từ VnSentiWordNet, thêm negation features (xác định phạm vi phủ định). Bước 4: Train SVM với RBF kernel hoặc Logistic Regression với L2 regularization. Kết quả điển hình: F1 ≈ 82-85% trên test set.

#### Hướng tiếp cận Deep Learning:

Bước 1: Cùng corpus, nhưng tiền xử lý tối giản hơn (không cần loại stopwords, stemming). Bước 2: Load PhoBERT (BERT được pre-train trên 20GB văn bản tiếng Việt) — một công cụ đã học được ngữ nghĩa phong phú của tiếng Việt. Bước 3: Thêm một classification layer (linear) lên [CLS] token output của PhoBERT. Bước 4: Fine-tune với learning rate nhỏ (2e-5) trong 3-5 epochs. Kết quả điển hình: F1 ≈ 91-94% — cải thiện đáng kể chỉ với vài giờ fine-tuning.

### 7.2 Bài toán nhận dạng thực thể có tên (Named Entity Recognition)

#### Hướng tiếp cận ML Truyền Thống (CRF):

CRF là lựa chọn cổ điển cho NER và vẫn cạnh tranh trong nhiều tình huống. Features thủ công bao gồm: từ hiện tại, từ trước/sau (window ±2), prefix/suffix 2-3 ký tự, POS tag, chunk tag, trong gazetteer hay không (danh sách tên người/địa danh đã biết), regex patterns (chữ hoa đầu, chứa số, chứa dấu gạch ngang). Với BIO tagging scheme, CRF học được các ràng buộc cấu trúc (ví dụ: I-PER phải theo sau B-PER hoặc I-PER). Kết quả: F1 ≈ 75-80% trên benchmark tiếng Việt.

#### Hướng tiếp cận Deep Learning (BiLSTM-CRF → BERT-CRF):

BiLSTM-CRF là kiến trúc hybrid thành công: BiLSTM học biểu diễn ngữ cảnh hai chiều cho mỗi từ, CRF layer học các ràng buộc chuyển trạng thái giữa các nhãn. Với character-level embedding thêm vào (học morphological features tự động), F1 đạt ≈ 86-89%. Với BERT/PhoBERT làm backbone, chỉ cần thêm linear CRF layer, F1 vượt 92% — gần mức human performance trên nhiều benchmark.

### 7.3 Bài toán dịch máy (Machine Translation) Việt-Anh

#### Hướng tiếp cận truyền thống (Statistical MT — SMT):

SMT (Moses framework) bao gồm: Translation Model (TM) học từ parallel corpus câu-câu, ước lượng xác suất dịch P(f|e) dùng word alignment (GIZA++), Language Model (LM) n-gram để đảm bảo câu đích tự nhiên, và Reordering Model xử lý sự khác biệt thứ tự từ. Hệ thống cần nhiều tuning thủ công (MERT, MIRA) để cân bằng các thành phần. BLEU score điển hình trên WMT: 25-30.

#### Hướng tiếp cận Deep Learning (Neural MT — NMT với Transformer):

Kiến trúc Transformer (fairseq, MarianMT) end-to-end học mọi thứ từ parallel data: không cần word alignment thủ công, không cần feature engineering, không cần reordering rules riêng. Với kỹ thuật huấn luyện hiện đại (back-translation, multi-lingual pre-training với mBART hay M2M-100), BLEU score đạt 35-45+ — cải thiện đáng kể. Hơn nữa, NMT tự nhiên xử lý được các cấu trúc dài, idioms, và ngữ cảnh liên câu.

---
**© Tài liệu giảng dạy học phần "Deep Learning trong NLP"**
*Vui lòng không phân phối ngoài phạm vi lớp học mà không có sự đồng ý của giảng viên.*
---
