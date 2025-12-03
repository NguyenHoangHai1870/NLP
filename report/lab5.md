# Lab 5 – Report

BÁO CÁO THỰC HÀNH LAB 5: RNNs FOR TEXT AND TOKEN CLASSIFICATION

Cấu trúc thư mục dự án (Directory Structure)

├── data/                                # Thư mục chứa dữ liệu (Dataset)
│  
├── notebook/                            # Thư mục chứa Jupyter Notebooks (Mã nguồn chính)
│   ├── Lab5_part1.pdf                    
│   ├── Lab5_part2.pdf  
│   ├── Lab5_part3.pdf  
│   ├── Lab5_part4.pdf  
│
├── report/                              # Thư mục chứa báo cáo
│   └── lap5.md                          # File báo cáo chi tiết này
│
├── src/                                 # Mã nguồn Python (Modules/Classes tái sử dụng)
│   └── Lap5
├── .gitignore                           # File cấu hình bỏ qua file rác (tmp, __pycache__)
└── README.md                            # Hướng dẫn chạy và tổng quan dự án



PART 1: TÌM HIỂU VỀ RNNs VÀ PHÂN LOẠI TOKEN (15%)
1. Nghiên cứu lý thuyết

Tôi đã hoàn thành việc nghiên cứu các tài liệu được cung cấp để nắm vững nền tảng lý thuyết cần thiết cho bài thực hành:

Kiến trúc mạng RNN: Hiểu rõ cấu trúc và cơ chế hoạt động của Recurrent Neural Networks (RNNs), Long Short-Term Memory (LSTMs), và Gated Recurrent Units (GRUs).

BPTT: Nắm vững cơ chế Backpropagation Through Time để huấn luyện mạng trên dữ liệu chuỗi.

Phân loại Token: Hiểu sự khác biệt giữa:

Sequence Classification (Many-to-One, ví dụ phân loại cảm xúc)

Token Classification (Many-to-Many, ví dụ POS Tagging, NER)

2. Thực hành PyTorch cơ bản

Hoàn thành bài tập làm quen PyTorch trong lab5_pytorch_introduction.md, bao gồm:

Thao tác Tensor: tạo tensor, kiểm tra shape, dtype, device.

Đại số tuyến tính: cộng, nhân vô hướng, nhân ma trận.

Indexing & Reshaping: slicing, dùng view() để đổi shape.

Autograd: tính đạo hàm tự động, kiểm chứng.

Xây dựng Model: triển khai lớp MyFirstModel kế thừa nn.Module với Embedding, Linear, ReLU.

PART 2: RNNs CHO PHÂN LOẠI VĂN BẢN (35%)

Dữ liệu: Intent Classification – HWU Dataset.
Tôi đã triển khai và so sánh 4 mô hình:

Task 1: TF-IDF + Logistic Regression (Baseline 1)

Sử dụng TfidfVectorizer(max_features=5000)

Huấn luyện Logistic Regression

Kết quả:

Accuracy: ~83.5%

Macro F1-score: 0.83536

Nhận xét:
Đây là mô hình tốt nhất. TF-IDF khai thác tốt các từ khóa đặc trưng trong câu – phù hợp với bộ dữ liệu HWU.

Task 2: Word2Vec + Dense Layer (Baseline 2)

Huấn luyện Word2Vec (dim=100)

Lấy trung bình embedding → đưa vào Dense

Kết quả:

Macro F1-score: 0.149

Nhận xét:
Việc lấy trung bình embedding khiến mất thông tin thứ tự từ → mô hình kém hiệu quả.

Task 3: LSTM với Pre-trained Embeddings

Embedding layer khởi tạo từ Word2Vec Task 2 (đóng băng)

Sau đó đưa vào LSTM

Kết quả:

Macro F1-score: 0.036

Nhận xét:
Kém nhất. Embedding pre-trained trên tập nhỏ → không tổng quát, đóng băng khiến mô hình không học được gì thêm.

Task 4: LSTM Train-from-Scratch

Embedding khởi tạo ngẫu nhiên và học end-to-end

Kết quả:

Macro F1-score: 0.14959

Nhận xét:
Tương đương Word2Vec Avg.
Tuy nhiên vẫn thấp hơn TF-IDF rất nhiều.

Task 5: So sánh và phân tích
Bảng so sánh F1-score
Mô hình	Macro F1
TF-IDF + Logistic Regression	0.8353
LSTM (Scratch)	0.1495
Word2Vec Avg + Dense	0.1490
LSTM (Pre-trained)	0.0362
Kết luận phân tích

TF-IDF mạnh nhất → vì dataset nhiều từ khóa rõ ràng, không cần học ngữ cảnh sâu.

LSTM thất bại → do:

Dữ liệu train nhỏ (~9000 mẫu)

64 lớp → quá khó cho mô hình sâu

Dễ overfitting hoặc underfitting

Lợi thế lý thuyết của LSTM: xử lý câu phức tạp tốt hơn, ví dụ câu có phủ định hoặc ràng buộc ngữ nghĩa.

PART 3: PART-OF-SPEECH TAGGING VỚI RNN (25%)
Task 1: Chuẩn bị dữ liệu

Dataset: UD English-EWT

Vocabulary: 19,675 từ

Tagset: 17 nhãn POS

Sử dụng Dataset + DataLoader để batch hóa.

Task 2: Mô hình RNN

Class: SimpleRNNForTokenClassification

Embedding Layer (dim=128)

RNN Layer (hidden_dim=128)

Fully Connected → 17 nhãn

Task 3: Huấn luyện và đánh giá

5 epochs

Loss: 1.05 → 0.27

Kết quả:

Train Accuracy: 93.05%

Dev Accuracy: 87.08%

Nhận xét:
RNN xử lý tốt bài toán POS Tagging nhờ khả năng học ngữ cảnh cục bộ.

PART 4: NAMED ENTITY RECOGNITION (NER) VỚI RNN (25%)
Task 1: Chuẩn bị dữ liệu

Dataset: CoNLL-2003

Vocabulary: 23,625 từ

Số nhãn: 9 nhãn (O, B-PER, I-PER, B-ORG, …)

Task 2: Bi-LSTM Model

Lý do dùng Bi-LSTM: dùng ngữ cảnh hai chiều (quá khứ + tương lai).

Embedding dim: 100

Hidden dim: 128

Bidirectional = True

Task 3: Huấn luyện và đánh giá

3 epochs

Loss: 0.59 → 0.15

Kết quả:

Validation Accuracy: 91.97%

Thử nghiệm thực tế

Câu:
“VNU University is located in Hanoi”

Dự đoán:

VNU → B-PER

University → I-PER

Hanoi → B-LOC

Nhận xét:
Mô hình phân loại đúng địa danh, nhưng nhầm "VNU University" thành PER → thiếu kiến thức phân biệt ORG/PER.

KHÓ KHĂN VÀ GIẢI PHÁP (YÊU CẦU CHUNG)
1. Độ dài chuỗi không đồng nhất

Khó khăn: Batch chứa câu ngắn + câu dài → không thể ghép tensor.
Giải pháp:

Dùng pad_sequence

Sử dụng ignore_index trong CrossEntropyLoss.

2. Device mismatch (CPU vs GPU)

Khó khăn: Gặp lỗi tensor trên CPU nhưng model trên GPU.
Giải pháp:

Kiểm tra GPU: torch.cuda.is_available()

Gọi .to(device) cho mọi tensor + model.

3. Hiệu năng thấp của LSTM trong phân loại văn bản

Khó khăn: Kết quả quá thấp so với TF-IDF.
Giải pháp:

Điều chỉnh Learning Rate

Cho phép fine-tuning embedding

Thêm Attention

Chuyển sang Transformer (BERT) để lấy ngữ cảnh tốt hơn.
