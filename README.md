NLP & Big Data Analytics Practicum
Giới thiệu (Overview)
Repository này chứa tập hợp các bài thực hành (Labs) thuộc môn học Xử lý ngôn ngữ tự nhiên (NLP) và Xử lý dữ liệu lớn (Big Data). Dự án bao gồm các triển khai từ cơ bản đến nâng cao, đi từ việc xây dựng thuật toán thủ công (from scratch), sử dụng các pipeline xử lý dữ liệu lớn với Apache Spark, đến việc áp dụng các mô hình Deep Learning (RNN/LSTM) và Transformers (BERT/GPT).

Mục tiêu của dự án là cung cấp cái nhìn toàn diện về quy trình xử lý văn bản, trích xuất đặc trưng, và xây dựng mô hình phân loại/sinh văn bản.

Cấu trúc dự án (Directory Structure)
Cấu trúc thư mục được tổ chức như sau:

Plaintext
```
./
├── src/                 # Mã nguồn Python/Scala (Modules & Classes tái sử dụng)
│   ├── Lab1/            # Source code cho Tokenizer & Vectorizer thủ công
│   ├── Lab2/            # Source code pipeline NLP với Spark MLlib
│   └── ...
├── report/              # Báo cáo chi tiết cho từng bài Lab (.md, .pdf)
├── notebook/            # Jupyter Notebooks để chạy thực nghiệm nhanh
│   ├── Lab1.pdf
│   ├── Lab2.pdf
│   ├── Lab3_part1.pdf
│   └── ...
├── test/                # Mã nguồn kiểm thử (Unit tests)
├── data/                # Dữ liệu đầu vào (Datasets)
│   ├── en_ewt-ud-train.txt
│   ├── sentiments.csv
│   ├── c4-train.json.gz
│   └── ...
├── .gitignore           # Cấu hình loại bỏ file rác/tạm
└── README.md            # Tài liệu hướng dẫn tổng quan

```
Danh sách các bài thực hành (Labs)
[Lab 1] Xây dựng Tokenizer và Vectorizer
```
Mục tiêu: Hiểu bản chất của việc tách từ và biểu diễn văn bản dạng túi từ (Bag of Words) mà không dùng thư viện có sẵn.

Nội dung chính:

Triển khai RegexTokenizer và SimpleTokenizer.

Xây dựng CountVectorizer để tạo bộ từ vựng và ma trận tần suất.

Kỹ thuật: Python, Regular Expressions (Regex).
```
[Lab 2] Building a Spark NLP Pipeline
```
Mục tiêu: Làm quen với xử lý dữ liệu lớn sử dụng Spark MLlib.

Nội dung chính:

Xây dựng pipeline: Tokenizer → StopWordsRemover → Word2Vec → Normalizer.

Thực hiện phân loại văn bản đơn giản với Logistic Regression và tính Cosine Similarity.

Kỹ thuật: Apache Spark, Scala/Python.
```
[Lab 3] Word Embeddings with Word2Vec
```
Mục tiêu: Nghiên cứu các phương pháp biểu diễn từ (Word Embeddings) và trực quan hóa dữ liệu nhiều chiều.

Nội dung chính:

Sử dụng Pre-trained model GloVe để tìm từ đồng nghĩa.

Huấn luyện Word2Vec trên dữ liệu riêng (UD English & C4).

Giảm chiều và trực quan hóa vector bằng PCA và t-SNE.

Kỹ thuật: Gensim, Scikit-learn, Matplotlib.
```
[Lab 4] Text Classification
```
Mục tiêu: So sánh hiệu năng giữa phương pháp truyền thống (Scikit-learn) và Big Data (Spark).

Nội dung chính:

Baseline: TF-IDF + Logistic Regression (đạt Accuracy ~83.5%).

Spark: HashingTF + IDF + Logistic Regression (đạt Accuracy ~73.9%).

Cải tiến: Thử nghiệm Naive Bayes với N-grams.
```
[Lab 5] Evaluation Criteria: RNNs for Text and Token Classification
```
Mục tiêu: Ứng dụng mạng nơ-ron tái phát cho các bài toán phân loại chuỗi và gán nhãn chuỗi.

Nội dung chính:

Intent Classification: So sánh TF-IDF, Word2Vec Avg, LSTM (Scratch vs Pre-trained).

POS Tagging: Sử dụng RNN đơn giản để gán nhãn từ loại.

NER: Sử dụng Bi-LSTM để nhận diện thực thể tên riêng.

Kỹ thuật: PyTorch, LSTM, Bi-LSTM.
```
[Lab 6] Transformers: Encoder & Decoder
```
Mục tiêu: Tiếp cận các mô hình ngôn ngữ hiện đại (State-of-the-art).

Nội dung chính:

Encoder (BERT): Ứng dụng cho bài toán Masked Language Modeling (Fill-mask) và trích xuất embedding.

Decoder (GPT-2): Ứng dụng cho bài toán sinh văn bản (Text Generation).

Kỹ thuật: Hugging Face Transformers.
```
Yêu cầu cài đặt (Requirements)
Dự án yêu cầu môi trường Python 3.x và Java (cho Spark). Các thư viện chính bao gồm:
```
Core: numpy, pandas, matplotlib

Machine Learning: scikit-learn

Deep Learning: torch (PyTorch)

NLP: gensim, transformers (Hugging Face), nltk

Big Data: pyspark
```
Để cài đặt các thư viện Python, chạy lệnh:
```
Bash

pip install numpy pandas scikit-learn torch transformers gensim pyspark
```
Hướng dẫn chạy (Usage)

Clone repository:
```
Bash

git clone <repository_url>
cd <repository_name>
```
Chạy Notebooks: Đa số các bài thực hành được thiết kế để chạy trên Google Colab hoặc Jupyter Notebook.
```
Truy cập thư mục notebook/.

Mở file .ipynb tương ứng (hoặc upload lên Colab).

Thực hiện upload dữ liệu vào môi trường (nếu chạy trên Colab) theo hướng dẫn trong từng notebook.
```
Chạy mã nguồn Spark (Lab 2): Di chuyển vào thư mục chứa code Scala/Spark và sử dụng sbt (nếu dùng Scala) hoặc python (nếu dùng PySpark):
```
Bash

# Ví dụ minh họa
cd src/Lab2
sbt run
```
