# Lab 6 – Part 1 Report

BÁO CÁO LAB 6 – MÔ HÌNH ENCODER / DECODER VÀ PIPELINE NLP


Cấu trúc thư mục dự án (Directory Structure)

├── data/                                # Thư mục chứa dữ liệu (Dataset)
│  
├── notebook/                            # Thư mục chứa Jupyter Notebooks (Mã nguồn chính)
│   ├── Lab6_part1.pdf                  
│   
├── report/                              # Thư mục chứa báo cáo
│   └── lap6.md                          # File báo cáo chi tiết này
│
├── src/                                 # Mã nguồn Python (Modules/Classes tái sử dụng)
│   └── Lap6
├── .gitignore                           # File cấu hình bỏ qua file rác (tmp, __pycache__)
└── README.md                            # Hướng dẫn chạy và tổng quan dự án

1. Mục tiêu bài thực hành

Bài thực hành giúp sinh viên:

Hiểu sự khác biệt giữa hai kiến trúc Encoder-only (BERT) và Decoder-only (GPT).

Ứng dụng pipeline của thư viện Transformers để thực hiện:

Masked Language Modeling (MLM) với BERT.

Text Generation với GPT-2.

Trích xuất embedding câu bằng BERT và Mean Pooling.

Phân tích chất lượng kết quả sinh ra từ mô hình.

Giải thích tại sao mỗi loại mô hình phù hợp cho các tác vụ khác nhau.

2. Nội dung và các bước thực hiện
2.1. Thí nghiệm 1 – Masked Language Modeling với pipeline “fill-mask”
Bước 1 – Tải pipeline

Sử dụng:

mask_filler = pipeline("fill-mask")


Pipeline mặc định tải mô hình distilroberta-base.

Bước 2 – Tạo câu có chứa token <mask>
"Hanoi is the <mask> of Vietnam."

Bước 3 – Dự đoán 5 từ có khả năng cao nhất

Mô hình trả ra:

“capital” – 0.9341

“Republic” – 0.0300

“Capital” – 0.0105

“birthplace” – 0.0054

“heart” – 0.0014

Nhận xét

Mô hình dự đoán chính xác từ “capital” với xác suất vượt trội (93%).

Các từ còn lại có xác suất rất thấp → mô hình hiểu đúng ngữ cảnh hai phía trước–sau.

2.2. Thí nghiệm 2 – Text Generation với pipeline “text-generation”
Bước 1 – Tải pipeline
generator = pipeline("text-generation")


Pipeline mặc định dùng GPT-2 (decoder-only).

Bước 2 – Câu mồi
"The best thing about learning NLP is"

Bước 3 – Sinh văn bản

Mô hình sinh ra một đoạn khoảng 50 token.

Nhận xét về chất lượng sinh văn bản

Kém hợp lý, thể hiện qua các vấn đề:

Lặp ý, lặp câu

“The best thing about learning NLP is…” xuất hiện 2 lần.

“What are these things?” lặp lại.

Logic không mạch lạc

Đột ngột xuất hiện câu phi lý như:

“You've got your headband on.”

Câu kết bị cụt

“…It’s about learning to teach” (không hoàn chỉnh).

Kết luận

Mô hình GPT-2 có khả năng sinh văn bản, nhưng output không kiểm soát, đặc biệt khi không có hướng dẫn (instruction).

2.3. Thí nghiệm 3 – Tạo câu embedding bằng BERT + Mean Pooling
Mô hình sử dụng

bert-base-uncased

Các bước chính

Tokenize câu → padding, truncation, attention mask.

Cho input đi qua BERT để lấy last_hidden_state.

Mean Pooling:

Nhân hidden states với attention mask.

Cộng theo chiều sequence.

Chia tổng cho số lượng token hợp lệ.

Kết quả

Nhận được một vector có kích thước:

(batch_size=1, embedding_dim=768)


Đây là embedding biểu diễn toàn bộ câu theo đặc trưng ngữ nghĩa.

3. Phân tích và Giải thích
3.1. Vì sao Encoder-only (BERT) phù hợp cho Masked LM?

Bidirectional self-attention

Token tại vị trí <mask> nhìn được toàn bộ câu trước và sau.

→ Giúp mô hình hiểu đầy đủ ngữ cảnh hai chiều.

Mục tiêu huấn luyện gốc là MLM

BERT được train để điền vào chỗ trống → đúng với task bài lab.

Không cần sinh tiếp văn bản

Nhiệm vụ chỉ là tìm “từ thiếu”, không cần câu mới.

→ BERT là mô hình lý tưởng cho tác vụ fill-mask.

3.2. Vì sao Decoder-only (GPT) phù hợp cho Text Generation?

Causal attention (attention một chiều)

Mỗi token chỉ nhìn token trước nó.

→ Tối ưu cho nhiệm vụ sinh token tiếp theo.

Được huấn luyện theo mục tiêu Next Token Prediction

GPT học cách dự đoán "từ tiếp theo hợp lý nhất".

→ Quá phù hợp để mở rộng văn bản từ một prompt.

Không có encoder riêng → tốc độ sinh nhanh

Một chuỗi liên tục input + output.

Sinh sáng tạo, phong phú

Phù hợp viết truyện, mô phỏng phong cách, đối thoại,...

→ GPT là lựa chọn tự nhiên cho text generation.

3.3. Tại sao GPT sinh ra văn bản lộn xộn / lặp?

Prompt không yêu cầu rõ ràng
GPT chỉ hiểu rằng phải “tiếp tục câu”, không biết mục tiêu cụ thể.

Mô hình GPT-2 quá nhỏ

Không mạnh bằng GPT 3.5/4 → dễ lặp.

Không có instruction-based training như ChatGPT
→ output thiếu kiểm soát.

max_length nhỏ → dừng đột ngột
→ sinh câu cụt.

4. Những khó khăn gặp phải và cách giải quyết
Khó khăn 									 Nguyên nhân									Giải pháp
Câu sinh ra bị lặp hoặc vô nghĩa					GPT không được ràng buộc nhiệm vụ					Thêm instruction; dùng mô hình lớn hơn
Mô hình fill-mask tự tải distilroberta-base → cảnh báo			  Không chỉ định model cụ thể				         	  Chỉ định model rõ ràng trong pipeline
Text Generation bị cắt cụt						     max_length quá nhỏ						        	Sử dụng max_new_tokens
Embedding dễ bị ảnh hưởng padding					  Padding token có giá trị = 0						    Mean Pooling với attention mask
