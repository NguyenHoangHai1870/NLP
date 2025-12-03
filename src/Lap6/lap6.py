from transformers import pipeline
# 1. Tải pipeline "fill-mask"
# Pipeline này sẽ tự động tải một mô hình mặc định phù hợp (thường là một biến thể của BERT)
mask_filler = pipeline("fill-mask")
# 2. Câu đầu vào với token [MASK]
input_sentence = "Hanoi is the <mask> of Vietnam."
# 3. Thực hiện dự đoán
# top_k=5 yêu cầu mô hình trả về 5 dự đoán hàng đầu
predictions = mask_filler(input_sentence, top_k=5)
# 4. In kết quả
print(f"Câu gốc: {input_sentence}")
for pred in predictions:
  print(f"Dự đoán: '{pred['token_str']}' với độ tin cậy: {pred['score']:.4f}")
  print(f" -> Câu hoàn chỉnh: {pred['sequence']}")

# 1 — Mô hình có đoán đúng từ capital không?
# Có.
# Mô hình distilRoBERTa-base đã dự đoán: capital độ tin cậy 0.9341
# Đây là dự đoán đúng và có xác suất rất cao (93%), vượt xa các từ còn lại.
# 2 — Tại sao Encoder-only như BERT lại phù hợp cho tác vụ này?
# Mô hình đã hiểu ngữ cảnh cả hai phía (trước và sau ).
# Nó dùng bidirectional self-attention, nên có thể nhìn toàn bộ câu.
# → Nhờ đó nó đánh giá rằng từ hợp lý nhất chính là capital.

from transformers import pipeline
# 1. Tải pipeline "text-generation"
# Pipeline này sẽ tự động tải một mô hình phù hợp (thường là GPT-2)
generator = pipeline("text-generation")
# 2. Đoạn văn bản mồi
prompt = "The best thing about learning NLP is"
# 3. Sinh văn bản
# max_length: tổng độ dài của câu mồi và phần được sinh ra
# num_return_sequences: số lượng chuỗi kết quả muốn nhận
generated_texts = generator(prompt, max_length=50, num_return_sequences=1)
# 4. In kết quả
print(f"Câu mồi: '{prompt}'")
for text in generated_texts:
  print("Văn bản được sinh ra:")
  print(text['generated_text'])

"""
1.Kết quả sinh ra có hợp lý không?
Không hợp lý.
Lý do:
Nội dung bị lặp lại nhiều câu, ví dụ:
"The best thing about learning NLP is that it's easy to understand…" (lặp lại 2 lần)

"What are these things?" (lặp lại 2 lần)

Logic bị loãng, không theo mạch rõ ràng.

Một số câu không có ý nghĩa rõ ràng hoặc không khớp văn cảnh, như:

“Let’s say you’ve got a book. You've got your headband on.” – nội dung này không liên quan đến NLP.

Kết đoạn bị cắt cụt / unfinished sentence: “It’s about learning to teach” → rõ ràng mô hình dừng đột ngột.

2. Tại sao các mô hình Decoder-only như GPT lại phù hợp cho tác vụ này?
Decoder-only (GPT) có các đặc điểm khiến nó rất phù hợp để xử lý các task dạng sinh văn bản tự do như:

viết đoạn văn,

trả lời câu hỏi,

tóm tắt,

giải thích,

tiếp nối một đoạn văn đã cho.

Đặc điểm quan trọng:

Tối ưu cho "next-token prediction" → xuất sắc trong việc sinh văn bản
Kiến trúc GPT được train để:

dự đoán token tiếp theo dựa trên tất cả token trước.

→ Phù hợp cho việc sinh tiếp tục đoạn văn mà bạn cung cấp.

Không cần encoder riêng → xử lý input + output trong một chuỗi duy nhất
Điều này khiến:

prompt → context

model sinh tiếp → completion

→ tốc độ nhanh, làm tốt các tác vụ tự nhiên như kể chuyện, hoàn thành câu, mở rộng đoạn văn.

Causal Attention giúp văn bản mạch lạc theo thời gian
Decoder-only dùng mask để đảm bảo token sau không nhìn “tương lai”.

→ Văn bản sinh ra có tính “tuần tự”, giống như con người đang viết.

Được train trên dữ liệu đa dạng → rất biết cách viết, kể chuyện, mô phỏng ngôn ngữ tự nhiên
Do đó, khi bạn đưa một đoạn văn vào, GPT có thể:

bắt chước văn phong,

tiếp tục câu chuyện,

tạo đoạn văn tương tự.

(B) Nhưng vì sao vẫn xuất hiện lỗi lặp / vô nghĩa như trong output?

Input không mang tính chỉ dẫn (instruction) → mô hình chỉ “đoán tiếp”
Đoạn bạn đưa vào không chứa:

câu hỏi,

yêu cầu,

mục tiêu sinh văn bản.

Nó chỉ là một đoạn văn → GPT sẽ tiếp tục đoạn văn theo thống kê, dẫn đến:

lặp,

lộn xộn ý tưởng,

mất kiểm soát mạch logic.

Absence of task grounding (không định nghĩa tác vụ)
Bạn không nói:

"Hãy tóm tắt"

"Hãy viết lại"

"Hãy phân tích"

"Hãy tiếp tục một cách logic"

→ GPT không biết mình nên tiếp tục theo hướng nào, nên sinh ra babbling (văn vô nghĩa).

Mô hình nhỏ / temperature cao → dễ rơi vào vòng lặp
Decoder-only có xu hướng:

nhắc lại cấu trúc câu,

lặp ý,

lặp câu hỏi.

Không có kiểm soát bởi hệ thống hoặc instruction
Nếu không có prompt dạng hệ thống:

“Hãy tiếp tục đoạn văn theo cách mạch lạc” thì mô hình sẽ sinh tự do và dễ lạc hướng.
"""


import torch
from transformers import AutoTokenizer, AutoModel


# 1. Chọn một mô hình BERT
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
# 2. Câu đầu vào
sentences = ["This is a sample sentence."]
# 3. Tokenize câu
# padding=True: đệm các câu ngắn hơn để có cùng độ dài
# truncation=True: cắt các câu dài hơn
# return_tensors='pt': trả về kết quả dưới dạng PyTorch tensors
inputs = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
# 4. Đưa qua mô hình để lấy hidden states
# torch.no_grad() để không tính toán gradient, tiết kiệm bộ nhớ
with torch.no_grad():
  outputs = model(**inputs)
# outputs.last_hidden_state chứa vector đầu ra của tất cả các token
last_hidden_state = outputs.last_hidden_state
# shape: (batch_size, sequence_length, hidden_size)
# 5. Thực hiện Mean Pooling
# Để tính trung bình chính xác, chúng ta cần bỏ qua các token đệm (padding tokens)
attention_mask = inputs['attention_mask']
mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
sentence_embedding = sum_embeddings / sum_mask
# 6. In kết quả
print("Vector biểu diễn của câu:")
print(sentence_embedding)
print("\nKích thước của vector:", sentence_embedding.shape)

"""
1.Kích thước vector biểu diễn là bao nhiêu? Và nó tương ứng với tham số nào của BERT?
pooled_sentence.size(): torch.Size([1, 384])

Vector biểu diễn có chiều = 384.

2. Vì sao cần dùng attention_mask khi thực hiện Mean Pooling?
Trong Sentence-BERT, mean pooling = trung bình các vector token:

sentence_embedding = mean(hidden_states[tokens])

Nhưng: Transformer tokenizer dùng padding để đưa tất cả câu về cùng độ dài (max_length).

Ví dụ câu thật có 7 token, nhưng được pad thành 32 token:

[CLS] Hanoi is the capital ... [PAD] [PAD] [PAD] ...

Nếu mean pooling mà không mask, bạn sẽ tính trung bình cả PAD, khiến vector:

bị kéo về 0 (vì embedding của PAD gần như vector zero),

làm giảm chất lượng embedding,

làm sai độ tương đồng giữa câu.

Attention_mask đảm bảo chỉ lấy trung bình các token thực, không lấy PAD
"""