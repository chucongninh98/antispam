# Lọc spam và tin nhắn độc hại (đề tài 12)
1. pip install -r requirements.txt
2. python prepare.py && python train.py
3. docker compose up --build   -> API :8000/docs, admin :8501
4. Feedback loop: python train.py && docker compose restart api
DistilBERT: xem train_distilbert.py (Colab GPU).
Dữ liệu: ViHSD (UIT, chỉ dùng cho nghiên cứu, phải trích dẫn bài báo trong repo sonlam1102/vihsd); SMS spam tiếng Việt (repo HuynhPhong385).
