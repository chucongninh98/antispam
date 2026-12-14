import os, requests, streamlit as st
API = os.getenv("API", "http://localhost:8000")
st.title("Quản trị lọc spam")
s = requests.get(f"{API}/stats").json()
st.bar_chart(s["predictions"]); st.metric("Số phản hồi", s["feedback"]); st.metric("Drift (PSI)", "chưa đủ dữ liệu" if s["drift_psi"] is None else round(s["drift_psi"], 3))
text = st.text_area("Tin nhắn")
if st.button("Kiểm tra") and text:
    st.write(requests.post(f"{API}/predict", json={"text": text}).json()["label"])
label = st.selectbox("Nhãn đúng", s["labels"])
if st.button("Gửi phản hồi") and text:
    requests.post(f"{API}/feedback", json={"text": text, "label": label}); st.success("Đã lưu")
if st.button("Tìm tin tương tự") and text:
    st.table(requests.post(f"{API}/similar", json={"text": text}).json())
