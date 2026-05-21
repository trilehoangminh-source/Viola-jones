import cv2

# 1. Load file model xml đã train xong vào 
face_cascade = cv2.CascadeClassifier('D:\STUDY_WITH_ME\HK252\Thi_Giac_May\Viola-Jones\cascade.xml')

# 2. Mở webcam (số 0 là camera mặc định của laptop)
cap = cv2.VideoCapture(0)

print("Bấm phím 'q' trên bàn phím để thoát chương trình.")

while True:
    # Đọc từng khung hình từ webcam
    ret, frame = cap.read()
    if not ret:
        print("Không tìm thấy webcam.")
        break

    # Lật ngược ảnh theo chiều ngang để thuận mắt giống như soi gương
    frame = cv2.flip(frame, 1)

    # Chuyển ảnh về màu xám (Grayscale) vì Haar Cascade chỉ xử lý ảnh xám
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Tiến hành nhận diện khuôn mặt
    # - scaleFactor=1.1: Quét ảnh theo nhiều kích thước khác nhau
    # - minNeighbors=5: Số khung trùng nhau tối thiểu để chốt đó là khuôn mặt (giảm nhiễu)
    # - minSize=(30, 30): Kích thước khuôn mặt tối thiểu có thể nhận diện
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))

    # Vẽ hình chữ nhật màu xanh lá bao quanh những khuôn mặt tìm được
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, 'Face Detected', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Hiển thị kết quả ra màn hình
    cv2.imshow('Webcam Test Haar Cascade', frame)

    # Nếu bấm phím 'q' thì thoát vòng lặp
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Giải phóng webcam và đóng cửa sổ hiển thị
cap.release()
cv2.destroyAllWindows()