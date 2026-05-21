import numpy as np
import cv2

# Chỉ nạp mô hình nhận diện khuôn mặt
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

while 1:
    ret, img = cap.read()
    
    # Chuyển khung hình sang ảnh xám (grayscale) để tính toán nhanh hơn
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Phát hiện khuôn mặt
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Vòng lặp vẽ khung chữ nhật bao quanh các khuôn mặt tìm được
    for (x,y,w,h) in faces:
        cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)
        
    cv2.imshow('img', img)
    
    # Bấm phím Esc trên bàn phím để dừng chương trình
    k = cv2.waitKey(30) & 0xff
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()