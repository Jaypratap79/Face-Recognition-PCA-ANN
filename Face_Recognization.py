import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# -----------------------------
# Load Face Detector
# -----------------------------

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# -----------------------------
# Capture Face Data from Webcam
# -----------------------------

cap = cv2.VideoCapture(0)

data = []
labels = []

num_people = int(input("Enter number of people to register: "))

for i in range(num_people):

    name = input("Enter person name: ")

    print("Look at the camera... capturing images")

    count = 0

    while count < 20:

        ret, frame = cap.read()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray,1.3,5)

        for (x,y,w,h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(face,(100,100))

            data.append(face.flatten())
            labels.append(name)

            count += 1

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow("Capturing Faces", frame)

        if cv2.waitKey(1) == 27:
            break

    print("Captured",count,"images for",name)

data = np.array(data)
labels = np.array(labels)

# -----------------------------
# Encode Labels
# -----------------------------

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

num_classes = len(np.unique(labels_encoded))

labels_encoded = to_categorical(labels_encoded,num_classes)

# -----------------------------
# Apply PCA
# -----------------------------

pca = PCA(n_components=50)

data_pca = pca.fit_transform(data)

# -----------------------------
# Build ANN
# -----------------------------

model = Sequential()

model.add(Dense(128,activation='relu',input_shape=(50,)))
model.add(Dense(64,activation='relu'))
model.add(Dense(num_classes,activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(data_pca,labels_encoded,epochs=20)

print("Training Complete")

# -----------------------------
# Real-Time Recognition
# -----------------------------

print("Starting Face Recognition")

while True:

    ret,frame = cap.read()

    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:

        face = gray[y:y+h,x:x+w]

        face = cv2.resize(face,(100,100))

        face_flat = face.flatten().reshape(1,-1)

        face_pca = pca.transform(face_flat)

        prediction = model.predict(face_pca)

        class_index = np.argmax(prediction)

        label = le.inverse_transform([class_index])[0]

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.putText(frame,label,(x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,255,0),2)

    cv2.imshow("Face Recognition",frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()