# ================================
# 1. 라이브러리 import
# ================================

import os                      # 폴더/파일 접근
import numpy as np             # 배열 처리
import librosa                 # 오디오 처리
from sklearn.model_selection import train_test_split  # 데이터 분리

from tensorflow.keras import layers, models  # CNN 모델 구성
from tensorflow.keras.callbacks import TensorBoard # 텐서보드 

import random


# ================================
# 2. 데이터 경로 설정
# ================================

DATA_PATH = r"C:\Users\User\Downloads\archive\Snoring Dataset"  # 데이터셋 폴더 경로

# ================================
# 3. 오디오 증강 함수
# ================================

# 오디오에 노이즈(잡음) 추가
def add_noise(audio):
    noise = np.random.randn(len(audio))

    augmented = audio + 0.005 * noise

    return np.clip(augmented, -1, 1)

# 오디오의 피치(높이) 변경
def change_pitch(audio, sr):
    steps = random.choice([-2, -1, 1, 2])

    return librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=steps)

# 오디오의 속도 변경
def change_speed(audio):

    rate = random.uniform(0.9, 1.1)

    return librosa.effects.time_stretch(y=audio, rate=rate)

# 오디오의 볼륨 변경
def change_volume(audio):

    gain = random.uniform(0.3, 1.5)

    return audio * gain

# ================================
# 4. 데이터 불러오기
# ================================

audio_data = [] # 오디오 데이터
labels = []     # 라벨링 : 0 -> 비코골이 , 1 -> 코골이


for label, folder in enumerate(["0", "1"]): #각 데이터에 라벨 매핑

    folder_path = os.path.join(DATA_PATH, folder)

    for file in os.listdir(folder_path):

        file_path = os.path.join(folder_path, file)

        audio, sr = librosa.load(file_path, sr=22050)
        audio = audio.astype(np.float32)

        audio_data.append(audio)
        labels.append(label)



audio_train, audio_test, y_train, y_test = train_test_split(
    audio_data,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


# ================================
# 5. 학습 데이터 증강
# ================================

aug_audio = []
aug_label = []


for audio, label in zip(audio_train, y_train):

    # 원본
    aug_audio.append(audio)
    aug_label.append(label)


    # volume
    aug_audio.append(change_volume(audio))
    aug_label.append(label)


    # noise
    aug_audio.append(add_noise(audio))
    aug_label.append(label)


    # pitch
    aug_audio.append(change_pitch(audio, 22050))
    aug_label.append(label)


    # speed
    speed_audio = change_speed(audio)

    speed_audio = librosa.util.fix_length(speed_audio, size=len(audio)) # 속도 변경의 경우 길이 맞추기

    aug_audio.append(speed_audio)
    aug_label.append(label)


    # noise + pitch
    noise_pitch = change_pitch(add_noise(audio), 22050)

    aug_audio.append(noise_pitch)
    aug_label.append(label)


    # noise + speed
    noise_speed = change_speed(add_noise(audio))
    noise_speed = librosa.util.fix_length(noise_speed, size=len(audio))

    aug_audio.append(noise_speed)
    aug_label.append(label)


    # pitch + speed
    pitch_speed = change_pitch(change_speed(audio), 22050)
    pitch_speed = librosa.util.fix_length(pitch_speed, size=len(audio))

    aug_audio.append(pitch_speed)
    aug_label.append(label)


    # noise + pitch + speed
    full_aug = add_noise(audio)
    full_aug = change_pitch(full_aug, 22050)
    full_aug = change_speed(full_aug)

    full_aug = librosa.util.fix_length(full_aug, size=len(audio))

    aug_audio.append(full_aug)
    aug_label.append(label)

print("증강 후 데이터 수:", len(aug_audio))


# ================================
# 6. Mel Spectrogram 변환
# ================================

X_train = []
Y_train = []

for audio, label in zip(
    aug_audio,
    aug_label
):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=22050,
        n_mels=256,
        power=2.0
    )

    mel_db = librosa.power_to_db(mel)
    mel_db = librosa.util.fix_length(mel_db, size=44, axis=1)


    X_train.append(mel_db)
    Y_train.append(label)

X_test = []
Y_test = []

for audio, label in zip(
    audio_test,
    y_test
):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=22050,
        n_mels=256
    )


    mel_db = librosa.power_to_db(mel)


    X_test.append(mel_db)
    Y_test.append(label)

X_train = np.array(X_train)
X_test = np.array(X_test)

Y_train = np.array(Y_train)
Y_test = np.array(Y_test)


print(
    "Train:",
    X_train.shape
)

print(
    "Test:",
    X_test.shape
)


# ================================
# 7. CNN 입력 형태로 변환
# ================================

# CNN은 (높이, 너비, 채널) 형태 필요
# 흑백 이미지이므로 채널 = 1
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("변환 후 X_train shape:", X_train.shape)


# ================================
# 8. CNN 모델 구성
# ================================

model = models.Sequential([

    # 입력층 (자동으로 shape 맞춤)
    layers.Input(shape=X_train.shape[1:]),

    # 첫 번째 CNN 층
    layers.Conv2D(16, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    # 두 번째 CNN 층
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    # 1차원으로 펼치기
    layers.Flatten(),

    # 완전 연결층
    layers.Dense(64, activation='relu'),

    # 출력층 (2개 클래스)
    layers.Dense(2, activation='softmax')
])


# ================================
# 9. 모델 컴파일
# ================================

model.compile(
    optimizer='adam',   # 학습 방법
    loss='sparse_categorical_crossentropy',  # 분류용 손실 함수
    metrics=['accuracy']  # 정확도 출력
)

# ================================
# 10. TensorBoard 설정
# ================================

log_dir = "logs"
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)


# ================================
# 11. 모델 학습
# ================================

history = model.fit(
    X_train, 
    Y_train,
    epochs=10,                          # 학습 반복 횟수
    validation_data=(X_test, Y_test),   # 검증 데이터
    callbacks=[tensorboard_callback]
)


# ================================
# 12. 모델 평가
# ================================

loss, acc = model.evaluate(X_test, Y_test)
print("테스트 정확도:", acc)

# ================================
# 13. 모델 저장
# ================================

model.save("snoring_model.keras")

print("모델 저장 완료")


# ================================
# 14. 새로운 wav 파일 예측 함수
# ================================

def predict(file_path):
    # wav 파일 로드
    audio, sr = librosa.load(file_path, sr=22050)


    # Mel Spectrogram 변환
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=256)
    mel_db = librosa.power_to_db(mel)

    # 길이 맞추기
    mel_db = librosa.util.fix_length(mel_db, size=44, axis=1)

    # CNN 입력 형태 맞추기
    mel_db = mel_db[np.newaxis, ..., np.newaxis]

    # 예측
    pred = model.predict(mel_db)
    label = np.argmax(pred)

    # 결과 출력
    if label == 1:
        print(file_path + " : 코골이")
    else:
        print(file_path + " : 비코골이")


# ================================
# 15. 테스트 실행
# ================================

#predict("Snoring Dataset/1/1_1.wav")
predict("C:/Users/User/Downloads/archive/Snoring Dataset/1/1_1.wav")
predict("C:/Users/User/Downloads/archive/Snoring Dataset/0/0_8.wav")

