# ================================
# Sleep Analysis Application
# ================================

import numpy as np
import librosa

from tensorflow.keras.models import load_model

import pyedflib
import mne
import soundfile as sf

import matplotlib.pyplot as plt



# ================================
# 1. 모델 로드
# ================================

MODEL_PATH = "snoring_model.keras"

model = load_model(MODEL_PATH)

print("모델 로드 완료")


# ================================
# 2. 오디오 전처리
# ================================

def preprocess_audio(audio, sr):

    # 음량 정규화
    # 학습 데이터와 동일하게 맞춤

    audio = librosa.util.normalize(audio)

    # 고주파 강조
    audio = librosa.effects.preemphasis(audio)

    # Mel Spectrogram 변환
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=256
    )

    # dB 변환
    mel_db = librosa.power_to_db(mel)

    # 학습 데이터와 동일한 크기
    mel_db = librosa.util.fix_length(
        mel_db,
        size=44,
        axis=1
    )

    x = mel_db[np.newaxis, ..., np.newaxis]
    return x



# ================================
# 3. 단일 구간 분석
# ================================

def predict_segment(audio, sr):
    x = preprocess_audio(audio, sr)

    result = model.predict(x, verbose=0)

    snore_prob = result[0][1]

    if snore_prob > 0.25:
        label = 1
    else:
        label = 0


    return label, snore_prob, x[0]


# ================================
# 4. 수면 음성 분석
# ================================

def analyze_sleep(file_path, segment_seconds=1):

    plt.ion() 
    
    print("\n수면 분석 시작")
    print("----------------")

    audio, sr = librosa.load(file_path, sr=22050)

    segment_length = int(sr * segment_seconds)

    # 0.25 = 75% overlap
    # 기존 방식 유지
    hop_length = int(segment_length * 0.5)

    total = len(audio)

    # 0.5초 분석 결과 저장
    results = []

    for start in range(0, total - segment_length, hop_length):
        end = start + segment_length
        segment = audio[start:end]

        label, confidence, mel_image = predict_segment(segment, sr)

        time = start / sr

        progress = (start / total) * 100

        # ============================
        # 시각화
        # ============================

        plt.clf()


        # 파형
        plt.subplot(2,1,1)

        t = np.linspace(0, len(segment)/sr, len(segment))

        plt.plot(t, segment)

        # Waveform Y축 고정
        plt.ylim(-0.10, 0.10)

        plt.title(f"Waveform {time:.1f}s")


        # Mel Spectrogram

        plt.subplot(2,1,2)

        plt.imshow(mel_image, origin="lower", aspect="auto", vmin=-80, vmax=0)

        plt.title(
            f"Mel Spectrogram : "
            f"{'Snore' if label else 'Normal'} "
            f"{confidence*100:.1f}%"
        )

        plt.suptitle(
            f"Analysis Progress : {progress:.1f}%",
            fontsize=14
        )


        plt.tight_layout(rect=[0,0,1,0.93])

        plt.pause(0.05)

        results.append(
            {
                "time": time,
                "prob": confidence
            }
        )


    # 5초 단위 평균 분석
    window = 5

    snore_windows = 0
    total_windows = 0

    current_time = 0

    if len(results) == 0:
        print("분석할 데이터가 없습니다.")
        return

    while current_time < results[-1]["time"]:
        probs = [
            r["prob"]
            for r in results
            if current_time <= r["time"] < current_time + window
        ]

        if len(probs) > 0:
            avg_prob = np.mean(probs)

            if avg_prob > 0.15:
                result = "코골이"
                snore_windows += 1
            else:
                result = "정상"

            print(
                f"[진행도 {progress:5.1f}%] "
                f"\n{current_time:05.1f}초 ~ "
                f"{current_time+window:05.1f}초 : "
                f"{result} "
                f"({avg_prob*100:.1f}%)"
            )

            total_windows += 1

        current_time += window

    ratio = (snore_windows / total_windows * 100)

    print("----------------")
    print(f"총 분석 구간 : {total_windows}")
    print(f"코골이 구간 : {snore_windows}")
    print(f"코골이 비율 : {ratio:.2f}%")


    if ratio > 20:
        print("수면 상태 : 코골이 발생 가능성이 높음")
    elif ratio > 10:
        print("수면 상태 : 코골이 발생 가능성 존재")
    else:
        print("수면 상태 : 양호")


# ================================
# 5. 실행
# ================================

if __name__ == "__main__":
    analyze_sleep("sleep_record1.wav")

    """
    # edf to wav convert
    EDF_FILE = "00000995-100507[005].edf"
    OUTPUT = "sleep_record5.wav"


    # EDF 읽기
    raw = mne.io.read_raw_edf(
        EDF_FILE,
        preload=False
    )


    print(raw.ch_names)


    # Mic 채널 선택
    raw.pick(["Mic"])


    # 여기서 Mic 데이터만 로드
    audio = raw.get_data()[0]


    # 샘플링 주파수
    sr = int(raw.info["sfreq"])


    print("샘플링:", sr)
    print("길이:", len(audio)/sr, "초")


    # wav 저장
    sf.write(
        OUTPUT,
        audio,
        sr
    )


    print("변환 완료")
    """