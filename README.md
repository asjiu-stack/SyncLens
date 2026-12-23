<p align="center">
  <img src="./assets/portfolio-cover.svg" alt="SyncLens 프로젝트 표지" width="100%" />
</p>

<p align="center"><strong>영어 음성과 SRT 자막의 시간 차이를 분석하고 보정하는 도구.</strong></p>
<p align="center">Python · Whisper · Streamlit</p>

영어 음성과 SRT 자막의 시간 차이를 분석하고 보정하는 도구입니다. Whisper 단어 타임스탬프를 자막 문구와 순서대로 대조합니다. 정렬이 불확실한 구간은 원래 시간을 유지하고 검수 대상으로 표시합니다.

## 기능

- 오디오·영상과 영어 SRT 입력
- 구간별 보정 시간과 이동량, 단어 일치율 표시
- 보정 SRT 및 검수 CSV 다운로드
- CLI 실행과 Streamlit 화면
- 공개 음성 기반 모델 비교 벤치마크

## 아키텍처

```mermaid
flowchart TD
    A[음성 또는 영상] --> B[Whisper 단어 타임스탬프]
    C[영어 SRT] --> D[SRT 파싱]
    B --> E[문구 순서 대조]
    D --> E
    E --> F[시간 보정 및 검수 표시]
    F --> G[SRT와 CSV]
```

## 실행

Python 3.10~3.12 환경을 권장합니다. 첫 추론 시 모델 다운로드를 위해 인터넷이 필요합니다.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

CLI 예시

```bash
python sync.py --audio video.mp4 --srt input.srt --output corrected.srt --model tiny.en
python -m unittest -v
```

가상환경 활성화 후 명령을 실행하세요. CUDA 사용 시 호환되는 CUDA 12 및 cuDNN 9 런타임이 필요합니다. CPU가 기본값입니다.

## 실험

Kaggle에서 LibriSpeech dev-clean 음성 18개를 6개 녹음으로 구성했습니다. 동일한 구간에서 Whisper tiny/base/small과 wav2vec2 CTC를 비교했습니다.

| 모델 | 보정 전 MAE(ms) | 보정 후 MAE(ms) | 탐지 F1 |
| --- | ---: | ---: | ---: |
| Whisper tiny.en | 1050 | 311.3 | 0.960 |
| Whisper base.en | 1050 | 364.9 | 0.857 |
| Whisper small.en | 1050 | 350.7 | 0.923 |
| wav2vec2 CTC | 1050 | 372.4 | 0.923 |

표본이 작고 기준 경계에는 원본 음성의 무음이 포함될 수 있습니다. CTC는 정답 전사문을 입력받습니다. 탐지 F1은 합성 시간 이동과 0.4초 판정 기준을 사용한 결과입니다.

[Kaggle 실행 노트북](https://www.kaggle.com/code/asjiu0/synclens-subtitle-synchronization-benchmark/edit)

### 210개 구간 확장 결과

동일한 210개 구간에 깨끗한 음성과 10dB 가우시안 잡음을 적용했습니다. Kaggle GPU에서 Whisper 세 크기를 비교했습니다.

| 모델 | 깨끗한 음성 MAE / F1 | 10dB 잡음 MAE / F1 |
| --- | ---: | ---: |
| tiny.en | 389.0ms / 0.954 | 444.7ms / 0.927 |
| base.en | 438.6ms / 0.848 | 493.0ms / 0.833 |
| small.en | 419.3ms / 0.874 | 458.5ms / 0.863 |

전체 수치와 정렬 성공률은 [results_210.csv](results_210.csv)에 있습니다. MAE는 세 모델이 공통으로 정렬한 구간에서 계산했습니다. GPU 결과의 시간은 CPU 초기 실험과 직접 비교할 수 없습니다.

### 확장 벤치마크

```bash
python -m pip install -r requirements-benchmark.txt
python benchmark.py --clips 210 --device cpu --noise-snr 10
```

공개 음성의 앞쪽 구간을 사용해 깨끗한 음성과 10dB 가우시안 잡음을 비교합니다. 결과 CSV는 현재 디렉터리에 생성됩니다. 충분한 화자 다양성을 보장하는 표본 추출은 향후 과제입니다.

## 한계와 확장

- 영어 중심이며 문구가 음성과 많이 다르면 검수가 필요합니다.
- 짧은 반복 문구와 숫자 표기는 단어 대조를 어렵게 만들 수 있습니다.
- 실제 발화 경계가 표시된 독립 테스트셋과 여러 화자·잡음 조건으로 재평가할 예정입니다.
- 긴 영상의 드리프트 추정과 WhisperX·MFA 비교를 확장할 수 있습니다.

## 자료

- [LibriSpeech](https://www.openslr.org/12)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h)
