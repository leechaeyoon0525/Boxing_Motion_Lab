# BOXING MOTION LAB

## 3D 인체 관절 기반 복싱 행동 인식 모델의 성능 개선 및 다중 인물 영상 분석으로의 확장

### 1. 프로젝트 개요

RGB 영상에서 MediaPipe Pose를 이용하여 33개의 3D 인체 관절을 추출하고, PyTorch 기반 MLP를 통해 복싱 행동을 분류한다.

관절 좌표 기반 Baseline 모델과 입력 특징 및 학습 조건을 변경한 모델의 성능을 비교하였다. 최종 모델은 단일 인물 및 다중 인물 행동 분석에 적용하였으며, 분석 결과를 BOXING MOTION LAB 통합 GUI와 Unity 기반 3D 캐릭터를 통해 시각화하였다.

| 클래스 | 라벨 | 정의 |
|---|---:|---|
| Attack | 0 | 펀치의 신전 및 회수 동작 |
| Defense | 1 | 머리와 상체의 능동적인 회피 동작 |
| Footwork | 2 | 발 위치 및 스탠스 간격 변화 |

### 2. 실행 환경 및 설치

- OS: Windows
- Python: 3.9.25
- Environment: Conda
- PyTorch: 2.8.0+cpu (재현 환경)
- Tkinter: 8.6
- Unity: 2022.3.62f3 (선택적 시각화)

저장소를 다운로드한 후 README.md가 위치한 프로젝트 최상위 폴더에서 다음 명령어를 실행한다.

```powershell
conda create -n boxing_repro python=3.9.25 pip -y
conda activate boxing_repro
python -m pip install -r requirements.txt
```

주요 라이브러리의 버전은 requirements.txt에 명시하였다. GPU 없이 실행할 수 있도록 CPU 버전의 PyTorch를 사용한다.

설치 후 라이브러리 의존성을 확인한다.

```powershell
python -m pip check
```

Tkinter는 Python 환경에서 제공되는 GUI 모듈이다. Tk가 설치되어 있지 않은 경우 다음 명령어를 실행한다.

```powershell
conda install tk
```

### 3. 프로젝트 구조

```text
Boxing_Motion_Lab/
├── checkpoints/
├── data/
├── results/
├── scripts/
├── utils/
├── unity/
├── DATA_SOURCES.md
├── requirements.txt
├── README.md
└── .gitignore
```

| 경로 | 내용 |
|---|---|
| checkpoints/ | 실험 A~F의 모델 가중치 및 특징 스케일러 |
| data/raw_keypoints/ | 초기 개발 영상의 3D 관절 데이터 |
| data/extra_keypoints/ | 추가 공격 영상의 관절 데이터 |
| data/test_keypoints/ | 독립 테스트 영상의 관절 데이터 |
| data/processed/ | FPS 정규화 및 높이 보정 데이터 |
| data/dataset*/ | 학습·검증 배열, 라벨 및 데이터 분리 기록 |
| data/unity_output/ | Unity 시각화용 CSV 데이터 |
| results/ | 학습, 검증, 테스트 및 경기 분석 결과 |
| scripts/ | 전처리, 학습, 평가, 추적 및 GUI 실행 코드 |
| utils/ | 3D 관절 시각화 코드 |
| unity/ | Unity 주먹 자세 보정 코드 |
| DATA_SOURCES.md | 사용 영상 30개의 출처 |

### 4. 데이터셋 구성

| 구분 | Attack | Defense | Footwork | 합계 |
|---|---:|---:|---:|---:|
| 초기 학습 | 5 | 5 | 5 | 15 |
| 고정 검증 | 1 | 1 | 1 | 3 |
| 추가 학습 | 4 | 0 | 0 | 4 |
| 독립 테스트 | 2 | 2 | 2 | 6 |
| 합계 | 12 | 8 | 8 | 28 |

별도로 스파링 영상(Match_01)과 미트 트레이닝 영상(Match_02)을 다중 인물 분석에 활용하였다.

영상 단위로 학습 및 검증 데이터를 분리한 후 시퀀스를 생성하였다. 독립 테스트 영상은 학습, 검증 및 모델 선정에 사용하지 않았다.

- FPS: 30
- Window size: 30 frames
- Stride: 15 frames
- Random seed: 42

원본 영상 및 데모 영상은 저장소에 포함하지 않는다. 영상 출처는 DATA_SOURCES.md에서 확인할 수 있다.

### 5. 저장된 모델 평가

학습된 모델과 저장된 독립 테스트 관절 데이터를 사용하여 Baseline과 최종 모델의 성능을 비교한다.

```powershell
python scripts/p4_evaluate_independent_test.py
```

평가 결과는 results/independent_test/에 저장된다. 원본 영상이나 모델 재학습 없이 실행할 수 있다.

### 6. 전체 모델 실험 재현

저장된 관절 데이터와 FPS 정보를 기반으로 전처리, 데이터셋 구축, 학습 및 평가를 수행한다.

재학습 과정에서 기존 모델 가중치 및 실험 결과가 갱신될 수 있으므로 별도의 프로젝트 복사본에서 실행하는 것을 권장한다.

#### 6.1 전처리 및 Baseline (A)

```powershell
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
```

#### 6.2 Height Correction (B)

```powershell
python scripts/p2_create_dataset.py --mode height_corrected
python scripts/p3_train_mlp.py --mode height_corrected
```

#### 6.3 Motion Delta (C)

```powershell
python scripts/p3_train_motion_delta.py
```

#### 6.4 Body Features (D)

```powershell
python scripts/p3_train_body_features.py
```

#### 6.5 영상 단위 6-Fold 교차검증 (A, D)

```powershell
python scripts/p3_compare_grouped_cv.py
```

#### 6.6 Class Weight (E)

```powershell
python scripts/p3_train_class_weight.py
```

모델 E의 고정 검증 및 6-Fold 교차검증을 수행한다.

#### 6.7 Extra Attack (F)

```powershell
python scripts/p1_2_post_processing_extra.py
python scripts/p3_train_extra_attack.py
```

공격 영상 4개에서 추가 시퀀스를 생성하고 모델 F의 고정 검증 및 6-Fold 교차검증을 수행한다.

#### 6.8 독립 테스트

```powershell
python scripts/p4_evaluate_independent_test.py
```

### 7. 모델 구조 및 학습 조건

| 항목 | 설정 |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 16 |
| Epochs | 30 |
| Random seed | 42 |
| Hidden layers | 128, 64 |
| Activation | ReLU |
| Output classes | 3 |
| Loss function | CrossEntropyLoss |

실험 E에서는 클래스별 손실 가중치를 적용하였다.

| 실험 | 입력 형태 | 입력 차원 |
|---|---|---:|
| A, B | (N, 30, 99) | 2,970 |
| C | (N, 30, 198) | 5,940 |
| D, E, F | (N, 45) | 45 |

### 8. 다중 인물 분석 재현

원본 영상 없이 저장된 선수별 관절 데이터 및 정답 라벨을 이용하여 행동 분류와 수치 평가를 재현할 수 있다.

#### 8.1 Match_01 선수별 행동 분류

```powershell
python scripts/p6_predict_match.py --run-dir results/match_analysis/Match_01_20261203_164021_331173 --no-video
```

#### 8.2 Match_02 선수별 행동 분류

```powershell
python scripts/p6_predict_match.py --run-dir results/match_analysis/Match_02_v2_20261203_165755_161866 --reset-frame 168 --no-video
```

--no-video 옵션은 영상 렌더링을 생략하고 예측 결과, 통계 및 타임라인 이미지를 저장한다.

#### 8.3 저장된 정답 라벨 기반 평가

```powershell
python scripts/p7_validate_match.py --prediction-dir results/match_analysis/Match_01_20261203_164021_331173/prediction_F_20261203_171007_043856 --output results/match_validation/model_F_review_match01 --evaluate-only --saved-data-only
```

#### 8.4 모델 D와 F 비교

```powershell
python scripts/p8_compare_match_models.py --saved-data-only
```

P7과 P8은 기존 정답 라벨을 작성할 당시의 예측 결과를 사용한다. P8의 기존 예측 확률 재현 검증에는 제공된 원본 D·F 모델 가중치 및 특징 스케일러를 사용한다.

--saved-data-only 옵션은 저장된 관절 데이터와 예측 결과의 해시를 확인하고 수치 평가를 수행한다. 원본 영상 파일의 해시는 다시 검증하지 않는다.

개별 인물의 추적 과정 자체를 새롭게 실행하려면 원본 영상과 ROI 지정이 필요하다.

### 9. 통합 GUI 실행

```powershell
python -u scripts/p9_boxing_motion_lab_v2.py
```

원본 영상은 저장소에 포함하지 않으므로 분석에 사용할 MP4 파일을 별도로 준비해야 한다. 프로젝트 외부 폴더의 영상도 선택할 수 있다.

#### 9.1 Single Fighter

1. 시작 화면에서 Single Fighter를 선택한다.
2. Choose MP4를 클릭하여 단일 인물 영상을 선택한다.
3. Analyze video를 클릭한다.
4. Baseline과 최종 모델의 예측 행동, 확률 및 3D 관절을 확인한다.
5. 실제 라벨을 지정하여 오분류 구간을 탐색할 수 있다.

#### 9.2 Match Analysis

1. 시작 화면에서 Match Analysis를 선택한다.
2. Select MP4를 클릭하여 두 인물이 등장하는 영상을 선택한다.
3. Seconds에 분석 시간을 지정한다.
4. 필요한 경우 Reset frames를 설정한다.
5. Analyze video를 클릭한다.
6. 선수 A와 B의 전신 ROI를 각각 지정한다.
7. 분석이 완료되면 선수별 예측 행동, 확률, Unknown 구간 및 타임라인을 확인한다.

추적 복구 시에는 기존 A와 B의 인물 순서를 유지하여 ROI를 다시 지정한다.

#### 9.3 저장된 경기 분석 결과 확인

Browse result를 클릭하여 분석 결과가 저장된 prediction_F_... 폴더를 선택한다.

저장된 결과를 영상과 함께 재생하려면 해당 폴더에 match_prediction.mp4가 필요하다. 공개 저장소에는 영상 파일이 없으므로 신규 영상 분석으로 생성하거나 별도로 보관한 분석 결과를 사용해야 한다.

영상 및 분석 영상은 로컬에서만 사용하며 GitHub에 업로드하지 않는다.

### 10. Unity 시각화

Unity 2022.3.62f3과 강의에서 제공된 리깅 프로젝트를 활용하였다.

3D 관절 데이터를 CSV 형식으로 변환하고 캐릭터의 모션을 재현하였다.

#### 10.1 제공 모션 데이터

data/unity_output/Boxing_Unity_Motions/에 다음 네 개의 CSV 파일을 제공한다.

| 파일명 | 프레임 수 |
|---|---:|
| Attack_Test_01_floor.csv | 73 |
| Defense_Test_01_floor.csv | 82 |
| Footwork_Test_01_floor.csv | 67 |
| Match_01_Fighter_B_floor.csv | 240 |

Match_01 B 선수의 관절 데이터를 새 CSV 파일로 변환하려면 다음 명령어를 실행한다.

```powershell
python scripts/p10_export_unity.py --fighter B --output results/unity_repro/Match_01_Fighter_B_floor.csv
```

동일한 출력 파일이 존재할 경우 다른 출력 경로를 지정한다.

#### 10.2 Unity 실행 방법

1. Unity Hub에서 강의 제공 프로젝트를 Unity 2022.3.62f3으로 실행한다.
2. BlazePose 씬을 복제하여 시각화에 사용한다.
3. unity/BoxingFistPose.cs를 Unity 프로젝트의 Assets/Scripts/에 복사한다.
4. Ch03 캐릭터의 최상위 오브젝트에 BoxingFistPose 컴포넌트를 추가한다.
5. Play Mode에 진입하여 World의 CSV Loader에서 모션 데이터 폴더를 지정한다.
6. 대상 CSV 파일을 선택하고 Import CSV를 실행한다.
7. reset & play animation을 실행하여 캐릭터 모션을 확인한다.

BoxingFistPose.cs는 손가락 본 30개를 탐색하고 회전을 조정하여 주먹 자세를 재현한다. fistStrength, reverseCurl, thumbOpposition을 통해 자세를 조절할 수 있다.

Unity 시각화는 행동 분류 모델의 학습 및 추론과 독립적으로 수행된다. 강의 제공 캐릭터, 리깅 프로젝트 및 수정된 전체 Unity 씬은 공개 저장소에 포함하지 않는다.

### 11. 실험 결과

#### 11.1 고정 검증

| 실험 | 시퀀스 정확도 | 영상 정확도 | 시퀀스 Macro F1 |
|---|---:|---:|---:|
| A. Baseline | 82.35% | 66.67% | 0.6078 |
| B. Height Correction | 82.35% | 66.67% | 0.6078 |
| C. Motion Delta | 58.82% | 33.33% | 0.5385 |
| D. Body Features | 94.12% | 100% | 0.9521 |
| E. Class Weight | 88.24% | 100% | 0.9028 |
| F. Extra Attack | 100% | 100% | 1.0000 |

#### 11.2 영상 단위 6-Fold 교차검증

| 모델 | 시퀀스 정확도 | 영상 정확도 |
|---|---:|---:|
| A | 55.28% | 44.44% |
| D | 88.62% | 83.33% |
| E | 86.99% | 83.33% |
| F | 89.43% | 88.89% |

#### 11.3 독립 테스트

| 평가 지표 | Baseline (A) | Final Model (F) |
|---|---:|---:|
| 시퀀스 정확도 | 34.62% | 92.31% |
| 시퀀스 정분류 | 9/26 | 24/26 |
| 영상 정확도 | 50.00% | 100% |
| 영상 정분류 | 3/6 | 6/6 |
| 시퀀스 Macro F1 | 0.2579 | 0.9188 |

#### 11.4 다중 인물 분석

Match_02의 반자동 추적 복구를 통해 유효 프레임 비율을 40.5%에서 66.8%로 향상시켰다.

실제 스파링 영상인 Match_01에서는 정답 라벨을 지정한 21개 시퀀스 중 16개를 평가하였으며, 모델 D와 F 모두 50.0%(8/16)의 정확도를 기록하였다.

| 평가 지표 | D | F |
|---|---:|---:|
| Accuracy | 50.0% | 50.0% |
| Attack Recall | 85.7% | 100.0% |
| Defense Recall | 50.0% | 0.0% |
| Footwork Recall | 14.3% | 14.3% |

### 12. 재현성 검증

Windows 환경의 별도 프로젝트 복사본에서 원본 영상 없이 실험 재현을 수행하였다.

| 검증 항목 | 결과 |
|---|---|
| FPS 정규화 | 2,241프레임 재현 |
| 데이터셋 생성 | 학습 106개, 검증 17개 시퀀스 재현 |
| 모델 A~F 재학습 | 기존 고정 검증 지표 및 Best Epoch 일치 |
| 6-Fold 교차검증 | A, D, E, F의 기존 정확도 일치 |
| 재학습 모델의 독립 테스트 | F 시퀀스 92.31%, 영상 100% 재현 |
| P6 선수별 행동 분류 | 기존 분류 가능 프레임 및 예측 비율 일치 |
| P7 수동 라벨 평가 | 8/16, 50.0% 재현 |
| P8 모델 비교 | D와 F 모두 50.0% 재현 |
| F의 기존 예측 확률 재현 | 최대 확률 차이 0 |
| 새로운 CPU 가상환경 설치 | requirements.txt 설치 성공 |
| 라이브러리 의존성 검사 | 충돌 없음 |
| 새로운 CPU 환경의 독립 테스트 | 기존 평가 지표와 일치 |

재현성 검증은 기존 개발 환경의 CPU 실행 및 새로 구축한 CPU 가상환경을 이용하였다. 새로운 환경에서는 라이브러리 설치, GUI 모듈 불러오기 및 독립 테스트를 확인하였다.

운영체제, 하드웨어, 라이브러리 및 연산 환경에 따라 세부 수치에는 차이가 발생할 수 있다.

### 13. 연구의 한계

- 제한된 데이터 규모 및 촬영 환경
- 촬영 인물 및 세션의 완전한 독립성에 대한 검증 한계
- 실제 경기에서의 복합 행동과 단일 라벨 분류 구조의 한계
- 인물 겹침 및 관절 가림에 따른 추적 오류
- 단일 스파링 영상에 대한 탐색적 평가
- 상대 좌표 기반 절대 이동 경로 표현의 한계

실제 스파링의 정답 라벨은 생성형 AI의 보조 의견을 참고하여 연구자가 최종적으로 지정하였다.

저장된 실험 결과는 results/에서 확인할 수 있다.