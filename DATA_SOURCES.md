# Data Sources

## 1. 데이터 수집 및 구성

본 연구에서는 YouTube에 공개된 복싱 훈련, 동작 시연 및 경기 영상을 활용하였다.

연구자의 복싱 경험 부족과 숙련된 촬영 대상자 섭외의 어려움으로 직접 촬영 대신 공개 영상을 활용하였다.

전체 영상은 초기 개발 18개, 추가 학습 4개, 독립 테스트 6개, 다중 인물 분석 2개로 구성된다.

## 2. 초기 개발 데이터

### Attack

| 파일명 | 고정 학습/검증 구분 | 출처 |
|---|---|---|
| Attack_01 | Train | https://youtu.be/OLpL9vQT2FY |
| Attack_02 | Train | https://youtu.be/dJ-12vESC6I |
| Attack_03 | Train | https://youtu.be/UsL8kN06KrA |
| Attack_04 | Validation | https://youtu.be/GyLjQTklQNs |
| Attack_06 | Train | https://youtu.be/K1zjO5YTPt4 |
| Attack_07 | Train | https://youtu.be/3h1tCZa0n_Y |

### Defense

| 파일명 | 고정 학습/검증 구분 | 출처 |
|---|---|---|
| Defense_01 | Train | https://youtu.be/zvI2qR6cTq4 |
| Defense_02 | Train | https://youtu.be/Wp2x4_1yYiY |
| Defense_03 | Validation | https://youtu.be/OPuWhgYzvHU |
| Defense_04 | Train | https://youtu.be/lSRCNSTcxiM |
| Defense_05 | Train | https://youtu.be/O7Op0Hsh7iU |
| Defense_06 | Train | https://youtu.be/fG7S9wmw4R4 |

### Footwork

| 파일명 | 고정 학습/검증 구분 | 출처 |
|---|---|---|
| Footwork_01 | Train | https://youtu.be/VP5Ng9zAWGI |
| Footwork_02 | Train | https://youtu.be/C9Q9XySC3QA |
| Footwork_03 | Train | https://youtu.be/fNoC9Je5_yU |
| Footwork_04 | Train | https://youtu.be/HYmttJMiDeA |
| Footwork_05 | Train | https://youtu.be/z1qo0TCIFrA |
| Footwork_06 | Validation | https://youtu.be/VL9w9c-L2us |

6-Fold 교차검증에서는 초기 개발 영상 18개의 학습 및 평가 구성을 Fold별로 변경하였다.

## 3. 추가 공격 학습 데이터

| 파일명 | 구분 | 출처 |
|---|---|---|
| Attack_Extra_01 | Train | https://youtu.be/y5kPvMuE_1Y |
| Attack_Extra_02 | Train | https://youtu.be/4z8tMVNYxfI |
| Attack_Extra_03 | Train | https://youtu.be/LMhVqtK3p_Y |
| Attack_Extra_04 | Train | https://youtu.be/saEhfu_h3N8 |

추가 공격 영상 4개는 모델 F의 학습에만 사용하였다.

## 4. 독립 테스트 데이터

| 파일명 | 클래스 | 출처 |
|---|---|---|
| Attack_Test_01 | Attack | https://youtu.be/EV9jcOEdKk0 |
| Attack_Test_02 | Attack | https://youtu.be/eYZvc7BJwOk |
| Defense_Test_01 | Defense | https://youtu.be/EWykTUVMMpY |
| Defense_Test_02 | Defense | https://youtu.be/XkujiT-E06Y |
| Footwork_Test_01 | Footwork | https://youtu.be/1JHVNzLkbUg |
| Footwork_Test_02 | Footwork | https://youtu.be/NfBVvzCsv4s |

테스트 영상은 학습 및 검증에 사용하지 않았으며, 개발 영상과 테스트 영상 사이의 YouTube 영상 ID 중복은 없다.

## 5. 다중 인물 분석 데이터

| 파일명 | 영상 유형 | 출처 |
|---|---|---|
| Match_01 | Sparring | https://youtu.be/76igqr1bsIM |
| Match_02 | Mitt Training | https://youtu.be/LqZWm5c_o5Q |

두 영상은 단일 인물 모델의 학습 및 검증에 사용하지 않았으며, 다중 인물 추적과 행동 분류의 응용 분석에 활용하였다.

## 6. 데이터 관리

데이터 누수를 방지하기 위해 영상 단위로 학습 및 평가 데이터를 분리한 후 시퀀스를 생성하였다.

원본 영상과 데모 영상은 본 저장소에 포함하지 않는다. 연구 결과의 재현을 위해 영상에서 추출한 3D 관절 데이터, FPS 정보, 정답 라벨 및 실험 결과를 제공한다.