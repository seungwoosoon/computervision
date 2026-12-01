# 컴퓨터비전 과제 1~8

인하대학교 컴퓨터비전 수업(2026년 2학기) 과제 모음입니다.
영상 처리 기초부터 CNN까지, 핵심 알고리즘은 라이브러리 함수 대신 수식대로 직접 구현하고 정량 지표로 비교했습니다.

| # | 주제 | 직접 구현한 것 | 핵심 결과 |
|---|---|---|---|
| 1 | Point Operation | 선형 밝기, 감마 보정, 히스토그램 평활화 | 밝은 영상은 γ=2.0, 어두운 영상은 γ=0.5가 가장 적절. 평활화는 대비는 가장 크지만 계단 현상 발생 |
| 2 | 필터링·보간 | Mean/Gaussian/Median 필터, Nearest/Bilinear/Bicubic 보간 | 필터는 Gaussian 9×9가 PSNR 29.53 dB로 최고, 보간은 Bicubic이 26.96 dB로 최고 |
| 3 | 엣지 검출 | Sobel, LoG, Canny(NMS·이력 임계값), BSDS 방식 평가(세선화·1:1 매칭) | F1: Canny 0.800 > LoG 0.759 > Sobel 0.530 |
| 4 | SLIC 슈퍼픽셀 | LAB 변환, SLIC 전체 과정, 연결성 보정 | K·m 변화를 비교해 K=500, m=20 선정 |
| 5 | SIFT 매칭 | Ratio test, DLT 호모그래피, 적응형 RANSAC | ratio 0.75에서 inlier 비율: 회전 71%, 시점+조명 43% |
| 6 | 스테레오 깊이 | 세로 정렬 보정, z = bf/p, 직선 거리 변환 | 실측 대비 −3~−5%. 한 점으로 배율을 보정하면 나머지 두 점 오차 약 1% |
| 7 | MNIST MLP | 비교 실험 A~E (깊이, 활성 함수, 학습률, 과잉적합, 픽셀 섞기) | 테스트 97.68%. 픽셀을 섞어도 MLP는 그대로, CNN은 99.07% → 96.70% |
| 8 | MLP vs CNN | MLP, CNN, LeNet-5, VGG, VGG+BN+Dropout 비교, 이동 실험, 필터 시각화 | VGG+BN+Dropout 테스트 99.33%. 4px 이동하면 MLP 32%, VGG+BN+Dropout 77% |

각 폴더에 보고서(`.docx` 원본, 바로 볼 수 있는 `.pdf` 사본), 코드, 결과 그림이 있습니다.

## 폴더 구조

```
assignmentN/
├── 과제N_..._보고서.docx / .pdf
├── mainN.py
├── input/          입력 영상
└── output_*/       실행 결과
```

## 실행

```bash
pip install -r requirements.txt     # torch는 CUDA 버전에 맞게 따로 설치 권장
python assignment1/main1.py         # 경로는 스크립트 위치 기준이라 어디서 실행해도 됨
```

- 과제 7·8은 처음 실행할 때 MNIST를 `data/`에 자동으로 내려받습니다.
- 과제 5는 직접 찍은 입력 사진이 저장소에 없어서 바로 실행되지 않습니다. `output_hw5/`의 그림은 보고서에 들어간 결과입니다.
- 과제 5·6은 SIFT·RANSAC을 쓰기 때문에 OpenCV 버전에 따라 수치가 소수점 단위로 조금 달라질 수 있습니다.

---

## 과제별 결과

### 1. Point Operation
감마 곡선의 기울기가 1보다 큰 구간은 펼쳐지고 작은 구간은 압축됩니다. 화소가 몰린 쪽을 펼치는 γ를 고르면 대비가 커집니다.

![](assignment1/output_point/dark/compare.png)

### 2. 필터링·보간
커널이 커질수록 잡음은 줄지만 경계도 흐려집니다. 축소 과정에서 사라진 털 무늬는 어떤 보간으로도 되살아나지 않습니다.

![](assignment2/output_hw2/A_2_filters_zoom.png)

### 3. 엣지 검출 (BSDS500)
초록: 맞게 검출(TP), 빨강: 잘못 검출(FP), 파랑: 놓친 경계(FN).
Sobel은 잔무늬에 약하고, Canny는 이력 임계값으로 잔무늬를 거르면서 약한 경계는 살립니다.

![](assignment3/output_hw3/2_error_maps.png)

### 4. SLIC 슈퍼픽셀
m이 작으면 색만 따라가 모양이 들쭉날쭉하고, 크면 격자 모양이 되어 색이 비슷한 경계를 놓칩니다.

![](assignment4/output_hw4/2_m_change.png)

### 5. SIFT 매칭 + RANSAC
Ratio test 후에도 남은 반복 무늬 오매칭(빨강)을 RANSAC이 걸러냅니다. 하늘색 사각형은 추정한 H로 기준 액자를 옮긴 것입니다.

![](assignment5/output_hw5/2_2_ransac_viewpoint+lighting.png)

### 6. 스테레오 깊이
세 지점 모두 같은 방향으로 3~5% 짧게 나왔습니다. 매칭이 틀린 것이 아니라 b·f 값의 계통 오차입니다. f는 캘리브레이션 없이 공칭 초점 거리로 잡았고, b는 손으로 옮겨서 생긴 오차가 있습니다.

![](assignment6/output_hw6/1_disparity_depth.png)

### 7. MNIST MLP
픽셀 순서를 섞어도 MLP 성능은 같습니다. 반면 CNN은 이웃 관계가 깨지면서 성능이 떨어지는데, CNN 성능이 공간 구조에서 나온다는 뜻입니다.

![](assignment7/output_hw7/8_E_shuffle.png)

### 8. MLP vs CNN
학습 때 이동한 영상을 보여주지 않았는데도, CNN은 가중치 공유와 풀링 덕분에 숫자가 옮겨가도 MLP보다 훨씬 잘 맞힙니다.

![](assignment8/output_hw8/2_shift.png)
