"""
과제 1 - Point Operation 기반 영상 분석

point operation은 출력 화소 s가 같은 위치의 입력 화소 r 하나로만 결정되는 연산(s = T(r))이다.
이웃을 보지 않으니 결국 0~255 → 0~255 대응표(LUT) 하나로 표현되고,
그래서 효과도 히스토그램이 '어떻게 옮겨지고 늘어나는지'로 설명할 수 있다.

  - linear     : s = r + β        → 히스토그램 평행 이동 (모양·표준편차는 그대로, 잘리는 부분만 손실)
  - gamma      : s = 255(r/255)^γ → 곡선 기울기가 1보다 큰 구간은 펼쳐지고, 작은 구간은 압축됨
  - equalization: s = 255·cdf(r)/N → 누적분포를 그대로 LUT로 써서 분포를 0~255에 고르게 폄

OpenCV의 변환 함수는 쓰지 않고 수식대로 직접 구현했다. (cv2는 파일 입출력에만 사용)
"""
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")            # 창 없이 파일로만 저장
import matplotlib.pyplot as plt

# 경로는 이 파일 위치 기준 (어디서 실행해도 같은 폴더를 보도록)
HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATHS = [os.path.join(HERE, "input", n) for n in ("bright.jpg", "dark.jpg", "contrast.jpg")]
OUT_ROOT = os.path.join(HERE, "output_point")

BETAS = [50, -50]
GAMMAS = [0.5, 1.0, 2.0]         # 1.0은 항등 변환이라 원본과 같아야 함 → 구현 확인용


def load_gray(path):
    # cv2.imread는 윈도우에서 한글 경로를 못 읽어서, 바이트로 읽은 뒤 imdecode로 디코딩
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def save_image(path, img):
    cv2.imencode(".png", img)[1].tofile(path)


# 히스토그램: 각 밝기값(0~255)의 화소 개수
# np.bincount 한 줄이면 되지만, 정의대로 화소를 하나씩 보면서 +1 하는 방식으로 구현
def histogram(img):
    hist = np.zeros(256, dtype=np.int64)
    for v in img.ravel():
        hist[v] += 1
    return hist


# Linear brightness: s = r + β
# uint8끼리 더하면 255를 넘을 때 0부터 다시 시작(오버플로)하므로 float로 바꿔 더한 뒤 0~255로 자름.
# 모든 화소가 같은 양만큼 움직이니 히스토그램이 통째로 평행 이동할 뿐이고 대비(표준편차)는 거의 안 바뀜.
# 줄어드는 경우는 0이나 255에서 잘려 여러 값이 한 값으로 뭉칠 때뿐이다.
def linear(img, beta):
    return np.clip(img.astype(np.float64) + beta, 0, 255).astype(np.uint8)


# Gamma correction: s = 255 × (r / 255)^γ
# 0~1로 정규화했다가 되돌리므로 0 → 0, 255 → 255는 항상 고정 → 밝은 부분이 포화되지 않음.
# 기울기 ds/dr = γ(r/255)^(γ-1) 이 1보다 큰 구간은 밝기 차이가 커지고(펼쳐짐), 작은 구간은 압축됨.
#   γ < 1: 어두운 구간 기울기 > 1 → 어두운 영상에 유리
#   γ > 1: 밝은 구간 기울기 > 1  → 밝은 영상에 유리
# 결과를 정수로 반올림하기 때문에 펼쳐진 구간에서는 히스토그램에 빈칸(빗살 모양)이 생김.
def gamma_correction(img, gamma):
    return np.round(255 * (img / 255) ** gamma).astype(np.uint8)


# Histogram equalization: s = round( cdf(r) / N × 255 )
# cdf(r)/N은 '밝기가 r 이하인 화소의 비율'. 이를 출력값으로 쓰면 출력이 0~1에 균등분포에 가까워짐.
# 화소가 몰린 구간은 cdf가 가파르게 올라 넓게 펼쳐지고, 화소가 적은 구간은 좁게 눌림.
# 영상 내용과 상관없이 분포를 강제로 펴기 때문에, 큰 봉우리가 있으면 계단 현상·잡음 강조가 생길 수 있음.
def equalization(img):
    cdf = np.cumsum(histogram(img))
    lut = np.round(cdf / img.size * 255).astype(np.uint8)   # 0~255 대응표 (point operation = LUT)
    return lut[img]                                          # 화소값을 인덱스로 써서 한 번에 변환


def process(path):
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)

    img = load_gray(path)
    results = [("original", img)]
    for b in BETAS:
        results.append((f"linear {b:+d}", linear(img, b)))
    for g in GAMMAS:
        results.append((f"gamma {g}", gamma_correction(img, g)))
    results.append(("equalization", equalization(img)))

    # 위: 영상 / 아래: 히스토그램
    # 평균 = 전체 밝기, 표준편차 = 대비(밝기가 얼마나 넓게 퍼져 있는지)로 보고 연산마다 비교
    fig, axes = plt.subplots(2, len(results), figsize=(3.2 * len(results), 6.5))
    for i, (title, res) in enumerate(results):
        save_image(os.path.join(out_dir, f"{i}_{title.replace(' ', '_')}.png"), res)
        hist = histogram(res)
        print(f"{name:<8}{title:<14} 평균 {res.mean():6.1f}  표준편차 {res.std():5.1f}")

        axes[0, i].imshow(res, cmap="gray", vmin=0, vmax=255)   # vmin/vmax 고정: 자동 대비 조정 없이 실제 밝기로 표시
        axes[0, i].set_title(title)
        axes[0, i].axis("off")
        axes[1, i].bar(range(256), hist, width=1, color="black")
        axes[1, i].set_xlim(0, 255)
        # linear ±50처럼 0, 255에 화소가 수천 개씩 쌓이면 나머지 막대가 안 보여서, 양 끝을 빼고 y축을 잡음
        axes[1, i].set_ylim(0, hist[1:255].max() * 1.1)
        axes[1, i].set_yticks([])
        axes[1, i].set_title(f"mean {res.mean():.1f} / std {res.std():.1f}", fontsize=10)

    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "compare.png"), dpi=120)
    plt.close(fig)


for p in IMAGE_PATHS:
    process(p)
