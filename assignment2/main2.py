"""
과제 2 - Filtering 및 Geometric Operation 분석
  Part A: Gaussian noise 추가 → Mean / Gaussian / Median filter (3x3, 5x5, 9x9) → MSE, PSNR
  Part B: 1/8 축소 → Nearest / Bilinear / Bicubic 으로 원래 크기 확대 → MSE, PSNR, 확대 비교
필터와 보간은 직접 구현 (영상은 흑백으로 처리)

핵심 질문
  A: 커널을 키우면 잡음은 줄지만 경계·텍스처도 같이 뭉개짐 → 어디가 균형점인가, 필터마다 어떻게 다른가
  B: 보간에 참고하는 이웃이 많을수록(1 → 4 → 16개) 좋아지는가, 그리고 축소로 잃은 정보는 되살릴 수 있는가
"""
import os
import cv2
import numpy as np
import matplotlib
import time
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(HERE, "input", "bright.jpg")
OUT_DIR = os.path.join(HERE, "output_hw2")

NOISE_SIGMA = 30          # Gaussian noise 표준편차 (꽤 강하게 줘서 필터 간 차이가 드러나게)
KSIZES = [3, 5, 9]
SCALE = 8                 # 1/8 축소 → 64개 화소가 1개로 합쳐지므로 고주파 정보는 거의 다 사라짐
BICUBIC_A = -0.5          # bicubic 커널 계수 (Keys가 제안한 값. 이때 보간 오차가 가장 빨리 줄어듦 = 3차 정확도)

# 확대해서 볼 영역 (y, x, 높이, 너비)
# PSNR은 영상 전체 평균이라 경계가 뭉개진 정도가 잘 안 드러나서, 경계/텍스처 영역을 따로 잘라 눈으로 비교
EDGE_BOX = (80, 120, 120, 160)     # 눈 주변 (edge)
TEXTURE_BOX = (0, 230, 120, 160)   # 이마 털 무늬 (texture)


def load_gray(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def save_image(path, img):
    cv2.imencode(".png", img)[1].tofile(path)


# ------------------------------------------------------------
# 평가 지표
# ------------------------------------------------------------
# MSE = (1/N) Σ (f - g)^2
# uint8끼리 빼면 음수가 255 근처로 감기므로 float로 바꿔서 계산
def mse(a, b):
    return np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)


# PSNR = 10 log10( 255^2 / MSE )
# 최대 신호(255) 대비 오차 크기를 dB로 본 것. MSE가 절반이 되면 약 3 dB 오름
def psnr(a, b):
    return 10 * np.log10(255 ** 2 / mse(a, b))


# ------------------------------------------------------------
# Part A - 필터
# ------------------------------------------------------------
def add_gaussian_noise(img, sigma, seed=0):
    # f'(y,x) = f(y,x) + n(y,x), n ~ N(0, σ²)  (화소마다 독립, seed 고정해서 매번 같은 잡음)
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def windows(img, k):
    # 각 화소를 중심으로 한 k×k 이웃을 모아 (H, W, k, k) 배열로 만듦
    # 이중 for문 대신 sliding_window_view를 쓰면 복사 없이 '보기(view)'만 만들어서 빠름
    # 가장자리는 반사 패딩: 0으로 채우면 테두리가 어두워지는데, 반사하면 원래 밝기가 이어짐
    pad = k // 2
    padded = np.pad(img.astype(np.float64), pad, mode="reflect")
    return sliding_window_view(padded, (k, k))


def convolve(img, kernel):
    # g(y,x) = Σ Σ h(i,j) · f(y+i, x+j)
    # 엄밀히는 커널을 뒤집지 않으니 상관(correlation)이지만, 여기 커널은 모두 대칭이라 결과가 같음
    # einsum: 각 위치(y,x)의 k×k 창과 커널을 원소별로 곱해 i,j 방향으로 더함
    out = np.einsum("yxij,ij->yx", windows(img, kernel.shape[0]), kernel)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def mean_filter(img, k):
    # 모든 가중치가 1/k² → 이웃을 똑같이 섞음
    # 독립 잡음은 k²개를 평균하면 표준편차가 1/k로 줄지만, 경계도 같은 비율로 섞여 흐려짐
    return convolve(img, np.ones((k, k)) / (k * k))


def gaussian_kernel(k):
    # h(x,y) = exp( -(x² + y²) / 2σ² ),  합이 1이 되도록 정규화 (합이 1이어야 평균 밝기가 유지됨)
    # 가까운 화소일수록 가중치가 크고 멀수록 빠르게 줄어서, 같은 크기의 mean보다 덜 흐려짐
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8          # 커널 크기에 맞춘 σ (OpenCV 기본값과 같은 식)
    ax = np.arange(k) - k // 2                         # 예: k=5 → [-2, -1, 0, 1, 2]
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_filter(img, k):
    return convolve(img, gaussian_kernel(k))


def median_filter(img, k):
    # k×k 이웃의 중앙값 (선형 연산이 아니라 컨볼루션으로는 못 씀)
    # 경계 양쪽 중 화소가 많은 쪽 값을 고르니 경계는 비교적 살아남지만,
    # Gaussian 잡음은 모든 화소가 조금씩 흔들리는 형태라 평균 계열보다 제거 효과가 떨어짐 (소금·후추 잡음에 강함)
    # 정렬이 필요해서 k가 커질수록 가장 느림
    return np.median(windows(img, k), axis=(2, 3)).astype(np.uint8)


# ------------------------------------------------------------
# Part B - 보간
# ------------------------------------------------------------
def downscale(img, s):
    # s×s 블록의 평균으로 축소
    # 그냥 s칸마다 하나씩 뽑으면 고주파가 저주파로 섞여 들어오는 앨리어싱이 생겨서, 블록 평균(저역 통과 + 샘플링)으로 줄임
    h, w = img.shape
    return img.reshape(h // s, s, w // s, s).mean(axis=(1, 3)).round().astype(np.uint8)


def src_coords(out_len, in_len):
    # 후방 변환: 출력 화소마다 '입력의 어디서 값을 가져올지'를 계산 (전방 변환은 출력에 빈 구멍이 생김)
    # 화소를 점이 아니라 1×1 칸으로 보고 칸의 중심끼리 맞춤:  x_src = (x_dst + 0.5) × (in / out) − 0.5
    # 모서리끼리 맞추면(x_src = x_dst × in/out) 확대 결과가 왼쪽 위로 몇 화소 밀려 원본과 어긋남
    return (np.arange(out_len) + 0.5) * (in_len / out_len) - 0.5


def nearest(img, out_h, out_w):
    # 가장 가까운 입력 화소 값을 그대로 복사 → 8배 확대면 8×8 블록이 생겨 모자이크·계단 현상
    h, w = img.shape
    ys = np.clip(np.round(src_coords(out_h, h)), 0, h - 1).astype(int)
    xs = np.clip(np.round(src_coords(out_w, w)), 0, w - 1).astype(int)
    return img[ys][:, xs]


def resize_1d(img, out_len, axis, kernel, support):
    # 한 방향으로 보간: 주변 화소들에 kernel(거리) 가중치를 곱해 더함
    # bilinear/bicubic 커널은 x, y로 분리 가능해서(h(x,y) = h(x)·h(y)) 가로 한 번, 세로 한 번 하면 2D와 같음
    # support: 한쪽으로 참고하는 화소 수 (linear 1 → 2개, cubic 2 → 4개)
    img = np.moveaxis(img.astype(np.float64), axis, 0)    # 보간할 축을 맨 앞으로 보내 같은 코드로 처리
    n = img.shape[0]
    src = src_coords(out_len, n)
    base = np.floor(src).astype(int)
    out = np.zeros((out_len,) + img.shape[1:])
    for offset in range(-support + 1, support + 1):       # cubic이면 base-1, base, base+1, base+2
        idx = base + offset
        weight = kernel(src - idx)                        # 거리에 따른 가중치
        out += weight[:, None] * img[np.clip(idx, 0, n - 1)]   # 영상 밖 인덱스는 가장자리 값으로
    return np.moveaxis(out, 0, axis)


def linear_kernel(d):
    # 거리 d에 대해 w = 1 − |d|  → 두 점을 직선으로 잇는 것과 같음
    # 기울기가 화소 경계에서 꺾여서, 결과가 매끄럽긴 하지만 경계가 넓게 퍼져 흐려 보임
    d = np.abs(d)
    return np.where(d < 1, 1 - d, 0)


def cubic_kernel(d, a=BICUBIC_A):
    # Keys cubic convolution: |d| ≤ 1, 1 < |d| < 2 구간을 3차식으로 이음
    # a < 0이면 1 < |d| < 2 구간 가중치가 음수 → 경계 반대편 값을 살짝 빼 주는 효과로 경계가 더 선명해짐
    # (대신 경계 근처에서 약간의 overshoot가 생길 수 있어서 마지막에 0~255로 자름)
    d = np.abs(d)
    return np.where(d <= 1, (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1,
           np.where(d < 2, a * d ** 3 - 5 * a * d ** 2 + 8 * a * d - 4 * a, 0))


def bilinear(img, out_h, out_w):
    tmp = resize_1d(img, out_w, 1, linear_kernel, 1)      # 가로 방향
    out = resize_1d(tmp, out_h, 0, linear_kernel, 1)      # 세로 방향 (2×2 = 4개 화소 참조)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def bicubic(img, out_h, out_w):
    tmp = resize_1d(img, out_w, 1, cubic_kernel, 2)
    out = resize_1d(tmp, out_h, 0, cubic_kernel, 2)       # 4×4 = 16개 화소 참조
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------
# 그림 저장
# ------------------------------------------------------------
def crop(img, box):
    y, x, h, w = box
    return img[y:y + h, x:x + w]


def save_grid(images, titles, rows, cols, path, scale=3.2):
    fig, axes = plt.subplots(rows, cols, figsize=(scale * cols, (scale * 0.75 + 0.6) * rows))  # 제목 두 줄이 들어갈 여유
    for ax, img, title in zip(np.ravel(axes), images, titles):
        # interpolation="nearest": matplotlib이 표시하면서 또 보간하면 nearest의 블록이 흐려 보여서 끔
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax in np.ravel(axes)[len(images):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")   # 제목이 잘리지 않게 여백 자동 조절
    plt.close(fig)


# ------------------------------------------------------------
# main
# ------------------------------------------------------------
def part_a(img):
    noisy = add_gaussian_noise(img, NOISE_SIGMA)
    print(f"[Part A] noisy        MSE {mse(img, noisy):7.1f}  PSNR {psnr(img, noisy):5.2f} dB")

    filters = [("Mean", mean_filter), ("Gaussian", gaussian_filter), ("Median", median_filter)]
    full, zoom, titles = [], [], []
    for name, func in filters:
        for k in KSIZES:
            start = time.perf_counter()
            out = func(noisy, k)
            ms = (time.perf_counter() - start) * 1000
            save_image(os.path.join(OUT_DIR, f"A_{name}_{k}x{k}.png"), out)
            # 기준은 잡음 영상이 아니라 '원본' → 잡음을 얼마나 지웠는지 + 원래 세부를 얼마나 지켰는지가 같이 반영됨
            print(f"[Part A] {name:<9}{k}x{k}  MSE {mse(img, out):7.1f}  PSNR {psnr(img, out):5.2f} dB  시간 {ms:8.1f} ms")
            full.append(out)
            zoom.append(crop(out, EDGE_BOX))
            titles.append(f"{name} {k}x{k}\nPSNR {psnr(img, out):.2f} dB")

    save_image(os.path.join(OUT_DIR, "A_noisy.png"), noisy)
    save_grid([img, noisy], ["original", f"noisy (σ={NOISE_SIGMA})\nPSNR {psnr(img, noisy):.2f} dB"],
              1, 2, os.path.join(OUT_DIR, "A_0_original_noisy.png"), scale=4)
    save_grid(full, titles, 3, 3, os.path.join(OUT_DIR, "A_1_filters.png"), scale=4)
    save_grid([crop(img, EDGE_BOX), crop(noisy, EDGE_BOX)] + zoom,
              ["original", "noisy"] + titles, 3, 4, os.path.join(OUT_DIR, "A_2_filters_zoom.png"))


def part_b(img):
    h, w = img.shape
    img = img[: h // SCALE * SCALE, : w // SCALE * SCALE]   # 8의 배수 크기로 자름 (블록 평균·원래 크기 복원이 딱 맞도록)
    h, w = img.shape
    small = downscale(img, SCALE)
    save_image(os.path.join(OUT_DIR, "B_small.png"), small)

    methods = [("Nearest", nearest), ("Bilinear", bilinear), ("Bicubic", bicubic)]
    results = []
    for name, func in methods:
        start = time.perf_counter()
        out = func(small, h, w)
        ms = (time.perf_counter() - start) * 1000
        save_image(os.path.join(OUT_DIR, f"B_{name}.png"), out)
        print(f"[Part B] {name:<9}  MSE {mse(img, out):7.1f}  PSNR {psnr(img, out):5.2f} dB  시간 {ms:8.1f} ms")
        results.append((name, out))

    titles = ["original"] + [f"{n}\nPSNR {psnr(img, o):.2f} dB" for n, o in results]
    outs = [img] + [o for _, o in results]
    save_grid(outs, titles, 1, 4, os.path.join(OUT_DIR, "B_1_interpolation.png"), scale=4)
    # 텍스처 영역은 어떤 보간을 써도 원본 털 무늬가 안 돌아옴 → 축소 때 평균으로 사라진 정보는 보간으로 못 만듦
    save_grid([crop(o, EDGE_BOX) for o in outs] + [crop(o, TEXTURE_BOX) for o in outs],
              [f"edge - {t}" for t in titles] + [f"texture - {t}" for t in titles],
              2, 4, os.path.join(OUT_DIR, "B_2_zoom.png"))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    image = load_gray(IMAGE_PATH)
    part_a(image)
    part_b(image)
