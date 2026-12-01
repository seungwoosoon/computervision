"""
과제 3 - Edge Detection 정량 비교 (BSDS500)
  - Sobel, LoG, Canny 를 교안의 수식/알고리즘대로 직접 구현 (OpenCV는 파일 입출력에만 사용)
  - parameter 를 바꿔 가며 Ground Truth boundary 와 비교해 Precision / Recall / F1 이 가장 높은 값을 찾음
필요 패키지: opencv-python(입출력), numpy, matplotlib, scipy(GT .mat 파일 읽기)

세 방법의 차이는 결국 '미분 전에 블러를 하는가'와 '검출 후 정리를 얼마나 하는가'이다.
  Sobel : 블러 없이 1차 미분 → 임계값          (위치는 정확하지만 잔무늬·잡음에 약함)
  LoG   : 가우시안 + 2차 미분 → 영교차         (잡음엔 강해지지만 닫힌 고리 모양 FP가 생김)
  Canny : 가우시안 + 1차 미분 → NMS → 이력 임계값 (얇게 만들고, 강한 엣지에 이어진 약한 엣지만 남김)
그리고 '사람이 그린 경계와 얼마나 맞는가'를 숫자로 보기 위해 평가 코드도 직접 짰다.
"""
import os
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(HERE, "input", "106025.jpg")    # BSDS500/data/images/train/106025.jpg
GT_PATH = os.path.join(HERE, "input", "106025.mat")       # BSDS500/data/groundTruth/train/106025.mat
OUT_DIR = os.path.join(HERE, "output_hw3")

# parameter 탐색 범위
# 처음엔 넓게 돌려 보고 F1이 꺾이는 구간 근처를 촘촘하게 다시 잡음 (LoG/Canny의 σ 5~8 부근)
SOBEL_THRESHOLDS = range(4, 151, 2)              # 엣지 강도(최대값 = 255로 정규화) 임계값 (교안대로 블러 없이 소벨만 적용)
LOG_SIGMAS = [3, 5, 7, 8, 9, 10]                # LoG 필터의 σ
LOG_RATIOS = [0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.02, 0.03, 0.05, 0.08]   # 영교차 강도 임계값 (최대 응답 대비)
CANNY_SIGMAS = [1, 3, 5, 6, 7, 8]                 # Canny 1단계 가우시안 σ
CANNY_HIGHS = range(4, 81, 4)                    # T_high (T_low = T_high / 2)


# ------------------------------------------------------------
# 입출력
# ------------------------------------------------------------
def load_rgb(path):
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return bgr[:, :, ::-1]                        # OpenCV는 BGR 순서라 RGB로 뒤집음 (matplotlib 표시용)


def to_gray(rgb):
    # Y = 0.299 R + 0.587 G + 0.114 B  (사람 눈이 초록에 가장 민감해서 G 가중치가 가장 큼)
    return rgb @ np.array([0.299, 0.587, 0.114])


def load_gt(path):
    # BSDS GT: 여러 명(보통 5~7명)이 각자 그린 boundary
    # 사람마다 어디까지를 '경계'로 보는지가 달라서, 한 명만 정답으로 쓰지 않고 전부 사용
    gts = loadmat(path)["groundTruth"][0]
    return [g["Boundaries"][0, 0].astype(bool) for g in gts]


# ------------------------------------------------------------
# 기본 연산
# ------------------------------------------------------------
def convolve(img, kernel):
    # f'(y,x) = Σ Σ u(j,i) · f(y+j, x+i)   (가장자리는 반사 패딩)
    # 반사 패딩: 0 패딩을 쓰면 영상 테두리에 가짜 밝기 변화가 생겨 테두리 전체가 엣지로 잡힘
    kh, kw = kernel.shape
    padded = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("yxij,ij->yx", windows, kernel)


def gaussian_kernel(sigma):
    # G(x,y) = 1/(2πσ²) · exp( -(x²+y²) / 2σ² ),  크기는 ±3σ, 합이 1이 되도록 정규화
    # ±3σ 밖은 값이 거의 0이라(전체의 99% 이상이 안쪽) 잘라도 결과 차이가 없음
    r = int(np.ceil(3 * sigma))
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    return g / g.sum()


def gaussian_blur(img, sigma):
    return convolve(img, gaussian_kernel(sigma))


# 소벨 = [1 2 1] 스무딩(세로) × [-1 0 1] 중앙 차분(가로)
# 미분 방향과 수직으로 살짝 평균을 내서 단순 차분보다 잡음에 덜 민감함
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def sobel_gradient(img):
    # 교안: 에지 강도 s = sqrt(fx² + fy²),  그래디언트 방향 θ = arctan(fy / fx)
    # arctan2를 써야 fx = 0일 때도 안 터지고 사분면까지 구분됨
    fx = convolve(img, SOBEL_X)
    fy = convolve(img, SOBEL_Y)
    mag = np.sqrt(fx ** 2 + fy ** 2)
    theta = np.arctan2(fy, fx)
    # 강도는 최대값 255로 정규화 → σ를 바꿔 블러 정도가 달라져도 같은 임계값 범위로 비교할 수 있음
    return mag / mag.max() * 255, theta


# ------------------------------------------------------------
# 1) Sobel: 소벨 마스크로 엣지 강도 → 임계값 (교안대로 별도의 스무딩 없음)
#    T를 낮추면 잔무늬까지 잡혀 Precision이 떨어지고, 높이면 약한 경계가 사라져 Recall이 떨어짐
#    임계값 하나로는 '강하지만 쓸모없는 잔무늬'와 '약하지만 진짜인 경계'를 구분할 수 없는 게 한계
# ------------------------------------------------------------
def sobel_edge(mag, threshold):
    return mag >= threshold


# ------------------------------------------------------------
# 2) LoG: ∇²G 필터 → 영교차
#    엣지(밝기가 급하게 바뀌는 곳)에서 1차 미분은 최대, 2차 미분은 부호가 바뀜(영교차)
#    2차 미분은 잡음에 매우 민감해서 가우시안을 먼저 거는데, 둘 다 선형이라 ∇²(G*f) = (∇²G)*f
#    → 미리 ∇²G 커널 하나를 만들어 한 번만 컨볼루션하면 됨
# ------------------------------------------------------------
def log_kernel(sigma):
    # ∇²G(x,y) = (x² + y² − 2σ²) / σ⁴ · exp( -(x²+y²) / 2σ² )   (상수 배는 생략)
    # 멕시칸 모자 모양이라 꼬리가 가우시안보다 길어서 ±4σ까지 잡음
    r = int(np.ceil(4 * sigma))
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    rr = xx ** 2 + yy ** 2
    k = (rr - 2 * sigma ** 2) / sigma ** 4 * np.exp(-rr / (2 * sigma ** 2))
    # 합이 0이 되게 (평탄한 곳의 응답 = 0)
    # 커널을 잘라서 합이 정확히 0이 아니면, 밝은 평탄 영역에서도 응답이 생겨 영교차 위치가 틀어짐
    return k - k.mean()


def log_response(img, sigma):
    return convolve(img, log_kernel(sigma))


def log_edge(lap, ratio):
    # 영교차: 오른쪽/아래 이웃과 부호가 바뀌고, 그 차이가 (ratio × 최대 응답)보다 큰 곳
    # 부호만 보면 평탄한 곳의 아주 작은 흔들림도 전부 영교차가 되니까, 기울기가 충분히 큰 것만 남김
    # 영교차는 +영역과 -영역의 경계라 닫힌 곡선이 되는 성질이 있음 → 바닥 무늬에서 작은 고리 모양 FP가 나오는 이유
    thr = ratio * np.abs(lap).max()
    pos = lap > 0
    zc = np.zeros(lap.shape, dtype=bool)
    zc[:, :-1] |= (pos[:, :-1] != pos[:, 1:]) & (np.abs(lap[:, :-1] - lap[:, 1:]) > thr)
    zc[:-1, :] |= (pos[:-1, :] != pos[1:, :]) & (np.abs(lap[:-1, :] - lap[1:, :]) > thr)
    return zc


# ------------------------------------------------------------
# 3) Canny (교안 알고리즘 3-3)
#    1. 가우시안 스무딩  2. 소벨 강도·방향  3. 비최대 억제  4. 이력 임계값
#    Canny가 세운 조건: 잘 검출(잡음에 강함) + 위치 정확 + 한 엣지에 응답 하나
#    → 1이 잡음, 3이 '응답 하나(얇게)', 4가 '약하지만 이어진 경계 살리기'를 담당
# ------------------------------------------------------------
def shift(a, dy, dx):
    # a를 (dy, dx)만큼 민 배열: out[y, x] = a[y + dy, x + dx]  (밖은 0)
    # NMS, 이력 임계값, 매칭에서 '이웃 화소와 비교'를 for문 없이 배열 연산으로 하려고 만든 함수
    out = np.zeros_like(a)
    h, w = a.shape
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[yd, xd] = a[ys, xs]
    return out


def non_maximum_suppression(mag, theta):
    # 그래디언트 방향을 4방향(0°, 45°, 90°, 135°)으로 나누고,
    # 그 방향(= 에지 방향에 수직)의 두 이웃보다 크거나 같을 때만 에지로 남김
    # 블러 때문에 엣지가 여러 화소 두께로 번지는데, 단면에서 꼭대기 한 화소만 남겨 1화소 두께로 만듦
    angle = np.rad2deg(theta) % 180                      # θ와 θ+180°는 같은 직선이라 0~180°로 접음
    direction = np.round(angle / 45).astype(int) % 4     # 가장 가까운 45° 단위로 반올림 (180° → 0°)
    neighbors = [(0, 1), (1, 1), (1, 0), (1, -1)]      # 각 방향의 이웃 (dy, dx), 반대쪽은 (-dy, -dx)
    keep = np.zeros(mag.shape, dtype=bool)
    for d, (dy, dx) in enumerate(neighbors):
        local_max = (mag >= shift(mag, dy, dx)) & (mag >= shift(mag, -dy, -dx))
        keep |= (direction == d) & local_max
    return np.where(keep, mag, 0)


def hysteresis(thin, low, high):
    # T_high 이상인 화소에서 추적을 시작하고, 8-이웃으로 이어진 T_low 이상 화소까지 에지로 확장
    # 진짜 경계는 길게 이어져 있으니 어딘가는 강하고, 잔무늬·잡음은 짧고 고립된 경우가 많다는 가정
    # 재귀 추적 대신 '한 칸 팽창 → weak와 AND'를 변화가 없을 때까지 반복 (결과는 연결 성분 추적과 같음)
    strong = thin >= high
    weak = thin >= low
    edge = strong.copy()
    while True:
        grown = edge.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= shift(edge, dy, dx)
        grown &= weak
        if (grown == edge).all():
            return edge
        edge = grown


def canny_edge(mag, theta, high):
    # T_low = T_high / 2 로 고정해서 탐색 차원을 하나 줄임 (Canny가 권장한 비율 2:1~3:1 범위)
    return hysteresis(non_maximum_suppression(mag, theta), high / 2, high)


# ------------------------------------------------------------
# 평가 (BSDS 벤치마크 방식을 단순화)
#  - 검출 엣지를 1화소 두께로 세선화
#  - 허용 거리(tol) 안의 검출 화소와 GT 화소를 가까운 쌍부터 1:1로 짝지음
#  - GT를 그린 사람마다 따로 짝짓고, 누구와든 짝지어진 검출 화소를 TP로 셈
#  단순히 '같은 화소인가'로 비교하면 사람이 1~2화소 옆에 그린 선은 전부 틀린 걸로 나와서 허용 거리가 필요하고,
#  1:1이 아니면 두꺼운 엣지 하나가 GT 한 줄에 여러 번 맞아 Precision이 부풀려짐
# ------------------------------------------------------------
def thin(edge):
    # Zhang-Suen 세선화
    # Sobel/LoG 결과는 두께가 2~3화소라 그대로 세면 같은 경계를 여러 번 세게 됨 → 1화소로 깎아 공정하게 비교
    # 끝점·연결을 깨지 않는 테두리 화소만 두 단계(서로 반대쪽 테두리)로 번갈아 지움 → 선이 한쪽으로 쏠리지 않고 가운데에 남음
    img = edge.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            # p2~p9: 위부터 시계 방향으로 8-이웃
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = sum(seq[:8])                                                # 이웃 중 엣지 개수 (2~6: 끝점도, 내부 화소도 아님)
            A = sum((seq[i] == 0) & (seq[i + 1] == 1) for i in range(8))   # 0→1 변화 횟수 (1이어야 지워도 연결이 안 끊김)
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            return img.astype(bool)


def offsets_within(tol):
    # 허용 거리 안의 모든 (dy, dx)를 가까운 순서대로
    # 가까운 것부터 짝지어야 멀리 있는 쌍이 가까운 쌍의 자리를 먼저 차지하지 않음 (탐욕적 매칭)
    r = int(np.floor(tol))
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= tol * tol]
    return sorted(offs, key=lambda o: o[0] ** 2 + o[1] ** 2)


def match(pred, gt, offsets):
    # 가까운 거리(offset)부터 차례로, 아직 짝이 없는 GT 화소와 검출 화소를 1:1로 짝지음
    # 같은 offset 안에서는 한 GT 화소가 정확히 한 검출 화소를 가리키므로 중복이 생기지 않음
    # (BSDS 원래 코드는 최적 이분 매칭을 쓰지만, 거리순 탐욕 매칭으로 단순화)
    pred_free = pred.copy()
    gt_free = gt.copy()
    pred_hit = np.zeros_like(pred)
    for dy, dx in offsets:
        # GT 화소 (y, x)의 짝 후보는 검출 화소 (y+dy, x+dx)
        pair = gt_free & shift(pred_free, dy, dx)
        if pair.any():
            gt_free &= ~pair
            hit_pred = shift(pair, -dy, -dx)               # 짝지어진 검출 화소 위치
            pred_free &= ~hit_pred
            pred_hit |= hit_pred
    return pred_hit, gt & ~gt_free                         # 짝지어진 검출 화소, 짝지어진 GT 화소


def evaluate(pred, gts, offsets):
    pred = thin(pred)
    n_pred = pred.sum()
    if n_pred == 0:
        return 0.0, 0.0, 0.0
    tp_pred = np.zeros_like(pred)
    gt_hit = gt_total = 0
    for gt in gts:
        p_hit, g_hit = match(pred, gt, offsets)
        tp_pred |= p_hit                          # 한 사람이라도 경계로 본 곳이면 맞은 걸로 인정
        gt_hit += g_hit.sum()
        gt_total += gt.sum()
    precision = tp_pred.sum() / n_pred          # 검출한 엣지 중 GT와 짝지어진 비율
    recall = gt_hit / gt_total                  # GT 경계 중 검출된 비율 (모든 사람의 GT를 합쳐서 계산)
    # F1: P와 R의 조화평균 → 둘 중 하나만 높아서는 점수가 안 오름 (임계값 극단으로 점수 올리는 걸 막음)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


# ------------------------------------------------------------
# parameter 탐색
# ------------------------------------------------------------
def search(img, gts, offsets):
    rows = []      # (method, param1, param2, P, R, F1)
    mag, _ = sobel_gradient(img)
    for t in SOBEL_THRESHOLDS:
        rows.append(("Sobel", "-", t, *evaluate(sobel_edge(mag, t), gts, offsets)))
    for s in LOG_SIGMAS:
        lap = log_response(img, s)                 # 무거운 컨볼루션은 σ마다 한 번만, 임계값만 바꿔 가며 평가
        for r in LOG_RATIOS:
            rows.append(("LoG", s, r, *evaluate(log_edge(lap, r), gts, offsets)))
    for s in CANNY_SIGMAS:
        mag, theta = sobel_gradient(gaussian_blur(img, s))
        for h in CANNY_HIGHS:
            rows.append(("Canny", s, h, *evaluate(canny_edge(mag, theta, h), gts, offsets)))
    return rows


def make_edge(img, method, p1, p2):
    if method == "Sobel":
        return sobel_edge(sobel_gradient(img)[0], p2)
    if method == "LoG":
        return log_edge(log_response(img, p1), p2)
    return canny_edge(*sobel_gradient(gaussian_blur(img, p1)), p2)


def param_text(method, p1, p2):
    if method == "Sobel":
        return f"T={p2}"
    if method == "LoG":
        return f"σ={p1}, ratio={p2}"
    return f"σ={p1}, T=({p2 / 2:g},{p2})"


# ------------------------------------------------------------
# 그림
# ------------------------------------------------------------
def error_map(pred, gts, offsets):
    # 초록: 맞게 검출(TP) / 빨강: 잘못 검출(FP) / 파랑: 놓친 GT(FN, 첫 번째 GT 기준)
    # F1 숫자만으로는 '어디서' 틀렸는지 모르니까, 오류 종류를 영상 위에 색으로 찍어서 확인
    tp = np.zeros_like(pred)
    for k, gt in enumerate(gts):
        p_hit, g_hit = match(pred, gt, offsets)
        tp |= p_hit
        if k == 0:
            missed = gt & ~g_hit
    out = np.full(pred.shape + (3,), 255, np.uint8)
    out[pred & ~tp] = (230, 0, 0)
    out[tp] = (0, 160, 0)
    out[missed] = (0, 0, 255)
    return out


def show(ax, img, title):
    if img.ndim == 3:
        ax.imshow(img)
    else:
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)      # 엣지/GT: 흰 바탕에 검은 선
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save_figures(rgb, gts, best, edges, rows, offsets):
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
    show(axes[0], rgb, "original")
    # GT 평균: 진할수록 여러 사람이 동의한 경계
    show(axes[1], np.mean(gts, axis=0), f"Ground Truth (average of {len(gts)})")
    for ax, (m, p1, p2, P, R, F) in zip(axes[2:], best):
        show(ax, edges[m], f"{m} ({param_text(m, p1, p2)})\nP {P:.3f} / R {R:.3f} / F1 {F:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "1_best_results.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (m, *_rest) in zip(axes, best):
        show(ax, error_map(edges[m], gts, offsets), f"{m}  (green TP / red FP / blue FN)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "2_error_maps.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # parameter에 따른 F1 곡선: 최적값이 뾰족한지 완만한지(= parameter에 얼마나 민감한지)도 같이 볼 수 있음
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.2))
    for ax, (m, xlabel) in zip(axes, [("Sobel", "threshold T"), ("LoG", "zero-crossing ratio"),
                                      ("Canny", "T_high (T_low = T_high/2)")]):
        sub = [r for r in rows if r[0] == m]
        for p1 in sorted({r[1] for r in sub}, key=lambda v: -1 if v == "-" else v):
            pts = [(r[2], r[5]) for r in sub if r[1] == p1]
            label = "no blur" if p1 == "-" else f"σ={p1}"
            ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", ms=3, label=label)
        ax.set_title(m)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("F1-score")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "3_f1_vs_param.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    rgb = load_rgb(IMAGE_PATH)
    img = to_gray(rgb.astype(np.float64))
    gts = load_gt(GT_PATH)

    # 허용 거리: BSDS 벤치마크와 같이 영상 대각선 길이의 0.75%  (이 영상은 약 4.3 px)
    tol = 0.0075 * np.hypot(*img.shape)
    offsets = offsets_within(tol)
    print(f"영상 {img.shape[1]}x{img.shape[0]}, GT {len(gts)}명, 허용 거리 {tol:.1f} px")

    rows = search(img, gts, offsets)
    with open(os.path.join(OUT_DIR, "all_results.csv"), "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: 엑셀에서 안 깨지게
        w = csv.writer(f)
        w.writerow(["method", "param1", "param2", "precision", "recall", "f1"])
        w.writerows(rows)

    # TP 화소가 GT 경계에서 평균 몇 화소 떨어져 있는지 (경계 위치 정확도)
    # 허용 거리 안이면 TP로 세니까 F1만으로는 위치가 얼마나 정확한지 알 수 없음 → 블러의 대가(경계 번짐)를 따로 확인
    # distanceTransform: 0인 화소(= GT 경계)까지의 거리를 모든 화소에 대해 계산해 줌
    dist_to_gt = cv2.distanceTransform((~np.any(gts, axis=0)).astype(np.uint8), cv2.DIST_L2, 5)

    best, edges = [], {}
    print(f"{'method':<7}{'best parameter':<24}{'Precision':>10}{'Recall':>9}{'F1':>8}{'TP 평균 거리':>12}")
    for m in ["Sobel", "LoG", "Canny"]:
        b = max((r for r in rows if r[0] == m), key=lambda r: r[5])     # 방법마다 F1이 가장 높은 parameter
        best.append(b)
        edges[m] = thin(make_edge(img, m, b[1], b[2]))      # 평가에 쓴 것과 같은 세선화된 결과
        cv2.imencode(".png", (~edges[m]).astype(np.uint8) * 255)[1].tofile(os.path.join(OUT_DIR, f"best_{m}.png"))
        tp = np.zeros_like(edges[m])
        for gt in gts:
            tp |= match(edges[m], gt, offsets)[0]
        print(f"{m:<7}{param_text(m, b[1], b[2]):<24}{b[3]:>10.3f}{b[4]:>9.3f}{b[5]:>8.3f}{dist_to_gt[tp].mean():>10.2f} px")

    save_figures(rgb, gts, best, edges, rows, offsets)
