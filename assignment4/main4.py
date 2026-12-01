"""
과제 4 - SLIC Superpixel Segmentation
  교안의 SLIC 수도 코드대로 직접 구현 (OpenCV는 파일 입출력에만 사용)
    1. 초기 중심점: 격자 간격 S = sqrt(N/K)로 배치, 3x3 이웃 중 gradient가 가장 작은 위치로 이동
    2. 픽셀 할당: 각 중심점 주변 2S x 2S 영역의 픽셀만 보고 거리 D가 가장 작은 중심점에 할당
    3. 중심점 갱신: 할당된 픽셀들의 평균 색(LAB)과 평균 위치로 갱신
    4. 수렴 확인: 중심점 이동이 작거나 최대 반복 횟수에 도달하면 종료
    5. 연결성 보정: 너무 작은 영역은 인접한 슈퍼픽셀에 병합
  결과는 경계를 원본 위에 표시하고, 두 영역을 확대해 시각적으로 비교
  거리: D = sqrt( dc² + (m/S)² · ds² )   dc: LAB 색 거리, ds: 위치 거리

SLIC는 (L, a, b, y, x) 5차원 공간에서 하는 k-means라고 이해했다.
보통 k-means와 다른 점은 두 가지
  - 중심점마다 2S×2S 창 안의 화소만 비교 → 화소 수 N에 대해 O(N) (전체 비교면 O(NK))
  - 색 거리와 위치 거리를 m/S로 섞음 → m이 '얼마나 반듯한 모양을 원하는가'를 정하는 손잡이
"""
import os
from collections import deque
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(HERE, "input", "image.png")
OUT_DIR = os.path.join(HERE, "output_hw4")
MAX_SIDE = 600                           # 큰 사진은 긴 변을 600화소로 줄여서 사용 (BFS 연결성 보정이 파이썬 루프라 느림)

K_LIST = [50, 200, 500, 1500]            # m 고정, K 변화
M_FIXED = 10                             # SLIC 논문에서 주로 쓴 값 (LAB 기준 권장 범위 1~40)
M_LIST = [1, 5, 20, 50]                  # K 고정, m 변화
K_FIXED = 300

MAX_ITER = 10                            # 논문에서 10번이면 대부분 수렴한다고 해서 그대로 사용
# 확대해서 볼 영역 (이름, (y, x, 높이, 너비), 상자 색)  ※ 긴 변 600화소로 줄인 영상 기준 좌표
# 1은 '색이 비슷한 두 물체의 경계를 잡는가', 2는 '의미 없는 무늬에 끌려가지 않는가'를 보려고 고른 영역
ZOOMS = [
    ("zoom 1: coaster vs desk (similar color)", (120, 385, 100, 150), "red"),
    ("zoom 2: wood grain", (250, 440, 110, 160), "deepskyblue"),
]


# ------------------------------------------------------------
# 입출력
# ------------------------------------------------------------
def load_rgb(path):
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:                                        # 입력 크기만 맞추는 용도
        # INTER_AREA: 줄일 때는 영역 평균이라 앨리어싱(물결 무늬)이 덜 생김
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr[:, :, ::-1].copy()


def rgb_to_lab(rgb):
    # sRGB → 선형 RGB → XYZ (D65) → CIE LAB
    # RGB 거리는 사람이 느끼는 색 차이와 안 맞는데, LAB은 유클리드 거리가 지각 차이에 가깝게 설계됨
    # → dc를 그냥 LAB 공간의 거리로 쓸 수 있음
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)   # 감마 풀기 (sRGB는 어두운 쪽을 늘려 저장돼 있음)
    M = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])  # 기준 백색으로 정규화
    # 세제곱근: 사람 눈의 밝기 감각이 비선형이라서. 아주 어두운 구간은 기울기가 무한대가 되지 않게 직선으로 이음
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])        # 빨강(+) ↔ 초록(−)
    b = 200 * (f[..., 1] - f[..., 2])        # 노랑(+) ↔ 파랑(−)
    return np.stack([L, a, b], axis=-1)


# ------------------------------------------------------------
# SLIC
# ------------------------------------------------------------
def gradient_magnitude(lab):
    # G(x,y) = ||I(x+1,y) − I(x−1,y)||² + ||I(x,y+1) − I(x,y−1)||²   (SLIC 논문의 정의)
    p = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge")
    gx = p[1:-1, 2:] - p[1:-1, :-2]
    gy = p[2:, 1:-1] - p[:-2, 1:-1]
    return (gx ** 2).sum(-1) + (gy ** 2).sum(-1)


def init_centers(lab, k):
    # 1. 격자 간격 S로 중심점 배치 후, 3x3 이웃에서 gradient가 가장 작은 곳으로 이동
    # S = sqrt(N/K): 슈퍼픽셀 하나가 대략 S×S 화소를 차지하도록
    # 중심이 경계 위에 놓이면 시작부터 두 물체의 평균색을 갖게 돼서, 평탄한 쪽으로 살짝 옮겨 줌 (잡음 화소도 피함)
    h, w = lab.shape[:2]
    S = np.sqrt(h * w / k)
    grad = gradient_magnitude(lab)
    centers = []
    for y in np.arange(S / 2, h, S):
        for x in np.arange(S / 2, w, S):
            cy, cx = int(y), int(x)
            y0, y1 = max(cy - 1, 0), min(cy + 2, h)
            x0, x1 = max(cx - 1, 0), min(cx + 2, w)
            win = grad[y0:y1, x0:x1]
            dy, dx = np.unravel_index(np.argmin(win), win.shape)
            ny, nx = y0 + dy, x0 + dx
            centers.append([*lab[ny, nx], ny, nx])      # [L, a, b, y, x]
    return np.array(centers, dtype=np.float64), S


def assign(lab, centers, S, m):
    # 2. 각 중심점 주변 2S x 2S 영역만 보고, D가 가장 작은 중심점에 픽셀 할당
    # 슈퍼픽셀 크기가 대략 S라서 2S 창이면 자기 영역을 다 덮음 → 멀리 있는 중심과는 비교할 필요가 없음
    # 반복문을 화소가 아니라 중심점 기준으로 돌리고, 화소마다 지금까지의 최소 거리(dist)를 기억해 갱신
    h, w = lab.shape[:2]
    labels = -np.ones((h, w), dtype=np.int64)
    dist = np.full((h, w), np.inf)
    yy, xx = np.mgrid[0:h, 0:w]
    r = int(np.ceil(S))
    for i, (L, a, b, cy, cx) in enumerate(centers):
        y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 1, h)
        x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 1, w)
        win = lab[y0:y1, x0:x1]
        dc2 = ((win - [L, a, b]) ** 2).sum(-1)                                  # 색 거리²
        ds2 = (yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2       # 위치 거리²
        # 위치 거리를 S로 나눠 '슈퍼픽셀 몇 개만큼 떨어졌나'로 정규화 → K가 바뀌어도 m의 의미가 유지됨
        # m이 크면 위치 항이 지배해 격자처럼 반듯해지고, 작으면 색만 따라가 모양이 들쭉날쭉해짐
        D = np.sqrt(dc2 + (m / S) ** 2 * ds2)
        closer = D < dist[y0:y1, x0:x1]
        dist[y0:y1, x0:x1][closer] = D[closer]
        labels[y0:y1, x0:x1][closer] = i
    return labels


def update(lab, labels, centers):
    # 3. 할당된 픽셀들의 평균 LAB 색과 평균 위치로 중심점 갱신 (k-means의 M 단계)
    h, w = labels.shape
    yy, xx = np.mgrid[0:h, 0:w]
    feats = np.concatenate([lab.reshape(-1, 3), yy.reshape(-1, 1), xx.reshape(-1, 1)], axis=1)
    idx = labels.ravel()
    sums = np.zeros_like(centers)
    # np.add.at: 같은 라벨이 여러 번 나와도 전부 누적됨 (sums[idx] += feats는 중복 인덱스가 한 번만 더해짐)
    np.add.at(sums, idx, feats)
    counts = np.bincount(idx, minlength=len(centers))
    new = centers.copy()
    has = counts > 0                             # 화소를 하나도 못 받은 중심은 0으로 나누지 않게 그대로 둠
    new[has] = sums[has] / counts[has, None]
    return new


def enforce_connectivity(labels, S):
    # 5. 같은 라벨이라도 떨어져 있는 조각을 나누고, 너무 작은 조각(평균 크기의 1/4 미만)은
    #    인접한 슈퍼픽셀에 병합
    # k-means는 공간 연결을 보장하지 않아서 한 라벨이 여러 조각으로 흩어지거나 작은 섬이 생김
    h, w = labels.shape
    min_size = max(int(S * S / 4), 1)
    new = -np.ones((h, w), dtype=np.int64)
    next_label = 0
    for sy in range(h):
        for sx in range(w):
            if new[sy, sx] >= 0:
                continue
            # BFS로 같은 라벨의 4-연결 조각 찾기
            comp = [(sy, sx)]
            new[sy, sx] = next_label
            q = deque(comp)
            adjacent = -1
            while q:
                y, x = q.popleft()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w:
                        if new[ny, nx] < 0 and labels[ny, nx] == labels[sy, sx]:
                            new[ny, nx] = next_label
                            comp.append((ny, nx))
                            q.append((ny, nx))
                        elif new[ny, nx] >= 0 and new[ny, nx] != next_label:
                            # 래스터 순서로 훑으니 위·왼쪽 이웃은 이미 라벨이 정해져 있음 → 그쪽에 붙임
                            adjacent = new[ny, nx]          # 이미 정해진 이웃 슈퍼픽셀
            if len(comp) < min_size and adjacent >= 0:
                ys, xs = zip(*comp)
                new[ys, xs] = adjacent                      # 작은 조각은 이웃에 병합
            else:
                next_label += 1
    return new


def slic(rgb, k, m, max_iter=MAX_ITER, tol=0.5):
    lab = rgb_to_lab(rgb.astype(np.float64))
    centers, S = init_centers(lab, k)
    for it in range(max_iter):
        labels = assign(lab, centers, S, m)
        new = update(lab, labels, centers)
        shift = np.sqrt(((new[:, 3:] - centers[:, 3:]) ** 2).sum(1)).mean()   # 중심점 평균 이동 거리 (위치만 봄)
        centers = new
        if shift < tol:                                     # 4. 수렴 확인 (평균 0.5화소 미만이면 사실상 안 움직임)
            break
    return enforce_connectivity(labels, S), it + 1


# ------------------------------------------------------------
# 그림
# ------------------------------------------------------------
def boundaries(labels):
    # 오른쪽 또는 아래 이웃과 라벨이 다르면 경계
    b = np.zeros(labels.shape, dtype=bool)
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    b[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return b


def overlay(rgb, labels, color=(255, 255, 0)):
    out = rgb.copy()
    out[boundaries(labels)] = color
    return out


def save_grid(rgb, results, path):
    # 1행: 전체 결과 / 2행: 확대 1 (코스터-책상 경계) / 3행: 확대 2 (나무결)
    n = len(results)
    fig, axes = plt.subplots(1 + len(ZOOMS), n, figsize=(4.6 * n, 3.4 * (1 + len(ZOOMS)) + 0.6))
    for i, (k, m, labels) in enumerate(results):
        ov = overlay(rgb, labels)
        axes[0, i].imshow(ov)
        # 실제 개수는 K와 조금 다름 (격자가 영상에 딱 안 맞고, 연결성 보정에서 조각이 합쳐지거나 나뉨)
        axes[0, i].set_title(f"K={k}, m={m}  ({labels.max() + 1} superpixels)", fontsize=11)
        for j, (name, (y, x, h, w), color) in enumerate(ZOOMS):
            axes[0, i].add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=color, lw=1.8))
            axes[1 + j, i].imshow(ov[y:y + h, x:x + w], interpolation="nearest")
            axes[1 + j, i].set_title(name, fontsize=10, color=color)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def run(rgb, k, m):
    labels, iters = slic(rgb, k, m)
    print(f"  K={k:5d}  m={m:3d}  슈퍼픽셀 {labels.max() + 1:5d}개  반복 {iters:2d}회")
    return k, m, labels


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    rgb = load_rgb(IMAGE_PATH)
    print(f"영상 {rgb.shape[1]}x{rgb.shape[0]}")

    # 한 번에 하나만 바꿔야 어떤 효과인지 구분되니까 K 실험과 m 실험을 따로 함
    print(f"[K 변화, m = {M_FIXED}]")
    save_grid(rgb, [run(rgb, k, M_FIXED) for k in K_LIST], os.path.join(OUT_DIR, "1_K_change.png"))

    print(f"[m 변화, K = {K_FIXED}]")
    save_grid(rgb, [run(rgb, K_FIXED, m) for m in M_LIST], os.path.join(OUT_DIR, "2_m_change.png"))
