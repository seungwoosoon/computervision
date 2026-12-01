"""
과제 6 - 스테레오 시차 맵과 깊이 맵 (OpenCV StereoSGBM)
  1. 왼쪽/오른쪽 영상 읽기 (아이폰 16e, 1배 렌즈, 1:1 사진, 카메라를 오른쪽으로 b = 16.8cm 평행 이동)
  2. 손으로 옮겨 찍어 생긴 세로 어긋남(위아래 이동 + 약간의 기울어짐)을 SIFT 대응점으로 구해 보정
  3. StereoSGBM으로 시차 p 계산
  4. 깊이 z = b·f / p 로 변환하고, 지정한 지점까지의 거리를 실제 거리와 비교
     (카메라가 아래를 향해 있어 z(광축 방향 깊이) 대신 렌즈에서 물체까지의 직선 거리로 비교)

삼각측량 식 유도 (광축이 평행하고 x축이 일치할 때)
  x_left = f·X / z,  x_right = f·(X − b) / z  →  p = x_left − x_right = b·f / z  →  z = b·f / p
  가까울수록 시차가 크고, 멀수록 작음. 1화소 시차 오차가 만드는 깊이 오차는 Δz ≈ z² / (b·f) → 거리 제곱에 비례
"""
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LEFT_PATH = os.path.join(HERE, "input", "IMG_5753.jpeg")     # 왼쪽 카메라
RIGHT_PATH = os.path.join(HERE, "input", "IMG_5754.jpeg")    # 오른쪽 카메라 (오른쪽으로 16.8cm 이동)
OUT_DIR = os.path.join(HERE, "output_hw6")

BASELINE = 0.168                # b: 두 카메라 사이 거리 (m) → 길수록 시차가 커져 먼 거리 정밀도가 좋아지지만, 겹치는 영역이 줄어듦
F35 = 26.0                      # 35mm 환산 초점 거리 (아이폰 16e 1배 렌즈)
WORK = 1288                     # 계산 속도를 위해 긴 변을 1288화소로 줄여서 사용 (원본 4284의 약 0.3배)

# SGBM parameter
NUM_DISP = 256                  # 시차 탐색 범위 (16의 배수). 가장 가까운 바닥의 시차(약 215px)보다 크게 잡아야 잘리지 않음
BLOCK = 7                       # 매칭 블록 크기 (작으면 잡음에 약하고, 크면 경계가 뭉개짐)

# 실제 거리와 비교할 지점: (이름, (x, y) 줄인 왼쪽 영상(1288x1288)의 좌표, 실제 거리 m)
#   실제 거리 = 왼쪽 촬영 위치의 렌즈에서 그 지점까지 줄자로 잰 직선 거리
#   영상에서 위치를 정확히 찍을 수 있고 줄자로 재기 쉬운 '모서리'만 골랐음
# 깊이가 틀리는 대표 영역: (설명, (x, y, 너비, 높이)) 줄인 영상 좌표
BAD_REGIONS = [
    ("textureless: shredder front", (780, 110, 400, 450)),
    ("horizontal edge: shredder bottom", (790, 625, 280, 90)),
    ("occlusion: fridge edge", (1170, 380, 118, 270)),
]
CALIB = "floor tile corner"     # 배율 보정에 쓸 지점 (나머지 두 지점으로 확인)
POINTS = [
    ("extinguisher stand corner", (674, 612), 1.82),    # 소화기 받침대 앞면 왼쪽 아래 모서리
    ("table leg bottom", (890, 792), 1.61),             # 흰 책상 다리가 바닥에 닿는 끝
    ("floor tile corner", (941, 1019), 1.34),           # 바닥 타일 네 장이 만나는 점
]


def load(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    s = WORK / max(img.shape[:2])
    # 영상을 줄이면 화소 단위 f와 시차도 같은 비율로 줄어서 z = b·f/p 는 그대로 → 줄인 영상 기준 f만 쓰면 됨
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def focal_px(width, height):
    # 35mm 환산 초점 거리 → 화소 단위: f = F35 / 43.27mm(35mm 필름 대각선) × 영상 대각선 화소 수
    # 화각이 같다는 조건으로 비례식을 세운 것 (센서 크기를 몰라도 됨)
    # 1:1 사진은 4:3 화면의 가운데를 잘라낸 것이라, 원래 4:3 화면(짧은 변 × 4/3)의 대각선을 사용
    # 캘리브레이션 없이 공칭값으로 구한 f라서 몇 % 오차가 있을 수 있음 → 아래에서 배율 k로 확인
    short = min(width, height)
    return F35 / 43.27 * np.hypot(short, short * 4 / 3)


def vertical_align(left, right):
    # 두 영상의 SIFT 대응점에서 세로 위치 차이 dy를 구하고, 오른쪽 영상을 그만큼 위아래로 이동
    # 카메라가 살짝 기울어져 dy가 위치마다 조금씩 다르므로 dy = a·x + b·y + c 로 근사
    # SGBM은 '대응점이 같은 행에 있다'(에피폴라선이 수평)는 가정으로 가로로만 찾기 때문에, 세로가 어긋나면 매칭이 다 틀림
    # 카메라 내부 파라미터를 모르니 stereoRectify 대신, 실제로 생긴 어긋남만 직접 맞추는 간단한 방법을 씀
    sift = cv2.SIFT_create()
    gl, gr = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(gl, None)
    k2, d2 = sift.detectAndCompute(gr, None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.7 * n.distance]   # 과제 5의 ratio test
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    # 장면이 평면이 아니라 호모그래피가 아니라 기초 행렬(에피폴라 기하)로 RANSAC → 잘못된 대응점 제거
    _, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0)
    inl = mask.ravel() == 1
    p1, p2 = p1[inl], p2[inl]
    A = np.column_stack([p2, np.ones(len(p2))])
    a, b, c = np.linalg.lstsq(A, p1[:, 1] - p2[:, 1], rcond=None)[0]   # 최소제곱으로 a, b, c
    M = np.float32([[1, 0, 0], [a, 1 + b, c]])               # y' = y + (a·x + b·y + c)  (x는 그대로 → 시차는 건드리지 않음)
    aligned = cv2.warpAffine(right, M, (right.shape[1], right.shape[0]))
    dy = p1[:, 1] - (p2 @ M[1, :2] + c)                      # 보정 후 남은 세로 어긋남
    return aligned, (a, b, c), np.abs(dy).mean()


def compute_disparity(left, right):
    # SGM: 블록 매칭 비용 C에 '이웃 화소와 시차가 비슷해야 한다'는 벌점을 더한 에너지를 최소화
    #   E(D) = Σ C(p, Dp) + Σ P1·[|Dp − Dq| = 1] + Σ P2·[|Dp − Dq| > 1]
    #   P1: 경사진 면(시차가 조금씩 변함)은 약하게, P2: 물체 경계처럼 크게 튀는 건 강하게 벌점 (P2 > P1이어야 함)
    #   영상 전체 최적화는 너무 어려워서 여러 방향의 1차원 경로로 비용을 누적해 근사 (3WAY는 그중 빠른 버전)
    gl, gr = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=NUM_DISP, blockSize=BLOCK,
        P1=8 * BLOCK ** 2, P2=32 * BLOCK ** 2,          # 이웃 화소와 시차가 다를 때의 벌점 (평활화). 블록 면적에 비례하게 (OpenCV 예제 값)
        uniquenessRatio=10,                             # 최소 비용이 2등보다 10% 이상 작아야 채택 → 무늬 없는 곳의 애매한 매칭 제거
        speckleWindowSize=100, speckleRange=2,          # 주변과 시차가 다른 100화소 이하 얼룩 제거
        disp12MaxDiff=1,                                # 왼→오, 오→왼 시차가 1px 이내로 일치할 때만 (가려진 영역 걸러냄)
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0    # SGBM 결과는 16배 된 정수 (1/16 화소 정밀도)
    disp[disp <= 0] = np.nan                                  # 대응점을 못 찾은 곳 (0으로 두면 z = ∞가 되니 nan으로)
    return disp


def depth_at(depth, x, y, r=6):
    # 지정 지점 주변 (2r+1)x(2r+1) 영역의 깊이 중앙값
    # 한 화소만 보면 매칭 실패·얼룩에 크게 흔들려서, 평균 대신 튀는 값에 강한 중앙값을 사용
    win = depth[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
    return np.nanmedian(win) if np.isfinite(win).any() else np.nan


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    left, right = load(LEFT_PATH), load(RIGHT_PATH)
    h, w = left.shape[:2]
    f = focal_px(w, h)
    right, (a, b, c), res = vertical_align(left, right)
    print(f"영상 {w}x{h}, f = {f:.0f} px, b = {BASELINE * 100:.1f} cm")
    print(f"세로 보정 dy = {a:.4f}x + {b:.4f}y + {c:.1f}  (보정 후 평균 어긋남 {res:.2f} px)")

    disp = compute_disparity(left, right)
    disp[:, :NUM_DISP] = np.nan                  # 왼쪽 가장자리는 오른쪽 영상에 안 보이는 영역 (탐색 범위만큼은 비교할 화소가 없음)
    depth = BASELINE * f / disp                  # z = b·f / p  (m)
    valid = np.isfinite(depth)
    print(f"시차를 구한 화소 비율 {valid.mean() * 100:.1f}%")

    print(f"\n{'지점':<27}{'시차(px)':>9}{'깊이 z(m)':>10}{'직선 거리(m)':>13}{'실제(m)':>9}{'오차':>8}")
    results = []
    for name, (x, y), real in POINTS:
        z = depth_at(depth, x, y)
        p = BASELINE * f / z if np.isfinite(z) else np.nan
        # z는 광축 방향 깊이라 줄자로 잰 '렌즈~물체 직선 거리'와 다름 → 3D 좌표로 바꿔서 길이를 구함
        # X = (x − cx)·z/f, Y = (y − cy)·z/f 이므로
        # 직선 거리 = z · √(1 + ((x − cx)/f)² + ((y − cy)/f)²)   (cx, cy: 영상 중심)
        dist = z * np.sqrt(1 + ((x - w / 2) / f) ** 2 + ((y - h / 2) / f) ** 2)
        if real is None:
            print(f"{name:<27}{p:>9.1f}{z:>10.2f}{dist:>13.2f}{'-':>9}{'-':>8}")
        else:
            err = (dist - real) / real * 100
            print(f"{name:<27}{p:>9.1f}{z:>10.2f}{dist:>13.2f}{real:>9.2f}{err:>7.1f}%")
        results.append((name, x, y, dist, real))

    # 모든 지점이 비슷한 비율로 작게 나오면 b·f 값 자체의 오차 (f는 35mm 환산 값에서 추정한 값)
    # → 한 지점의 실측값으로 배율 k = 실측 / 계산 을 구하고, 나머지 지점에 적용해 확인
    # 오차가 무작위(매칭 실패)인지 계통적(b·f)인지 구분하려는 것. 보정 후 나머지가 맞으면 매칭 자체는 정확했다는 뜻
    k = next(real / dist for name, x, y, dist, real in results if name == CALIB)
    print(f"\n[보정] {CALIB} 기준 배율 k = {k:.3f}  (b·f가 {abs(k - 1) * 100:.1f}% {'작게' if k > 1 else '크게'} 추정됨)")
    for name, x, y, dist, real in results:
        if name != CALIB:
            print(f"  {name:<27}보정 후 {dist * k:.2f} m  실제 {real:.2f} m  오차 {(dist * k - real) / real * 100:.1f}%")

    # 그림 1: 왼쪽 영상 / 시차 맵 / 깊이 맵
    rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.8))
    axes[0].imshow(rgb)
    axes[0].set_title("left image")
    im1 = axes[1].imshow(disp, cmap="jet")
    axes[1].set_title("disparity (px)  - white: no match")      # nan은 색이 안 칠해져 흰색으로 보임
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    # 깊이는 시차의 역수라 범위가 매우 넓어서, 장면이 있는 0.5~2.5 m로 색 범위를 고정
    im2 = axes[2].imshow(depth, cmap="jet_r", vmin=0.5, vmax=2.5)
    axes[2].set_title("depth z = bf/p (m)  - near: red, far: blue")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    for name, x, y, z, real in results:
        for ax in axes[[0, 2]]:
            ax.plot(x, y, "w+", ms=12, mew=2)
        label = f"{name}\n{z:.2f} m" + (f" (real {real:.2f})" if real is not None else "")
        axes[0].text(x + 8, y - 8, label,
                     color="yellow", fontsize=8, bbox=dict(fc="black", alpha=0.5, lw=0))
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "1_disparity_depth.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)

    # 그림 2: 깊이가 틀리는 영역 표시
    #   무늬 없는 면: 어디와 비교해도 비용이 비슷 → 대응점이 하나로 안 정해짐
    #   가로로 긴 경계: 가로로만 탐색하는데 좌우로 밀어도 똑같아 보임 → 엉뚱한 시차
    #   가려짐: 한쪽 카메라에만 보이는 영역 → 애초에 대응점이 없음
    colors = ["yellow", "magenta", "lime"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    axes[0].imshow(rgb)
    axes[1].imshow(depth, cmap="jet_r", vmin=0.5, vmax=2.5)
    for (name, (x, y, bw, bh)), c in zip(BAD_REGIONS, colors):
        for ax in axes:
            ax.add_patch(plt.Rectangle((x, y), bw, bh, fill=False, ec=c, lw=2))
        axes[0].plot([], [], "s", mfc="none", mec=c, mew=2, label=name)
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.85)
    axes[0].set_title("left image")
    axes[1].set_title("depth (m) - raw")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "2_error_regions.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
