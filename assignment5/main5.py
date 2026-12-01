"""
과제 5 - SIFT 특징점 매칭, Ratio Test, RANSAC
  - 특징점 검출/기술자: SIFT (cv2.SIFT_create, 교안에 나온 OpenCV 함수)
  - 매칭 + Ratio Test: 직접 구현 (가장 가까운 기술자 거리 d1, 두 번째 d2 → d1 < r · d2 이면 채택)
  - RANSAC + 호모그래피(DLT): 교안 알고리즘대로 직접 구현
결과 그림은 OUT_DIR에 저장, 수치는 터미널에 출력

전체 흐름에서 각 단계가 거르는 오류가 다르다고 이해했다.
  Ratio Test : '헷갈리는' 매칭을 버림 (1등과 2등 후보가 비슷하면 반복 무늬일 가능성이 큼)
  RANSAC     : 그래도 남은 '확신에 찬 오답'을 기하 조건(모두가 같은 H를 따라야 함)으로 버림
바닥에 놓은 액자(평면)를 찍었기 때문에 두 영상의 대응점이 호모그래피 하나로 연결된다는 가정이 성립함.

※ 촬영한 입력 사진(input/ref.jpeg, rot.jpeg, view_dark.jpeg)은 저장소에 포함하지 않았음
"""
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REF_PATH = os.path.join(HERE, "input", "ref.jpeg")                 # 기준 영상 (정면, 밝은 조명)
TARGETS = [                                      # (이름, 경로)
    ("rotation", os.path.join(HERE, "input", "rot.jpeg")),          # 같은 높이에서 약 40° 회전
    ("viewpoint + lighting", os.path.join(HERE, "input", "view_dark.jpeg")),   # 비스듬한 시점 + 어두운 조명
]
OUT_DIR = os.path.join(HERE, "output_hw5")
MAX_SIDE = 800                                   # 긴 변을 800화소로 줄여서 사용 (폰 원본은 특징점이 너무 많고 매칭 행렬이 커짐)
RATIOS = [0.6, 0.75, 0.9]                        # Lowe 논문은 0.8 근처를 권장 → 그 앞뒤를 비교
RANSAC_RATIO = 0.75                              # RANSAC 전/후 비교에 쓸 ratio
TAU = 5.0                                        # RANSAC inlier 기준 재투영 오차 (화소). 너무 작으면 맞는 매칭도 버리고, 너무 크면 틀린 매칭도 통과
FRAME = [[142, 210], [447, 208], [455, 642], [142, 645]]   # 기준 영상(긴 변 800)에서 액자 네 모서리 (x, y)


# ------------------------------------------------------------
# 입출력
# ------------------------------------------------------------
def load(path):
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    s = MAX_SIDE / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rgb = bgr[:, :, ::-1].copy()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)          # SIFT는 밝기 기울기만 쓰므로 흑백으로
    return rgb, gray


# ------------------------------------------------------------
# 1. SIFT 검출 + 기술자
#    DoG 스케일 공간의 극값 → 스케일 불변
#    기울기 방향 히스토그램의 최빈 방향(주방향)을 기준으로 기술자를 돌려서 만듦 → 회전 불변
#    기술자 = 16×16 주변을 4×4 칸으로 나눠 칸마다 8방향 히스토그램 → 128차원, 정규화로 밝기 변화에도 어느 정도 강함
#    단, 원근 변형(사다리꼴로 찌그러짐)은 보정하지 못함 → 시점 변화 영상에서 매칭이 줄어드는 이유
# ------------------------------------------------------------
def sift_features(gray):
    kps, desc = cv2.SIFT_create().detectAndCompute(gray, None)
    pts = np.array([k.pt for k in kps], dtype=np.float64)
    return kps, pts, desc.astype(np.float64)


# ------------------------------------------------------------
# 2. 매칭 + Ratio Test (교안: 최근접 거리 d1, 두 번째 최근접 d2 → d1/d2 < r 이면 채택)
#    d1 자체에 임계값을 두면 영상마다 적당한 값이 달라지는데, d1/d2는 '상대적으로 확실한가'라서 영상에 덜 민감함
# ------------------------------------------------------------
def nearest_two(desc1, desc2):
    # 기준 영상의 각 기술자에 대해, 대상 영상에서 유클리드 거리가 가장 가까운 두 기술자를 찾음
    # ‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b 로 전개하면 이중 for문 없이 행렬곱 한 번으로 모든 쌍의 거리를 구할 수 있음
    d2 = (desc1 ** 2).sum(1)[:, None] + (desc2 ** 2).sum(1)[None, :] - 2 * desc1 @ desc2.T
    dist = np.sqrt(np.maximum(d2, 0))            # 부동소수점 오차로 아주 작은 음수가 나올 수 있어서 0으로 자름
    idx = np.argsort(dist, axis=1)[:, :2]
    rows = np.arange(len(desc1))
    return idx[:, 0], dist[rows, idx[:, 0]], dist[rows, idx[:, 1]]


def ratio_test(nn, d1, d2, r):
    # r을 키우면 매칭 수는 늘지만 오답 비율이 같이 늘어남 → 뒤의 RANSAC이 훨씬 오래 걸림
    keep = d1 < r * d2
    return np.column_stack([np.nonzero(keep)[0], nn[keep]])     # (기준 인덱스, 대상 인덱스)


# ------------------------------------------------------------
# 3. RANSAC + 호모그래피
# ------------------------------------------------------------
def normalize(pts):
    # 수치 안정성을 위해 평균 0, 평균 거리 √2가 되도록 정규화 (Hartley)
    # 화소 좌표(수백)를 그대로 넣으면 A 행렬에 x·u(수십만)와 1이 섞여 SVD 결과가 불안정해짐
    c = pts.mean(0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(pts - c, axis=1))
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (np.column_stack([pts, np.ones(len(pts))]) @ T.T)[:, :2], T


def dlt(src, dst):
    # DLT: (x′, y′, 1)ᵀ ~ H (x, y, 1)ᵀ 에서 대응점 한 쌍당 식 2개 → A h = 0 을 SVD로 풂
    # '~'는 상수배까지 같다는 뜻 → 외적이 0인 조건으로 바꾸면 h에 대한 선형식이 됨
    # H는 9개 값이지만 상수배 자유도를 빼면 8자유도 → 최소 4쌍 필요
    s, Ts = normalize(src)
    d, Td = normalize(dst)
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    # ‖h‖ = 1 조건에서 ‖Ah‖를 최소로 하는 h = 가장 작은 특이값의 오른쪽 특이벡터 (4쌍보다 많으면 최소제곱 해)
    _, _, Vt = np.linalg.svd(np.array(A))
    H = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts                # 정규화 좌표계에서 구한 H를 원래 화소 좌표계로 되돌림
    return H / H[2, 2]


def project(H, pts):
    # 동차 좌표로 곱한 뒤 마지막 성분으로 나눠 다시 2D로 (원근 나눗셈)
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def ransac(src, dst, tau=TAU, p=0.99, max_iter=5000, seed=0):
    # ① 무작위로 4쌍 선택 ② H 추정 ③ 재투영 오차 ‖x′ − Hx‖ < τ 인 쌍을 inlier로 셈
    # ④ 반복하며 inlier가 가장 많은 모델을 고르고, 마지막에 inlier 전체로 다시 추정
    # 반복 횟수 N = log(1 − p) / log(1 − w^4) 를 지금까지의 최대 inlier 비율 w로 계속 갱신
    #   w^4 = 4쌍이 전부 inlier일 확률 → N번 중 한 번이라도 깨끗한 표본을 뽑을 확률이 p 이상이 되도록
    #   w가 0.9 → 0.4 → 0.2로 줄면 필요한 N이 몇 번 → 수백 → 수천 번으로 급격히 늘어남
    # 최소제곱을 바로 쓰면 오답 몇 개가 H 전체를 끌고 가는데, RANSAC은 다수결이라 오답 비율이 커도 버팀
    rng = np.random.default_rng(seed)
    n = len(src)
    best = np.zeros(n, dtype=bool)
    N, it = max_iter, 0
    while it < N:
        sample = rng.choice(n, 4, replace=False)
        it += 1
        if len(np.unique(src[sample], axis=0)) < 4 or len(np.unique(dst[sample], axis=0)) < 4:
            continue                                        # 같은 점이 겹친 표본은 건너뜀 (식이 부족해 H가 안 정해짐)
        with np.errstate(divide="ignore", invalid="ignore"):
            H = dlt(src[sample], dst[sample])
            err = np.linalg.norm(project(H, src) - dst, axis=1)
        err = np.nan_to_num(err, nan=np.inf)              # 세 점이 일직선인 표본 등으로 H가 망가진 경우 전부 outlier 처리
        inliers = err < tau
        if inliers.sum() > best.sum():
            best = inliers
            w = best.mean()
            N = min(max_iter, int(np.ceil(np.log(1 - p) / np.log(1 - w ** 4 + 1e-12))))
    # 표본 4쌍으로 만든 H는 잡음에 취약해서, 마지막에 inlier 전부로 최소제곱 재추정
    H = dlt(src[best], dst[best]) if best.sum() >= 4 else None
    return H, best, it


# ------------------------------------------------------------
# 그림
# ------------------------------------------------------------
def side_by_side(img1, img2):
    h = max(img1.shape[0], img2.shape[0])
    pad = lambda im: np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)), constant_values=255)
    return np.hstack([pad(img1), pad(img2)]), img1.shape[1]      # 오른쪽 영상의 x 좌표는 왼쪽 폭만큼 밀어서 그림


def draw_matches(ax, img1, img2, pts1, pts2, pairs, colors, title):
    canvas, off = side_by_side(img1, img2)
    ax.imshow(canvas)
    for (i, j), c in zip(pairs, colors):
        ax.plot([pts1[i, 0], pts2[j, 0] + off], [pts1[i, 1], pts2[j, 1]], "-", color=c, lw=0.7)
        ax.plot([pts1[i, 0], pts2[j, 0] + off], [pts1[i, 1], pts2[j, 1]], ".", color=c, ms=3)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def save_keypoints(ref, targets, path):
    fig, axes = plt.subplots(1, 1 + len(targets), figsize=(5 * (1 + len(targets)), 5))
    for ax, (name, rgb, kps) in zip(axes, [("reference", *ref)] + targets):
        # RICH_KEYPOINTS: 원 크기 = 스케일, 원 안의 선 = 주방향 → 스케일·회전 불변이 어떻게 생기는지 보임
        vis = cv2.drawKeypoints(rgb, kps, None, color=(255, 0, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        ax.imshow(vis)
        ax.set_title(f"{name}: {len(kps)} keypoints", fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    ref_rgb, ref_gray = load(REF_PATH)
    ref_kps, ref_pts, ref_desc = sift_features(ref_gray)
    print(f"[기준] 특징점 {len(ref_kps)}개")

    kp_list = []
    for t, (name, path) in enumerate(TARGETS, 1):
        rgb, gray = load(path)
        kps, pts, desc = sift_features(gray)
        kp_list.append((name, rgb, kps))
        nn, d1, d2 = nearest_two(ref_desc, desc)            # 거리 계산은 한 번만 하고 r만 바꿔 가며 비교
        print(f"\n[{name}] 특징점 {len(kps)}개")
        print(f"  {'ratio':>5} {'매칭 수':>7} {'RANSAC inlier':>14} {'inlier 비율':>11} {'반복':>6}")

        # (1) Ratio threshold 비교 + 각 결과에 RANSAC 적용
        # RANSAC inlier 비율을 '그 ratio에서 매칭이 얼마나 정확했나'의 척도로 사용 (정답 대응점이 없으니까)
        fig, axes = plt.subplots(len(RATIOS), 1, figsize=(12, 5.2 * len(RATIOS)))
        for ax, r in zip(axes, RATIOS):
            pairs = ratio_test(nn, d1, d2, r)
            if len(pairs) >= 4:
                H, inl, it = ransac(ref_pts[pairs[:, 0]], pts[pairs[:, 1]])
            else:
                H, inl, it = None, np.zeros(len(pairs), bool), 0
            print(f"  {r:>5} {len(pairs):>7} {inl.sum():>14} {inl.mean() * 100 if len(pairs) else 0:>10.1f}% {it:>6}")
            draw_matches(ax, ref_rgb, rgb, ref_pts, pts, pairs, ["yellow"] * len(pairs),
                         f"ratio = {r}:  {len(pairs)} matches")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"{t}_1_ratio_{name.replace(' ', '')}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)

        # (2) RANSAC 적용 전 / 후
        pairs = ratio_test(nn, d1, d2, RANSAC_RATIO)
        H, inl, it = ransac(ref_pts[pairs[:, 0]], pts[pairs[:, 1]])
        fig, axes = plt.subplots(2, 1, figsize=(12, 10.4))
        draw_matches(axes[0], ref_rgb, rgb, ref_pts, pts, pairs,
                     ["lime" if v else "red" for v in inl],
                     f"before RANSAC (ratio {RANSAC_RATIO}): {len(pairs)} matches  "
                     f"(green: inlier {inl.sum()}, red: outlier {(~inl).sum()})")
        draw_matches(axes[1], ref_rgb, rgb, ref_pts, pts, pairs[inl], ["lime"] * inl.sum(),
                     f"after RANSAC: {inl.sum()} inliers  (cyan: frame of reference projected by H)")
        if H is not None:
            # 기준 영상의 액자 테두리를 H로 옮겨 그려서, 추정한 호모그래피가 맞는지 눈으로 확인
            # (inlier 수가 많아도 H가 틀릴 수 있어서, 매칭에 쓰지 않은 점(액자 모서리)으로 따로 검증)
            frame = np.array(FRAME + FRAME[:1], dtype=float)
            axes[1].plot(frame[:, 0], frame[:, 1], "-", color="cyan", lw=1.5)
            corners = project(H, frame)
            axes[1].plot(corners[:, 0] + ref_rgb.shape[1], corners[:, 1], "-", color="cyan", lw=1.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"{t}_2_ransac_{name.replace(' ', '')}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)

    save_keypoints((ref_rgb, ref_kps), kp_list, os.path.join(OUT_DIR, "0_keypoints.png"))
