import cv2
import numpy as np
import time
from collections import deque
import os

FRAME_WIDTH = 640
SMOOTHING_WINDOW = 4

DEFAULTS = {
    "Y_min": 0,
    "Y_max": 255,
    "Cr_min": 133,
    "Cr_max": 173,
    "Cb_min": 77,
    "Cb_max": 127,
    "MIN_CONTOUR_AREA": 3000,
    "MAX_AREA_RATIO": 18,
    "MIN_DEFECTS": 1,
    "MIN_FINGERTIPS": 2,
    "DEFECT_DEPTH_RATIO": 20,
    "FRAMES_TO_ACCEPT": 3,
    "HAND_SCORE_THRESH": 55,
    "GEOM_WEIGHT": 60,
    "FACE_PAD_X": 20,
    "FACE_PAD_Y": 15,
    "NECK_TOP": 25,
    "NECK_BOTTOM": 60,
    "NECK_WIDTH_FACTOR": 100,
    "ROI_TOP_PCT": 100,
}


def setup_controls():
    cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Y_min", "Calibration", DEFAULTS["Y_min"], 255, lambda v: None)
    cv2.createTrackbar("Y_max", "Calibration", DEFAULTS["Y_max"], 255, lambda v: None)
    cv2.createTrackbar("Cr_min", "Calibration", DEFAULTS["Cr_min"], 255, lambda v: None)
    cv2.createTrackbar("Cr_max", "Calibration", DEFAULTS["Cr_max"], 255, lambda v: None)
    cv2.createTrackbar("Cb_min", "Calibration", DEFAULTS["Cb_min"], 255, lambda v: None)
    cv2.createTrackbar("Cb_max", "Calibration", DEFAULTS["Cb_max"], 255, lambda v: None)
    cv2.createTrackbar("MIN_CONTOUR_AREA", "Calibration", DEFAULTS["MIN_CONTOUR_AREA"], 40000, lambda v: None)
    cv2.createTrackbar("MAX_AREA_RATIO", "Calibration", DEFAULTS["MAX_AREA_RATIO"], 80, lambda v: None)
    cv2.createTrackbar("MIN_DEFECTS", "Calibration", DEFAULTS["MIN_DEFECTS"], 10, lambda v: None)
    cv2.createTrackbar("MIN_FINGERTIPS", "Calibration", DEFAULTS["MIN_FINGERTIPS"], 5, lambda v: None)
    cv2.createTrackbar("DEFECT_DEPTH_RATIO", "Calibration", DEFAULTS["DEFECT_DEPTH_RATIO"], 200, lambda v: None)
    cv2.createTrackbar("FRAMES_TO_ACCEPT", "Calibration", DEFAULTS["FRAMES_TO_ACCEPT"], 10, lambda v: None)
    cv2.createTrackbar("HAND_SCORE_THRESH", "Calibration", DEFAULTS["HAND_SCORE_THRESH"], 100, lambda v: None)
    cv2.createTrackbar("GEOM_WEIGHT", "Calibration", DEFAULTS["GEOM_WEIGHT"], 100, lambda v: None)
    cv2.createTrackbar("FACE_PAD_X", "Calibration", DEFAULTS["FACE_PAD_X"], 200, lambda v: None)
    cv2.createTrackbar("FACE_PAD_Y", "Calibration", DEFAULTS["FACE_PAD_Y"], 200, lambda v: None)
    cv2.createTrackbar("NECK_TOP", "Calibration", DEFAULTS["NECK_TOP"], 400, lambda v: None)
    cv2.createTrackbar("NECK_BOTTOM", "Calibration", DEFAULTS["NECK_BOTTOM"], 800, lambda v: None)
    cv2.createTrackbar("NECK_WIDTH_FACTOR", "Calibration", DEFAULTS["NECK_WIDTH_FACTOR"], 400, lambda v: None)
    cv2.createTrackbar("ROI_TOP_PCT", "Calibration", DEFAULTS["ROI_TOP_PCT"], 100, lambda v: None)


def get_control(name):
    return cv2.getTrackbarPos(name, "Calibration")


def resize_keep_aspect(img, width=None):
    if width is None:
        return img
    h, w = img.shape[:2]
    scale = width / float(w)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def count_defects(contour, diag_len, depth_ratio):
    try:
        contour = np.asarray(contour, dtype=np.int32)
        if contour.ndim == 2:
            contour = contour.reshape(-1, 1, 2)

        perim = cv2.arcLength(contour, True)
        eps = max(2.0, 0.01 * perim)
        approx = cv2.approxPolyDP(contour, eps, True)
        if approx is None or len(approx) < 4:
            return 0

        hull_idx = cv2.convexHull(approx, returnPoints=False)
        if hull_idx is None or len(hull_idx) < 3:
            return 0

        defects = cv2.convexityDefects(approx, hull_idx)
        if defects is None:
            return 0

        min_depth = diag_len * depth_ratio
        cnt = 0
        for i in range(defects.shape[0]):
            _, _, _, d = defects[i, 0]
            depth = d / 256.0
            if depth > min_depth:
                cnt += 1
        return cnt
    except Exception:
        return 0


def solidity(contour):
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull) if hull is not None else 1.0
    return float(area) / float(hull_area + 1e-9)


def find_tips(mask, center, min_gap=25):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return []

    _, peaks = cv2.threshold(dist, 0.55 * dist.max(), 255, cv2.THRESH_BINARY)
    peaks = np.uint8(peaks)

    cnts, _ = cv2.findContours(peaks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = []
    for c in cnts:
        m = cv2.moments(c)
        if m["m00"] != 0:
            x = int(m["m10"] / m["m00"])
            y = int(m["m01"] / m["m00"])
            if center is not None and y < center[1] - 5:
                pts.append((x, y))

    out = []
    for p in pts:
        if not any(np.linalg.norm(np.array(p) - np.array(q)) < min_gap for q in out):
            out.append(p)
    return out


def distance_to_box(pt, box_pts):
    px, py = pt
    best = float("inf")
    p = np.array([px, py], dtype=np.float32)
    for i in range(4):
        a = np.array(box_pts[i], dtype=np.float32)
        b = np.array(box_pts[(i + 1) % 4], dtype=np.float32)
        ab = b - a
        ab2 = ab.dot(ab)
        if ab2 == 0:
            d = np.linalg.norm(p - a)
        else:
            t = np.clip((p - a).dot(ab) / ab2, 0.0, 1.0)
            proj = a + t * ab
            d = np.linalg.norm(p - proj)
        if d < best:
            best = d
    return best


def biggest_contour(mask, min_area):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None
    return c


haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(haar_path)
if face_cascade.empty():
    raise SystemExit("Face cascade not found")


def score_shape(contour, center, tips, defect_count):
    n_tips = len(tips)
    s_tips = min(n_tips / 5.0, 1.0)
    s_def = min(defect_count / 3.0, 1.0)

    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = max(cv2.contourArea(hull), 1.0)
    sol = area / hull_area
    s_sol = 1.0 - np.clip((sol - 0.4) / 0.6, 0.0, 1.0)

    s_spread = 0.0
    if len(tips) >= 2:
        pts = np.array(tips, dtype=np.float32)
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        dmax = np.max(dmat)
        _, _, w_box, _ = cv2.boundingRect(contour)
        denom = max(w_box, 1)
        spread = dmax / denom
        s_spread = np.clip(spread / 0.9, 0.0, 1.0)

    perim = cv2.arcLength(contour, True)
    compact = (perim * perim) / (4.0 * np.pi * (area + 1e-9))
    s_comp = 1.0 - np.clip((compact - 1.0) / 4.0, 0.0, 1.0)

    score = (
        0.35 * s_tips
        + 0.25 * s_def
        + 0.20 * s_sol
        + 0.15 * s_spread
        + 0.05 * s_comp
    )
    return float(score)


def score_layout(center, tips, contour):
    if center is None or len(tips) == 0:
        return 0.0

    pts = np.array(tips, dtype=np.float32)
    cx, cy = center
    vecs = pts - np.array([cx, cy], dtype=np.float32)
    ang = np.arctan2(vecs[:, 1], vecs[:, 0])
    ang = (ang + 2 * np.pi) % (2 * np.pi)

    order = np.argsort(ang)
    pts = pts[order]
    ang = ang[order]
    n = len(pts)
    if n < 2:
        return 0.0

    span = np.max(ang) - np.min(ang)
    span = min(span, 2 * np.pi - span)
    span_n = np.clip((span - 0.4) / (3.5 - 0.4), 0.0, 1.0)

    above = np.sum(pts[:, 1] < cy - 3)
    above_frac = above / float(n)

    _, _, w_box, _ = cv2.boundingRect(contour)
    denom = max(w_box, 1)

    if n >= 2:
        dists = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        if len(dists) > 1:
            dists = dists[:-1]
        avg_adj = np.mean(dists) / denom if len(dists) > 0 else 0.0
        adj_s = np.clip((avg_adj - 0.08) / (0.6 - 0.08), 0.0, 1.0)
    else:
        adj_s = 0.0

    if n >= 2:
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        dmax = np.max(dmat)
        spread = dmax / denom
        spread_s = np.clip(spread / 0.9, 0.0, 1.0)
    else:
        spread_s = 0.0

    score = 0.45 * span_n + 0.30 * above_frac + 0.15 * adj_s + 0.10 * spread_s
    return float(np.clip(score, 0.0, 1.0))


def main():
    setup_controls()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    ok, frame = cap.read()
    if not ok:
        print("Camera read failed")
        return

    frame = resize_keep_aspect(frame, FRAME_WIDTH)
    h_full, w_full = frame.shape[:2]

    prev_time = time.time()
    fps = 0.0
    fingertip_hist = deque(maxlen=SMOOTHING_WINDOW)
    valid_frame_count = 0
    detection_on = True

    while True:
        min_area = max(100, get_control("MIN_CONTOUR_AREA"))
        max_area_ratio = max(1, get_control("MAX_AREA_RATIO")) / 100.0
        min_def = max(0, get_control("MIN_DEFECTS"))
        min_tips = max(0, get_control("MIN_FINGERTIPS"))
        depth_ratio = max(1, get_control("DEFECT_DEPTH_RATIO")) / 1000.0
        frames_to_lock = max(1, get_control("FRAMES_TO_ACCEPT"))
        hand_thresh = max(0, get_control("HAND_SCORE_THRESH")) / 100.0
        geom_w = max(0, get_control("GEOM_WEIGHT")) / 100.0

        face_pad_x = max(0, get_control("FACE_PAD_X"))
        face_pad_y = max(0, get_control("FACE_PAD_Y"))
        neck_top = max(0, get_control("NECK_TOP"))
        neck_bottom = max(0, get_control("NECK_BOTTOM"))
        neck_w_factor = max(1, get_control("NECK_WIDTH_FACTOR")) / 100.0

        roi_top_pct = max(1, get_control("ROI_TOP_PCT")) / 100.0

        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_keep_aspect(frame, FRAME_WIDTH)
        h_full, w_full = frame.shape[:2]

        roi_h = int(h_full * roi_top_pct)
        roi = frame[0:roi_h, 0:w_full].copy()
        vis = frame.copy()

        # small box near top-right
        box_center = (int(w_full * 0.82), int(roi_h * 0.12))
        box_size = (int(w_full * 0.15), int(roi_h * 0.10))
        box_angle = -8
        box = (box_center, box_size, box_angle)
        box_pts = cv2.boxPoints(box).astype(int)
        box_diag = np.linalg.norm(np.array(box_size, dtype=np.float32))

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))

        y_min = get_control("Y_min")
        y_max = get_control("Y_max")
        cr_min = get_control("Cr_min")
        cr_max = get_control("Cr_max")
        cb_min = get_control("Cb_min")
        cb_max = get_control("Cb_max")

        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        lower = np.array((y_min, cr_min, cb_min), dtype=np.uint8)
        upper = np.array((y_max, cr_max, cb_max), dtype=np.uint8)
        skin = cv2.inRange(ycrcb, lower, upper)

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k, iterations=1)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k, iterations=2)
        skin = cv2.GaussianBlur(skin, (5, 5), 0)
        _, skin = cv2.threshold(skin, 127, 255, cv2.THRESH_BINARY)

        exclude = np.zeros_like(skin)
        cutoff_y = None
        cutoff_y_clamped = None

        for (fx, fy, fw, fh) in faces:
            px = int(fw * (face_pad_x / 100.0))
            py = int(fh * (face_pad_y / 100.0))

            x0 = max(0, fx - px)
            y0 = max(0, fy - py)
            x1 = min(w_full, fx + fw + px)
            y1 = min(roi_h, fy + fh + py)

            cv2.rectangle(exclude, (x0, y0), (x1, y1), 255, -1)

            ny0 = min(roi_h, fy + fh + int(fh * (neck_top / 100.0)))
            ny1 = min(roi_h, fy + fh + int(fh * (neck_bottom / 100.0)))
            nx0 = int(max(0, fx - px * neck_w_factor))
            nx1 = int(min(w_full, fx + fw + px * neck_w_factor))
            cv2.rectangle(exclude, (nx0, ny0), (nx1, ny1), 255, -1)

            # hide face for privacy
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 0), -1)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 0), 2)

            bottom = y1
            if cutoff_y is None or bottom < cutoff_y:
                cutoff_y = bottom

        skin[exclude == 255] = 0

        if cutoff_y is not None:
            cutoff_y_clamped = max(0, min(roi_h, cutoff_y))
            skin[cutoff_y_clamped:roi_h, :] = 0
            cv2.line(vis, (0, cutoff_y_clamped), (w_full - 1, cutoff_y_clamped), (0, 255, 255), 1)

        hand_mask = skin.copy()
        c = biggest_contour(hand_mask, min_area)

        if cutoff_y_clamped is not None and c is not None:
            x_tmp, y_tmp, wb_tmp, hb_tmp = cv2.boundingRect(c)
            if y_tmp + hb_tmp > cutoff_y_clamped:
                c = None

        valid_hand = False
        tips = []
        center = None
        shape_score = 0.0
        geom_score = 0.0

        if c is not None:
            area = cv2.contourArea(c)
            if area >= min_area and area <= max_area_ratio * (roi_h * w_full):
                x, y, w_box, h_box = cv2.boundingRect(c)
                rect_area = max(w_box * h_box, 1)
                ext = area / float(rect_area)
                sol = solidity(c)
                diag = np.linalg.norm(np.array([w_box, h_box], dtype=np.float32))
                defect_count = count_defects(c, diag, depth_ratio)

                m = cv2.moments(c)
                if m["m00"] != 0:
                    cx = int(m["m10"] / m["m00"])
                    cy = int(m["m01"] / m["m00"])
                    center = (cx, cy)

                hull_pts = []
                hull = cv2.convexHull(c, returnPoints=True)
                if hull is not None and center is not None:
                    for p in hull.reshape(-1, 2):
                        if p[1] < center[1]:
                            hull_pts.append(tuple(p))

                cmask = np.zeros_like(skin)
                cv2.drawContours(cmask, [c], -1, 255, -1)
                peak_pts = find_tips(cmask, center)

                merged = hull_pts + peak_pts
                tips_filtered = []
                for p in merged:
                    if not any(np.linalg.norm(np.array(p) - np.array(q)) < 28 for q in tips_filtered):
                        tips_filtered.append(p)
                tips = tips_filtered

                cond_def = defect_count >= min_def
                cond_tips = len(tips) >= min_tips
                cond_ext = ext > 0.12
                cond_sol = 0.20 < sol < 0.95

                shape_score = score_shape(c, center, tips, defect_count)
                geom_score = score_layout(center, tips, c)
                final_score = geom_w * geom_score + (1.0 - geom_w) * shape_score

                if (
                    (cond_tips and cond_ext)
                    or (cond_def and cond_ext)
                    or (cond_ext and final_score >= hand_thresh)
                ):
                    valid_hand = True

        if valid_hand:
            valid_frame_count += 1
        else:
            valid_frame_count = 0

        locked = valid_frame_count >= frames_to_lock

        fingertip_hist.append(tips)
        show_tips = []
        for lst in list(fingertip_hist)[::-1]:
            if lst:
                show_tips = lst
                break

        min_dist = None
        if detection_on and locked and len(show_tips) > 0:
            min_dist = min(distance_to_box(p, box_pts) for p in show_tips)

        if min_dist is None:
            state = "SAFE"
        else:
            norm_d = min_dist / box_diag
            if min_dist <= 12 or norm_d <= 0.10:
                state = "DANGER"
            elif norm_d <= 0.25:
                state = "WARNING"
            else:
                state = "SAFE"

        if min_dist is None:
            norm_d = 0.0

        box_color = (0, 200, 0)
        if state == "WARNING":
            box_color = (0, 165, 255)
        elif state == "DANGER":
            box_color = (0, 0, 255)

        cv2.polylines(vis, [box_pts], True, box_color, 3)

        if locked and detection_on and c is not None:
            cv2.drawContours(vis, [c], -1, (200, 200, 200), 1)
            if center is not None:
                cv2.circle(vis, center, 6, (255, 0, 0), -1)
            try:
                r = cv2.minAreaRect(c)
                hb = cv2.boxPoints(r).astype(int)
                cv2.polylines(vis, [hb], True, box_color, 2)
            except Exception:
                x, y, w_box, h_box = cv2.boundingRect(c)
                cv2.rectangle(vis, (x, y), (x + w_box, y + h_box), box_color, 2)

        text_state = f"STATE: {state}"
        cv2.putText(vis, text_state, (10, h_full - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, box_color, 3)

        det_text = "ON" if detection_on else "OFF"
        cv2.putText(vis, f"DETECTION: {det_text}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

        if min_dist is None:
            cv2.putText(vis, "min_dist_px=-", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
        else:
            cv2.putText(vis, f"min_dist_px={int(min_dist)} norm={norm_d:.3f}", (10, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

        cv2.putText(vis, f"geom={geom_score:.2f} shape={shape_score:.2f}", (10, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / (now - prev_time))
        prev_time = now
        cv2.putText(vis, f"FPS: {fps:.1f}", (w_full - 140, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

        cv2.imshow("POC - Hand boundary", vis)
        cv2.imshow("Mask (skin, ROI)", skin)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
