"""Inference for the three approaches. Each returns an HxW label map: 0 other, 1 wall, 2 floor."""
import cv2
import numpy as np
import torch

MEAN = 0.45
STD = 0.25


def to_tensor(rgb):
    return (torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255 - MEAN) / STD


def guided_filter(guide, p, r, eps=1e-3):
    """He et al. guided filter: locally q = a*I + b, so mask edges follow image edges."""
    box = lambda z: cv2.boxFilter(z, -1, (2 * r + 1, 2 * r + 1))
    mi, mp = box(guide), box(p)
    a = (box(guide * p) - mi * mp) / (box(guide * guide) - mi * mi + eps)
    return box(a) * guide + box(mp - a * mi)


@torch.inference_mode()
def predict_cnn(model, rgb, side=256, refine=True, tta=False):
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    nh, nw = (max(32, round(d * s / 32) * 32) for d in (h, w))
    x = to_tensor(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA))[None]
    prob = model(x).softmax(1)
    if tta:  # mirrored room is still a room
        prob = (prob + model(x.flip(-1)).softmax(1).flip(-1)) / 2
    prob = prob[0].numpy()
    rs = min(1.0, 768 / max(h, w))
    rw, rh = round(w * rs), round(h * rs)
    probs = [cv2.resize(p, (rw, rh), interpolation=cv2.INTER_LINEAR) for p in prob]
    if refine:
        gray = cv2.cvtColor(cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        probs = [guided_filter(gray, p, max(2, rw // 100)) for p in probs]
    lab = np.argmax(np.stack(probs), 0).astype(np.uint8)
    return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)


def predict_prior(rgb):
    """No image evidence: floor = bottom 25%, wall = the 15-60% band."""
    h, w = rgb.shape[:2]
    lab = np.zeros((h, w), np.uint8)
    lab[int(.15 * h):int(.60 * h)] = 1
    lab[int(.75 * h):] = 2
    return lab


def predict_grabcut(rgb, side=320):
    """Classical: colour GMMs + graph cut, initialised from where walls and floors usually are."""
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    img = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    img = cv2.bilateralFilter(img, 7, 40, 7)
    sh, sw = img.shape[:2]
    y = lambda f: int(f * sh)
    cv2.setRNGSeed(0)

    def cut(init):
        m = init.copy()
        cv2.grabCut(img, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        return (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)

    floor = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    floor[y(.70):] = cv2.GC_PR_FGD
    floor[y(.92):, int(.3 * sw):int(.7 * sw)] = cv2.GC_FGD
    floor[:y(.45)] = cv2.GC_BGD
    wall = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    wall[y(.10):y(.55)] = cv2.GC_PR_FGD
    wall[y(.25):y(.40), :int(.08 * sw)] = cv2.GC_FGD
    wall[y(.25):y(.40), -int(.08 * sw):] = cv2.GC_FGD
    wall[y(.85):] = cv2.GC_BGD
    f, wl = cut(floor), cut(wall)
    lab = np.zeros((sh, sw), np.uint8)
    lab[wl] = 1
    lab[f] = 2
    return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
