import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def dosya_oku_bgr(dosya_yolu):
    img = cv2.imdecode(np.fromfile(dosya_yolu, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{dosya_yolu} bulunamadi.")
    return img

def lbp_vektoru_cikar(roi_gri):
    h, w = roi_gri.shape
    merkez = roi_gri[1:h-1, 1:w-1]
    lbp_harita = np.zeros_like(merkez, dtype=np.uint8)

    komsular = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1), (1, 1), (1, 0),
        (1, -1), (0, -1)
    ]

    for idx, (dy, dx) in enumerate(komsular):
        komsu = roi_gri[1+dy:h-1+dy, 1+dx:w-1+dx]
        lbp_harita |= ((komsu >= merkez).astype(np.uint8) << idx)

    hist, _ = np.histogram(lbp_harita.ravel(), bins=256, range=(0, 256))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-8)
    return hist, lbp_harita

def hog_vektoru_cikar(roi_gri, boyut=(64, 64), hucre=8, bin_sayisi=9):
    roi_olcekli = cv2.resize(roi_gri, boyut).astype(np.float32)
    gx = cv2.Sobel(roi_olcekli, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(roi_olcekli, cv2.CV_32F, 0, 1, ksize=1)

    siddet, aci = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    aci = aci % 180.0

    h, w = boyut[1], boyut[0]
    hucre_y = h // hucre
    hucre_x = w // hucre
    bin_genisligi = 180.0 / bin_sayisi

    hucre_histleri = np.zeros((hucre_y, hucre_x, bin_sayisi), dtype=np.float32)

    for cy in range(hucre_y):
        for cx in range(hucre_x):
            y0, y1 = cy * hucre, (cy + 1) * hucre
            x0, x1 = cx * hucre, (cx + 1) * hucre
            h_siddet = siddet[y0:y1, x0:x1]
            h_aci = aci[y0:y1, x0:x1]

            bin_indeks = (h_aci // bin_genisligi).astype(int) % bin_sayisi
            for b in range(bin_sayisi):
                hucre_histleri[cy, cx, b] = np.sum(h_siddet[bin_indeks == b])

    blok_vektorleri = []
    for by in range(hucre_y - 1):
        for bx in range(hucre_x - 1):
            blok = hucre_histleri[by:by+2, bx:bx+2, :].ravel()
            norm = np.sqrt(np.sum(blok ** 2) + 1e-6)
            blok_vektorleri.append(blok / norm)

    hog_vektor = np.concatenate(blok_vektorleri).astype(np.float32)
    return hog_vektor, siddet

def diger_oznitelikler_cikar(roi_bgr, roi_gri):
    renk_histleri = []
    for kanal in range(3):
        h = cv2.calcHist([roi_bgr], [kanal], None, [16], [0, 256])
        cv2.normalize(h, h)
        renk_histleri.append(h.flatten())
    renk_vektoru = np.concatenate(renk_histleri)

    ortalama, std = cv2.meanStdDev(roi_bgr)
    hu_momentler = cv2.HuMoments(cv2.moments(roi_gri)).flatten()
    hu_log = -np.sign(hu_momentler) * np.log10(np.abs(hu_momentler) + 1e-12)

    istatistik_vektoru = np.concatenate([ortalama.flatten(), std.flatten(), hu_log])
    return np.concatenate([renk_vektoru, istatistik_vektoru]).astype(np.float32)

gorseller = glob.glob("*.png") + glob.glob("*.jpg") + glob.glob("*.jpeg")
if not gorseller:
    raise FileNotFoundError("Klasorde islenecek .png veya .jpg dosyasi bulunamadi.")

secilen_dosya = gorseller[0]
img = dosya_oku_bgr(secilen_dosya)
h, w = img.shape[:2]
