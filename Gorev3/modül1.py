import cv2
import numpy as np
import time
import os
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def dosya_oku_gri(dosya_yolu):
    img = cv2.imdecode(np.fromfile(dosya_yolu, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"{dosya_yolu} bulunamadi.")
    return img

def my_ssd(img, template):
    img_f = img.astype(np.float32)
    tpl_f = template.astype(np.float32)
    
    H, W = img_f.shape
    h, w = tpl_f.shape
    out_h = H - h + 1
    out_w = W - w + 1
    
    sonuc = np.zeros((out_h, out_w), dtype=np.float32)
    for y in range(out_h):
        for x in range(out_w):
            yama = img_f[y:y+h, x:x+w]
            fark = yama - tpl_f
            sonuc[y, x] = np.sum(fark * fark)
    return sonuc

def my_ncc(img, template):
    img_f = img.astype(np.float32)
    tpl_f = template.astype(np.float32)
    
    H, W = img_f.shape
    h, w = tpl_f.shape
    out_h = H - h + 1
    out_w = W - w + 1
    
    tpl_sifir_ort = tpl_f - np.mean(tpl_f)
    tpl_norm = np.sqrt(np.sum(tpl_sifir_ort ** 2))
    
    sonuc = np.zeros((out_h, out_w), dtype=np.float32)
    for y in range(out_h):
        for x in range(out_w):
            yama = img_f[y:y+h, x:x+w]
            yama_sifir_ort = yama - np.mean(yama)
            yama_norm = np.sqrt(np.sum(yama_sifir_ort ** 2))
            payda = tpl_norm * yama_norm
            if payda > 1e-8:
                sonuc[y, x] = np.sum(yama_sifir_ort * tpl_sifir_ort) / payda
            else:
                sonuc[y, x] = 0.0
    return sonuc

img_a = dosya_oku_gri("fikstur_A.png")
img_b = dosya_oku_gri("fikstur_B.png")
sablon = dosya_oku_gri("sablon_parca.png")
sw, sh = sablon.shape[::-1]

print("=" * 65)
print("1. FIKSTUR_A UZERINDE OPENCV KARSILASTIRMASI (HIZ VE PIKSEL FARKI)")
print("=" * 65)

t0 = time.perf_counter()
res_my_ssd = my_ssd(img_a, sablon)
sure_my_ssd = time.perf_counter() - t0

t0 = time.perf_counter()
res_cv_ssd = cv2.matchTemplate(img_a, sablon, cv2.TM_SQDIFF)
sure_cv_ssd = time.perf_counter() - t0

t0 = time.perf_counter()
res_my_ncc = my_ncc(img_a, sablon)
sure_my_ncc = time.perf_counter() - t0

t0 = time.perf_counter()
res_cv_ncc = cv2.matchTemplate(img_a, sablon, cv2.TM_CCOEFF_NORMED)
sure_cv_ncc = time.perf_counter() - t0

ssd_ort_fark = np.mean(np.abs(res_my_ssd - res_cv_ssd))
ssd_maks_fark = np.max(np.abs(res_my_ssd - res_cv_ssd))

ncc_ort_fark = np.mean(np.abs(res_my_ncc - res_cv_ncc))
ncc_maks_fark = np.max(np.abs(res_my_ncc - res_cv_ncc))

print(f"SSD  -> my_ssd suresi: {sure_my_ssd:.4f} sn | cv2.TM_SQDIFF suresi: {sure_cv_ssd:.5f} sn")
print(f"SSD  -> Ortalama piksel farki: {ssd_ort_fark:.6f} | Maksimum fark: {ssd_maks_fark:.6f}")
print("-" * 65)
print(f"NCC  -> my_ncc suresi: {sure_my_ncc:.4f} sn | cv2.TM_CCOEFF_NORMED suresi: {sure_cv_ncc:.5f} sn")
print(f"NCC  -> Ortalama piksel farki: {ncc_ort_fark:.6f} | Maksimum fark: {ncc_maks_fark:.6f}")

print("\n" + "=" * 65)
print("2. EGIMLI ISIKLI FIKSTUR_B UZERINDE TEST")
print("=" * 65)

ssd_b = my_ssd(img_b, sablon)
ncc_b = my_ncc(img_b, sablon)

_, _, min_loc_ssd, _ = cv2.minMaxLoc(ssd_b)
_, max_val_ncc, _, max_loc_ncc = cv2.minMaxLoc(ncc_b)

print(f"my_ssd en iyi konum (min): {min_loc_ssd}")
print(f"my_ncc en iyi konum (max): {max_loc_ncc} (Skor: {max_val_ncc:.4f})")

img_b_ssd_vis = cv2.cvtColor(img_b, cv2.COLOR_GRAY2RGB)
cv2.rectangle(img_b_ssd_vis, min_loc_ssd, (min_loc_ssd[0] + sw, min_loc_ssd[1] + sh), (255, 0, 0), 3)

img_b_ncc_vis = cv2.cvtColor(img_b, cv2.COLOR_GRAY2RGB)
cv2.rectangle(img_b_ncc_vis, max_loc_ncc, (max_loc_ncc[0] + sw, max_loc_ncc[1] + sh), (0, 255, 0), 3)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

axes[0, 0].imshow(ssd_b, cmap='jet')
axes[0, 0].set_title("fikstur_B - my_ssd Skor Haritasi")
axes[0, 0].axis("off")

axes[0, 1].imshow(img_b_ssd_vis)
axes[0, 1].set_title(f"fikstur_B - my_ssd Tespit {min_loc_ssd}")
axes[0, 1].axis("off")

axes[1, 0].imshow(ncc_b, cmap='jet')
axes[1, 0].set_title("fikstur_B - my_ncc Skor Haritasi")
axes[1, 0].axis("off")

axes[1, 1].imshow(img_b_ncc_vis)
axes[1, 1].set_title(f"fikstur_B - my_ncc Tespit {max_loc_ncc} (Skor: {max_val_ncc:.2f})")
axes[1, 1].axis("off")

plt.tight_layout()
plt.show()
