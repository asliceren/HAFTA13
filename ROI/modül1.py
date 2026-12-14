import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def dosya_oku_bgr(dosya_yolu):
    img = cv2.imdecode(np.fromfile(dosya_yolu, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{dosya_yolu} bulunamadi.")
    return img

def roi_renk_histogram_vektoru(img, roi_koordinat, bins=32):
    x, y, w, h = roi_koordinat
    roi = img[y:y+h, x:x+w]
    
    kanal_histogramlari = []
    for kanal in range(3):
        hist = cv2.calcHist([roi], [kanal], None, [bins], [0, 256])
        cv2.normalize(hist, hist)
        kanal_histogramlari.append(hist.flatten())
        
    oznitelik_vektoru = np.concatenate(kanal_histogramlari)
    return roi, oznitelik_vektoru

img = dosya_oku_bgr("fikstur_A.png")
yukseklik, genislik = img.shape[:2]

roi_kutusu = (int(genislik * 0.3), int(yukseklik * 0.3), int(genislik * 0.4), int(yukseklik * 0.4))
roi_bolgesi, vektor = roi_renk_histogram_vektoru(img, roi_kutusu, bins=32)

print("=" * 60)
print(f"Secilen ROI Koordinati (x, y, w, h): {roi_kutusu}")
print(f"Oznitelik Vektoru Boyutu (Shape)   : {vektor.shape}")
print(f"Vektor Veri Tipi                   : {vektor.dtype}")
print(f"Ilk 10 Oznitelik Degeri            :\n{vektor[:10]}")
print("=" * 60)

gorsel = img.copy()
x, y, w, h = roi_kutusu
cv2.rectangle(gorsel, (x, y), (x + w, y + h), (0, 255, 0), 3)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(cv2.cvtColor(gorsel, cv2.COLOR_BGR2RGB))
axes[0].set_title("Secilen ROI Bolgesi")
axes[0].axis("off")

renkler = ('b', 'g', 'r')
for i, renk in enumerate(renkler):
    hist = cv2.calcHist([roi_bolgesi], [i], None, [32], [0, 256])
    cv2.normalize(hist, hist)
    axes[1].plot(hist, color=renk, label=f"{renk.upper()} Kanali")

axes[1].set_title("ROI Renk Histogrami (Oznitelik Vektoru Bilesenleri)")
axes[1].set_xlabel("Bin Araligi (0-31)")
axes[1].set_ylabel("Normalize Piksel Yogunlugu")
axes[1].legend()

plt.tight_layout()
plt.show()
