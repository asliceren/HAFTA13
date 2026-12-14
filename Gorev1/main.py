# -*- coding: windows-1254 -*-
import cv2
import matplotlib.pyplot as plt
import numpy as np

img = cv2.imread('fikstur_A.png')
template = cv2.imread('sablon_parca.png')

if img is None or template is None:
    raise FileNotFoundError("Görüntü dosyaları bulunamadı. Dosya yollarını kontrol edin.")

img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
w, h = template_gray.shape[::-1]

methods = [
    'cv2.TM_CCOEFF',
    'cv2.TM_CCOEFF_NORMED',
    'cv2.TM_CCORR',
    'cv2.TM_CCORR_NORMED',
    'cv2.TM_SQDIFF',
    'cv2.TM_SQDIFF_NORMED'
]

fig, axes = plt.subplots(6, 2, figsize=(12, 24))
plt.subplots_adjust(hspace=0.4, wspace=0.2)

for idx, meth_name in enumerate(methods):
    img_copy = img.copy()
    method = eval(meth_name)

    res = cv2.matchTemplate(img_gray, template_gray, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
        top_left = min_loc
    else:
        top_left = max_loc

    bottom_right = (top_left[0] + w, top_left[1] + h)
    cv2.rectangle(img_copy, top_left, bottom_right, (0, 255, 0), 3)

    axes[idx, 0].imshow(res, cmap='jet')
    axes[idx, 0].set_title(f"{meth_name} - Skor Haritası")
    axes[idx, 0].axis('off')

    axes[idx, 1].imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    axes[idx, 1].set_title(f"{meth_name} - Tespit Edilen Konum")
    axes[idx, 1].axis('off')

plt.tight_layout()
plt.show()
