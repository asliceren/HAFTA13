import cv2
import numpy as np
import json
import os
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def dosya_oku_bgr(dosya_yolu):
    return cv2.imdecode(np.fromfile(dosya_yolu, dtype=np.uint8), cv2.IMREAD_COLOR)

def sablon_bul_nms(img_gray, template_gray, esik=0.6, nms_esik=0.3):
    w, h = template_gray.shape[::-1]
    res = cv2.matchTemplate(img_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    
    loc = np.where(res >= esik)
    boxes = []
    scores = []
    
    for pt in zip(*loc[::-1]):
        boxes.append([int(pt[0]), int(pt[1]), int(w), int(h)])
        scores.append(float(res[pt[1], pt[0]]))
        
    if len(boxes) == 0:
        return [], res
        
    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=esik, nms_threshold=nms_esik)
    
    tespitler = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            tespitler.append({
                "bbox": (x, y, bw, bh),
                "merkez": (x + bw / 2.0, y + bh / 2.0),
                "skor": scores[i]
            })
    return tespitler, res

def cebi_siniflandir(cep_bbox, tespitler, dogru_esik=0.80, kusur_esik=0.50):
    cx, cy, cw, ch = cep_bbox
    cep_merkez_x = cx + cw / 2.0
    cep_merkez_y = cy + ch / 2.0
    
    en_yuksek_skor = 0.0
    for t in tespitler:
        tx, ty = t["merkez"]
        if abs(tx - cep_merkez_x) < cw * 0.45 and abs(ty - cep_merkez_y) < ch * 0.45:
            if t["skor"] > en_yuksek_skor:
                en_yuksek_skor = t["skor"]
                
    if en_yuksek_skor >= dogru_esik:
        return "dogru", en_yuksek_skor
    elif en_yuksek_skor >= kusur_esik:
        return "ters/egik veya kusurlu", en_yuksek_skor
    else:
        return "bos", en_yuksek_skor

def json_cepleri_al(json_veri):
    if isinstance(json_veri, list):
        return json_veri
    for anahtar in ["cepler", "pockets", "slots", "items", "sonuclar"]:
        if anahtar in json_veri:
            return json_veri[anahtar]
    return list(json_veri.values())

sablon = dosya_oku_bgr("sablon_parca.png")
if sablon is None:
    raise FileNotFoundError("sablon_parca.png bulunamadi.")
sablon_gray = cv2.cvtColor(sablon, cv2.COLOR_BGR2GRAY)
sw, sh = sablon_gray.shape[::-1]

fiksturler = ["fikstur_A.png", "fikstur_B.png"]

for f_adi in fiksturler:
    if not os.path.exists(f_adi):
        print(f"Uyari: {f_adi} bulunamadi, atlandi.")
        continue
        
    img = dosya_oku_bgr(f_adi)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    temel_ad = os.path.splitext(f_adi)[0]
    json_dosya = f"{temel_ad}_dogru_cevap.json"
    
    print("=" * 65)
    print(f"ANALIZ: {f_adi}")
    print("=" * 65)
    
    tespitler_genel, res = sablon_bul_nms(img_gray, sablon_gray, esik=0.45, nms_esik=0.3)
    
    if os.path.exists(json_dosya):
        with open(json_dosya, "r", encoding="utf-8") as jf:
            veri = json.load(jf)
        cepler = json_cepleri_al(veri)
        
        dogru_sayisi = 0
        for idx, cep in enumerate(cepler):
            if "bbox" in cep:
                bbox = cep["bbox"]
            elif all(k in cep for k in ["x", "y"]):
                bbox = [cep["x"], cep["y"], cep.get("w", sw), cep.get("h", sh)]
            else:
                bbox = [0, 0, sw, sh]
                
            gercek_durum = str(cep.get("durum", cep.get("label", cep.get("status", "bilinmiyor"))))
            tahmin, skor = cebi_siniflandir(bbox, tespitler_genel, dogru_esik=0.80, kusur_esik=0.50)
            
            eslesti_mi = (tahmin.split()[0] in gercek_durum.lower()) or (gercek_durum.lower() in tahmin)
            if eslesti_mi:
                dogru_sayisi += 1
                
            cep_no = cep.get("id", cep.get("cep_id", idx + 1))
            print(f"Cep {cep_no:<3} | Skor: {skor:.3f} | Tahmin: {tahmin:<23} | Gercek: {gercek_durum}")
            
        print(f"\nJSON Karsilastirma Ozeti: {dogru_sayisi}/{len(cepler)} cep dogru siniflandirildi.\n")
    else:
        print(f"Not: {json_dosya} bulunamadi. Tespit edilen kutular listeleniyor:")
        for i, t in enumerate(tespitler_genel, 1):
            durum = "dogru" if t["skor"] >= 0.80 else "ters/egik veya kusurlu"
            print(f"Tespit {i:<2} | Konum: {t['bbox'][:2]} | Skor: {t['skor']:.3f} | Durum: {durum}")

if os.path.exists("fikstur_B.png"):
    img_b = dosya_oku_bgr("fikstur_B.png")
    img_b_gray = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    
    tespit_06, _ = sablon_bul_nms(img_b_gray, sablon_gray, esik=0.60, nms_esik=0.3)
    tespit_08, _ = sablon_bul_nms(img_b_gray, sablon_gray, esik=0.80, nms_esik=0.3)
    
    print("=" * 65)
    print(f"fikstur_B Esik Karsilastirmasi -> Esik 0.6: {len(tespit_06)} tespit | Esik 0.8: {len(tespit_08)} tespit")
    print("=" * 65)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, tespitler, baslik in [
        (axes[0], tespit_06, f"fikstur_B - Esik = 0.6 ({len(tespit_06)} tespit)"),
        (axes[1], tespit_08, f"fikstur_B - Esik = 0.8 ({len(tespit_08)} tespit)")
    ]:
        gorsel = img_b.copy()
        for t in tespitler:
            x, y, bw, bh = t["bbox"]
            renk = (0, 255, 0) if t["skor"] >= 0.80 else (0, 165, 255)
            cv2.rectangle(gorsel, (x, y), (x + bw, y + bh), renk, 2)
            cv2.putText(gorsel, f"{t['skor']:.2f}", (x, max(15, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)
        ax.imshow(cv2.cvtColor(gorsel, cv2.COLOR_BGR2RGB))
        ax.set_title(baslik)
        ax.axis("off")
        
    plt.tight_layout()
    plt.show()
