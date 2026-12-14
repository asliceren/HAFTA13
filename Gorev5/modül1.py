import cv2
import numpy as np
import json
import glob
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def dosya_oku_gri(dosya_yolu):
    img = cv2.imdecode(np.fromfile(dosya_yolu, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"{dosya_yolu} bulunamadi.")
    return img

def parcalari_bul(kare_gri, sablon_gri, esik, nms_esik=0.3):
    w, h = sablon_gri.shape[::-1]
    res = cv2.matchTemplate(kare_gri, sablon_gri, cv2.TM_CCOEFF_NORMED)
    loc = np.where(res >= esik)
    
    boxes = []
    scores = []
    for pt in zip(*loc[::-1]):
        boxes.append([int(pt[0]), int(pt[1]), int(w), int(h)])
        scores.append(float(res[pt[1], pt[0]]))
        
    if not boxes:
        return []
        
    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=esik, nms_threshold=nms_esik)
    tespitler = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            tespitler.append((x + bw / 2.0, y + bh / 2.0))
    return tespitler

def videoda_say(video_adi, sablon_gri, esik, cizgi_x=480):
    cap = cv2.VideoCapture(video_adi)
    sayac = 0
    sonraki_id = 1
    aktif_nesneler = {}
    maks_mesafe = 60.0
    kayip_limiti = 8
    
    while True:
        ret, kare = cap.read()
        if not ret:
            break
            
        kare_gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        tespitler = parcalari_bul(kare_gri, sablon_gri, esik=esik, nms_esik=0.3)
        
        kullanilan_tespitler = set()
        for obj_id, bilgi in list(aktif_nesneler.items()):
            en_yakin_idx = -1
            en_kucuk_dist = maks_mesafe
            for idx, (cx, cy) in enumerate(tespitler):
                if idx in kullanilan_tespitler:
                    continue
                dist = np.hypot(cx - bilgi["cx"], cy - bilgi["cy"])
                if dist < en_kucuk_dist:
                    en_kucuk_dist = dist
                    en_yakin_idx = idx
                    
            if en_yakin_idx != -1:
                cx, cy = tespitler[en_yakin_idx]
                if bilgi["cx"] < cizgi_x <= cx and not bilgi["sayildi"]:
                    sayac += 1
                    bilgi["sayildi"] = True
                bilgi["cx"] = cx
                bilgi["cy"] = cy
                bilgi["kayip"] = 0
                kullanilan_tespitler.add(en_yakin_idx)
            else:
                bilgi["kayip"] += 1
                if bilgi["kayip"] > kayip_limiti:
                    del aktif_nesneler[obj_id]
                    
        for idx, (cx, cy) in enumerate(tespitler):
            if idx not in kullanilan_tespitler:
                aktif_nesneler[sonraki_id] = {
                    "cx": cx,
                    "cy": cy,
                    "sayildi": cx >= cizgi_x,
                    "kayip": 0
                }
                sonraki_id += 1
                
    cap.release()
    return sayac

def dogru_sayiyi_oku(video_temel_adi):
    adaylar = glob.glob(f"{video_temel_adi}*dogru*") + glob.glob(f"{video_temel_adi}*cevap*")
    for dosya in adaylar:
        if dosya.endswith(".json"):
            with open(dosya, "r", encoding="utf-8") as f:
                veri = json.load(f)
            if isinstance(veri, (int, float)):
                return int(veri)
            if isinstance(veri, dict):
                for k in ["toplam", "sayac", "count", "parca_sayisi", "total", "cevap"]:
                    if k in veri:
                        return int(veri[k])
                for v in veri.values():
                    if isinstance(v, (int, float)):
                        return int(v)
    return None

video_adi = "konveyor_zor.mp4"
sablon_konveyor = dosya_oku_gri("sablon_konveyor.png")
sablon_fikstur = dosya_oku_gri("sablon_parca.png")
gercek_sayi = dogru_sayiyi_oku("konveyor_zor")

esikler = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

print("=" * 72)
print(f"KONVEYOR_ZOR ESIK ANALIZI (Gercek Parca Sayisi: {gercek_sayi})")
print("=" * 72)
print(f"{'Esik':<8} | {'Sayilan':<10} | {'Fark':<8} | {'Durum Yorumu'}")
print("-" * 72)

for esik in esikler:
    bulunan = videoda_say(video_adi, sablon_konveyor, esik)
    fark_str = f"{bulunan - gercek_sayi:+d}" if gercek_sayi is not None else "-"
    
    if gercek_sayi is not None:
        if bulunan > gercek_sayi:
            durum = "Yanlis pozitif (kare pul/somun sayiliyor)"
        elif bulunan < gercek_sayi:
            durum = "Parcalar kaciyor (dusuk duyarlilik)"
        else:
            durum = "Tam isabet (ideal esik)"
    else:
        durum = "-"
        
    print(f"{esik:<8.2f} | {bulunan:<10} | {fark_str:<8} | {durum}")

print("=" * 72)
fikstur_esik = 0.60
fikstur_sayac = videoda_say(video_adi, sablon_fikstur, fikstur_esik)
print(f"FIKSTUR SABLONU (sablon_parca.png, esik={fikstur_esik}) SONUCU: {fikstur_sayac} sayim")
print("=" * 72)
