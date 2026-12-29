"""Kaydedilmis tahminlerden rapordaki grafikleri ve ek analizleri uretir.

Kullanim (depo kokunden):  python analiz/analiz.py [sekil_klasoru]
"""
import collections
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent.parent / "sonuclar"
CIKTI = Path(sys.argv[1] if len(sys.argv) > 1 else "sekiller")
CIKTI.mkdir(parents=True, exist_ok=True)
DERSLER = ["Anatomy", "Pharmacology", "Pathology"]
RENK = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e4",
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def oku(yol):
    return json.loads((KOK / yol).read_text(encoding="utf-8"))


test = {p.stem: json.loads(p.read_text(encoding="utf-8"))["dersler"] for p in (KOK / "tam/test").glob("*.json")}
altin = oku("veri/test_dogru_harfler.json")


def dogrular(model):
    if model == "Uzmanlar":  # her ders kendi uzmaniyla
        return {d: test[f"Uzman {d}"][d]["dogru"] for d in DERSLER}
    return {d: test[model][d]["dogru"] for d in DERSLER}


def birlestir(s):
    return [x for d in DERSLER for x in s[d]]


def mcnemar(a, b):
    x = sum(i and not j for i, j in zip(a, b))
    y = sum(j and not i for i, j in zip(a, b))
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)
    return x, y, 100 * (x - y) / len(a), p


def wilson(s, z=1.959964):
    n, p = len(s), sum(s) / len(s)
    payda = 1 + z * z / n
    orta = (p + z * z / (2 * n)) / payda
    yari = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / payda
    return 100 * p, 100 * (p - orta + yari), 100 * (orta + yari - p)


def kaydet(fig, ad):
    fig.savefig(CIKTI / f"{ad}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# 1) Test dogrulugu
modeller = [("Temel", "Temel"), ("Uzmanlar", "Uzman (kendi dersi)"), ("Tüm veri", "Tüm veri"),
            ("OPD öğrenci", "OPD öğrenci")]
fig, ax = plt.subplots(figsize=(7.0, 2.4))
for i, (m, etiket) in enumerate(modeller):
    s = dogrular(m)
    degerler = [wilson(s[d]) for d in DERSLER] + [wilson(birlestir(s))]
    x = [k + (i - 1.5) * 0.2 for k in range(4)]
    ax.bar(x, [v[0] for v in degerler], 0.185, color=RENK[i], label=etiket,
           yerr=[[v[1] for v in degerler], [v[2] for v in degerler]],
           error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": "#444444"})
    for xx, v in zip(x, degerler):
        ax.text(xx, 2, f"{v[0]:.1f}".replace(".", ","), ha="center", va="bottom", rotation=90, fontsize=7,
                color="#000000")
ax.set_xticks(range(4), DERSLER + ["Toplam"])
ax.set_ylim(0, 70)
ax.set_ylabel("Test doğruluğu (%)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
kaydet(fig, "test_dogruluk")

# 2) Gelistirme kumesinde epoch egrileri
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
isaret = ["o", "s", "^", "D", "v"]
for i, (ad, etiket) in enumerate([("Pharmacology", "Uzman Pharm."), ("Anatomy", "Uzman Anat."),
                                  ("Pathology", "Uzman Path."), ("tum_veri_1", "Tüm veri 1e-4"),
                                  ("tum_veri_2", "Tüm veri 5e-5")]):
    e = oku(f"tam/egitim/{ad}/sonuc.json")["epochlar"]
    a.plot([x["epoch"] for x in e], [x["dogruluk"] for x in e], marker=isaret[i], color=RENK[i], lw=1.5,
           ms=4, label=etiket)
for i, (ad, etiket) in enumerate([("lr_5e-05", "5e-5"), ("lr_1e-04", "1e-4"), ("lr_2e-04", "2e-4")]):
    e = oku(f"tam/opd/{ad}/sonuc.json")["epochlar"]
    b.plot([x["epoch"] for x in e], [x["dogruluk"] for x in e], marker=isaret[i], color=RENK[i], lw=1.5,
           ms=4, label=f"OPD lr={etiket}")
a.set_title("DPO eğitimleri", fontsize=8)
b.set_title("OPD öğrencisi", fontsize=8)
a.set_ylabel("Geliştirme doğruluğu (%)")
a.set_ylim(36, 66)
for ax in (a, b):
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Epoch")
a.legend(fontsize=6, ncol=2, loc="lower right")
b.legend(fontsize=6, loc="lower right")
kaydet(fig, "epoch_egrileri")

# 3) Kayip egrileri
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.1))
for i, (ad, etiket) in enumerate([("Pharmacology", "Pharm."), ("Anatomy", "Anat."), ("Pathology", "Path."),
                                  ("tum_veri_1", "Tüm veri")]):
    k = oku(f"tam/egitim/{ad}/sonuc.json")["kayip"]
    adim = k[-1][0]
    y = [v for _, v in k]
    pencere = 5
    a.plot([3 * s / adim for s, _ in k][pencere - 1:],
           [sum(y[j - pencere + 1:j + 1]) / pencere for j in range(pencere - 1, len(y))],
           color=RENK[i], lw=1.3, label=etiket)
for i, (ad, etiket) in enumerate([("lr_5e-05", "5e-5"), ("lr_1e-04", "1e-4"), ("lr_2e-04", "2e-4")]):
    y = oku(f"tam/opd/{ad}/sonuc.json")["kayip"]
    pencere, toplam, ort = 150, 0.0, []
    for j, v in enumerate(y):
        toplam += v - (y[j - pencere] if j >= pencere else 0)
        if j >= pencere - 1:
            ort.append(toplam / pencere)
    b.plot([3 * j / len(y) for j in range(pencere - 1, len(y))], ort, color=RENK[i], lw=1.2, label=f"lr={etiket}")
a.set_title("DPO kaybı (50 adımlık ortalama)", fontsize=8)
b.set_title("OPD ters KL (150 adımlık ortalama)", fontsize=8)
for ax in (a, b):
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=6)
kaydet(fig, "kayip_egrileri")

# 4) Cevap harfi dagilimi
g = birlestir(altin)
fig, ax = plt.subplots(figsize=(3.4, 1.9))
seriler = [("Doğru cevap", g)] + [(e, [x for d in DERSLER for x in test[m][d]["tahmin"]])
                                   for m, e in [("Temel", "Temel"), ("Tüm veri", "Tüm veri"),
                                                ("OPD öğrenci", "OPD")]]
renkler = ["#8a8a8a", RENK[0], RENK[2], RENK[3]]
for i, (etiket, s) in enumerate(seriler):
    ax.bar([k + (i - 1.5) * 0.2 for k in range(4)], [100 * s.count(h) / len(s) for h in "ABCD"], 0.185,
           color=renkler[i], label=etiket)
ax.set_xticks(range(4), list("ABCD"))
ax.set_ylabel("Oran (%)")
ax.set_ylim(0, 50)
ax.grid(axis="x", visible=False)
ax.legend(fontsize=6, ncol=2)
kaydet(fig, "harf_dagilimi")

# Ek analiz
print("Toplam test dogrulugu")
for m, etiket in modeller:
    print(f"  {etiket:22s} {100 * sum(birlestir(dogrular(m))) / len(g):.2f}")
print("McNemar (yalniz a, yalniz b, fark, p)")
for a_, b_ in [("OPD öğrenci", "Tüm veri"), ("OPD öğrenci", "Uzmanlar"), ("Tüm veri", "Uzmanlar")]:
    print(f"  {a_} - {b_}:", mcnemar(birlestir(dogrular(a_)), birlestir(dogrular(b_))))
print("Dogru harfe gore dogruluk")
for m in ["Temel", "Tüm veri", "OPD öğrenci"]:
    s = birlestir(dogrular(m))
    print(f"  {m:14s}", {h: round(100 * sum(o for o, y in zip(s, g) if y == h) / g.count(h), 1) for h in "ABCD"})
print("Dogru harf dagilimi", dict(sorted(collections.Counter(g).items())))
