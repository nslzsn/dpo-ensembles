# %% [markdown]
# # 01 - Veri hazırlama
# GPU gerekmez. **Bir kez** çalıştırılır; bütün defterler aynı dosyaları Drive'dan okur.
#
# Ders başına 2000 eğitim, 1000 geliştirme, 1000 test sorusu. Veri varsa yeniden üretilmez.

# %%
# Her prompt'un sonuna eklenen cevap biçimi talimatı
TALIMAT = 'Answer with the correct option in the format "X) option text".'
BOLUMLER = {"egitim": 2000, "gelistirme": 1000, "test": 1000}

# %% [ortak]

# %%
def normalize(metin):
    metin = unicodedata.normalize("NFKC", str(metin)).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", metin).split())


def siklar(ornek):
    return [str(ornek[k]).strip() for k in ("opa", "opb", "opc", "opd")]


def cifte_cevir(ornek):
    """Şıkları karıştırıp DPO çiftine çevirir. Rastgelelik soru kimliğine bağlıdır, sıraya bağlı değildir."""
    rng = random.Random(f"{SEED}-{ornek['id']}")
    secenek = siklar(ornek)
    sira = list(range(4))
    rng.shuffle(sira)
    secenek = [secenek[i] for i in sira]
    dogru = sira.index(ornek["cop"])  # cop: 0..3
    yanlis = rng.choice([i for i in range(4) if i != dogru])
    soru = "\n".join([ornek["question"].strip()] + [f"{h}) {s}" for h, s in zip(HARFLER, secenek)])
    if TALIMAT:
        soru += "\n\n" + TALIMAT
    cevap = lambda i: [{"role": "assistant", "content": f"{HARFLER[i]}) {secenek[i]}"}]
    return {
        "id": ornek["id"],
        "domain": ornek["subject_name"],
        "gold": HARFLER[dogru],
        "prompt": [{"role": "user", "content": soru}],
        "chosen": cevap(dogru),
        "rejected": cevap(yanlis),
    }


def gecerli(ornek):
    s = siklar(ornek)
    return (ornek["subject_name"] in DERSLER and ornek["choice_type"] == "single" and ornek["cop"] in (0, 1, 2, 3)
            and normalize(ornek["question"]) != "" and all(s) and len(set(s)) == 4)

# %%
from datasets import Dataset

if (VERI_DIZIN / "manifest.json").exists():
    print("Veri zaten hazır, yeniden üretilmedi:", json_oku(VERI_DIZIN / "manifest.json"))
else:
    ham = load_dataset(VERI, revision=VERI_REV, split="train").filter(gecerli)
    gorulen, havuz = set(), {d: [] for d in DERSLER}
    for o in sorted(ham, key=lambda o: o["id"]):
        anahtar = normalize(o["question"])
        if anahtar not in gorulen:  # tekrar kontrolü üç ders boyunca ortaktır
            gorulen.add(anahtar)
            havuz[o["subject_name"]].append(o)

    gereken = sum(BOLUMLER.values())
    for d in DERSLER:
        print(f"{d}: filtre sonrası {len(havuz[d])} soru")
        assert len(havuz[d]) >= gereken, f"{d} için {gereken} soru yok"

    VERI_DIZIN.mkdir(parents=True, exist_ok=True)
    tum_egitim, kimlikler = [], []
    for d in DERSLER:
        random.Random(f"{SEED}-{d}").shuffle(havuz[d])
        bas = 0
        for bolum, adet in BOLUMLER.items():
            satirlar = [cifte_cevir(o) for o in havuz[d][bas:bas + adet]]
            bas += adet
            kimlikler += [s["id"] for s in satirlar]
            if bolum == "egitim":
                tum_egitim += satirlar
            Dataset.from_list(satirlar).to_parquet(str(VERI_DIZIN / f"{d}_{bolum}.parquet"))

    assert len(kimlikler) == len(set(kimlikler)), "Kümeler kesişiyor"
    random.Random(SEED).shuffle(tum_egitim)
    Dataset.from_list(tum_egitim).to_parquet(str(VERI_DIZIN / "tum_egitim.parquet"))
    # manifest en son yazılır: varsa veri eksiksizdir
    json_yaz(VERI_DIZIN / "manifest.json",
             {"veri_rev": VERI_REV, "seed": SEED, "talimat": TALIMAT, "bolumler": BOLUMLER,
              "havuz": {d: len(havuz[d]) for d in DERSLER}})
    print("Veri kaydedildi:", VERI_DIZIN)

# %%
# Gözle kontrol: bir örnek ve doğru şık dağılımı
from collections import Counter

ornek = veri_oku("Pharmacology_egitim", 1)[0]
for alan in ("domain", "gold", "prompt", "chosen", "rejected"):
    print(f"--- {alan}\n{ornek[alan] if alan in ('domain', 'gold') else ornek[alan][0]['content']}")
for d in DERSLER:
    print(d, "gelistirme doğru harf dağılımı:", dict(sorted(Counter(veri_oku(f"{d}_gelistirme")["gold"]).items())))
print("tum_egitim:", len(veri_oku("tum_egitim")))
