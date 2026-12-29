# %% [markdown]
# # 06 - Test ölçümü ve rapor tabloları
# Önce `04_egitim` ve `05_opd` tam modda bitmiş olmalı. **Test kümesi yalnızca bu defterde okunur.**
# Bütün seçimler (ayar, epoch) geliştirme kümesinde yapılır; test sonucuna bakıp seçim değiştirilmez.
#
# `HIZLI = True` test kümesine **dokunmaz**: aynı kodu geliştirme kümesinin ilk 100 sorusuyla dener.

# %%
HIZLI = True  #@param {type:"boolean"}
ZORLA = False  #@param {type:"boolean"}

# %% [ortak]

# %%
from peft import PeftModel

ASIL = cikti_dizini(False)  # modeller her zaman tam moddan
DIZIN = cikti_dizini(HIZLI) / "test"
KUME = "gelistirme" if HIZLI else "test"
ADET = 100 if HIZLI else None
BERABERLIK = 1.0
TUM = "Tüm veri"
OPD = "OPD öğrenci"


def opd_sec():
    """Geliştirme kümesinde en iyi OPD ayarı; 1 puan içindeyse düşük öğrenme oranı."""
    adaylar = [(json_oku(p), p.parent) for p in (ASIL / "opd").glob("*/sonuc.json")]
    adaylar = [(r, d) for r, d in adaylar if r["en_iyi_epoch"]]
    if not adaylar:
        raise RuntimeError("Bitmiş OPD eğitimi yok. Önce 05_opd tam modda bitmeli.")
    en_iyi = max(r["dogruluk"] for r, _ in adaylar)
    r, d = min((x for x in adaylar if en_iyi - x[0]["dogruluk"] <= BERABERLIK + 1e-9), key=lambda x: x[0]["lr"])
    return d / f"epoch_{r['en_iyi_epoch']}"


def secim():
    """{model adı: (ek klasörü, geliştirme ölçümünün dosyası)}"""
    if not (ASIL / "secilen.json").exists():
        raise RuntimeError("tam/secilen.json yok. Önce 04_egitim tam modda bitmeli.")
    ekler = json_oku(ASIL / "secilen.json")
    liste = {"Temel": (None, ASIL / "temel" / "sonuc.json")}
    for d in DERSLER:
        liste[f"Uzman {d}"] = (ASIL / ekler[d], ASIL / ekler[d] / "olcum.json")
    liste[TUM] = (ASIL / ekler["tum_veri"], ASIL / ekler["tum_veri"] / "olcum.json")
    epoch = opd_sec()
    liste[OPD] = (epoch / "student", epoch / "olcum.json")
    return liste


def kimlik(ek):
    return ek.relative_to(ASIL).as_posix() if ek else "temel model"


def yukle(hw, modeller):
    temel, tok = model_yukle(hw)
    model = None
    for ad, (ek, _) in modeller.items():
        if ek is None:
            continue
        anahtar = ad.replace(" ", "_")
        if model is None:
            model = PeftModel.from_pretrained(temel, str(ek), adapter_name=anahtar)
        else:
            model.load_adapter(str(ek), adapter_name=anahtar)
    model.to(hw["cihaz"]).eval()
    return model, tok


def olc(model, tok, ad, ek, veri):
    if ek is None:
        with model.disable_adapter():
            return degerlendir(model, tok, veri)
    model.set_adapter(ad.replace(" ", "_"))
    return degerlendir(model, tok, veri)


def ekleri_dogrula(model, tok, modeller):
    """Teste geçmeden: her model geliştirme kümesinde kayıtlı sonucunu vermeli."""
    for ad, (ek, dosya) in modeller.items():
        kayit = json_oku(dosya)["dersler"]
        for d in ([ad.split()[-1]] if ad.startswith("Uzman") else DERSLER):
            eski = kayit[d]["dogruluk"] if isinstance(kayit[d], dict) else kayit[d]
            yeni = olc(model, tok, ad, ek, veri_oku(f"{d}_gelistirme"))["dogruluk"]
            print(f"Kontrol {ad:18s} {d:13s} %{yeni:.1f}  (kayıtlı %{eski:.1f})")
            if abs(yeni - eski) > 2:
                raise RuntimeError(f"{ad} kayıtlı sonucunu vermiyor. Test kümesine dokunma, birlikte bakalım.")


def test_et():
    modeller = secim()
    print("Ölçülecek modeller:")
    for ad, (ek, _) in modeller.items():
        print(f"  {ad:18s} {kimlik(ek)}")

    # Test bir kez ölçülür: daha önce başka bir seçimle ölçüldüyse dur
    eksik = []
    for ad, (ek, _) in modeller.items():
        yol = DIZIN / f"{ad}.json"
        if not yol.exists():
            eksik.append(ad)
        elif json_oku(yol)["ek"] != kimlik(ek):
            raise RuntimeError(
                f"Test kümesi '{ad}' için daha önce {json_oku(yol)['ek']} ile ölçülmüş, şimdiki seçim {kimlik(ek)}. "
                f"Bilerek yeniden ölçeceksen {DIZIN} klasörünün adını değiştir ve bunu raporda belirt."
            )
    if not eksik:
        print("\nBütün modeller ölçülmüş, kayıtlı sonuçlar kullanılacak.")
        return modeller

    hw = donanim()
    kilit = Kilit(DIZIN, ZORLA)
    model, tok = yukle(hw, modeller)
    if not HIZLI:
        ekleri_dogrula(model, tok, modeller)
    veriler = {d: veri_oku(f"{d}_{KUME}", ADET) for d in DERSLER}
    for ad in eksik:
        ek = modeller[ad][0]
        dersler = {}
        for d, veri in veriler.items():
            r = olc(model, tok, ad, ek, veri)
            dersler[d] = {k: r[k] for k in ("dogruluk", "dogru", "tahmin", "harf_kutlesi")}
            kilit.yenile()
        json_yaz(DIZIN / f"{ad}.json", {"ek": kimlik(ek), "kume": KUME, "gpu": hw["gpu"], "dersler": dersler})
        print("ölçüldü:", ad)
    kilit.birak()
    del model
    bellek_bosalt()
    return modeller


# %%
modeller = test_et()

# %% [markdown]
# ## Tablolar
# Güven aralığı: %95 Wilson. Eşli karşılaştırma: aynı sorularda iki yönlü kesin McNemar testi.

# %%
SUTUNLAR = DERSLER + ["Toplam"]


def wilson(dogru, n, z=1.959964):
    p = dogru / n
    payda = 1 + z * z / n
    orta = (p + z * z / (2 * n)) / payda
    yari = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / payda
    return 100 * (orta - yari), 100 * (orta + yari)


def mcnemar(a, b):
    """(yalnız a doğru, yalnız b doğru, p)"""
    yalniz_a = sum(x and not y for x, y in zip(a, b))
    yalniz_b = sum(y and not x for x, y in zip(a, b))
    n = yalniz_a + yalniz_b
    if n == 0:
        return 0, 0, 1.0
    kuyruk = sum(math.comb(n, k) for k in range(min(yalniz_a, yalniz_b) + 1))
    return yalniz_a, yalniz_b, min(1.0, 2 * kuyruk / 2 ** n)


def p_yaz(p):
    return "<0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def sayi(x, isaret=False):
    return (f"{x:+.1f}" if isaret else f"{x:.1f}").replace(".", ",")


def tablo(basliklar, satirlar):
    return "\n".join(["| " + " | ".join(basliklar) + " |", "|" + "---|" * len(basliklar)]
                     + ["| " + " | ".join(str(x) for x in s) + " |" for s in satirlar])


dogrular = {}
for ad in modeller:
    r = json_oku(DIZIN / f"{ad}.json")["dersler"]
    dogrular[ad] = {d: r[d]["dogru"] for d in DERSLER}
# Her soruda o dersin uzmanı kullanılırsa (ek satır: birleştirmenin karşılaştırılacağı üst sınır değil, referans)
dogrular["Uzmanlar (kendi dersinde)"] = {d: dogrular[f"Uzman {d}"][d] for d in DERSLER}
for s in dogrular.values():
    s["Toplam"] = [x for d in DERSLER for x in s[d]]


def hucre(d):
    alt, ust = wilson(sum(d), len(d))
    return f"{sayi(100 * sum(d) / len(d))} [{sayi(alt)}-{sayi(ust)}]"


def karsilastir(a, b):
    satirlar = []
    for s in SUTUNLAR:
        x, y = dogrular[a][s], dogrular[b][s]
        yalniz_x, yalniz_y, p = mcnemar(x, y)
        satirlar.append([s, len(x), sayi(100 * (sum(x) - sum(y)) / len(x), True), yalniz_x, yalniz_y, p_yaz(p)])
    return tablo(["Ders", "Soru", "Fark (puan)", f"Yalnız {a} doğru", f"Yalnız {b} doğru", "p"], satirlar)


def hiperparametreler():
    satirlar = []
    for p in sorted((ASIL / "arama").glob("*/sonuc.json")):
        r = json_oku(p)
        satirlar.append(["Arama (Pharmacology)", f"{r['lr']:g}", r["beta"], 1, sayi(r["dogruluk"]), r["gpu"]])
    for p in sorted((ASIL / "egitim").glob("*/sonuc.json")):
        r = json_oku(p)
        for e in r["epochlar"]:
            satirlar.append([r["ad"], f"{r['lr']:g}", r["beta"], e["epoch"], sayi(e["dogruluk"]), r["gpu"]])
    for p in sorted((ASIL / "opd").glob("*/sonuc.json")):
        r = json_oku(p)
        for e in r["epochlar"]:
            satirlar.append(["OPD", f"{r['lr']:g}", "-", e["epoch"], sayi(e["dogruluk"]), r["gpu"]])
    return tablo(["Deney", "lr", "beta", "epoch", "Geliştirme doğruluğu", "GPU"], satirlar)


n = len(dogrular["Temel"]["Toplam"])
bolumler = [
    f"## Doğruluk (%), {'HIZLI DENEME, geliştirme kümesi' if HIZLI else 'test kümesi'}, toplam {n} soru",
    "Köşeli parantez: %95 güven aralığı.",
    tablo(["Model"] + SUTUNLAR, [[ad] + [hucre(s[k]) for k in SUTUNLAR] for ad, s in dogrular.items()]),
    f"## Asıl karşılaştırma: {OPD} - {TUM}",
    karsilastir(OPD, TUM),
    "Asıl sonuç Toplam satırıdır; ders satırları ikincildir.",
    "## Temel modele göre (toplam)",
    tablo(["Model", "Fark (puan)", "p"],
          [[ad, sayi(100 * (sum(s["Toplam"]) - sum(dogrular["Temel"]["Toplam"])) / n, True),
            p_yaz(mcnemar(s["Toplam"], dogrular["Temel"]["Toplam"])[2])]
           for ad, s in dogrular.items() if ad != "Temel"]),
    "## Denenen ayarlar (geliştirme kümesi)",
    hiperparametreler(),
    "## Kullanılan ekler",
    tablo(["Model", "Ek"], [[ad, kimlik(ek)] for ad, (ek, _) in modeller.items()]),
]
rapor = "\n\n".join(bolumler)
(DIZIN / "rapor.md").write_text(rapor, encoding="utf-8")

try:
    from IPython.display import Markdown, display
    display(Markdown(rapor))
except ImportError:
    print(rapor)
print("\nKaydedildi:", DIZIN / "rapor.md")
if HIZLI:
    print("HIZLI mod: test kümesine dokunulmadı; bu sayılar sonuç değildir.")
