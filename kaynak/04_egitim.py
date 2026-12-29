# %% [markdown]
# # 04 - Uzmanların ve tüm veri modelinin eğitimi (en fazla 3 epoch)
# Önce `03_arama` (aynı `HIZLI` değeriyle) bitmiş ve `secim.json` oluşmuş olmalı.
#
# 1. Önce `EGITILECEK = "Pharmacology"`. Geliştirme kümesinde artış yoksa diğerleri başlamaz.
# 2. Artış varsa `Anatomy`, `Pathology`, `tum_veri_1`, `tum_veri_2` ayrı oturumlarda **paralel** çalışabilir.
#    `tum_veri_1` ve `tum_veri_2`, aramadaki en iyi iki öğrenme oranıdır.
#
# Her epoch ayrı kaydedilir ve geliştirme kümesinde ölçülür. Oturum koparsa aynı seçimle yeniden çalıştır.
# Temel model ve aramayla **aynı GPU türünü** kullan. Test kümesi bu defterde hiç okunmaz.

# %%
HIZLI = True  #@param {type:"boolean"}
EGITILECEK = "Pharmacology"  #@param ["Pharmacology", "Anatomy", "Pathology", "tum_veri_1", "tum_veri_2", "hepsi"]
ZORLA = False  #@param {type:"boolean"}

# %% [ortak]

# %% [ortak_egitim]

# %%
EPOCH = 3
ISLER = ["Pharmacology", "Anatomy", "Pathology", "tum_veri_1", "tum_veri_2"]

CIKTI = cikti_dizini(HIZLI)
EGITIM = CIKTI / "egitim"


def secim_oku():
    yol = CIKTI / "secim.json"
    if not yol.exists():
        raise RuntimeError("secim.json yok. 03_arama'da beş deneme de aynı HIZLI değeriyle bitmeli.")
    return json_oku(yol)


def dersler_icin(ad):
    return DERSLER if ad.startswith("tum_veri") else [ad]


def veriler(ad):
    """(eğitim kümesi, {ders: geliştirme kümesi})"""
    if ad.startswith("tum_veri"):
        egitim = veri_oku("tum_egitim", 300 if HIZLI else None)
    else:
        egitim = veri_oku(f"{ad}_egitim", 100 if HIZLI else None)
    return egitim, {d: veri_oku(f"{d}_gelistirme", 100 if HIZLI else None) for d in dersler_icin(ad)}


def olc(model, tok, gelistirme):
    r = {d: degerlendir(model, tok, ds) for d, ds in gelistirme.items()}
    dogru = [x for d in r.values() for x in d["dogru"]]
    return {"dogruluk": 100 * sum(dogru) / len(dogru), "soru": len(dogru),
            "dersler": {d: x["dogruluk"] for d, x in r.items()},
            "dogru": dogru, "tahmin": [x for d in r.values() for x in d["tahmin"]]}


def temel_dogruluk(ad):
    yol = CIKTI / "temel" / "sonuc.json"
    if not yol.exists():
        raise RuntimeError("Temel model sonucu yok. 02_temel_model'i aynı HIZLI değeriyle çalıştır.")
    temel = json_oku(yol)
    dogru = [x for d in dersler_icin(ad) for x in temel["dersler"][d]["dogru"]]
    return 100 * sum(dogru) / len(dogru), temel["gpu"]


def olcumler(dizin):
    return [json_oku(p) for p in sorted(dizin.glob("epoch_*/olcum.json"))]


class EpochBekcisi(TrainerCallback):
    """Her epoch sonunda eki kaydeder ve geliştirme kümesinde ölçer."""

    def __init__(self, dizin, tok, gelistirme, taban, kilit):
        self.dizin, self.tok, self.gelistirme, self.taban, self.kilit = dizin, tok, gelistirme, taban, kilit
        self.neden = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.kilit.yenile()
        if logs and "loss" in logs and not math.isfinite(logs["loss"]):
            self.neden = f"kayıp {logs['loss']} (adım {state.global_step})"
            control.should_training_stop = True

    # on_epoch_end değil: o, adım kaydından sonra çağrılır ve arada kopulursa epoch ölçümü kaybolur
    def on_step_end(self, args, state, control, model=None, **kwargs):
        adim = state.max_steps // EPOCH
        if state.global_step % adim or self.neden:
            return
        no = state.global_step // adim
        r = olc(model, self.tok, self.gelistirme)
        model.save_pretrained(str(self.dizin / f"epoch_{no}"))
        json_yaz(self.dizin / f"epoch_{no}" / "olcum.json", {"epoch": no, **r})
        self.kilit.yenile()
        print(f"Epoch {no}: %{r['dogruluk']:.1f} (temel %{self.taban:.1f})")
        if r["dogruluk"] < self.taban - SON_ESIK:
            control.should_training_stop = True


def en_iyi_epoch(liste, taban):
    """En iyiden en çok 1 puan geride olan en erken epoch. Hepsi temelin çok altındaysa None."""
    uygun = [o for o in liste if o["dogruluk"] >= taban - SON_ESIK]
    if not uygun:
        return None
    en_iyi = max(o["dogruluk"] for o in uygun)
    return min((o for o in uygun if en_iyi - o["dogruluk"] <= BERABERLIK + 1e-9), key=lambda o: o["epoch"])


def artis_kapisi():
    yol = EGITIM / "Pharmacology" / "sonuc.json"
    if not yol.exists():
        raise RuntimeError("Önce EGITILECEK = 'Pharmacology' bitmeli.")
    r = json_oku(yol)
    if not r["artis_var"]:
        mesaj = f"Pharmacology'de artış yok (%{r['dogruluk']} / temel %{r['temel']:.1f}). Devam etmeden birlikte bakalım."
        if not HIZLI:
            raise RuntimeError(mesaj)
        print("HIZLI mod, devam ediliyor:", mesaj)


def egit(ad):
    secim = secim_oku()
    beta = secim["beta"]
    lr = secim["tum_veri_lr_adaylari"][int(ad[-1]) - 1] if ad.startswith("tum_veri") else secim["lr"]
    dizin = EGITIM / ad
    ayar = {"lr": lr, "beta": beta, "epoch": EPOCH}

    if (dizin / "ayar.json").exists() and json_oku(dizin / "ayar.json") != ayar:
        raise RuntimeError(f"{dizin} farklı bir ayarla üretilmiş: {json_oku(dizin / 'ayar.json')}. Klasörü sil.")
    if (dizin / "sonuc.json").exists():
        print(f"{ad} zaten bitmiş, atlandı.")
        return json_oku(dizin / "sonuc.json")
    if ad != "Pharmacology":
        artis_kapisi()

    hw = donanim()
    taban, temel_gpu = temel_dogruluk(ad)
    if hw["gpu"] != temel_gpu:
        print(f"UYARI: temel model {temel_gpu} ile ölçüldü, bu oturum {hw['gpu']}. Aynı GPU türünü kullan.")
    kilit = Kilit(dizin, ZORLA)
    json_yaz(dizin / "ayar.json", ayar)
    print(f"== {ad}: lr={lr}, beta={beta}, {hw['gpu']}")

    egitim, gelistirme = veriler(ad)
    model, tok = model_yukle(hw)
    bekci = EpochBekcisi(dizin, tok, gelistirme, taban, kilit)
    egitici = DPOTrainer(model=model, args=dpo_ayari(dizin, lr, beta, EPOCH, hw, HIZLI),
                         train_dataset=egitim.select_columns(["prompt", "chosen", "rejected"]),
                         processing_class=tok, peft_config=lora_ayari(), callbacks=[bekci])
    tok.padding_side = "left"
    basla = time.time()
    # Önceki oturum "belirgin düşüş" ile durduysa yeniden eğitme
    if not any(o["dogruluk"] < taban - SON_ESIK for o in olcumler(dizin)):
        kayit = son_saglam_kayit(dizin / "kayitlar", hw)
        if kayit:
            print("Kaldığı yerden devam:", kayit)
        egitici.train(resume_from_checkpoint=kayit)

    liste = olcumler(dizin)
    iyi = en_iyi_epoch(liste, taban)
    sonuc = {"ad": ad, **ayar, "gpu": hw["gpu"], "temel": taban, "durduran": bekci.neden,
             "en_iyi_epoch": iyi and iyi["epoch"], "dogruluk": iyi and iyi["dogruluk"],
             "artis_var": bool(iyi) and iyi["dogruluk"] - taban > BERABERLIK,
             "epochlar": [{k: o[k] for k in ("epoch", "dogruluk", "dersler")} for o in liste],
             "dakika": round((time.time() - basla) / 60, 1),
             "kayip": [(k["step"], k["loss"]) for k in egitici.state.log_history if "loss" in k]}
    json_yaz(dizin / "sonuc.json", sonuc)  # en son yazılır: "bitti" işareti
    shutil.rmtree(dizin / "kayitlar", ignore_errors=True)
    kilit.birak()
    del egitici, model
    bellek_bosalt()
    return sonuc

# %%
for ad in (ISLER if EGITILECEK == "hepsi" else [EGITILECEK]):
    egit(ad)

# %% [markdown]
# ## Özet
# Drive'daki bitmiş eğitimleri okur. Beşi de bitince kullanılacak ekleri `secilen.json` dosyasına yazar.

# %%
bitmis = {ad: json_oku(EGITIM / ad / "sonuc.json") for ad in ISLER if (EGITIM / ad / "sonuc.json").exists()}

for ad, r in bitmis.items():
    seri = "  ".join(f"e{o['epoch']}: {o['dogruluk']:.1f}" for o in r["epochlar"])
    durum = f"en iyi epoch {r['en_iyi_epoch']}, temele göre {r['dogruluk'] - r['temel']:+.1f} puan" \
        if r["en_iyi_epoch"] else "BAŞARISIZ"
    print(f"{ad:13s} lr={r['lr']:.0e} temel %{r['temel']:.1f} | {seri} | {durum}" +
          (f" | {r['durduran']}" if r["durduran"] else ""))

if len(bitmis) == len(ISLER):
    tum = [r for ad, r in bitmis.items() if ad.startswith("tum_veri") and r["en_iyi_epoch"]]
    uzman = [bitmis[d] for d in DERSLER]
    if tum and all(r["en_iyi_epoch"] for r in uzman):
        en_iyi = max(r["dogruluk"] for r in tum)
        tum_iyi = min((r for r in tum if en_iyi - r["dogruluk"] <= BERABERLIK + 1e-9), key=lambda r: r["lr"])
        ekler = {r["ad"]: f"egitim/{r['ad']}/epoch_{r['en_iyi_epoch']}" for r in uzman}
        ekler["tum_veri"] = f"egitim/{tum_iyi['ad']}/epoch_{tum_iyi['en_iyi_epoch']}"
        json_yaz(CIKTI / "secilen.json", ekler)
        print("\nSeçilen ekler:", ekler)
    else:
        print("\nBazı modeller başarısız; secilen.json yazılmadı.")
else:
    print("\nHenüz bitmeyenler:", [ad for ad in ISLER if ad not in bitmis])
if HIZLI:
    print("HIZLI mod: bu sayılar yalnızca kodun çalıştığını gösterir.")
