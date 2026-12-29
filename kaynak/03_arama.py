# %% [markdown]
# # 03 - Parametre araması (yalnızca Pharmacology, 1 epoch)
# Önce `01_veri` ve `02_temel_model` (aynı `HIZLI` değeriyle) çalışmış olmalı.
#
# **Paralel çalıştırma:** defteri 4 sekmede/oturumda aç, her birinde farklı bir `DENEME` seç
# (`lr_1e-5`, `lr_5e-5`, `lr_1e-4`, `lr_2e-4`). Dördü bitince bir oturumda `beta_0.3` çalıştır.
# `hepsi` seçeneği beşini tek oturumda sırayla yapar.
#
# Oturum koparsa aynı `DENEME` ile yeniden çalıştır: kaldığı yerden devam eder. Biten deneme atlanır.
# Karşılaştırma adil olsun diye bütün denemeleri **aynı GPU türünde** çalıştır.
#
# Test kümesi bu defterde hiç okunmaz.

# %%
HIZLI = True  #@param {type:"boolean"}
DENEME = "lr_1e-5"  #@param ["lr_1e-5", "lr_5e-5", "lr_1e-4", "lr_2e-4", "beta_0.3", "hepsi"]
ZORLA = False  #@param {type:"boolean"}

# %% [ortak]

# %% [ortak_egitim]

# %%
LR_DENEMELERI = {"lr_1e-5": 1e-5, "lr_5e-5": 5e-5, "lr_1e-4": 1e-4, "lr_2e-4": 2e-4}
UZMAN = "Pharmacology"
ARA_ESIK = 10.0       # epoch ortasında temelin bu kadar altı: durdur (küçük örnek, geniş eşik)
ARA_SORU = 200

CIKTI = cikti_dizini(HIZLI)
ARAMA = CIKTI / "arama"


class Bekci(TrainerCallback):
    """Kayıp nan olursa ya da doğruluk belirgin düşerse denemeyi durdurur."""

    def __init__(self, tok, ara_ds, taban, kilit):
        self.tok, self.ara_ds, self.taban, self.kilit = tok, ara_ds, taban, kilit
        self.neden = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.kilit.yenile()
        if logs and "loss" in logs and not math.isfinite(logs["loss"]):
            self.neden = f"kayıp {logs['loss']} (adım {state.global_step})"
            control.should_training_stop = True

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == state.max_steps // 2:
            r = degerlendir(model, self.tok, self.ara_ds)
            print(f"Ara ölçüm: %{r['dogruluk']:.1f} (temel %{self.taban:.1f}, {r['soru']} soru)")
            if r["dogruluk"] < self.taban - ARA_ESIK:
                self.neden = f"ara ölçüm %{r['dogruluk']:.1f}, temel %{self.taban:.1f}"
                control.should_training_stop = True


def temel_sonuc():
    yol = CIKTI / "temel" / "sonuc.json"
    if not yol.exists():
        raise RuntimeError("Temel model sonucu yok. 02_temel_model'i aynı HIZLI değeriyle çalıştır.")
    return json_oku(yol)["dersler"][UZMAN]


def calistir(ad, lr, beta):
    dizin = ARAMA / ad
    if (dizin / "sonuc.json").exists():
        r = json_oku(dizin / "sonuc.json")
        if (r["lr"], r["beta"]) == (lr, beta):
            print(f"{ad} zaten bitmiş, atlandı.")
            return r
        raise RuntimeError(f"{dizin} farklı bir ayarla (lr={r['lr']}, beta={r['beta']}) üretilmiş. Klasörü sil.")

    hw = donanim()
    taban = temel_sonuc()
    kilit = Kilit(dizin, ZORLA)
    print(f"== {ad}: lr={lr}, beta={beta}, {hw['gpu']}")

    egitim = veri_oku(f"{UZMAN}_egitim", 100 if HIZLI else None)
    gelistirme = veri_oku(f"{UZMAN}_gelistirme", 100 if HIZLI else None)
    ara_ds = gelistirme.select(range(min(ARA_SORU, len(gelistirme))))
    ara_taban = 100 * sum(taban["dogru"][:len(ara_ds)]) / len(ara_ds)

    model, tok = model_yukle(hw)
    args = dpo_ayari(dizin, lr, beta, 1, hw, HIZLI)
    bekci = Bekci(tok, ara_ds, ara_taban, kilit)
    egitici = DPOTrainer(model=model, args=args, train_dataset=egitim.select_columns(["prompt", "chosen", "rejected"]),
                         processing_class=tok, peft_config=lora_ayari(), callbacks=[bekci])
    tok.padding_side = "left"
    kayit = son_saglam_kayit(dizin / "kayitlar", hw)
    if kayit:
        print("Kaldığı yerden devam:", kayit)
    basla = time.time()
    egitici.train(resume_from_checkpoint=kayit)

    r = degerlendir(egitici.model, tok, gelistirme)
    neden = bekci.neden
    if neden is None and r["dogruluk"] < taban["dogruluk"] - SON_ESIK:
        neden = f"son doğruluk temelin {SON_ESIK} puandan fazla altında"
    sonuc = {"ad": ad, "lr": lr, "beta": beta, "basarisiz": neden, "dogruluk": r["dogruluk"],
             "temel": taban["dogruluk"], "soru": r["soru"], "harf_kutlesi": r["harf_kutlesi"],
             "gpu": hw["gpu"], "dakika": round((time.time() - basla) / 60, 1),
             "tahmin": r["tahmin"], "dogru": r["dogru"],
             "kayip": [(k["step"], k["loss"]) for k in egitici.state.log_history if "loss" in k]}
    egitici.save_model(str(dizin / "adapter"))
    json_yaz(dizin / "sonuc.json", sonuc)  # en son yazılır: "bitti" işareti
    shutil.rmtree(dizin / "kayitlar", ignore_errors=True)
    kilit.birak()
    del egitici, model
    bellek_bosalt()
    print(f"{ad}: %{r['dogruluk']:.1f} (temel %{taban['dogruluk']:.1f})" + (f" BAŞARISIZ: {neden}" if neden else ""))
    return sonuc


def sec(sonuclar):
    """Başarılı denemeler içinde en iyiden en çok 1 puan geride olanlardan lr'si en düşük olanı seçer."""
    uygun = [r for r in sonuclar if not r["basarisiz"]]
    if not uygun:
        return None
    en_iyi = max(r["dogruluk"] for r in uygun)
    return min((r for r in uygun if en_iyi - r["dogruluk"] <= BERABERLIK + 1e-9), key=lambda r: r["lr"])


def lr_sonuclari():
    return [json_oku(ARAMA / ad / "sonuc.json") for ad in LR_DENEMELERI if (ARAMA / ad / "sonuc.json").exists()]


def beta_denemesi():
    eksik = [ad for ad in LR_DENEMELERI if not (ARAMA / ad / "sonuc.json").exists()]
    if eksik:
        raise RuntimeError(f"Önce bu denemeler bitmeli: {eksik}")
    en_iyi = sec(lr_sonuclari())
    if en_iyi is None:
        raise RuntimeError("Dört öğrenme oranı da başarısız. Beta denemeden önce sonuçları birlikte inceleyelim.")
    return calistir("beta_0.3", en_iyi["lr"], 0.3)

# %%
if DENEME in LR_DENEMELERI:
    calistir(DENEME, LR_DENEMELERI[DENEME], 0.1)
elif DENEME == "beta_0.3":
    beta_denemesi()
else:
    for ad, lr in LR_DENEMELERI.items():
        calistir(ad, lr, 0.1)
    beta_denemesi()

# %% [markdown]
# ## Özet ve seçim
# Bu hücre Drive'daki bitmiş denemeleri okur. Paralel oturumların dosyaları birkaç dakika geç görünebilir.

# %%
hepsi = lr_sonuclari()
beta_yolu = ARAMA / "beta_0.3" / "sonuc.json"
beta_sonuc = json_oku(beta_yolu) if beta_yolu.exists() else None

print(f"{'deneme':10s} {'lr':>7s} {'beta':>5s} {'doğruluk':>9s} {'temel':>6s}  durum")
for r in hepsi + ([beta_sonuc] if beta_sonuc else []):
    print(f"{r['ad']:10s} {r['lr']:7.0e} {r['beta']:5.1f} {r['dogruluk']:8.1f}% {r['temel']:5.1f}%  {r['basarisiz'] or 'tamam'}")

if len(hepsi) == len(LR_DENEMELERI) and beta_sonuc and sec(hepsi):
    secilen = sec(hepsi)
    # beta=0.3 ancak 1 puandan fazla iyiyse alınır; beraberlikte başlangıç ayarı korunur
    if not beta_sonuc["basarisiz"] and beta_sonuc["dogruluk"] - secilen["dogruluk"] > BERABERLIK:
        secilen = beta_sonuc
    ilk = sec(hepsi)
    ikinci = sec([r for r in hepsi if r["lr"] != ilk["lr"]])
    json_yaz(CIKTI / "secim.json", {
        "lr": secilen["lr"], "beta": secilen["beta"], "dogruluk": secilen["dogruluk"], "temel": secilen["temel"],
        "tum_veri_lr_adaylari": [r["lr"] for r in (ilk, ikinci) if r],
    })
    print("\nSeçim:", json_oku(CIKTI / "secim.json"))
    print("Temele göre artış:", round(secilen["dogruluk"] - secilen["temel"], 1), "puan")
else:
    print("\nSeçim için beş denemenin de bitmesi gerekiyor.")
if HIZLI:
    print("\nHIZLI mod: bu sayılar yalnızca kodun çalıştığını gösterir, sonuç olarak kullanma.")
