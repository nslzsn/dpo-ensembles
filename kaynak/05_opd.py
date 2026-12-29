# %% [markdown]
# # 05 - OPD: üç uzmanı tek öğrencide birleştirme
# Önce `04_egitim` tam modda bitmiş olmalı (`tam/secilen.json`).
#
# - **Öğretmenler:** üç uzman (dondurulmuş). Sorunun dersi hangisiyse o öğretmen olur.
# - **Öğrenci:** temel modelden başlayan yeni bir LoRA. Cevabı kendisi üretir.
# - **Kayıp:** öğrencinin ürettiği tokenlarda reverse KL (öğrenci ‖ öğretmen). Kaynak: MOPD, arXiv 2606.30406.
#
# `HIZLI = True` da **gerçek uzmanları** kullanır, yalnızca ders başına 100 soruyla dener ve hızı ölçer.
# Test kümesi bu defterde hiç okunmaz.

# %%
HIZLI = True  #@param {type:"boolean"}
LR = 0.0001  #@param [0.00005, 0.0001, 0.0002] {type:"raw"}
ZORLA = False  #@param {type:"boolean"}

# %% [ortak]

# %% [ortak_egitim]

# %%
from peft import PeftModel
from transformers import get_scheduler

EPOCH = 3
PARTI = 8
EN_UZUN_CEVAP = 64
OGRENCI = "student"

ASIL = cikti_dizini(False)  # öğretmenler ve karşılaştırma değerleri her zaman tam moddan
CIKTI = cikti_dizini(HIZLI)
DIZIN = CIKTI / "opd" / f"lr_{LR:.0e}"


def yukle(hw):
    """Temel modeli bir kez yükler; üç uzman ve öğrenci aynı modelin ekleridir."""
    if not (ASIL / "secilen.json").exists():
        raise RuntimeError("tam/secilen.json yok. Önce 04_egitim tam modda bitmeli.")
    ekler = json_oku(ASIL / "secilen.json")
    temel, tok = model_yukle(hw)
    # Bellek tasarrufu: ara değerler geri yayılımda yeniden hesaplanır (yalnızca train() modunda devreye girer)
    temel.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = None
    for d in DERSLER:
        yol = str(ASIL / ekler[d])
        if model is None:
            model = PeftModel.from_pretrained(temel, yol, adapter_name=d)
        else:
            model.load_adapter(yol, adapter_name=d)
    torch.manual_seed(SEED)
    model.add_adapter(OGRENCI, lora_ayari())
    model.to(hw["cihaz"])
    return model, tok, ekler


def ogretmenleri_dogrula(model, tok, ekler):
    """Her uzman kendi dersinde 04'teki sonucunu vermeli; vermiyorsa ek yanlış yüklenmiştir."""
    for d in DERSLER:
        model.set_adapter(d)
        r = degerlendir(model, tok, veri_oku(f"{d}_gelistirme"))
        eski = json_oku(ASIL / ekler[d] / "olcum.json")["dersler"][d]
        print(f"Öğretmen {d:13s} %{r['dogruluk']:.1f}  (04'te %{eski:.1f})")
        if abs(r["dogruluk"] - eski) > 2:
            raise RuntimeError(f"{d} öğretmeni 04'teki sonucu vermiyor. Devam etme, birlikte bakalım.")


def partiler(epoch, adet):
    """Her parti tek derstendir (tek öğretmen). Sıra seed'e bağlıdır, devam ederken aynı kalır."""
    liste = []
    for d in DERSLER:
        ds = veri_oku(f"{d}_egitim", adet)
        sira = list(range(len(ds)))
        random.Random(f"{SEED}-{epoch}-{d}").shuffle(sira)
        liste += [(d, ds["prompt"][:], sira[i:i + PARTI]) for i in range(0, len(sira), PARTI)]
    random.Random(f"{SEED}-{epoch}").shuffle(liste)
    return liste


def opd_adimi(model, tok, hw, ders, promptlar):
    """Öğrenci cevap üretir, öğretmen puanlar, reverse KL döner."""
    metin = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in promptlar]
    x = tok(metin, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)

    model.set_adapter(OGRENCI)
    model.eval()
    with torch.no_grad():
        # Qwen'in varsayılan top_k / top_p / tekrar cezası kapatılır: öğrencinin kendi dağılımından örnekle
        y = model.generate(**x, max_new_tokens=EN_UZUN_CEVAP, do_sample=True, temperature=1.0, top_k=0,
                           top_p=1.0, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
    cevap = y[:, x.input_ids.shape[1]:]
    bitis = (cevap == tok.eos_token_id) | (cevap == tok.pad_token_id)
    cevap_maske = ((bitis.long().cumsum(1) - bitis.long()) == 0).long()  # ilk bitiş tokeni dahil

    girdi = torch.cat([x.input_ids, cevap], 1)
    maske = torch.cat([x.attention_mask, cevap_maske], 1)
    konum = (maske.cumsum(1) - 1).clamp(min=0)
    n = cevap.shape[1]

    def logitler():
        with torch.autocast(hw["cihaz"], dtype=hw["dtype"], enabled=hw["cihaz"] == "cuda"):
            z = model(input_ids=girdi, attention_mask=maske, position_ids=konum, use_cache=False,
                      logits_to_keep=n + 1).logits[:, :-1]  # i. cevap tokenini tahmin eden konumlar
        # Dolgu konumları atılır: sözlük büyük olduğu için bellekte çok yer tutar
        return z[cevap_maske.bool()].float().log_softmax(-1)

    model.set_adapter(ders)
    with torch.no_grad():
        ogretmen = logitler()
    model.set_adapter(OGRENCI)
    model.train()
    ogrenci = logitler()
    kl = (ogrenci.exp() * (ogrenci - ogretmen)).sum(-1)  # her gerçek cevap tokeni için bir değer
    uzunluk = cevap_maske.sum(1)
    # önce her cevabın kendi içinde ortalaması, sonra parti ortalaması
    return (kl / uzunluk.repeat_interleave(uzunluk)).sum() / len(uzunluk)


def torch_kaydet(veri, yol):
    gecici = yol.with_name(yol.name + ".tmp")
    torch.save(veri, gecici)
    os.replace(gecici, yol)


def egit_opd():
    if (DIZIN / "sonuc.json").exists():
        print("Bu ayar zaten bitmiş, atlandı.")
        return
    hw = donanim()
    kilit = Kilit(DIZIN, ZORLA)
    model, tok, ekler = yukle(hw)
    if not HIZLI:
        ogretmenleri_dogrula(model, tok, ekler)

    adet = 100 if HIZLI else None
    gelistirme = {d: veri_oku(f"{d}_gelistirme", adet) for d in DERSLER}
    model.set_adapter(OGRENCI)
    egitilen = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert egitilen and all(f".{OGRENCI}." in n for n in egitilen), "Yalnızca öğrenci eki eğitilmeli"
    for p in egitilen.values():
        p.data = p.data.float()

    adim_sayisi = len(partiler(1, adet))  # epoch başına
    opt = torch.optim.AdamW(egitilen.values(), lr=LR, weight_decay=0.0)
    plan = get_scheduler("linear", opt, num_warmup_steps=0, num_training_steps=adim_sayisi * EPOCH)
    olcek = torch.amp.GradScaler(hw["cihaz"], enabled=hw["fp16"])

    adim, kayiplar, neden = 0, [], None
    kayit = DIZIN / "kayit.pt"
    if kayit.exists():
        k = torch.load(kayit, map_location="cpu", weights_only=True)
        if k["fp16"] != hw["fp16"]:
            raise RuntimeError(f"Yarım kayıt başka GPU türünde alınmış. Aynı türe dön ya da {DIZIN} klasörünü sil.")
        with torch.no_grad():
            for n, p in egitilen.items():
                p.copy_(k["ek"][n])
        opt.load_state_dict(k["opt"])
        plan.load_state_dict(k["plan"])
        olcek.load_state_dict(k["olcek"])
        adim, kayiplar = k["adim"], k["kayiplar"]
        print("Kaldığı yerden devam, adım", adim)

    basla, ilk_adim = time.time(), adim
    ara = 5 if HIZLI else 50
    for epoch in range(adim // adim_sayisi + 1, EPOCH + 1):
        for i, (ders, promptlar, secim) in enumerate(partiler(epoch, adet)):
            if i < adim - (epoch - 1) * adim_sayisi:
                continue
            torch.manual_seed(SEED * 100000 + adim)  # devam edilse de aynı örnekleme
            kayip = opd_adimi(model, tok, hw, ders, [promptlar[j] for j in secim])
            if not torch.isfinite(kayip):
                neden = f"kayıp {kayip.item()} (adım {adim})"
                break
            olcek.scale(kayip).backward()
            olcek.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(egitilen.values(), 1.0)
            olcek.step(opt)
            olcek.update()
            opt.zero_grad(set_to_none=True)
            plan.step()
            adim += 1
            kayiplar.append(kayip.item())
            if adim % (2 if HIZLI else 25) == 0:
                hiz = (time.time() - basla) / (adim - ilk_adim)
                kalan = hiz * (adim_sayisi * EPOCH - adim) / 60
                bellek = f"  tepe bellek {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if hw["cihaz"] == "cuda" else ""
                print(f"adım {adim}/{adim_sayisi * EPOCH}  KL {sum(kayiplar[-25:]) / len(kayiplar[-25:]):.4f}{bellek}"
                      f"  {hiz:.2f} sn/adım  kalan eğitim ~{kalan:.0f} dk (ölçümler hariç)")
                kilit.yenile()

            if adim == epoch * adim_sayisi:  # ölçüm, devam kaydından önce
                model.set_adapter(OGRENCI)
                r = olc(model, tok, gelistirme)
                model.save_pretrained(str(DIZIN / f"epoch_{epoch}"), selected_adapters=[OGRENCI])
                json_yaz(DIZIN / f"epoch_{epoch}" / "olcum.json", {"epoch": epoch, **r})
                print(f"Epoch {epoch}: öğrenci %{r['dogruluk']:.1f}  {r['dersler']}")
                model.set_adapter(OGRENCI)
            if adim % ara == 0 or adim == epoch * adim_sayisi:
                torch_kaydet({"ek": {n: p.detach().cpu() for n, p in egitilen.items()}, "opt": opt.state_dict(),
                              "plan": plan.state_dict(), "olcek": olcek.state_dict(), "adim": adim,
                              "kayiplar": kayiplar, "fp16": hw["fp16"]}, kayit)
        if neden:
            break

    liste = [json_oku(p) for p in sorted(DIZIN.glob("epoch_*/olcum.json"))]
    taban = json_oku(ASIL / "temel" / "sonuc.json")["toplam"]
    iyi = en_iyi_epoch(liste, 0)
    json_yaz(DIZIN / "sonuc.json", {
        "lr": LR, "gpu": hw["gpu"], "durduran": neden, "temel": taban,
        "en_iyi_epoch": iyi and iyi["epoch"], "dogruluk": iyi and iyi["dogruluk"],
        "epochlar": [{k: o[k] for k in ("epoch", "dogruluk", "dersler")} for o in liste],
        "dakika": round((time.time() - basla) / 60, 1), "kayip": kayiplar})
    kayit.unlink(missing_ok=True)
    kilit.birak()


# 04'teki ölçüm ve epoch seçimi aynen kullanılır
def olc(model, tok, gelistirme):
    r = {d: degerlendir(model, tok, ds) for d, ds in gelistirme.items()}
    dogru = [x for d in r.values() for x in d["dogru"]]
    return {"dogruluk": 100 * sum(dogru) / len(dogru), "soru": len(dogru),
            "dersler": {d: x["dogruluk"] for d, x in r.items()},
            "dogru": dogru, "tahmin": [x for d in r.values() for x in d["tahmin"]]}


def en_iyi_epoch(liste, taban):
    """En iyiden en çok 1 puan geride olan en erken epoch."""
    uygun = [o for o in liste if o["dogruluk"] >= taban - SON_ESIK]
    if not uygun:
        return None
    en_iyi = max(o["dogruluk"] for o in uygun)
    return min((o for o in uygun if en_iyi - o["dogruluk"] <= BERABERLIK + 1e-9), key=lambda o: o["epoch"])

# %%
egit_opd()
bellek_bosalt()

# %% [markdown]
# ## Karşılaştırma (geliştirme kümesi)

# %%
if HIZLI:
    print("HIZLI mod: öğrenci yalnızca 300 soru gördü. Sayılar sonuç değildir.")
elif (DIZIN / "sonuc.json").exists():
    ekler = json_oku(ASIL / "secilen.json")
    temel = json_oku(ASIL / "temel" / "sonuc.json")
    tum = json_oku(ASIL / ekler["tum_veri"] / "olcum.json")
    r = json_oku(DIZIN / "sonuc.json")
    ogr = next(e for e in r["epochlar"] if e["epoch"] == r["en_iyi_epoch"])
    satirlar = {
        "temel": {d: temel["dersler"][d]["dogruluk"] for d in DERSLER},
        "uzman (kendi dersi)": {d: json_oku(ASIL / ekler[d] / "olcum.json")["dersler"][d] for d in DERSLER},
        "tum veri": tum["dersler"],
        "OPD ogrenci": ogr["dersler"],
    }
    print(f"{'model':22s}" + "".join(f"{d:>14s}" for d in DERSLER) + f"{'ortalama':>10s}")
    for ad, s in satirlar.items():
        print(f"{ad:22s}" + "".join(f"{s[d]:14.1f}" for d in DERSLER) + f"{sum(s.values()) / 3:10.1f}")
