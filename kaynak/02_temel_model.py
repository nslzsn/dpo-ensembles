# %% [markdown]
# # 02 - Temel modelin geliştirme kümesinde ölçümü
# GPU gerekir (T4 yeterli). Önce `HIZLI = True` ile dene, sorun yoksa `False` yapıp tekrar çalıştır.
#
# Şans düzeyi %25'tir. Sonuç buna yakınsa devam etme; format ve kod kontrol edilmeli.

# %%
HIZLI = True  #@param {type:"boolean"}

# %% [ortak]

# %%
hw = donanim()
print(hw)
cikti = cikti_dizini(HIZLI) / "temel"
model, tok = model_yukle(hw)
sonuc = {"gpu": hw["gpu"], "dtype": str(hw["dtype"]), "model": MODEL, "dersler": {}}
for d in DERSLER:
    ds = veri_oku(f"{d}_gelistirme", 100 if HIZLI else None)
    sonuc["dersler"][d] = degerlendir(model, tok, ds)
    r = sonuc["dersler"][d]
    print(f"{d:13s} doğruluk %{r['dogruluk']:.1f}  ({r['soru']} soru, harf kütlesi {r['harf_kutlesi']:.2f})")
toplam = [x for r in sonuc["dersler"].values() for x in r["dogru"]]
sonuc["toplam"] = 100 * sum(toplam) / len(toplam)
print(f"Toplam %{sonuc['toplam']:.1f}")
json_yaz(cikti / "sonuc.json", sonuc)

# %%
# Format kontrolü: model gerçekte ne üretiyor?
for o in veri_oku("Pharmacology_gelistirme", 3):
    metin = tok.apply_chat_template(o["prompt"], tokenize=False, add_generation_prompt=True)
    x = tok(metin, return_tensors="pt", add_special_tokens=False).to(model.device)
    y = model.generate(**x, max_new_tokens=30, do_sample=False, temperature=None, top_p=None, top_k=None)
    print("Doğru:", o["gold"], "| Model:", tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True))

if sonuc["toplam"] < 35:
    print("\nUYARI: sonuç şans düzeyine yakın. Aramaya geçmeden format ve kodu kontrol et.")
if min(r["harf_kutlesi"] for r in sonuc["dersler"].values()) < 0.5:
    print("\nUYARI: model çoğunlukla harfle başlamıyor. Format kontrol edilmeli.")
