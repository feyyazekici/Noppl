<div align="center">

# 🫥 Noppl

### Tek RGB Kamerada Nedensel, Parlama-Korumalı ve Gölge-Bastırmalı CPU-Gerçek Zamanlı Azaltılmış Gerçeklik (Diminished Reality) Motoru
*Zero-Depth, Glare-Compensated, Identity-Locked, Shadow-Suppressed Real-Time Causal Diminished Reality Engine on Commodity CPU*

[![License](https://img.shields.io/badge/License-Apache%202.0-2563eb.svg)](LICENSE)
[![CPU FPS](https://img.shields.io/badge/Ryzen%205%205600X%20CPU-20.0%20--%2044.6%20FPS-16a34a.svg)](#benchmarks-tr)
[![Ablation PSNR](https://img.shields.io/badge/Ablation%20PSNR-51.31%20dB%20(%2B18.62%20dB)-7c3aed.svg)](#ablation-tr)
[![Shadow ROI](https://img.shields.io/badge/Shadow--ROI%20PSNR-40.53%20dB%20(%2B25.47%20dB)-0ea5e9.svg)](#ablation-tr)
[![CCTV Flicker](https://img.shields.io/badge/CCTV%20Flicker-3.7x%20Lower%20vs%20MI--GAN-059669.svg)](#cctv-tr)
[![Colab L4](https://img.shields.io/badge/Colab%20L4-DAVIS--2017%20Notebook-f97316.svg)](benchmarks/Noppl_Colab_L4_DAVIS.ipynb)

**Geliştirici / Author:** Abdullah Feyyaz Ekici

[**🇹🇷 Türkçe Dokümantasyon**](#tr-docs) • [**🇬🇧 English Documentation**](#en-docs) • [**📚 Literatür Karşılaştırması**](#sota-tr) • [**📐 Matematiksel Model**](#math-tr) • [**📊 Deneysel Sonuçlar**](#ablation-tr) • [**🚀 Kurulum**](#quickstart-tr)

<br />

<img src="assets/noppl_retail_demo.gif" alt="Noppl Gerçek ABD Mağaza CCTV Demosu (Ryzen 5 5600X CPU)" width="94%" />

*Harici GPU olmadan yalnızca **AMD Ryzen 5 5600X CPU** üzerinde gerçek zamanlı nedensel kişi silme (`17,4–20,0 FPS` uçtan uca; ortalama `9,04` eşzamanlı kişi + gölgeleri + uzak/karanlık merdiven çalışanı silinir; **gelecek kareye sıfır bakış**).*

</div>

---

<a id="tr-docs"></a>

# 🇹🇷 Türkçe Dokümantasyon

## 1. Problem Tanımı ve Bilimsel Konumlandırma

Canlı video akışlarında insanları ve çevreye bıraktıkları fiziksel izleri gerçek zamanlı silmek (*Causal Diminished Reality / Live Video Object Removal*), üç temel engelin aynı anda çözülmesini gerektirir:

1. **Nedensellik (*Strict Causality*):** **E2FGVI (CVPR 2022)**, **ProPainter (ICCV 2023)** ve **DiffuEraser (2025)** gibi yüksek doğruluklu video doldurma modelleri **çevrimdışı (non-causal)** çalışır; gelecek kareleri (`t + 1 .. t + N`) görmeden akış tamamlama ve zamansal dikkat kuramadıkları için canlı webcam / CCTV akışlarında doğrudan kullanılamazlar.
2. **CPU Üzerinde Hesaplama ve Titreme Duvarı:** Hafif tek-kare ağlarını (**MI-GAN ONNX**, ICCV 2023) doğrudan kare-kare çalıştırmak, tüketici sınıfı 6-çekirdekli CPU'da **~563 ms/kare (`1,8 FPS`)** gecikmeye yol açarken dokuların her kare yeniden sentezlenmesi nedeniyle ağır zamansal titreşime ($E_{\text{warp}}$) sebep olur. Klasik difüzyon doldurucular (**Telea 2004**, **Navier-Stokes 2001**) hızlı olsa da büyük kişi deliklerinde arka plan dokusunu ağır biçimde bulanıklaştırır (`15–16 dB Hole-ROI PSNR`).
3. **Fiziksel Yan Etkiler ve Kimlik Kontrolü:** Yalnızca segmentasyon maskesini silmek, kişinin zemine düşürdüğü **gölgeyi**, elinde tuttuğu **telefon/bardağı** sahnede asılı bırakır ve yüksek dinamik aralıklı lense vuran ışık parlamalarında (*veiling glare* + otomatik pozlama kayması) parlak eklem dikişleri üretir.

**Noppl**, derinlik sensörü (**ZED 2i** vb.) veya harici GPU gerektirmeden tek RGB kamerada **nedensel temiz-zemin belleğini**, **parlama-korumalı afin ışık eşleştirmeyi**, **CIE-LAB gölge bastırmayı** ve **engelsiz asenkron soğuk-başlangıç `MI-GAN` desteğini** tek bir `20–44,6 FPS` CPU boru hattında birleştirir.

---

<a id="sota-tr"></a>

## 2. Güncel Literatür Karşılaştırması (2022–2026)

| Yöntem | Yayın / Yıl | Nedensel Canlı Akış (`0` Gelecek Kare) | Hedef Donanım | Gölge & Elde Tutulan Nesne | Kimlik Kilidi (`KEEP_HOST` / Seçici) | Baskın Kullanım Rejimi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **E2FGVI** *(Li et al.)* | CVPR 2022 | ❌ Çevrimdışı | GPU VRAM | ❌ | ❌ | Çevrimdışı yüksek kaliteli video düzenleme |
| **ProPainter** *(Zhou et al.)* | ICCV 2023 | ❌ Çevrimdışı | GPU VRAM | ❌ | ❌ | Çevrimdışı genel video nesne silme |
| **MI-GAN** *(Sargsyan et al.)* | ICCV 2023 | ✅ Kare-kare | Mobil GPU / GPU *(CPU `1,8 FPS`)* | ❌ | ❌ | Tek-kare hızlı görüntü tamamlama |
| **Online Memory VIT** *(Thiry et al.)* | CVPR 2024 | ✅ Çevrimiçi (`>20 FPS`) | GPU | ❌ | ❌ | Hareketli kamera canlı GPU video akışı |
| **DiffuEraser** *(Li et al.)* | arXiv 2025 | ❌ Çevrimdışı | Yüksek VRAM GPU | ❌ | ❌ | Difüzyon tabanlı yüksek doku sentezi |
| **Real-Time DR Privacy** *(Fane et al.)* | arXiv 2025 | ✅ Çevrimiçi (`>20 FPS @ 720p`) | GPU + **ZED 2i Derinlik** | ❌ | ⚠️ Sabit kategori | Stereo derinlik kameralı MR toplantı gizliliği |
| **Noppl (Bu Çalışma)** | **2026** | ✅ **Tam Nedensel** | **Tek RGB + CPU (`28,5 FPS` / boş `44,6 FPS`)** | ✅ **CIE-LAB + COCO** | ✅ **`KEEP_HOST` + Tıkla-Yok Et** | **Sabit/yavaş RGB kamera (CCTV, toplantı, masaüstü)** |

> **Ödünleşim ve Kapsam Notu:** **ProPainter**, **DiffuEraser** ve **Online Memory VIT** hızlı pan yapan elde taşınan çekimlerde daha yüksek dinamik tamamlama başarısına sahiptir; **Noppl** ise sabit veya hafif sarsıntılı kameralarda GPU/derinlik sensörü olmadan **sıfır dokusal hayaletlenme**, **gölge temizliği** ve **10×–16× daha düşük CPU maliyeti** sunar.

---

<a id="math-tr"></a>

## 3. Matematiksel Formülasyon ve Mimari

```mermaid
flowchart LR
    A["Canlı RGB Akışı\n(Webcam / CCTV / Video)"] --> B["YOLO11n-seg ONNX (384x384)\n+ Kare-0 Çift Üst-Karo + Amortize Denetim"]
    B --> C["PersonTracker & Sabit-Kişi Kalıcılığı\n(IoU + HS Re-ID + MAD < 22 Doğrulama)\nERASE_ALL | KEEP_HOST | SELECTIVE"]
    C --> D["CausalBackgroundMemory\n(Kararlılık Rampası + Anti-Bake Arındırma)\n+ Afin Pozlama & Parlama Modeli (a*B + b)"]
    D --> E["Tek Geçişli 0.35x CIE-LAB Gölge\n+ 8-Bağlılık Elde Tutulan Nesne Taşması"]
    D -. "Yalnızca Görülmemiş Deliğin Temiz Bağlamı" .-> F["AsyncMIGANWorker\n(Engelsiz Tek-İplikçi Prior\nmigan_pipeline_v2.onnx)"]
    E & F --> G["C++ copyTo + İnce Kenar Harmanlama\n(Feathered ROI Composite)"]
    G --> H["Çıkış Akışı\n(OpenCV HUD + pyvirtualcam + MP4)"]
```

### 3.1 Kararlılık-Doğrulamalı Nedensel Zemin Belleği ve Anti-Bake Arındırma
Her $t$ karesinde segmentasyon + takip maskesi dışı ($M_t^{\text{fg}}(p) = 0$) geçerli arka plan kabul edilir. Dolu sahnelerde anlık tespit kaçırmalarının arka plan belleğini kirletmesini (*premature clean-plate baking*) önlemek için yeni açılan piksellerin güven skoru $c_t(p) \in [0, 1]$ hemen $c_{\min} = 0.35$ üstüne çıkarılmaz; zamansal parlaklık değişimi $|I_t(p) - B_{t-1}(p)|_1 < 20$ koşuluyla kademeli artar:

$$c_t(p) = \begin{cases} 0.08 & c_{t-1}(p) < 0.05 \text{ ve } M_t^{\text{fg}}(p)=0 \text{ (yeni keşif)} \\ \min(1, c_{t-1}(p) + 0.06) & \|I_t(p) - B_{t-1}(p)\|_{\text{gray}} < 20 \\ 0.96 \cdot c_{t-1}(p) & c_{t-1}(p) \ge 0.35 \text{ ve yüksek fark (sabit kalabalık koruması)} \end{cases}$$

Ayrıca yerleşik ($t_{\text{age}} \ge 5$) hareketsiz bir kişide öğrenilmiş zemin ile gözlem farkı $\mu_{\Delta} < 18$ ve $\text{medyan}(\Delta) < 14$ çıkarsa `purge_contaminated_mask()` ilgili bölgede $c_t(p) \leftarrow 0$ yaparak pikseli asenkron `MI-GAN` onarımına devreder.

### 3.2 Kol-Korumalı, Patlamış-Işık Hariç Afin Pozlama ve Lens Parlaması Telafisi
Otomatik pozlama değişimleri ($\alpha$) ile lense vuran ışığın oluşturduğu toplamsal sütlü parlamayı (*veiling glare* $\beta$) aynı anda dengelemek için, silinen kişiden $26\text{ px}$ dışarıda ve doymamış piksellerden oluşan referans kümesi $\Omega_{\text{ref}} = \{ p \notin \text{dilate}(M_t, 26) \land c_t(p)\ge 0.35 \land 18 < Y_t(p) < 235 \}$ üzerinde kanal bazlı sağlam doğrusal eşleştirme kestirilir:

$$\hat{B}_t(p) = \mathbf{a}_t \odot B_t(p) + \mathbf{b}_t, \qquad a_c = \operatorname{clip}\!\left(\frac{\sigma_{\text{cur},c} + 4}{\sigma_{\text{bg},c} + 4},\, 0.72,\, 1.45\right), \quad b_c = \mu_{\text{cur},c} - a_c\,\mu_{\text{bg},c}$$

Yüksek sıçramalarda adaptif EMA katsayısı $\alpha_{\text{ema}} \in \{0.25, 0.85\}$ ile 1–2 karede tepki verilir.

### 3.3 Parlama-Korumalı CIE-LAB Dökülen Gölge ve Optik Akış Kararlılık Ölçütü
Horprasert (1999) ve Cucchiara (2003) renk değişmezliği CIE-LAB uzayında patlamış ışıklar ($Y < 235$) dışlanarak $0.35\times$ ölçekli tek geçişte uygulanır:

$$\mathcal{S}(p) = \mathbb{I}\!\left( 0.38 \le \frac{L_t(p)}{L_{\hat{B}}(p)} \le 0.90 \;\land\; \sqrt{(a_t - a_{\hat{B}})^2 + (b_t - b_{\hat{B}})^2} < 11 \right)$$

Zamansal titreme, iki ardışık kare arasında gerçek optik akış $F_{t-1 \to t}$ ile bükme hatası üzerinden ölçülür:

$$E_{\text{warp}} = \frac{10^3}{|\Omega|} \sum_{p \in \Omega} \left\| \frac{\mathcal{W}(\hat{I}_{t-1}, F_{t-1\to t})(p) - \hat{I}_t(p)}{255} \right\|_2^2$$

---

<a id="ablation-tr"></a>

## 4. Deneysel Sonuçlar (`AMD Ryzen 5 5600X` CPU)

<p align="center">
  <img src="assets/noppl_benchmark_figure.png" alt="Noppl Pareto Sınırı, Ablasyon Merdiveni ve Gerçek CCTV Kıyaslama Grafiği (300 DPI)" width="98%" />
</p>

### Tablo 1 — Kontrollü 7-Varyantlı Ablasyon ve Klasik/Derin Taban Karşılaştırması
*Ayar: `640×480` çok-dokulu iç mekan sekansı (`t = 12..25`), `±%14` sinüzoidal pozlama kayması + fiziksel dökülen gölge ([`eval_ablation.py`](benchmarks/eval_ablation.py) / [`results_5600x.json`](benchmarks/results_5600x.json)). Tüm süreler `YOLO11n-seg` (`19,63 ms`) dahil uçtan uca CPU gecikmesidir.*

| Yöntem / Varyant | Tam PSNR (dB) ↑ | Kişi-ROI PSNR (dB) ↑ | Gölge-ROI PSNR (dB) ↑ | SSIM ↑ | $E_{\text{warp}}\times 10^3$ ↓ | Çekirdek (ms) ↓ | Uçtan Uca (ms / FPS) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Telea (2004)** | `27,55` | `15,36` | `15,07` | `0,9754` | `1,515` | `15,07 ms` | `34,70 ms` (`28,8 FPS`) |
| **OpenCV Navier-Stokes (2001)** | `28,09` | `16,05` | `15,07` | `0,9759` | `1,428` | `14,02 ms` | `33,65 ms` (`29,7 FPS`) |
| **MI-GAN ONNX (ICCV 2023)** | `32,69` | `23,90` | `15,06` | `0,9873` | `0,493` | `543,33 ms` | `562,96 ms` (`1,8 FPS`) |
| Noppl *(Yalnızca Nedensel Bellek)* | `32,04` | `24,75` | `15,70` | `0,9911` | `0,421` | `6,97 ms` | `26,60 ms` (`37,6 FPS`) |
| Noppl *(+ Afin Pozlama / Parlama)* | `35,91` | **`40,63`** | `15,71` | `0,9955` | `0,268` | `10,62 ms` | `30,25 ms` (`33,1 FPS`) |
| Noppl *(+ CIE-LAB Gölge & Kenar)* | **`51,31`** | **`40,63`** | **`40,53`** | **`0,9993`** | **`0,167`** | `13,56 ms` | `33,19 ms` (`30,1 FPS`) |
| **Noppl Full *(+ Async MI-GAN)*** | **`51,31`** | **`40,63`** | **`40,53`** | **`0,9993`** | **`0,167`** | **`15,44 ms`** | **`35,07 ms` (`28,5 FPS`)** *(boş `44,6 FPS`, **`16,1×`**)* |

<p align="center">
  <img src="assets/noppl_ablation_demo.gif" alt="Noppl Kontrollü Ablasyon Kıyaslama Demosu" width="84%" />
</p>

<a id="cctv-tr"></a>

### Tablo 2 — Gerçek Dünya ABD Mağaza CCTV Kıyaslaması (Referanssız, Özdeş Maskeler Üzerinde)
*Ayar: `E43A inside the Retail store in USA #2.mp4` (`640×360`), `540` kare nedensel ısınma sonrası ardışık `30` kare üzerinde tüm yöntemlere özdeş segmentasyon maskeleri verilerek ölçülmüştür ([`eval_cctv_baselines.py`](benchmarks/eval_cctv_baselines.py) / [`cctv_baselines_5600x.json`](benchmarks/cctv_baselines_5600x.json)). Uzun klip profilinde ortalama **`9,04` kişi/kare**, **`17,4 FPS`** ([`retail_cctv_5600x.json`](benchmarks/retail_cctv_5600x.json)).*

| Yöntem | Maske İçi Titreme $E_{\text{warp}}^{\text{hole}}\times 10^3$ ↓ | Tam Kare $E_{\text{warp}}^{\text{full}}\times 10^3$ ↓ | Maske İçi $\text{MAD}_t$ ↓ | Sınır Gradyanı *(keskinlik)* | Çekirdek (ms) ↓ | Uçtan Uca (`ms` / `FPS`) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Telea (2004)** | `11,289` | `2,677` | `9,90` | `84,02` *(bulanıklaşma)* | `29,57 ms` | `60,19 ms` (`16,6 FPS`) |
| **OpenCV Navier-Stokes (2001)** | `10,912` | `2,578` | `9,94` | `86,73` *(bulanıklaşma)* | `31,72 ms` | `62,34 ms` (`16,0 FPS`) |
| **MI-GAN ONNX (ICCV 2023)** | `18,616` | `4,310` | `15,95` | `112,54` | `488,09 ms` | `518,71 ms` (`1,9 FPS`) |
| **Noppl (Causal CPU Engine)** | **`5,018`** *(**`3,7×`** daha düşük)* | **`1,143`** | **`0,79`** *(**`20,2×`** daha stabil)* | **`123,58`** *(yüksek raf doku keskinliği)* | **`19,31 ms`** | **`49,93 ms` (`20,0 FPS`, `10,4×`)** |

> **Geçerlilik ve Yöntem Notu:** `Telea` ve `Navier-Stokes` yöntemlerinin daha düşük `Sınır Gradyanı` göstermesi dikiş kalitesinden değil, pikselleri çevre ortalamasına yayarak mağaza raflarındaki yüksek frekanslı ürün etiketlerini silip bulanıklaştırmasından kaynaklanır (`Hole-ROI PSNR: 15–16 dB`). **DAVIS-2017** hareketli kamera sekansları için [`benchmarks/Noppl_Colab_L4_DAVIS.ipynb`](benchmarks/Noppl_Colab_L4_DAVIS.ipynb) defterini GPU üzerinde çalıştırabilirsiniz.

---

<a id="benchmarks-tr"></a>

## 5. Depo Yapısı ve Tekrarlanabilirlik

```text
Noppl/
├── assets/
│   ├── noppl_benchmark_figure.png               # 300-DPI 3-panelli CVPR tarzı kıyaslama grafiği
│   ├── noppl_retail_demo.gif                    # ABD Mağaza CCTV (E43A) demo GIF'i
│   └── noppl_ablation_demo.gif                  # Kontrollü pozlama + gölge ablasyon demosu
├── benchmarks/
│   ├── eval_ablation.py                         # 7-varyantlı PSNR/Hole-PSNR/Shadow-PSNR/E_warp/FPS
│   ├── eval_cctv_baselines.py                   # Gerçek CCTV referanssız Telea/NS/MI-GAN/Noppl kıyası
│   ├── plot_figures.py                          # JSON çıktılarından 300-DPI yayın figürü üretici
│   ├── make_retail_demo.py                      # Gerçek CCTV demo & profil üreteci
│   ├── results_5600x.json                       # 5600X CPU 7-varyant ablasyon çıktıları
│   ├── cctv_baselines_5600x.json                # 5600X CPU gerçek CCTV baseline çıktıları
│   ├── retail_cctv_5600x.json                   # 5600X CPU uzun klip aşama profili
│   └── Noppl_Colab_L4_DAVIS.ipynb               # Google Colab L4 GPU DAVIS-2017 değerlendirme defteri
├── noppl/
│   ├── __init__.py
│   ├── models.py                                # İlk çalıştırmada v1.0.0 Release ONNX indirici (ensure_model)
│   ├── segmenter.py                             # Saf ONNXRuntime YOLO11n-seg tam kare + karo + nesne segmentasyonu
│   ├── tracker.py                               # IoU + HS imza + MAD<22 sabit-kişi kalıcılığı
│   ├── memory.py                                # SIMD bellek, kararlılık rampası, anti-bake arındırma ve a*B+b eşleştirme
│   ├── shadow.py                                # Tek geçişli 0,35x gölge + bağlı kenar + kilitli-zemin uzuv yakalama
│   ├── inpainter.py                             # MI-GAN ONNX sarmalayıcı ve engelsiz AsyncMIGANWorker
│   └── pipeline.py                              # Uçtan uca Noppl boru hattı + copyTo harmanlama + HUD
├── tests/
│   └── test_pipeline.py                         # 14 birim ve entegrasyon testi (stdlib unittest)
├── run_live.py                                  # Windows DirectShow canlı kamera, video ve pyvirtualcam CLI
├── requirements.txt
└── LICENSE                                      # Apache License 2.0
```

---

<a id="quickstart-tr"></a>

## 6. Hızlı Kurulum, Otomatik Model İndirme ve Test

Git klonunda ikili model ağırlıkları yer kaplamaz; `NopplPipeline` başlatıldığında eksik `.onnx` ağırlıkları (`yolo11n-seg.onnx`, `migan_pipeline_v2.onnx`) `v1.0.0` Release varlıklarından otomatik indirilir:

```bash
git clone https://github.com/feyyazekici/Noppl.git
cd Noppl
pip install -r requirements.txt

# Standart web kamerası (Windows'ta DirectShow varsayılan, yan yana Orijinal | Noppl):
python run_live.py --source 0 --split

# Kayıtlı CCTV veya video dosyası üzerinde çalıştırma:
python run_live.py --source "path/to/cctv_video.mp4" --split

# Yalnızca ana konuşmacıyı tut, arkadan geçenleri canlı sil (Toplantı / Yayıncı Modu):
python run_live.py --source 0 --mode keep_host --boxes

# 14 birim testi + ablasyon + yayın figürünü tek seferde yeniden üretme:
python -m unittest discover -s tests -v
python benchmarks/eval_ablation.py
python benchmarks/plot_figures.py
```

* **Klavye Kısayolları:** **`[1]`** Herkesi Sil (`ERASE_ALL`) • **`[2]`** Konuşmacıyı Tut (`KEEP_HOST`) • **`[3]`** Tıkla-Yok Et (`SELECTIVE`) • **`[c]`** Boş Sahneyi Kilitle *(anti-bleed + kopuk uzuv yakalama)* • **`[r]`** Belleği Sıfırla • **`[s]`** Gölge Silmeyi Aç/Kapat • **`[v]`** Yan Yana Görünüm • **`[b]`** Takip Kutuları • **`[q]`** Çıkış.

---
---

<a id="en-docs"></a>

# 🇬🇧 English Documentation

## 1. Problem Statement & Scientific Positioning

Removing humans and their physical traces from live RGB video in real time (*Causal Diminished Reality*) demands solving three bottlenecks simultaneously:

1. **Strict Causality:** State-of-the-art video inpainters (**E2FGVI**, **ProPainter**, **DiffuEraser**) operate **offline (non-causal)**—requiring future frames (`t + 1 .. t + N`) for flow completion and temporal attention—precluding live streaming.
2. **CPU Compute & Flicker Wall:** Running mobile single-image neural inpainters (**MI-GAN ONNX**, ICCV 2023) frame-by-frame costs **`~563 ms/frame` (`1.8 FPS`)** on a 6-core desktop CPU and induces severe inter-frame flickering ($E_{\text{warp}}$), whereas fast classical diffusion (**Telea 2004**, **Navier-Stokes 2001**) washes out store/room textures (`15–16 dB Hole-ROI PSNR`).
3. **Physical Side-Effects & Identity Control:** Subtracting person masks alone leaves disembodied **cast shadows** and handheld items (*phones, cups*) floating, while strong backlight/auto-exposure swings cause bright seams.

**Noppl** resolves all three on a **single monocular RGB camera and commodity CPU** (`28.5 FPS` active / `44.6 FPS` idle on Ryzen 5 5600X) with zero depth hardware.

---

<a id="sota-en"></a>

## 2. Literature Comparison (2022–2026)

| Method | Venue / Year | Causal Live Stream (`0` Future) | Target Hardware | Cast Shadow & Handheld | Identity-Lock / Selective | Primary Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **E2FGVI** *(Li et al.)* | CVPR 2022 | ❌ Offline | GPU VRAM | ❌ | ❌ | Offline high-fidelity editing |
| **ProPainter** *(Zhou et al.)* | ICCV 2023 | ❌ Offline | GPU VRAM | ❌ | ❌ | Offline general video inpainting |
| **MI-GAN** *(Sargsyan et al.)* | ICCV 2023 | ✅ Frame-by-frame | Mobile GPU / GPU *(CPU `1.8 FPS`)* | ❌ | ❌ | Single-image mobile inpainting |
| **Online Memory VIT** *(Thiry et al.)* | CVPR 2024 | ✅ Online (`>20 FPS`) | GPU | ❌ | ❌ | Moving-camera live GPU streams |
| **DiffuEraser** *(Li et al.)* | arXiv 2025 | ❌ Offline | High-VRAM GPU | ❌ | ❌ | Diffusion texture hallucination |
| **Real-Time DR Privacy** *(Fane et al.)* | arXiv 2025 | ✅ Online (`>20 FPS @ 720p`) | GPU + **ZED 2i Depth** | ❌ | ⚠️ Fixed class | Stereo-depth Mixed Reality meetings |
| **Noppl (Ours)** | **2026** | ✅ **Strictly Causal** | **Monocular RGB + CPU (`28.5 FPS` / idle `44.6 FPS`)** | ✅ **CIE-LAB + COCO** | ✅ **`KEEP_HOST` + Click-to-Vanish** | **Stationary / slow RGB (CCTV, webcam, desk)** |

---

<a id="ablation-en"></a>

## 3. Quantitative Benchmarks (`AMD Ryzen 5 5600X` CPU)

### Table 1 — Controlled 7-Variant Ablation (`640×480`, `±14%` Exposure Drift + Cast Shadows, [`eval_ablation.py`](benchmarks/eval_ablation.py))

| Variant | Full PSNR (dB) ↑ | Hole-ROI PSNR (dB) ↑ | Shadow-ROI PSNR (dB) ↑ | SSIM ↑ | $E_{\text{warp}}\times 10^3$ ↓ | Core (ms) ↓ | E2E Latency / FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Telea (2004)** | `27.55` | `15.36` | `15.07` | `0.9754` | `1.515` | `15.07 ms` | `34.70 ms` (`28.8 FPS`) |
| **OpenCV Navier-Stokes (2001)** | `28.09` | `16.05` | `15.07` | `0.9759` | `1.428` | `14.02 ms` | `33.65 ms` (`29.7 FPS`) |
| **MI-GAN ONNX (ICCV 2023)** | `32.69` | `23.90` | `15.06` | `0.9873` | `0.493` | `543.33 ms` | `562.96 ms` (`1.8 FPS`) |
| Noppl *(Causal Memory Only)* | `32.04` | `24.75` | `15.70` | `0.9911` | `0.421` | `6.97 ms` | `26.60 ms` (`37.6 FPS`) |
| Noppl *(+ Affine Exposure / Glare)* | `35.91` | **`40.63`** | `15.71` | `0.9955` | `0.268` | `10.62 ms` | `30.25 ms` (`33.1 FPS`) |
| Noppl *(+ LAB Shadow & Edge Flood)* | **`51.31`** | **`40.63`** | **`40.53`** | **`0.9993`** | **`0.167`** | `13.56 ms` | `33.19 ms` (`30.1 FPS`) |
| **Noppl Full *(+ Async MI-GAN)*** | **`51.31`** | **`40.63`** | **`40.53`** | **`0.9993`** | **`0.167`** | **`15.44 ms`** | **`35.07 ms` (`28.5 FPS`)** *(idle `44.6 FPS`, **`16.1×`**)* |

### Table 2 — Real-World US Retail CCTV Baselines (`E43A`, `640×360`, Identical Masks, [`eval_cctv_baselines.py`](benchmarks/eval_cctv_baselines.py))

| Method | Masked Flicker $E_{\text{warp}}^{\text{hole}}\times 10^3$ ↓ | Full $E_{\text{warp}}^{\text{full}}\times 10^3$ ↓ | Hole $\text{MAD}_t$ ↓ | Seam Grad *(sharpness)* | Core (ms) ↓ | E2E CPU Speed ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Telea (2004)** | `11.289` | `2.677` | `9.90` | `84.02` *(blurred)* | `29.57 ms` | `60.19 ms` (`16.6 FPS`) |
| **OpenCV Navier-Stokes (2001)** | `10.912` | `2.578` | `9.94` | `86.73` *(blurred)* | `31.72 ms` | `62.34 ms` (`16.0 FPS`) |
| **MI-GAN ONNX (ICCV 2023)** | `18.616` | `4.310` | `15.95` | `112.54` | `488.09 ms` | `518.71 ms` (`1.9 FPS`) |
| **Noppl (Causal CPU Engine)** | **`5.018`** *(**`3.7×`** lower)* | **`1.143`** | **`0.79`** *(**`20.2×`** steadier)* | **`123.58`** *(preserves sharp shelves)* | **`19.31 ms`** | **`49.93 ms` (`20.0 FPS`, `10.4×`)** |

---

<a id="quickstart-en"></a>

## 4. Quick Start & Auto-Model Download

```bash
git clone https://github.com/feyyazekici/Noppl.git
cd Noppl
pip install -r requirements.txt

# Live side-by-side webcam removal (auto-fetches v1.0.0 ONNX weights on first run):
python run_live.py --source 0 --split

# Run 14 unit tests & reproduce benchmarks + 300-DPI figure:
python -m unittest discover -s tests -v
python benchmarks/eval_ablation.py
python benchmarks/plot_figures.py
```

---

## 📚 References & BibTeX

* **E2FGVI:** Li et al., *"Towards An End-to-End Framework for Flow-Guided Video Inpainting"*, **CVPR 2022**.
* **ProPainter:** Zhou et al., *"ProPainter: Improving Propagation and Transformer for Video Inpainting"*, **ICCV 2023** (`arXiv:2309.03897`).
* **MI-GAN:** Sargsyan et al., *"MI-GAN: A Simple Baseline for Image Inpainting on Mobile Devices"*, **ICCV 2023**.
* **Online Memory-Based VIT:** Thiry et al., *"Towards Online Real-Time Memory-based Video Inpainting Transformers"*, **CVPR 2024** (`arXiv:2403.16161`).
* **DiffuEraser:** Li et al., *"DiffuEraser: A Diffusion Model for Video Inpainting"*, Tongyi Lab, **arXiv:2501.10018**, 2025.
* **Real-Time DR Privacy:** Fane et al., *"A Real-Time Diminished Reality Approach to Privacy in MR Collaboration"*, **arXiv:2509.10466**, 2025.
* **Cast Shadow Detection:** Horprasert et al. (*IEEE Frame-Rate Workshop 1999*); Cucchiara et al. (*IEEE TPAMI 2003*).
* **Classical Inpainting:** Navier-Stokes (Bertalmio et al., *CVPR 2001*); Fast Marching Method (Telea, *JGT 2004*).

```bibtex
@software{ekici2026noppl,
  author  = {Ekici, Abdullah Feyyaz},
  title   = {Noppl: Zero-Depth, Glare-Compensated, Shadow-Suppressed Real-Time Causal Diminished Reality Engine on Commodity CPU},
  year    = {2026},
  url     = {https://github.com/feyyazekici/Noppl},
  license = {Apache-2.0}
}
```

## 📄 License / Lisans

[Apache License 2.0](LICENSE) — Copyright © 2026 **Abdullah Feyyaz Ekici**.
