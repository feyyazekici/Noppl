<div align="center">

# 🫥 Noppl

### Tek RGB Kamerada Kararlılık-Kapılı, Parlama-Telafili ve Gölge-Bastırmalı CPU-Gerçek Zamanlı Nedensel Azaltılmış Gerçeklik Sistemi
*A Zero-Depth, Glare-Compensated, Shadow-Suppressed Real-Time Causal Diminished Reality System on Commodity CPU*

[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-2563eb.svg)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-Apache%202.0%20%2B%20MIT%20(SHA256)-0d9488.svg)](THIRD_PARTY_NOTICES.md)
[![SBI Real GT](https://img.shields.io/badge/SBI%20Real--Video%20ROI%20PSNR-27.82%20%C2%B1%203.39%20dB-7c3aed.svg)](#sbi-tr)
[![Occlusion Clearance](https://img.shields.io/badge/Occlusion%20Clearance-97.8%25%20(2.2%25%20Leakage)-16a34a.svg)](#leakage-tr)
[![CPU Speed](https://img.shields.io/badge/Ryzen%205%205600X%20CPU-14.8%20--%2024.7%20FPS-f59e0b.svg)](#sbi-tr)
[![Colab L4](https://img.shields.io/badge/Colab%20L4-DAVIS--2017%20Notebook-f97316.svg)](benchmarks/Noppl_Colab_L4_DAVIS.ipynb)

**Geliştirici / Author:** Abdullah Feyyaz Ekici

[**🇹🇷 Türkçe Dokümantasyon**](#tr-docs) • [**🇬🇧 English Documentation**](#en-docs) • [**📚 İlgili Çalışmalar (2015–2026)**](#sota-tr) • [**📊 Gerçek Video GT Benchmark (SBI)**](#sbi-tr) • [**⚠️ Başarısızlık Analizi**](#failures-tr) • [**🚀 Kurulum**](#quickstart-tr)

<br />

<img src="assets/noppl_sbi_gt_demo.gif" alt="ICAR-CNR SBI Gerçek Video Ground-Truth Karşılaştırması (Girdi | Noppl CPU | Resmi GT)" width="95%" />

*Üstte: Resmi **ICAR-CNR SBI** veri setinde gerçek video girdisi, **Noppl** nedensel CPU çıktısı ve resmi Ground-Truth boş arka plan karşılaştırması. Altta: Yüzleri anonimleştirilmiş mağaza koridorunda **perakende raf doluluk/planogram izleme** için müşteri örtülmesinin temizlenmesi (`AMD Ryzen 5 5600X CPU`, gelecek kareye sıfır bakış).*

<img src="assets/noppl_retail_demo.gif" alt="Noppl Perakende Raf Örtülme Temizleme Demosu (Yüzler Anonimleştirilmiş)" width="92%" />

</div>

---

<a id="tr-docs"></a>

# 🇹🇷 Türkçe Dokümantasyon

## 1. Kapsam, Uygulama Senaryoları ve Sistem Konumlandırması

**Noppl**, yeni bir derin üretken tamamlama (*generative video inpainting*) mimarisi önermek yerine; **derinlik sensörü (RGB-D)** ve **harici GPU** bulunmayan standart sabit/hafif sarsıntılı tek-RGB kameralarda dört pratik sorunu tek bir nedensel CPU boru hattında birleştiren bir **sistem entegrasyonu katkısıdır**:
1. Kararlılık-kapılı nedensel arka plan geri yükleme (*stability-gated clean-plate restoration*) + kendi kendini arındırma,
2. Kol/kıyafet sızıntısına karşı korumalı afin pozlama ve lens parlaması (*veiling glare*) telafisi ($\hat{B}_t = \mathbf{a}_t \odot B_t + \mathbf{b}_t$),
3. CIE-LAB dökülen gölge bastırma ve elde tutulan taşınabilir COCO nesnelerinin (*telefon, çanta, bardak*) emilimi,
4. Yalnızca geçmişte hiç görülmemiş (*cold-start*) pikseller için engelsiz arka plan iş parçacığında `MI-GAN` tamamlama.

### Hedef Uygulama Senaryoları
* **Canlı Yayın ve Uzaktan Toplantı (`KEEP_HOST` + `pyvirtualcam`):** Ana konuşmacıyı korurken paylaşımlı oda, ofis veya kafede arkadan geçen kişileri ve gölgelerini **Zoom / Teams / OBS** akışından gerçek zamanlı temizleme.
* **Perakende Raf Doluluk / Planogram ve Tesis Durum İzleme (`ERASE_ALL`):** Mağaza koridorlarında müşterilerin rafları geçici olarak kapatmasından kaynaklanan örtülmeyi (*person-induced occlusion*) kaldırarak alt seviye raf-stok denetim algoritmalarına kesintisiz raf görüntüsü sağlama. *(Not: Güvenlik/ihlal izleme kameralarında operatör kişinin varlığını görmek isteyeceğinden tam silme yerine yüz/silüet anonimleştirme tercih edilmelidir.)*

---

<a id="sota-tr"></a>

## 2. İlgili Çalışmalar ve Literatür Karşılaştırması (2015–2026)

| Çalışma / Sistem | Yayın / Yıl | Nedensel Canlı Akış (`0` Gelecek Kare) | Donanım & Sensör | Yan Etki (Gölge / Nesne) | Seçici / `KEEP_HOST` | Yaklaşım Türü ve Baskın Rejim |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SBI / SBMnet Literatürü** *(Maddalena & Petrosino; Laugraud et al.)* | SBMI 2015 / PRLett 2016–17 | ⚠️ Yığın / çevrimiçi | CPU (Tek RGB) | ❌ | ❌ | Klasik arka plan başlatma (tek temiz plaka üretimi) |
| **InpaintFusion** *(jaworek-Korjakowska / TU Graz et al.)* | ISMAR / TVCG | ✅ Gerçek zamanlı | GPU + **RGB-D SLAM** | ❌ | ❌ | 3B surfel haritalamalı hareketli kamera DR |
| **E2FGVI** *(Li et al.)* | CVPR 2022 | ❌ Çevrimdışı | GPU VRAM | ❌ | ❌ | Çift yönlü optik akış + focal transformer |
| **On-Device Human Removal** *(Kim & Kim)* | 2022 | ✅ Çevrimiçi | Mobil NPU/GPU | ❌ | ❌ | Cihaz içi canlı insan silme |
| **ProPainter** *(Zhou et al.)* | ICCV 2023 | ❌ Çevrimdışı | GPU VRAM | ❌ | ❌ | Çift-uzay yayılım + seyrek video transformer |
| **MI-GAN** *(Sargsyan et al.)* | ICCV 2023 | ✅ Kare-kare | Mobil GPU / GPU *(CPU `1,9 FPS`)* | ❌ | ❌ | Hafif tek-kare GAN tamamlama (belleksiz) |
| **Online Memory VIT** *(Thiry et al.)* | CVPR 2024 | ✅ Çevrimiçi (`>20 FPS`) | GPU | ❌ | ❌ | Geçmiş bellekli çevrimiçi video transformer |
| **DiffuEraser** *(Li et al., Tongyi Lab)* | arXiv 2025 | ❌ Çevrimdışı | Yüksek VRAM GPU | ❌ | ❌ | Stable Diffusion + BrushNet doku sentezi |
| **ROSE** *(arXiv:2508.18633)* | NeurIPS / arXiv 2025 | ❌ Çevrimdışı | Yüksek VRAM GPU (`Wan2.1`) | ✅ Gölge + yansıma | ❌ | Difüzyon transformer ile fiziksel yan etki silme |
| **Real-Time DR Privacy** *(Fane et al.)* | arXiv 2025 | ✅ Çevrimiçi (`~21 FPS @ 720p`) | RTX 3070 GPU + **ZED 2i Derinlik** | ❌ | ⚠️ Sabit hedef | YOLOv11 + DSTT ile stereo-derinlikli MR gizliliği |
| **StreamErase** *(arXiv:2610.20137)* | arXiv Eki. 2026 | ✅ Akışlı (`26 FPS`) | **NVIDIA H200 GPU** | ✅ Gölge farkındalıklı | ❌ | Kayan pencereli nedensel dikkat + attention sink |
| **Noppl (Bu Sistem)** | **2026** | ✅ **Tam Nedensel** | **Tek RGB + Tüketici CPU (`~15–25 FPS`)** | ✅ **CIE-LAB gölge + taşınabilir COCO** | ✅ **`KEEP_HOST` + Tıkla-Yok Et** | **Sabit/yavaş RGB kamerada CPU tabanlı entegre sistem** |

> **Dürüst Konumlandırma:** Hareketli kameralarda ve hiç görülmemiş geniş arka planların sıfırdan sentezlenmesinde **StreamErase**, **ROSE**, **Online Memory VIT** ve **ProPainter** gibi yüksek VRAM'li GPU modelleri açık üst sınırdır. **Noppl** ise GPU veya derinlik kamerası bulunmayan sabit kamera senaryolarında (masaüstü webcam, raf izleme) klasik zemin modellerinin (`MOG2`, `Naive Last-Seen Copy`) pozlama/gölge/sızıntı zaaflarını CPU bütçesi içinde çözer.

---

<a id="math-tr"></a>

## 3. Sistem Mimarisi ve Matematiksel Model

```mermaid
flowchart LR
    A["Canlı RGB Akışı\n(Webcam / Video)"] --> B["Apache-2.0 RTMDet-Ins-tiny\n(640x640 -> 80x80 Maske Logitleri,\nVarsayılan seg_stride=2)"]
    B --> C["PersonTracker & Hız İnterpolasyonu\n(IoU + HS Re-ID + MAD < 22 Kalıcılık)\nERASE_ALL | KEEP_HOST | SELECTIVE"]
    C --> D["CausalBackgroundMemory\n(Kararlılık Rampası + Anti-Bake Arındırma)\n+ Afin Pozlama/Parlama (a*B + b)"]
    D --> E["0.35x CIE-LAB Gölge Bastırma\n+ 8-Bağlılık Kenar/Nesne Taşması"]
    D -. "Yalnızca Cold-Start Delikler" .-> F["AsyncMIGANWorker\n(Arka Plan Tek-İplikçi MIT Prior\nmigan_pipeline_v2.onnx)"]
    E & F --> G["C++ copyTo + Kenar Harmanlama\n(Feathered ROI Composite)"]
    G --> H["Çıkış Akışı\n(HUD + pyvirtualcam + MP4)"]
```

* **Kararlılık-Kapılı Nedensel Bellek ve Anti-Bake Arındırma:** Dolu sahnelerde maskesiz pikseller (`M_t^{\text{fg}}(p)=0`) tek karede "temiz zemin" kabul edilmez; $c_0 = 0.08$ ile başlar ve ardışık karelerde $\|I_t(p) - B_{t-1}(p)\|_{\text{gray}} < 20$ sağlandıkça $+0.06/\text{kare}$ artarak $c_{\min}=0.35$ eşiğine ulaşır. Yerleşik sabit bir izde ortalama fark $<18$ ve medyan fark $<14$ tespit edilirse `purge_contaminated_mask()` sızmış silüeti sıfırlar.
* **Kol-Korumalı Afin Pozlama ve Parlama Eşleştirme:** Silme maskesinden $26\text{ px}$ uzaktaki doymamış ($18 < Y < 235$) referans piksellerinden kanal bazlı $\hat{B}_t(p) = \mathbf{a}_t \odot B_t(p) + \mathbf{b}_t$ kestirilir.
* **CIE-LAB Gölge Kriteri:** Horprasert (1999) / Cucchiara (2003) renk değişmezliği uyarınca $0.38 \le L_t / L_{\hat{B}} \le 0.90$ ve $\sqrt{\Delta a^2 + \Delta b^2} < 11$ koşulunu sağlayan komşu bölgeler gölge maskesine eklenir.

---

<a id="sbi-tr"></a>

## 4. Deneysel Değerlendirme (`AMD Ryzen 5 5600X` 6-Çekirdek CPU)

<p align="center">
  <img src="assets/noppl_benchmark_figure.png" alt="Noppl Gerçek Video SBI GT Kıyaslaması, Örtülme Temizleme Oranı ve Modül Ablasyonu (300 DPI)" width="98%" />
</p>

### Tablo 1 — Gerçek Video Ground-Truth Değerlendirmesi (ICAR-CNR SBI Veri Seti, 5 İnsan Sekansı)
*Veri seti ve protokol ([`eval_sbi_real_gt.py`](benchmarks/eval_sbi_real_gt.py) / [`sbi_real_gt_5600x.json`](benchmarks/sbi_real_gt_5600x.json)): Resmi **ICAR-CNR Scene Background Initialization (SBI)** veri setindeki 5 gerçek iç mekan insan sekansı (`IBMtest2`, `HumanBody2`, `CaVignal`, `Board`, `HallAndMonitor`) baştan sona nedensel olarak işlenmiş; ikinci yarıdaki kareler resmi Ground-Truth boş arka plan görüntüleriyle karşılaştırılmıştır (`Ortalama ± Standart Sapma`). **Ana İş Parçacığı Gecikmesi** canlı kare hızını belirlerken, **Toplam CPU Maliyeti** arka plandaki asenkron `MI-GAN` iş parçacığının tükettiği ek CPU süresini de dürüstçe içerir.*

| Yöntem | Tam Kare GT PSNR (dB) ↑ | Örtülen-ROI GT PSNR (dB) ↑ | SSIM ↑ | Zamansal $\text{MAD}_t$ ↓ | Ana İplikçik (`ms` / `FPS`) ↑ | Toplam CPU (`ms/kare`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Telea (2004)** *(belleksiz klasik)* | `21,85 ± 3,17` | `14,50 ± 2,12` | `0,7765 ± 0,0814` | `6,978` | `41,23 ms` (`24,3 FPS`) | `41,23 ms` |
| **MI-GAN ONNX (ICCV 2023)** *(belleksiz derin)* | `21,98 ± 3,42` | `14,32 ± 2,38` | `0,7784 ± 0,0932` | `12,347` | `519,35 ms` (`1,9 FPS`) | `519,35 ms` |
| **OpenCV MOG2 Arka Plan Modeli** | `26,11 ± 3,92` | `19,16 ± 4,48` | `0,8599 ± 0,0707` | `3,314` | **`35,29 ms` (`28,3 FPS`)** | **`35,29 ms`** |
| **Naive Last-Seen Copy** *(son görüleni kopyala)* | `27,53 ± 4,76` | `23,48 ± 3,23` | `0,8665 ± 0,0502` | **`2,759`** | `36,44 ms` (`27,4 FPS`) | `36,44 ms` |
| **Noppl (`seg_stride=1`, Her Kare Segmentasyon)** | `28,33 ± 5,01` | `27,27 ± 4,40` | `0,8766 ± 0,0280` | `2,951` | `90,30 ms` (`11,1 FPS`) | `153,94 ms` |
| **Noppl (`seg_stride=2`, Varsayılan Nedensel)** | **`28,56 ± 4,99`** | **`27,82 ± 3,39`** *(**`+4,34 dB`** vs Last-Seen)* | **`0,8791 ± 0,0267`** | `2,901` | `51,01 ms` (**`19,6 FPS`**) | `89,98 ms` |

> **Hız ve Maliyet Notu:** `MOG2` ve `Naive Last-Seen Copy` arka plan iş parçacığı çalıştırmadığı için toplam CPU tüketiminde (`~35–36 ms`) `Noppl`'dan (`89,98 ms` toplam CPU / `51,01 ms` ana iş parçacığı) daha hafiftir; buna karşılık `Noppl`, kararlılık rampası + afin ışık eşleştirme + gölge/kenar genişletme sayesinde kişinin gerçekten bulunduğu **Örtülen-ROI PSNR** değerinde `MOG2`'ye göre **`+8,66 dB`**, `Naive Last-Seen Copy`'ye göre **`+4,34 dB`** ve `MI-GAN ONNX`'e göre **`+13,50 dB`** doğruluk kazancı sağlar (`MI-GAN`'a kıyasla **`10,2×` daha düşük ana iş parçacığı gecikmesi**).

<a id="leakage-tr"></a>

### Tablo 2 — Kişi Örtülmesi Temizleme Duyarlılığı (*Recall*) ve Kalıntı Sızıntı Oranı (*Leakage*)
*Gerçek ön plan pikselleri $\|I_t - I_{\text{GT}}\|_\infty > 28$ ile tanımlanarak `RTMDet-Ins-tiny` ham maskesi ile `Noppl` tam silme maskesinin (`+ CIE-LAB Gölge + Kenar Taşması + Takip Kalıcılığı`) kapsama oranı ölçülmüştür:*

| SBI Sekansı | Çözünürlük | Yalnızca Dedektör Maskesi (%) ↑ | Noppl Tam Maske Kapsaması (%) ↑ | Kalıntı Ön Plan Sızıntısı (%) ↓ | Sekans Özelliği |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`IBMtest2`** | `320×240` | `%91,7` | **`%95,9`** | `%4,1` | İç koridorda yürüyen kişiler |
| **`HumanBody2`** | `320×240` | `%92,0` | **`%97,6`** | `%2,4` | İç mekanda yürüyüş + duvar/zemin gölgesi |
| **`CaVignal`** | `200×136` | `%100,0` | **`%100,0`** | **`%0,0`** | Önce uzun süre duran, sonra yürüyen kişi |
| **`Board`** | `200×164` | `%96,3` | **`%99,4`** | `%0,6` | Beyaz tahta önünde yakın plan yoğun örtülme |
| **`HallAndMonitor`** | `352×240` | `%93,7` | **`%95,9`** | `%4,1` | Koridorda yürüyen kişiler + taşınan çanta |
| **Ortalama (5 Sekans)** | — | **`%94,7`** | **`%97,8`** | **`%2,2`** | — |

### Tablo 3 — Kontrollü Sentetik Birim Ablasyon (*Modül Doğrulama Testi*, `640×480`)
> **Metodolojik Uyarı:** Aşağıdaki tablo ([`eval_ablation.py`](benchmarks/eval_ablation.py) / [`results_5600x.json`](benchmarks/results_5600x.json)), `±%14` sinüzoidal pozlama kayması ve analitik dökülen gölge içeren sentetik bir sahnede **her alt modülün tasarım amacını doğrulamak için** üretilmiş bir birim ablasyon testidir. Belleksiz `Telea`/`MI-GAN` tabanlarına ayrıca gölge maskesi verilmediğinden buradaki yüksek dB farkları bağımsız saha genellemesi olarak değil, modül var/yok doğrulaması olarak okunmalıdır (saha genellemesi için **Tablo 1** esas alınmalıdır).

| Varyant | Tam PSNR (`Mean±SD`) | Kişi-ROI PSNR (`Mean±SD`) | Gölge-ROI PSNR (`Mean±SD`) | $E_{\text{warp}}\times 10^3$ ↓ | Çekirdek (`ms`) | Uçtan Uca (`ms` / `FPS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenCV Telea (2004) | `27,55 ± 0,81` | `15,36 ± 0,85` | `15,07 ± 0,92` | `1,515 ± 0,323` | `15,17 ms` | `53,25 ms` (`18,8 FPS`) |
| MI-GAN ONNX (ICCV 2023) | `32,69 ± 1,68` | `23,90 ± 3,30` | `15,06 ± 0,92` | `0,493 ± 0,178` | `493,90 ms` | `531,98 ms` (`1,9 FPS`) |
| OpenCV MOG2 Restore | `32,81 ± 1,13` | `23,64 ± 2,02` | `15,48 ± 0,90` | `0,395 ± 0,043` | **`6,18 ms`** | **`44,26 ms` (`22,6 FPS`)** |
| Naive Last-Seen Copy | `33,51 ± 0,58` | `26,06 ± 2,06` | `15,19 ± 0,94` | `0,303 ± 0,094` | `16,41 ms` | `54,49 ms` (`18,4 FPS`) |
| Noppl *(Yalnızca Bellek)* | `32,04 ± 2,18` | `24,75 ± 7,33` | `15,70 ± 0,91` | `0,421 ± 0,105` | `7,65 ms` | `45,74 ms` (`21,9 FPS`) |
| Noppl *(+ Afin Pozlama/Parlama)* | `35,91 ± 0,92` | **`40,63 ± 2,97`** | `15,71 ± 0,93` | `0,268 ± 0,086` | `11,33 ms` | `49,41 ms` (`20,2 FPS`) |
| Noppl *(+ CIE-LAB Gölge)* | **`51,31 ± 3,76`** | **`40,63 ± 2,97`** | **`40,53 ± 7,30`** | **`0,167 ± 0,081`** | `13,95 ms` | `52,03 ms` (`19,2 FPS`) |
| **Noppl Full (`seg_stride=2`)** | **`51,31 ± 3,76`** | **`40,63 ± 2,97`** | **`40,53 ± 7,30`** | **`0,167 ± 0,081`** | `18,69 ms` | `56,77 ms` (`17,6 FPS`, boş `24,7 FPS`) |

<p align="center">
  <img src="assets/noppl_ablation_demo.gif" alt="Noppl Kontrollü Birim Modül Ablasyon Demosu" width="82%" />
</p>

---

<a id="failures-tr"></a>

## 5. Başarısızlık Modları ve Sınır Analizi (*Failure Modes & Limitations*)

1. **Kare-0'dan İtibaren Sürekli Dolu Bölgeler (*Permanent Cold-Start Crowds*):** Bir piksel video başlangıcından itibaren hiç açılmazsa (örneğin hiç boşalmayan kasa kuyruğu), `CausalBackgroundMemory` gerçek zemini gözlemleyemez ve doku kalitesi tek-kare `MI-GAN` önselinin bulanıklık sınırına düşer.
2. **Yer Değiştiren Statik Nesneler (*Abandoned / Moved Object Duality*):** `HallAndMonitor` sekansında koridora bırakılan çanta veya sonradan çekilen sandalye gibi durumlarda, kararlılık rampası yeni nesneyi yaklaşık `~25–30` kararlı kare sonra arka plana kabul eder; bu geçiş süresince eski zeminin kısa süreli "hayalet" izi görülebilir.
3. **Uzamsal Olarak Yerel Işık Değişimleri:** Afin ışık modeli ($\mathbf{a}_t \odot B_t + \mathbf{b}_t$) küresel pozlama ve lens parlamasını dengeler; ancak sahnenin yalnızca bir köşesine düşen sert noktasal el feneri / pencere huzmesi küresel modelin dışındadır (ör. `HumanBody2` sekansında `MOG2`'nin küresel tam-kare PSNR'da hafif öne geçme sebebi budur, buna karşılık örtülen kişi bölgesinde `Noppl` `+1,5–2,3 dB` daha keskindir).
4. **Sınıf Kapsamı ve Dedektör Kaçırmaları:** Sistem COCO `person` + 24 taşınabilir nesne sınıfına odaklanır; insan dışı örtülmeleri (ör. rüzgarda sallanan yapraklar) hedeflemez ve çok karanlık köşelerde anlık dedektör kaçırmaları (`~%2,2` kalıntı sızıntı) yaşanabilir.

---

<a id="quickstart-tr"></a>

## 6. Lisans Uyumluluğu, SHA-256 Doğrulamalı Kurulum ve Tek-Komut Tekrarlanabilirlik

* **Kaynak Kod:** `Apache License 2.0` ([`LICENSE`](LICENSE)).
* **Varsayılan ONNX Ağırlıkları (`v1.1.0` Release):** `rtmdet_ins_tiny_80x80.onnx` (**Apache-2.0**, OpenMMLab `RTMDet-Ins-tiny`) ve `migan_pipeline_v2.onnx` (**MIT**, Picsart AI Research; Places2 akademik veri seti notu için bkz. [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). **AGPL-3.0 ağırlık dağıtılmaz.** Tüm indirmeler [`noppl/models.py`](noppl/models.py) içinde **SHA-256** özetiyle doğrulanır.

```bash
git clone https://github.com/feyyazekici/Noppl.git
cd Noppl
pip install -r requirements.txt

# 1) Canlı toplantı / yayın modu (Ana konuşmacıyı koru, arkadan geçenleri sil):
python run_live.py --source 0 --mode keep_host --split

# 2) 14 birim testini çalıştır (SHA-256 bütünlük doğrulaması dahil):
python -m unittest discover -s tests -v

# 3) Resmi ICAR-CNR SBI gerçek video Ground-Truth benchmark'ını herhangi bir makinede tek komutla üret:
python benchmarks/eval_sbi_real_gt.py
python benchmarks/eval_ablation.py
python benchmarks/plot_figures.py
```

---
---

<a id="en-docs"></a>

# 🇬🇧 English Documentation

## 1. Scope, Target Scenarios & Systems Positioning

Rather than claiming a novel generative inpainting architecture, **Noppl** presents a **systems integration contribution** for stationary and lightly jittering monocular RGB cameras operating on **commodity CPUs without depth sensors (RGB-D) or discrete GPUs**. It unifies:
1. Stability-gated causal clean-plate restoration with self-healing anti-bake decontamination,
2. Sleeve-guarded, highlight-safe affine exposure & veiling-glare compensation ($\hat{B}_t = \mathbf{a}_t \odot B_t + \mathbf{b}_t$),
3. Single-pass `0.35×` CIE-LAB cast-shadow suppression plus portable COCO handheld-object absorption,
4. Non-blocking background `MI-GAN` completion strictly for cold-start unoccluded holes.

### Primary Target Scenarios
* **Live Broadcast & Remote Collaboration (`KEEP_HOST` + `pyvirtualcam`):** Keep the primary presenter sharp while erasing background passersby and their shadows in shared rooms, offices, or cafes (**Zoom / Teams / OBS**).
* **Retail Shelf Stock / Planogram & Facility State Monitoring (`ERASE_ALL`):** Strip transient shopper occlusions so downstream shelf-inspection pipelines observe unobstructed shelves. *(Note: For security intrusion monitoring where operators must observe human presence, face/silhouette anonymization is preferable to full erasure.)*

---

<a id="sota-en"></a>

## 2. Related Work Comparison (2015–2026)

| System / Paper | Venue / Year | Causal Live (`0` Future) | Compute & Sensor | Side-Effects (Shadow/Held) | `KEEP_HOST` / Selective | Paradigm & Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SBI / SBMnet** *(Maddalena & Petrosino; Laugraud et al.)* | SBMI 2015 / PRLett 2016–17 | ⚠️ Batch / online | CPU (RGB) | ❌ | ❌ | Classical clean-plate background initialization |
| **InpaintFusion** *(TU Graz et al.)* | ISMAR / TVCG | ✅ Real-time | GPU + **RGB-D SLAM** | ❌ | ❌ | 3D surfel-mapped moving-camera DR |
| **E2FGVI** *(Li et al.)* | CVPR 2022 | ❌ Offline | GPU VRAM | ❌ | ❌ | Bidirectional flow-guided transformer |
| **On-Device Human Removal** *(Kim & Kim)* | 2022 | ✅ Online | Mobile NPU/GPU | ❌ | ❌ | On-device live human removal |
| **ProPainter** *(Zhou et al.)* | ICCV 2023 | ❌ Offline | GPU VRAM | ❌ | ❌ | Dual-domain propagation + sparse transformer |
| **MI-GAN** *(Sargsyan et al.)* | ICCV 2023 | ✅ Frame-by-frame | Mobile GPU / GPU *(CPU `1.9 FPS`)* | ❌ | ❌ | Memoryless lightweight image GAN |
| **Online Memory VIT** *(Thiry et al.)* | CVPR 2024 | ✅ Online (`>20 FPS`) | GPU | ❌ | ❌ | Causal memory-based video transformer |
| **DiffuEraser** *(Li et al.)* | arXiv 2025 | ❌ Offline | High-VRAM GPU | ❌ | ❌ | Diffusion + BrushNet hallucination |
| **ROSE** *(arXiv:2508.18633)* | NeurIPS / arXiv 2025 | ❌ Offline | High-VRAM GPU (`Wan2.1`) | ✅ Shadow + reflection | ❌ | Diffusion transformer side-effect erasing |
| **Real-Time DR Privacy** *(Fane et al.)* | arXiv 2025 | ✅ Online (`~21 FPS @ 720p`) | RTX 3070 + **ZED 2i Depth** | ❌ | ⚠️ Fixed target | YOLOv11 + DSTT stereo-depth MR privacy |
| **StreamErase** *(arXiv:2610.20137)* | arXiv Oct 2026 | ✅ Streaming (`26 FPS`) | **NVIDIA H200 GPU** | ✅ Shadow-aware loss | ❌ | Sliding-window causal attention + sinks |
| **Noppl (Ours)** | **2026** | ✅ **Strictly Causal** | **Monocular RGB + Commodity CPU (`~15–25 FPS`)** | ✅ **CIE-LAB shadow + COCO held** | ✅ **`KEEP_HOST` + Click** | **CPU systems pipeline for stationary/slow RGB** |

---

<a id="sbi-en"></a>

## 3. Quantitative Evaluation (`AMD Ryzen 5 5600X` CPU)

### Table 1 — Real-Video Ground-Truth Benchmark (ICAR-CNR SBI Dataset, 5 Human Sequences, [`eval_sbi_real_gt.py`](benchmarks/eval_sbi_real_gt.py))

| Method | Full GT PSNR (dB) ↑ | Occluded-ROI GT PSNR (dB) ↑ | SSIM ↑ | Temporal $\text{MAD}_t$ ↓ | Main Thread (`ms` / `FPS`) ↑ | Total CPU (`ms/frame`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Telea (2004)** | `21.85 ± 3.17` | `14.50 ± 2.12` | `0.7765 ± 0.0814` | `6.978` | `41.23 ms` (`24.3 FPS`) | `41.23 ms` |
| **MI-GAN ONNX (ICCV 2023)** | `21.98 ± 3.42` | `14.32 ± 2.38` | `0.7784 ± 0.0932` | `12.347` | `519.35 ms` (`1.9 FPS`) | `519.35 ms` |
| **OpenCV MOG2 Restore** | `26.11 ± 3.92` | `19.16 ± 4.48` | `0.8599 ± 0.0707` | `3.314` | **`35.29 ms` (`28.3 FPS`)** | **`35.29 ms`** |
| **Naive Last-Seen Copy** | `27.53 ± 4.76` | `23.48 ± 3.23` | `0.8665 ± 0.0502` | **`2.759`** | `36.44 ms` (`27.4 FPS`) | `36.44 ms` |
| **Noppl (`seg_stride=1`, Every Frame)** | `28.33 ± 5.01` | `27.27 ± 4.40` | `0.8766 ± 0.0280` | `2.951` | `90.30 ms` (`11.1 FPS`) | `153.94 ms` |
| **Noppl (`seg_stride=2`, Default)** | **`28.56 ± 4.99`** | **`27.82 ± 3.39`** *(**`+4.34 dB`** vs Last-Seen)* | **`0.8791 ± 0.0267`** | `2.901` | `51.01 ms` (**`19.6 FPS`**) | `89.98 ms` |

* **Occlusion Clearance & Leakage:** Across the 5 real human SBI sequences, raw Apache-2.0 `RTMDet-Ins-tiny` masks clear **`94.7%`** of ground-truth foreground pixels, while Noppl's shadow/edge/tracker expansion clears **`97.8%`** (**`2.2%` residual foreground leakage**).
* **Controlled Synthetic Unit Ablation (`640×480`, [`eval_ablation.py`](benchmarks/eval_ablation.py)):** Verifies individual module mechanics (`Naive Last-Seen: 33.51 ± 0.58 dB` -> `+ Affine Glare/Exposure: 35.91 ± 0.92 dB` -> `+ CIE-LAB Shadow: 51.31 ± 3.76 dB`).

---

<a id="failures-en"></a>

## 4. Failure Modes & Limitations

1. **Permanent Cold-Start Occlusions (`t=0` Static Crowds):** Regions never revealed since frame 0 cannot use background restoration and fall back to the single-image `MI-GAN` prior.
2. **Displaced Static Objects (*Abandoned-Object Duality*):** When a background object is placed or moved (e.g., the suitcase in `HallAndMonitor`), stability gating requires `~25–30` stable frames before promoting the new state.
3. **Localized Lighting Gradients:** Global affine illumination matching ($\mathbf{a}_t \odot B_t + \mathbf{b}_t$) compensates camera auto-exposure and lens veiling glare, not localized spotlight beams.
4. **Permissive Licensing & Checksums:** Source code is **Apache-2.0**; default `RTMDet-Ins-tiny` ONNX weights are **Apache-2.0**; `MI-GAN` ONNX weights are **MIT** (with Places2 academic dataset terms noted in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)), verified by **SHA-256** on download.

---

## 📚 References & BibTeX

* **SBI Dataset:** Maddalena & Petrosino, *"Towards Benchmarking Scene Background Initialization"*, **SBMI Workshop / Pattern Recognition Letters**, 2015–2016.
* **InpaintFusion:** Mori, Schmalstieg, Kalkofen et al. (TU Graz / Keio), *"InpaintFusion: Incremental RGB-D Inpainting for 3D Scenes"*, **IEEE TVCG / ISMAR**, 2020.
* **E2FGVI:** Li et al., *"Towards An End-to-End Framework for Flow-Guided Video Inpainting"*, **CVPR 2022**.
* **ProPainter:** Zhou et al., *"ProPainter: Improving Propagation and Transformer for Video Inpainting"*, **ICCV 2023** (`arXiv:2309.03897`).
* **MI-GAN:** Sargsyan et al., *"MI-GAN: A Simple Baseline for Image Inpainting on Mobile Devices"*, **ICCV 2023**.
* **Online Memory-Based VIT:** Thiry et al., *"Towards Online Real-Time Memory-based Video Inpainting Transformers"*, **CVPR 2024** (`arXiv:2403.16161`).
* **DiffuEraser:** Li et al., *"DiffuEraser: A Diffusion Model for Video Inpainting"*, **arXiv:2501.10018**, 2025.
* **ROSE:** *"Remove Objects with Side Effects in Videos"*, **arXiv:2508.18633**, 2025.
* **Real-Time DR Privacy:** Fane et al., *"A Real-Time Diminished Reality Approach to Privacy in MR Collaboration"*, **arXiv:2509.10466**, 2025.
* **StreamErase:** *"StreamErase: Towards Ultra-Fast Streaming Video Erasing"*, **arXiv:2610.20137**, Oct 2026.

```bibtex
@software{ekici2026noppl,
  author  = {Ekici, Abdullah Feyyaz},
  title   = {Noppl: Zero-Depth, Glare-Compensated, Shadow-Suppressed Real-Time Causal Diminished Reality System on Commodity CPU},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/feyyazekici/Noppl},
  license = {Apache-2.0}
}
```

## 📄 License / Lisans

[Apache License 2.0](LICENSE) — Third-party weight & dataset notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Copyright © 2026 **Abdullah Feyyaz Ekici**.
