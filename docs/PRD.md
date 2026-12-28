# PRD: simpang, ubah tool MCP-mu menjadi router kecil yang terukur

Status: draft · 2026-12-28

Bahasa: dokumen ini berbahasa Indonesia, tetapi README, UI, pesan CLI, dan pesan profil memakai bahasa Inggris. Data uji
utama tetap perintah berbahasa Indonesia dan campur.

## Ringkasan

**Positioning:** *Turn your MCP tools into a small, measured router.*

Kebanyakan agent memakai LLM besar di setiap giliran hanya untuk memutuskan tool mana yang dipanggil. simpang
membuktikan dengan angka apakah decision model kecil bisa menggantikan peran itu dengan lebih cepat dan murah, lalu
membangun router-nya: dari URL MCP atau YAML, simpang menyiapkan dataset routing yang direview manusia, mengukur
model kecil terhadap LLM besar, melatih hanya bila sepadan, dan menyajikan endpoint router dengan fallback ke LLM
saat confidence rendah.

Masalahnya, decision model terlihat seragam dari luar tetapi berbeda cara pakainya. Banyak yang memakai format
System One dengan tiga jenis pertanyaan: `choice`, `noul` (ya/tidak), dan `score`. Batas konteks, cara tuning, dan
arti skor confidence-nya tidak sama.

Dua inti produknya:

1. **Evaluasi yang jujur**: data uji terpisah, interval kepercayaan, akurasi per tool, kasus "tidak perlu tool",
   pengaruh urutan opsi, dan perbandingan biaya/latensi dengan LLM besar. Bagian ini berguna sendiri, bahkan tanpa
   training.
2. **Profil model**: berkas yang mencatat karakteristik satu model dan tindakan yang wajib, disarankan, atau dilarang.
   UI, validasi, dan training membaca profil yang sama.

### Pembeda dengan alat fine-tuning (Unsloth, NeMo AutoModel)

Alat fine-tuning menjawab "bagaimana melatih model ini lebih cepat dan hemat". simpang menjawab "tool mana yang
harus dipanggil agent-ku, dan apakah model kecil bisa melakukannya sebaik LLM-ku". Pengguna membawa tool MCP, bukan
dataset; hasilnya router plus bukti bahwa router itu cukup baik. Bila model dasar sudah memenuhi target, simpang
menyarankan berhenti tanpa memakai GPU. Training adalah satu langkah saja, dan adapter simpang boleh memakai alat
fine-tuning tersebut sebagai engine. simpang tidak bersaing di kecepatan training.

## Pengguna dan batasan

Pengguna utamanya developer agent yang punya banyak tool dan ingin routing yang cepat, murah, dan terukur. Pengguna
kedua adalah ML engineer yang ingin mengatur LoRA sampai tingkat layer.

**Tujuan**

- Dari URL MCP sampai laporan "model kecil vs LLM besar" (akurasi, latensi, biaya) tanpa menulis kode.
- Kesalahan konfigurasi tertangkap sebelum GPU menyala.
- Routing tanpa RAG: daftar tool dikirim langsung sebagai opsi jawaban.
- Model baru bisa ditambahkan lewat satu profil dan satu adapter.
- Router yang dihasilkan bisa dipakai langsung, dengan fallback ke LLM di bawah ambang confidence.
- Kasus contoh utama memakai perintah berbahasa Indonesia, termasuk bahasa campur.

**Di luar cakupan**

- Fine-tuning LLM generatif, chat, atau RL.
- Bersaing dengan alat fine-tuning dalam kecepatan atau efisiensi training.
- Layanan hosting berbayar, multi-tenant, dan billing.
- Menjalankan tool MCP saat membuat data. Studio hanya membaca daftar dan skema tool.

## Profil model

**Cakupan: hanya decision model kecil.** Model non-generatif yang memberi probabilitas untuk setiap opsi dalam satu
forward pass, dengan setiap varian maksimal **10B parameter**. Loader profil menolak varian yang lebih besar, jadi
Kev-27B dan Clef (27B) tidak masuk. Model hosted (Jev) dan LLM besar hanya menjadi pembanding di laporan evaluasi.

Tiga model yang bisa dilatih dipilih karena cara adaptasinya berbeda, sehingga menguji apakah konsep profil
benar-benar berguna. Fakta di bawah sudah dicek ke sumber pada 2026-12-28; yang belum terbukti ditandai *belum
terverifikasi* dan tidak boleh menjadi aturan `block`.

| Model | Karakteristik (terverifikasi) | Yang harus dilakukan studio |
|---|---|---|
| [Nemotron 3.5 Decision 8B](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision) | Encoder Ministral 3, 34 layer, dibaca dua arah, tidak menghasilkan teks; 8,49B parameter (~17 GB BF16). Posisi sampai 262.144 (YaRN), tetapi recipe training memakai 8.192 token dan melewati pertanyaan yang lebih panjang. Mode baca default: satu pertanyaan per baca. Butuh Transformers ≥ 5.23. *Belum terverifikasi:* batas 256 opsi (26 lewat server Transformers), kalibrasi bawaan, lisensi. | Latih dari BF16, tolak NVFP4/FP8 (recipe berhenti di setup). LoRA rank 32 ke attention + MLP, embeddings dan decision head dibekukan. Inferensi ~16 GiB, LoRA ~18 GiB untuk prompt pendek. Cari ambang confidence dari data validasi (recipe melaporkan ECE dan Brier). |
| [Kev 0.8B, 4B, 9B](https://github.com/jaredpalmer/kev) | LoRA rank 16 + pointer head di atas Qwen3.5-Base, Apache-2.0, API sama dengan System One. Konteks tervalidasi 8.192 token. Temperature sudah disertakan di tiap checkpoint. | Mulai dari checkpoint rilis (`--init_from`): dari model dasar Qwen hasilnya 0,33 vs 0,84. Rencanakan ~1.000 contoh (400 masih sebatas noise). Uji dengan urutan opsi diacak (*belum terverifikasi* bahwa urutan mengubah jawaban). |
| [Laya](https://huggingface.co/convaiinnovations/laya) ([repo](https://github.com/NandhaKishorM/laya)) | Encoder non-autoregresif, Apache-2.0. Multilingual 322M (mmBERT, konteks 1.024, bisa sampai 8.192), Inggris 421M (konteks 512). Input panjang dialihkan ke engine vega (reader 0,8B beku, 73.728 token). Model dasar hampir acak tanpa training. | Pakai varian multilingual untuk bahasa Indonesia. Encoder di-fine-tune penuh (RLCD), vega melatih head per pertanyaan; tidak ada jalur LoRA. *Belum terverifikasi:* latensi CPU dan lisensi terpisah untuk continuous learning. |

Model lain masuk sebagai **evaluasi saja**:
[Clef-flash](https://blog.cloudflare.com/clef-decision-models) (Qwen3.5-9B beku + adapter, Apache-2.0, bobot terbuka)
sampai ada recipe tuning lokal resmi, karena tuning-nya baru ditawarkan sebagai layanan Cloudflare. Jev menjadi
pembanding lewat API karena bobotnya tidak dirilis.

### Isi satu profil

Contoh berikut (dipersingkat) adalah usulan skema, bukan format resmi dari pembuat model. Versi lengkap ada di
`profiles/`.

```yaml
id: nemotron-3.5-decision-8b
status: tunable
question_types: [choice, noul, score]
variants:
  - {name: 8b, params_b: 8.49, context_tokens: 262144}
limits:
  training_max_tokens: 8192
  read_mode_default: single
tuning:
  method: lora
  lora: {rank: 32, alpha: 64}
  frozen: [embeddings, decision_head]
  allowed_precision: [bf16]
  lora_peak_vram_gib: 18
unverified:
  - Up to 256 options, 26 through the Transformers server
rules:
  - when: precision == "nvfp4"
    level: block
    message: Post-train the BF16 checkpoint and quantize afterwards.
    source: https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision
```

Setiap aturan punya tingkat `block`, `warn`, atau `suggest`, plus alasan dan tautan sumber. Aturan yang belum
terverifikasi (`verified: false`) hanya boleh `warn` atau `suggest`. Dengan begitu pengguna tahu apa yang harus
dilakukan, kenapa, dan seberapa yakin sumbernya.

### Pilihan sampai tingkat layer

Mode Simple memakai setelan dari profil. Mode Expert menampilkan peta layer untuk memilih target LoRA, rank, dan
layer beku, tetapi hanya untuk bagian yang memang didukung model.

Nemotron 3.5 Decision adalah encoder Transformer (Ministral 3), bukan Mamba. Kontrol Mamba baru muncul bila ada profil decision model yang
memakai layer tersebut.

## Alur dan kebutuhan

1. **Hubungkan:** masukkan URL MCP, YAML, atau trace agent.
2. **Pilih model:** studio menyarankan model dari jumlah opsi, panjang input, dan GPU yang tersedia.
3. **Siapkan data:** LLM membuat skenario, lalu pengguna menyetujui, mengubah, atau membuang labelnya.
4. **Ukur model dasar:** bila sudah memenuhi target, studio menyarankan berhenti di sini.
5. **Latih:** pemeriksaan awal berjalan dulu, baru job GPU dimulai.
6. **Bandingkan dan pakai:** lihat hasil sebelum dan sesudah, lalu ekspor atau jalankan endpoint dalam salah satu
   mode:
   - **router**: model kecil memilih tool; di bawah ambang confidence, keputusan dikembalikan ke LLM;
   - **pre-selector**: model kecil memilih top-k tool, lalu LLM memutuskan dari daftar pendek itu. Lebih aman, dan
     tetap menghemat token walaupun LLM-nya sudah akurat.

MCP hanya menyediakan pilihan jawaban. Label yang benar tetap berasal dari trace atau dari data sintetis yang
direview manusia.

| Kebutuhan | Kriteria diterima | Prioritas |
|---|---|---|
| Impor MCP dan YAML | Nama, deskripsi, dan skema tool tampil; tidak ada tool yang dieksekusi | P0 |
| Registry profil | Tiga profil awal lolos validasi skema dan setiap aturan punya sumber | P0 |
| Pemeriksaan awal | Presisi, VRAM, konteks, dan jumlah opsi diperiksa sebelum job dibuat | P0 |
| Review dataset | Label bisa diubah di UI dan asal tiap data tercatat | P0 |
| Evaluasi | Model dasar dan hasil tuning memakai data uji yang sama | P0 |
| Training Nemotron | Job bisa dipantau, dihentikan, dan dilanjutkan dari checkpoint | P0 |
| Training Kev dan Laya | Memakai alur UI yang sama lewat adapter masing-masing | P1 |
| Peta layer | Pilihan yang tidak didukung profil tidak bisa dipilih | P1 |
| Impor trace Langfuse | Trace dapat dipetakan menjadi state, opsi, dan label | P1 |
| Routing dua tahap | Daftar tool besar dibagi menjadi pilihan server lalu tool | P2 |

Opsi "tidak perlu tool" dan "perlu klarifikasi" selalu tersedia di dataset routing. Tanpa keduanya, model dipaksa
memilih tool untuk setiap pesan.

## Proyek serupa

| Proyek | Apa | Bedanya dengan simpang |
|---|---|---|
| [llama-mcp-router](https://github.com/u9401066/llama-mcp-router) | Menyaring tool sebelum dikirim ke model llama.cpp; selector bisa diganti (Laya, BM25) | Paling dekat. simpang mengukur dan melatih selector-nya, dan bisa mengekspor selector untuk router seperti ini |
| [MCPTune](https://pypi.org/project/mcptune/) | Fine-tune LM generatif kecil untuk memanggil tool satu server MCP | simpang memakai decision model non-generatif dan mendahulukan evaluasi |
| [MCP Semantic Tool Routing Benchmark](https://github.com/amrittmishra/mcp-semantic-tool-routing-benchmark) | Benchmark routing berbasis embedding, server sintetis | simpang membuat dataset dari tool milik pengguna, dimulai dari bahasa Indonesia |
| [Switchcraft](https://www.alphaxiv.org/abs/2605.07112.md) | Router kecil yang memilih LLM mana untuk tool call | simpang memilih tool, bukan model |
| [LiveMCPBench](https://arxiv.org/pdf/2508.01780), [RAG-MCP](https://arxiv.org/pdf/2505.03275) | Benchmark agent dan pemilihan tool lewat retrieval | Referensi riset untuk evaluasi |

Temuan yang membentuk rencana: llama-mcp-router melaporkan model 27B yang diberi 41 tool sudah benar 96%, sementara
pre-seleksi memangkas token prompt 73%. Karena itu laporan simpang menempatkan **biaya dan latensi** sejajar dengan
akurasi, dan mode pre-selector menjadi bagian dari v1.

## Tempat menjalankan evaluasi

`simpang eval` berjalan di laptop; model dijalankan lewat adapter, lokal atau lewat API.

| Model | Tempat | Catatan |
|---|---|---|
| Laya multilingual (322M) | Laptop (CPU/Mac) | Jalur tercepat untuk mencoba |
| Kev 0.8B | Laptop (Mac M-series) atau GPU kecil | |
| Kev 4B / 9B | GPU 16–24 GB (Kaggle T4, sewa per jam) | |
| Nemotron 8B | GPU ≥ 24 GB (L4, A10, 4090) | T4 16 GB terlalu mepet untuk BF16 |
| Clef-flash | API Workers AI | Tanpa GPU sendiri |
| LLM pembanding | API | Diukur akurasi, latensi, dan biaya |

Tahap 0 dirancang bisa dijalankan gratis atau hampir gratis.

## Arsitektur dan deployment

Lima lapisan: UI → API → registry profil + pemeriksaan awal → worker (data, evaluasi, training lewat adapter per
model) → penyimpanan (Postgres, dataset, adapter). Hasil dari endpoint kembali menjadi trace, lalu bisa dipakai untuk
memperbaiki dataset berikutnya.

- **Lokal, jalur utama:** `docker compose up` menjalankan UI, API, Postgres, dan worker.
- **Uji coba di cloud:** Cloud Run service untuk UI dan API, serta Cloud Run job untuk training. Dataset dan adapter
  disimpan di Cloud Storage.
- **Batas job:** task GPU di Cloud Run dibatasi [satu jam](https://exodus.elim.io/blog/gpus-on-cloud-run) (tanpa
  GPU 168 jam; sumber sekunder, cek ulang ke halaman quotas Google), sehingga checkpoint dan resume wajib ada.
- **Rahasia:** API key dan token MCP dienkripsi, tidak ditulis ke log, dan tidak ikut diekspor bersama dataset.
- **Lisensi:** Apache-2.0 untuk kode studio. Bobot tiap model tetap mengikuti lisensi aslinya.

## Evaluasi dan metrik sukses

Bukti utama proyek ini adalah kenaikan akurasi pada data uji yang tidak pernah dipakai saat training. Semua target di
bawah adalah usulan awal.

| Ukuran | Target v1 |
|---|---|
| Data uji routing berbahasa Indonesia | Minimal 200 perintah, semua label dicek manusia |
| Data latih | Sekitar 1.000 contoh |
| Kenaikan akurasi dibanding model dasar | Minimal 10 poin, dengan interval kepercayaan ditampilkan |
| Pemeriksaan awal | Semua konfigurasi salah di test suite tertolak sebelum GPU dipakai |
| Pemasangan sampai laporan model dasar | Di bawah 30 menit, di luar waktu unduh model |

Angka 1.000 mengacu pada pengalaman [Kev](https://github.com/jaredpalmer/kev): 400 contoh hanya memberi kenaikan
sebesar noise. Dengan 200 data uji dan akurasi 75%, margin kesalahannya sekitar ±6 poin.

Laporan juga mencakup akurasi per tool, kasus "tidak perlu tool", latensi, biaya, pengaruh urutan opsi, dan akurasi
pada tiap ambang confidence. Satu LLM besar menjadi pembanding.

**Syarat lanjut:** bila model dasar sudah di atas 90%, fokus beralih ke benchmark dan studio evaluasi. Training tidak
dipaksakan.

## Tahapan, risiko, dan pertanyaan terbuka

Setiap tahap menghasilkan sesuatu yang bisa dipublikasikan, sehingga proyek tetap bernilai bila berhenti lebih awal.

| Tahap | Hasil | Syarat lanjut |
|---|---|---|
| 0. Ukur | Impor MCP, data uji routing berbahasa Indonesia (200+ perintah, dicek manusia), `simpang eval`: model kecil vs LLM besar pada akurasi, latensi, dan biaya | Ada selisih yang jelas dan layak dikejar |
| 1. Tuning | Tuning Nemotron dan Kev lewat adapter, laporan sebelum dan sesudah dengan interval kepercayaan | Kenaikan melewati margin kesalahan |
| 2. Router | Endpoint router dari model hasil tuning, dengan fallback ke LLM di bawah ambang confidence | Orang lain berhasil memasangnya dari README |
| 3. Studio | UI dari impor MCP sampai perbandingan, Laya, peta layer, impor trace Langfuse | Ada pengguna atau kontributor di luar pembuat |

### Risiko

- **Model cepat berubah:** profil diberi versi, tanggal cek, dan tautan sumber.
- **Data sintetis terlalu mudah:** data uji ditulis terpisah dan memuat kasus ambigu.
- **Cakupan melebar:** model tanpa jalur tuning lokal tetap berstatus evaluasi saja.
- **LLM besar sudah cukup murah:** dengan prompt caching, router LLM bisa jadi cukup murah dan akurat. Laporan tahap 0
  harus menjawab ini secara jujur; bila model kecil tidak unggul, hasilnya tetap dipublikasikan sebagai benchmark.
- **Hanya jadi pembungkus recipe:** pembuat model sudah punya recipe sendiri. Nilai simpang ada di dataset, evaluasi,
  dan router, bukan di training.
- **Deskripsi tool berbahaya:** teks dari MCP diperlakukan sebagai data, bukan instruksi untuk LLM pembuat skenario.

### Pertanyaan terbuka

- [x] Apa nama proyeknya? → **simpang**
- [ ] MCP publik mana yang menjadi contoh kedua selain GitHub?
- [ ] Apakah aturan pemberi kerja mengizinkan proyek ini dirilis atas nama pribadi?
- [ ] LLM mana yang dipakai membuat data, dan apakah ketentuannya mengizinkan hasilnya untuk melatih model lain?
