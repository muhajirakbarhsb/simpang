# PRD: simpang, studio open source untuk decision model

Status: draft · 2026-12-28

Bahasa: dokumen ini berbahasa Indonesia, tetapi README, UI, pesan CLI, dan pesan profil memakai bahasa Inggris. Data uji
utama tetap perintah berbahasa Indonesia dan campur.

## Ringkasan

Studio ini membantu developer memilih, menguji, dan melatih decision model tanpa harus menghafal aturan tiap model.
Pengguna memasukkan MCP atau YAML, lalu studio menyiapkan data, training, evaluasi, dan endpoint yang sesuai dengan
model pilihannya.

Masalahnya, decision model terlihat seragam dari luar tetapi berbeda cara pakainya. Banyak yang memakai format
System One dengan tiga jenis pertanyaan: `choice`, `noul` (ya/tidak), dan `score`. Batas konteks, cara tuning, dan
arti skor confidence-nya tidak sama.

Inti produknya adalah **profil model**: berkas yang mencatat karakteristik satu model dan tindakan yang wajib,
disarankan, atau dilarang. UI, validasi, dan training membaca profil yang sama.

## Pengguna dan batasan

Pengguna utamanya developer agent yang punya banyak tool dan ingin routing yang cepat, murah, dan terukur. Pengguna
kedua adalah ML engineer yang ingin mengatur LoRA sampai tingkat layer.

**Tujuan**

- Dari URL MCP sampai laporan model dasar tanpa menulis kode.
- Kesalahan konfigurasi tertangkap sebelum GPU menyala.
- Routing tanpa RAG: daftar tool dikirim langsung sebagai opsi jawaban.
- Model baru bisa ditambahkan lewat satu profil dan satu adapter.
- Kasus contoh utama memakai perintah berbahasa Indonesia, termasuk bahasa campur.

**Di luar cakupan**

- Fine-tuning LLM generatif, chat, atau RL.
- Layanan hosting berbayar, multi-tenant, dan billing.
- Menjalankan tool MCP saat membuat data. Studio hanya membaca daftar dan skema tool.

## Profil model

Tiga model pertama dipilih karena cara adaptasinya berbeda, sehingga menguji apakah konsep profil benar-benar berguna.

| Model | Karakteristik | Yang harus dilakukan studio |
|---|---|---|
| [Nemotron 3.5 Decision 8B](https://build.nvidia.com/nvidia/nemotron-3.5-decision-8b/modelcard) | Sampai 256 opsi per pertanyaan, tetapi 26 lewat server Transformers. Konteks 131.072 token. Confidence tidak terkalibrasi. | Latih dari bobot BF16 dan [tolak NVFP4](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision). Minta GPU di atas 18 GiB. Pakai mode accuracy sebagai default. Cari ambang confidence dari data validasi. |
| [Kev 0.8B, 4B, 9B](https://github.com/jaredpalmer/kev) | LoRA dan pointer head di atas Qwen3.5. Konteks tervalidasi 8.192 token. Urutan opsi bisa mengubah jawaban. | Mulai dari checkpoint rilis, bukan model dasar Qwen. Hitung ulang temperature setelah tuning. Uji dengan urutan opsi diacak. |
| [Laya](https://www.scriptbyai.com/jev-open-source-alternatives/) | Encoder kecil yang bisa jalan di CPU. Input di atas 8.192 token dialihkan ke model pembaca lain. | Latih decision head per pertanyaan, bukan LoRA. Sembunyikan pengaturan layer. Peringatkan soal lisensi terpisah untuk komponen continuous learning. |

Model lain masuk sebagai **evaluasi saja** sampai jalur tuning lokalnya terbukti. Contohnya
[Clef](https://blog.cloudflare.com/clef-decision-models), yang tuning-nya ditawarkan lewat layanan Cloudflare. Jev
menjadi pembanding lewat API karena bobotnya tidak dirilis.

### Isi satu profil

Contoh berikut adalah usulan skema, bukan format resmi dari pembuat model. Lihat `profiles/`.

```yaml
id: nemotron-3.5-decision-8b
question_types: [choice, noul, score]
limits:
  max_options: 256
  max_options_by_server: {transformers: 26}
  context_tokens: 131072
tuning:
  method: lora
  allowed_precision: [bf16]
  frozen: [embeddings, decision_head]
  target_groups: [attention, mlp]
  min_vram_gib: 24
confidence:
  calibrated: false
  after_training: fit_threshold
rules:
  - when: precision == nvfp4
    level: block
    message: Pakai checkpoint BF16, lalu kuantisasi setelah training.
```

Setiap aturan punya tingkat `block`, `warn`, atau `suggest`, plus alasan dan tautan sumber. Dengan begitu pengguna
tahu apa yang harus dilakukan dan kenapa.

### Pilihan sampai tingkat layer

Mode Simple memakai setelan dari profil. Mode Expert menampilkan peta layer untuk memilih target LoRA, rank, dan
layer beku, tetapi hanya untuk bagian yang memang didukung model.

Nemotron 3.5 Decision adalah Transformer, bukan Mamba. Kontrol Mamba baru muncul bila ada profil decision model yang
memakai layer tersebut.

## Alur dan kebutuhan

1. **Hubungkan:** masukkan URL MCP, YAML, atau trace agent.
2. **Pilih model:** studio menyarankan model dari jumlah opsi, panjang input, dan GPU yang tersedia.
3. **Siapkan data:** LLM membuat skenario, lalu pengguna menyetujui, mengubah, atau membuang labelnya.
4. **Ukur model dasar:** bila sudah memenuhi target, studio menyarankan berhenti di sini.
5. **Latih:** pemeriksaan awal berjalan dulu, baru job GPU dimulai.
6. **Bandingkan dan pakai:** lihat hasil sebelum dan sesudah, lalu ekspor atau jalankan endpoint.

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

## Arsitektur dan deployment

Lima lapisan: UI → API → registry profil + pemeriksaan awal → worker (data, evaluasi, training lewat adapter per
model) → penyimpanan (Postgres, dataset, adapter). Hasil dari endpoint kembali menjadi trace, lalu bisa dipakai untuk
memperbaiki dataset berikutnya.

- **Lokal, jalur utama:** `docker compose up` menjalankan UI, API, Postgres, dan worker.
- **Uji coba di cloud:** Cloud Run service untuk UI dan API, serta Cloud Run job untuk training. Dataset dan adapter
  disimpan di Cloud Storage.
- **Batas job:** task GPU di Cloud Run dibatasi [satu jam](https://exodus.elim.io/blog/gpus-on-cloud-run), sehingga
  checkpoint dan resume wajib ada.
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
| 0. Pembuktian | CLI, data uji, dan skor model dasar Nemotron | Masih ada ruang perbaikan yang jelas |
| 1. Tuning | Training Nemotron, laporan sebelum dan sesudah | Kenaikan melewati margin kesalahan |
| 2. Studio v0.1 | UI dari impor MCP sampai perbandingan, tiga profil model | Orang lain berhasil memasangnya dari README |
| 3. Studio v0.2 | Training Kev dan Laya, peta layer, impor Langfuse | Ada pengguna atau kontributor di luar pembuat |

### Risiko

- **Model cepat berubah:** profil diberi versi, tanggal cek, dan tautan sumber.
- **Data sintetis terlalu mudah:** data uji ditulis terpisah dan memuat kasus ambigu.
- **Cakupan melebar:** model tanpa jalur tuning lokal tetap berstatus evaluasi saja.
- **Deskripsi tool berbahaya:** teks dari MCP diperlakukan sebagai data, bukan instruksi untuk LLM pembuat skenario.

### Pertanyaan terbuka

- [x] Apa nama proyeknya? → **simpang**
- [ ] MCP publik mana yang menjadi contoh kedua selain GitHub?
- [ ] Apakah aturan pemberi kerja mengizinkan proyek ini dirilis atas nama pribadi?
- [ ] LLM mana yang dipakai membuat data, dan apakah ketentuannya mengizinkan hasilnya untuk melatih model lain?
