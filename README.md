# Face Anti-Spoofing (FAS) - DAC Find IT! Data Science

Proyek ini merupakan *submission* untuk lomba **Data Science DAC Find IT!**
Dikerjakan oleh dua orang partisipan:
- **M Ikhbar A**
- **Zaka Hanif Nabalah**

---

## Deskripsi Pipeline
Notebook `findit-barunyobadata.ipynb` mengimplementasikan *pipeline* **Face Anti-Spoofing (FAS)** secara komprehensif (end-to-end) yang terdiri dari 5 tahapan utama:

| Tahap | Penjelasan |
|---|---|
| **1. Preprocessing** | Strategi pengelolahan data mutakhir (*multi-detector dengan fallback*): <br> - **InsightFace RetinaFace** (Utama, model *buffalo_l*)<br> - **MTCNN** (Sebagai fallback jika InsightFace gagal)<br> - **Padding ke Square** (Cadangan terakhir). <br> Memastikan semua area fitur wajah di-*crop* seragam menggunakan margin longgar 70% pada resolusi tangkapan `480x480` piksel. Efek *sharpening* dinonaktifkan agar tidak merusak artefak asli/tekstur gambar. |
| **2. Depth Prediction** | Ekstraksi *depth map* `.npy` untuk kelas *realperson* diinisialisasi menggunakan bantuan dari MiDaS DPT-Large. |
| **3. Modelling** | Arsitektur utama berdasar pada **ViT-Large (DINOv3)** disertakan metode *multi-head* unuk mengklasifikasi liveness biner, spesifik *spoof-type*, hingga head sekunder (*depth aux*). |
| **4. Inference** | Penerapan Test-Time Augmentation (TTA) (*original image* + *flip*) dilengkapi *hierarchical decision*. |
| **5. Submission** | Pembuatan hasil akhir identifikasi pada *data test* dan dimuat dalam berformat laporan CSV. |

**Tujuan Kelas (Classes)**: `fake_mannequin`, `fake_mask`, `fake_printed`, `fake_screen`, `fake_unknown`, `realperson`.

---

##  Tata Cara Menjalankan Notebook (Rekomendasi Google Colab)

Notebook ini sangat disarankan untuk dijalankan pada peranti lunak berbasis **Google Colab** dan mengaktifkan akselerator **T4 GPU** dikarenakan kompleks komputasi pada detektor wajah hingga skala model ViT yang masif. 

### Langkah-langkah Instalasi & Penggunaan:

1. **Upload Notebook ke Google Colab**
   - Bukalah Google Colab (`colab.research.google.com`) dan lakukan upload file *notebook* `findit-barunyobadata.ipynb`.

2. **Aktifkan Akselerator T4 GPU**
   - Klik menu **Runtime** > **Change runtime type**.
   - Pada pilihan *Hardware accelerator*, pilih tipe **T4 GPU**, lalu klik Simpan.

3. **Pemuatan Dataset**
   - Perhatikan lokasi *directory paths* dataset di dalam kelas `Config`. Ubahlah `train_input_dir` dan `test_input_dir` sesuai dengan direktori penyimpanan yang tersedia di Google Drive Anda (jangan lupa tambahkan `drive.mount()` jika menjalankan via GDrive) atau *enivronment* setara.

4. **Instalasi Dependencies (Bila diperlukan)**
   - Jalankan instalasi *package* Python yang dibutuhkan jika belum terdapat pada komputasi, contohnya `insightface`, `facenet-pytorch`, dan integrasinya.

5. **Eksekusi Pipeline**
   - Jalankan kumpulan kode prasyarat (*cells*) secara utuh dari atas hingga paling bawah (*Run All*). 
   - Modul akan menjalankan deteksi wajah pada setiap foto, lalu mengolahnya berdasarkan sistem detektor utama atau *fallback*. 
   - Hasil foto pre-processing (*crop* berfokus ke tekstur resolusi tinggi) akan disimpan pada *path* direktori output (spt. `processed_dataset_v5_texture`). Laporan rincian juga akan tercetak ke dalam report dan visualisasi sampel *grid*.

dataset bisa diunggah di link berikut
ready to use dataset: [relabeled_dataset.zip](https://drive.google.com/file/d/1uU31dw_iRUyYMr82rKV9zeC3DT9ilf2t/view?usp=sharing)
processed dataset : [processed_dataset_v5_texture.zip](https://drive.google.com/file/d/1LoGgY-Bq9xtCbHlTQgIlousO5RZWvcEM/view?usp=drive_link)