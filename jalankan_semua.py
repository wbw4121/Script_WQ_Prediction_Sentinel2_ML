#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MENJALANKAN SEMUA ANALISIS LANJUTAN SEKALIGUS
=============================================
Urutan langkah (nama dipakai di --langkah):
  kroscek      kroscek_titik_manual.py          -> hasil_kroscek/
  seminar      seminar_8param.py                -> hasil_seminar_8param/
  validasi     validasi_tiga_arah.py (acak)     -> hasil_validasi/
  validasi_grup validasi_tiga_arah.py (grup)    -> hasil_validasi_grup/
  banding      bandingkan_protokol.py           -> hasil_banding_protokol/
  dinamika     analisis_dinamika.py             -> hasil_dinamika/
  tss          analisis_tss_musim.py            -> hasil_tss_musim/
  profil       profil_longitudinal_model.py     -> hasil_profil_model/

Contoh:
  python jalankan_semua.py                         (semua langkah, ±45 menit)
  python jalankan_semua.py --cepat                 (tanpa kurva belajar, ±20 menit)
  python jalankan_semua.py --langkah dinamika tss  (hanya langkah tertentu)
  python jalankan_semua.py --tahap3 hasil_tahap3_jarak --acak hasil_tahap5acak_jarak --grup hasil_tahap5grup_jarak --akhiran _jarak
"""
import argparse, os, subprocess, sys, time

LANGKAH = ["kroscek", "seminar", "validasi", "validasi_grup", "banding", "dinamika", "tss", "profil"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langkah", nargs="*", default=LANGKAH, choices=LANGKAH)
    ap.add_argument("--tahap3", default="hasil_tahap3", help="folder dataset_latih_w1.csv, grup_fitur.json, prediksi_A_perscene_fitur.csv.gz")
    ap.add_argument("--acak", default="hasil_tahap5acak_normal", help="folder semua_kombinasi.csv protokol acak")
    ap.add_argument("--grup", default="hasil_tahap5grup_normal", help="folder semua_kombinasi.csv protokol grup")
    ap.add_argument("--onlimo", default="hasil_qc/onlimo_bersih.csv")
    ap.add_argument("--manual", default="manual_kapuas.xlsx")
    ap.add_argument("--terpilih", default="manual_kapuas_terpilih.csv")
    ap.add_argument("--points", default="kapuas_points_gee.csv")
    ap.add_argument("--targets", nargs="*", default=None, help="mis. --targets DO TSS (bawaan 8 parameter)")
    ap.add_argument("--cepat", action="store_true", help="lewati kurva belajar")
    ap.add_argument("--akhiran", default="", help="akhiran nama folder keluaran, mis. _jarak")
    a = ap.parse_args()

    py = sys.executable
    T = lambda f: os.path.join(a.tahap3, f)
    data, groups, scene = T("dataset_latih_w1.csv"), T("grup_fitur.json"), T("prediksi_A_perscene_fitur.csv.gz")
    kacak, kgrup = os.path.join(a.acak, "semua_kombinasi.csv"), os.path.join(a.grup, "semua_kombinasi.csv")
    o = lambda n: n + a.akhiran
    tg = (["--targets"] + a.targets) if a.targets else []

    perlu = [data, groups, scene, kacak, kgrup, a.onlimo, a.terpilih, a.points, "tahap5_pemodelan.py"]
    if "kroscek" in a.langkah and os.path.exists("kroscek_titik_manual.py"):
        perlu.append(a.manual)
    hilang = [f for f in perlu if not os.path.exists(f)]
    if hilang:
        print("Berkas berikut tidak ditemukan (cek nama folder / argumen):")
        for f in hilang:
            print("  -", f)
        sys.exit(1)

    kat = os.path.join(o("hasil_kroscek"), "kategori_sampel.csv")
    val = ["--data", data, "--groups", groups, "--onlimo", a.onlimo, "--lab", a.terpilih, "--scene", scene]
    if os.path.exists(kat) or "kroscek" in a.langkah:
        val += ["--kategori", kat]
    cmd = {
        "kroscek": ["kroscek_titik_manual.py", "--manual", a.manual, "--terpilih", a.terpilih, "--points", a.points,
                    "--out", o("hasil_kroscek")],
        "seminar": ["seminar_8param.py", "--data", data, "--groups", groups, "--kombinasi", kacak, "--onlimo", a.onlimo,
                    "--out", o("hasil_seminar_8param")],
        "validasi": ["validasi_tiga_arah.py", *val, "--kombinasi", kacak, "--protokol", "acak",
                     "--out", o("hasil_validasi"), *(["--no-lc"] if a.cepat else []), *tg],
        "validasi_grup": ["validasi_tiga_arah.py", *val, "--kombinasi", kgrup, "--protokol", "grup",
                          "--out", o("hasil_validasi_grup"), *tg],
        "banding": ["bandingkan_protokol.py", "--acak", o("hasil_validasi"), "--grup", o("hasil_validasi_grup"),
                    "--out", o("hasil_banding_protokol")],
        "dinamika": ["analisis_dinamika.py", "--onlimo", a.onlimo, "--data", data, "--points", a.points, "--out", o("hasil_dinamika")],
        "tss": ["analisis_tss_musim.py", "--onlimo", a.onlimo, "--data", data, "--lab", a.terpilih, "--out", o("hasil_tss_musim")],
        "profil": ["profil_longitudinal_model.py", "--data", data, "--groups", groups, "--kombinasi-acak", kacak,
                   "--kombinasi-grup", kgrup, "--scene", scene, "--points", a.points, "--onlimo", a.onlimo,
                   "--out", o("hasil_profil_model"), *tg],
    }
    if a.targets and "banding" in a.langkah:
        print("Catatan: 'banding' membaca hasil validasi; dengan --targets hanya parameter itu yang ada.")
    for k in LANGKAH:
        if k not in a.langkah:
            continue
        if k in ("kroscek", "seminar") and not os.path.exists(cmd[k][0]):
            print(f"[{k}] {cmd[k][0]} tidak ada di folder ini – langkah dilewati."); continue
        if k in ("validasi", "validasi_grup") and not os.path.exists(kat):
            print(f"[{k}] kategori_sampel.csv tidak ada – validasi dijalankan tanpa pengelompokan kategori sampel.")
        t0 = time.time()
        print(f"\n=== [{k}] {' '.join(cmd[k][:1])} ===", flush=True)
        r = subprocess.run([py] + cmd[k])
        if r.returncode != 0:
            print(f"[{k}] GAGAL (kode {r.returncode}). Langkah berikutnya dihentikan."); sys.exit(r.returncode)
        print(f"[{k}] selesai dalam {(time.time() - t0) / 60:.1f} menit", flush=True)
    print("\nSemua langkah selesai.")


if __name__ == "__main__":
    main()
