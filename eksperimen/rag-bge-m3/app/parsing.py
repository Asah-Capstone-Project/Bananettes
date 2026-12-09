# Parsing PDF: bagian-bagian terstruktur (judul, sub-judul, paragraf, bullet, tabel).

import re, os, glob
import pymupdf

# Perbaikan typo yang ada di dokumen sumber.
PERBAIKAN_TYPO = [
    (r"\bMemerika\b", "Memeriksa"),
    (r"\bTeksur\b", "Tekstur"),
    (r"\bproduks\b", "produksi"),
    (r"\bmencocokannya\b", "mencocokkannya"),
]

def bersihkan_teks(t: str) -> str:
    t = t.replace("\u00a0", " ").replace("\u200b", "")
    t = re.sub(r"\s+", " ", t).strip()

    for pola, ganti in PERBAIKAN_TYPO:
        t = re.sub(pola, ganti, t)
    return t

def nama_dokumen(path: str) -> str:
    n = os.path.splitext(os.path.basename(path))[0]
    n = n.replace("_-_", " - ").replace("_", " ")
    n = re.sub(r"\s*-\s*Bananettes\s*$", "", n, flags=re.I)
    n = re.sub(r"\s*\(\d+\)\s*$", "", n)
    return n.strip()

def _is_bold(span):
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()

def ekstrak_elemen_halaman(page):
    # Mengembalikan daftar elemen (baris teks & tabel)
    tabel = page.find_tables().tables
    rect_tabel = [pymupdf.Rect(t.bbox) + (-3, -3, 3, 3) for t in tabel]
    tinggi = page.rect.height
    elemen = []

    for blk in page.get_text("dict")["blocks"]:
        if blk["type"] != 0:
            continue
        for ln in blk["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            teks = bersihkan_teks("".join(s["text"] for s in spans))
            if not teks:
                continue
            x0, y0, x1, y1 = ln["bbox"]

            # buang footer / watermark logo
            if any("petitcochon" in s["font"].lower() for s in spans):
                continue
            if teks.upper() == "BANANETTES" and y0 > 0.85 * tinggi:
                continue

            # buang teks yang berada di dalam tabel (tabel diproses terpisah)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(r.contains(pymupdf.Point(cx, cy)) for r in rect_tabel):
                continue
            elemen.append(dict(
                tipe="baris", teks=teks, x0=x0, x1=x1, y0=y0, y1=y1,
                ukuran=max(s["size"] for s in spans),
                bold=all(_is_bold(s) for s in spans),
            ))

    for t in tabel:
        baris = t.extract()
        baris = [[bersihkan_teks(c or "") for c in r] for r in baris]
        baris = [r for r in baris if any(r)]
        if baris:
            elemen.append(dict(tipe="tabel", rows=baris, y0=t.bbox[1], y1=t.bbox[3]))

    elemen.sort(key=lambda e: (round(e["y0"], 1), e.get("x0", 0)))
    return elemen

# Convert tabel ke teks
def tabel_ke_teks(rows):
    if len(rows) < 2:
        return ["- " + " | ".join(c for c in rows[0] if c)]
    header = rows[0]
    out = []
    for r in rows[1:]:
        pasangan = [f"{h}: {c}" if h else c for h, c in zip(header, r) if c]
        out.append("- " + "; ".join(pasangan))
    return out

# Mengelompokkan ukuran font yang mirip (mis. 21pt & 20pt) menjadi satu level heading.
def klaster_ukuran(ukuran_list, toleransi=1.5):
    peta, level, jangkar = {}, 0, None
    for u in sorted(set(ukuran_list), reverse=True):
        if jangkar is None or jangkar - u > toleransi:
            level += 1
            jangkar = u
        peta[u] = level
    return peta

def _akhir_kalimat(t):
    return t.rstrip().endswith((".", ":", ";", "?", "!"))

# Membaca satu PDF menjadi daftar 'section'. Setiap section = satu bagian dengan judulnya
def parse_pdf(path: str):
    doc = pymupdf.open(path)
    nama = nama_dokumen(path)

    # Kumpulkan elemen semua halaman
    semua = []
    for i, page in enumerate(doc, start=1):
        els = ekstrak_elemen_halaman(page)
        baris = [e for e in els if e["tipe"] == "baris"]
        base_x = min((e["x0"] for e in baris), default=0)
        max_x1 = max((e["x1"] for e in baris), default=0)
        for e in els:
            e["hal"], e["base_x"], e["max_x1"] = i, base_x, max_x1
            semua.append(e)

    # Judul dokumen = baris bold berurutan di paling atas halaman 1 (ukuran sama)
    judul_doc, idx = [], 0
    if semua and semua[0]["tipe"] == "baris" and semua[0]["bold"]:
        uk = round(semua[0]["ukuran"])
        while idx < len(semua) and semua[idx]["tipe"] == "baris" and semua[idx]["bold"] \
                and round(semua[idx]["ukuran"]) == uk and semua[idx]["hal"] == 1:
            judul_doc.append(semua[idx]["teks"]); idx += 1
    semua = semua[idx:]
    judul_doc = " ".join(judul_doc) or nama

    # Menentukan level heading dari ukuran font (makin besar = makin tinggi)
    level_dari_ukuran = klaster_ukuran(
        [round(e["ukuran"], 1) for e in semua if e["tipe"] == "baris" and e["bold"] and len(e["teks"]) <= 120])

    # Bangun section
    sections, stack = [], []

    def section_baru():
        s = dict(dokumen=nama, judul_dokumen=judul_doc, path=[t for _, t, _ in stack], baris=[], halaman=set())
        sections.append(s)
        return s

    cur = section_baru()
    prev_heading = None
    prev_body = None
    kiri_section = None

    for e in semua:
        if e["tipe"] == "tabel":
            cur["baris"].extend(tabel_ke_teks(e["rows"]))
            cur["halaman"].add(e["hal"])
            prev_body, prev_heading = None, None
            continue

        is_heading = e["bold"] and len(e["teks"]) <= 120
        if is_heading:
            uk = round(e["ukuran"], 1)
            teks_h = e["teks"].rstrip(":").strip()

            if prev_heading and prev_heading[0] == uk and prev_heading[2] == e["hal"] \
                    and (e["y0"] - prev_heading[1]) < 0.8 * e["ukuran"]:
                lvl, txt, nomor = stack[-1]
                stack[-1] = (lvl, txt + " " + teks_h, nomor)
                cur["path"] = [t for _, t, _ in stack]
            else:
                lvl = level_dari_ukuran[uk]
                bernomor = bool(re.match(r"^(\d+|[A-Za-z])[.)]\s", teks_h))

                # heading tanpa nomor yang muncul tepat setelah heading bernomor (ukuran font sama)
                if not bernomor and stack:
                    lvl_t, _, nomor_t = stack[-1]
                    if (lvl_t == lvl and nomor_t) or lvl_t == lvl + 0.5:
                        lvl = lvl + 0.5

                stack = [(l, t, n) for l, t, n in stack if l < lvl] + [(lvl, teks_h, bernomor)]
                cur = section_baru()
            kiri_section = e["x0"]
            prev_heading = (uk, e["y1"], e["hal"])
            prev_body = None
            continue

        prev_heading = None
        cur["halaman"].add(e["hal"])
        teks = e["teks"]

        # gabungkan baris yang terpotong oleh lebar halaman (wrapped line)
        if prev_body and prev_body["sec"] is cur and not _akhir_kalimat(prev_body["teks"]) \
                and not re.match(r"^\d+[.)]", teks) \
                and (teks[0].islower() or prev_body["x1"] >= prev_body["max_x1"] - 30):
            sep = "" if prev_body["teks"].endswith("-") and teks[0].islower() else " "
            cur["baris"][-1] = cur["baris"][-1] + sep + teks
            prev_body.update(teks=cur["baris"][-1], x1=e["x1"])
            continue

        # bullet = baris yang menjorok ke dalam (indent) relatif terhadap heading bagian tsb
        acuan = kiri_section if kiri_section is not None else e["base_x"]
        bullet = bool(stack) and (e["x0"] - acuan) > 10
        cur["baris"].append(("- " if bullet else "") + teks)
        prev_body = dict(sec=cur, teks=teks, x1=e["x1"], max_x1=e["max_x1"])

    # hapus section kosong
    sections = [s for s in sections if s["baris"]]
    for s in sections:
        s["halaman"] = sorted(s["halaman"])
    return sections

def parse_semua_pdf(folder: str):
    hasil = []
    for p in sorted(glob.glob(os.path.join(folder, "**", "*.pdf"), recursive=True)):
        sec = parse_pdf(p)
        print(f"✓ {os.path.basename(p)} → {len(sec)} bagian")
        hasil.extend(sec)
    return hasil