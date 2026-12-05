"""Generate Phase 1 reports in Markdown, DOCX, and structured JSON formats."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from src.config import PHASE01_REPORT_DIR, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR


NAVY_HEX = "1F4E79"
STEEL_HEX = "2E86AB"
LIGHT_BG_HEX = "F4F6F9"
ZEBRA_HEX = "F8FAFC"
BORDER_HEX = "D0D7DE"

NAVY_RGB = RGBColor(0x1F, 0x4E, 0x79)
STEEL_RGB = RGBColor(0x2E, 0x86, 0xAB)
DARK_TEXT_RGB = RGBColor(0x22, 0x22, 0x22)
MUTED_RGB = RGBColor(0x55, 0x55, 0x55)


def _fmt_int(val: float | int) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def _fmt_float(val: float | int, decimals: int = 2) -> str:
    s = f"{float(val):,.{decimals}f}"
    # Turkish display formatting: thousands '.', decimal ','
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, value in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table: Any, border_hex: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _prevent_row_split(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _repeat_header_row(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _add_page_number_footer(section: Any) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_prefix = p.add_run("Socially Enhanced Music Recommendation — Aşama 1 Raporu   |   Sayfa ")
    run_prefix.font.name = "Calibri"
    run_prefix.font.size = Pt(8.5)
    run_prefix.font.color.rgb = MUTED_RGB

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")

    r_page = p.add_run()
    r_page.font.name = "Calibri"
    r_page.font.size = Pt(8.5)
    r_page.font.color.rgb = MUTED_RGB
    r_page._r.append(fld_begin)
    r_page._r.append(instr)
    r_page._r.append(fld_end)


def _add_callout(doc: Document, title: str, body_lines: List[str]) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, LIGHT_BG_HEX)
    _set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    _prevent_row_split(tbl.rows[0])

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    rt = p0.add_run(title)
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.5)
    rt.font.color.rgb = NAVY_RGB

    for idx, line in enumerate(body_lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2 if idx < len(body_lines) - 1 else 0)
        run = p.add_run(line)
        run.font.name = "Calibri"
        run.font.size = Pt(9.8)
        run.font.color.rgb = DARK_TEXT_RGB

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    font_size: float = 8.8,
) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    _repeat_header_row(hdr_row)
    _prevent_row_split(hdr_row)
    for col_idx, text in enumerate(headers):
        cell = hdr_row.cells[col_idx]
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=80, bottom=80, left=90, right=90)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for row_idx, row_vals in enumerate(rows):
        row = tbl.rows[row_idx + 1]
        _prevent_row_split(row)
        fill = ZEBRA_HEX if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate(row_vals):
            cell = row.cells[col_idx]
            if fill != "FFFFFF":
                _set_cell_shading(cell, fill)
            _set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK_TEXT_RGB

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.35) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.2)
    rc.font.color.rgb = MUTED_RGB


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = NAVY_RGB if level == 1 else STEEL_RGB


def _add_body(doc: Document, text: str, bold_prefix: Optional[str] = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.color.rgb = DARK_TEXT_RGB
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK_TEXT_RGB


def _add_bullet(doc: Document, text: str, bold_prefix: Optional[str] = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.2)
        rb.font.color.rgb = DARK_TEXT_RGB
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.2)
    r.font.color.rgb = DARK_TEXT_RGB


def build_phase01_markdown(
    metrics: Dict[str, Any],
    generated_tables: List[str],
    generated_figures: List[str],
    repo_url: str,
    model_info: Dict[str, str],
    test_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a thorough, ChatGPT-auditable Markdown report for Phase 1."""
    core = metrics["core_statistics"]
    pc = metrics["play_count_analysis"]
    pc_d = pc["descriptive_stats"]
    pc_l = pc["log10_descriptive_stats"]
    social = metrics["friendship_graph"]
    idc = metrics["id_consistency"]
    readiness = metrics["recommender_readiness"]
    mat = readiness["interaction_matrix"]
    upt = readiness["user_profile_thresholds"]
    conc = readiness["artist_cold_start_and_concentration"]
    hom = readiness["social_homophily_diagnostic"]
    miss = metrics["missing_and_duplicates"]["missing"]
    dups = metrics["missing_and_duplicates"]["duplicates_and_anomalies"]
    tag_ov = metrics["tagging_overview"]

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: List[str] = []
    lines.append("# Aşama 1 Raporu: Last.fm HetRec 2011 Veri Setinin İncelenmesi")
    lines.append("")
    lines.append("**Proje:** Socially Enhanced Music Recommendation  ")
    lines.append("**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  ")
    lines.append("**Ders:** Sosyal Ağ Analizi ve Güvenliği  ")
    lines.append("**Aşama:** Faz 1 — Veri Setinin İndirilmesi, Yapısal Doğrulama ve Keşifsel Veri Analizi (EDA)  ")
    lines.append(f"**Rapor Tarihi:** {now_str}  ")
    lines.append("**Sürüm:** v1.1 (Aşama 1 Metodolojik Yorum Revizyonu — Sayısal Bulgular Korunmuştur)  ")
    lines.append(f"**GitHub Repository:** {repo_url}  ")
    lines.append(f"**Kullanılan Antigravity Modeli:** {model_info['primary_model']} ({model_info['rationale']})")
    lines.append("")
    lines.append("> **Kapsam Notu:** Bu aşama yalnızca proje altyapısının kurulması, resmî Last.fm HetRec 2011 veri setinin indirilmesi, veri kalitesi ve sosyal ağ yapısının incelenmesi ile üç öneri yaklaşımı açısından uygunluk değerlendirmesini kapsamaktadır. Öneri modeli eğitimi, eğitim/test ayrımı veya performans değerlendirmesi (Precision@10, Recall@10, NDCG@10) bu aşamada **yapılmamıştır**.")
    lines.append("")
    lines.append("> **Metodolojik Revizyon Notu (v1.1):** ChatGPT teknik incelemesi sonrasında hiçbir sayısal sonuç değiştirilmeden ve yeni hesaplama yapılmadan iki akademik yorum düzeltilmiştir: (1) Sosyal homofili karşılaştırmasındaki Mann–Whitney U p-değerinin çiftler arası kullanıcı bağımlılığı nedeniyle bağımsız gözlem varsayımını ihlal edebileceği açıkça belirtilmiş ve bulgular betimsel olarak konumlandırılmıştır; (2) sosyal ağ topolojisinin rastgele ağ karşılaştırması olmadan kesin olarak küçük dünya özelliği gösterdiği varsayımı kaldırılarak *\"küçük dünya özelliği açısından incelenmeye değer ağ yapısı\"* biçiminde temkinli ifade edilmiştir.")
    lines.append("")

    # 1. Executive Summary
    lines.append("## 1. Yönetici Özeti ve Temel Bulgular")
    lines.append("")
    lines.append(
        "Bu çalışmanın temel amacı, kullanıcıların müzik dinleme geçmişlerine ek olarak sosyal arkadaşlık ilişkilerinin "
        "müzik öneri sistemlerinin performansını artırıp artırmadığını bilimsel ve tekrarlanabilir biçimde araştırmaktır. "
        "İlk aşamada GroupLens tarafından yayımlanan resmî **Last.fm HetRec 2011 (`hetrec2011-lastfm-2k`)** veri seti "
        "hiçbir orijinal dosya değiştirilmeden `data/raw/` klasörüne indirilmiş ve tüm tablolar uçtan uca denetlenmiştir."
    )
    lines.append("")
    lines.append("| Temel Gösterge | Ölçülen Değer | Akademik / Teknik Yorum |")
    lines.append("| :--- | ---: | :--- |")
    lines.append(f"| **Toplam Kullanıcı Sayısı** | **{_fmt_int(core['total_users'])}** | Tüm veri dosyalarında %100 birebir aynı kullanıcı kümesi |")
    lines.append(f"| **Toplam Sanatçı Sayısı (`artists.dat`)** | **{_fmt_int(core['total_artists_catalog'])}** | `user_artists.dat` ile %100 birebir eşleşmektedir |")
    lines.append(f"| **Toplam Dinleme Etkileşimi** | **{_fmt_int(core['total_listening_interactions'])}** | Benzersiz `(userID, artistID)` çifti; tekrarlanan çift = 0 |")
    lines.append(f"| **Toplam Dinleme Hacmi (`weight` toplamı)** | **{_fmt_int(core['total_play_count_sum'])}** | Aşırı sağa çarpık (çarpıklık = {_fmt_float(pc_d['skewness'], 2)}) |")
    lines.append(f"| **Kullanıcı–Sanatçı Matris Seyrekliği** | **%{_fmt_float(mat['sparsity_pct'], 4)}** | Yoğunluk = %{_fmt_float(mat['density_pct'], 4)} (`1.892 × 17.632` matris) |")
    lines.append(f"| **Toplam Arkadaşlık İlişkisi (Yönsüz Çift)** | **{_fmt_int(core['total_friendship_pairs_undirected'])}** | `{_fmt_int(core['total_friendship_rows_directed'])}` yönlü satır; **%100 çift yönlü (simetrik)** |")
    lines.append(f"| **Kullanıcı Başına Ort. Benzersiz Sanatçı** | **{_fmt_float(core['avg_unique_artists_per_user'], 4)}** | Medyan = 50,0; kullanıcıların **%{_fmt_float(upt['users_with_exactly_50_artists_pct'], 2)}**'si tam 50 sanatçıya sahip |")
    lines.append(f"| **Kullanıcı Başına Ort. Toplam Dinleme** | **{_fmt_float(core['avg_total_plays_per_user'], 2)}** | Medyan = {_fmt_float(core['per_user_total_plays_stats']['median'], 0)}; maks = {_fmt_int(core['per_user_total_plays_stats']['max'])} |")
    lines.append(f"| **Kullanıcı Başına Ort. Arkadaş Sayısı** | **{_fmt_float(core['avg_friends_per_user'], 4)}** | Medyan = 6,0; min = 1 (izole kullanıcı = 0), maks = 119 |")
    lines.append(f"| **Sosyal Homofili Artışı (Betimsel Lift)** | **{_fmt_float(hom['jaccard_lift_ratio'], 2)}×** | Betimsel bulgu: arkadaşlar ortalama 4,33× daha yüksek Jaccard benzerliğine sahip *(çiftler bağımlı olduğundan standart p-değeri kesin kanıt değildir)* |")
    lines.append("")

    # 2. Model & Agent Strategy
    lines.append("## 2. Kullanılan Antigravity Modeli ve Ajan Stratejisi")
    lines.append("")
    lines.append(f"- **Birincil Geliştirme ve Analiz Modeli:** `{model_info['primary_model']}`")
    lines.append(f"- **Seçim Gerekçesi:** {model_info['rationale']}")
    lines.append(f"- **Ajan Mimarisi:** {model_info['agent_strategy']}")
    lines.append("")

    # 3. Dataset Inventory
    lines.append("## 3. Veri Seti Kaynağı ve Dosya Envanteri")
    lines.append("")
    lines.append(
        "Veri seti resmî GroupLens dağıtım kaynağından (`https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip`, "
        "referans sayfa: `https://grouplens.org/datasets/hetrec-2011/`) indirilmiş ve orijinal hâliyle `data/raw/` dizininde saklanmıştır. "
        "`.gitignore` yapılandırması sayesinde ham veri dosyaları GitHub deposuna yüklenmemektedir."
    )
    lines.append("")
    lines.append("| Dosya Adı | Boyut (KB) | Algılanan Kodlama | Ayırıcı | Sütunlar | Veri Satırı | Bozuk Satır | SHA-256 (İlk 12 Karakter) |")
    lines.append("| :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- |")
    for item in metrics["file_inventory"]:
        cols_str = ", ".join(f"`{c}`" for c in item["columns"]) if item["columns"] else "Düz metin"
        lines.append(
            f"| `{item['filename']}` | {_fmt_float(item['size_kb'], 2)} | {item['encoding_used']} | "
            f"{item['delimiter']} | {cols_str} | {_fmt_int(item['data_rows'])} | "
            f"{item['malformed_column_lines']} | `{item['sha256'][:12]}` |"
        )
    lines.append("")
    lines.append("### Dosya İçerik Açıklamaları")
    lines.append("")
    for item in metrics["file_inventory"]:
        lines.append(f"- **`{item['filename']}`:** {item['description_tr']} *(Örnek ilk satır: `{item['sample_first_row'][:110]}`)*")
    lines.append("")
    lines.append(
        "**Önemli Kodlama ve Ayrıştırma Bulguları:**\n"
        f"1. `tags.dat` ve `readme.txt` dosyaları geçerli UTF-8 değildir (`0xe1` baytında UTF-8 çözme hatası vermektedir); "
        "her iki dosya **ISO-8859-1 (Latin-1)** kodlamasıyla kayıpsız okunmuştur.\n"
        f"2. `artists.dat` dosyasında çift tırnak (`\"`) içeren **{metrics['file_inventory'][0]['lines_with_double_quotes']}** satır bulunmaktadır. "
        "Satır birleştirme/bozulma riskini ortadan kaldırmak için tüm `.dat` dosyaları `quoting=csv.QUOTE_NONE` ile okunmuştur.\n"
        "3. `tags.dat` dosyasında `tagID = 10386` için literal metin değeri **`\"none\"`** olan geçerli bir etiket bulunmaktadır. "
        "Varsayılan `pandas.read_csv(..., keep_default_na=True)` kullanımı bu etiketi hatalı biçimde eksik değer (`NaN`) olarak işaretlemektedir; "
        "bu nedenle denetimde `keep_default_na=False` uygulanarak gerçek boş hücreler ile literal etiket metinleri ayrıştırılmıştır."
    )
    lines.append("")

    # 4. Core & Distribution Statistics
    lines.append("## 4. Temel İstatistikler ve Dağılım Özeti")
    lines.append("")
    lines.append(
        "Aşağıdaki tablo, veri setindeki tüm çekirdek sayısal dağılımların konum (ortalama, medyan, çeyrekler), yayılım "
        "(standart sapma, IQR) ve şekil (çarpıklık, aşırı basıklık, geometrik ortalama) ölçümlerini bir arada sunmaktadır. "
        "Ayrıntılı CSV çıktısı [03_distribution_statistics.csv](../../results/tables/03_distribution_statistics.csv) dosyasında yer almaktadır."
    )
    lines.append("")
    lines.append("| Dağılım | N | Ortalama | Std. Sapma | Min | Q25 | Medyan | Q75 | P90 | P95 | P99 | Maks | Çarpıklık | Aşırı Basıklık |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    dist_rows = [
        ("Play Count (`weight`)", pc_d),
        ("`log10(weight)`", pc_l),
        ("Kullanıcı / Benzersiz Sanatçı", core["per_user_unique_artists_stats"]),
        ("Kullanıcı / Toplam Dinleme", core["per_user_total_plays_stats"]),
        ("Sanatçı / Benzersiz Dinleyici", core["per_artist_listeners_stats"]),
        ("Sanatçı / Toplam Dinleme", core["per_artist_total_plays_stats"]),
        ("Kullanıcı / Arkadaş Sayısı", core["per_user_friends_stats"]),
    ]
    for label, d in dist_rows:
        dec = 2 if "log10" in label else 1
        lines.append(
            f"| {label} | {_fmt_int(d['count'])} | {_fmt_float(d['mean'], 2)} | {_fmt_float(d['std'], 2)} | "
            f"{_fmt_float(d['min'], dec)} | {_fmt_float(d['q25'], dec)} | {_fmt_float(d['median'], dec)} | "
            f"{_fmt_float(d['q75'], dec)} | {_fmt_float(d['p90'], dec)} | {_fmt_float(d['p95'], dec)} | "
            f"{_fmt_float(d['p99'], dec)} | {_fmt_float(d['max'], dec)} | {_fmt_float(d['skewness'], 2)} | "
            f"{_fmt_float(d['kurtosis_excess'], 2)} |"
        )
    lines.append("")

    # 5. Play Count Analysis
    lines.append("## 5. Dinleme Sayısı (Play Count / `weight`) Dağılımı ve Aykırı Değerler")
    lines.append("")
    lines.append(
        f"Toplam **{_fmt_int(pc_d['count'])}** kullanıcı–sanatçı etkileşimindeki dinleme sayıları (`weight`) "
        f"`{_fmt_int(pc_d['min'])}` ile `{_fmt_int(pc_d['max'])}` arasında 5 mertebeden fazla değişim göstermektedir. "
        f"Ortalama dinleme sayısı **{_fmt_float(pc_d['mean'], 2)}** iken medyan yalnızca **{_fmt_float(pc_d['median'], 0)}**'dır "
        f"(geometrik ortalama = {_fmt_float(pc_d['geometric_mean'], 2)}). Bu büyük fark, dağılımın aşırı sağa çarpık "
        f"(`skewness = {_fmt_float(pc_d['skewness'], 2)}`) ve son derece sivri/ağır kuyruklu (`excess kurtosis = {_fmt_float(pc_d['kurtosis_excess'], 2)}`) olduğunu göstermektedir."
    )
    lines.append("")
    lines.append(f"- **IQR Üst Sınırı (`Q75 + 1,5 × IQR`):** `{_fmt_float(pc['iqr_upper_fence'], 1)}` — bu sınırın üzerinde **{_fmt_int(pc['iqr_outlier_count'])}** kayıt (**%{_fmt_float(pc['iqr_outlier_pct'], 2)}**) bulunmaktadır.")
    lines.append(f"- **Eşik Yoğunlukları:** `weight = 1` olan {_fmt_int(pc['weight_eq_1_count'])} (%{_fmt_float(pc['weight_eq_1_pct'], 2)}), `weight > 1.000` olan {_fmt_int(pc['weight_gt_1000_count'])} (%{_fmt_float(pc['weight_gt_1000_pct'], 2)}), `weight > 10.000` olan {_fmt_int(pc['weight_gt_10000_count'])} (%{_fmt_float(pc['weight_gt_10000_pct'], 2)}) ve `weight > 100.000` olan **{_fmt_int(pc['weight_gt_100000_count'])}** uç etkileşim mevcuttur.")
    lines.append(f"- **Logaritmik Dönüşüm Etkisi:** `log10(weight)` uygulandığında ortalama `{_fmt_float(pc_l['mean'], 3)}`, medyan `{_fmt_float(pc_l['median'], 3)}`, standart sapma `{_fmt_float(pc_l['std'], 3)}` olurken çarpıklık **`43,27` → `-0,50`** ve aşırı basıklık **`2.893,74` → `1,34`** düzeyine inerek simetrik ve dengeli bir dağılıma yaklaşmaktadır.")
    lines.append("")
    lines.append("### En Yüksek 10 Tekil Etkileşim Kaydı")
    lines.append("")
    lines.append("| Sıra | `userID` | `artistID` | Sanatçı Adı | Dinleme Sayısı (`weight`) |")
    lines.append("| ---: | ---: | ---: | :--- | ---: |")
    for rank_idx, rec in enumerate(pc["top10_single_interactions"], start=1):
        lines.append(f"| {rank_idx} | {rec['userID']} | {rec['artistID']} | {rec['artistName']} | {_fmt_int(rec['weight'])} |")
    lines.append("")
    lines.append("![Şekil 1: Dinleme Sayısı Dağılımı ve Ağır Kuyruk Analizi](../../results/figures/01_play_count_distribution.png)")
    lines.append("")
    lines.append("*Şekil 1: `log10(weight)` olasılık yoğunluğu dağılımı (sol) ve log-log eksende tamamlayıcı kümülatif dağılım CCDF eğrisi (sağ).*")
    lines.append("")

    # 6. User Activity & Artist Long Tail
    lines.append("## 6. Kullanıcı Dinleme Aktivitesi ve Sanatçı Popülerliği (Uzun Kuyruk)")
    lines.append("")
    lines.append("### 6.1 Kullanıcı Profil Uzunluğu ve 50 Sanatçı Üst Sınırı")
    lines.append("")
    lines.append(
        f"Veri setindeki en kritik yapısal bulgulardan biri, **1.892 kullanıcının {_fmt_int(upt['users_with_exactly_50_artists'])}** tanesinin "
        f"(**%{_fmt_float(upt['users_with_exactly_50_artists_pct'], 2)}**) **tam olarak 50 sanatçı** dinleme kaydına sahip olmasıdır. "
        "Hiçbir kullanıcı 50'den fazla sanatçıya sahip değildir (`max = 50`). Bunun nedeni HetRec 2011 veri setinin Last.fm API üzerinden "
        "her kullanıcının *en çok dinlediği ilk 50 sanatçı* listesi çekilerek oluşturulmuş olmasıdır."
    )
    lines.append("")
    lines.append(
        f"- 50'den az sanatçıya sahip yalnızca **{upt['users_with_lt_50_artists']}** kullanıcı (%3,33) mevcuttur.\n"
        f"- 20'den az sanatçıya sahip **{upt['users_with_lt_20_artists']}**, 10'dan az sanatçıya sahip **{upt['users_with_lt_10_artists']}**, "
        f"5'ten az sanatçıya sahip **{upt['users_with_lt_5_artists']}** ve yalnızca **1** sanatçıya sahip **{upt['users_with_exactly_1_artist']}** kullanıcı vardır.\n"
        f"- Kullanıcı başına toplam dinleme hacmi ise oldukça heterojendir: minimum {_fmt_int(core['per_user_total_plays_stats']['min'])}, "
        f"medyan {_fmt_int(core['per_user_total_plays_stats']['median'])}, ortalama {_fmt_float(core['per_user_total_plays_stats']['mean'], 1)} "
        f"ve maksimum {_fmt_int(core['per_user_total_plays_stats']['max'])} dinleme."
    )
    lines.append("")
    lines.append("![Şekil 2: Kullanıcı Aktivitesi ve Profil Uzunluğu](../../results/figures/02_user_activity_distribution.png)")
    lines.append("")
    lines.append("*Şekil 2: Kullanıcı başına benzersiz sanatçı sayısı dağılımı (sol) ve toplam dinleme hacmi log10 dağılımı (sağ).*")
    lines.append("")

    lines.append("### 6.2 Sanatçı Popülerliği, Uzun Kuyruk ve Pareto Yoğunlaşması")
    lines.append("")
    lines.append(
        f"17.632 sanatçının popülerlik dağılımı çok belirgin bir uzun kuyruk (long-tail) yapısına sahiptir: "
        f"**{_fmt_int(conc['artists_with_1_listener'])} sanatçı (%{_fmt_float(conc['artists_with_1_listener_pct'], 2)}) yalnızca 1 kullanıcı**, "
        f"**{_fmt_int(conc['artists_with_lt_5_listeners'])} sanatçı (%{_fmt_float(conc['artists_with_lt_5_listeners_pct'], 2)}) ise 5'ten az kullanıcı** "
        f"tarafından dinlenmiştir. Buna karşılık en az 10 dinleyiciye sahip {_fmt_int(conc['artists_with_ge_10_listeners'])}, "
        f"en az 50 dinleyiciye sahip {_fmt_int(conc['artists_with_ge_50_listeners'])} ve en az 100 dinleyiciye sahip yalnızca "
        f"{_fmt_int(conc['artists_with_ge_100_listeners'])} sanatçı bulunmaktadır."
    )
    lines.append("")
    lines.append(f"- **Gini Katsayısı:** Dinleyici sayısı dağılımında **{_fmt_float(conc['gini_artist_listeners'], 4)}**, toplam dinleme hacminde **{_fmt_float(conc['gini_artist_total_plays'], 4)}**.")
    lines.append(f"- **Pareto Yoğunlaşması (Etkileşim Payı):** İlk %1 sanatçı **%{_fmt_float(conc['top_1pct_artists_share_of_interactions_pct'], 2)}**, ilk %5 sanatçı **%{_fmt_float(conc['top_5pct_artists_share_of_interactions_pct'], 2)}**, ilk %10 sanatçı **%{_fmt_float(conc['top_10pct_artists_share_of_interactions_pct'], 2)}**, ilk %20 sanatçı **%{_fmt_float(conc['top_20pct_artists_share_of_interactions_pct'], 2)}** etkileşim payına sahiptir.")
    lines.append(f"- **Pareto Yoğunlaşması (Toplam Dinleme Hacmi Payı):** İlk %1 sanatçı **%{_fmt_float(conc['top_1pct_artists_share_of_plays_pct'], 2)}**, ilk %10 sanatçı **%{_fmt_float(conc['top_10pct_artists_share_of_plays_pct'], 2)}**, ilk %20 sanatçı **%{_fmt_float(conc['top_20pct_artists_share_of_plays_pct'], 2)}** toplam dinleme payına sahiptir.")
    lines.append("")
    lines.append("![Şekil 3: Sanatçı Popülerliği Uzun Kuyruk ve Pareto Eğrileri](../../results/figures/03_artist_popularity_long_tail.png)")
    lines.append("")
    lines.append("*Şekil 3: Sanatçı dinleyici sayısı sıra–frekans eğrisi (sol) ve etkileşim/toplam dinleme Pareto yoğunlaşma eğrileri (sağ).*")
    lines.append("")

    lines.append("### 6.3 Popülerlik Tanımının Etkisi: İlk 10 Sanatçı Karşılaştırması")
    lines.append("")
    lines.append(
        f"En popüler 10 sanatçı **benzersiz dinleyici sayısı** ve **toplam dinleme hacmi (`weight` toplamı)** ölçütlerine göre "
        f"ayrı ayrı sıralandığında 10 sanatçıdan **{conc['top10_listeners_vs_plays_overlap_count']}** tanesi ortaktır; ancak sıralama belirgin biçimde değişmektedir. "
        "Örneğin **Lady Gaga** 611 dinleyiciyle (%32,29) en yaygın dinlenen sanatçı iken, **Britney Spears** (2,39M dinleme) ve yalnızca 282 dinleyicisi olmasına karşın "
        "tek bir kullanıcının 352.698 dinleme ürettiği **Depeche Mode** (1,30M dinleme) toplam dinleme hacminde ilk iki sıraya çıkmaktadır. "
        "Bu bulgu, Yöntem 1 (Popularity-Based Baseline) tasarımında popülerlik ölçütünün (`dinleyici sayısı` vs `toplam weight` vs `log1p(weight)`) "
        "açıkça tanımlanmasının kritik olduğunu kanıtlamaktadır."
    )
    lines.append("")
    lines.append("| Sıra | Dinleyici Sayısına Göre İlk 10 | Dinleyici (Oran) | Toplam Dinleme Sayısına Göre İlk 10 | Toplam Dinleme (Dinleyici) |")
    lines.append("| ---: | :--- | ---: | :--- | ---: |")
    top_l = metrics["top20_artists_by_listeners"][:10]
    top_p = metrics["top20_artists_by_total_plays"][:10]
    for i in range(10):
        al = top_l[i]
        ap = top_p[i]
        lines.append(
            f"| {i+1} | {al['artist_name']} | {_fmt_int(al['unique_listeners'])} (%{_fmt_float(al['listener_share_pct'], 1)}) | "
            f"{ap['artist_name']} | {_fmt_int(ap['total_plays'])} ({_fmt_int(ap['unique_listeners'])}) |"
        )
    lines.append("")
    lines.append("![Şekil 4: Popülerlik Tanımına Göre İlk 15 Sanatçı Karşılaştırması](../../results/figures/04_top15_artists_comparison.png)")
    lines.append("")
    lines.append("*Şekil 4: Benzersiz dinleyici sayısı (sol) ve toplam dinleme hacmine (sağ) göre ilk 15 sanatçı. Turuncu çubuklar yoğun tekil dinleyici etkisiyle toplam dinleme listesine giren sanatçıları gösterir.*")
    lines.append("")

    # 7. Social Network Analysis
    lines.append("## 7. Sosyal Ağ (Arkadaşlık İlişkileri) Yapısı ve Topoloji Analizi")
    lines.append("")
    lines.append(
        "Sosyal ağ dosyası (`user_friends.dat`), **yönlü / çift yönlü olma** durumu ve graf topolojisi açısından ayrıntılı olarak incelenmiştir:"
    )
    lines.append("")
    lines.append(f"1. **Kesin Çift Yönlülük (Simetri) Doğrulaması:** Dosyada toplam **{_fmt_int(social['total_directed_rows'])}** `(userID, friendID)` satırı bulunmaktadır. "
                 f"Her `(u, v)` kaydının ters yönlü `(v, u)` karşılığı mevcuttur (`asymmetric_directed_edges = {social['asymmetric_directed_edges']}`, "
                 f"`self_loops = {social['self_loops']}`, **`reciprocity = 1,0000`**). Dolayısıyla arkadaşlık ilişkileri **tamamen çift yönlü (yönsüz)** bir graf oluşturur "
                 f"ve benzersiz yönsüz kenar sayısı tam olarak **{_fmt_int(social['unique_undirected_friendships'])}** (`25.434 / 2`) olarak doğrulanmıştır.")
    lines.append(f"2. **Tam Sosyal Kapsama:** Dinleme geçmişi bulunan 1.892 kullanıcının tamamının en az 1 arkadaşı vardır (`0 arkadaşlı / izole kullanıcı = {social['listening_users_with_zero_friends']}`). "
                 f"Kullanıcı başına arkadaş sayısı ortalama **{_fmt_float(core['avg_friends_per_user'], 4)}**, medyan **6,0**, standart sapma **{_fmt_float(social['degree_stats_all_users']['std'], 2)}**, minimum **1** ve maksimum **119**'dur.")
    lines.append(f"3. **Bağlı Bileşenler ve Küçük Dünya Özelliği Açısından Yapısal Gözlemler:** Sosyal graf **{social['connected_components_count']}** bağlı bileşenden oluşmaktadır. "
                 f"En büyük bağlı bileşen (giant component) **{_fmt_int(social['giant_component_nodes'])}** kullanıcıyı (**%{_fmt_float(social['giant_component_pct'], 2)}**) kapsamaktadır; "
                 f"kalan 19 küçük bileşende toplam 49 kullanıcı (boyutlar: `{social['component_sizes'][1:]}`) bulunmaktadır. "
                 f"Dev bileşende ortalama en kısa yol uzunluğu **{_fmt_float(social['giant_component_avg_shortest_path'], 4)}**, çap (diameter) **{social['giant_component_diameter']}**, "
                 f"ortalama yerel kümelenme katsayısı **{_fmt_float(social['average_local_clustering'], 4)}**, küresel geçişkenlik **{_fmt_float(social['global_transitivity'], 4)}** ve toplam üçgen sayısı **{_fmt_int(social['total_triangles'])}** olarak hesaplanmıştır. "
                 f"Görece kısa ortalama yol uzunluğu (`3,5186`) ve gözlenen kümelenme düzeyi (`0,1865`), bu ağı **küçük dünya özelliği açısından incelenmeye değer bir ağ yapısı** olarak öne çıkarmaktadır; ancak bu iki ölçüm tek başına küçük dünya özelliğini kanıtlamaz. "
                 f"Küçük dünya özelliğinin istatistiksel olarak doğrulanabilmesi için aynı düğüm ve kenar sayısına (veya aynı derece dağılımına) sahip rastgele ağ referans modelleriyle (ör. Erdős–Rényi veya konfigürasyon modeli) karşılaştırma yapılması gereklidir; bu aşamada ek rastgele ağ benzetimi yapılmamıştır.")
    lines.append(f"4. **Derece Assortativitesi:** `r = +{_fmt_float(social['degree_assortativity'], 4)}` değeri, insan sosyal ağlarına özgü biçimde yüksek dereceli kullanıcıların yine görece yüksek dereceli kullanıcılarla arkadaş olma eğilimi gösterdiğini doğrulamaktadır.")
    lines.append("")
    lines.append("![Şekil 5: Sosyal Ağ Derece Dağılımı ve Topoloji Özeti](../../results/figures/05_social_network_degree_distribution.png)")
    lines.append("")
    lines.append("*Şekil 5: Kullanıcı başına arkadaş sayısı histogramı ve topoloji özeti (sol) ile log-log derece CCDF eğrisi (sağ).*")
    lines.append("")

    # 8. Data Quality & ID Consistency
    lines.append("## 8. Veri Kalitesi Denetimi: Eksikler, Tekrarlar ve ID Tutarlılığı")
    lines.append("")
    lines.append("### 8.1 Eksik ve Tekrarlanan Kayıtlar Denetimi")
    lines.append("")
    lines.append("| Tablo | Satır Sayısı | Gerçek Boş Hücre | Eksik Sütun Detayı | Tam Satır Tekrarı | Anahtar Tekrarı / Anomaliler |")
    lines.append("| :--- | ---: | ---: | :--- | ---: | :--- |")
    lines.append(
        f"| `artists.dat` | {_fmt_int(miss['artists']['row_count'])} | {miss['artists']['total_empty_cells']} | "
        f"`pictureURL`: 444 (%2,52) | {dups['artists']['exact_duplicate_rows']} | "
        f"`id` tekrarı = 0; büyük/küçük harf duyarsız ad tekrarı = {dups['artists']['duplicate_casefolded_name']} (Unicode/Kiril varyantları) |"
    )
    lines.append(
        f"| `user_artists.dat` | {_fmt_int(miss['user_artists']['row_count'])} | {miss['user_artists']['total_empty_cells']} | "
        f"Yok | {dups['user_artists']['exact_duplicate_rows']} | `(userID, artistID)` tekrarı = 0; `weight ≤ 0` = 0 |"
    )
    lines.append(
        f"| `user_friends.dat` | {_fmt_int(miss['user_friends']['row_count'])} | {miss['user_friends']['total_empty_cells']} | "
        f"Yok | {dups['user_friends']['exact_duplicate_rows']} | `(userID, friendID)` tekrarı = 0; öz-döngü = 0 |"
    )
    lines.append(
        f"| `tags.dat` | {_fmt_int(miss['tags']['row_count'])} | {miss['tags']['total_empty_cells']} | "
        f"Yok *(1 literal `\"none\"` etiketi)* | {dups['tags']['exact_duplicate_rows']} | `tagID` ve `tagValue` tekrarı = 0 |"
    )
    lines.append(
        f"| `user_taggedartists.dat` | {_fmt_int(miss['user_taggedartists']['row_count'])} | {miss['user_taggedartists']['total_empty_cells']} | "
        f"Yok | {dups['user_taggedartists']['exact_duplicate_rows']} | `(u,a,t)` tekrarı = 0; **5 adet 2002 öncesi yıl anomalisi** (`1956, 1957, 1979`) |"
    )
    lines.append(
        f"| `user_taggedartists-timestamps.dat` | {_fmt_int(miss['user_taggedartists_timestamps']['row_count'])} | {miss['user_taggedartists_timestamps']['total_empty_cells']} | "
        f"Yok | {dups['user_taggedartists_timestamps']['exact_duplicate_rows']} | 4 adet negatif Unix timestamp; `user_taggedartists.dat` ile satır-satır eşleşir |"
    )
    lines.append("")
    lines.append(
        "**Detay Notu (Sanatçı Adı Varyantları):** `artists.dat` tablosunda tüm 17.632 `id`, tam `name` ve `url` değeri benzersizdir. "
        "Ancak büyük/küçük harf duyarsız kontrolde 11 sanatçı grubuna ait 12 fazla kayıt tespit edilmiştir (ör. `Michel Teló` [7091] vs `MICHEL TELÓ` [12654], "
        "`Слот` [4502] vs `СЛОТ` [4914]). Bu durum Last.fm'in 2011 dönemindeki ASCII-dışı URL harf duyarlılığından kaynaklanmaktadır; "
        "toplam sanatçı havuzunun %0,07'sini oluşturduğundan temel ID eşlemesi korunmalıdır."
    )
    lines.append("")

    lines.append("### 8.2 Dosyalar Arası Kullanıcı, Sanatçı ve Etiket ID Tutarlılığı")
    lines.append("")
    lines.append("| Varlık Türü | Dosya | Benzersiz ID | Referans Katalogda Eksik ID | Tutarlılık Sonucu |")
    lines.append("| :--- | :--- | ---: | ---: | :--- |")
    lines.append(f"| `userID` | `user_artists.dat` | {_fmt_int(idc['users']['user_artists_count'])} | 0 | Referans kullanıcı kümesi |")
    lines.append(f"| `userID` | `user_friends.dat` (`userID` & `friendID`) | {_fmt_int(idc['users']['user_friends_union_count'])} | {idc['users']['in_user_friends_not_in_user_artists']} | **%100 tutarlı** (`user_artists` ile özdeş) |")
    lines.append(f"| `userID` | `user_taggedartists*.dat` | {_fmt_int(idc['users']['user_taggedartists_count'])} | {idc['users']['in_tagged_not_in_user_artists']} | **%100 tutarlı** (`user_artists` ile özdeş) |")
    lines.append(f"| `artistID` | `artists.dat` | {_fmt_int(idc['artists']['artists_catalog_count'])} | 0 | Referans sanatçı kataloğu |")
    lines.append(f"| `artistID` | `user_artists.dat` | {_fmt_int(idc['artists']['user_artists_count'])} | {idc['artists']['in_user_artists_not_in_catalog']} | **%100 tutarlı** (`artists.dat` ile birebir özdeş) |")
    lines.append(f"| `artistID` | `user_taggedartists*.dat` | {_fmt_int(idc['artists']['user_taggedartists_count'])} | **{idc['artists']['in_tagged_not_in_catalog']}** | **Tutarsızlık:** 390 etiketli sanatçı `artists.dat` ve `user_artists.dat` içinde yok |")
    lines.append(f"| `tagID` | `tags.dat` / `user_taggedartists*.dat` | {_fmt_int(idc['tags']['tags_catalog_count'])} / {_fmt_int(idc['tags']['user_taggedartists_count'])} | {idc['tags']['in_used_not_in_catalog']} | Kullanılan tüm etiketler katalogda mevcut (2.197 etiket hiç kullanılmamış) |")
    lines.append("")
    lines.append(
        "**Tutarlılık Değerlendirmesi:** Projemizin üç öneri yaklaşımında kullanacağı çekirdek dosyalar (`artists.dat`, `user_artists.dat`, `user_friends.dat`) "
        "arasında **sıfır tutarsızlık (%100 birebir kullanıcı ve sanatçı eşleşmesi)** bulunmaktadır. "
        "Etiketleme dosyalarındaki **390 yetim `artistID`** (ör. `14, 29, 33, 35, 1903, ...`) ve 5 adet 2002 öncesi tarih kaydı, yalnızca etiket verileri kullanıldığında dikkate alınması gereken ikincil veri kalitesi bulgularıdır."
    )
    lines.append("")

    # 9. Suitability for 3 Recommendation Methods
    lines.append("## 9. Üç Öneri Yaklaşımı İçin Veri Seti Uygunluk Değerlendirmesi")
    lines.append("")
    lines.append("### Yöntem 1 — Popularity-Based Recommendation (Temel Karşılaştırma)")
    lines.append("")
    lines.append(
        f"- **Uygunluk:** **Yüksek.** Güçlü popülerlik yoğunlaşması (`Gini = {_fmt_float(conc['gini_artist_listeners'], 3)}`, "
        f"ilk %10 sanatçının etkileşimlerin **%{_fmt_float(conc['top_10pct_artists_share_of_interactions_pct'], 2)}**'ini oluşturması) ve en popüler 10 sanatçının "
        f"tek başına kullanıcıların **%{_fmt_float(conc['users_reached_by_top10_by_listeners_pct'], 2)}**'ine ({_fmt_int(conc['users_reached_by_top10_by_listeners'])} kullanıcı) "
        "ulaşması nedeniyle anlamlı ve zorlayıcı bir taban çizgisi (baseline) oluşturacaktır.\n"
        "- **Kritik Tasarım Notu:** Dinleyici sayısına göre popülerlik ile ham `weight` toplamına göre popülerlik sıralamaları aykırı dinleyiciler (ör. 352.698 dinleme) nedeniyle farklılaşmaktadır. "
        "Aşama 3'te popülerlik skoru açıkça tanımlanmalı (birincil olarak eğitim setindeki benzersiz dinleyici sayısı veya `log1p(weight)` toplamı) ve gerekirse ikisi karşılaştırılmalıdır."
    )
    lines.append("")
    lines.append("### Yöntem 2 — Matrix Factorization (`TruncatedSVD`)")
    lines.append("")
    lines.append(
        f"- **Uygunluk:** **Uygun, ancak ön işleme kritik önemde.** Matris boyutu (`1.892 × 17.632`) `scipy.sparse` + `scikit-learn TruncatedSVD` için "
        "hesaplama açısından son derece verimlidir (saniyeler içinde eğitilebilir).\n"
        f"- **Dikkat Edilmesi Gereken Noktalar:**\n"
        f"  1. **Ölçek Bozulması:** Ham `weight` değerlerinin 1 ile 352.698 arasında değişmesi (`skewness = {_fmt_float(pc_d['skewness'], 2)}`), "
        "kare hata / Frobenius normu minimize eden `TruncatedSVD`'nin birkaç aşırı dinleyici tarafından domine edilmesine yol açar. "
        "Aşama 2'de `log1p(weight)` dönüşümü (veya kullanıcı içi normalizasyon) mutlaka değerlendirilmelidir.\n"
        f"  2. **Yüksek Seyreklik ve Uzun Kuyruk:** Matris seyrekliği **%{_fmt_float(mat['sparsity_pct'], 4)}** ve sanatçıların **%{_fmt_float(conc['artists_with_1_listener_pct'], 2)}**'i "
        "tek dinleyicilidir. Tek dinleyicili sanatçılar test setine düştüğünde eğitim setinde hiç görünmeyecek (item cold-start); bu durum Aşama 2 ayrım stratejisinde açıkça ele alınmalıdır."
    )
    lines.append("")
    lines.append("### Yöntem 3 — Socially Enhanced Matrix Factorization")
    lines.append("")
    lines.append(
        "Üçüncü yöntemin teorik motivasyonunu *herhangi bir öneri modeli eğitmeden* **betimsel (descriptive)** düzeyde incelemek amacıyla, tüm **12.717 gerçek arkadaş çifti** ile "
        "sabit rastgele tohum (`seed = 42`) kullanılarak örneklenen **12.717 rastgele arkadaş olmayan çift** arasındaki dinlenen sanatçı kümesi benzerliği karşılaştırılmıştır:"
    )
    lines.append("")
    lines.append(f"- **Arkadaş Çiftleri Jaccard Benzerliği (Betimsel):** Ortalama `{_fmt_float(hom['friend_pairs_mean_jaccard'], 4)}`, medyan `{_fmt_float(hom['friend_pairs_median_jaccard'], 4)}`")
    lines.append(f"- **Rastgele Çiftler Jaccard Benzerliği (Betimsel):** Ortalama `{_fmt_float(hom['random_pairs_mean_jaccard'], 4)}`, medyan `{_fmt_float(hom['random_pairs_median_jaccard'], 4)}`")
    lines.append(f"- **Betimsel Sosyal Homofili Artışı (Lift):** Arkadaş çiftleri, rastgele arkadaş olmayan çiftlere kıyasla ortalama **{_fmt_float(hom['jaccard_lift_ratio'], 2)} kat** daha yüksek sanatçı Jaccard benzerliği sergilemektedir.")
    lines.append(f"- **Ortak Sanatçı Sayısı (Betimsel):** Arkadaş çiftleri ortalama **{_fmt_float(hom['friend_pairs_mean_shared_artists'], 2)}** (medyan 8) ortak sanatçı paylaşırken, rastgele çiftler yalnızca **{_fmt_float(hom['random_pairs_mean_shared_artists'], 2)}** sanatçı paylaşmaktadır. Arkadaş çiftlerinin **%{_fmt_float(hom['friend_pairs_with_at_least_1_shared_artist_pct'], 2)}**'inde en az 1 ortak sanatçı vardır (rastgele çiftlerde %{_fmt_float(hom['random_pairs_with_at_least_1_shared_artist_pct'], 2)}).")
    lines.append(f"- **Arkadaş Havuzu Kapsama Oranı (Betimsel):** Kullanıcıların **%{_fmt_float(hom['users_with_at_least_1_artist_in_friend_pool_pct'], 2)}**'inin (`1.853 / 1.892`) dinlediği sanatçılardan en az biri arkadaşları tarafından da dinlenmektedir; ortalama olarak bir kullanıcının dinlediği sanatçıların **%{_fmt_float(hom['mean_fraction_of_user_artists_covered_by_friends'], 2)}**'i (medyan **%{_fmt_float(hom['median_fraction_of_user_artists_covered_by_friends'], 2)}**) doğrudan arkadaşlarının dinleme geçmişinde yer almaktadır.")
    lines.append(f"- **Aktivite–Bağlantı İlişkisi (Kullanıcı Düzeyi):** Kullanıcı bazında arkadaş sayısı ile toplam dinleme hacmi arasında pozitif yönlü Spearman sıra korelasyonu gözlenmiştir (`ρ = +{_fmt_float(hom['spearman_friend_count_vs_total_plays_rho'], 4)}`, `p = 8,30 × 10⁻²⁹`).")
    lines.append("")
    lines.append("#### İstatistiksel Çıkarım Çekincesi (Bağımsızlık Varsayımı)")
    lines.append("")
    lines.append(
        "- **Bağımsız Gözlem Varsayımı İhlali:** Keşifsel kodda hesaplanan tek yönlü Mann–Whitney U testi (`U = 134.372.073`, `p < 1e-300`), "
        "tüm çiftlerin birbirinden bağımsız gözlemler olduğu varsayımına dayanmaktadır. Oysa sosyal ağda aynı kullanıcı birden fazla arkadaşlık çiftinde "
        "(en yüksek dereceli kullanıcılarda 119 çifte kadar) tekrar yer almaktadır. Bu düğüm-düzeyi bağımlılık (dyadic dependence) nedeniyle standart "
        "Mann–Whitney U p-değeri **kesin istatistiksel kanıt olarak değerlendirilmemelidir**."
    )
    lines.append(
        "- **İleride Araştırılması Gereken Daha Sağlam Yöntemler:** Kullanıcı bağımlılığını dikkate alan istatistiksel çıkarım için ilerleyen aşamalarda "
        "(i) **ağ/etiket permütasyon testi** (ör. QAP / düğüm permütasyonu), (ii) **düğüm düzeyinde (node-level / cluster) bootstrap** veya "
        "(iii) **kullanıcı düzeyinde eşleştirilmiş özet istatistik testi** (her kullanıcı için kendi arkadaşlarıyla ortalama benzerliği ile rastgele kullanıcılarla "
        "ortalama benzerliği arasındaki farkların incelenmesi) yöntemleri araştırılmalıdır. Mevcut Aşama 1 kodları (`src/data_inspection.py`) bu bağımlılık-duyarlı "
        "testleri içermemektedir; bu revizyonda yeni veya doğrulanmamış bir istatistiksel test sonucu üretilmemiştir."
    )
    lines.append(
        f"- **Yöntem 3 Uygunluk Sonucu:** Veri setinde %100 sosyal kapsama, %100 çift yönlü arkadaşlık yapısı ve betimsel düzeyde belirgin bir sanatçı örtüşmesi "
        "(4,33× Jaccard artışı; ortalama %44,11 arkadaş havuzu kapsaması) bulunduğundan **Yöntem 3 deneysel olarak incelenmeye son derece uygundur**. "
        "Ancak 203 kullanıcının (%10,73) yalnızca 1 arkadaşı olduğu ve MF skoru ile Sosyal skor farklı ölçeklere sahip olacağı için, "
        "`FinalScore(u,i) = α · MFScore(u,i) + (1 - α) · SocialScore(u,i)` birleştirmesinde her iki skorun kullanıcı bazlı tutarlı normalizasyonu ve "
        "`α` parametresinin doğrulama seti/deneysel tarama ile gerekçelendirilmesi zorunludur."
    )
    lines.append("")
    lines.append("![Şekil 6: Betimsel Sosyal Homofili Karşılaştırması ve Dosyalar Arası ID Tutarlılığı](../../results/figures/06_social_homophily_and_id_consistency.png)")
    lines.append("")
    lines.append("*Şekil 6: Arkadaş çiftleri ile rastgele çiftler arasındaki betimsel sanatçı Jaccard benzerliği (sol) ve dosyalar arası ID eşleşme/yetim kayıt denetimi (sağ). Not: Grafik kutusundaki `Mann-Whitney U: p < 1e-300` değeri bağımsız gözlem varsayımına dayanan ham çift-bazlı hesaplamayı gösterir ve düğüm bağımlılığı nedeniyle kesin istatistiksel kanıt olarak yorumlanmamalıdır.*")
    lines.append("")

    # 10. Limitations
    lines.append("## 10. Veri Setinin Olası Sınırlılıkları")
    lines.append("")
    lines.append("1. **Kullanıcı Başına 50 Sanatçı Kırpılması (Right-Censoring):** Kullanıcıların %96,67'sinin yalnızca en çok dinlediği ilk 50 sanatçısı kaydedilmiştir. Daha az dinlenen niş/yeni keşif sanatçıları veri setinde yer almadığından, sistemin gerçek uzun kuyruk keşif başarısı kısmen kısıtlı bir pencereden ölçülecektir.")
    lines.append("2. **Dinleme Zaman Damgasının Yokluğu:** `user_artists.dat` yalnızca kümülatif dinleme toplamlarını (`weight`) içerir; ne zaman dinlendiği bilgisi yoktur. Bu nedenle zamansal (chronological) eğitim/test ayrımı yapılamamakta, kullanıcı içi rastgele/stratified ayrım gerekebilmektedir (yalnızca etiketleme dosyalarında zaman damgası mevcuttur).")
    lines.append("3. **Örneklem Boyutu ve Dönem Yanlılığı (2011 Kesiti):** 1.892 kullanıcı ve 2011 dönemi Last.fm topluluğu (pop/rock ağırlıklı, ör. Lady Gaga, Britney Spears, Rihanna, The Beatles) günümüz dijital akış platformlarının ölçeğini ve müzik dağılımını tam olarak temsil etmez; sonuçlar bu tarihsel/örneklem çerçevesinde yorumlanmalıdır.")
    lines.append("4. **Aşırı Matris Seyrekliği (%99,72) ve Sanatçı Soğuk Başlangıcı:** 17.632 sanatçının 10.679'u (%60,57) yalnızca tek bir kullanıcı tarafından dinlenmiştir. Bu sanatçılar işbirlikçi filtreleme yöntemleriyle genellenemez.")
    lines.append("5. **Örtük Geri Bildirim (Implicit Feedback) Doğası:** Veri setinde açık beğenmeme (negatif değerlendirme) yoktur. Bir kullanıcının bir sanatçıyı dinlememiş olması, onu sevmediği değil henüz keşfetmediği anlamına da gelebilir.")
    lines.append("6. **Düşük Etkileşimli ve Düşük Dereceli Uç Kullanıcılar:** 18 kullanıcının 10'dan az sanatçısı (8 kullanıcının yalnızca 1 sanatçısı) vardır; bu kullanıcılar için anlamlı eğitim/test ayrımı yapılması ve `@10` metriklerinin hesaplanması Aşama 2'de açık kural (ör. minimum etkileşim filtresi veya ayrı raporlama) gerektirir. Benzer biçimde 203 kullanıcının (%10,73) yalnızca 1 arkadaşı olduğundan sosyal sinyalleri yüksek varyanslı olabilir.")
    lines.append("7. **Aykırı Dinleme Sayıları ve Popülerlik Yanlılığı:** Tekil `weight` değerlerinin 352.698'e ulaşması (muhtemel sürekli açık bırakma / otomatik scrobbling davranışı) dönüşümsüz skorlamalarda ciddi çarpıtma riski doğurur.")
    lines.append("8. **Sosyal Ağın Statik ve Ağırlıksız Olması:** `user_friends.dat` arkadaşlıkların gücünü, etkileşim sıklığını veya kurulma tarihini içermez; tüm arkadaşlık bağları eşit ağırlıklı kabul edilmektedir.")
    lines.append("")

    # 11. Technical Decisions & Issues
    lines.append("## 11. Teknik Kararlar, Karşılaşılan Sorunlar ve Çözümler")
    lines.append("")
    lines.append("| # | Karşılaşılan Durum / Karar Noktası | Neden Önemli? | Uygulanan Çözüm |")
    lines.append("| ---: | :--- | :--- | :--- |")
    lines.append("| 1 | `tags.dat` ve `readme.txt` UTF-8 hatası (`0xe1`) | Standart UTF-8 okuma çalışma zamanında `UnicodeDecodeError` üretir. | Kodlama otomatik algılandı; bu iki dosya ISO-8859-1 (Latin-1) ile kayıpsız okundu. |")
    lines.append("| 2 | `tags.dat` içindeki literal `\"none\"` etiketi (`tagID=10386`) | `pandas.read_csv` varsayılan olarak `\"none\"` değerini `NaN` yapıp yanlış eksik değer raporu üretir. | Tüm tablolarda `keep_default_na=False` kullanılarak gerçek boş hücreler ile literal metinler ayrıştırıldı. |")
    lines.append("| 3 | `artists.dat` içindeki 16 çift tırnaklı satır | Varsayılan CSV tırnak ayrıştırması satır kaymasına neden olabilir. | Tüm `.dat` dosyaları `quoting=csv.QUOTE_NONE` ile okunarak 17.632 satır birebir korundu. |")
    lines.append("| 4 | Yerel sistemde kurulu Python bulunmaması | Küresel `pip` veya yönetici izinli kurulum olmadan tekrarlanabilir ortam gerekir. | `uv` aracılığıyla izole Python 3.12 ve proje içi `.venv` oluşturuldu; bağımlılıklar `requirements.txt` dosyasına sabitlendi. |")
    lines.append("| 5 | Ham verilerin GitHub güvenliği | Büyük/ham veri dosyalarının Git deposuna eklenmemesi gerekir. | `data/raw/*` ve `data/processed/*` desenleri `.gitignore` ile hariç tutuldu; orijinal dosyalar yalnızca yerelde değiştirilmeden saklandı. |")
    lines.append("| 6 | GitHub repository adında boşluk kısıtı | GitHub URL'leri boşluk kabul etmez ve otomatik tireye dönüştürür. | Yerel masaüstü klasörü `Socially Enhanced Music Recommendation` adıyla korunurken GitHub deposu `Socially-Enhanced-Music-Recommendation` olarak oluşturuldu. |")
    lines.append("")

    # 12. Artifacts & Test Verification
    lines.append("## 12. Üretilen Kodlar, Çıktılar ve Test Doğrulaması")
    lines.append("")
    lines.append("### Modüler Kod Yapısı")
    lines.append("- `src/config.py`: Merkezi dosya yolları, veri seti URL'si ve sabit rastgele tohum (`RANDOM_SEED = 42`).")
    lines.append("- `src/data_download.py` & `scripts/download_dataset.py`: Resmî GroupLens arşiv indirme, ZIP bütünlük testi ve SHA-256 doğrulama.")
    lines.append("- `src/data_inspection.py`: Dosya envanteri, istatistikler, eksik/tekrar denetimi, sosyal ağ topolojisi, ID tutarlılığı ve homofili analizi.")
    lines.append("- `src/tables_export.py`: Tüm istatistiklerin `results/tables/` altına CSV olarak dışa aktarımı.")
    lines.append("- `src/visualization.py`: 6 adet 300-DPI akademik analiz grafiğinin `results/figures/` altına üretimi.")
    lines.append("- `src/report_generator.py` & `scripts/run_phase01_inspection.py`: Markdown, DOCX ve JSON raporlarının tek komutta üretimi.")
    lines.append("- `tests/test_dataset_inspection.py`: Veri bütünlüğü, hesaplama doğruluğu ve rapor tutarlılığı için otomatik `pytest` doğrulama testleri.")
    lines.append("")
    lines.append("### Üretilen İstatistik Tabloları (`results/tables/`)")
    for tname in generated_tables:
        lines.append(f"- [`{tname}`](../../results/tables/{tname})")
    lines.append("")
    lines.append("### Üretilen Grafikler (`results/figures/`)")
    for fname in generated_figures:
        lines.append(f"- [`{fname}`](../../results/figures/{fname})")
    lines.append("")

    if test_summary is not None:
        lines.append("### Otomatik Test Sonuçları (`pytest`)")
        lines.append("")
        lines.append(f"- **Durum:** `{test_summary.get('status', 'UNKNOWN')}`")
        lines.append(f"- **Toplam Test:** `{test_summary.get('total', 0)}` | **Başarılı:** `{test_summary.get('passed', 0)}` | **Başarısız:** `{test_summary.get('failed', 0)}`")
        lines.append(f"- **Komut:** `{test_summary.get('command', '.venv/Scripts/pytest.exe -v')}`")
        lines.append("")

    # 13. Next Steps
    lines.append("## 13. Sonraki Aşama (Aşama 2: Kesinleştirilmiş Teknik Plan Referansı)")
    lines.append("")
    lines.append("Aşama 1 bulgularına dayanan Aşama 2 tasarım kararları (**K1–K5**) ve teknik düzeltmeleri (**C1–C3**) [Aşama 2 Kesinleştirilmiş Teknik Planı (v2.0)](../phase_02_preprocessing/Phase_02_Technical_Plan.md) belgesinde kesinleştirilmiştir (uygulama onayı beklenmektedir):")
    lines.append("")
    lines.append("1. **Deterministik Eğitim/Test Ayrımı (K1, C1):** `min_interactions >= 5` eşiği (`1.877` kullanıcı, %99,21) ve küresel RNG olmaksızın kullanıcı bazlı `seed_u = 42 + original_userID` üreteciyle %80/%20 ayrım.")
    lines.append("2. **İç Doğrulama ve Cold-Start Politikası (K2, K3):** Dış test kilitli tutularak dış `train` içinden `subtrain/val` ayrımı (`seed_u_val = 10042 + original_userID`) ile `k` ve `alpha` seçimi; birincil değerlendirmede `I_train` (warm) sözlüğü, cold-start öğelerinin şeffaf ayrı raporlanması ve ikincil ham test seti tablosu.")
    lines.append("3. **Etkileşim Ağırlığı ve Sızıntısız Üç Yöntem (K4, K5, C2, C3):** `log1p(weight)` dönüşümü; Yöntem 1 için `unique_listeners_train`; Yöntem 2 için `TruncatedSVD` (implicit-feedback sınırları açıkça belirtilerek); Yöntem 3 için aynı MF modelinin yeniden eğitilmeden satır-normalize arkadaş eğitim skoruyla güvenli Min-Max/maksimum normalizasyonu ve arkadaş derecesi alt-grup analizi (`1–3`, `4–15`, `16+`, `sinyalsiz`).")
    lines.append("")

    return "\n".join(lines)


def build_phase01_docx(
    metrics: Dict[str, Any],
    out_path: Path,
    figures_dir: Path,
    repo_url: str,
    model_info: Dict[str, str],
    test_summary: Optional[Dict[str, Any]] = None,
) -> None:
    """Create a publication-grade academic Word (.docx) report for Phase 1."""
    doc = Document()

    # Configure margins (0.85 inch for comfortable wide tables & figures)
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)
        section.different_first_page_header_footer = False
        header_p = section.header.paragraphs[0]
        header_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        hr = header_p.add_run("Gazi Üniversitesi Bilgisayar Mühendisliği YL — Sosyal Ağ Analizi ve Güvenliği")
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = MUTED_RGB
        _add_page_number_footer(section)

    core = metrics["core_statistics"]
    pc = metrics["play_count_analysis"]
    pc_d = pc["descriptive_stats"]
    pc_l = pc["log10_descriptive_stats"]
    social = metrics["friendship_graph"]
    idc = metrics["id_consistency"]
    readiness = metrics["recommender_readiness"]
    mat = readiness["interaction_matrix"]
    upt = readiness["user_profile_thresholds"]
    conc = readiness["artist_cold_start_and_concentration"]
    hom = readiness["social_homophily_diagnostic"]
    miss = metrics["missing_and_duplicates"]["missing"]
    dups = metrics["missing_and_duplicates"]["duplicates_and_anomalies"]

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Title Banner
    p_univ = doc.add_paragraph()
    p_univ.paragraph_format.space_before = Pt(0)
    p_univ.paragraph_format.space_after = Pt(2)
    r_univ = p_univ.add_run("GAZİ ÜNİVERSİTESİ • BİLGİSAYAR MÜHENDİSLİĞİ YÜKSEK LİSANS PROGRAMI")
    r_univ.bold = True
    r_univ.font.name = "Calibri"
    r_univ.font.size = Pt(9.5)
    r_univ.font.color.rgb = STEEL_RGB

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(4)
    r_title = p_title.add_run("Socially Enhanced Music Recommendation")
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(20)
    r_title.font.color.rgb = NAVY_RGB

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run("Aşama 1 Teknik Raporu: Last.fm HetRec 2011 Veri Setinin İncelenmesi ve Uygunluk Değerlendirmesi")
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(12.5)
    r_sub.font.color.rgb = DARK_TEXT_RGB

    # Metadata box table
    meta_rows = [
        ["Ders", "Sosyal Ağ Analizi ve Güvenliği"],
        ["Veri Seti", "Last.fm HetRec 2011 (hetrec2011-lastfm-2k) — GroupLens Resmî Kaynağı"],
        ["Kapsam", "Aşama 1 (Yalnızca veri indirme, inceleme, istatistikler, görselleştirme ve uygunluk analizi)"],
        ["Rapor Sürümü", "v1.1 (Metodolojik yorum düzeltmeleri uygulandı; sayısal sonuçlar değiştirilmedi)"],
        ["GitHub Repository", repo_url],
        ["Rapor Tarihi", now_str],
        ["Antigravity Modeli", f"{model_info['primary_model']} — {model_info['rationale']}"],
    ]
    _add_styled_table(doc, ["Proje Bilgisi", "Değer"], meta_rows, font_size=9.2)

    _add_callout(
        doc,
        "Metodolojik Revizyon Notu (v1.1)",
        [
            "• Sosyal Homofili Yorumu: Ortalama/medyan Jaccard (0,1026 vs 0,0237), 4,33× lift ve ortak sanatçı sayıları (8,75 vs 2,16) betimsel bulgular olarak korunmuştur. Standart Mann–Whitney U p-değerinin çiftler arası kullanıcı bağımlılığı nedeniyle bağımsız gözlem varsayımını ihlal edebileceği açıkça belirtilmiş; kesin istatistiksel kanıt iddiası kaldırılmış ve permütasyon testi / düğüm düzeyinde bootstrap alternatifleri not edilmiştir.",
            "• Küçük Dünya (Small-World) Yorumu: Mevcut yol uzunluğu (3,52), çap (9) ve kümelenme katsayısı (0,1865) değerleri korunmuş; ancak rastgele ağ referans modelleriyle karşılaştırma yapılmadan küçük dünya özelliği kesin doğrulanmış gibi sunulmayarak 'küçük dünya özelliği açısından incelenmeye değer ağ yapısı' şeklinde temkinli ifade edilmiştir.",
        ],
    )

    # 1. Yönetici Özeti
    _add_heading(doc, "1. Yönetici Özeti ve Temel Bulgular", level=1)
    _add_body(
        doc,
        "Bu akademik çalışmada, kullanıcıların müzik dinleme geçmişlerine ek olarak sosyal arkadaşlık ilişkilerinin "
        "müzik öneri sistemlerinin performansını artırıp artırmadığı araştırılmaktadır. Projenin ilk aşamasında resmî "
        "Last.fm HetRec 2011 veri seti hiçbir orijinal dosya değiştirilmeden yerel data/raw/ dizinine indirilmiş, "
        "bütün tablolar kodlama, şema, eksik/tekrar kayıt, sosyal ağ simetrisi, dosyalar arası kimlik tutarlılığı "
        "ve öneri yaklaşımı uygunluğu açısından kapsamlı biçimde incelenmiştir."
    )

    kpi_rows = [
        ["Toplam Kullanıcı Sayısı", _fmt_int(core["total_users"]), "Tüm dosyalarda %100 birebir aynı kullanıcı kümesi"],
        ["Toplam Sanatçı Sayısı (artists.dat)", _fmt_int(core["total_artists_catalog"]), "user_artists.dat ile %100 birebir eşleşir"],
        ["Toplam Dinleme Etkileşimi", _fmt_int(core["total_listening_interactions"]), "Benzersiz (userID, artistID) çifti, tekrar = 0"],
        ["Toplam Dinleme Hacmi (weight toplamı)", _fmt_int(core["total_play_count_sum"]), f"Çarpıklık = {_fmt_float(pc_d['skewness'], 2)} (aşırı sağa çarpık)"],
        ["Etkileşim Matrisi Seyrekliği / Yoğunluğu", f"%{_fmt_float(mat['sparsity_pct'], 4)} / %{_fmt_float(mat['density_pct'], 4)}", "1.892 × 17.632 = 33.359.744 hücre"],
        ["Arkadaşlık İlişkileri (Yönlü / Yönsüz)", f"{_fmt_int(core['total_friendship_rows_directed'])} / {_fmt_int(core['total_friendship_pairs_undirected'])}", "%100 çift yönlü (reciprocity = 1,0000), öz-döngü = 0"],
        ["Kullanıcı Başına Ort. Sanatçı / Dinleme", f"{_fmt_float(core['avg_unique_artists_per_user'], 2)} / {_fmt_float(core['avg_total_plays_per_user'], 1)}", f"Kullanıcıların %{_fmt_float(upt['users_with_exactly_50_artists_pct'], 2)}'si tam 50 sanatçı"],
        ["Kullanıcı Başına Ort. Arkadaş Sayısı", _fmt_float(core["avg_friends_per_user"], 2), "Medyan = 6,0; min = 1 (izole = 0), maks = 119"],
        ["Sosyal Homofili Artışı (Betimsel Lift)", f"{_fmt_float(hom['jaccard_lift_ratio'], 2)}×", "Betimsel bulgu: Ort. 8,75 vs 2,16 ortak sanatçı (bağımlı çiftler nedeniyle p-değeri kesin kanıt değildir)"],
    ]
    _add_styled_table(doc, ["Temel Gösterge", "Ölçülen Değer", "Özet Değerlendirme"], kpi_rows, font_size=8.8)

    _add_callout(
        doc,
        "Aşama 1 Kritik Metodolojik Keşifler",
        [
            "• 50 Sanatçı Kırpılması (Right-Censoring): 1.892 kullanıcının 1.829'u (%96,67) tam olarak 50 sanatçıya sahiptir; veri seti kullanıcıların en çok dinlediği ilk 50 sanatçı ile sınırlıdır.",
            "• Tam Simetrik ve %100 Kapsamalı Sosyal Ağ: Arkadaşlık ilişkilerinin tamamı çift yönlüdür (12.717 benzersiz yönsüz bağ) ve her kullanıcının en az 1 arkadaşı vardır.",
            "• Betimsel Sosyal Homofili Bulgusu: Gerçek arkadaş çiftlerinin ortalama sanatçı Jaccard benzerliği rastgele çiftlere kıyasla 4,33 kat daha yüksektir (0,1026 vs 0,0237) ve kullanıcı sanatçılarının ortalama %44,11'i arkadaş havuzundadır. Çiftler bağımsız olmadığından bu bulgu kesin hipotez kanıtı yerine güçlü betimsel motivasyon olarak değerlendirilir.",
            "• Kodlama ve Ayrıştırma Koruması: tags.dat ve readme.txt dosyaları ISO-8859-1 (Latin-1) kodlamalıdır; ayrıca tags.dat içinde varsayılan pandas ayrıştırıcısının hatalı biçimde NaN'a çevirdiği literal 'none' etiketi tespit edilmiştir.",
        ],
    )

    # 2. Dosya Envanteri
    _add_heading(doc, "2. Veri Seti Kaynağı ve Dosya Envanteri", level=1)
    _add_body(
        doc,
        "Veri seti resmî GroupLens dağıtımından (https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip) "
        "indirilmiş ve ZIP bütünlüğü doğrulandıktan sonra orijinal 7 dosya data/raw/ klasörüne çıkarılmıştır."
    )
    inv_rows = []
    for item in metrics["file_inventory"]:
        inv_rows.append(
            [
                item["filename"],
                f"{_fmt_float(item['size_kb'], 1)} KB",
                item["encoding_used"],
                ", ".join(item["columns"]) if item["columns"] else "Düz metin",
                _fmt_int(item["data_rows"]),
                item["sha256"][:12],
            ]
        )
    _add_styled_table(
        doc,
        ["Dosya Adı", "Boyut", "Kodlama", "Sütunlar", "Satır", "SHA-256"],
        inv_rows,
        font_size=8.3,
    )
    for item in metrics["file_inventory"]:
        _add_bullet(doc, item["description_tr"], bold_prefix=f"{item['filename']}: ")

    # 3. Dağılım İstatistikleri & Play Count
    _add_heading(doc, "3. Temel İstatistikler ve Dinleme Sayısı (weight) Dağılımı", level=1)
    dist_table_rows = []
    for label, d in [
        ("Play Count (weight)", pc_d),
        ("log10(weight)", pc_l),
        ("Kullanıcı / Sanatçı", core["per_user_unique_artists_stats"]),
        ("Kullanıcı / Top. Dinleme", core["per_user_total_plays_stats"]),
        ("Sanatçı / Dinleyici", core["per_artist_listeners_stats"]),
        ("Sanatçı / Top. Dinleme", core["per_artist_total_plays_stats"]),
        ("Kullanıcı / Arkadaş", core["per_user_friends_stats"]),
    ]:
        dec = 2 if "log10" in label else 1
        dist_table_rows.append(
            [
                label,
                _fmt_float(d["mean"], 2),
                _fmt_float(d["std"], 2),
                _fmt_float(d["min"], dec),
                _fmt_float(d["q25"], dec),
                _fmt_float(d["median"], dec),
                _fmt_float(d["q75"], dec),
                _fmt_float(d["p95"], dec),
                _fmt_float(d["max"], dec),
                _fmt_float(d["skewness"], 2),
            ]
        )
    _add_styled_table(
        doc,
        ["Dağılım", "Ort.", "Std.", "Min", "Q25", "Medyan", "Q75", "P95", "Maks", "Çarpıklık"],
        dist_table_rows,
        font_size=7.9,
    )
    _add_body(
        doc,
        f"Etkileşim bazlı dinleme sayıları (weight) 1 ile 352.698 arasında değişmektedir (medyan = 260, ortalama = 745,24). "
        f"IQR üst sınırının (1.374,5) üzerinde 9.404 aykırı gözlem (%10,13) ve 100.000 dinlemeyi aşan 25 uç kayıt mevcuttur "
        f"(en yüksek kayıt: Kullanıcı 1642 → Depeche Mode, 352.698 dinleme). log10 dönüşümü uygulandığında çarpıklık "
        f"43,27'den -0,50'ye, aşırı basıklık ise 2.893,74'ten 1,34'e düşmektedir. Bu sonuç, Aşama 2'de TruncatedSVD öncesi "
        f"log1p(weight) ölçeklemesinin deneysel olarak incelenmesini doğrudan gerekçelendirmektedir."
    )
    _add_figure(
        doc,
        figures_dir / "01_play_count_distribution.png",
        "Şekil 1: Dinleme sayısı (weight) log10 olasılık yoğunluğu (sol) ve log-log ağır kuyruk CCDF eğrisi (sağ).",
    )

    # 4. Kullanıcı Aktivitesi & Sanatçı Popülerliği
    _add_heading(doc, "4. Kullanıcı Aktivitesi ve Sanatçı Popülerliği Analizi", level=1)
    _add_body(
        doc,
        f"Kullanıcıların %96,67'si (1.829 kullanıcı) tam olarak 50 sanatçı dinleme kaydına sahiptir. 10'dan az sanatçıya sahip "
        f"yalnızca 18 kullanıcı, 5'ten az sanatçıya sahip 15 kullanıcı ve tek sanatçıya sahip 8 kullanıcı bulunmaktadır. "
        f"Sanatçı tarafında ise şiddetli bir uzun kuyruk gözlenmektedir: 17.632 sanatçının 10.679'u (%60,57) yalnızca 1 kullanıcı "
        f"tarafından dinlenmiştir. İlk %1 sanatçı etkileşimlerin %{conc['top_1pct_artists_share_of_interactions_pct']}'ini ve "
        f"toplam dinlemelerin %{conc['top_1pct_artists_share_of_plays_pct']}'ünü, ilk %20 sanatçı ise etkileşimlerin "
        f"%{conc['top_20pct_artists_share_of_interactions_pct']}'ünü ve toplam dinlemelerin %{conc['top_20pct_artists_share_of_plays_pct']}'unu oluşturmaktadır."
    )
    _add_figure(
        doc,
        figures_dir / "02_user_activity_distribution.png",
        "Şekil 2: Kullanıcı başına benzersiz sanatçı aralığı dağılımı (sol) ve toplam dinleme hacmi dağılımı (sağ).",
    )
    _add_figure(
        doc,
        figures_dir / "03_artist_popularity_long_tail.png",
        "Şekil 3: Sanatçı popülerliği log-log sıra–frekans eğrisi (sol) ve Pareto yoğunlaşma eğrileri (sağ).",
    )

    top_comp_rows = []
    for i in range(10):
        al = metrics["top20_artists_by_listeners"][i]
        ap = metrics["top20_artists_by_total_plays"][i]
        top_comp_rows.append(
            [
                str(i + 1),
                al["artist_name"],
                f"{_fmt_int(al['unique_listeners'])} (%{_fmt_float(al['listener_share_pct'], 1)})",
                ap["artist_name"],
                f"{_fmt_int(ap['total_plays'])} ({_fmt_int(ap['unique_listeners'])} dinl.)",
            ]
        )
    _add_styled_table(
        doc,
        ["Sıra", "Dinleyici Sayısına Göre İlk 10", "Dinleyici", "Toplam Dinlemeye Göre İlk 10", "Toplam Dinleme"],
        top_comp_rows,
        font_size=8.4,
    )
    _add_figure(
        doc,
        figures_dir / "04_top15_artists_comparison.png",
        "Şekil 4: Benzersiz dinleyici sayısı (sol) ve toplam dinleme hacmi (sağ) ölçütlerine göre İlk 15 sanatçı.",
    )

    # 5. Sosyal Ağ Yapısı
    _add_heading(doc, "5. Sosyal Ağ (Arkadaşlık İlişkileri) Yapısal Analizi", level=1)
    _add_body(
        doc,
        f"user_friends.dat dosyasındaki 25.434 yönlü satır incelendiğinde her (u, v) bağlantısının tersi olan (v, u) "
        f"bağlantısının da dosyada yer aldığı doğrulanmıştır (asimetrik kenar = 0, öz-döngü = 0, karşılıklılık = 1,0000). "
        f"Bu durum, sosyal ağın 1.892 düğümlü ve 12.717 kenarlı tam simetrik (çift yönlü) bir graf olduğunu kanıtlamaktadır. "
        f"Graf yoğunluğu {social['graph_density']:.4f} olup ağ 20 bağlı bileşenden oluşur; dev bileşen 1.843 kullanıcıyla "
        f"ağın %{social['giant_component_pct']:.2f}'ini kapsamaktadır. Dev bileşende ortalama en kısa yol uzunluğu "
        f"{social['giant_component_avg_shortest_path']:.2f}, çap {social['giant_component_diameter']}, ortalama yerel "
        f"kümelenme katsayısı {social['average_local_clustering']:.4f}, küresel geçişkenlik {social['global_transitivity']:.4f} "
        f"ve derece assortativitesi +{social['degree_assortativity']:.4f}'tür. Bu metrikler küçük dünya özelliği açısından "
        f"incelenmeye değer bir ağ yapısına işaret etse de düşük ortalama yol uzunluğu ve kümelenme katsayısı tek başına "
        f"küçük dünya özelliğini kanıtlamaz; kesin yargı için eşdeğer rastgele ağ modelleriyle (ör. Erdős–Rényi veya "
        f"konfigürasyon modeli) karşılaştırma yapılması gerekir (bu aşamada ek rastgele ağ karşılaştırması yapılmamıştır)."
    )
    _add_figure(
        doc,
        figures_dir / "05_social_network_degree_distribution.png",
        "Şekil 5: Arkadaş sayısı (derece) dağılımı ve topoloji özeti (sol) ile log-log derece CCDF eğrisi (sağ).",
    )

    # 6. Veri Kalitesi & ID Tutarlılığı
    _add_heading(doc, "6. Eksik Kayıtlar, Tekrarlar ve Dosyalar Arası ID Tutarlılığı", level=1)
    qual_rows = [
        ["artists.dat", _fmt_int(miss["artists"]["row_count"]), "444 (pictureURL, %2,52)", "0", "12 harf duyarsız ad varyantı (Unicode/Kiril)"],
        ["user_artists.dat", _fmt_int(miss["user_artists"]["row_count"]), "0", "0", "(u,a) tekrarı = 0; weight ≤ 0 = 0"],
        ["user_friends.dat", _fmt_int(miss["user_friends"]["row_count"]), "0", "0", "(u,f) tekrarı = 0; öz-döngü = 0"],
        ["tags.dat", _fmt_int(miss["tags"]["row_count"]), "0 (1 literal 'none')", "0", "ISO-8859-1 kodlamalı; tekrar = 0"],
        ["user_taggedartists*.dat", _fmt_int(miss["user_taggedartists"]["row_count"]), "0", "0", "5 adet 2002 öncesi yıl (1956, 1957, 1979); 390 yetim artistID"],
    ]
    _add_styled_table(
        doc,
        ["Tablo", "Satır", "Eksik Hücre", "Tam Tekrar", "Anahtar Tekrarı / Anomaliler"],
        qual_rows,
        font_size=8.4,
    )
    _add_body(
        doc,
        "Dosyalar arası kimlik eşleşmesinde çekirdek tablolar (artists.dat, user_artists.dat, user_friends.dat) "
        "arasında %100 birebir tutarlılık saptanmıştır (1.892 kullanıcı ve 17.632 sanatçı tam örtüşmektedir). "
        "Buna karşın etiketleme dosyalarında (user_taggedartists*.dat) artists.dat ve user_artists.dat içinde bulunmayan "
        "390 adet yetim artistID yer almaktadır. Üç öneri yaklaşımımız etiket dosyalarını kullanmayacağından bu tutarsızlık "
        "ana deney boru hattını doğrudan etkilememektedir."
    )

    # 7. Üç Öneri Yaklaşımı İçin Uygunluk
    _add_heading(doc, "7. Üç Öneri Yaklaşımı İçin Uygunluk Değerlendirmesi", level=1)
    _add_bullet(
        doc,
        f"İlk %10 sanatçının etkileşimlerin %{conc['top_10pct_artists_share_of_interactions_pct']}'ini oluşturması ve en popüler 10 sanatçının "
        f"kullanıcıların %{conc['users_reached_by_top10_by_listeners_pct']}'ine ulaşması sayesinde güçlü bir karşılaştırma tabanı sağlar. "
        "Dinleyici sayısı ve toplam weight tanımları arasındaki fark nedeniyle popülerlik ölçütü Aşama 3'te açıkça sabitlenmelidir.",
        bold_prefix="Yöntem 1 (Popularity-Based Recommendation): ",
    )
    _add_bullet(
        doc,
        f"1.892 × 17.632 seyrek matris TruncatedSVD ile çok hızlı faktörleştirilebilir. Ancak ham weight değerlerindeki aşırı çarpıklık "
        "(43,27) nedeniyle Aşama 2'de log1p(weight) dönüşümü ve %60,57 oranındaki tek dinleyicili sanatçılar için ayrım davranışı dikkatle ele alınmalıdır.",
        bold_prefix="Yöntem 2 (Matrix Factorization — TruncatedSVD): ",
    )
    _add_bullet(
        doc,
        f"Tüm kullanıcıların en az 1 arkadaşa sahip olması (%100 kapsama) ve betimsel karşılaştırmada arkadaş çiftlerinin "
        f"rastgele çiftlere göre ortalama 4,33 kat daha yüksek sanatçı Jaccard benzerliği (0,1026 vs 0,0237; medyan 0,0870 vs 0,0101; "
        f"8,75 vs 2,16 ortak sanatçı) göstermesi Yöntem 3'ü deneysel olarak incelemek için güçlü betimsel gerekçe sunmaktadır. "
        f"Bir kullanıcının dinlediği sanatçıların ortalama %{hom['mean_fraction_of_user_artists_covered_by_friends']}'i doğrudan arkadaş havuzunda yer almaktadır. "
        "Metodolojik Not: Keşifsel kodda hesaplanan Mann–Whitney U p-değeri (p < 1e-300) çiftlerin bağımsız gözlemler olduğu "
        "varsayımına dayandığından ve aynı kullanıcı birden fazla arkadaşlık çiftinde yer aldığından kesin istatistiksel kanıt "
        "olarak kabul edilmemelidir. Daha sağlam istatistiksel çıkarım için ileride ağ permütasyon testi, düğüm düzeyinde (node-level) "
        "bootstrap veya kullanıcı düzeyinde eşleştirilmiş karşılaştırma yöntemleri araştırılmalıdır (bu aşamada yeni bir istatistiksel "
        "test üretilmemiştir). Skor birleştirmede (FinalScore = α·MFScore + (1-α)·SocialScore) kullanıcı bazlı normalizasyon ve "
        "α parametresinin doğrulama setiyle deneysel seçimi kritik olacaktır.",
        bold_prefix="Yöntem 3 (Socially Enhanced Matrix Factorization): ",
    )
    _add_figure(
        doc,
        figures_dir / "06_social_homophily_and_id_consistency.png",
        "Şekil 6: Betimsel sosyal homofili karşılaştırması (sol) ve dosyalar arası ID tutarlılığı (sağ). "
        "(Not: Grafikteki Mann-Whitney U p-değeri bağımsız gözlem varsayımına dayanan ham çift-bazlı hesaptır; "
        "düğüm bağımlılığı nedeniyle kesin istatistiksel kanıt sayılmaz.)",
    )

    # 8. Sınırlılıklar
    _add_heading(doc, "8. Veri Setinin Olası Sınırlılıkları", level=1)
    limitations = [
        ("50 Sanatçı Kırpılması (Right-Censoring): ", "Kullanıcıların %96,67'sinde yalnızca ilk 50 sanatçı yer alır; daha az dinlenen uzun kuyruk tercihleri veri setinde görülmez."),
        ("Dinleme Zaman Damgasının Yokluğu: ", "user_artists.dat yalnızca kümülatif dinleme toplamlarını içerir; zamansal (chronological) eğitim/test ayrımı yapılamaz."),
        ("Örneklem Boyutu ve 2011 Dönemi Yanlılığı: ", "1.892 kullanıcılı 2011 Last.fm kesiti günümüz büyük ölçekli yayın platformlarını tam olarak temsil etmez."),
        ("Aşırı Seyreklik (%99,72) ve Tek Dinleyicili Sanatçılar: ", "Sanatçıların %60,57'sinin tek dinleyicisi olması işbirlikçi filtreleme için ciddi soğuk başlangıç zorluğu oluşturur."),
        ("Örtük Geri Bildirim ve Negatif Sinyal Eksikliği: ", "Dinlenmemiş sanatçılar gerçek beğenmeme ile keşfedilmemişlik arasında ayrım yapılamadan gözlenir."),
        ("Düşük Etkileşimli / Tek Arkadaşlı Uç Kullanıcılar: ", "18 kullanıcı <10 sanatçıya (8 kullanıcı yalnızca 1 sanatçıya), 203 kullanıcı ise yalnızca 1 arkadaşa sahiptir."),
        ("Aykırı Dinleme Hacimleri ve Statik Sosyal Ağ: ", "352.698'e varan uç dinleme sayıları ve arkadaşlık bağ ağırlıklarının olmaması modelleme aşamasında önlem gerektirir."),
    ]
    for bp, txt in limitations:
        _add_bullet(doc, txt, bold_prefix=bp)

    # 9. Testler ve Sonraki Adımlar
    _add_heading(doc, "9. Teknik Kararlar, Doğrulama Testleri ve Sonraki Adımlar", level=1)
    if test_summary is not None:
        _add_body(
            doc,
            f"Aşama 1 kodları, ham veri bütünlüğü, istatistik hesaplamaları ve üretilen çıktılar pytest doğrulama paketiyle "
            f"test edilmiştir: Durum = {test_summary.get('status', 'UNKNOWN')} "
            f"({test_summary.get('passed', 0)}/{test_summary.get('total', 0)} test başarılı, {test_summary.get('failed', 0)} başarısız)."
        )
    _add_body(
        doc,
        "Aşama 1 bulgularına dayanan Aşama 2 tasarım kararları (K1–K5) ve teknik düzeltmeleri (C1–C3), "
        "reports/phase_02_preprocessing/Phase_02_Technical_Plan.md/.docx belgesinde kesinleştirilmiştir (uygulama onayı "
        "beklenmektedir): (1) min_interactions >= 5 (1.877 kullanıcı) ve kullanıcı bazlı seed_u = 42 + original_userID ile "
        "deterministik %80/%20 dış ayrım (K1, C1); (2) dış test kilitli kalarak train içi subtrain/val doğrulaması ve "
        "I_train (warm) birincil değerlendirme + şeffaf cold-start raporlaması (K2, K3); (3) log1p(weight), Yöntem 1 için "
        "unique_listeners_train, Yöntem 2 için TruncatedSVD ve Yöntem 3 için güvenli normalizasyon ile arkadaş derecesi "
        "alt-grup analizi (K4, K5, C2, C3)."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def write_phase01_reports(
    metrics: Dict[str, Any],
    generated_tables: List[str],
    generated_figures: List[str],
    repo_url: str,
    local_dir: str,
    model_info: Dict[str, str],
    test_summary: Optional[Dict[str, Any]] = None,
    report_dir: Path = PHASE01_REPORT_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
) -> Dict[str, str]:
    """Write Markdown, DOCX, and structured JSON summary reports for Phase 1."""
    report_dir.mkdir(parents=True, exist_ok=True)

    md_path = report_dir / "Dataset_Inspection_Report.md"
    docx_path = report_dir / "Dataset_Inspection_Report.docx"
    json_path = report_dir / "Dataset_Inspection_Summary.json"

    md_content = build_phase01_markdown(
        metrics=metrics,
        generated_tables=generated_tables,
        generated_figures=generated_figures,
        repo_url=repo_url,
        model_info=model_info,
        test_summary=test_summary,
    )
    md_path.write_text(md_content, encoding="utf-8")

    build_phase01_docx(
        metrics=metrics,
        out_path=docx_path,
        figures_dir=figures_dir,
        repo_url=repo_url,
        model_info=model_info,
        test_summary=test_summary,
    )

    summary_payload = {
        "phase": "phase_01_dataset_inspection",
        "phase_title": "Veri Setinin İncelenmesi (Last.fm HetRec 2011)",
        "report_version": "1.1",
        "status": "completed" if (test_summary and test_summary.get("failed", 1) == 0) else "in_progress",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "name": "Socially Enhanced Music Recommendation",
            "institution": "Gazi Üniversitesi Bilgisayar Mühendisliği Yüksek Lisans Programı",
            "course": "Sosyal Ağ Analizi ve Güvenliği",
            "local_workspace": local_dir,
            "github_repository_url": repo_url,
            "branch": "main",
        },
        "model_and_agent_selection": model_info,
        "methods_used": [
            "Resmî GroupLens ZIP arşivi indirme ve SHA-256 bütünlük doğrulaması",
            "UTF-8 / ISO-8859-1 kodlama algılama ve QUOTE_NONE / keep_default_na=False güvenli TSV ayrıştırma",
            "Betimsel dağılım istatistikleri (konum, yayılım, çarpıklık, basıklık, Gini, Pareto)",
            "Sosyal ağ simetri, karşılıklılık, bağlı bileşen, en kısa yol, çap, kümelenme ve assortativite analizi (rastgele ağ karşılaştırması yapılmadan yapısal gözlem düzeyinde)",
            "Dosyalar arası kullanıcı, sanatçı ve etiket ID tutarlılık denetimi",
            "Betimsel sosyal homofili karşılaştırması (12.717 arkadaş çifti vs 12.717 rastgele çift; bağımsız gözlem varsayımı çekincesiyle raporlanmıştır)",
        ],
        "methodological_revisions_v1_1": {
            "numerical_values_changed": False,
            "new_statistical_or_network_computations_added": False,
            "social_homophily_interpretation": {
                "classification": "descriptive_finding_only",
                "preserved_descriptive_metrics": {
                    "friend_pairs_mean_jaccard": metrics["recommender_readiness"]["social_homophily_diagnostic"]["friend_pairs_mean_jaccard"],
                    "friend_pairs_median_jaccard": metrics["recommender_readiness"]["social_homophily_diagnostic"]["friend_pairs_median_jaccard"],
                    "random_pairs_mean_jaccard": metrics["recommender_readiness"]["social_homophily_diagnostic"]["random_pairs_mean_jaccard"],
                    "random_pairs_median_jaccard": metrics["recommender_readiness"]["social_homophily_diagnostic"]["random_pairs_median_jaccard"],
                    "jaccard_lift_ratio": metrics["recommender_readiness"]["social_homophily_diagnostic"]["jaccard_lift_ratio"],
                    "friend_pairs_mean_shared_artists": metrics["recommender_readiness"]["social_homophily_diagnostic"]["friend_pairs_mean_shared_artists"],
                    "random_pairs_mean_shared_artists": metrics["recommender_readiness"]["social_homophily_diagnostic"]["random_pairs_mean_shared_artists"],
                },
                "caveat": (
                    "Standart Mann-Whitney U p-değeri çiftlerin bağımsız gözlemler olduğu varsayımına dayanır. "
                    "Aynı kullanıcı birden fazla arkadaşlık çiftinde yer aldığından (dyadic dependence) bağımsızlık varsayımı ihlal edilebilir; "
                    "dolayısıyla bu p-değeri kesin istatistiksel kanıt olarak sunulmamaktadır."
                ),
                "recommended_future_alternatives": [
                    "Ağ / düğüm permütasyon testi (ör. QAP veya etiket permütasyonu)",
                    "Düğüm düzeyinde (node-level / cluster) bootstrap",
                    "Kullanıcı düzeyinde eşleştirilmiş özet karşılaştırma (her kullanıcı için arkadaş ortalaması vs rastgele kullanıcı ortalaması farkı)",
                ],
                "current_code_limitation": (
                    "Mevcut Aşama 1 kodları (src/data_inspection.py) bağımlılık-duyarlı permütasyon veya node-level bootstrap testlerini "
                    "içermemektedir; bu revizyonda yeni veya doğrulanmamış istatistiksel test sonucu üretilmemiştir."
                ),
            },
            "small_world_interpretation": {
                "classification": "worth_investigating_not_proven",
                "preserved_structural_metrics": {
                    "connected_components_count": metrics["friendship_graph"]["connected_components_count"],
                    "giant_component_nodes": metrics["friendship_graph"]["giant_component_nodes"],
                    "giant_component_pct": metrics["friendship_graph"]["giant_component_pct"],
                    "giant_component_avg_shortest_path": metrics["friendship_graph"]["giant_component_avg_shortest_path"],
                    "giant_component_diameter": metrics["friendship_graph"]["giant_component_diameter"],
                    "average_local_clustering": metrics["friendship_graph"]["average_local_clustering"],
                    "global_transitivity": metrics["friendship_graph"]["global_transitivity"],
                },
                "caveat": (
                    "Düşük ortalama en kısa yol uzunluğu (3,5186) ve gözlenen kümelenme katsayısı (0,1865) tek başına küçük dünya "
                    "özelliğini kanıtlamaz. Kesin doğrulama için aynı boyut/derece dağılımına sahip rastgele ağ referans modelleriyle "
                    "(Erdős–Rényi veya konfigürasyon modeli) karşılaştırma gereklidir."
                ),
                "cautious_framing": "Küçük dünya özelliği açısından incelenmeye değer ağ yapısı",
                "random_graph_comparison_performed": False,
            },
        },
        "key_findings": {
            "total_users": metrics["core_statistics"]["total_users"],
            "total_artists_catalog": metrics["core_statistics"]["total_artists_catalog"],
            "total_listening_interactions": metrics["core_statistics"]["total_listening_interactions"],
            "total_play_count_sum": metrics["core_statistics"]["total_play_count_sum"],
            "matrix_sparsity_pct": metrics["recommender_readiness"]["interaction_matrix"]["sparsity_pct"],
            "matrix_density_pct": metrics["recommender_readiness"]["interaction_matrix"]["density_pct"],
            "total_friendship_rows_directed": metrics["core_statistics"]["total_friendship_rows_directed"],
            "total_friendship_pairs_undirected": metrics["core_statistics"]["total_friendship_pairs_undirected"],
            "friendship_strictly_bidirectional": metrics["friendship_graph"]["is_strictly_bidirectional"],
            "friendship_reciprocity_ratio": metrics["friendship_graph"]["reciprocity_ratio"],
            "avg_unique_artists_per_user": metrics["core_statistics"]["avg_unique_artists_per_user"],
            "avg_total_plays_per_user": metrics["core_statistics"]["avg_total_plays_per_user"],
            "avg_friends_per_user": metrics["core_statistics"]["avg_friends_per_user"],
            "users_with_exactly_50_artists_pct": metrics["recommender_readiness"]["user_profile_thresholds"]["users_with_exactly_50_artists_pct"],
            "artists_with_1_listener_pct": metrics["recommender_readiness"]["artist_cold_start_and_concentration"]["artists_with_1_listener_pct"],
            "play_count_skewness_raw": round(metrics["play_count_analysis"]["descriptive_stats"]["skewness"], 4),
            "play_count_skewness_log10": round(metrics["play_count_analysis"]["log10_descriptive_stats"]["skewness"], 4),
            "social_homophily_jaccard_lift": metrics["recommender_readiness"]["social_homophily_diagnostic"]["jaccard_lift_ratio"],
            "friend_pool_artist_coverage_mean_pct": metrics["recommender_readiness"]["social_homophily_diagnostic"]["mean_fraction_of_user_artists_covered_by_friends"],
            "missing_cells_artists_pictureURL": metrics["missing_and_duplicates"]["missing"]["artists"]["columns"]["pictureURL"]["empty_or_whitespace_count"],
            "orphan_tagged_artist_ids_not_in_catalog": metrics["id_consistency"]["artists"]["in_tagged_not_in_catalog"],
        },
        "full_metrics": metrics,
        "generated_files": {
            "reports": [
                "reports/phase_01_dataset_inspection/Dataset_Inspection_Report.md",
                "reports/phase_01_dataset_inspection/Dataset_Inspection_Report.docx",
                "reports/phase_01_dataset_inspection/Dataset_Inspection_Summary.json",
            ],
            "tables": [f"results/tables/{name}" for name in generated_tables],
            "figures": [f"results/figures/{name}" for name in generated_figures],
            "source_modules": [
                "src/config.py",
                "src/data_download.py",
                "src/data_inspection.py",
                "src/tables_export.py",
                "src/visualization.py",
                "src/report_generator.py",
            ],
            "scripts": [
                "scripts/download_dataset.py",
                "scripts/run_phase01_inspection.py",
            ],
            "tests": [
                "tests/test_dataset_inspection.py",
            ],
        },
        "test_results": test_summary or {"status": "not_run_yet"},
        "next_steps": [
            "Kesinleştirilmiş Aşama 2 Teknik Planı (v2.0 — reports/phase_02_preprocessing/Phase_02_Technical_Plan.md) için son uygulama onayını almak",
            "Onay sonrası K1 (min_interactions >= 5), C1 (seed_u = 42 + original_userID), K2 (warm birincil + şeffaf cold-start) ve K3 (iç subtrain/val) kurallarıyla Aşama 2 ön işleme hattını uygulamak",
            "K4 (unique_listeners_train), K5 (satır-normalize arkadaş log1p ortalaması + güvenli normalizasyon C2) ve C3 (arkadaş derecesi alt-grup analizi) kurallarını sonraki modelleme aşamalarına taşımak",
        ],
    }
    json_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "markdown": str(md_path),
        "docx": str(docx_path),
        "json": str(json_path),
    }
