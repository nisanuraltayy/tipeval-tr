# Week 1: Turkish source inventory for pressure-injury care

Question: which Turkish-language sources on pressure-injury (bası yarası / basınç yarası) prevention and care can TıpEval-TR legally index for a non-commercial caregiver RAG corpus and evaluation dataset?

Date: 2026-11-27

## Summary

- **15 sources are indexable now** under an open license that was quoted on the article page, in the PDF or on the journal's policy page:
  - CC BY-NC-ND (4.0, or version not stated in the quoted line): 8 sources
  - CC BY-NC 4.0: 6 sources
  - CC BY-SA 4.0: 1 source (Turkish Wikipedia)
- **Exit criterion (≥ 15 indexable sources): met, with no margin.** 13 of the 15 have a license quoted on the article page or in the PDF (high confidence). The other 2 rely on journal-level policy or on conflicting license links (medium confidence). Every indexable file was downloaded on 2026-11-27 and its license was re-checked against the fetched article page and PDF text (see [Verification](#verification)).
- **Main caveat:** every indexable source is non-commercial, 8 of 15 are also NoDerivatives, and almost all of them are written for nurses or researchers, not caregivers. All the plain-language caregiver material found (hospital booklets, patient-association pages, the EPUAP/NPIAP/PPPIA Turkish quick reference guide) either has no license statement or reserves all rights. That material can't be indexed without written permission.

## Indexable sources (open license)

Confidence rules: **high** means the license text is quoted on the article page or in the PDF. In several high rows, the wording is journal-wide but appears on the article page itself. **medium** means the only evidence is journal-level policy, or the page shows conflicting license links. When two checks disagreed, the stricter license is listed. "n/r" means the year or author was not recorded during the search.

| # | Proposed id | Title | Journal / publisher | Year | License | Caregiver relevance | Confidence | Sources |
|---|---|---|---|---|---|---|---|---|
| 1 | `dergipark-aemj-1419517` | Basınç Yarası Önleme Çalışmaları: Güncel Bakış (Çor, Soysal) | Ahi Evran Medical Journal | 2024 | CC BY-NC 4.0 | high: positioning, skin care, support surfaces | high (journal-wide wording on article page; re-check current policy) | [1][28] |
| 2 | `dergipark-aktd-306004` | Basınç Yaralarını Önleme Kılavuzu: Kanıta Dayalı Uygulamalar (Orhan) | Arşiv Kaynak Tarama Dergisi | 2017 | CC BY-NC-ND 4.0 | high: evidence-based prevention, repositioning, education | high (confirmed twice independently) | [2][29] |
| 3 | `dergipark-ausbid-1003094` | Türkiye'de 2003-2020 Yılları Arasında Basınç Yaralanmasına İlişkin Yapılan Hemşirelik Araştırmalarının İncelenmesi: Sistematik Derleme (Ata et al.) | Ankara Sağlık Bilimleri Dergisi | 2021 | CC BY-NC-ND 4.0 | medium: research map, some caregiver studies | high (confirmed twice independently) | [3][29] |
| 4 | `dergipark-sbuhemsirelik-1707759` | Basınç Yaralanmalarında Prediktif Hemşirelik Müdahaleleri (Karagöz, Okuroğlu) | Sağlık Bilimleri Üniversitesi Hemşirelik Dergisi | 2025 | CC BY-NC 4.0 | medium: nurse-facing; covers nutrition, devices, skin | high | [4][28] |
| 5 | `dergipark-sabared-1458243` | Basınç Yaralarına Yönelik Yapılan Bakım Paketi Çalışmaları: Kapsam İncelemesi (Çor, Soysal) | Sağlık, Bakım ve Rehabilitasyon Dergisi | 2024 | CC BY-NC-ND 4.0 | medium: care bundles, ICU-oriented implementation | high (license in PDF; not found on landing page) | [5][6][29] |
| 6 | `dergipark-yobusbf-1110905` | Basınç Yaralarında Kanıtlarla Güncel Tedavi Yöntemleri (Topan, Ceyhan) | YOBÜ Sağlık Bilimleri Fakültesi Dergisi | 2022 | CC BY-NC 4.0 | high: includes caregiver education, repositioning | medium (journal policy page only) | [7][8][9] |
| 7 | `dergipark-ybhd-754422` | Yoğun Bakım Hastalarında Bası Ülseri, Önleme ve Hemşirelik Bakımı | Yoğun Bakım Hemşireliği Dergisi | 2020 | CC BY-NC 4.0 | low: ICU nursing-care focus | high (journal-wide wording on article page) | [10][11] |
| 8 | `dergipark-ybhd-278797` | Yoğun Bakım Ünitelerindeki Yaşlı Hastalarda Bası Yarası Prevalansı ve Etkileyen Faktörler | Yoğun Bakım Hemşireliği Dergisi | 2015 | CC BY-NC 4.0 | low: ICU prevalence, older patients | high (CC BY-NC 4.0 link on the article page; no statement in the PDF) | [12][13][10] |
| 9 | `dergipark-tjfmpc-1489253` | Basınç Yarası Olan Evde Sağlık Hastalarının Bakım Verenlerinin Bakım Yükü ve Basınç Yarası Hakkındaki Farkındalıklarının Değerlendirilmesi | Turkish Journal of Family Medicine and Primary Care | 2024 | CC BY-NC-ND 4.0 | high: home caregivers' awareness and burden | high | [14][15] |
| 10 | `dergipark-sabared-1398684` | Evde Bakımda Kronik Yara Bakımı Verenlerin Özellikleri ve Kronik Yara Bakımında Kullandığı Yöntemlerin Belirlenmesi | Sağlık, Bakım ve Rehabilitasyon Dergisi | 2023 | CC BY-NC-ND (version not stated in the quoted line) | high: home caregivers' wound-care practices | high | [16][17] |
| 11 | `dergipark-balikesirsbd-507883` | Kronik Hastalıklarda Yara Bakımı | Balıkesir Sağlık Bilimleri Dergisi | 2019 | CC BY-NC 4.0 | medium: chronic wounds, staging, dressings | high | [18] |
| 12 | `turkiyeklinikleri-nurses-2021-81718` | Yoğun Bakım Hemşirelerinin Basınç Yaralarının Önlenmesine Yönelik Bilgi ve Tutumları (Yıldızer, Özer) | Türkiye Klinikleri Hemşirelik Bilimleri Dergisi (İZÜ open-access repository copy) | 2021 | CC BY-NC-ND 4.0 | low: ICU nurses' knowledge survey | high (PDF page 1 links creativecommons.org/licenses/by-nc-nd/4.0) | [20][21] |
| 13 | `dergipark-deuhfed-909285` | Ameliyathane Kaynaklı Basınç Yaraları Önlenebilir mi? (Aydın, Savci, Karacabay) | Dokuz Eylül Üniversitesi Hemşirelik Fakültesi Elektronik Dergisi | 2021 | CC BY-NC-ND 4.0 | low: operating-room injuries, not home care | high (the PDF mentions "Creative Commons Attribution 4…"; the stricter article-page license is used) | [22][23] |
| 14 | `dergipark-kjhs-1013181` | Bir Eğitim ve Araştırma Hastanesindeki Basınç Yarası Prevalansı ve Risk Faktörlerinin Belirlenmesi: Nokta Prevalans Çalışması (Ateşgöz et al.) | Karya Journal of Health Science | 2022 | CC BY-NC-ND 4.0 (stricter of two conflicting links) | low: hospital point-prevalence study | medium (page shows conflicting BY-NC and BY-NC-ND links) | [24][25] |
| 15 | `trwiki-yatak-yarasi` | Yatak yarası | Türkçe Vikipedi (Wikipedia contributors) | n/a (living article) | CC BY-SA 4.0 | medium: plain definitions, sites, terminology | high (site rights info: Creative Commons Attribution-Share Alike 4.0) | [26][27] |

Notes on merged and disputed rows:

- **Row 5:** the license line "Bu makale CC BY-NC-ND lisansı altında açık erişimli bir makaledir" was found in the PDF [6]. A separate check of the landing page [5] found no license statement. The row is listed as CC BY-NC-ND 4.0 with high confidence because the text is in the PDF.
- **Row 8:** the journal states "Bu derginin içeriği Creative Commons Atıf-GayriTicari 4.0 Uluslararası Lisansı kapsamında lisanslanmıştır" [10], and the fetched article page links the CC BY-NC 4.0 license. The PDF [13] has no statement.
- **Row 14:** the page quotes the NC-ND wording but links to both CC BY-NC and CC BY-NC-ND [24]. The stricter one, NC-ND, is used.
- **Rows 2 and 3:** found and license-checked twice, independently, with the same result [2][3].
- **Row 15:** the visible article is short (about 150 words) [26]. It may yield only one or two chunks.
- **Removed from the indexable list:** Öğür et al. 2019, "Evde Sağlık Hizmetinde Yatağa Bağımlı Hastalara ve Bakım Verenlere Verilen Eğitimin Etkisi" (TJFMPC) [19]. The journal's current pages state CC BY-NC-ND 4.0 [14], but the 2019 PDF carries no license statement, and nothing shows that the current policy covers the 2019 issue. Under the PRD rule, a source with unclear permission is excluded. It is listed under (a) below.

## Not indexable yet

### (a) Open access, but no license found

Journal articles that are freely accessible but have no CC statement on the article page or PDF:

| Item | Where | Why not yet | Sources |
|---|---|---|---|
| Evde Sağlık Hizmetinde Yatağa Bağımlı Hastalara ve Bakım Verenlere Verilen Eğitimin Etkisi (Öğür et al., 2019) | Turkish Journal of Family Medicine and Primary Care | current journal policy is CC BY-NC-ND 4.0, but the 2019 PDF has no statement; ask the journal; **high caregiver relevance** | [19][14] |
| Basınç Ülseri Önlenmesinde Hemşirenin Rolü (Yankın, Yıldırım, 2024) | Gazi Sağlık Bilimleri Dergisi | no CC code on article or journal page | [30][31] |
| Palyatif Bakım ve Bası Yarası (Çakır, Enginyurt, 2016) | Klinik Tıp Aile Hekimliği | no CC code on article or journal page; high value for palliative home care | [32] |
| Yenidoğanlarda Noninvaziv Ventilasyona Bağlı Nazal Basınç Yaralanması ve Hemşirelik Bakımı (Ergün, Aktaş, 2023) | TUSBAD | no CC code on article or journal page; neonatal, low caregiver relevance | [33][34] |
| Yoğun Bakım Hastalarında Basınç Yaraları: Risk Faktörleri ve Önlemler (Tanrıkulu, Dikmen, 2017) | Journal of Human Rhythm | no license on article page | [35] |
| Cerrahi Kliniklerde Çalışan Hemşirelerin Basınç Yaralanmalarını Önlemeye Yönelik Bilgi Düzeylerinin Belirlenmesi (Başayar, Yazıcı, 2022) | Hacettepe Üniv. Hemşirelik Fakültesi Dergisi | no license on article page | [36] |
| Cerrahi Birimlerde Çalışan Hemşirelerin Bası Yarasını Önlemeye Yönelik Tutumları (Aydemir, Esenkaya, 2023) | ERÜ Sağlık Bilimleri Fakültesi Dergisi | no license on article page | [37] |
| Hemşirelerin Bası Yarasını Önleme ve Yönetme Bilgisi (Çelik et al., 2017) | Bakırköy Tıp Dergisi, Bartın Univ. repository copy | no license in repository PDF | [38] |
| Evde Bakım Hastalarında Bası Yaraları ve Hastaların Demografik Özellikleri | Konuralp Tıp Dergisi (TR Dizin record) | no license on article page or index record; high home-care relevance | [39][40] |
| Article in Sağlıkta Performans ve Kalite Dergisi (title not recorded) | DergiPark | no license found | [41] |
| Neonatal article, J Contemp Med (title not recorded) | DergiPark | no license found | [42] |
| Article in Toros Üniv. Gıda ve Beslenme journal (title not recorded) | DergiPark | no license found; possible nutrition source | [43] |
| Article in Bingöl Üniv. Sağlık Dergisi (title not recorded) | DergiPark | no license found | [44] |
| Bası Yaralarında Güncel Tedavi Yaklaşımları | Sakarya Medical Journal | no license found | [45] |
| Bası Yarası Olan Hastaların Yönetimi | Arşiv Kaynak Tarama Dergisi (older issue) | journal is CC BY-NC-ND today, but this older article needs its own check | [46] |
| Bası Yarası Değerlendirilmesinde Sık Kullanılan Ölçekler (Fırat et al.) | JAREN | no license in PDF | [47] |

Freely downloadable institutional documents with no license statement. These are plain-language or protocol material, so they are also permission candidates:

| Item | Publisher | Notes | Sources |
|---|---|---|---|
| Bası yarası (Dekübit Ülseri), 2 pp. | Uludağ Üniv. Tıp Fakültesi, Plastik Rekonstrüktif ve Estetik Cerrahi AD | causes, skin checks, nutrition, positioning | [48] |
| Bası Yarası Bakım Talimatı, 5 pp. | Kahramanmaraş Sütçü İmam Üniversitesi | includes caregiver discharge education | [49] |
| Bası Yarası Önleme ve Bakım Talimatı, 3 pp. | Özel Çevre Hastanesi | includes family-education step | [50] |
| Bası Yarasının Tedavisinde Yöntemler (Ertuğrul) | KLİMİK | treatment and infection; clinician-facing | [51] |
| Bası Yaraları (Saka), nutrition support | Güncel Tıp Derneği | nutrition | [52] |
| Pozisyon Verme ve Kaldırma (MEGEP module) | T.C. Millî Eğitim Bakanlığı | fetch blocked by an anti-bot page; license and content unconfirmed | [53] |
| ICU family-information page | Kırıkhan Devlet Hastanesi (Ministry of Health) | pressure-injury content on the page not confirmed | [54] |

### (b) All rights reserved: candidates for written permission

| Item | Rights notice found | Ask | Priority | Sources |
|---|---|---|---|---|
| **Yatak (bası) Yarası Bilgilendirme Kitapçığı** | footer "© 2022 - Akdeniz Üniversitesi Bilgi İşlem Dairesi Başkanlığı" on the landing page; no license on the booklet itself | Akdeniz Üniversitesi Hastanesi (publisher of the patient-information booklet series) | **Highest**: the only caregiver-facing booklet found | [55][56] |
| **Basınç Ülserlerinin/Yaralarının Önlenmesi ve Tedavisi: Hızlı Başvuru Kılavuzu (Turkish version, 2019)** | no open license or reuse permission found on the PDF | EPUAP / NPIAP / PPPIA, publishers of the international guideline (PDF hosted at epuap.org) | **Highest**: covers prevention, repositioning, skin care, nutrition, support surfaces, staging and basic treatment in one Turkish document | [57] |
| Bası Yarası (web page) | "© All Rights Reserved." | Yara Bakımı ve Doku Onarımı Derneği | high: plain-language prevention and warning signs | [58] |
| Bası Yarası (web page) | "© 2023 Tüm Hakları Saklıdır" | Türkiye Omurilik Felçlileri Derneği (TOFD) | high: caregiver education, spinal-cord-injury users | [59] |
| Basınç Yaralarının Önlenmesi (web page) | "Copyright © 2026 T.C. Sağlık Bakanlığı Tüm hakları saklıdır" | T.C. Sağlık Bakanlığı, Sağlıkta Kalite, Akreditasyon ve Çalışan Hakları Daire Başkanlığı | medium: institutional, not caregiver-facing | [60] |

The institutional PDFs in (a) [48]–[52] have no statement at all, so they also need permission from their publishers before they can be indexed.

### (c) WHO items published before 2017

| Item | Status | Sources |
|---|---|---|
| Tekerlekli Sandalye – Referans El Kitabı (Turkish) | No license on the Turkish PDF or landing page. WHO applies CC BY-NC-SA 3.0 IGO only to publications since 12 November 2016, and "WHO publications published prior to 2017 will not be reissued under the CC BY-NC-SA 3.0 IGO licence." | [61][62][64] |
| Tekerlekli Sandalye – Eğitici El Kitabı (Turkish) | Same as above. Relevant to wheelchair positioning and pressure-injury stages. | [61][63][64] |

These manuals are the only Turkish material found on sitting and wheelchair pressure injury. Indexing them needs WHO permission.

## Licensing implications

Only points supported by a cited source are listed as conclusions. Interpretations without a source are listed separately at the end of this section as UNVERIFIED and are not used in the conclusions.

1. **FSEK Art. 31 covers legislation and court decisions, not ministry brochures or web pages.** Art. 31 frees reproduction and use of officially published "kanun, Cumhurbaşkanlığı kararnamesi, yönetmelik, tebliğ, genelge ve kazai kararlar" [65]. Legal commentary states: "mevzuat veya içtihat sayılamayan diğer resmî çalışma ve dokümanlar istisna kapsamında değildir" [66]. The Ministry of Health quality-department page on pressure-injury prevention also says "Tüm hakları saklıdır" [60]. So no Ministry page or brochure can be indexed on the basis of Art. 31.
2. **The Ministry's open-data license does not cover these documents.** The "1.0 sürümlü Atıf Lisansı" is based on CC BY 4.0 and lets licensed data be copied and published [67]. It is defined for the Ministry's open datasets. No source applies it to brochures or web pages, and the one relevant Ministry page reserves all rights [60].
3. **CC BY-NC (6 sources) and CC BY-NC-ND (8 sources): the project's use of these sources must stay non-commercial.** Both licenses say: "You may not use the material for commercial purposes" [28][29]. This covers 14 of the 15 indexable sources. The project, its indexed corpus and the published dataset must stay non-commercial. Any commercial use would require dropping these sources or getting separate permission.
4. **CC BY-NC-ND (8 sources): modified versions may not be distributed.** "If you remix, transform, or build upon the material, you may not distribute the modified material" [29]. The project policy for these sources:
   - keep raw texts out of the repository (already the case: `data/raw` is gitignored);
   - do not publish chunk text in the Hugging Face dataset;
   - publish only chunk ids and the author-written gold answers;
   - let users rebuild the corpus locally with a download script that points to the original URLs.

   This policy avoids distributing any processed form of NC-ND text. The policy is chosen to avoid the question; it is not a legal conclusion. The same policy is applied to the CC BY-NC and CC BY-SA sources so the dataset has one format.
5. **CC BY-SA 4.0 (Turkish Wikipedia, 1 source):** the text is under "Creative Commons Atıf-AynıLisanslaPaylaş 4.0" [26][27]. If adapted text is published, it must use the same license [27]. With the policy in point 4 (no chunk text published), nothing adapted is distributed.
6. **Attribution is required for every source.** Both CC deeds require "appropriate credit", a link to the license, and an indication of changes [28][29]. The Hugging Face data card will list, for each source id: title, authors, journal or publisher, year, source URL, license code with link, and a note that the dataset contains no source text and that chunking is done locally.

UNVERIFIED legal points (not used in the conclusions above):

- Whether chunking and embedding an NC-ND text for a local index counts as "transforming" the material. The deed only restricts *distributing* modified material [29], so local use looks fine, but no source confirms this.
- Whether author-written gold answers that paraphrase NC-ND sources count as derivative works.
- Whether the MIT license for code is affected in any way. The code contains no source text, so no conflict is expected, but no source confirms this.
- Which license the Hugging Face dataset itself should carry (for example CC BY-NC 4.0). This is a project decision, not something required by a cited source.

## Coverage gaps

- **Nurse-facing material dominates.** About half of the indexable corpus is nurse-facing reviews (rows 1–7, 11) and the rest is mostly hospital, ICU and operating-room studies or nurse-knowledge surveys (rows 8, 13–15) [1]–[4], [7], [10], [12], [20], [22], [24]. These are written for clinicians and use clinical vocabulary.
- **Few caregiver-centred sources.** Only four sources focus on caregivers or home care: rows 9, 10 and 12, plus caregiver-education content in row 6 [14], [16], [19], [7]. Most of these are studies *about* caregivers rather than instructions *for* caregivers.
- **No licensed plain-language material.** The only open plain-language source is a short Wikipedia article [26]. Every plain-language caregiver text found is unlicensed or all rights reserved [48]–[50], [55]–[59].

Topics with little or no indexable material:

- repositioning schedules and techniques at home with ordinary furniture (the MEB positioning module [53] and the TOFD page [59] are not indexable);
- choosing and using support surfaces such as air mattresses and cushions at home;
- incontinence and moisture-associated skin care at home;
- plain-language nutrition and hydration for pressure-injury prevention (only [52], unlicensed, and a possible nutrition article [43], unlicensed);
- sitting and wheelchair users (only the WHO pre-2017 manuals [62][63]);
- palliative and end-of-life skin care ([32], unlicensed);
- recognizing early warning signs and knowing when to call a doctor or nurse, written for laypeople;
- caregiver burden and self-care (only [14]).

Next searches:

1. Send the two highest-priority permission requests: the Akdeniz booklet [55][56] and the EPUAP/NPIAP/PPPIA Turkish guide [57].
2. Look for post-2016 WHO material in Turkish, which falls under CC BY-NC-SA 3.0 IGO [64].
3. Look for more home-care and family-medicine journals on DergiPark with an article-level CC statement.
4. Check whether Turkish university open repositories have caregiver-education theses with a repository-level license.
5. Re-check the journal-level policies for the "no license found" articles in (a).

## Unverified / needs checking

- **Medium-confidence rows (6, 14)** decide whether the 15-source criterion holds:
  - Row 6: confirm an article-level license statement or PDF footer; the journal policy page [9] is explicit about published articles, and the PDF has no statement [7].
  - Row 14: conflicting BY-NC and BY-NC-ND links on the page [24]; the stricter NC-ND is assumed.
- **Row 1:** the license quote is journal-wide wording. Confirm it against the journal's current policy before ingestion [1].
- **Row 5:** the landing page [5] shows no license; the PDF [6] does. Keep the PDF as evidence of the license.
- **Row 10:** the license version number is not stated in the quoted line [16].
- **Missing metadata:** authors for rows 7, 8, 10 and 11 are not recorded.
- **Old AKTD article [46]:** needs its own license check; the journal's current NC-ND policy may not apply to old issues.
- **Akdeniz booklet [55][56]:** the © footer belongs to the hospital website; the booklet's own terms and length are unknown.
- **EPUAP Turkish guide [57]:** length and any reuse terms are unconfirmed.
- **MEB module [53]:** the fetch was blocked, so content and terms are unconfirmed.
- **Kırıkhan Devlet Hastanesi page [54]:** pressure-injury content is unconfirmed.
- **Untitled DergiPark candidates [41]–[44]:** titles were not recorded.
- All UNVERIFIED legal points listed under [Licensing implications](#licensing-implications).

## Verification

On 2026-11-27 every indexable source was downloaded into `data/raw/` (gitignored, never published), and its license was checked again against the fetched files:

- DergiPark article pages: the `creativecommons.org/licenses/...` link was extracted from the page HTML. Rows 1, 2, 3, 4, 7, 8 and 13 link the license given in the table. Row 14 links both BY-NC and BY-NC-ND.
- PDF text: rows 1 and 4 (CC BY-NC wording), row 5 ("CC BY-NC-ND lisansı"), row 9 ("CC BY-NC-ND") and row 12 ("open access article under the CC BY-NC-ND license", linking by-nc-nd/4.0) state their license in the PDF.
- Turkish Wikipedia: the site API reports "Creative Commons Attribution-Share Alike 4.0" as the rights statement.
- Öğür et al. 2019 [19]: the PDF text has no license statement, which is why it was moved out of the indexable list.
- Publication years for rows 7, 8, 10 and 11 come from the article pages' `citation_publication_date` metadata.

## Sources

1. https://dergipark.org.tr/en/pub/aemj/article/1419517 — Çor & Soysal 2024 review; "This journal is licensed under the Creative Commons Atıf-GayriTicari 4.0 Uluslararası Lisansı."
2. https://dergipark.org.tr/tr/pub/aktd/article/306004 — Orhan 2017 prevention guideline review; "Bu eser Creative Commons Atıf-Gayriticari-Türetilemez 4.0 Uluslararası Lisansı ile lisanslanmıştır."
3. https://dergipark.org.tr/tr/pub/ausbid/article/1003094 — Ata et al. 2021 systematic review; "Dergimizde yayınlanan çalışmalar CC BY-NC-ND 4.0 lisansı altında açık erişim olarak yayımlanmaktadır."
4. https://dergipark.org.tr/tr/pub/sbuhemsirelik/article/1707759 — Karagöz & Okuroğlu 2025 review; CC BY-NC 4.0 statement for journal content.
5. https://dergipark.org.tr/tr/pub/sabared/article/1458243 — Çor & Soysal 2024 scoping review landing page (no license statement found here).
6. https://dergipark.org.tr/tr/download/article-file/3818873 — PDF of [5]; "Bu makale CC BY-NC-ND lisansı altında açık erişimli bir makaledir."
7. https://dergipark.org.tr/tr/pub/yobusbf/article/1110905 — Topan & Ceyhan 2022 review; covers caregiver education, repositioning, nutrition.
8. https://dergipark.org.tr/tr/pub/yobusbf/page/13968 — YOBÜ journal policy: articles licensed under CC BY-NC 4.0.
9. https://dergipark.org.tr/en/download/article-file/2404936 — PDF of [7].
10. https://dergipark.org.tr/tr/pub/ybhd/article/754422 — Yoğun Bakım Hemşireliği Dergisi article page; "Bu derginin içeriği Creative Commons Atıf-GayriTicari 4.0 Uluslararası Lisansı kapsamında lisanslanmıştır."
11. https://dergipark.org.tr/tr/download/article-file/1156666 — PDF of [10], 11 pp.
12. https://dergipark.org.tr/tr/pub/ybhd/article/278797 — YBHD prevalence study in older ICU patients.
13. https://dergipark.org.tr/tr/download/article-file/260163 — PDF of [12]; no license statement found in the fetched PDF.
14. https://dergipark.org.tr/en/pub/tjfmpc/article/1489253 — caregiver burden and awareness study; "© 2024 by Academy of Family Medicine Association is licensed under CC BY-NC-ND 4.0"; also the journal-level evidence for [19].
15. http://dergipark.org.tr/tr/download/article-file/3952853 — PDF of [14], 9 pp.
16. https://dergipark.org.tr/tr/pub/sabared/article/1398684 — home chronic-wound caregiver study; "Bu makale CC BY-NC-ND lisansı altında açık erişimli bir makaledir."
17. http://dergipark.org.tr/tr/download/article-file/3571457 — PDF of [16], 9 pp.
18. https://dergipark.org.tr/en/pub/balikesirsbd/article/507883 — "Kronik Hastalıklarda Yara Bakımı"; "This work is licensed under a Creative Commons Attribution-NonCommercial 4.0 International License."
19. https://dergipark.org.tr/tr/download/article-file/789224 — Öğür et al. 2019 caregiver-education trial (TJFMPC; journal pages state CC BY-NC-ND 4.0).
20. https://openaccess.izu.edu.tr/server/api/core/bitstreams/8953c709-1c5f-4882-b20f-ebe5465b2077/content — Yıldızer & Özer 2021 PDF; "This is an open access article under the CC BY-NC-ND license."
21. https://doi.org/10.5336/nurses.2021-81718 — DOI landing for [20].
22. https://dergipark.org.tr/tr/pub/deuhfed/article/909285 — Aydın et al. 2021; journal licensed under CC BY-NC-ND 4.0 International.
23. https://dergipark.org.tr/en/download/article-file/1683088 — PDF of [22].
24. https://dergipark.org.tr/tr/pub/kjhs/article/1013181 — Ateşgöz et al. 2022; NC-ND wording quoted, but page links to both BY-NC and BY-NC-ND.
25. https://doi.org/10.52831/kjhs.1013181 — DOI for [24].
26. https://tr.wikipedia.org/wiki/Yatak_yaras%C4%B1 — Turkish Wikipedia article "Yatak yarası"; about 150 words visible.
27. https://tr.wikipedia.org/wiki/Vikipedi:Creative_Commons_At%C4%B1f-Ayn%C4%B1LisanslaPayla%C5%9F_4.0_Yerelle%C5%9Ftirilmemi%C5%9F_lisans_metni — CC BY-SA 4.0 license text used by Turkish Wikipedia.
28. https://creativecommons.org/licenses/by-nc/4.0/ — CC BY-NC 4.0 deed: share and adapt; attribution; "You may not use the material for commercial purposes."
29. https://creativecommons.org/licenses/by-nc-nd/4.0/ — CC BY-NC-ND 4.0 deed: share only; attribution; non-commercial; "you may not distribute the modified material."
30. https://dergipark.org.tr/tr/pub/gsbdergi/article/1315223 — Yankın & Yıldırım 2024; no license on article page.
31. https://dergipark.org.tr/tr/pub/gsbdergi — Gazi Sağlık Bilimleri Dergisi journal page; no CC code found.
32. https://dergipark.org.tr/tr/pub/ktah/article/487567 — Çakır & Enginyurt 2016, palliative care; no CC code found.
33. https://dergipark.org.tr/tr/pub/tusbad/article/1263022 — Ergün & Aktaş 2023, neonatal device-related injury; no license on article page.
34. https://dergipark.org.tr/tr/pub/tusbad — TUSBAD journal page; no CC code found.
35. https://dergipark.org.tr/tr/pub/johr/article/373544 — Tanrıkulu & Dikmen 2017; no license on article page.
36. https://dergipark.org.tr/tr/pub/hunhemsire/article/1167340 — Başayar & Yazıcı 2022; no license on article page.
37. https://dergipark.org.tr/tr/pub/erusaglik/article/1196645 — Aydemir & Esenkaya 2023; no license on article page.
38. https://acikerisim.bartin.edu.tr/server/api/core/bitstreams/a6750f2d-bf39-43dd-94fb-4da89690bac8/content — Çelik et al. 2017 repository PDF; no license statement.
39. https://dergipark.org.tr/en/pub/ktd/article/286610 — Konuralp Tıp Dergisi home-care pressure-injury article; no license found.
40. https://search.trdizin.gov.tr/tr/yayin/detay/267514/evde-bakim-hastalarinda-basi-yaralari-ve-hastalarin-demografik-ozellikleri — TR Dizin record for [39]; no reuse terms.
41. https://dergipark.org.tr/tr/pub/spkd/article/527848 — Sağlıkta Performans ve Kalite Dergisi candidate; no license found.
42. http://dergipark.org.tr/tr/download/article-file/270661 — J Contemp Med neonatal candidate; no license found.
43. https://dergipark.org.tr/tr/pub/jfng/article/1202144 — Toros Üniv. food and nutrition journal candidate; no license found.
44. https://dergipark.org.tr/tr/pub/bingolsaglik/article/1390906 — Bingöl Üniv. Sağlık Dergisi candidate; no license found.
45. https://dergipark.org.tr/tr/download/article-file/117178 — Sakarya Medical Journal "Bası Yaralarında Güncel Tedavi Yaklaşımları"; no license found.
46. https://dergipark.org.tr/tr/download/article-file/25265 — AKTD "Bası Yarası Olan Hastaların Yönetimi"; old article, journal now CC BY-NC-ND, needs its own check.
47. https://pdf.journalagent.com/jaren/pdfs/JAREN_3_1_49_54.pdf — JAREN risk and staging scales article; no license in PDF.
48. https://sakur.uludag.edu.tr/dosya/FR-HYE-04-310-01.pdf — Uludağ Univ. 2-page patient sheet; no license statement.
49. https://www.ksu.edu.tr/depo/belgeler/HB.TL.004%20BASI%20YARASI%20BAKIM%20TAL%C4%B0MATI_1711101038521863.pdf — KSÜ care instruction, 5 pp., includes caregiver discharge education; no license.
50. https://cevrehastanesi.com.tr/upload/dosya/ybhtl02-basi-yarasi-onleme-ve-bakim-talimati-rev02pdf_20220216162252.pdf — Özel Çevre Hastanesi instruction, 3 pp.; no license.
51. https://www.klimik.org.tr/wp-content/uploads/2017/10/Bas%C4%B1-Yaras%C4%B1n%C4%B1n-Tedavisinde-Y%C3%B6ntemler-M.-B%C3%BClent-Ertu%C4%9Frul.pdf — KLİMİK treatment methods; no license.
52. https://gunceltipdernegi.org/pdf/bulent_saka.pdf — Güncel Tıp Derneği, nutrition support; no license.
53. http://megep.meb.gov.tr/mte_program_modul/moduller_pdf/Pozisyon%20Verme%20Ve%20Kaldirma.pdf — MEB positioning module; fetch blocked, license unconfirmed.
54. https://kirikhandh.saglik.gov.tr/TR-777879/yogun-bakim-hasta-yakinlarinin-bilgilendirme-kurallari.html — Ministry of Health hospital page for ICU families; no reuse statement; pressure-injury content unconfirmed.
55. https://hastane.akdeniz.edu.tr/tr/hasta_bilgilendirme_kitapciklari-12805 — Akdeniz Univ. Hospital booklet listing; footer "© 2022 - Akdeniz Üniversitesi Bilgi İşlem Dairesi Başkanlığı".
56. https://webis.akdeniz.edu.tr/uploads/1162/content/Bilgilendirme%20Kitap%C3%A7%C4%B1klar%C4%B1/c407c7c3-43f7-4270-a73a-f76507d78ec6%20(2).pdf — "Yatak (bası) Yarası Bilgilendirme Kitapçığı" PDF.
57. https://www.epuap.org/wp-content/uploads/2021/01/qrg-2019-turkish.pdf — EPUAP/NPIAP/PPPIA 2019 quick reference guide, Turkish; no open license found.
58. https://yarabakimidernegi.org.tr/basi-yarasi/ — Yara Bakımı ve Doku Onarımı Derneği page; "© All Rights Reserved."
59. https://tofd.org.tr/basi-yarasi/ — TOFD page; "© 2023 Tüm Hakları Saklıdır"; "Bası yaralarının önlenmesinde ilk aşama eğitimdir".
60. https://shgmkalitedb.saglik.gov.tr/TR-105710/basinc-yaralarinin-onlenmesi.html — Ministry of Health quality department page; "Copyright © 2026 T.C. Sağlık Bakanlığı Tüm hakları saklıdır".
61. https://iris.who.int/handle/10665/78236 — WHO IRIS landing for the Turkish wheelchair manuals.
62. https://iris.who.int/bitstream/10665/78236/40/9789241503471_reference_manual_tur.pdf — WHO "Tekerlekli Sandalye – Referans El Kitabı" (Turkish).
63. https://iris.who.int/bitstream/10665/78236/38/9789241503471_trainers_manual_tur.pdf — WHO "Tekerlekli Sandalye – Eğitici El Kitabı" (Turkish).
64. https://www.who.int/about/policies/publishing/open-access — WHO policy: CC BY-NC-SA 3.0 IGO since 12 November 2016; "WHO publications published prior to 2017 will not be reissued under the CC BY-NC-SA 3.0 IGO licence."
65. https://mevzuat.gov.tr/mevzuatmetin/1.3.5846.pdf — FSEK (Law No. 5846), Art. 31: free use of officially published legislation and court decisions.
66. https://avukatmurataydar.com/mevzuat/fikir-ve-sanat-eserleri-kanunu/madde-31/ — commentary on FSEK Art. 31: other official works and documents that are not legislation or case law fall outside the exception.
67. https://acikveri.saglik.gov.tr/app/doc/KullanimKosullari.pdf — Ministry of Health open-data terms: "1.0 sürümlü Atıf Lisansı", based on CC BY 4.0, for open datasets.
