# Coverage and limitations note

**Date:** 8 October 2026. Companion to the deck, `Research_Decision_Memo.md` and `Evidence_Ledger.xlsx`.

## 1. What was reviewed

A recursive scan of `Student Prediction/` found **47 files**. 42 are content files and 5 are OS metadata (four `desktop.ini` files and `Main/.DS_Store`); the metadata files contain nothing relevant and were ignored. Every content file was opened, and its text, tables, speaker notes and reference lists were extracted and read. The per-file list is in `Evidence_Ledger.xlsx`, sheet *Folder inventory*.

| Group | Files | Status |
|---|---|---|
| SLR draft `(Our Research) Machine_Learning_Tool_for_Students_Performance (5)-Initial-sample (1).pdf` | 1 (35 pp.) | Read in full, including the 40 study summaries and the 33-item reference list |
| `Student Performance Prediction 40 Studies Compared.pptx` | 1 (53 slides) | All slide text, tables and speaker notes read |
| `Student_Performance_Prediction_SLR.pptx` | 1 (13 slides) | All slide text read, plus the native chart data (papers per year). It has no speaker notes |
| `Main/mainPaperList/` paper PDFs | 32 (paper-1 to paper-32; paper-3 is named `paper3.pdf`; 16 and 17 carry a `(2)` suffix) | Text layers extracted for all 32. Key sections (data, method, results, conclusions) read; targeted claims located to the page |
| `Main/tasks/model-comparison.docx` | 1 | All tables read (per-paper table plus model, dataset and performance tables) |
| `Main/tasks/model-comparison-task1.pdf` | 1 (17 pp.) | Read. It is a PDF export of the .docx above |
| `Main/tasks/Reference-Comparision.pdf` | 1 (5 pp.) | Read in full |
| `Main/tasks/SLR-review-Table-task-4.docx` | 1 | Read in full |
| `Main/tasks/Student_Performance_Goals_Analysis-goal.xlsx` | 1 (3 sheets) | All cells read |
| `Main/tasks/Unified goals and factors analysis.docx` | 1 | Read in full |
| `papers (1).csv` | 1 (200 records) | All rows read; 20 rows carry paper numbers |

Note: the task brief said "approximately 31 papers"; the folder actually holds 32 paper PDFs. paper-1 (Mishra et al. 2014) is cited as [1] in the draft but is not one of its 40 studies; papers 2-32 cover 31 of the 40.

## 2. Files or parts that could not be fully examined

| File | What was not fully examined | Effect |
|---|---|---|
| paper-1, -2, -4, -8, -9, -10, -11, -12, -14, -18, -19, -22, -24, -25, -26, -29, -30 (`Main/mainPaperList/`) | `pdftotext` reported damaged compressed streams ("Bad block header in flate stream"), mostly in embedded images. The text layers extracted completely, but **figures and charts were not analysed**. | Results shown only as charts were not read (paper-7 and paper-29 report their main comparisons mostly as figures). Numbers cited in the deck come from text or tables. |
| All paper PDFs | Embedded figures and images were not analysed (no OCR or image reading). | Same as above. |
| `paper-27.pdf` | Page 1 title block has an overlapping text layer (duplicated characters). Body text is fine. | None for cited content. |
| `paper-28.pdf`, `paper-31.pdf` | The layout extraction of the first page contains mostly whitespace; body text extracted. | None for cited content. |
| `Main/tasks/model-comparison-task1.pdf` | The final "Models Performance Comparison" table extracts in scrambled cell order. | The .docx original was used instead; the content is the same. |
| SLR draft, p.28 | The summary of draft study 34 is garbled in the PDF itself (words run together, for example "per f ormingclassi f ier"). | That summary was cross-checked against paper-32.pdf. |
| `Student_Performance_Goals_Analysis-goal.xlsx` | One cell contains corrupted text ("Thes+A6e…"), and the Goal 5 row repeats Goal 4's text. | Flagged; that row was not relied on. |
| PPTX pictures | Decorative icons and images in both decks were not examined. | None; they carry no data. |
| Draft studies 28, 30, 33, 35-40 | No PDF in the folder; they are described only in the draft's summaries. | Not used as primary evidence; flagged for citation checks. |

## 3. Quality issues found in the folder (details in the ledger)

- **paper-23** is retracted by IOP Publishing (retraction notice, p.2) and is excluded from all comparisons.
- **paper-20** claims an 8,000-record, 22-attribute "UCI" dataset (p.3); the UCI repository lists 649 and 395 records.
- **Draft citation numbering:** in-text numbers come from the 200-record list (e.g., [139], [197]) while the reference list has 33 entries. Bracket labels are reused (several "[21]") and studies 36-40 have empty brackets. The draft also contains an author's note on p.18 ("links are there for datasets should i include?").
- **Draft reference 15** (Kishor, Sharma, Chhabra 2021) does not match the paper-15 PDF (Sharma, Maurya, Kishor; no venue or year).
- **paper-30** reports Random Forest accuracy as both 92.5% and 98.1% (p.9).
- **paper-32** is a Research Square preprint. Its text gives 10 features in one place and 16 in another, and its schema closely mirrors xAPI-Edu-Data. Its target has three classes (Table 2), but `model-comparison.docx` records it as High/Low.
- **Goals workbook** lists correlation coefficients (r = 0.96, 0.95; paper-3) as "best accuracy". It also states "Middle East 3 papers (UAE, Iraq)", although no UAE study is among the PDFs.
- **Duplicate versions:** `model-comparison-task1.pdf` duplicates `model-comparison.docx`. The `(2)` suffix on paper-16 and paper-17 suggests re-downloads; no second copies are present.
- **Deduplication across sources:** the 40 studies in the draft and the 40-studies deck are the same set (31 have PDFs). The CSV's 20 numbered "factors" papers do not overlap with the 40 or with the SLRs' reference lists (per `Reference-Comparision.pdf`).

## 4. Online verification: method and limits

- Every dataset fact in the deck comes from an official repository page, the dataset paper, or the dataset creator's documentation. Sources were accessed on 8 Oct 2026; URLs are in Appendix B/C of the deck and in the ledger.
- Some publisher pages blocked automated access (nature.com, mdpi.com, ieeexplore, ACM, SAGE, BMJ). For these, facts were verified through **Europe PMC full text** (OULAD, KU Leuven), **Crossref and Semantic Scholar metadata and abstracts** (methods papers, SED, Oman dataset), or the **official data repository** (UCI, Zenodo, GitHub, Kaggle API).
- All 32 links resolve. Nine return HTTP 403 to automated clients after the DOI redirect; their DOIs and titles were confirmed via Crossref (ledger, *Link check*). The Baker & Hawn DOI now redirects through Elsevier's Linking Hub; the article title was confirmed.
- **Facts resting on weaker routes:**
  - OULAD's four `final_result` values come from the dataset creator's R package documentation (W3), not from the data descriptor.
  - SED's single-semester scope (Semester II 2018/19) comes from a search excerpt of the paper and has not been checked against its full text.
  - The Oman dataset's record count differs between the paper (326) and the Zenodo page (207).
  - ASSISTments and HarvardX sizes come from search excerpts and repository metadata.
- **No dataset was downloaded.** Field-level claims rely on documentation. The only exception is the SED grade file, whose header and first rows were inspected. Column names, missingness and class balance should be re-checked on download.
- AURAK facts come from AURAK's own documents: the Fall 2018 example syllabus (grading scale, 16-week schedule) and the Student Handbook 2016-17 (calendar pp.6-7, probation p.50). These may be outdated; the current catalog was not found online during this review.

## 5. Assumptions made

1. "Final GPA" means term GPA on AURAK's 4.0 scale; CGPA is derived from it.
2. Week 16 is the final-exam week (all coursework known, final exam excluded). Week 0 is before classes, using prior records only.
3. AURAK's systems can provide time-stamped LMS, attendance and gradebook records.
4. The risk event is a final grade of F or a withdrawal recorded after the checkpoint; the secondary event is term GPA below 2.0.
5. Tier thresholds will be set by advising capacity, which is not yet known.

## 6. What this review did not do

- It did not train or evaluate any model. **No performance figures for the proposed tool exist yet.** The per-checkpoint tables are a plan.
- It did not compute a sample-size requirement for AURAK data.
- It did not run a new systematic search to replace the draft's search; it verified datasets and method sources online to support the recommendation.
