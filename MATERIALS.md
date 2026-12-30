# Course submission materials (FOML)

**Team News and Football Forecasts: An LLM-Based Absence Impact Score for the Premier League**
Shreyas Talla (ES24BTECH11037), Dept. of Engineering Science, IIT Hyderabad

Shared materials folder (Google Drive, view only): https://drive.google.com/drive/folders/1SKv_e2DTKktad2__l_Aiuy2jFiM4Y5QB

| Material | Where |
|---|---|
| Final report | `FOML_Project_Report.pdf` (IEEE format, 7 pages); LaTeX source in `report_ieee/` |
| Code | this repository: `src/` (pipeline), `api/` and `web/` (app), `tests/` (117 tests), one-click `.bat` scripts |
| Dataset | `data/` here, and the shared `dataset/` folder, which also holds the FPL player data |
| Results | `results/` (every table in the report as CSV) and `assets/` (figures); also in the shared `results/` folder |
| Literature | the shared `literature/` folder (PDFs); list with links in `LITERATURE.md` |

## Which file holds which result

| In the report | Result files |
|---|---|
| Table II, walk-forward baselines | `results/walk_forward_summary.csv`, `walk_forward_by_season.csv` |
| Table III, absence extraction | `results/extraction_eval.csv`, `extraction_robustness.csv` |
| Test 2 and Fig. 2, the market's reaction | `results/news_market_signal.csv`, `news_odds_move.csv` |
| Table IV, Test 1 | `results/news_eval_summary.csv` (also `news_eval_folds.csv`, `news_eval_by_gap.csv`, `news_coefficients.csv`, `ablation_table.csv`) |
| Table V, the published approach | `results/published_benchmarks.csv`, `published_news_shift.csv` |
| Table VI and betting results | `results/news_clv.csv`, `betting_backtest.csv` |
| Table VII, course models | `results/classical_models.csv`, `boosting_models.csv`, `cnn_autoencoder.csv`, `lstm_stacking.csv` |
| Fig. 3, explanations and calibration | `results/shap_example.csv`, `shap_groups.csv`, `shap_values.csv`, `calibration_final.csv` |
| Leakage test | `results/leakage_check.csv` |

## The dataset

| Files | What they are |
|---|---|
| `data/raw/E0_2020.csv` … `E0_2025.csv` | results, shots and average pre-match and closing odds per match (football-data.co.uk) |
| `data/raw/fpl/` (shared folder only) | minutes, goals and assists per player per match (Fantasy Premier League data, re-downloadable) |
| `data/processed/clean_matches.csv` | cleaned results and match statistics (shots, corners, cards) |
| `data/processed/match_table.csv` | one row per match with the result and the statistics features |
| `data/processed/features_tactical.csv` | inputs of the course models on the fixed split (form and tactical profiles) |
| `data/processed/team_news_blocks_meta.csv` | one row per team and match: article, publication times, timing rule and the rule-based absence lists |
| `data/processed/team_news_llm.csv`, `team_news_llm_v1.csv`, `team_news_llm.jsonl` | absence lists from the LLM (prompt v2 and v1) |
| `data/processed/team_news_features.csv` | the Absence Impact Score and absence counts per team and match (rule-based and LLM) |
| `data/labels/team_news_label_sheet.csv` | the 60 labelled blocks used to score extraction |
| `data/labels/author_check_sheet.csv` | 20 of those blocks for a check by hand |
| `data/guardian_articles.csv` | the 129 Guardian articles with links |

Full Guardian article text is not shared: it stays on the author's machine, and each article can be read
at its link. `collect_data.bat` rebuilds the local copy with a free Guardian Open Platform key.

## Reproducing

See the README's Quick start: the one-click scripts rebuild every number and figure, with all settings
and the random seed in `config.yaml`, and `run_tests.bat` runs the 117 automated tests.
