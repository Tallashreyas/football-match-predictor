# IEEE-format project report

The final FOML project report, written on the IEEE conference template (IEEEtran) supplied for the course.

- `MAIN.tex`: the report; each figure and table is in its own `fig_*.tex` / `tab_*.tex` file, as in the template.
- `figures/`: the charts. Regenerate them from the result files with `python report_ieee/make_figures.py` (run from the repository root).
- Compile with `pdflatex MAIN.tex` twice, or upload this folder to Overleaf. The compiled report is `FOML_Project_Report.pdf` in the repository root.
