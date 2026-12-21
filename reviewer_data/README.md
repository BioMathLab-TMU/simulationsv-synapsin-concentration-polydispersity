# Reproducing the vesicle connectivity results

Download both archives and extract each into its own folder. The example commands call those folders A and B. Use Python 3.12 with the dependencies in B/requirements.txt. Each archive includes SHA256SUMS.txt for its files.

| Download | Contents | Use |
| --- | --- | --- |
| [A · Primary controls and imaging](article2_npj_source_data.zip) | Original two-concentration tables, paired time-step comparisons, spatial controls and regional microscopy counts | Fig. 1, pair potentials, step sensitivity and SUM-PAINT |
| [B · Concentration series](article2_concentration_source_data.zip) | Uniform-radius coordinates, run configurations, numerical checks, graph analysis, local concentrations and microscopy subset | Figs. 2–4 and S7, Tables S11 and S14–S21 |

The [fixed primary release](https://github.com/BioMathLab-TMU/simulationsv-synapsin-concentration-polydispersity/tree/article2-submission-v1) supplies the original HDF5 exports. The two downloads suffice to redraw Figs. 1–4 and S7 from the source tables. For Fig. 3 use the three-concentration procedure below. The older threshold script in A covers only the two endpoints.

## From the extracted B directory

Assuming A and B are siblings, run these commands to check the summaries and reproduce the figures.

    python scripts/replay_article2_concentration_followup.py
    python review/scripts/field_profiles.py ../A --output reproduced
    python review/scripts/article2_concentration_review_figures.py --tables review/tables --output figures
    python ../A/scripts/article2_connectivity_figure.py ../A/results figures/fig1_connectivity.pdf
    python review/scripts/figures_3_4.py --tables review/tables --output figures

To recalculate the terminal measurements from coordinates, run the following in B.

    python review/scripts/article2_concentration_review.py --output controls --workers 2
    python review/scripts/local_profiles.py --output reproduced
    python review/scripts/figures_3_4.py --tables reproduced --output figures

The portable reader in B uses the distributed terminal coordinates in place of full-trajectory file paths. It checks the graph summaries, component ties and angular reference against the archived tables. The numerical source files are identical to the corresponding supplementary data. The three matched blocks define the 10, 30 and 60 µM comparison. Two further paired blocks extend the endpoint comparison only. The six refined-step comparisons are in A/timestep.

## Microscopy

The [original SUM-PAINT archive](https://doi.org/10.5281/zenodo.10212680) is credited to Ralf Jungmann under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [Unterauer et al.](https://doi.org/10.1016/j.cell.2024.02.045) for the experiment. B includes a cropped, recentered subset from field 1, region 95 of this reanalysis, in nanometers. The field comparison uses the same eligible synaptotagmin localizations for both references. The full archive is needed only to repeat the localization analysis from its original inputs. See the instructions in A/README.txt and B/review/README.txt.

## SHA-256 checksums

    58f08c986cd021dc7ca613442480f93bb92470b4b7a60691a93e7daed83d46a2  article2_npj_source_data.zip
    57850b22dacd6156df6a09bd157fba22f49b5b6f0d55f577dde8aed9e458de8c  article2_concentration_source_data.zip
