# Notebooks

Each notebook clones this repository and calls one script. Code lives in the repository, not in the notebook.

## Run from the terminal (preferred)
One-time: verify your phone number on kaggle.com, then `uvx --with six kaggle==2.2.5 auth login`.

```bash
scripts/kaggle-run.py 00_dummy_job.py
```
It uploads the committed `ml/` code as a private Kaggle script, waits, and downloads the output to `artefacts/`. No GitHub token is needed. Colab has no such tool, so use its notebook by hand.

## One-time setup (running the notebooks by hand)
1. Settings: verify your phone number. This unlocks the GPU.
2. GitHub: create a fine-grained token with **read-only Contents** access to `kairx007/anu` only.
3. In each notebook: Add-ons, Secrets, add `GITHUB_TOKEN`. In Colab use the key icon in the sidebar.
4. Upload the `.ipynb` (File, Import Notebook) and switch Internet on.

## Notebooks
| Notebook | Accelerator | Attach as input | Script exists |
|---|---|---|---|
| tvw-dummy-job | None | nothing | yes |
| tvw-data-prepare | None, then GPU for label filling | nothing | not yet |
| tvw-teacher-detector | GPU T4 x2 | data-prepare output | not yet |
| tvw-pseudo-label | GPU | data and teacher outputs | not yet |
| tvw-student-detector | GPU | data and pseudo-label outputs | not yet |
| tvw-export | None | student and gesture outputs | not yet |
| tvw-gesture (Colab) | GPU | hand crops | not yet |

The script issues add each script's arguments to its notebook.

## Long runs
Use **Save Version, Save & Run All (Commit)**. To resume, attach the previous output and pass `--resume <path to last checkpoint>`.

Run `tvw-dummy-job` first (5 minutes): start the commit run, close the browser, and check later that the output has `last.json` at epoch 5.
