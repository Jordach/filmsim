# Working on filmsim

Install it from source with the tests, see [install.md](install.md):

```sh
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check src tests tools packaging
```

`tests/test_xtrans.py` compares filmsim's X-Trans demosaic with LibRaw's on made-up RAWs. Set the environment variable `FILMSIM_TEST_RAWS` to a folder of RAFs to compare those too.

[decisions.md](decisions.md) has the decisions, the to-do list and test groups that can run at the same time.

## Folders

| Folder | Contents |
|---|---|
| `src/filmsim/schema` | the preset format |
| `src/filmsim/presets` | loading, inheritance, checks, sidecars |
| `src/filmsim/sim` | the simulation, on the CPU and with OpenCL |
| `src/filmsim/render` | renders a photo with it |
| `src/filmsim/io` | reads RAW files and images, lens profiles, export |
| `src/filmsim/gui` | the window |
| `presets` | built-in presets, most of them made by `tools/make_*.py`: change those there |
| `schemas` | JSON Schema of the presets, made by `filmsim schema export` |
| `tools/film_data` | points traced from datasheets |

Your own presets are in the user's data folder. The environment variable `FILMSIM_USER_DIR` sets another one.

## Checking presets

```sh
.venv\Scripts\filmsim validate presets\stocks\portra-400-style.json
.venv\Scripts\filmsim resolve presets\stocks\portra-400-style.json --provenance   # where each value comes from
.venv\Scripts\filmsim calibrate portra-400-style   # curve, ISO and granularity
```

## Changing the app's text

`text/app-text.csv` lists the notes, tooltips and messages. Write the new text in the column *new*, or leave it empty to keep the current text.
Words in `{braces}` are filled in by the app and must stay. Save it as CSV UTF-8.

```sh
.venv\Scripts\python tools\text_sheet.py check    # look for mistakes
.venv\Scripts\python tools\text_sheet.py apply    # put it into the app, and start a new sheet
.venv\Scripts\python tools\text_sheet.py export   # update the sheet, "new" is kept
```
