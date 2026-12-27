# filmsim

filmsim makes photos from camera RAW files look like they were shot on film. It simulates the film itself: light exposes the layers, the film is
developed, then scanned or printed. The grain and colours come from that.

| | |
|---|---|
| ![Velvia 100, E-6](docs/images/velvia-100.jpg)<br>Velvia 100, E-6 | ![Ektachrome 100D, E-6, underexposed](docs/images/ektachrome-100d.jpg)<br>Ektachrome 100D, E-6, underexposed |
| ![Kodachrome 25, K-14](docs/images/kodachrome-25.jpg)<br>Kodachrome 25, K-14 | ![Ferrania P30, XTOL](docs/images/ferrania-p30.jpg)<br>Ferrania P30, XTOL |
| ![Agfapan APX 25, Rodinal 1+25](docs/images/agfapan-apx-25.jpg)<br>Agfapan APX 25, Rodinal 1+25 | ![Daguerreotype, mercury vapour](docs/images/daguerreotype.jpg)<br>Daguerreotype, mercury vapour |

- Over 100 colour negative, slide and B&W films, most of them made from the makers' datasheets
- Scans, or prints on colour and B&W paper
- Push and cross-processing, and older processes such as tintype and cyanotype
- Every part of a film can be edited, and saved as your own
- Batch export to JPEG, PNG and TIFF

The film presets are unofficial approximations. Film names belong to their makers, who have nothing to do with this project.

## Install

**Windows:** unzip the package and start `filmsim-gui.exe`. The first pictures take up to a minute.

**From source**, with Python 3.11 to 3.13:

```sh
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\filmsim-gui
```

[docs/install.md](docs/install.md) has more, also for Linux, which hasn't been tried yet.

A graphics card makes it faster, but isn't needed. Only NVIDIA cards have been tried so far.

## Use

1. *File > Open folder…*, then double-click a photo at the bottom.
2. Double-click a film on the left.
3. Adjust it on the right, exposure is on the Input tab.
4. *File > Export*, or *File > Batch…* for many photos.

Your RAW files are never changed. The settings of `photo.RAF` are saved beside it, in `photo.RAF.rdv`.

There is also a command line program, see `filmsim --help`.

## More

- [Where each preset's data comes from](docs/preset-sources.md)
- [Working on the code](docs/development.md)
- [Design decisions](docs/decisions.md)

## Licence

[MIT](LICENSE)
