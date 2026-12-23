"""Resolved (complete, fully validated) preset models.

Files on disk are *partial* (see ``partial.py``); the resolver merges an
inheritance chain into a plain dict which is then validated against these
models.  The renderer only ever sees instances of these classes.

Units follow brief §4.2: nm, µm, grains/µm², log10 density, log10 H (lux·s),
cycles/mm.  Field order here is the key order used when saving.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .fields import F

SCHEMA_VERSION = 1
ID_PATTERN = r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$"
PRESET_ID_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"


class Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _notes() -> Any:
    return F("", desc="Free-text notes (JSON has no comments).")


# --------------------------------------------------------------------------
# Spectral curves (§4.3)
# --------------------------------------------------------------------------


class Band(Base):
    peak_nm: float = F(..., unit="nm", ge=380, le=780, soft=(380, 780), step=1,
                       desc="Band centre wavelength, within the spectral grid (380–780 nm).")
    fwhm_nm: float = F(..., unit="nm", ge=5, le=400, soft=(10, 200), step=1,
                       desc="Full width at half maximum: at least the grid step (5 nm), at most the grid span (400 nm).")
    gain: float = F(1.0, ge=0, le=10, soft=(0, 2), step=0.01, desc="Peak height of this band.")


class BandsCurve(Base):
    model: Literal["bands"] = "bands"
    bands: list[Band] = F([], desc="Sum of Gaussian bands.")


class SampledCurve(Base):
    model: Literal["sampled"] = "sampled"
    start_nm: float = F(380, unit="nm", desc="Wavelength of the first sample.")
    step_nm: float = F(5, unit="nm", gt=0, desc="Sample spacing.")
    values: list[float] = F([], desc="Linear values on the spectral grid.")


class FileCurve(Base):
    model: Literal["file"] = "file"
    path: str = F(..., desc="CSV path, relative to the preset search root (e.g. curves/x.csv).")
    column: str = F("value", desc="CSV column holding the values; first column is wavelength_nm.")


class EdgeCurve(Base):
    model: Literal["edge"] = "edge"
    cut_nm: float = F(..., unit="nm", ge=380, le=780, soft=(380, 780), step=1,
                      desc="50% transmittance wavelength, within the spectral grid (380–780 nm).")
    slope_nm: float = F(10, unit="nm", ge=1, le=200, soft=(2, 80), step=1, desc="10–90% transition width.")
    pass_: Literal["above", "below"] = F("above", alias="pass", desc="Which side of the edge passes light.")


class NeutralCurve(Base):
    model: Literal["neutral"] = "neutral"
    value: float = F(1.0, ge=0, le=10, soft=(0, 2), step=0.01, desc="Flat spectral value.")


SpectralCurve = Annotated[
    BandsCurve | SampledCurve | FileCurve | EdgeCurve | NeutralCurve,
    Field(discriminator="model"),
]


class Sensitivity(Base):
    native_blue: float = F(
        1.0, ge=0, le=1, soft=(0, 1), step=0.01,
        desc="Scale of the intrinsic silver-halide blue/UV response.",
    )
    sensitised: SpectralCurve = F(default_factory=BandsCurve, desc="Dye-sensitised response.")


# --------------------------------------------------------------------------
# Stock (§4.4)
# --------------------------------------------------------------------------


class Population(Base):
    id: str = F(..., pattern=ID_PATTERN, desc="Population id, unique within the layer.")
    mean_diameter_um: float = F(
        ..., unit="µm", ge=0.01, le=10, soft=(0.05, 3), step=0.01,
        desc="Mean projected grain diameter (log-normal distribution).",
    )
    log_sigma: float = F(
        0.3, ge=0, le=1.5, soft=(0, 1), step=0.01,
        desc="Log-normal spread of diameters. Narrow → high contrast, wide → long latitude.",
    )
    per_um2: float = F(
        ..., unit="grains/µm²", gt=0, le=1000, soft=(0.1, 100), step=0.1,
        desc="Grain density per µm² of film area.",
    )
    quantum_efficiency: float = F(
        0.4, ge=0, le=1, soft=(0, 0.5), step=0.001,
        desc="Fraction of incident photons that produce a latent-image hit.",
    )
    hits_to_develop: int = F(
        4, ge=0, le=50, soft=(1, 12), step=1,
        desc="Photon hits needed for a grain to become developable.",
    )
    aspect_ratio: float | None = F(
        None, ge=1, le=100, soft=(1, 20), step=0.5,
        desc="This population's diameter / thickness, overriding the layer's shape: 1 = cubic, "
             "above 1 = tabular. Blank = the layer's shape.",
    )
    sensitivity: Sensitivity | None = F(
        None,
        desc="Optional per-population spectral sensitivity (null = use the layer's). "
        "Expresses mixed emulsions such as variable-contrast paper.",
    )


class Clumping(Base):
    """Grains gathered into clumps (a Matérn cluster process).

    A fraction of the layer's grains sits in clumps: discs of ``radius_um``
    around random centres, ``grains_per_clump`` grains each (all populations,
    in proportion to their densities).  The rest are spread at random.  Clumps
    give real film its grain texture at 5–20 µm, larger than single crystals.
    """

    radius_um: float = F(
        4.0, unit="µm", ge=0.5, le=100, soft=(1, 20), step=0.1,
        desc="Radius of a clump. Clumps are hard-edged discs, fixed on the film.",
    )
    grains_per_clump: float = F(
        500, ge=1, le=100000, soft=(10, 5000), step=10,
        desc="Mean number of clumped grains per clump (all populations). Fewer, fuller clumps look coarser.",
    )
    fraction: float = F(
        0.3, ge=0, le=1, soft=(0, 1), step=0.01,
        desc="Fraction of the grains that sit in clumps; the rest are spread at random.",
    )


class Grain(Base):
    shape: Literal["cubic", "tabular"] = F(
        "cubic", desc="Crystal habit. Speed follows a grain's projected area, its silver (density) follows its "
                      "volume: tabular grains are thin, so they are fast but add little density each (finer grain).",
    )
    aspect_ratio: float | None = F(
        None, ge=1, le=100, soft=(1, 20), step=0.5,
        desc="Diameter / thickness of tabular grains (default 8).",
    )
    fog_probability: float = F(
        0.002, ge=0, le=1, soft=(0, 0.05), step=0.001,
        desc="Probability that an unexposed grain develops.",
    )
    populations: list[Population] = F([], desc="Grain size populations (e.g. fast/slow).")
    clumping: Clumping | None = F(None, desc="Optional grain clumping (texture at the clump scale).")


class EmergentResponse(Base):
    mode: Literal["emergent"] = "emergent"


class TargetResponse(Base):
    mode: Literal["target"] = "target"
    points: list[tuple[float, float]] = F(
        [], desc="Target characteristic curve as [log10 H, density] pairs, increasing in log H."
    )


Response = Annotated[EmergentResponse | TargetResponse, Field(discriminator="mode")]


class MaskingCoupler(Base):
    spectral_density: SpectralCurve = F(
        default_factory=BandsCurve, desc="Spectral density of the unreacted coupler."
    )
    density: float = F(
        0.3, ge=0, le=3, soft=(0, 1), step=0.01, desc="Peak density of the mask.",
    )


class Dye(Base):
    forms: Literal["yellow", "magenta", "cyan", "silver", "custom"] = F(
        ..., desc="What this layer forms on development."
    )
    spectral_density: SpectralCurve = F(
        default_factory=BandsCurve, desc="Spectral density of the formed dye per unit amount: peak near 1, plus weaker bands for unwanted absorption. Not used by silver layers."
    )
    max_density: float = F(2.4, unit="D", ge=0, le=6, soft=(0, 4), step=0.05, desc="Maximum density.")
    grain_transmittance: float = F(
        0.0, ge=0, le=0.95, soft=(0, 0.9), step=0.01,
        desc="Light one developed grain lets through (0 = opaque disc); developed silver is porous and "
             "filamentary. Max density is kept, so the silver spreads over 1/(1 − τ) times the area: each "
             "grain adds the same density, and granularity drops only where grains overlap (dense areas). "
             "Silver layers only.",
    )
    cloud_radius_um: float = F(
        3.0, unit="µm", ge=0, le=100, soft=(0, 15), step=0.1,
        desc="Radius of the dye cloud around a developed grain. Larger clouds soften both the image and its grain, at the size of the cloud. Not used by silver layers.",
    )
    masking_coupler: MaskingCoupler | None = F(None, desc="Coloured masking coupler (orange mask).")


class DerivedMTF(Base):
    mode: Literal["derived"] = "derived"


class SampledMTF(Base):
    mode: Literal["sampled"] = "sampled"
    points: list[tuple[float, float]] = F(
        [], desc="[cycles/mm, response] pairs, increasing in frequency."
    )


MTF = Annotated[DerivedMTF | SampledMTF, Field(discriminator="mode")]


class EmulsionLayer(Base):
    id: str = F(..., pattern=ID_PATTERN, desc="Layer id, unique within the stock.")
    role: Literal["emulsion"] = "emulsion"
    label: str = F("", desc="Display label.")
    thickness_um: float = F(5.0, unit="µm", ge=0, le=100, soft=(0, 25), step=0.1, desc="Layer thickness. With the derived MTF on, deeper and thicker layers are softer.")
    sensitivity: Sensitivity = F(default_factory=Sensitivity)
    absorptance: float = F(0.4, ge=0, le=0.95, soft=(0, 0.9), step=0.01, desc="Share of the light this layer absorbs at the wavelength it is most sensitive to; elsewhere it follows the sensitivity. That light doesn't reach the layers below or the base. The layer's own speed doesn't change. Used only with the accurate light path.")
    grain: Grain = F(default_factory=Grain)
    response: Response = F(default_factory=EmergentResponse)
    dye: Dye
    mtf: MTF = F(default_factory=DerivedMTF)


class FilterLayer(Base):
    id: str = F(..., pattern=ID_PATTERN, desc="Layer id, unique within the stock.")
    role: Literal["filter"] = "filter"
    label: str = F("", desc="Display label.")
    thickness_um: float = F(1.0, unit="µm", ge=0, le=100, soft=(0, 10), step=0.1, desc="Layer thickness. Adds depth to the layers below (derived MTF).")
    transmittance: SpectralCurve = F(default_factory=lambda: NeutralCurve(value=1.0))
    removed_in_processing: bool = F(True, desc="Filter dye is bleached/washed out in processing. If it stays, its density adds to the film base, which automatic mask removal cancels in the scan.")


class InterlayerLayer(Base):
    id: str = F(..., pattern=ID_PATTERN, desc="Layer id, unique within the stock.")
    role: Literal["interlayer"] = "interlayer"
    label: str = F("", desc="Display label.")
    thickness_um: float = F(1.0, unit="µm", ge=0, le=100, soft=(0, 10), step=0.1, desc="Spacer thickness. Adds depth to the layers below (derived MTF).")


Layer = Annotated[EmulsionLayer | FilterLayer | InterlayerLayer, Field(discriminator="role")]


class Antihalation(Base):
    type: Literal["none", "dyed_base", "remjet"] = F("dyed_base", desc="Antihalation method.")
    strength: float = F(0.6, ge=0, le=1, soft=(0, 1), step=0.01, desc="Fraction of back-reflected light absorbed.")


class DerivedHalation(Base):
    mode: Literal["derived"] = "derived"
    back_reflectance: float = F(0.04, ge=0, le=1, soft=(0, 0.2), step=0.005, desc="Reflectance at the back of the base, for light below the critical angle. Steeper light is reflected totally.")


class ExplicitHalation(Base):
    mode: Literal["explicit"] = "explicit"
    strength: float = F(0.05, ge=0, le=1, soft=(0, 0.5), step=0.005, desc="Reflected light as a fraction of the direct exposure.")
    spread_um: float = F(200, unit="µm", ge=0, le=5000, soft=(0, 1000), step=5, desc="Halation spread (Gaussian sigma).")


Halation = Annotated[DerivedHalation | ExplicitHalation, Field(discriminator="mode")]


class FilmBase(Base):
    material: str = F("triacetate", desc="Base material.")
    thickness_um: float = F(125, unit="µm", ge=0, le=1000, soft=(0, 300), step=1, desc="Base thickness. Sets the radius of derived halation.")
    base_density: float = F(0.05, unit="D", ge=0, le=3, soft=(0, 0.5), step=0.01, desc="Optical density of the clear base.")
    antihalation: Antihalation = F(default_factory=Antihalation)
    halation: Halation = F(default_factory=DerivedHalation)


class Optics(Base):
    """Switches for light spread inside the film.  They are part of the stock,
    so applying a stock preset sets them."""

    halation: bool = F(False, desc="Halation: light reflected from the back of the base glows around bright areas.")
    mtf: bool = F(False, desc="Layer MTF: light scattered in the emulsion softens the image. Grain stays sharp.")
    light_path: bool = F(False, desc="Accurate light path: each emulsion absorbs the light it records, so the layers below get less of it, and halation takes its strength and colour from what is left at the base. In the scan, light passes between dye clouds as well as through them. Off: only filters absorb, and 30% of the light reaches the base.")
    through_base: bool = F(False, desc="Redscale: the film is loaded back to front, so light enters through the base and meets the lowest layer first. It also passes the masking couplers on its way. Scanner and enlarger stay set up for the film used the right way round, so the colours show. Works properly only with the accurate light path. Halation is left out.")


class DirCoupler(Base):
    from_: str = F(..., alias="from", desc="Layer whose development releases the inhibitor.")
    to: str = F(..., desc="Layer whose development is inhibited (may equal from).")
    strength: float = F(0.1, ge=0, le=5, soft=(0, 1), step=0.01, desc="Inhibition strength.")
    spread_um: float = F(10, unit="µm", ge=0, le=500, soft=(0, 50), step=0.5, desc="Diffusion distance of the inhibitor.")
    runs_out_at: float | None = F(None, gt=0, le=10, soft=(0.05, 1), step=0.01, desc="Share of the releasing layer's grains developed at which the coupler is mostly (63%) used up: the inhibition then levels off, which leaves the highlights their contrast. Empty: it never runs out.")


class Couplers(Base):
    dir: list[DirCoupler] = F([], desc="DIR coupler edges (from → to).")


class DyesProfile(Base):
    mode: Literal["dyes"] = "dyes"
    neutral: tuple[float, float, float] | None = F(None, desc="Slide film: Status A densities (red, green, blue) above clear film of a patch that looks grey; only their proportions count. Empty: equal densities look grey.")


class MatrixProfile(Base):
    mode: Literal["matrix"] = "matrix"
    r: tuple[float, float, float] = F((1.0, 0.0, 0.0), desc="Red output from the scanned red, green and blue exposures (log). Should add up to 1, to keep greys grey.")
    g: tuple[float, float, float] = F((0.0, 1.0, 0.0), desc="Green output from the scanned red, green and blue exposures (log). Should add up to 1.")
    b: tuple[float, float, float] = F((0.0, 0.0, 1.0), desc="Blue output from the scanned red, green and blue exposures (log). Should add up to 1.")


class PlateProfile(Base):
    """Silver on a dark plate, seen by reflected light (daguerreotype, tintype, ambrotype)."""

    mode: Literal["plate"] = "plate"
    image: tuple[float, float, float] = F((0.8, 0.77, 0.72), desc="Colour of an area fully covered by silver, as linear R, G and B (1 = white).")
    backing: tuple[float, float, float] = F((0.02, 0.02, 0.02), desc="Colour of the bare plate, as linear R, G and B: the shadows of the picture.")


ScanProfile = Annotated[DyesProfile | MatrixProfile | PlateProfile, Field(discriminator="mode")]


class DevelopmentCurve(Base):
    minutes: float = F(..., unit="min", gt=0, le=1000, desc="Development time of this curve.")
    points: list[tuple[float, float]] = F(
        ..., desc="Characteristic curve as [log10 H in lux·s, density above the base (fog included)] pairs, increasing in log H.",
    )


class PublishedDevelopment(Base):
    """Characteristic curves measured for this film in one developer, at one or more times."""

    developer: str = F(..., desc="Developer with its dilution, e.g. D-76 or D-76 1:1. Matched to the development's developer name.")
    conditions: str = F("", desc="Temperature, tank and so on.")
    source: str = F("", desc="Where the curves come from.")
    normal_minutes: float = F(..., unit="min", gt=0, le=1000, desc="The development time that time scale 1 stands for.")
    curves: list[DevelopmentCurve] = F([], desc="One curve per development time.")


class Envelope(Base):
    schema_version: int = F(SCHEMA_VERSION, ge=1, desc="File format version.")
    id: str = F(..., pattern=PRESET_ID_PATTERN, desc="Unique kebab-case id.")
    name: str = F("", desc="Display name.")
    notes: str = _notes()
    inherits: str | None = F(None, desc="Parent preset id of the same type.")


class Stock(Base):
    schema_version: int = F(SCHEMA_VERSION, ge=1)
    type: Literal["stock"] = "stock"
    id: str = F(..., pattern=PRESET_ID_PATTERN)
    name: str = F("")
    group: str = F("", desc="Heading in the preset lists: the maker of a real film, or whatever you like. It doesn't change the picture.")
    notes: str = _notes()
    inherits: str | None = F(None)
    kind: Literal["film", "paper"] = F("film", desc="Film or print paper.")
    process_type: Literal[
        "colour_negative", "colour_reversal", "bw_negative", "bw_reversal", "colour_paper", "bw_paper", "passthrough"
    ] = F("colour_negative", desc="Process family (decides auto inversion). passthrough: no film at all. A scan is the picture as it came in, and a print is made from a perfect negative of it.")
    developers: list[str] = F([], desc="Development presets for this stock, the preferred one first. Shown in the preset list")
    box_iso: float = F(400, ge=0.001, le=100000, soft=(6, 3200), step=1, desc="Nominal speed (property of the stock, not the RAW).")
    balance: Literal["daylight", "tungsten"] = F("daylight", desc="The light in which the film's greys are neutral. tungsten: 3200 K lamps, so that daylight turns blue. Scanner and enlarger are set up for it.")
    base: FilmBase = F(default_factory=FilmBase)
    optics: Optics = F(default_factory=Optics)
    layers: list[Layer] = F([], desc="Layer stack; index 0 is the top (light enters first).")
    couplers: Couplers = F(default_factory=Couplers)
    scan_profile: ScanProfile | None = F(
        None, desc="Colour profile a scanner uses for this film. dyes: worked out from the stock's own dyes and mask, so that each "
                   "output channel shows one layer. matrix: your own. plate: the film is a dark plate, and its silver is seen as the light parts of a positive. None: the scanner's channels are shown as they are.")
    published_development: list[PublishedDevelopment] = F(
        [], desc="Measured development curves, used by developments with match_published on.")


# --------------------------------------------------------------------------
# Development (§4.5)
# --------------------------------------------------------------------------


class Developer(Base):
    name: str = F("", desc="Developer with its dilution, e.g. D-76 or D-76 1:1. Finds the stock's published curves.")
    exhaustion: float = F(0.2, ge=0, le=1, soft=(0, 1), step=0.01, desc="Local developer exhaustion (adjacency effects).")
    exhaustion_spread_um: float = F(40, unit="µm", ge=0, soft=(0, 200), step=1, desc="Spread of exhaustion.")
    solvent_action: float = F(0.0, ge=0, le=1, soft=(0, 1), step=0.01, desc="Silver-halide solvent action (finer grain).")


class LayerOverride(Base):
    contrast_scale: float | None = F(None, gt=0, le=10, soft=(0.5, 2), step=0.01, desc="Per-layer contrast multiplier: more silver or dye per developed grain.")
    fog_scale: float | None = F(None, ge=0, le=50, soft=(0, 4), step=0.05, desc="Per-layer fog multiplier.")
    time_scale: float | None = F(None, gt=0, le=10, soft=(0.5, 2), step=0.01, desc="Per-layer development time multiplier.")


class Development(Base):
    schema_version: int = F(SCHEMA_VERSION, ge=1)
    type: Literal["development"] = "development"
    id: str = F(..., pattern=PRESET_ID_PATTERN)
    name: str = F("")
    group: str = F("", desc="Heading in the preset lists: the maker of a real film, or whatever you like. It doesn't change the picture.")
    notes: str = _notes()
    inherits: str | None = F(None)
    process: str = F("C-41", desc="Free process label (C-41, E-6, ECN-2, RA-4, B&W…).")
    match_published: bool = F(False, desc="Time follows the curves published for this film and developer, instead of the general model. Contrast and fog scale work on top. Solvent action then has no effect of its own, because the measured curves contain it. Without curves for this developer, the film's curves for another one stand in; a film without any uses the general model.")
    push_pull_stops: float = F(0, unit="stops", ge=-6, le=6, soft=(-3, 3), step=0.5, desc="Push (+) or pull (−) processing.")
    time_scale: float = F(1.0, gt=0, le=10, soft=(0.5, 2), step=0.01, desc="Development time multiplier.")
    contrast_scale: float = F(1.0, gt=0, le=10, soft=(0.5, 2), step=0.01, desc="Overall contrast multiplier. Each developed grain leaves more silver or dye, so grain gets coarser too. For contrast without extra grain, use the input's contrast.")
    fog_scale: float = F(1.0, ge=0, le=50, soft=(0, 4), step=0.05, desc="Fog multiplier.")
    dir_scale: float = F(1.0, ge=0, le=10, soft=(0, 3), step=0.05, desc="Multiplier on all DIR coupler strengths.")
    developer: Developer = F(default_factory=Developer)
    reversal: bool = F(False, desc="Reversal processing (first developer + colour developer).")
    layer_overrides: dict[str, LayerOverride] = F({}, desc="Per-layer overrides keyed by stock layer id.")


# --------------------------------------------------------------------------
# Output (§4.6)
# --------------------------------------------------------------------------

Colourspace = Literal["sRGB", "Display P3", "Adobe RGB", "Rec.2020", "ProPhoto RGB"]
Illuminant = Literal["A", "tungsten_3200K", "halogen", "D50", "D55", "D65"]


class MaskAuto(Base):
    mode: Literal["auto"] = "auto"


class MaskManual(Base):
    mode: Literal["manual"] = "manual"
    base_rgb: tuple[float, float, float] = F((0.8, 0.5, 0.3), desc="Scanned film-base RGB to neutralise.")


MaskRemoval = Annotated[MaskAuto | MaskManual, Field(discriminator="mode")]


class ChannelLevels(Base):
    black: float = F(0.0, ge=-1, le=1, soft=(-0.2, 0.5), step=0.005, desc="Black point.")
    white: float = F(1.0, ge=0.01, le=4, soft=(0.5, 1.5), step=0.005, desc="White point.")
    gamma: float = F(1.0, ge=0.05, le=10, soft=(0.3, 3), step=0.01, desc="Gamma.")


class Channels(Base):
    r: ChannelLevels = F(default_factory=ChannelLevels)
    g: ChannelLevels = F(default_factory=ChannelLevels)
    b: ChannelLevels = F(default_factory=ChannelLevels)


class Sharpen(Base):
    amount: float = F(0.0, ge=0, le=10, soft=(0, 3), step=0.05, desc="Unsharp-mask amount.")
    radius_px: float = F(1.0, unit="px", ge=0.1, le=50, soft=(0.3, 5), step=0.1, desc="Unsharp-mask radius.")


class Scan(Base):
    invert: Literal["auto", "always", "never"] = F("auto", desc="auto inverts negatives but not reversal stocks.")
    mask_removal: MaskRemoval = F(default_factory=MaskAuto)
    auto_balance: bool = F(False, desc="Equalise the channels' average brightness, to remove a colour cast from the light. It also shifts scenes dominated by one colour. The film's own mask and channel contrasts are balanced either way. No effect on B&W.")
    hold_mid_grey: bool = F(False, desc="Keep mid-grey at the same brightness whatever the development time, contrast, fog and push, as a scanner operator would. Their contrast, grain and colour casts still show, and so does the input's exposure offset. Off: a fixed scanner, where a denser negative scans brighter.")
    film_profile: bool = F(True, desc="Use the stock's own colour profile, if it has one: when inverting a negative, and to show a slide as the eye sees it on a light box. No effect on B&W.")
    set_up_for: Literal["auto", "film", "c41"] = F("auto", desc="The contrast that the scanner expects of a negative. film: this film's own, so every film comes out with normal contrast. c41: that of an ordinary C-41 colour film, so a steeper film looks steeper and its colours drift between shadows and highlights. Either way a metered mid-grey is neutral in normal development. auto: c41 for slide film developed as a negative (cross-processing), otherwise film. No effect on slides and B&W.")
    channels: Channels = F(default_factory=Channels)
    blur_px: float = F(0.0, unit="px", ge=0, le=50, soft=(0, 5), step=0.1, desc="Scanner blur.")
    sharpen: Sharpen = F(default_factory=Sharpen)
    output_colourspace: Colourspace = F("sRGB", desc="Colour space of exported files, with an embedded ICC profile. The on-screen preview stays sRGB.")


class CC(Base):
    c: float = F(0, unit="CC", ge=-400, le=400, soft=(-50, 50), step=1, desc="Cyan filter. More of it makes a print from a negative redder.")
    m: float = F(0, unit="CC", ge=-400, le=400, soft=(-50, 50), step=1, desc="Magenta filter. More of it makes a print from a negative greener.")
    y: float = F(0, unit="CC", ge=-400, le=400, soft=(-50, 50), step=1, desc="Yellow filter. More of it makes a print from a negative bluer.")


class Enlarger(Base):
    illuminant: Illuminant = F("tungsten_3200K", desc="Enlarger lamp.")
    balance: Literal["auto", "manual"] = F("auto", desc="Colour paper. auto: the filters that print a mid-grey neutral on this film and paper, plus your filtration. manual: your filtration as it is.")
    filtration_cc: CC = F(default_factory=CC)
    contrast_filter: Literal["none", "00", "0", "1", "2", "3", "4", "5"] = F("none", desc="Contrast filter for variable-contrast B&W paper: 00 is the softest, 5 the hardest. No effect on colour paper.")
    exposure_stops: float = F(0.0, unit="stops", ge=-10, le=10, soft=(-3, 3), step=0.1, desc="Print exposure, from the one that prints a mid-grey as mid-grey. More light makes a print from a negative darker.")
    diffusion: float = F(0.0, ge=0, le=1, soft=(0, 1), step=0.01, desc="0 = condenser enlarger, 1 = diffuser. A condenser prints silver negatives with more contrast and grain. No effect on colour negatives.")
    print_long_edge_mm: float = F(254, unit="mm", ge=10, le=5000, soft=(100, 1000), step=1, desc="Long edge of the print. It sets the scale of the paper's own chemistry and grain.")


class Viewing(Base):
    illuminant: Illuminant = F("D50", desc="Print viewing light. The eye is adapted to it, so only what the dyes make of it changes.")
    flare: float = F(0.0, ge=0, le=0.2, soft=(0, 0.1), step=0.001, desc="Room light reflected by the print's surface, as a share of paper white. It lifts the blacks. A screen already adds its own, so 0 is the default; a real print has about 0.01.")


class Print(Base):
    paper_stock: str = F(..., desc="Stock id of kind 'paper'.")
    paper_development: str = F(..., desc="Development id for the paper.")
    source: Literal["auto", "film", "scan"] = F("auto", desc="What the paper is exposed through. film: the developed film itself, so a slide gives a negative print. scan: a perfect negative made from a neutral scan of the film, so any film gives a positive print. auto: the film, or the scan for a slide on ordinary paper. A paper negative always goes through a scan. No effect on passthrough film.")
    enlarger: Enlarger = F(default_factory=Enlarger)
    viewing: Viewing = F(default_factory=Viewing)
    output_colourspace: Colourspace = F("sRGB", desc="Colour space of exported files, with an embedded ICC profile. The on-screen preview stays sRGB.")


class Output(Base):
    schema_version: int = F(SCHEMA_VERSION, ge=1)
    type: Literal["output"] = "output"
    id: str = F(..., pattern=PRESET_ID_PATTERN)
    name: str = F("")
    group: str = F("", desc="Heading in the preset lists: the maker of a real film, or whatever you like. It doesn't change the picture.")
    notes: str = _notes()
    inherits: str | None = F(None)
    mode: Literal["scan", "print"] = F("scan", desc="Scan the film, or print it on paper.")
    scan: Scan | None = F(None)
    print: Print | None = F(None)

    @property
    def colourspace(self) -> str:
        """Colour space of exported files."""
        part = self.scan if self.mode == "scan" else self.print
        return part.output_colourspace if part is not None else "sRGB"


# --------------------------------------------------------------------------
# Session (§4.7)
# --------------------------------------------------------------------------


class Noise(Base):
    denoise_strength: float = F(
        0.0, ge=0, le=1, soft=(0, 1), step=0.01,
        desc="0 = RAW as captured (default: no smoothing of any kind). Above 0, an edge-preserving filter removes "
             "camera noise before the film sees the scene, at some cost in fine detail.",
    )


class Highlights(Base):
    reconstruction: Literal["none", "inpaint", "extend"] = F("none", desc="Clipped highlights. inpaint: colour from the surroundings, brightness from the channels that did not clip. extend: also continues the brightness slope into fully clipped areas (a guess, up to 2 stops).")


class Lens(Base):
    correction: Literal["none", "embedded", "manual"] = F(
        "none", desc="Lens distortion correction. embedded: the profile the camera stored in the file (Fujifilm RAF). manual: k1 and k2.")
    focal_length_mm: float | None = F(None, unit="mm", ge=1, le=5000, soft=(8, 400), step=0.5, desc="Focal length for the manual k1 and k2. Set: they are lens-calibration (OpenCV) coefficients, with the radius measured in focal lengths. Blank: the radius is relative to the image corner. With a speed booster or teleconverter, use the resulting focal length.")
    sensor_width_mm: float = F(23.5, unit="mm", ge=1, le=300, soft=(4, 60), step=0.1, desc="Long edge of the sensor, used with the focal length. 23.5 = Fujifilm X and most APS-C, 22.3 = Canon APS-C, 36 = full frame, 43.8 = Fujifilm GFX, 17.3 = Micro Four Thirds.")
    k1: float = F(0.0, ge=-50, le=50, soft=(-0.12, 0.12), step=0.001, desc="Manual distortion, main term: negative corrects barrel, positive pincushion. Measured in focal lengths or image corners, see the focal length.")
    k2: float = F(0.0, ge=-1000, le=1000, soft=(-0.05, 0.05), step=0.001, desc="Manual distortion, corner term.")
    fill_frame: bool = F(True, desc="Scale the corrected image to fill the frame without empty edges.")


class Tone(Base):
    brightness: float = F(1.0, ge=0, le=8, soft=(0.25, 2), step=0.01, desc="Multiplies the light after contrast and gamma, before the film (1 = unchanged, 2 = one stop more). The exposure offset does the same before contrast.")
    contrast: float = F(1.0, ge=0.1, le=4, soft=(0.5, 2), step=0.01, desc="Scene contrast before the film, around mid-grey (1 = unchanged).")
    gamma: float = F(1.0, ge=0.1, le=5, soft=(0.5, 2), step=0.01, desc="Scene gamma before the film: above 1 lifts shadows and mid-tones, white stays (1 = unchanged).")
    saturation: float = F(1.0, ge=0, le=4, soft=(0, 2), step=0.01, desc="Scene colour saturation before the film (1 = unchanged, 0 = grey). Keeps luminance.")
    hue: float = F(0.0, unit="°", ge=-180, le=180, soft=(-180, 180), step=1, desc="Turns all scene colours around the colour wheel before the film: positive moves red towards yellow, green towards blue. Keeps luminance and greys.")


class Input(Base):
    path: str | None = F(None, desc="RAW (or TIFF/PNG) file.")
    exposure_offset_ev: float = F(0.0, unit="EV", ge=-12, le=12, soft=(-5, 5), step=0.1, desc="Exposure offset applied to the linear RAW.")
    white_balance: Literal["none", "as_shot", "temperature", "custom"] = F(
        "none", desc="A colour filter in front of the film. none: the film sees the scene's own light. as_shot: the camera's white balance. temperature: makes light of the given temperature and tint neutral. custom: multipliers, also set by the neutral picker."
    )
    custom_wb: tuple[float, float, float] | None = F(None, desc="RGB multipliers for white_balance = custom, relative to daylight.")
    wb_temperature_k: float = F(6500.0, unit="K", ge=1800, le=25000, soft=(2000, 10000), step=50, desc="Colour temperature of the light that becomes neutral, for white_balance = temperature. 6500 = no filter; lower values cool the picture, higher ones warm it.")
    wb_tint: float = F(0.0, ge=-150, le=150, soft=(-100, 100), step=1, desc="Tint of that light: positive for greenish light, which makes the picture more magenta; negative makes it greener.")
    wb_red_ev: float = F(0.0, unit="EV", ge=-4, le=4, soft=(-1, 1), step=0.01, desc="More or less red light, on top of any white balance.")
    wb_blue_ev: float = F(0.0, unit="EV", ge=-4, le=4, soft=(-1, 1), step=0.01, desc="More or less blue light, on top of any white balance.")
    noise: Noise = F(default_factory=Noise)
    highlights: Highlights = F(default_factory=Highlights)
    lens: Lens = F(default_factory=Lens)
    tone: Tone = F(default_factory=Tone)
    camera_spectral_sensitivity: str | None = F(None, desc="Measured camera SSF CSV.", preview=False)
    spectral_upsampling: Literal["smooth", "placeholder", "smits", "jakob_hanika", "camera_ssf"] = F(
        "smooth",
        desc="RGB → spectrum method. 'smooth' is the smoothest spectrum that reproduces the RGB exactly; "
        "'placeholder' is a legacy alias for it. The others are not implemented yet and fall back to 'smooth'.",
        preview=False,
    )


# Common camera formats: image area (long × short edge, mm)
FILM_FORMATS: dict[str, tuple[float, float]] = {
    "135": (36, 24),
    "135 half frame": (24, 18),
    "110": (17, 13),
    "120 6×4.5": (56, 41.5),
    "120 6×6": (56, 56),
    "120 6×7": (69.5, 56),
    "120 6×9": (84, 56),
    "4×5 sheet": (121, 97),
    "8×10 sheet": (244, 194),
    "Sixth plate": (83, 70),
    "Quarter plate": (108, 83),
    "Half plate": (140, 114),
    "Whole plate": (216, 165),
}


class FilmFormat(Base):
    label: str = F("135", desc="Format name.")
    width_mm: float = F(
        36, unit="mm", gt=0, le=500, soft=(8, 254), step=0.5,
        desc="Frame long edge. The image's long edge is mapped onto it, so a larger frame means finer grain per pixel.",
    )
    height_mm: float = F(
        24, unit="mm", gt=0, le=500, soft=(8, 254), step=0.5,
        desc="Frame short edge.",
    )


class Film(Base):
    stock: str = F(..., desc="Stock preset id.")
    format: FilmFormat = F(default_factory=FilmFormat)
    development: str = F(..., desc="Development preset id.")


class Overrides(Base):
    stock: dict[str, Any] = F({}, desc="Partial stock merged over the referenced stock.")
    development: dict[str, Any] = F({}, desc="Partial development merged over the referenced development.")
    output: dict[str, Any] = F({}, desc="Partial output merged over the referenced output.")


class PresetCopies(Base):
    stock: dict[str, Any] | None = F(None, desc="Complete film stock preset.")
    development: dict[str, Any] | None = F(None, desc="Complete development preset.")
    output: dict[str, Any] | None = F(None, desc="Complete output preset.")
    paper_stock: dict[str, Any] | None = F(None, desc="Complete paper stock preset (print output).")
    paper_development: dict[str, Any] | None = F(None, desc="Complete paper development preset (print output).")


class Render(Base):
    preview_scale: float = F(
        0.5, gt=0, le=1, soft=(0.05, 1), step=0.025,
        desc="Preview size relative to the full-resolution RAW (1 = every sensor pixel). Above 0.5 the RAW is "
             "decoded at full size (demosaiced, slower); at 0.5 and below it is decoded at half size.",
    )
    grain: Literal["analytic_preview", "monte_carlo"] = F("analytic_preview", desc="Analytic: noise with the exact mean and variance of the grain, fast. Monte Carlo: every grain is drawn, slow without a graphics card. Previews and exports both use it.")
    seed: int = F(1234, ge=0, desc="Grain seed: same seed, same grain.")


class Session(Base):
    schema_version: int = F(SCHEMA_VERSION, ge=1)
    type: Literal["session"] = "session"
    id: str = F(..., pattern=PRESET_ID_PATTERN)
    name: str = F("")
    group: str = F("", desc="Heading in the preset lists: the maker of a real film, or whatever you like. It doesn't change the picture.")
    notes: str = _notes()
    inherits: str | None = F(None)
    input: Input = F(default_factory=Input)
    film: Film
    output: str = F(..., desc="Output preset id.")
    overrides: Overrides = F(default_factory=Overrides)
    render: Render = F(default_factory=Render)
    based_on: str | None = F(None, desc="Session preset an image's settings were copied from. For information only.")
    presets: PresetCopies = F(default_factory=PresetCopies, desc="Copies of the presets in use, which replace the library's presets with the same id. Image sidecars hold all of them, so later preset changes don't affect the image.")


PRESET_TYPES: dict[str, type[Base]] = {
    "stock": Stock,
    "development": Development,
    "output": Output,
    "session": Session,
}
TYPE_DIRS = {"stock": "stocks", "development": "development", "output": "output", "session": "sessions"}
ENVELOPE_KEYS = ("schema_version", "type", "id", "name", "notes", "inherits")
