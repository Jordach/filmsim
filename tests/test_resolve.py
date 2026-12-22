from __future__ import annotations

from conftest import child
from filmsim.presets.paths import Ident


def layer(res, lid):
    return next(lay for lay in res.data["layers"] if lay["id"] == lid)


def test_deep_merge_objects_and_scalar_replace(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400",
                                     base={"antihalation": {"strength": 0.9}}, box_iso=800))
    r = lib.resolve("c")
    assert r.ok, [i.format() for i in r.issues]
    assert r.data["box_iso"] == 800
    assert r.data["base"]["antihalation"] == {"type": "dyed_base", "strength": 0.9}
    assert r.data["base"]["thickness_um"] == 125


def test_omit_inherits_null_sets_none(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400",
                                     layers=[{"id": "green", "dye": {"masking_coupler": None}}]))
    r = lib.resolve("c")
    assert r.ok
    assert layer(r, "green")["dye"]["masking_coupler"] is None
    assert layer(r, "red")["dye"]["masking_coupler"] is not None  # omitted → inherited


def test_merge_layers_by_id_and_append(make_lib, colour_neg):
    new = {"id": "extra", "role": "interlayer", "label": "spacer", "thickness_um": 2.0}
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400",
                                     layers=[{"id": "red", "thickness_um": 7.0}, new]))
    r = lib.resolve("c")
    assert r.ok
    assert [lay["id"] for lay in r.data["layers"]] == ["blue", "yellow_filter", "green", "red", "extra"]
    red = layer(r, "red")
    assert red["thickness_um"] == 7.0 and red["dye"]["forms"] == "cyan"


def test_merge_populations_by_id(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400", layers=[{
        "id": "blue", "grain": {"populations": [
            {"id": "fast", "mean_diameter_um": 1.5},
            {"id": "slow", "remove": True},
            {"id": "tiny", "mean_diameter_um": 0.2, "per_um2": 20.0},
        ]}}]))
    r = lib.resolve("c")
    assert r.ok, [i.format() for i in r.issues]
    pops = layer(r, "blue")["grain"]["populations"]
    assert [p["id"] for p in pops] == ["fast", "medium", "tiny"]
    assert pops[0]["mean_diameter_um"] == 1.5 and pops[0]["log_sigma"] == 0.5


def test_merge_couplers_by_from_to(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400", couplers={"dir": [
        {"from": "green", "to": "red", "strength": 0.5},
        {"from": "red", "to": "green", "remove": True},
        {"from": "red", "to": "red", "strength": 0.05, "spread_um": 4},
    ]}))
    r = lib.resolve("c")
    assert r.ok, [i.format() for i in r.issues]
    edges = {(e["from"], e["to"]): e for e in r.data["couplers"]["dir"]}
    assert edges[("green", "red")] == {"from": "green", "to": "red", "strength": 0.5, "spread_um": 12}
    assert ("red", "green") not in edges
    assert ("red", "red") in edges and len(edges) == 4


def test_remove_layer(make_lib, colour_neg):
    imp = child("impossible-no-yellow-filter", "generic-colour-neg-400",
                layers=[{"id": "yellow_filter", "remove": True}])
    lib = make_lib(colour_neg, imp)
    r = lib.resolve("impossible-no-yellow-filter")
    assert [lay["id"] for lay in r.data["layers"]] == ["blue", "green", "red"]


def test_layer_order(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400",
                                     layer_order=["red", "green", "yellow_filter", "blue"]))
    r = lib.resolve("c")
    assert r.ok
    assert [lay["id"] for lay in r.data["layers"]] == ["red", "green", "yellow_filter", "blue"]
    assert "layer_order" not in r.data


def test_bad_layer_order_is_error(make_lib, colour_neg):
    for order in (["red", "green", "blue"], ["red", "red", "green", "yellow_filter", "blue"],
                  ["red", "green", "yellow_filter", "blue", "nope"]):
        lib = make_lib(colour_neg, child("c", "generic-colour-neg-400", layer_order=order))
        r = lib.resolve("c")
        errs = [i for i in r.issues if i.is_error]
        assert errs and all(i.idpath == ("layer_order",) for i in errs), order


def test_cycle_detection(make_lib):
    a = child("a", "b", t="development")
    b = child("b", "a", t="development")
    lib = make_lib(a, b)
    r = lib.resolve("a")
    assert any("cycle" in i.message and i.is_error for i in r.issues)
    assert r.model is None


def test_type_mismatch_in_inherits(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("d", "generic-colour-neg-400", t="development"))
    r = lib.resolve("d")
    assert any(i.is_error and "expected 'development'" in i.message for i in r.issues)


def test_three_level_chain_and_provenance(make_lib, colour_neg):
    mid = child("mid", "generic-colour-neg-400", box_iso=800, layers=[{"id": "red", "thickness_um": 6.0}])
    leaf = child("leaf", "mid", layers=[{"id": "red", "label": "Leaf red"}])
    lib = make_lib(colour_neg, mid, leaf)
    r = lib.resolve("leaf")
    assert r.ok
    red = ("layers", Ident("red"))
    assert r.provenance(("box_iso",)) == "mid"
    assert r.provenance((*red, "thickness_um")) == "mid"
    assert r.provenance((*red, "label")) == "leaf"
    assert r.provenance((*red, "dye", "forms")) == "generic-colour-neg-400"
    assert r.provenance(("kind",)) == "generic-colour-neg-400"
    pm = r.provenance_map()
    assert pm[(*red, "label")] == "leaf"
    assert r.parent_value((*red, "label"), "leaf") == "Red-sensitive, forms cyan dye"


def test_session_overrides_on_top(make_lib, colour_neg):
    lib = make_lib(colour_neg)
    r = lib.resolve("generic-colour-neg-400", overrides={"box_iso": 1600}, override_label="session:x")
    assert r.data["box_iso"] == 1600
    assert r.ok and r.data["id"] == "generic-colour-neg-400"  # envelope from the preset, not overrides
    assert r.provenance(("box_iso",)) == "session:x"
    assert r.provenance(("kind",)) == "generic-colour-neg-400"


def test_discriminator_change_replaces_object(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400", layers=[{
        "id": "green", "sensitivity": {"sensitised": {"model": "edge", "cut_nm": 500, "slope_nm": 10, "pass": "above"}}}]))
    r = lib.resolve("c")
    assert r.ok, [i.format() for i in r.issues]
    assert layer(r, "green")["sensitivity"]["sensitised"] == {"model": "edge", "cut_nm": 500, "slope_nm": 10, "pass": "above"}


def test_identity_entry_without_id_is_error(make_lib, colour_neg):
    lib = make_lib(colour_neg, child("c", "generic-colour-neg-400", layers=[{"thickness_um": 3.0}]))
    assert any(i.is_error for i in lib.resolve("c").issues)


def test_vc_paper_validates_and_resolves():
    from filmsim.presets.library import Library

    lib = Library()
    r = lib.resolve("generic-vc-bw-paper")
    assert r.ok and not r.issues
    pops = r.model.layers[0].grain.populations
    assert {p.id for p in pops} == {"hard", "soft"}
    hard, soft = sorted(pops, key=lambda p: p.log_sigma)
    assert hard.sensitivity.sensitised.bands == [] and soft.sensitivity.sensitised.bands
    assert hard.log_sigma < soft.log_sigma  # narrow spread = high contrast


def test_all_builtins_resolve():
    from filmsim.presets.library import Library
    from filmsim.presets.session import resolve_session

    lib = Library()
    assert not lib.broken
    for e in lib.entries.values():
        r = lib.resolve(e.id)
        assert r.model is not None and not [i for i in r.issues if i.is_error], e.id
    assert resolve_session(lib, "session-example").ok


def test_session_override_remove_entries_survive_session_merge():
    from filmsim.presets.library import Library
    from filmsim.presets.session import resolve_session

    lib = Library()
    s = lib.get("session-example").data
    s["overrides"]["stock"] = {"layers": [{"id": "yellow_filter", "remove": True}]}
    sr = resolve_session(lib, "session-example")
    assert [lay["id"] for lay in sr.parts["stock"].data["layers"]] == ["blue", "green", "red"]
    assert sum("blue light" in i.message for i in sr.issues) == 2
