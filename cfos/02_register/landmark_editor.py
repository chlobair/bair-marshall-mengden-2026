"""
landmark_editor.py - napari editor for the landmark pairs that correct a
registration (see correction.py).

Shows the brain's reference channel (25 um, atlas orientation) with Allen structure
outlines carried through the registration. If the brain already has landmarks,
it opens on the corrected state: outlines and new seeds use the refitted
correction.

  1. scroll to a coronal plane and press "1. seed": points appear on the drawn
     outlines of the chosen structure(s), in each hemisphere.
  2. in the "drag_me" layer (select mode), drag any point that is in the wrong
     place onto where the boundary belongs. Untouched seeds are ignored;
     "confirm correct" records them as correct (zero displacement).
  3. "2. correct" refits and redraws the outlines with the correction applied.
  4. repeat on more planes, then "save" and "commit".

Pairs can also be clicked directly on the "atlas_here" (magenta) and
"should_be" (green) layers, matched in order, on the uncorrected display.
Landmarks inconsistent with their neighbours are flagged as outliers and left
out of the fit (correction.outliers). Only a committed record is used
downstream (transform_points.field_for). The window title shows an opaque
panel id rather than the animal unless --unblind is given.

Landmarks that land inside a planned region of interest (study.json) are
allowed but counted in the record, so a correction can be checked for having
been tuned on the regions being tested.

Input:  downsampled reference volume, registration/, Allen CCFv3
Output: processed/<brain>/registration/<brain>_manual_landmarks.json

Usage:
    python landmark_editor.py idisco_brain1
    python landmark_editor.py idisco_brain1 --self-test     # no GUI, writes nothing
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import atlas as A  # noqa: E402
import geometry as G  # noqa: E402
import paths as P  # noqa: E402
import correction as K  # noqa: E402
import transform_points as C  # noqa: E402

# Drawn as outlines. Order matters: later entries paint over earlier ones.
# "brain outline" is a one-voxel rim on the edge of the warped atlas tissue,
# painted FIRST so it shows only where no other structure already outlines the
# edge (ventral surface, brainstem, cerebellum).
OUTLINE = "brain outline"
GROUPS = [
    ("root", OUTLINE),                         # painted first: everything else overrides it
    ("Isocortex", "cortex"),                   # its inner edge is the grey/white boundary
    ("PIR", "piriform"),
    ("HPF", "hippocampus"),
    ("CP,GPe,ACB", "striatum/pallidum"),
    ("VS", "ventricles"),
    ("int,opt,st,ec,cc,fx,ac,alv,fi", "tracts"),
    ("SCs,SCm,IC", "colliculi"),               # superior + inferior, grouped
    ("BLAa,BLAp,BLAv,LA", "BLA/LA"),
    ("MEA", "MEA"),
    ("CEAc,CEAl,CEAm", "CEA"),
]

# Non-leaf acronyms never appear in the annotation volume directly, so they
# are expanded to their descendants.
EXPAND = {"Isocortex", "HPF", "VS", "CB", "TH", "HY", "STR", "PAL", "fiber tracts",
          "root", "SCs", "SCm", "IC", "PIR"}


def structure_tree():
    """acronym -> [ids], expanding non-leaf names to their descendants."""
    tree = A.structure_tree()
    children = {}
    for i, v in tree.items():
        children.setdefault(v.get("parent_id"), []).append(i)
    by_acr = {}
    for i, v in tree.items():
        by_acr.setdefault(v.get("acronym"), i)

    def ids_for(acronym):
        root = by_acr.get(acronym)
        if root is None:
            return []
        if acronym not in EXPAND:
            return [root]
        out, st = [], [root]
        while st:
            n = st.pop(); out.append(n); st.extend(children.get(n, []))
        return out
    return ids_for


def planned_acronyms():
    """the planned regions of study.json (merged regions as their parts) and everything below them"""
    study = P.study()
    names = []
    for r in study.get("planned_regions", []):
        merged = study.get("merged_regions", {}).get(r)
        names += merged["parts"] if merged else [r]
    tree = A.structure_tree()
    by_acr = {v["acronym"]: i for i, v in tree.items()}
    kids = {}
    for i, v in tree.items():
        kids.setdefault(v.get("parent_id"), []).append(i)
    out, todo = set(), [by_acr[n] for n in names if n in by_acr]
    while todo:
        i = todo.pop()
        out.add(tree[i]["acronym"])
        todo += kids.get(i, [])
    return sorted(out)


def panel_id(brain: str) -> str:
    """Stable, opaque label. Same brain -> same id, without naming it."""
    return "panel-" + hashlib.sha1(brain.encode()).hexdigest()[:6]


class Session:
    def __init__(self, brain, reg_dir=None, blind=True,
                 sigma_um=K.DEFAULT_SIGMA_UM, ridge=K.DEFAULT_RIDGE,
                 reject_k=K.DEFAULT_REJECT_K):
        import itk

        self.brain = brain
        self.blind = blind
        self.sigma_um = sigma_um
        self.ridge = ridge
        self.reject_k = reject_k
        self.rejected = []
        self.reg_dir = Path(reg_dir) if reg_dir else P.register_dir(brain)

        vol = tifffile.imread(str(P.downsampled(brain, "reference", 25.0)))
        geo = G.load_brain(brain)
        self.vol = G.reorient(vol, geo.orientation, G.ATLAS_ORIENTATION).astype(np.float32)

        ref = itk.image_from_array(np.ascontiguousarray(self.vol))
        ref.SetSpacing([25.0] * 3)
        ref.SetOrigin([0.0] * 3)
        po, _ = C.load_transform(self.reg_dir)
        self.field = C.deformation_field(po, ref)
        self.delta = None

        mp = self.reg_dir / f"{brain}_brain_mask.tif"
        m = tifffile.imread(str(mp)) > 0 if mp.exists() else None
        self.mask = m if (m is not None and m.shape == self.vol.shape) else None

        self.ann = A.annotation()
        ids_for = structure_tree()
        self.groups = []
        for names, label in GROUPS:
            ids = []
            for a in names.split(","):
                ids.extend(ids_for(a))
            if ids:
                self.groups.append((label, ids))
        print("  drawing: " + ", ".join(f"{n}({len(i)})" for n, i in self.groups))

        self.rec = K.load_landmarks(self.reg_dir, brain) or K.new_record(
            brain, self.reg_dir, None, blind)
        # Adopt the current sigma/ridge defaults on load, except that a stored
        # ridge ABOVE the default is kept: fit() raised it to stop folding.
        prev = (self.rec.get("sigma_um"), self.rec.get("ridge"))
        stored = self.rec.get("ridge")
        if isinstance(stored, (int, float)) and float(stored) > ridge:
            print(f"  note: keeping stored ridge {float(stored):g} "
                  f"(raised to stop folding) over default {ridge:g}")
            ridge = float(stored)
            self.ridge = ridge
        self.rec["sigma_um"] = list(K._as_sigma(sigma_um))
        self.rec["ridge"] = ridge
        if prev != (None, None) and prev != (sigma_um, ridge):
            print(f"  note: stored fit settings {prev} replaced with "
                  f"current defaults ({tuple(K._as_sigma(sigma_um))}, {ridge})")

    # -- labels ------------------------------------------------------------
    def plane_labels(self, i, field=None):
        """Small-int outline labels for one coronal plane, computed on demand
        (per plane, so scrolling and previews stay fast)."""
        f = self.field if field is None else field
        s = self.vol.shape
        gy, gx = np.meshgrid(np.arange(s[1]), np.arange(s[2]), indexing="ij")
        pts = np.stack([np.full(gy.size, i, dtype=np.float64),
                        gy.ravel().astype(np.float64),
                        gx.ravel().astype(np.float64)], axis=1)
        av, inb = C.to_atlas(pts, f, 25.0, G.ATLAS_RESOLUTION_UM, self.ann.shape)
        ijk = np.clip(np.rint(av).astype(int), 0, np.array(self.ann.shape) - 1)
        raw = np.where(inb, self.ann[ijk[:, 0], ijk[:, 1], ijk[:, 2]], 0).reshape(s[1], s[2])
        out = np.zeros(raw.shape, dtype=np.uint8)
        for n, (label, ids) in enumerate(self.groups, start=1):
            if label == OUTLINE:
                # one voxel thick, so seeds on it sit on the edge itself
                from scipy import ndimage as ndi
                tissue = ndi.binary_fill_holes(raw > 0)
                out[tissue & ~ndi.binary_erosion(tissue)] = n
                continue
            out[np.isin(raw, ids)] = n
        return out

    def label_stack(self, field=None):
        """Lazy dask stack so napari only computes the planes you look at."""
        import dask.array as da
        from dask import delayed
        s = self.vol.shape
        planes = [da.from_delayed(delayed(self.plane_labels)(i, field),
                                  shape=(s[1], s[2]), dtype=np.uint8)
                  for i in range(s[0])]
        return da.stack(planes, axis=0)

    # -- seeding ------------------------------------------------------------
    def _seed_outline(self, lab, n, plane, n_per_side):
        """Seeds on the tissue edge, only where the outline is VISIBLE.

        The one-voxel rim is 8- but not 4-connected, so it is not seeded per
        connected component; instead the edge of the filled tissue is traced
        and the stretches where the rim was not painted over are kept.
        """
        from skimage import measure
        from scipy import ndimage as ndi
        tissue = ndi.binary_fill_holes(lab > 0)
        rim_near = ndi.binary_dilation(lab == n)
        out = []
        for path in measure.find_contours(tissue.astype(float), 0.5):
            if len(path) < 40:                      # specks, not the brain edge
                continue
            r = np.clip(np.rint(path[:, 0]).astype(int), 0, lab.shape[0] - 1)
            c = np.clip(np.rint(path[:, 1]).astype(int), 0, lab.shape[1] - 1)
            vis = path[rim_near[r, c]]
            if len(vis) < 8:
                continue
            k = min(2 * n_per_side, max(2, len(vis) // 8))
            idx = np.linspace(0, len(vis) - 1, k, endpoint=False).astype(int)
            out += [((float(plane), float(y), float(x)), OUTLINE)
                    for y, x in vis[idx]]
        return out

    # -- marking from the corrected state ----------------------------------
    def atlas_at(self, pts_vox, field=None):
        """Atlas coordinate (um, numpy order) under brain points, through `field`
        (the raw registration field by default, or a corrected one)."""
        f = self.field if field is None else field
        pts = np.asarray(pts_vox, dtype=np.float64)
        return pts * 25.0 + K.sample_field(f, pts)

    def raw_equivalent(self, seeds_vox, field):
        """For seeds placed on outlines drawn through a corrected `field`, the
        brain point p where the RAW transform puts the same atlas coordinate,
        so the seed is stored as an ordinary landmark. Fixed-point iteration on
        the raw field; seeds that do not converge to within 2 um (inside an
        existing fold) come back NaN and are ignored."""
        s_ = np.asarray(seeds_vox, dtype=np.float64)
        A = self.atlas_at(s_, field)
        p = s_ + (A - self.atlas_at(s_)) / 25.0          # first guess: shift by the correction
        for _ in range(30):
            err = A - self.atlas_at(p)
            p = p + err / 25.0
            if np.max(np.linalg.norm(err, axis=1)) < 0.5:
                break
        bad = np.linalg.norm(A - self.atlas_at(p), axis=1) > 2.0
        p[bad] = np.nan
        return p

    def seed_on_plane(self, plane, groups=None, n_per_side=6, min_area=150, field=None):
        """Points spread along each structure's outline in this plane.

        Components smaller than min_area voxels (150 at 25 um is ~0.09 mm2) are
        skipped. Returns [(coord, group_label)].
        """
        from skimage import measure
        from scipy import ndimage as ndi

        lab = self.plane_labels(plane, field)
        out = []
        for n, (label, _ids) in enumerate(self.groups, start=1):
            if groups and label not in groups:
                continue
            if label == OUTLINE:
                out.extend(self._seed_outline(lab, n, plane, n_per_side))
                continue
            m = lab == n
            if not m.any():
                continue
            # per connected component, so both hemispheres get points
            cc, ncc = ndi.label(m)
            for c in range(1, ncc + 1):
                comp = cc == c
                if comp.sum() < min_area:
                    continue
                contours = measure.find_contours(comp.astype(float), 0.5)
                if not contours:
                    continue
                path = max(contours, key=len)
                k = min(n_per_side, max(2, len(path) // 4))
                idx = np.linspace(0, len(path) - 1, k, endpoint=False).astype(int)
                for r, cgrid in path[idx]:
                    out.append(((float(plane), float(r), float(cgrid)), label))
        return out

    # -- provenance ---------------------------------------------------------
    def classify(self, p_vox):
        """Atlas region each 'atlas_here' point currently sits in; stored with
        the landmarks."""
        if len(p_vox) == 0:
            return []
        av, inb = C.to_atlas(np.asarray(p_vox, float), self.field, 25.0,
                             G.ATLAS_RESOLUTION_UM, self.ann.shape)
        ijk = np.clip(np.rint(av).astype(int), 0, np.array(self.ann.shape) - 1)
        ids = np.where(inb, self.ann[ijk[:, 0], ijk[:, 1], ijk[:, 2]], 0)
        return [self._acr_of(int(i)) for i in ids]

    def _acr_of(self, rid):
        if not hasattr(self, "_id2acr"):
            self._id2acr = {i: v["acronym"] for i, v in A.structure_tree().items()}
        return self._id2acr.get(rid, "outside")

    EXCLUDED = tuple(planned_acronyms())

    def excluded_hits(self, acrs):
        return [i for i, a in enumerate(acrs, 1) if a in self.EXCLUDED]

    # -- correction --------------------------------------------------------
    def fit(self, p_vox, q_vox):
        """Fit the correction, RAISING THE RIDGE UNTIL THE RESULT DOES NOT FOLD
        more than the registration alone. The ridge used is reported and stored.
        """
        if len(p_vox) == 0:
            self.delta = None
            return {"n": 0}
        p_vox = np.asarray(p_vox, dtype=np.float64)
        q_vox = np.asarray(q_vox, dtype=np.float64)

        # Drop slips before fitting: landmarks inconsistent with their
        # neighbours. They stay in the file, flagged, and --no-reject keeps them.
        self.rejected = []
        if self.reject_k and len(p_vox) >= 12:
            bad, loo_um, thr = K.outliers(self.field, p_vox, q_vox, 25.0,
                                          self.sigma_um, self.ridge,
                                          self.reject_k)
            if bad.any():
                acrs = self.classify(p_vox[bad])
                self.rejected = [
                    {"id": int(i) + 1, "region": a, "loo_um": float(loo_um[i])}
                    for i, a in zip(np.flatnonzero(bad), acrs)]
                print(f"  rejected {int(bad.sum())} landmark(s) inconsistent "
                      f"with their neighbours (over {thr:.0f} um):")
                for e in self.rejected:
                    print(f"     id {e['id']:4d}  {e['region']:10s}  "
                          f"{e['loo_um']:5.0f} um")
                p_vox, q_vox = p_vox[~bad], q_vox[~bad]

        r = K.residuals(self.field, p_vox, q_vox, 25.0)
        mag = np.linalg.norm(r, axis=1)
        ladder = [self.ridge] + [x for x in (0.05, 0.2, 0.5, 1.0, 2.0)
                                 if x > self.ridge]
        last = None
        for ridge in ladder:
            delta = K.build_delta(self.vol.shape, p_vox, q_vox, self.field,
                                  25.0, self.sigma_um, ridge)
            try:
                _, st = K.apply(self.field, delta, 25.0, mask=self.mask)
            except ValueError as e:
                last = e
                continue
            self.delta = delta
            self.ridge = ridge
            # remembered so commit can skip re-fitting what the preview fitted
            self._fit_key = (np.asarray(p_vox).tobytes(),
                             np.asarray(q_vox).tobytes(),
                             tuple(K._as_sigma(self.sigma_um)), ridge)
            self._fit_stats = {"n": len(p_vox), "median_um": float(np.median(mag)),
                               "max_um": float(mag.max()), "ridge": ridge,
                               "escalated": ridge != ladder[0], "jacobian": st}
            return {"n": len(p_vox), "median_um": float(np.median(mag)),
                    "max_um": float(mag.max()), "ridge": ridge,
                    "rejected": len(self.rejected),
                    "escalated": ridge != ladder[0], "jacobian": st}
        raise ValueError(
            f"no ridge up to {ladder[-1]} gives a fold-free fit. "
            f"{last}")

    def corrected_field(self):
        return self.field if self.delta is None else self.field + self.delta

    def set_pairs(self, p_vox, q_vox):
        acrs = self.classify(p_vox)
        # Store the fixed atlas target of each landmark, so it does not depend
        # on the base transform it is later applied to.
        targets = K.resolve_targets(self.field, np.asarray(p_vox), 25.0) if len(p_vox) else []
        dropped = {e["id"] for e in getattr(self, "rejected", [])}
        self.rec["landmarks"] = [
            {"id": n, "atlas_here_vox": [float(v) for v in p],
             "should_be_vox": [float(v) for v in q], "region": a,
             "target_atlas_um": [float(v) for v in t],
             **({"disabled": True} if n in dropped else {})}
            for n, (p, q, a, t) in enumerate(
                zip(np.asarray(p_vox), np.asarray(q_vox), acrs, targets), 1)]
        self.rec["target_reference"] = str(self.reg_dir)
        from collections import Counter
        tally = Counter(acrs)
        self.rec["region_tally"] = dict(tally.most_common())
        hits = self.excluded_hits(acrs)
        self.rec["planned_region_landmarks"] = hits
        self.rec["n_planned_region_landmarks"] = len(hits)
        # zero-displacement pairs are boundaries confirmed correct by eye
        self.rec["confirmed_landmarks"] = int(np.sum(
            np.linalg.norm(np.asarray(q_vox, float) - np.asarray(p_vox, float), axis=1) < 1e-6)) \
            if len(p_vox) else 0
        if hits:
            print(f"  note: {len(hits)} landmark(s) placed inside a planned region "
                  f"(ids {hits}) - recorded as cea_landmarks")
        return tally, hits

    def save(self, note="", commit=False):
        # `committed` means THESE landmarks passed commit's re-fit and fold
        # check; a plain save marks the record uncommitted.
        was = self.rec.get("committed", False)
        self.rec["committed"] = bool(commit)
        if was and not commit:
            print("  note: saved without committing - this brain is now UNCOMMITTED "
                  "and downstream stages will ignore its landmarks until you press COMMIT")
        self.rec["sigma_um"] = list(K._as_sigma(self.sigma_um))
        self.rec["ridge"] = self.ridge
        self.rec["rejected_landmarks"] = self.rejected
        return K.save_landmarks(self.reg_dir, self.brain, self.rec, note)


def launch(s: Session):
    import napari
    from magicgui import magicgui

    # Start from the corrected state: if the brain has landmarks, refit them
    # and draw and seed through that correction. display["field"] is whatever
    # is currently drawn (None = the raw registration).
    display = {"field": None}
    if s.rec.get("landmarks"):
        a0, b0 = K.pairs_from(s.rec, include_disabled=True)
        try:
            st0 = s.fit(a0, b0)
            display["field"] = s.corrected_field()
            print(f"  STARTING FROM THE CORRECTED STATE: {st0['n']} landmarks refitted "
                  f"(ridge {st0['ridge']:g}, {'committed' if s.rec.get('committed') else 'NOT committed'}"
                  f" in the file). Boundaries and seeds use it.")
        except ValueError as e:
            print(f"  could not rebuild the correction ({e}) - showing the RAW registration")

    title = panel_id(s.brain) if s.blind else s.brain
    v = napari.Viewer(title=f"landmark editor   {title}"
                            + ("   [corrected start]" if display["field"] is not None else ""))
    lo, hi = np.percentile(s.vol[s.vol > 0], [1, 99.5])
    v.add_image(s.vol, name="reference", colormap="gray", contrast_limits=[lo, hi])
    labels = v.add_labels(s.label_stack(display["field"]), name="boundaries", opacity=0.9)
    labels.contour = 1

    for name, col in (("atlas_here", "magenta"), ("should_be", "lime")):
        v.add_points(np.zeros((0, 3)), name=name, size=5, face_color=col,
                     border_color=col, out_of_slice_display=True)
    import pandas as pd
    # seeds coloured by structure
    GROUP_COLOURS = {
        "cortex": "#ffffff", "hippocampus": "#7fff00",
        "striatum/pallidum": "#4cc9f0", "ventricles": "#ff9e00",
        "tracts": "#ff3b6b", "BLA/LA": "#ffb703", "MEA": "#c77dff",
        "CEA": "#00ff9f",
        OUTLINE: "#ffe066", "piriform": "#e76f51", "colliculi": "#f15bb5",
    }
    cycle = [GROUP_COLOURS.get(g[0], "#ff2d95") for g in s.groups]
    drag = v.add_points(
        np.zeros((0, 3)), name="drag_me", size=6,
        border_color="white", border_width=0.15, out_of_slice_display=False,
        features=pd.DataFrame({"s0": [], "s1": [], "s2": [], "p0": [], "p1": [], "p2": [],
                               "group": pd.Categorical([], categories=[g[0] for g in s.groups])}),
        face_color="group", face_color_cycle=cycle)

    def frame(seeds, praw, groups):
        """drag_me features: seed position (where it was drawn), the raw-equivalent
        atlas_here point (what gets stored), and the structure."""
        seeds = np.asarray(seeds, float).reshape(-1, 3)
        praw = np.asarray(praw, float).reshape(-1, 3)
        return pd.DataFrame({"s0": seeds[:, 0], "s1": seeds[:, 1], "s2": seeds[:, 2],
                             "p0": praw[:, 0], "p1": praw[:, 1], "p2": praw[:, 2],
                             "group": pd.Categorical(list(groups),
                                                     categories=[g[0] for g in s.groups])})

    def cols(f, names):
        return np.stack([np.asarray(f[n], float) for n in names], axis=1) if len(f) else np.zeros((0, 3))
    arrows = v.add_vectors(np.zeros((0, 2, 3)), name="pairs", edge_color="yellow",
                           edge_width=1.2, length=1.0)

    updating = {"busy": False}

    def set_drag(data_all, feats):
        """Write points and their seeds together; napari fires events.data on
        the first assignment, so redraws are held until both are set."""
        updating["busy"] = True
        try:
            drag.data = data_all
            drag.features = feats
        finally:
            updating["busy"] = False
        redraw_arrows()

    def dragged(min_move_vox=0.75):
        """Seeds that have actually been moved; an untouched seed is not a
        judgement and must not enter the fit as a zero-displacement landmark."""
        d = np.asarray(drag.data, dtype=np.float64)
        if not len(d):
            return np.zeros((0, 3)), np.zeros((0, 3))
        f = drag.features.copy()
        if len(f) != len(d) or "s0" not in f:
            print(f"  drag_me out of step: {len(d)} points, {len(f)} seeds "
                  f"- ignoring this layer rather than guessing")
            return np.zeros((0, 3)), np.zeros((0, 3))
        seeds = cols(f, ("s0", "s1", "s2"))
        # the stored atlas_here is the RAW-EQUIVALENT point, not the seed
        praw = cols(f, ("p0", "p1", "p2")) if "p0" in f else seeds
        ok = np.isfinite(seeds).all(1) & np.isfinite(praw).all(1)
        moved = ok & (np.linalg.norm(d - seeds, axis=1) >= min_move_vox)
        return praw[moved], d[moved]

    def pairs():
        a = np.asarray(v.layers["atlas_here"].data, dtype=np.float64)
        b = np.asarray(v.layers["should_be"].data, dtype=np.float64)
        n = min(len(a), len(b))
        sp, sq = dragged()
        return (np.vstack([a[:n], sp]) if len(sp) else a[:n],
                np.vstack([b[:n], sq]) if len(sq) else b[:n])

    def redraw_arrows():
        if updating["busy"]:
            return
        a, b = pairs()
        arrows.data = (np.stack([a, b - a], axis=1) if len(a)
                       else np.zeros((0, 2, 3)))

    @magicgui(call_button="Preview correction",
              sigma_ap_um={"widget_type": "SpinBox", "min": 100, "max": 6000,
                           "step": 100,
                           "tooltip": "how far the correction carries BETWEEN "
                                      "planes. Planes are marked sparsely, so "
                                      "this wants to be long."},
              sigma_inplane_um={"widget_type": "SpinBox", "min": 100, "max": 4000,
                                "step": 50,
                                "tooltip": "how far it spreads WITHIN a plane. "
                                           "Short enough to keep the detail you "
                                           "drew."},
              ridge={"widget_type": "FloatSpinBox", "min": 1e-6, "max": 1.0,
                     "step": 1e-3, "value": K.DEFAULT_RIDGE})
    def preview(sigma_ap_um: int = int(K._as_sigma(K.DEFAULT_SIGMA_UM)[0]),
                sigma_inplane_um: int = int(K._as_sigma(K.DEFAULT_SIGMA_UM)[1]),
                ridge: float = K.DEFAULT_RIDGE):
        sigma_um = (float(sigma_ap_um), float(sigma_inplane_um),
                    float(sigma_inplane_um))
        a, b = pairs()
        if len(a) == 0:
            preview.call_button.text = "no pairs yet"
            return
        s.sigma_um, s.ridge = sigma_um, float(ridge)
        try:
            st = s.fit(a, b)
        except ValueError as e:
            preview.call_button.text = "FOLDED - see terminal"
            print("\n  " + str(e) + "\n")
            return
        display["field"] = s.corrected_field()
        labels.data = s.label_stack(display["field"])
        j = st["jacobian"]
        sg = K._as_sigma(s.sigma_um)
        drop = f" ({st.get('rejected', 0)} rejected)" if st.get("rejected") else ""
        msg = (f"sigma AP {sg[0]:.0f} / in-plane {sg[1]:.0f}   "
               f"{st['n']} pairs{drop}   median {st['median_um']:.0f} um   "
               f"max {st['max_um']:.0f} um   det J min {j['min']:.2f}   "
               f"folded {100 * j['folded_frac']:.3f}% "
               f"(was {100 * j['baseline']['folded_frac']:.3f}%)")
        if st.get("escalated"):
            msg = f"ridge raised to {st['ridge']:g} to stop folding   |   " + msg
            preview.ridge.value = st["ridge"]
            s.rec["ridge"] = st["ridge"]
        print("  " + msg)
        preview.call_button.text = "Preview correction"
        v.status = msg

    @magicgui(call_button="Seed points on THIS plane",
              per_side={"widget_type": "SpinBox", "min": 2, "max": 20},
              min_area={"widget_type": "SpinBox", "min": 25, "max": 4000,
                        "step": 25,
                        "tooltip": "skip fragments smaller than this many "
                                   "voxels in-plane - stops seeds landing on "
                                   "specks at the edge of a structure"},
              structures={"choices": ["all"] + [g[0] for g in s.groups]})
    def seed(structures: str = "striatum/pallidum", per_side: int = 6,
             min_area: int = 150):
        pl = int(round(v.dims.current_step[0]))
        want = None if structures == "all" else [structures]
        # seed on the boundaries AS DRAWN - corrected if that is what is showing
        pts = s.seed_on_plane(pl, groups=want, n_per_side=per_side,
                              min_area=min_area, field=display["field"])
        if not pts:
            v.status = (f"nothing above {min_area} vox on plane {pl} "
                        f"- lower min_area, or try another plane")
            return
        new = np.array([c for c, _ in pts], dtype=np.float64)
        grp = [g for _, g in pts]
        pnew = new if display["field"] is None else s.raw_equivalent(new, display["field"])
        nbad = int((~np.isfinite(pnew).all(1)).sum())
        old = np.asarray(drag.data, dtype=np.float64)
        f = drag.features.copy()
        if len(old):
            seeds = np.vstack([cols(f, ("s0", "s1", "s2")), new])
            praw = np.vstack([cols(f, ("p0", "p1", "p2")) if "p0" in f else cols(f, ("s0", "s1", "s2")), pnew])
            groups_all = list(f["group"]) + grp
            data_all = np.vstack([old, new])
        else:
            seeds, praw, groups_all, data_all = new, pnew, grp, new
        feats = frame(seeds, praw, groups_all)
        assert len(feats) == len(data_all), (len(feats), len(data_all))
        if nbad:
            print(f"  {nbad} seed(s) sit in a fold of the base registration and will be ignored")
        set_drag(data_all, feats)
        drag.mode = "select"
        from collections import Counter
        tal = Counter(grp)
        v.status = (f"seeded {len(new)} on plane {pl} ("
                    + ", ".join(f"{k} {n}" for k, n in tal.items())
                    + f") - total {len(drag.data)}. Select mode, drag the wrong ones.")

    @magicgui(call_button="Clear unmoved seeds")
    def tidy():
        d = np.asarray(drag.data, dtype=np.float64)
        if not len(d):
            return
        f = drag.features.copy()
        seeds = cols(f, ("s0", "s1", "s2"))
        praw = cols(f, ("p0", "p1", "p2")) if "p0" in f else seeds
        keep = np.linalg.norm(d - seeds, axis=1) >= 0.75
        set_drag(d[keep], frame(seeds[keep], praw[keep], np.array(f["group"])[keep]))
        v.status = f"kept {int(keep.sum())} moved points, removed {int((~keep).sum())}"

    @magicgui(call_button="Confirm unmoved seeds on THIS plane as correct")
    def confirm():
        """Record the unmoved seeds on the current plane as correct boundaries.

        They enter the fit with zero displacement and pin the field there;
        otherwise unmarked tissue is filled in from the corrected planes on
        either side. Seeds that were dragged are left alone.
        """
        d = np.asarray(drag.data, dtype=np.float64)
        if not len(d):
            v.status = "no seeds here - seed this plane, drag any that are wrong, then confirm the rest"
            return
        f = drag.features.copy()
        seeds = cols(f, ("s0", "s1", "s2"))
        praw = cols(f, ("p0", "p1", "p2")) if "p0" in f else seeds
        pl = int(round(v.dims.current_step[0]))
        take = ((np.linalg.norm(d - seeds, axis=1) < 0.75)
                & (np.rint(seeds[:, 0]).astype(int) == pl) & np.isfinite(praw).all(1))
        if not take.any():
            v.status = f"no unmoved seeds on plane {pl} to confirm"
            return
        a = np.asarray(v.layers["atlas_here"].data, dtype=np.float64)
        b = np.asarray(v.layers["should_be"].data, dtype=np.float64)
        n = min(len(a), len(b))
        # atlas_here = raw-equivalent point, should_be = where the seed was
        # drawn; on the corrected display this pins the corrected boundary.
        new_a, new_b = praw[take], seeds[take]
        updating["busy"] = True
        try:
            v.layers["atlas_here"].data = np.vstack([a[:n], new_a]) if n else new_a
            v.layers["should_be"].data = np.vstack([b[:n], new_b]) if n else new_b
        finally:
            updating["busy"] = False
        keep = ~take
        set_drag(d[keep], frame(seeds[keep], praw[keep], np.array(f["group"])[keep]))
        v.status = (f"confirmed {int(take.sum())} points on plane {pl} as correct - "
                    f"they pin the fit here. Save / commit as usual.")

    @magicgui(call_button="Reset to uncorrected")
    def reset():
        s.delta = None
        display["field"] = None
        labels.data = s.label_stack()
        v.status = "showing the uncorrected registration - new seeds now go on RAW boundaries"

    @magicgui(call_button="Save landmarks")
    def save():
        a, b = pairs()
        tally, hits = s.set_pairs(a, b)
        sg = K._as_sigma(s.sigma_um)
        p = s.save(note=f"{len(a)} pairs, sigma AP {sg[0]:.0f} / "
                        f"in-plane {sg[1]:.0f} um, ridge {s.ridge:g}")
        top = "  ".join(f"{k}:{n}" for k, n in list(tally.items())[:6])
        v.status = (f"saved {len(a)} pairs -> {p.name}   |   {top}"
                    + (f"   |   WARNING {len(hits)} in CEA" if hits else ""))
        print(f"  saved -> {p}")

    @magicgui(call_button="COMMIT (downstream will use this)")
    def commit():
        a, b = pairs()
        if len(a) == 0:
            v.status = "nothing to commit"
            return
        # Re-fit first (fit() is what checks folding), unless the preview
        # already fitted exactly these pairs.
        key = (np.asarray(a).tobytes(), np.asarray(b).tobytes(),
               tuple(K._as_sigma(s.sigma_um)), s.ridge)
        try:
            if getattr(s, "_fit_key", None) == key and s.delta is not None:
                st = s._fit_stats          # the preview already checked THESE pairs
                print("  (reusing the preview's fit - same landmarks)")
            else:
                st = s.fit(a, b)
        except ValueError as e:
            v.status = "FOLDED - NOT committed, see terminal"
            print('\n  NOT COMMITTED: ' + str(e) + '\n')
            return
        if st.get("escalated"):
            preview.ridge.value = st["ridge"]
            print(f"  ridge raised to {st['ridge']:g} to stop folding "
                  f"before committing")
        j = st["jacobian"]
        print(f"  fit at commit: {st['n']} pairs"
              + (f" ({st['rejected']} rejected)" if st.get("rejected") else "")
              + f"   "
              f"median {st['median_um']:.0f} um   ridge {st['ridge']:g}   "
              f"folded {100 * j['folded_frac']:.3f}% "
              f"(was {100 * j['baseline']['folded_frac']:.3f}%)")
        tally, hits = s.set_pairs(a, b)
        # Landmarks in planned regions are recorded in the file, not refused.
        if hits:
            print(f"  note: {len(hits)} landmark(s) in planned regions "
                  "- recorded in the file as such")
        p = s.save(note="committed", commit=True)
        v.status = f"COMMITTED {len(a)} pairs. Re-run the cell-to-atlas mapping for this brain."
        print(f"  COMMITTED -> {p}\n  now re-run the cell-to-atlas mapping for this brain.")

    for w, nm in ((seed, "1. seed"), (preview, "2. correct"), (tidy, "tidy"),
                  (confirm, "confirm correct"),
                  (reset, "reset"), (save, "save"), (commit, "commit")):
        v.window.add_dock_widget(w, name=nm, area="right")

    for nm in ("atlas_here", "should_be", "drag_me"):
        v.layers[nm].events.data.connect(lambda e: redraw_arrows())

    # Restore any pairs already on disk.
    if s.rec.get("landmarks"):
        a, b = K.pairs_from(s.rec, include_disabled=True)
        updating["busy"] = True
        v.layers["atlas_here"].data = a
        v.layers["should_be"].data = b
        updating["busy"] = False
        redraw_arrows()
        print(f"  loaded {len(a)} existing pairs")

    # Points clicked by hand are stored as-is, which is only right on the RAW
    # display; on the corrected display use seed / drag / confirm, which convert.
    if display["field"] is not None:
        for nm in ("atlas_here", "should_be"):
            try:
                v.layers[nm].editable = False
            except Exception:
                pass
        print("  atlas_here / should_be click layers are locked on the corrected display - "
              "use seed, drag and confirm (they convert).")

    v.dims.ndisplay = 2
    napari.run()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--reg-dir", default=None)
    ap.add_argument("--sigma-um", type=float, default=K.DEFAULT_SIGMA_UM)
    ap.add_argument("--ridge", type=float, default=K.DEFAULT_RIDGE)
    ap.add_argument("--reject-k", type=float, default=K.DEFAULT_REJECT_K,
                    help="drop landmarks more than this many robust deviations "
                         "from what their neighbours predict (default 3.5)")
    ap.add_argument("--no-reject", action="store_true",
                    help="keep every landmark, however inconsistent")
    ap.add_argument("--unblind", action="store_true")
    ap.add_argument("--self-test", action="store_true",
                    help="exercise everything except the GUI")
    args = ap.parse_args()
    if args.reg_dir is None:
        args.reg_dir = P.register_dir(args.brain)

    s = Session(args.brain, args.reg_dir,
                blind=not args.unblind, sigma_um=args.sigma_um, ridge=args.ridge,
                reject_k=0.0 if args.no_reject else args.reject_k)
    print(f"  brain {panel_id(args.brain) if not args.unblind else args.brain}")
    print(f"  volume {s.vol.shape}   field {s.field.shape}")

    if args.self_test:
        i = s.vol.shape[0] // 2
        lab = s.plane_labels(i)
        print(f"  plane {i} labels: {dict(zip(*np.unique(lab, return_counts=True)))}")
        q = np.array([[i, s.vol.shape[1] * 0.55, s.vol.shape[2] * 0.30],
                      [i, s.vol.shape[1] * 0.55, s.vol.shape[2] * 0.70]])
        p = q + np.array([[0, -8, 4], [0, -8, -4]])
        st = s.fit(p, q)
        print(f"  fit: {st['n']} pairs  median {st['median_um']:.0f} um  "
              f"det J min {st['jacobian']['min']:.3f}")
        lab2 = s.plane_labels(i, s.corrected_field())
        moved = int((lab != lab2).sum())
        print(f"  preview changed {moved} voxels in that plane "
              f"({100 * moved / lab.size:.2f}%)")
        s.set_pairs(p, q)
        print(f"  summary: {K.summary(s.rec, s.field)}")

        # Corrected-start round trip: seeds on the corrected outlines must map
        # to the same atlas coordinate through their raw-equivalent point, and
        # confirming them must leave the corrected boundary where it was.
        rec = K.load_landmarks(s.reg_dir, s.brain)
        if rec and rec.get("landmarks"):
            s.rec = rec
            a0, b0 = K.pairs_from(rec, include_disabled=True)
            s.fit(a0, b0)
            corr = s.corrected_field()
            pl = int(np.median(np.asarray(b0)[:, 0]))
            seeds = np.array([c for c, _ in s.seed_on_plane(pl, field=corr)])
            praw = s.raw_equivalent(seeds, corr)
            ok = np.isfinite(praw).all(1)
            err = np.linalg.norm(s.atlas_at(praw[ok]) - s.atlas_at(seeds[ok], corr), axis=1)
            print(f"  corrected start: plane {pl}, {len(seeds)} seeds on corrected boundaries, "
                  f"{int(ok.sum())} converted; atlas mismatch median {np.median(err):.2f} um, "
                  f"max {err.max():.2f} um")
            before = s.atlas_at(seeds[ok], corr)
            s.fit(np.vstack([a0, praw[ok]]), np.vstack([b0, seeds[ok]]))
            after = s.atlas_at(seeds[ok], s.corrected_field())
            mv = np.linalg.norm(after - before, axis=1)
            print(f"  confirming them and refitting moves those boundaries by median "
                  f"{np.median(mv):.1f} um, max {mv.max():.1f} um (should be ~0)")
        print("  SELF-TEST OK (nothing written)")
        return 0

    launch(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
