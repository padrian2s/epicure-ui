"""Epicure UI — interactive explorer for the three sibling food embeddings.

Paper: Radzikowski & Chen, "Epicure: Navigating the Emergent Geometry of Food
Ingredient Embeddings" (arXiv:2605.22391, KAIKAKU.AI, May 2026).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

DATA_DIR = Path(__file__).parent / "data"
MODELS = ("cooc", "core", "chem")
MODEL_BLURB = {
    "cooc": "Recipe co-occurrence only (NPMI walks on I–I graph). Companion ingredients.",
    "core": "Mixed: typed metapaths through FlavorDB compounds **with** 10× I–I injection.",
    "chem": "Chemistry-only: walks restricted to typed compound metapaths (no direct I–I).",
}


# ---------- data loading ----------


@st.cache_resource(show_spinner="Loading embeddings…")
def load_data() -> dict:
    vocab = pd.read_csv(DATA_DIR / "vocab.csv")

    embeds = {}
    unit = {}
    for m in MODELS:
        df = pd.read_csv(DATA_DIR / f"epicure_{m}.csv")
        df = df.sort_values(f"node_id" if "node_id" in df.columns else df.columns[0]).reset_index(drop=True)
        dim_cols = [c for c in df.columns if c.startswith("dim_")]
        mat = df[dim_cols].to_numpy(dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeds[m] = {"matrix": mat, "names": df["name"].tolist()}
        unit[m] = mat / norms

    modes = {}
    for m in MODELS:
        path = DATA_DIR / f"mode_atlas_{m}.csv"
        if path.exists():
            mdf = pd.read_csv(path)
            mdf["members"] = mdf["members_pipe"].fillna("").str.split("|")
            modes[m] = mdf

    ro_path = DATA_DIR / "ro_translations.json"
    translations = json.loads(ro_path.read_text(encoding="utf-8")) if ro_path.exists() else {}

    return {"vocab": vocab, "embeds": embeds, "unit": unit, "modes": modes, "ro": translations}


def name_to_idx(data: dict, model: str, name: str) -> int | None:
    names = data["embeds"][model]["names"]
    try:
        return names.index(name)
    except ValueError:
        return None


# ---------- ops ----------


def top_k_neighbors(unit_mat: np.ndarray, seed_vec: np.ndarray, k: int, exclude_idx: int | None = None) -> list[tuple[int, float]]:
    seed_unit = seed_vec / (np.linalg.norm(seed_vec) + 1e-12)
    sims = unit_mat @ seed_unit
    if exclude_idx is not None:
        sims = sims.copy()
        sims[exclude_idx] = -np.inf
    top = np.argpartition(-sims, k)[:k]
    top = top[np.argsort(-sims[top])]
    return [(int(i), float(sims[i])) for i in top]


def slerp(u: np.ndarray, v: np.ndarray, theta_deg: float) -> np.ndarray:
    """Rotate u toward v by angle theta (degrees), on the unit sphere.

    Returns a unit vector in the plane spanned by (u, v) at angle theta from u.
    """
    u = u / (np.linalg.norm(u) + 1e-12)
    v = v / (np.linalg.norm(v) + 1e-12)
    cos_uv = float(np.clip(np.dot(u, v), -1.0, 1.0))
    omega = np.arccos(cos_uv)
    if omega < 1e-6:
        return u.copy()
    # Orthonormalize v against u.
    tangent = v - cos_uv * u
    tangent = tangent / (np.linalg.norm(tangent) + 1e-12)
    theta = np.deg2rad(theta_deg)
    return np.cos(theta) * u + np.sin(theta) * tangent


def mode_pole(data: dict, model: str, mode_row: pd.Series) -> np.ndarray | None:
    """Average of unit vectors of the mode's listed members."""
    unit_mat = data["unit"][model]
    names = data["embeds"][model]["names"]
    name_index = {n: i for i, n in enumerate(names)}
    idxs = [name_index[m] for m in mode_row["members"] if m in name_index]
    if not idxs:
        return None
    pole = unit_mat[idxs].mean(axis=0)
    pole /= np.linalg.norm(pole) + 1e-12
    return pole


# ---------- UI ----------


st.set_page_config(page_title="Epicure UI", page_icon="🍃", layout="wide")

st.title("Epicure — sibling food embeddings")
st.caption(
    "Interactive reimplementation of operators from Radzikowski & Chen (arXiv:2605.22391). "
    "Three Metapath2Vec siblings differ only in their walk schema. "
    "**cooc** = recipe context, **chem** = chemistry only, **core** = mix with 10× I–I injection."
)

data = load_data()
all_names = sorted(data["vocab"]["name"].tolist())
RO = data["ro"]

LANG = st.sidebar.radio(
    "Limba afișată",
    ["EN + RO", "RO", "EN"],
    index=0,
    help="Cum sunt afișate numele ingredientelor. EN+RO arată ambele, RO doar românește (cu fallback la EN unde lipsește), EN doar numele canonic din paper.",
)
st.sidebar.caption(f"{len(RO)} ingrediente cu traducere RO")


def disp(name: str) -> str:
    """Format an ingredient name according to the sidebar language toggle."""
    ro = RO.get(name)
    if not ro:
        return name
    if LANG == "RO":
        return ro
    if LANG == "EN" or ro == name:
        return name
    return f"{name} ({ro})"


def disp_list(names) -> list[str]:
    return [disp(n) for n in names]

tab_match, tab_pair, tab_slerp, tab_modes, tab_viz = st.tabs(
    ["🧑‍🍳 Match finder", "🤝 Pairings", "🧭 SLERP direction", "🗺️ Mode atlas", "📊 2D projection"]
)


# ---------- Tab 0: Match finder ----------

with tab_match:
    st.subheader("What completes this combo?")
    st.markdown(
        "Pick the ingredients you already have. The app builds the centroid of their vectors "
        "and ranks every other ingredient by cosine to that centroid — the ones that best "
        "round out the combo."
    )

    c1, c2, c3 = st.columns([2, 1, 1])
    inputs = c1.multiselect(
        "Your ingredients",
        all_names,
        default=["chicken", "lemon", "thyme"] if all(x in all_names for x in ["chicken", "lemon", "thyme"]) else all_names[:3],
        key="match_inputs",
        format_func=disp,
    )
    model = c2.selectbox(
        "Model",
        MODELS,
        index=0,
        key="match_model",
        help="cooc = recipe companions (best for 'what would I add'). chem = chemical peers. core = mix.",
    )
    k = c3.slider("Top K", 5, 30, 15, key="match_k")

    if not inputs:
        st.info("Pick at least one ingredient.")
    else:
        unit_mat = data["unit"][model]
        names = data["embeds"][model]["names"]
        name_index = {n: i for i, n in enumerate(names)}
        idxs = [name_index[n] for n in inputs if n in name_index]
        missing = [n for n in inputs if n not in name_index]
        if missing:
            st.warning(f"Not in `{model}` vocab: {', '.join(missing)}")
        if not idxs:
            st.error("None of your ingredients are in this model's vocab.")
        else:
            centroid = unit_mat[idxs].mean(axis=0)
            centroid /= np.linalg.norm(centroid) + 1e-12
            sims = unit_mat @ centroid
            sims[idxs] = -np.inf  # exclude inputs
            top = np.argpartition(-sims, k)[:k]
            top = top[np.argsort(-sims[top])]
            ranked = pd.DataFrame(
                [
                    {"rank": r + 1, "ingredient": disp(names[i]), "cosine": round(float(sims[i]), 3)}
                    for r, i in enumerate(top)
                ]
            )

            left, right = st.columns([2, 1])
            with left:
                st.markdown(f"**Best matches to complete: {' + '.join(disp_list(inputs))}**")
                st.dataframe(ranked, hide_index=True, use_container_width=True, height=560)
            with right:
                st.markdown("**Combo signature**")
                st.caption(
                    f"Centroid built from {len(idxs)} ingredient vectors in the `{model}` "
                    f"embedding (300-D). Each cosine is the unit-sphere similarity between "
                    f"the candidate and that centroid."
                )
                # Internal cohesion: how tight is the combo itself?
                pairwise = unit_mat[idxs] @ unit_mat[idxs].T
                mask = ~np.eye(len(idxs), dtype=bool)
                if mask.any():
                    cohesion = float(pairwise[mask].mean())
                    st.metric("Combo cohesion (mean pairwise cos)", f"{cohesion:.3f}")
                else:
                    st.metric("Combo cohesion", "n/a (single ingredient)")


# ---------- Tab 1: Pairings ----------

with tab_pair:
    st.subheader("Top-K cosine neighbours across all three siblings")
    st.markdown(
        "Pick an ingredient. Each sibling answers a different question — `cooc` returns "
        "recipe companions, `chem` returns chemical peers, `core` is the blended view."
    )

    col1, col2 = st.columns([3, 1])
    seed = col1.selectbox(
        "Seed ingredient",
        all_names,
        index=all_names.index("chicken") if "chicken" in all_names else 0,
        format_func=disp,
    )
    k = col2.slider("Top K", 5, 30, 12)

    cols = st.columns(3)
    for col, m in zip(cols, MODELS):
        with col:
            st.markdown(f"### `{m}`")
            st.caption(MODEL_BLURB[m])
            idx = name_to_idx(data, m, seed)
            if idx is None:
                st.warning("not in vocab")
                continue
            seed_vec = data["embeds"][m]["matrix"][idx]
            rows = top_k_neighbors(data["unit"][m], seed_vec, k=k, exclude_idx=idx)
            names = data["embeds"][m]["names"]
            st.dataframe(
                pd.DataFrame(
                    [{"neighbour": disp(names[i]), "cosine": round(s, 3)} for i, s in rows]
                ),
                hide_index=True,
                use_container_width=True,
            )


# ---------- Tab 2: SLERP ----------

with tab_slerp:
    st.subheader("SLERP — rotate a seed toward a direction")
    st.markdown(
        "θ=0° returns the seed unchanged; θ=60° drops cosine-to-seed to 0.5 and lets the "
        "target pull. Direction can be another ingredient, or the centroid of a culinary mode "
        "(emergent pole)."
    )

    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Model", MODELS, index=1, key="slerp_model")
    seed_name = c2.selectbox(
        "Seed ingredient",
        all_names,
        index=all_names.index("rice") if "rice" in all_names else 0,
        key="slerp_seed",
        format_func=disp,
    )
    target_kind = c3.radio("Target type", ["Ingredient", "Mode pole"], horizontal=True)

    target_vec = None
    target_label = ""
    target_idx_for_exclude = None
    if target_kind == "Ingredient":
        target_name = st.selectbox(
            "Target ingredient",
            all_names,
            index=all_names.index("garlic") if "garlic" in all_names else 1,
            key="slerp_target",
            format_func=disp,
        )
        tidx = name_to_idx(data, model, target_name)
        if tidx is not None:
            target_vec = data["embeds"][model]["matrix"][tidx]
            target_label = disp(target_name)
            target_idx_for_exclude = tidx
    else:
        if model in data["modes"]:
            mdf = data["modes"][model]
            options = [f"{r['mode_id']} — {r['label']}" for _, r in mdf.iterrows()]
            choice = st.selectbox("Mode pole", options, key="slerp_mode")
            chosen_id = choice.split(" — ", 1)[0]
            row = mdf[mdf["mode_id"] == chosen_id].iloc[0]
            target_vec = mode_pole(data, model, row)
            target_label = row["label"]
        else:
            st.warning(f"No mode atlas for `{model}`.")

    sidx = name_to_idx(data, model, seed_name)
    if sidx is None or target_vec is None:
        st.warning("Seed or target unavailable.")
    else:
        seed_vec = data["embeds"][model]["matrix"][sidx]
        st.markdown(f"**Seed → target:** `{disp(seed_name)}` → _{target_label}_")

        thetas = [0, 15, 30, 45, 60]
        col_set = st.columns(len(thetas))
        for col, theta in zip(col_set, thetas):
            with col:
                st.markdown(f"**θ = {theta}°**")
                rotated = slerp(seed_vec, target_vec, theta)
                rows = top_k_neighbors(data["unit"][model], rotated, k=10, exclude_idx=sidx)
                names = data["embeds"][model]["names"]
                st.dataframe(
                    pd.DataFrame(
                        [{"name": disp(names[i]), "cos": round(s, 3)} for i, s in rows]
                    ),
                    hide_index=True,
                    use_container_width=True,
                    height=380,
                )

        st.divider()
        st.markdown("**Custom θ**")
        custom_theta = st.slider("θ (degrees)", 0, 90, 30, 1, key="slerp_custom")
        rotated = slerp(seed_vec, target_vec, custom_theta)
        rows = top_k_neighbors(data["unit"][model], rotated, k=20, exclude_idx=sidx)
        names = data["embeds"][model]["names"]
        st.dataframe(
            pd.DataFrame(
                [{"name": disp(names[i]), "cosine": round(s, 3)} for i, s in rows]
            ),
            hide_index=True,
            use_container_width=True,
        )


# ---------- Tab 3: Mode atlas ----------

with tab_modes:
    st.subheader("Mode atlas — GMM-discovered culinary partitions")
    st.markdown(
        "Each row is a mode found by GMM clustering of the top-quartile members of a stabilised "
        "FastICA factor. Use the filter to slice by label or kind."
    )

    c1, c2 = st.columns([1, 4])
    model = c1.selectbox("Model", MODELS, key="mode_model")
    query = c2.text_input("Filter label / kind / member (substring, case-insensitive)", "")

    if model not in data["modes"]:
        st.warning("No mode atlas loaded for this model.")
    else:
        mdf = data["modes"][model].copy()
        if query.strip():
            q = query.lower()
            mask = (
                mdf["label"].str.lower().str.contains(q, na=False)
                | mdf["kind"].str.lower().str.contains(q, na=False)
                | mdf["members_pipe"].str.lower().str.contains(q, na=False)
            )
            mdf = mdf[mask]

        st.caption(f"{len(mdf)} modes")

        view = mdf[["mode_id", "kind", "property", "label", "n_members", "prop_z_mean"]].copy()
        view["prop_z_mean"] = view["prop_z_mean"].round(3)
        st.dataframe(view, hide_index=True, use_container_width=True, height=420)

        if len(mdf) > 0:
            sel = st.selectbox(
                "Inspect mode",
                [f"{r['mode_id']} — {r['label']}" for _, r in mdf.iterrows()],
                key="mode_inspect",
            )
            chosen_id = sel.split(" — ", 1)[0]
            row = data["modes"][model][data["modes"][model]["mode_id"] == chosen_id].iloc[0]
            st.markdown(f"**{row['label']}** — `{row['kind']}` · n={row['n_members']} · z={row['prop_z_mean']:.3f}")
            members = [m for m in row["members"] if m]
            st.write(", ".join(disp_list(members)))


# ---------- Tab 4: 2D projection ----------


@st.cache_resource(show_spinner="Projecting to 2D…")
def project_2d(model: str, method: str) -> np.ndarray:
    X = data["unit"][model]
    if method == "PCA":
        return PCA(n_components=2, random_state=0).fit_transform(X)
    import umap  # type: ignore
    return umap.UMAP(n_components=2, metric="cosine", random_state=0, n_neighbors=25, min_dist=0.1).fit_transform(X)


with tab_viz:
    st.subheader("2D projection of the ingredient cloud")

    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Model", MODELS, index=1, key="viz_model")
    method = c2.radio("Projection", ["PCA", "UMAP"], horizontal=True)
    color_mode = c3.radio("Colour by", ["none", "cosine to mode pole", "cosine to ingredient"], horizontal=False)

    coords = project_2d(model, method)
    names = data["embeds"][model]["names"]
    df_plot = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "name": disp_list(names)})

    color_arg = None
    color_label = None
    if color_mode == "cosine to mode pole" and model in data["modes"]:
        mdf = data["modes"][model]
        choice = st.selectbox(
            "Mode pole",
            [f"{r['mode_id']} — {r['label']}" for _, r in mdf.iterrows()],
            key="viz_mode_pole",
        )
        chosen_id = choice.split(" — ", 1)[0]
        row = mdf[mdf["mode_id"] == chosen_id].iloc[0]
        pole = mode_pole(data, model, row)
        if pole is not None:
            df_plot["cosine"] = data["unit"][model] @ pole
            color_arg = "cosine"
            color_label = f"cos → {row['label']}"
    elif color_mode == "cosine to ingredient":
        ref = st.selectbox("Reference ingredient", all_names, key="viz_ref", format_func=disp)
        idx = name_to_idx(data, model, ref)
        if idx is not None:
            df_plot["cosine"] = data["unit"][model] @ data["unit"][model][idx]
            color_arg = "cosine"
            color_label = f"cos → {disp(ref)}"

    fig = px.scatter(
        df_plot,
        x="x",
        y="y",
        hover_name="name",
        color=color_arg,
        color_continuous_scale="Viridis" if color_arg else None,
        labels={"cosine": color_label} if color_label else None,
        opacity=0.85,
        height=720,
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(xaxis_title="", yaxis_title="", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"{len(names)} ingredients projected via {method} on `{model}` embeddings. "
        "Hover for names; zoom/pan with the toolbar."
    )
