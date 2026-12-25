# address_handler.py
import re
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, box
from shapely.ops import unary_union


def vul_gaten_van_polygoon(geom):
    if geom is None or geom.is_empty:
        return geom
    if geom.geom_type == 'Polygon':
        return Polygon(geom.exterior)
    elif geom.geom_type == 'MultiPolygon':
        solide_delen = [Polygon(p.exterior) for p in geom.geoms]
        return MultiPolygon(solide_delen)
    return geom


def veilige_convex_hull_per_part(geom):
    if geom is None or geom.is_empty:
        return geom
    if geom.geom_type == 'Polygon':
        return geom.convex_hull
    elif geom.geom_type == 'MultiPolygon':
        hulls = [p.convex_hull for p in geom.geoms]
        return unary_union(hulls)
    return geom.convex_hull


def sorteer_huisnummer(val):
    val_str = str(val).strip()
    match = re.search(r'\d+', val_str)
    if match:
        nummer_deel = int(match.group())
        rest_deel = val_str[match.end():].strip().lower()
        return (0, nummer_deel, rest_deel, val_str)
    return (1, 0, val_str.lower(), val_str)


def formatteer_huisnummers(huisnummers):
    if not huisnummers:
        return None
    gesorteerde_invoer = sorted(huisnummers, key=sorteer_huisnummer)
    pure_nums = []
    suffix_dict = {}
    other_vals = []

    for h in gesorteerde_invoer:
        h_str = str(h).strip()
        match = re.match(r'^(\d+)([A-Za-z]+)?$', h_str)
        if match:
            num = int(match.group(1))
            suffix = match.group(2)
            if not suffix:
                pure_nums.append(num)
            else:
                suffix_dict.setdefault(num, []).append(suffix.upper())
        else:
            other_vals.append(h_str)

    result_parts = []
    if pure_nums:
        num_ints = sorted(set(pure_nums))
        if num_ints:
            chunks = []
            current_chunk = [num_ints[0]]
            step = (
                num_ints[1] - num_ints[0]
                if len(num_ints) > 1 and (num_ints[1] - num_ints[0]) in (1, 2)
                else 1
            )

            for i in range(1, len(num_ints)):
                expected = current_chunk[-1] + step
                if num_ints[i] == expected:
                    current_chunk.append(num_ints[i])
                else:
                    chunks.append(current_chunk)
                    current_chunk = [num_ints[i]]
                    if i < len(num_ints) - 1:
                        s_cand = num_ints[i + 1] - num_ints[i]
                        step = s_cand if s_cand in (1, 2) else 1
            chunks.append(current_chunk)

            for chunk in chunks:
                if len(chunk) > 1:
                    result_parts.append(f"{chunk[0]}-{chunk[-1]}")
                elif len(chunk) == 1:
                    result_parts.append(str(chunk[0]))

    for num in sorted(suffix_dict.keys()):
        suffixes = sorted(set(suffix_dict[num]))
        if len(suffixes) > 1:
            is_seq = all(ord(suffixes[i + 1]) - ord(suffixes[i]) == 1 for i in range(len(suffixes) - 1))
            if is_seq:
                result_parts.append(f"{num}{suffixes[0]}-{num}{suffixes[-1]}")
            else:
                result_parts.append(";".join([f"{num}{s}" for s in suffixes]))
        else:
            result_parts.append(f"{num}{suffixes[0]}")

    if other_vals:
        result_parts.extend(other_vals)

    return "; ".join(result_parts) if result_parts else "; ".join(map(str, huisnummers))


def _is_leeg(val):
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    tekst = str(val).strip()
    return not tekst or tekst.lower() in {"nan", "none", "nat", "<na>"}


def _splits_units(val):
    if _is_leeg(val):
        return []
    tekst = str(val).strip()
    parts = []
    for deel in re.split(r"[;,]", tekst):
        d = deel.strip()
        if not d:
            continue
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", d)
        if m:
            start, einde = int(m.group(1)), int(m.group(2))
            if 0 <= einde - start <= 50:
                step = 2 if (start % 2 == einde % 2 and einde - start >= 2) else 1
                for n in range(start, einde + 1, step):
                    parts.append(str(n))
                continue
        parts.append(d)
    return parts


def _normaliseer_adres_kolommen(df):
    out = df.copy()
    for col in ("addr:street", "addr:housenumber", "addr:unit", "addr:flats"):
        if col not in out.columns:
            out[col] = ""
        else:
            out[col] = (
                out[col]
                .astype(str)
                .str.strip()
                .replace({"nan": "", "None": "", "NAT": "", "<NA>": ""})
            )
    return out


def _is_monstrueuze_reeks(hns_sorted, formatted):
    if len(hns_sorted) >= 5:
        return True
    if not formatted:
        return False
    # Meerdere samengeplakte deelreeksen of gemengde scheidingstekens
    if formatted.count(";") >= 2 or formatted.count("-") >= 2:
        return True
    # Gemengde even/oneven pure getallen in één bundel (bv. 20, 22, 23, 24, 26)
    pure = [int(h) for h in hns_sorted if re.fullmatch(r"\d+", str(h).strip())]
    if len(pure) >= 3:
        parities = {n % 2 for n in pure}
        if len(parities) > 1:
            return True
    return False


def groepeer_huisnummers_per_gebouw_straat(df_adressen, sorteer_huisnummer):
    """
    Groepeert huisnummers per (orig_index, addr:street) met de OSM-reeksnotatie,
    maar vangt rommelige/gemengde reeksen af voor JOSM-review.
    """
    if df_adressen.empty:
        return []

    werk = df_adressen.copy()
    werk["addr:housenumber"] = werk["addr:housenumber"].astype(str).str.strip()
    werk["addr:street"] = werk["addr:street"].astype(str).str.strip()
    werk = werk[werk["addr:housenumber"] != ""]

    groepen = []
    for (orig_idx, street), grp in werk.groupby(
        ["orig_index", "addr:street"], sort=False
    ):
        hns = list(dict.fromkeys(grp["addr:housenumber"].tolist()))
        hns_sorted = sorted(hns, key=sorteer_huisnummer)
        formatted = formatteer_huisnummers(hns_sorted)
        if not formatted:
            continue

        if _is_monstrueuze_reeks(hns_sorted, formatted):
            # Liever expliciete losse waarden dan een misleidende samenvatting
            hn_waarde = ";".join(hns_sorted)
            review_flag = True
        else:
            hn_waarde = formatted
            review_flag = False

        groepen.append(
            {
                "orig_index": orig_idx,
                "addr:street": street,
                "addr:housenumber": hn_waarde,
                "addr:unit": None,
                "addr:flats": None,
                "has_unit": False,
                "needs_review": review_flag,
            }
        )

    groepen.sort(key=lambda r: (str(r["orig_index"]), r["addr:street"]))
    return groepen


def koppel_adressen_grb(gdf_poly, sub_addr):
    """Stap 1: puur ruimtelijk koppelen van GRB-adressen aan gebouwpolygonen."""
    cols = [
        "addr_idx",
        "orig_index",
        "OIDN",
        "poly_area",
        "match_bron",
        "addr:street",
        "addr:housenumber",
        "addr:unit",
    ]
    if sub_addr.empty or gdf_poly.empty:
        return pd.DataFrame(columns=cols)

    proj_poly = gdf_poly.copy()
    proj_poly["orig_index"] = proj_poly.index
    proj_poly["poly_area"] = proj_poly.geometry.area

    poly_bbox = box(*proj_poly.total_bounds)
    proj_addr = sub_addr[sub_addr.geometry.intersects(poly_bbox)].copy()
    if proj_addr.empty:
        return pd.DataFrame(columns=cols)

    proj_addr = _normaliseer_adres_kolommen(proj_addr)
    matches = []

    # 1. Directe intersects
    intersect_join = gpd.sjoin(proj_addr, proj_poly, how="inner", predicate="intersects")
    if not intersect_join.empty:
        df_int = intersect_join.reset_index().rename(columns={"index": "addr_idx"})
        df_int["match_bron"] = "intersects"
        df_int = df_int.drop_duplicates(subset=["addr_idx", "orig_index"], keep="first")
        matches.append(df_int)

    matched_addr_ids = set(matches[0]["addr_idx"]) if matches else set()
    matched_poly_ids = set(matches[0]["orig_index"]) if matches else set()

    # 2. Gaten dichten
    unmatched_addr = proj_addr.loc[~proj_addr.index.isin(matched_addr_ids)].copy()
    lege_gebouwen = proj_poly.loc[~proj_poly["orig_index"].isin(matched_poly_ids)].copy()
    if not unmatched_addr.empty and not lege_gebouwen.empty:
        dichte_gebouwen = lege_gebouwen.copy()
        dichte_gebouwen["geometry"] = dichte_gebouwen["geometry"].apply(vul_gaten_van_polygoon)
        hole_join = gpd.sjoin(unmatched_addr, dichte_gebouwen, how="inner", predicate="intersects")
        if not hole_join.empty:
            df_hole = hole_join.reset_index().rename(columns={"index": "addr_idx"})
            df_hole["match_bron"] = "hole"
            df_hole = df_hole.sort_values(by="poly_area", ascending=False)
            df_hole = df_hole.drop_duplicates(subset=["addr_idx"], keep="first")
            matches.append(df_hole)
            matched_addr_ids.update(df_hole["addr_idx"])
            matched_poly_ids.update(df_hole["orig_index"])

    # 3. Nabijheid (4m buffer)
    unmatched_addr = proj_addr.loc[~proj_addr.index.isin(matched_addr_ids)].copy()
    if not unmatched_addr.empty and not proj_poly.empty:
        buffered_addr = unmatched_addr.copy()
        buffered_addr["geometry"] = buffered_addr.geometry.buffer(4.0)
        nearest_join = gpd.sjoin(buffered_addr, proj_poly, how="inner", predicate="intersects")
        if not nearest_join.empty:
            df_near = nearest_join.reset_index().rename(columns={"index": "addr_idx"})
            left_geoms = unmatched_addr.loc[df_near["addr_idx"], "geometry"].to_numpy()
            right_geoms = proj_poly.loc[df_near["orig_index"], "geometry"].to_numpy()
            df_near["dist_to_poly"] = gpd.GeoSeries(left_geoms).distance(gpd.GeoSeries(right_geoms)).to_numpy()
            df_near["match_bron"] = "buffer_4m"
            df_near = df_near.sort_values(by=["dist_to_poly", "poly_area"], ascending=[True, False])
            df_near = df_near.drop_duplicates(subset=["addr_idx"], keep="first")
            matches.append(df_near)
            matched_addr_ids.update(df_near["addr_idx"])
            matched_poly_ids.update(df_near["orig_index"])

    # 4. Convex hull op resterende lege gebouwen
    unmatched_addr = proj_addr.loc[~proj_addr.index.isin(matched_addr_ids)].copy()
    lege_gebouwen = proj_poly.loc[~proj_poly["orig_index"].isin(matched_poly_ids)].copy()
    if not unmatched_addr.empty and not lege_gebouwen.empty:
        hull_gebouwen = lege_gebouwen.copy()
        hull_gebouwen["geometry"] = hull_gebouwen["geometry"].apply(veilige_convex_hull_per_part)
        hull_join = gpd.sjoin(unmatched_addr, hull_gebouwen, how="inner", predicate="intersects")
        if not hull_join.empty:
            df_hull = hull_join.reset_index().rename(columns={"index": "addr_idx"})
            df_hull["match_bron"] = "convex_hull"
            df_hull = df_hull.sort_values(by="poly_area", ascending=False)
            df_hull = df_hull.drop_duplicates(subset=["addr_idx"], keep="first")
            matches.append(df_hull)

    if not matches:
        return pd.DataFrame(columns=cols)

    koppelingen = pd.concat(matches, ignore_index=True)
    koppelingen = _normaliseer_adres_kolommen(koppelingen)
    keep_cols = [c for c in cols if c in koppelingen.columns]
    return koppelingen[keep_cols]


def filter_en_bundel_adressen(gdf_poly, koppelingen, gdf_wsm=None, existing_osm_addresses=None):
    """Stap 2: filtering, gescheiden unit/reeks-verwerking en OIDN-bundeling."""
    extra_address_nodes = []
    gekoppeld = gdf_poly.copy()
    gekoppeld["addr:street"] = None
    gekoppeld["addr:housenumber"] = None
    gekoppeld["addr:unit"] = None
    gekoppeld["addr:flats"] = None

    if koppelingen is None or koppelingen.empty:
        return gekoppeld, extra_address_nodes

    df = _normaliseer_adres_kolommen(koppelingen)
    df = df[(df["addr:street"] != "") & (df["addr:housenumber"] != "")].copy()
    if df.empty:
        return gekoppeld, extra_address_nodes

    # Flow A: adressen met unit/bus -> addr:unit alleen behouden bij meerdere gebouwen
    met_unit = df[df["addr:unit"] != ""].copy()
    # Flow B: adressen zonder unit -> groeperen per (orig_index, street)
    zonder_unit = df[df["addr:unit"] == ""].copy()

    unit_rows_met_unit = []
    unit_rows_zonder_unit = []
    unit_hn_keys_per_poly = set()

    if not met_unit.empty:
        polys_per_adres = met_unit.groupby(
            ["addr:street", "addr:housenumber"]
        )["orig_index"].nunique()

        for (orig_idx, street, hn), grp in met_unit.groupby(
            ["orig_index", "addr:street", "addr:housenumber"], sort=False
        ):
            units = sorted(set(grp["addr:unit"].unique().tolist()), key=sorteer_huisnummer)
            meerdere_gebouwen = polys_per_adres.get((street, hn), 1) > 1
            unit_val = units[0] if (meerdere_gebouwen and len(units) == 1) else None

            if unit_val is not None:
                unit_rows_met_unit.append(
                    {
                        "orig_index": orig_idx,
                        "addr:street": street,
                        "addr:housenumber": hn,
                        "addr:unit": unit_val,
                        "addr:flats": None,
                        "has_unit": True,
                    }
                )
            else:
                unit_rows_zonder_unit.append(
                    {
                        "orig_index": orig_idx,
                        "addr:street": street,
                        "addr:housenumber": hn,
                    }
                )
            unit_hn_keys_per_poly.add((orig_idx, street, hn))

    df_units = pd.DataFrame(unit_rows_met_unit)

    # --- Flow B: reeksen zonder unit + gestripte units groeperen per (orig_index, street) ---
    if not zonder_unit.empty:
        zonder_unit = zonder_unit[
            ~zonder_unit.apply(
                lambda r: (r["orig_index"], r["addr:street"], r["addr:housenumber"]) in unit_hn_keys_per_poly,
                axis=1,
            )
        ].copy()

    delen_zonder_unit = []
    if not zonder_unit.empty:
        delen_zonder_unit.append(zonder_unit[["orig_index", "addr:street", "addr:housenumber"]])
    if unit_rows_zonder_unit:
        delen_zonder_unit.append(pd.DataFrame(unit_rows_zonder_unit))

    if delen_zonder_unit:
        te_groeperen = pd.concat(delen_zonder_unit, ignore_index=True)
        reeks_rows = groepeer_huisnummers_per_gebouw_straat(te_groeperen, sorteer_huisnummer)
        df_reeks = pd.DataFrame(reeks_rows)
    else:
        df_reeks = pd.DataFrame()

    # Dubbele huisnummers *zonder* unit over meerdere gebouwen: 1 kandidaat behouden
    if not df_reeks.empty:
        poly_meta = gdf_poly.copy()
        poly_meta["orig_index"] = poly_meta.index
        poly_meta["poly_area"] = poly_meta.geometry.area
        if gdf_wsm is not None and not gdf_wsm.empty:
            wgm_union = gdf_wsm.geometry.union_all()
            poly_meta["dist_to_street"] = poly_meta.geometry.distance(wgm_union)
        else:
            poly_meta["dist_to_street"] = 0.0

        df_reeks = df_reeks.merge(
            poly_meta[["orig_index", "poly_area", "dist_to_street"]],
            on="orig_index",
            how="left",
        )

        unit_keys = set()
        if not df_units.empty:
            for _, r in df_units.iterrows():
                unit_keys.add((r["addr:street"], r["addr:housenumber"]))

        keep_mask = []
        seen_keys = set()
        df_reeks_sorted = df_reeks.sort_values(
            by=["poly_area", "dist_to_street", "orig_index"],
            ascending=[False, True, True],
        )
        for _, r in df_reeks_sorted.iterrows():
            key = (r["addr:street"], r["addr:housenumber"])
            if key in unit_keys:
                keep_mask.append(True)
                continue
            if key in seen_keys:
                keep_mask.append(False)
            else:
                seen_keys.add(key)
                keep_mask.append(True)

        df_reeks = df_reeks_sorted[keep_mask].drop(
            columns=["poly_area", "dist_to_street"], errors="ignore"
        )

    samengevoegd = (
        pd.concat([df_units, df_reeks], ignore_index=True)
        if not (df_units.empty and df_reeks.empty)
        else pd.DataFrame()
    )
    if samengevoegd.empty:
        return gekoppeld, extra_address_nodes

    per_poly = {}
    for orig_idx, grp in samengevoegd.groupby("orig_index", sort=False):
        grp = grp.sort_values(by=["has_unit", "addr:street"], ascending=[False, True]).reset_index(drop=True)
        entry = {}
        for i, r in grp.iterrows():
            prefix = "addr" if i == 0 else f"addr:{i + 1}"
            entry[f"{prefix}:street"] = r["addr:street"]
            entry[f"{prefix}:housenumber"] = r["addr:housenumber"]
            if not _is_leeg(r.get("addr:unit")):
                entry[f"{prefix}:unit"] = r["addr:unit"]
            if not _is_leeg(r.get("addr:flats")):
                entry[f"{prefix}:flats"] = r["addr:flats"]
        per_poly[orig_idx] = entry

    for orig_idx, tags in per_poly.items():
        if orig_idx in gekoppeld.index:
            for k, v in tags.items():
                if k not in gekoppeld.columns:
                    gekoppeld[k] = None
                gekoppeld.at[orig_idx, k] = v

    # Bundeling per OIDN zonder addr:unit te verliezen bij multi-gebouw
    if "OIDN" in gekoppeld.columns:
        heeft_adres = (
            gekoppeld["addr:street"].notna()
            & (gekoppeld["addr:street"].astype(str).str.strip() != "")
        )
        zonder = gekoppeld[~heeft_adres].copy()
        met = gekoppeld[heeft_adres].copy()

        oidn_rows = []
        for _, grp in met.groupby("OIDN", sort=False):
            rows = list(grp.iterrows())
            base_idx, base = rows[0][0], rows[0][1].copy()

            units_per_adres = {}
            for _, r in rows:
                pairs = [("addr:street", "addr:housenumber", "addr:unit", "addr:flats")]
                for k in r.index:
                    m = re.match(r"^(addr:\d+):street$", str(k))
                    if m:
                        p = m.group(1)
                        pairs.append((f"{p}:street", f"{p}:housenumber", f"{p}:unit", f"{p}:flats"))

                for s_col, h_col, u_col, f_col in pairs:
                    s_val, h_val = r.get(s_col), r.get(h_col)
                    if not _is_leeg(s_val) and not _is_leeg(h_val):
                        key = (str(s_val).strip(), str(h_val).strip())
                        units_per_adres.setdefault(key, [])
                        for u in _splits_units(r.get(u_col)) + _splits_units(r.get(f_col)):
                            if u not in units_per_adres[key]:
                                units_per_adres[key].append(u)

            def _pas_unit_of_flats_toe(target, prefix_base, key):
                u_list = sorted(set(units_per_adres.get(key, [])), key=sorteer_huisnummer)
                u_key = f"{prefix_base}:unit"
                f_key = f"{prefix_base}:flats"
                if len(u_list) == 1:
                    target[u_key] = u_list[0]
                    target[f_key] = None
                else:
                    target[u_key] = None
                    target[f_key] = None  # voorlopig geen addr:flats genereren

            base_key = (
                str(base.get("addr:street", "")).strip(),
                str(base.get("addr:housenumber", "")).strip(),
            )
            _pas_unit_of_flats_toe(base, "addr", base_key)

            bestaande_prefixes = {
                int(m.group(1))
                for k in base.index
                if (m := re.match(r"^addr:(\d+):street$", str(k)))
            }
            next_n = max(bestaande_prefixes, default=1) + 1
            geziene_keys = {base_key}

            for _, r in rows[1:]:
                s_val, h_val = r.get("addr:street"), r.get("addr:housenumber")
                if _is_leeg(s_val) or _is_leeg(h_val):
                    continue
                key = (str(s_val).strip(), str(h_val).strip())
                if key in geziene_keys:
                    continue
                geziene_keys.add(key)

                prefix = f"addr:{next_n}"
                base[f"{prefix}:street"] = key[0]
                base[f"{prefix}:housenumber"] = key[1]
                _pas_unit_of_flats_toe(base, prefix, key)
                next_n += 1

            oidn_rows.append((base_idx, base))

        if oidn_rows:
            oidn_df = pd.DataFrame(
                [row for _, row in oidn_rows],
                index=[idx for idx, _ in oidn_rows],
            )
            gekoppeld = pd.concat([zonder, oidn_df], axis=0)
            gekoppeld = gpd.GeoDataFrame(gekoppeld, geometry="geometry", crs=gdf_poly.crs)

    return gekoppeld.sort_index(), extra_address_nodes
