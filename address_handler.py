# address_handler.py
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, box
from shapely.ops import unary_union
import re
import gc

# Normalisatiehelper voor huisnummers
def normaliseer_hn(hn):
    if not hn: return ""
    return re.sub(r'[^a-z0-9]', '', str(hn).lower())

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
    else:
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
                if num not in suffix_dict:
                    suffix_dict[num] = []
                suffix_dict[num].append(suffix.upper())
        else:
            other_vals.append(h_str)

    result_parts = []
    if pure_nums:
        num_ints = sorted(list(set(pure_nums)))
        if num_ints:
            chunks = []
            current_chunk = [num_ints[0]]
            step = num_ints[1] - num_ints[0] if len(num_ints) > 1 and (num_ints[1] - num_ints[0]) in (1, 2) else 1

            for i in range(1, len(num_ints)):
                expected = current_chunk[-1] + step
                if num_ints[i] == expected:
                    current_chunk.append(num_ints[i])
                else:
                    chunks.append(current_chunk)
                    current_chunk = [num_ints[i]]
                    if i < len(num_ints) - 1:
                        s_cand = num_ints[i+1] - num_ints[i]
                        step = s_cand if s_cand in (1, 2) else 1
            chunks.append(current_chunk)

            for chunk in chunks:
                if len(chunk) > 1:
                    result_parts.append(f"{chunk[0]}-{chunk[-1]}")
                elif len(chunk) == 1:
                    result_parts.append(str(chunk[0]))

    for num in sorted(suffix_dict.keys()):
        suffixes = sorted(list(set(suffix_dict[num])))
        if len(suffixes) > 1:
            is_seq = all(ord(suffixes[i+1]) - ord(suffixes[i]) == 1 for i in range(len(suffixes)-1))
            if is_seq:
                result_parts.append(f"{num}{suffixes[0]}-{num}{suffixes[-1]}")
            else:
                result_parts.append(";".join([f"{num}{s}" for s in suffixes]))
        else:
            result_parts.append(f"{num}{suffixes[0]}")

    if other_vals:
        result_parts.extend(other_vals)

    return "; ".join(result_parts) if result_parts else "; ".join(map(str, huisnummers))

def koppel_adressen(gdf_poly, sub_addr, gdf_wsm, existing_osm_addresses=None, import_loose_address_nodes=False):
    extra_address_nodes = []

    if sub_addr.empty or gdf_poly.empty:
        gekoppeld = gdf_poly.copy()
        gekoppeld['addr:street'] = None
        gekoppeld['addr:housenumber'] = None
        gekoppeld['addr:unit'] = None
        return gekoppeld, extra_address_nodes

    proj_poly = gdf_poly.copy()
    proj_poly['orig_index'] = proj_poly.index
    proj_poly['poly_area'] = proj_poly.geometry.area  # Voor snelle tie-breaking

    # --- BBOX Filtering ---
    poly_bbox = box(*proj_poly.total_bounds)
    proj_addr = sub_addr[sub_addr.geometry.intersects(poly_bbox)].copy()

    if proj_addr.empty:
        gekoppeld = proj_poly.copy()
        gekoppeld['addr:street'] = None
        gekoppeld['addr:housenumber'] = None
        gekoppeld['addr:unit'] = None
        return gekoppeld.drop(columns=['poly_area'], errors='ignore'), extra_address_nodes

    # -------------------------------------------------------------------------
    # STAP 1 t/m 4: Standaard GRB Adreskoppeling (Intersects, Gaten, Buffer, Convex Hull)
    # -------------------------------------------------------------------------
    intersect_join = gpd.sjoin(proj_addr, proj_poly, how='inner', predicate='intersects')

    # --- DEBUG PRINT VOOR STRIJDAMSTRAAT 8 ---
    if not intersect_join.empty:
        mask_strijdam = intersect_join['addr:street'].astype(str).str.contains('Strijdamstraat', case=False, na=False) & \
                        intersect_join['addr:housenumber'].astype(str).str.contains('8', na=False)
        if mask_strijdam.any():
            print("--- DEBUG STRIJDAMSTRAAT 8 IN INTERSECT JOIN ---")
            for _, match_row in intersect_join[mask_strijdam].iterrows():
                print(f"Gevonden! Straat: {match_row.get('addr:street')} | Nr: {match_row.get('addr:housenumber')} | Unit/Bus: {match_row.get('addr:unit', 'Geen')} | Polygoon OIDN: {match_row.get('OIDN')}")
    # ------------------------------------------
    if not intersect_join.empty:
        intersect_join['poly_area_val'] = proj_poly.loc[intersect_join['orig_index'], 'poly_area'].values
        intersect_join = intersect_join.sort_values(by='poly_area_val', ascending=False)

        # GEWIJZIGD: In plaats van .index.duplicated, ontdubbelen we op unieke adres-combinatie
        # (straat, huisnummer, bus) zodat coidente punten (zoals bus 1 en hoofdadres) NIET worden gewist!
        # Geef de index tijdelijk een expliciete naam, reset hem naar een kolom en ontdubbel veilig
        intersect_join.index.name = 'temp_addr_idx'
        intersect_join = intersect_join.reset_index()
        intersect_join = intersect_join.drop_duplicates(subset=['temp_addr_idx', 'orig_index'], keep='first').copy()
        intersect_join = intersect_join.set_index('temp_addr_idx')
        intersect_join = intersect_join.drop(columns=['poly_area_val'], errors='ignore')

    matched_addr_ids = set(intersect_join.index) if not intersect_join.empty else set()
    matched_poly_ids = set(intersect_join['orig_index']) if not intersect_join.empty else set()

    # Gaten dichten
    unmatched_addr = proj_addr.loc[~proj_addr.index.isin(matched_addr_ids)].copy()
    lege_gebouwen = proj_poly.loc[~proj_poly['orig_index'].isin(matched_poly_ids)].copy()
    hole_join = None
    if not unmatched_addr.empty and not lege_gebouwen.empty:
        dichte_gebouwen = lege_gebouwen.copy()
        dichte_gebouwen['geometry'] = dichte_gebouwen['geometry'].apply(vul_gaten_van_polygoon)
        hole_join = gpd.sjoin(unmatched_addr, dichte_gebouwen, how='inner', predicate='intersects')
        if not hole_join.empty:
            hole_join['poly_area_val'] = proj_poly.loc[hole_join['orig_index'], 'poly_area'].values
            hole_join = hole_join.sort_values(by='poly_area_val', ascending=False)
            hole_join = hole_join[~hole_join.index.duplicated(keep='first')].copy()
            hole_join = hole_join.drop(columns=['poly_area_val'], errors='ignore')
            matched_addr_ids.update(hole_join.index)
            matched_poly_ids.update(hole_join['orig_index'])

    # Omgekeerde nabijheid (4m buffer)
    unmatched_addr = proj_addr.loc[~proj_addr.index.isin(matched_addr_ids)].copy()
    nearest_join = None
    if not unmatched_addr.empty and not proj_poly.empty:
        buffered_addr = unmatched_addr.copy()
        buffered_addr['geometry'] = buffered_addr.geometry.buffer(4.0)
        matches = gpd.sjoin(buffered_addr, proj_poly, how='inner', predicate='intersects')
        if not matches.empty:
            left_geoms = unmatched_addr.loc[matches.index, 'geometry'].to_numpy()
            right_geoms = proj_poly.loc[matches['orig_index'], 'geometry'].to_numpy()
            matches['dist_to_poly'] = gpd.GeoSeries(left_geoms).distance(gpd.GeoSeries(right_geoms)).to_numpy()
            matches['poly_area_val'] = proj_poly.loc[matches['orig_index'], 'poly_area'].values
            matches = matches.sort_values(by=['dist_to_poly', 'poly_area_val'], ascending=[True, False])
            nearest_join = matches[~matches.index.duplicated(keep='first')].copy()
            nearest_join['geometry'] = unmatched_addr.loc[nearest_join.index, 'geometry']
            nearest_join = nearest_join.drop(columns=['dist_to_poly', 'poly_area_val', 'index_right'], errors='ignore')
            matched_addr_ids.update(nearest_join.index)
            matched_poly_ids.update(nearest_join['orig_index'])

    # Convex Hull
    unmatched_addr = proj_addr.loc[~proj_addr.index.isin(matched_addr_ids)].copy()
    lege_gebouwen = proj_poly.loc[~proj_poly['orig_index'].isin(matched_poly_ids)].copy()
    hull_join = None
    if not unmatched_addr.empty and not lege_gebouwen.empty:
        hull_gebouwen = lege_gebouwen.copy()
        hull_gebouwen['geometry'] = hull_gebouwen['geometry'].apply(veilige_convex_hull_per_part)
        hull_join = gpd.sjoin(unmatched_addr, hull_gebouwen, how='inner', predicate='intersects')
        if not hull_join.empty:
            hull_join['poly_area_val'] = proj_poly.loc[hull_join['orig_index'], 'poly_area'].values
            hull_join = hull_join.sort_values(by='poly_area_val', ascending=False)
            hull_join = hull_join[~hull_join.index.duplicated(keep='first')].copy()
            hull_join = hull_join.drop(columns=['poly_area_val'], errors='ignore')
            matched_addr_ids.update(hull_join.index)

    all_matches = [m for m in [intersect_join, hole_join, nearest_join, hull_join] if m is not None and not m.empty]
    combined_join = pd.concat(all_matches, ignore_index=True) if all_matches else gpd.GeoDataFrame()

    if combined_join.empty or 'orig_index' not in combined_join.columns:
        gekoppeld = proj_poly.copy()
        gekoppeld['addr:street'] = None
        gekoppeld['addr:housenumber'] = None
        gekoppeld['addr:unit'] = None
        return gekoppeld.drop(columns=['poly_area'], errors='ignore'), extra_address_nodes

    # Adres-aggregatie per gebouw met behoud van addr:unit
    combined_join['temp_addr_idx'] = combined_join.index.astype(str)  # <--- DIRECT HIER TOEVOEGEN
    combined_join['addr:street'] = combined_join['addr:street'].astype(str).str.strip()
    combined_join['addr:housenumber'] = combined_join['addr:housenumber'].astype(str).str.strip()
    if 'addr:unit' in combined_join.columns:
        combined_join['addr:unit'] = combined_join['addr:unit'].astype(str).str.strip()
        combined_join['addr:unit'] = combined_join['addr:unit'].replace(['nan', 'None', 'NAT'], '')
    else:
        combined_join['addr:unit'] = ''

    valid_mask = (
        (combined_join['addr:street'] != '') & (combined_join['addr:street'].str.lower() != 'nan') &
        (combined_join['addr:housenumber'] != '') & (combined_join['addr:housenumber'].str.lower() != 'nan')
    )
    filtered_join = combined_join[valid_mask]

    if filtered_join.empty:
        gekoppeld = proj_poly.copy()
        gekoppeld['addr:street'] = None
        gekoppeld['addr:housenumber'] = None
        gekoppeld['addr:unit'] = None
        return gekoppeld.drop(columns=['poly_area'], errors='ignore'), extra_address_nodes

    # Groepeer per orig_index, straat, unit ÉN temp_addr_idx zodat coidente punten gescheiden blijven
    df_street_agg = (
        filtered_join.groupby(['orig_index', 'addr:street', 'addr:unit', 'temp_addr_idx'])['addr:housenumber']
        .unique()
        .reset_index()
    )

    df_street_agg['formatted_hn'] = df_street_agg['addr:housenumber'].apply(formatteer_huisnummers)
    df_street_agg['num_count'] = df_street_agg['addr:housenumber'].apply(len)
    df_street_agg = df_street_agg.sort_values(by=['orig_index', 'num_count', 'addr:street', 'addr:unit'], ascending=[True, False, True, True])


    def maak_osm_adres_tags(group):
        res = {}
        group_sorted = group.sort_values(by='num_count', ascending=False).reset_index(drop=True)
        for i, row in group_sorted.iterrows():
            idx = i + 1
            street = str(row['addr:street']).strip()
            hn = str(row['formatted_hn']).strip()
            unit = str(row['addr:unit']).strip()

            if idx == 1:
                res['addr:street'] = street
                res['addr:housenumber'] = hn
                if unit and unit.lower() != 'nan' and unit != '':
                    res['addr:unit'] = unit
            else:
                res[f'addr:{idx}:street'] = street
                res[f'addr:{idx}:housenumber'] = hn
                if unit and unit.lower() != 'nan' and unit != '':
                    res[f'addr:{idx}:unit'] = unit
        return pd.Series(res)

    df_addr_agg = df_street_agg.groupby('orig_index').apply(maak_osm_adres_tags)
    if isinstance(df_addr_agg, pd.DataFrame):
        gekoppeld = proj_poly.join(df_addr_agg, on='orig_index')
    else:
        df_addr_wide = df_addr_agg.unstack() if isinstance(df_addr_agg.index, pd.MultiIndex) else pd.DataFrame(df_addr_agg.tolist(), index=df_addr_agg.index)
        gekoppeld = proj_poly.join(df_addr_wide, on='orig_index')

    # Zorg dat addr:unit minimaal als kolom bestaat in gekoppeld
    if 'addr:unit' not in gekoppeld.columns:
        gekoppeld['addr:unit'] = None

    # Bereken afstand tot weg voor tie-breaking
    if gdf_wsm is not None and not gdf_wsm.empty:
        wgm_union = gdf_wsm.geometry.union_all()
        gekoppeld['dist_to_street'] = gekoppeld.geometry.distance(wgm_union)
    else:
        gekoppeld['dist_to_street'] = 0.0

    # -------------------------------------------------------------------------
    # SLIMME INTEGRATIE MET EXISTING_OSM_ADDRESSES & BASISTOEKENNING
    # -------------------------------------------------------------------------
    gekoppeld = gekoppeld.sort_values(
        by=['poly_area', 'dist_to_street', 'orig_index'],
        ascending=[False, True, True]
    )

    osm_gebouw_adressen = set()
    osm_area_adressen = set()
    osm_gebouw_geoms = {}

    if isinstance(existing_osm_addresses, list):
        existing_osm_addresses = gpd.GeoDataFrame(existing_osm_addresses)

    if existing_osm_addresses is not None and hasattr(existing_osm_addresses, 'empty') and not existing_osm_addresses.empty:
        for _, osm_row in existing_osm_addresses.iterrows():
            s = str(osm_row.get('addr:street', '')).strip().lower()
            h = str(osm_row.get('addr:housenumber', '')).strip().lower()
            u = str(osm_row.get('addr:unit', '')).strip().lower()
            o_type = str(osm_row.get('osm_type', 'building')).strip().lower()
            if s and h and s != 'nan' and h != 'nan':
                key = (s, h, u if u != 'nan' else '')
                if o_type == 'area':
                    osm_area_adressen.add(key)
                else:
                    osm_gebouw_adressen.add(key)
                    if key not in osm_gebouw_geoms:
                        osm_gebouw_geoms[key] = []
                    osm_gebouw_geoms[key].append(osm_row.geometry)

    # -------------------------------------------------------------------------
    # SLIMME INTEGRATIE: Groeperen per gebouw (OIDN) met behoud van alle bussen
    # -------------------------------------------------------------------------
    unieke_gebouwen_lijst = []

    heeft_adres = gekoppeld['addr:street'].notna() & gekoppeld['addr:housenumber'].notna() & (gekoppeld['addr:street'].astype(str).str.strip() != '')
    gdf_met_adres = gekoppeld[heeft_adres].copy()
    gdf_zonder_adres = gekoppeld[~heeft_adres].copy()

    for _, row in gdf_zonder_adres.iterrows():
        unieke_gebouwen_lijst.append(row)

    def normaliseer_tekst(val):
        if pd.isna(val) or not val: return ""
        return str(val).strip().lower()

    gdf_met_adres['s_clean'] = gdf_met_adres['addr:street'].apply(normaliseer_tekst)
    gdf_met_adres['h_clean'] = gdf_met_adres['addr:housenumber'].apply(normaliseer_hn)
    gdf_met_adres['u_clean'] = gdf_met_adres['addr:unit'].apply(normaliseer_tekst) if 'addr:unit' in gdf_met_adres.columns else ""

# Per uniek gebouw (OIDN) alle gekoppelde adres-rijen bundelen
    print("CHECK VOORAF OIDN 1465088:", gdf_met_adres[gdf_met_adres['OIDN'] == 1465088][['s_clean', 'h_clean', 'u_clean']])
    for oidn, group in gdf_met_adres.groupby('OIDN'):
        geldige_groep_rows = []

        for _, row in group.iterrows():
            s_clean = row['s_clean']
            h_clean = row['h_clean']
            u_clean = row['u_clean']

            #print(f"DEBUG TOEGEKEND: Straat: {s_clean} | Nr: {h_clean} | Bus: {u_clean} toegewezen aan polygoon OIDN: {oidn}")
            geldige_groep_rows.append(row)

        if geldige_groep_rows:
            # Neem de eerste rij als basis
            base_row = geldige_groep_rows[0].copy()

            # Schoon oude addr:-kolommen op
            for col in list(base_row.index):
                if col.startswith('addr:'):
                    base_row[col] = None

            # Wijs alle adressen en bussen netjes toe aan hoofd- en nevenkolommen
            for i, g_row in enumerate(geldige_groep_rows):
                prefix = 'addr' if i == 0 else f'addr:{i+1}'
                base_row[f'{prefix}:street'] = g_row.get('addr:street')
                base_row[f'{prefix}:housenumber'] = g_row.get('addr:housenumber')

                unit_val = g_row.get('addr:unit')
                if pd.notna(unit_val) and str(unit_val).strip() != '':
                    base_row[f'{prefix}:unit'] = unit_val

            unieke_gebouwen_lijst.append(base_row)
        else:
            row_copy = group.iloc[0].copy()
            row_copy['addr:street'] = None
            row_copy['addr:housenumber'] = None
            row_copy['addr:unit'] = None
            for col in list(row_copy.index):
                if col.startswith('addr:'):
                    row_copy[col] = None
            unieke_gebouwen_lijst.append(row_copy)

    if unieke_gebouwen_lijst:
        gekoppeld = gpd.GeoDataFrame(unieke_gebouwen_lijst, crs=gekoppeld.crs)

    gekoppeld = gekoppeld.drop(columns=['poly_area', 'dist_to_street'], errors='ignore')
    gekoppeld = gekoppeld.sort_index()

    return gekoppeld, extra_address_nodes
