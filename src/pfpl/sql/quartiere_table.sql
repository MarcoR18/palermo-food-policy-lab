-- Indicators per quartiere plus a city row (quartiere_id = 'city'), in one
-- GROUPING SETS query. Fresh-food outlets count in the city row only when they
-- fall inside a quartiere (as in the dashboard); food-aid points and schools
-- count in the city row also when they are outside every quartiere.
-- Input: sections, points(layer, pid, ...), point_quartiere, schools(pid, level,
-- pupils_primary, pupils_tempo_pieno, canteen_space).
CREATE OR REPLACE TABLE quartiere_table AS
WITH pop AS (
    SELECT quartiere_id, sum(pop_total) AS pop_total, count(*) AS n_sections
    FROM sections
    GROUP BY GROUPING SETS ((quartiere_id), ())
),
pts AS (
    SELECT pq.layer, pq.quartiere_id,
           s.level, s.pupils_primary, s.pupils_tempo_pieno, s.canteen_space
    FROM point_quartiere pq
    LEFT JOIN schools s ON pq.layer = 'schools' AND s.pid = pq.pid
),
agg AS (
    SELECT quartiere_id, grouping(quartiere_id) AS is_city,
        count(*) FILTER (WHERE layer = 'fresh_osm' AND quartiere_id IS NOT NULL)
            AS n_fresh_osm,
        count(*) FILTER (WHERE layer = 'fresh_overture_only' AND quartiere_id IS NOT NULL)
            AS n_fresh_overture_only,
        count(*) FILTER (WHERE layer = 'aid_parcels') AS n_aid_parcels,
        count(*) FILTER (WHERE layer = 'aid_meals') AS n_aid_meals,
        count(*) FILTER (WHERE level = 'primaria') AS n_primary_schools,
        coalesce(sum(pupils_primary) FILTER (WHERE level = 'primaria'), 0)
            AS pupils_primary,
        sum(pupils_tempo_pieno) FILTER (WHERE level = 'primaria')
            / nullif(sum(pupils_primary) FILTER (WHERE level = 'primaria'), 0)
            AS share_tempo_pieno,
        coalesce(sum(pupils_primary) FILTER (WHERE level = 'primaria' AND canteen_space), 0)
            / nullif(sum(pupils_primary) FILTER (WHERE level = 'primaria'
                                                   AND canteen_space IS NOT NULL), 0)
            AS share_pupils_canteen_space,
        coalesce(sum(pupils_primary) FILTER (WHERE level = 'primaria'
                                               AND canteen_space IS NULL), 0)
            AS pupils_primary_canteen_unknown,
        count(*) FILTER (WHERE level = 'infanzia') AS n_infanzia_schools,
        avg(canteen_space::INTEGER) FILTER (WHERE level = 'infanzia')
            AS share_infanzia_canteen_space
    FROM pts
    GROUP BY GROUPING SETS ((quartiere_id), ())
)
SELECT CASE WHEN p.quartiere_id IS NULL THEN 'city' ELSE p.quartiere_id END AS quartiere_id,
       p.pop_total, p.n_sections,
       coalesce(a.n_fresh_osm, 0) AS n_fresh_osm,
       coalesce(a.n_fresh_overture_only, 0) AS n_fresh_overture_only,
       1000.0 * coalesce(a.n_fresh_osm, 0) / p.pop_total AS fresh_per_1000_osm_only,
       coalesce(a.n_aid_parcels, 0) AS n_aid_parcels,
       coalesce(a.n_aid_meals, 0) AS n_aid_meals,
       10000.0 * (coalesce(a.n_aid_parcels, 0) + coalesce(a.n_aid_meals, 0)) / p.pop_total
           AS aid_per_10k,
       coalesce(a.n_primary_schools, 0) AS n_primary_schools,
       coalesce(a.pupils_primary, 0) AS pupils_primary,
       a.share_tempo_pieno, a.share_pupils_canteen_space,
       coalesce(a.pupils_primary_canteen_unknown, 0) AS pupils_primary_canteen_unknown,
       coalesce(a.n_infanzia_schools, 0) AS n_infanzia_schools,
       a.share_infanzia_canteen_space
FROM pop p
LEFT JOIN agg a
       ON (p.quartiere_id = a.quartiere_id AND a.is_city = 0)
       OR (p.quartiere_id IS NULL AND a.is_city = 1)
ORDER BY p.quartiere_id NULLS LAST;
