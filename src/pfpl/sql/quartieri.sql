-- Quartiere polygons: census sections dissolved by quartiere, holes filled.
-- Same rule as pfpl.dashboard.quartieri_polygons: union, close slivers with a
-- +0.5 m / -0.5 m buffer, then keep only the exterior ring of every part
-- (unpopulated sections inside a quartiere would otherwise leave holes).
-- Input: sections(sez_id, quartiere_id, pop_total, geom), metric CRS.
CREATE OR REPLACE TABLE quartieri AS
WITH dissolved AS (
    SELECT quartiere_id,
           ST_Buffer(ST_Buffer(ST_Union_Agg(geom), 0.5, 16), -0.5, 16) AS geom
    FROM sections
    GROUP BY quartiere_id
),
parts AS (
    SELECT quartiere_id, unnest(ST_Dump(geom)) AS part
    FROM dissolved
)
SELECT quartiere_id,
       ST_Union_Agg(ST_MakePolygon(ST_ExteriorRing(part.geom))) AS geom
FROM parts
WHERE ST_GeometryType(part.geom) = 'POLYGON'
GROUP BY quartiere_id;
