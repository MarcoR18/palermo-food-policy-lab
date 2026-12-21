-- Quartiere of every point, for all point layers at once.
-- Input: points(layer, pid, max_snap_m, geom); geom may be NULL (not located).
-- 1. A point inside (or on the edge of) a quartiere goes to it; a point on the
--    boundary of two quartieri goes to the first one by id, counted once.
-- 2. A point outside every quartiere but within max_snap_m of one goes to the
--    nearest (schools geocoded on a boundary street). Other points get NULL and
--    count only in the city row.
CREATE OR REPLACE TABLE point_quartiere AS
WITH inside AS (
    SELECT p.layer, p.pid, q.quartiere_id
    FROM points p
    JOIN quartieri q ON ST_Intersects(p.geom, q.geom)
    QUALIFY row_number() OVER (PARTITION BY p.layer, p.pid ORDER BY q.quartiere_id) = 1
),
snapped AS (
    SELECT p.layer, p.pid, q.quartiere_id
    FROM points p
    JOIN quartieri q ON ST_DWithin(p.geom, q.geom, p.max_snap_m)
    WHERE p.max_snap_m > 0
      AND NOT EXISTS (SELECT 1 FROM inside i WHERE i.layer = p.layer AND i.pid = p.pid)
    QUALIFY row_number() OVER (PARTITION BY p.layer, p.pid
                               ORDER BY ST_Distance(p.geom, q.geom), q.quartiere_id) = 1
)
SELECT p.layer, p.pid, coalesce(i.quartiere_id, s.quartiere_id) AS quartiere_id
FROM points p
LEFT JOIN inside i USING (layer, pid)
LEFT JOIN snapped s USING (layer, pid);
