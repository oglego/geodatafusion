WITH c AS (SELECT ST_Buffer(ST_GeomFromText($1), $2) AS geom)
SELECT ST_IsEmpty(geom) AS is_empty,
       ST_Area(geom) AS area,
       ST_GeometryType(geom) = $3 AS type_matches
FROM c