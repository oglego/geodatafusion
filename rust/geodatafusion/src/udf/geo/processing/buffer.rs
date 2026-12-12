use std::sync::{Arc, OnceLock};

use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::{Float64Array, new_null_array};
use arrow_schema::{DataType, FieldRef};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::scalar_doc_sections::DOC_SECTION_OTHER;
use datafusion::logical_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use geo::{Buffer as _, HasDimensions as _};
use geo_traits::to_geo::ToGeoPoint as _;
use geo_traits::{
    GeometryCollectionTrait, GeometryTrait, GeometryType as GeoTraitsType, MultiPointTrait,
};
use geoarrow_array::array::from_arrow_array;
use geoarrow_array::builder::GeometryBuilder;
use geoarrow_array::{GeoArrowArray, GeoArrowArrayAccessor, downcast_geoarrow_array};
use geoarrow_expr_geo::util::to_geo::geometry_to_geo;
use geoarrow_schema::error::GeoArrowResult;
use geoarrow_schema::{CoordType, GeoArrowType, GeometryType};

use crate::error::GeoDataFusionResult;

/// `ST_Buffer` scalar UDF implementation: creates a buffer around a geometry.
///
/// The buffer is computed in 2D with [`geo`]'s default rounded joins and end caps, so Z and M
/// values on the input are dropped. A positive distance grows the geometry outward and a negative
/// distance shrinks areal geometries inward. The `distance` argument may be a literal or a
/// column. The result is always a `Geometry`-typed column holding a `Polygon` (including
/// `POLYGON EMPTY` when nothing remains, for example a negative buffer of a point) or a
/// `MultiPolygon`.
///
/// Unlike PostGIS, the optional `quad_segs` / style-parameter arguments are not yet supported, so
/// only rounded joins and end caps with the default arc resolution are available. Point buffers
/// use 8 segments per quadrant like the PostGIS default, but the round end caps of lines use
/// slightly fewer vertices than GEOS.
///
/// Empty members (empty points, empty polygons and empty interior rings) nested inside other
/// geometries are ignored, and a geometry with nothing left to buffer yields `POLYGON EMPTY`.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct Buffer {
    signature: Signature,
    coord_type: CoordType,
}

impl Buffer {
    /// Creates a new `ST_Buffer` UDF instance with the specified output [`CoordType`].
    pub fn new(coord_type: CoordType) -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
            coord_type,
        }
    }
}

impl Default for Buffer {
    fn default() -> Self {
        Self::new(Default::default())
    }
}

static DOCUMENTATION: OnceLock<Documentation> = OnceLock::new();

impl ScalarUDFImpl for Buffer {
    fn name(&self) -> &str {
        "st_buffer"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Err(DataFusionError::Internal("return_type".to_string()))
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(return_field_impl(args, self.coord_type)?)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        Ok(buffer_impl(args, self.coord_type)?)
    }

    fn documentation(&self) -> Option<&Documentation> {
        Some(DOCUMENTATION.get_or_init(|| {
            Documentation::builder(
                DOC_SECTION_OTHER,
                "Computes a geometry covering all points within a given distance from a geometry. \
                 The buffer is computed in 2D using rounded joins and end caps, so Z and M values \
                 are dropped. A positive distance grows the geometry and a negative distance \
                 shrinks polygonal geometries; buffering a point or line with a negative distance, \
                 or buffering an empty geometry, returns POLYGON EMPTY. The distance is in the \
                 units of the input SRS (degrees for geographic SRSs such as EPSG:4326) and \
                 may be a column. The optional quad_segs and style arguments supported by \
                 PostGIS are not yet supported. A NULL geometry or NULL \
                 distance returns NULL; a non-finite distance is an error.",
                "ST_Buffer(geometry, distance)",
            )
            .with_argument("geom", "geometry")
            .with_argument("distance", "float")
            .build()
        }))
    }
}

fn return_field_impl(
    args: ReturnFieldArgs,
    coord_type: CoordType,
) -> GeoDataFusionResult<FieldRef> {
    if args.arg_fields[0].data_type() == &DataType::Null {
        return Ok(Arc::new(
            GeometryType::new(Default::default())
                .with_coord_type(coord_type)
                .to_field("", true),
        ));
    }
    let geo_type = GeoArrowType::from_arrow_field(args.arg_fields[0].as_ref())?;
    let output_type = GeometryType::new(geo_type.metadata().clone()).with_coord_type(coord_type);
    Ok(Arc::new(output_type.to_field("", true)))
}

fn buffer_impl(
    args: ScalarFunctionArgs,
    coord_type: CoordType,
) -> GeoDataFusionResult<ColumnarValue> {
    let target = GeoArrowType::from_arrow_field(&args.return_field)?;
    if args.arg_fields[0].data_type() == &DataType::Null {
        return Ok(null_geometry_array(&target, args.number_rows).into());
    }

    // Cast the distance first and broadcast both arguments together, so that a scalar geometry
    // paired with a column of distances (or vice versa) is expanded to the same length.
    let distance = args.args[1].cast_to(&DataType::Float64, None)?;
    let arrays = ColumnarValue::values_to_arrays(&[args.args[0].clone(), distance])?;
    let input = from_arrow_array(&arrays[0], &args.arg_fields[0])?;
    let distances = arrays[1].as_primitive::<Float64Type>();

    let output_type = GeometryType::new(target.metadata().clone()).with_coord_type(coord_type);
    let mut builder = GeometryBuilder::new(output_type);
    let input = input.as_ref();
    downcast_geoarrow_array!(input, buffer_rows, distances, &mut builder)?;

    Ok(builder.finish().into_array_ref().into())
}

/// Buffers every row of `array` by the matching entry of `distances`, appending the results to
/// `builder`. A null geometry or null distance produces a null row.
fn buffer_rows<'a>(
    array: &'a impl GeoArrowArrayAccessor<'a>,
    distances: &Float64Array,
    builder: &mut GeometryBuilder,
) -> GeoDataFusionResult<()> {
    for (item, distance) in array.iter().zip(distances.iter()) {
        let (Some(item), Some(distance)) = (item, distance) else {
            builder.push_null();
            continue;
        };
        if !distance.is_finite() {
            return Err(DataFusionError::Execution(format!(
                "ST_Buffer distance must be finite, got {distance}"
            ))
            .into());
        }

        // Buffering a geometry with nothing in it yields `POLYGON EMPTY`.
        let buffered = match to_geo_non_empty(&item?)? {
            Some(geometry) => geometry.buffer(distance),
            None => geo::MultiPolygon::new(vec![]),
        };
        builder.push_geometry(Some(&collapse_parts(buffered)))?;
    }
    Ok(())
}

/// Converts `geometry` to a [`geo::Geometry`] for buffering, dropping every empty member.
///
/// Returns `None` when nothing is left to buffer. Empty members are removed because `geo` cannot
/// represent an empty point (the conversion fails) and its buffer implementation panics with an
/// integer overflow in `i_shape` when it is given an empty polygon or polygon ring. Both can occur
/// nested inside collections and multi-geometries, where checking the top-level geometry for
/// emptiness is not enough.
fn to_geo_non_empty(
    geometry: &impl GeometryTrait<T = f64>,
) -> GeoArrowResult<Option<geo::Geometry>> {
    let converted = match geometry.as_type() {
        GeoTraitsType::Point(point) => point.try_to_point().map(geo::Geometry::Point),
        GeoTraitsType::MultiPoint(multi_point) => {
            let points: Vec<_> = multi_point
                .points()
                .filter_map(|point| point.try_to_point())
                .collect();
            Some(geo::Geometry::MultiPoint(geo::MultiPoint::new(points)))
        }
        GeoTraitsType::GeometryCollection(collection) => {
            let mut members = Vec::new();
            for member in collection.geometries() {
                members.extend(to_geo_non_empty(&member)?);
            }
            Some(geo::Geometry::GeometryCollection(
                geo::GeometryCollection::new_from(members),
            ))
        }
        _ => match geometry_to_geo(geometry)? {
            geo::Geometry::Polygon(polygon) => prune_polygon(polygon).map(geo::Geometry::Polygon),
            geo::Geometry::MultiPolygon(multi_polygon) => {
                Some(geo::Geometry::MultiPolygon(geo::MultiPolygon::new(
                    multi_polygon
                        .into_iter()
                        .filter_map(prune_polygon)
                        .collect(),
                )))
            }
            other => Some(other),
        },
    };
    Ok(converted.filter(|geometry| !geometry.is_empty()))
}

/// Drops an empty polygon, and any empty interior rings from a non-empty one.
fn prune_polygon(polygon: geo::Polygon) -> Option<geo::Polygon> {
    if polygon.exterior().0.is_empty() {
        return None;
    }
    let (exterior, interiors) = polygon.into_inner();
    let interiors = interiors
        .into_iter()
        .filter(|ring| !ring.0.is_empty())
        .collect();
    Some(geo::Polygon::new(exterior, interiors))
}

/// Collapses the `geo` buffer's always-`MultiPolygon` result to the narrowest PostGIS-style type: no
/// parts become `POLYGON EMPTY` and a single part becomes a `Polygon`.
fn collapse_parts(mut multipolygon: geo::MultiPolygon) -> geo::Geometry {
    match multipolygon.0.len() {
        0 => geo::Geometry::Polygon(geo::Polygon::empty()),
        1 => geo::Geometry::Polygon(multipolygon.0.swap_remove(0)),
        _ => geo::Geometry::MultiPolygon(multipolygon),
    }
}

fn null_geometry_array(target: &GeoArrowType, number_rows: usize) -> arrow_array::ArrayRef {
    new_null_array(&target.to_data_type(), number_rows)
}

#[cfg(test)]
mod test {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use datafusion::prelude::*;
    use geo_traits::{GeometryTrait, LineStringTrait, MultiPolygonTrait, PolygonTrait};
    use geoarrow_array::GeoArrowArrayAccessor;
    use geoarrow_array::array::GeometryArray;
    use geoarrow_schema::Metadata;

    use super::*;
    use crate::udf::native::io::GeomFromText;

    #[tokio::test]
    async fn buffer_of_point_returns_non_empty_polygon() {
        let ctx = SessionContext::new();

        ctx.register_udf(Buffer::default().into());
        ctx.register_udf(GeomFromText::default().into());

        let df = ctx
            .sql("SELECT ST_Buffer(ST_GeomFromText('POINT(0 0)'), 1.0)")
            .await
            .unwrap();

        let batches = df.collect().await.unwrap();
        let batch = batches.first().unwrap();
        let column = batch.column(0);

        let buffer_array =
            GeometryArray::try_from((column.as_ref(), batch.schema_ref().field(0))).unwrap();
        let buffer = buffer_array.value(0).unwrap();
        assert!(matches!(
            buffer.as_type(),
            geo_traits::GeometryType::Polygon(polygon)
                if polygon
                    .exterior()
                    .is_some_and(|exterior| exterior.num_coords() > 0)
        ));
    }

    #[tokio::test]
    async fn buffer_of_disconnected_points_returns_multipolygon() {
        let ctx = SessionContext::new();

        ctx.register_udf(Buffer::default().into());
        ctx.register_udf(GeomFromText::default().into());

        let df = ctx
            .sql("SELECT ST_Buffer(ST_GeomFromText('MULTIPOINT((0 0),(100 0))'), 1.0)")
            .await
            .unwrap();

        let batches = df.collect().await.unwrap();
        let batch = batches.first().unwrap();
        let buffer_array =
            GeometryArray::try_from((batch.column(0).as_ref(), batch.schema_ref().field(0)))
                .unwrap();
        let buffer = buffer_array.value(0).unwrap();
        assert!(matches!(
            buffer.as_type(),
            geo_traits::GeometryType::MultiPolygon(multipolygon)
                if multipolygon.num_polygons() == 2
        ));
    }

    async fn query(sql: &str) -> arrow_array::RecordBatch {
        let ctx = SessionContext::new();
        crate::register(&ctx);
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
    }

    async fn query_error(sql: &str) -> String {
        let ctx = SessionContext::new();
        crate::register(&ctx);
        let result = match ctx.sql(sql).await {
            Ok(df) => df.collect().await,
            Err(err) => Err(err),
        };
        result.unwrap_err().to_string()
    }

    async fn scalar_f64(sql: &str) -> Option<f64> {
        let batch = query(sql).await;
        let column = batch
            .column(0)
            .as_primitive::<arrow_array::types::Float64Type>();
        (!column.is_null(0)).then(|| column.value(0))
    }

    async fn scalar_str(sql: &str) -> Option<String> {
        let batch = query(sql).await;
        let column = batch.column(0);
        (!column.is_null(0))
            .then(|| datafusion::arrow::util::display::array_value_to_string(column, 0).unwrap())
    }

    async fn scalar_bool(sql: &str) -> Option<bool> {
        let batch = query(sql).await;
        let column = batch.column(0).as_boolean();
        (!column.is_null(0)).then(|| column.value(0))
    }

    const SQUARE: &str = "ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))')";

    #[tokio::test]
    async fn buffer_of_point_has_circle_like_area() {
        // The exact vertex count differs between geo and GEOS, so only assert the area is close
        // to (and below) that of the true circle: pi * 10^2 = 314.159...
        let area = scalar_f64("SELECT ST_Area(ST_Buffer(ST_GeomFromText('POINT(0 0)'), 10.0))")
            .await
            .unwrap();
        assert!(
            (310.0..=std::f64::consts::PI * 100.0).contains(&area),
            "{area}"
        );
        assert_eq!(
            scalar_str("SELECT ST_GeometryType(ST_Buffer(ST_GeomFromText('POINT(0 0)'), 10.0))")
                .await
                .as_deref(),
            Some("ST_Polygon")
        );
    }

    #[tokio::test]
    async fn negative_buffer_shrinks_polygon_exactly() {
        let area = scalar_f64(&format!("SELECT ST_Area(ST_Buffer({SQUARE}, -2.0))"))
            .await
            .unwrap();
        assert!((area - 36.0).abs() < 1e-6, "{area}");
    }

    #[tokio::test]
    async fn zero_distance_keeps_polygon_area() {
        let area = scalar_f64(&format!("SELECT ST_Area(ST_Buffer({SQUARE}, 0.0))"))
            .await
            .unwrap();
        assert!((area - 100.0).abs() < 1e-6, "{area}");
    }

    #[tokio::test]
    async fn buffer_of_line_covers_rounded_capsule() {
        // 2 * r * length + pi * r^2 = 20 + pi for r = 1 and a length-10 segment.
        let area =
            scalar_f64("SELECT ST_Area(ST_Buffer(ST_GeomFromText('LINESTRING(0 0,10 0)'), 1.0))")
                .await
                .unwrap();
        assert!((area - (20.0 + std::f64::consts::PI)).abs() < 0.1, "{area}");
    }

    #[tokio::test]
    async fn negative_buffer_of_point_and_line_is_empty_polygon() {
        for wkt in ["POINT(0 0)", "LINESTRING(0 0,10 0)"] {
            let buffered = format!("ST_Buffer(ST_GeomFromText('{wkt}'), -1.0)");
            assert_eq!(
                scalar_str(&format!("SELECT ST_AsText({buffered})"))
                    .await
                    .as_deref(),
                Some("POLYGON EMPTY"),
                "{wkt}"
            );
            assert_eq!(
                scalar_bool(&format!("SELECT ST_IsEmpty({buffered})")).await,
                Some(true),
                "{wkt}"
            );
        }
    }

    #[tokio::test]
    async fn buffer_of_empty_geometry_is_empty_polygon() {
        for wkt in [
            "POINT EMPTY",
            "LINESTRING EMPTY",
            "POLYGON EMPTY",
            "MULTIPOINT EMPTY",
            "GEOMETRYCOLLECTION EMPTY",
        ] {
            assert_eq!(
                scalar_str(&format!(
                    "SELECT ST_AsText(ST_Buffer(ST_GeomFromText('{wkt}'), 1.0))"
                ))
                .await
                .as_deref(),
                Some("POLYGON EMPTY"),
                "{wkt}"
            );
        }
    }

    #[tokio::test]
    async fn null_geometry_or_distance_returns_null() {
        for sql in [
            "SELECT ST_Buffer(ST_GeomFromText(CAST(NULL AS VARCHAR)), 1.0) IS NULL",
            "SELECT ST_Buffer(ST_GeomFromText('POINT(0 0)'), NULL) IS NULL",
            "SELECT ST_Buffer(ST_GeomFromText('POINT(0 0)'), CAST(NULL AS DOUBLE)) IS NULL",
            "SELECT ST_Buffer(NULL, 1.0) IS NULL",
        ] {
            assert_eq!(scalar_bool(sql).await, Some(true), "{sql}");
        }
    }

    #[tokio::test]
    async fn buffer_drops_z_and_m() {
        let sql = "SELECT ST_HasZ(ST_Buffer(ST_GeomFromText('POINT Z (1 2 3)'), 1.0)), \
                   ST_HasM(ST_Buffer(ST_GeomFromText('POINT ZM (1 2 3 4)'), 1.0))";
        let batch = query(sql).await;
        assert!(!batch.column(0).as_boolean().value(0));
        assert!(!batch.column(1).as_boolean().value(0));
    }

    #[tokio::test]
    async fn column_distance_is_evaluated_per_row() {
        let batch = query(
            "SELECT ST_Area(ST_Buffer(ST_GeomFromText('POINT(0 0)'), d)) AS a \
             FROM (VALUES (1.0), (2.0), (CAST(NULL AS DOUBLE)), (-1.0)) AS t(d)",
        )
        .await;
        let areas = batch
            .column(0)
            .as_primitive::<arrow_array::types::Float64Type>();
        assert_eq!(areas.len(), 4);
        assert!((areas.value(0) - std::f64::consts::PI).abs() < 0.1);
        assert!((areas.value(1) - 4.0 * std::f64::consts::PI).abs() < 0.4);
        assert!(areas.is_null(2));
        assert_eq!(areas.value(3), 0.0);
    }

    #[tokio::test]
    async fn column_geometry_and_column_distance_with_nulls() {
        let batch = query(
            "SELECT ST_Area(ST_Buffer(ST_GeomFromText(w), d)) AS a \
             FROM (VALUES ('POINT(0 0)', 1.0), (CAST(NULL AS VARCHAR), 1.0), \
                          ('POLYGON((0 0,10 0,10 10,0 10,0 0))', -2.0), \
                          ('POINT(5 5)', CAST(NULL AS DOUBLE))) AS t(w, d)",
        )
        .await;
        let areas = batch
            .column(0)
            .as_primitive::<arrow_array::types::Float64Type>();
        assert_eq!(areas.len(), 4);
        assert!((areas.value(0) - std::f64::consts::PI).abs() < 0.1);
        assert!(areas.is_null(1));
        assert!((areas.value(2) - 36.0).abs() < 1e-6);
        assert!(areas.is_null(3));
    }

    #[tokio::test]
    async fn non_finite_distance_is_an_error() {
        for distance in ["'NaN'", "'Infinity'", "'-Infinity'"] {
            let err = query_error(&format!(
                "SELECT ST_Buffer(ST_GeomFromText('POINT(0 0)'), CAST({distance} AS DOUBLE))"
            ))
            .await;
            assert!(err.contains("must be finite"), "{distance}: {err}");
        }
    }

    /// Empty members nested in other geometries must be skipped. Without that, `geo` fails to
    /// convert empty points, and panics (integer overflow in `i_shape`) on empty polygons.
    #[tokio::test]
    async fn partly_empty_inputs_ignore_empty_members() {
        let pi = std::f64::consts::PI;
        let capsule = 20.0 + pi;
        let square_with_cap = 100.0 + 40.0 + pi;
        let cases = [
            ("GEOMETRYCOLLECTION(POLYGON EMPTY, POINT(0 0))", 1.0, pi),
            ("GEOMETRYCOLLECTION(POINT EMPTY, POINT(0 0))", 1.0, pi),
            ("GEOMETRYCOLLECTION(MULTIPOINT EMPTY, POINT(0 0))", 1.0, pi),
            (
                "GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(POLYGON EMPTY), POINT(0 0))",
                1.0,
                pi,
            ),
            ("MULTILINESTRING(EMPTY, (0 0,10 0))", 1.0, capsule),
            (
                "GEOMETRYCOLLECTION(LINESTRING EMPTY, LINESTRING(0 0,10 0))",
                1.0,
                capsule,
            ),
            (
                "POLYGON((0 0,10 0,10 10,0 10,0 0), EMPTY)",
                1.0,
                square_with_cap,
            ),
            ("GEOMETRYCOLLECTION(POLYGON EMPTY, POLYGON EMPTY)", 1.0, 0.0),
        ];
        for (wkt, distance, expected) in cases {
            let area = scalar_f64(&format!(
                "SELECT ST_Area(ST_Buffer(ST_GeomFromText('{wkt}'), {distance:?}))"
            ))
            .await
            .unwrap();
            assert!(
                (area - expected).abs() < 0.15,
                "{wkt}: {area} vs {expected}"
            );
        }
    }

    #[tokio::test]
    async fn column_geometry_with_scalar_distance() {
        let batch = query(
            "SELECT ST_Area(ST_Buffer(ST_GeomFromText(w), 1.0)) AS a \
             FROM (VALUES ('POINT(0 0)'), (CAST(NULL AS VARCHAR)), ('LINESTRING(0 0,10 0)'), \
                          ('POLYGON EMPTY')) AS t(w)",
        )
        .await;
        let areas = batch
            .column(0)
            .as_primitive::<arrow_array::types::Float64Type>();
        assert_eq!(areas.len(), 4);
        assert!((areas.value(0) - std::f64::consts::PI).abs() < 0.1);
        assert!(areas.is_null(1));
        assert!((areas.value(2) - (20.0 + std::f64::consts::PI)).abs() < 0.1);
        assert_eq!(areas.value(3), 0.0);
    }

    #[test]
    fn return_field_preserves_crs_and_applies_coord_type() {
        use arrow_schema::Field;
        use datafusion::logical_expr::ReturnFieldArgs;
        use geoarrow_schema::{Crs, Dimension, PointType};

        let crs = Crs::from_authority_code("EPSG:3857".to_string());
        let metadata = Arc::new(Metadata::new(crs.clone(), None));
        let geom_field: FieldRef =
            Arc::new(PointType::new(Dimension::XY, metadata).to_field("g", true));
        let distance_field: FieldRef = Arc::new(Field::new("d", DataType::Float64, true));

        for coord_type in [CoordType::Separated, CoordType::Interleaved] {
            let udf = Buffer::new(coord_type);
            let field = udf
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &[geom_field.clone(), distance_field.clone()],
                    scalar_arguments: &[None, None],
                })
                .unwrap();
            let output = GeoArrowType::from_arrow_field(&field).unwrap();
            assert!(matches!(output, GeoArrowType::Geometry(_)));
            assert_eq!(output.metadata().crs(), &crs);
            assert_eq!(output.coord_type(), Some(coord_type));
        }
    }
}
