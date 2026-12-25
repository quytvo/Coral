"""Component 1 data ingestion, spatial ocean-mask IDW, and strictly causal feature panel modules."""

from src.data.build_causal_dataset import (
    build_causal_feature_panel,
    build_locked_splits_dict,
    decompose_dhw_at_issue,
    extract_tiny_sample_panel,
    is_causally_settled_mask,
)
from src.data.compute_enso_ep_cp import (
    compute_causal_enso_step,
    compute_causal_enso_table_from_grid,
)
from src.data.curate_gcbd import curate_gcbd_records, haversine_distance_km
from src.data.download_crw import (
    aggregate_cluster_pixels_to_daily,
    compute_pixel_hotspot_and_dhw,
)
from src.data.download_seas5 import (
    compute_daily_ssrd_from_accum,
    extract_night_sst_and_daily_wind,
    harmonize_seas5_members,
    masked_idw_interpolate,
    parse_seas5_grib_directory,
    select_surrounding_ocean_nodes,
)

__all__ = [
    "aggregate_cluster_pixels_to_daily",
    "build_causal_feature_panel",
    "build_locked_splits_dict",
    "compute_causal_enso_step",
    "compute_causal_enso_table_from_grid",
    "compute_daily_ssrd_from_accum",
    "compute_pixel_hotspot_and_dhw",
    "curate_gcbd_records",
    "decompose_dhw_at_issue",
    "extract_night_sst_and_daily_wind",
    "extract_tiny_sample_panel",
    "harmonize_seas5_members",
    "haversine_distance_km",
    "is_causally_settled_mask",
    "masked_idw_interpolate",
    "parse_seas5_grib_directory",
    "select_surrounding_ocean_nodes",
]
