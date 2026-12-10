"""What to download for the labelled period 2013-06-30 .. 2014-09-15: additional CERRA fields and ERA5.

Names checked against the CDS catalogue and its constraints on 2026-12-10 (cloud liquid water and TKE exist
only as CERRA forecasts, so they use leads +1..+3 like the gust).

CDS cost = 6 x number of fields (variables x levels x valid dates x times x leads), checked with the costing
endpoint. Limits: CERRA 90,000 (15,000 fields), ERA5 single levels 121,000 (20,166), ERA5 pressure levels
60,000 (10,000). Every stream below fits one month under its limit; the planner (``plan``) then packs as many
whole months of the same year and length as fit into one request (fewer, larger requests).

CERRA has no server-side area option (each field covers Europe, ~1.7 MB in NetCDF), so the raw file of a full
CERRA request can reach ~25 GB before it is cropped to ``CROP_BOX``. ``--max-fields`` lowers this. ERA5 is cut to the
area by the CDS.

Hourly series as in Phases 1-2 (Planning Appendix C.1): instantaneous fields with an analysis = leads 0, 1, 2;
forecast-only, accumulated and max/min fields = leads 1, 2, 3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CERRA_SL, CERRA_PL, CERRA_HL = ("reanalysis-cerra-single-levels", "reanalysis-cerra-pressure-levels",
                                "reanalysis-cerra-height-levels")
ERA5_SL, ERA5_PL = "reanalysis-era5-single-levels", "reanalysis-era5-pressure-levels"
COST_PER_FIELD = 6
COST_LIMIT = {CERRA_SL: 90_000, CERRA_PL: 90_000, CERRA_HL: 90_000, ERA5_SL: 121_000, ERA5_PL: 60_000}

START, END = "2013-06-30", "2014-09-15"  # as Phases 1-2 (src/common/cerra/config.py)
CERRA_CYCLES = [f"{h:02d}:00" for h in range(0, 24, 3)]
ERA5_HOURS = [f"{h:02d}:00" for h in range(24)]
LOCAL_AREA = [52, 1, 50, 4]  # N, W, S, E: local coastal domain (Planning Table S1), same as the CERRA crop
SYNOPTIC_AREA = [57, -10, 45, 12]  # synoptic domain (Planning Table S1): fronts, Lamb weather types

HEIGHTS = ["15_m", "30_m", "50_m", "75_m", "100_m", "150_m", "200_m", "250_m", "300_m", "400_m", "500_m"]
INSTANT, FORECAST = [0, 1, 2], [1, 2, 3]


@dataclass(frozen=True)
class Stream:
    """One kind of file: a CDS dataset, a fixed variable list, and (CERRA) its leads."""
    name: str
    source: str  # "cerra" or "era5"
    dataset: str
    variables: list[str]
    extra: dict = field(default_factory=dict)  # level_type / pressure_level / height_level / area
    leads: list[int] | None = None  # CERRA only; 0 = analysis
    purpose: str = ""

    def n_levels(self) -> int:
        for key in ("pressure_level", "height_level"):
            if key in self.extra:
                return len(self.extra[key])
        return 1

    def fields_per_day(self) -> int:
        times = len(CERRA_CYCLES) if self.source == "cerra" else len(ERA5_HOURS)
        return len(self.variables) * self.n_levels() * times


SURFACE = {"level_type": "surface_or_atmosphere"}

CERRA_STREAMS = [
    Stream("slx", "cerra", CERRA_SL, ["total_cloud_cover", "medium_cloud_cover", "high_cloud_cover",
                                      "total_column_integrated_water_vapour"], SURFACE, INSTANT,
           "cloud layers above the fog/stratus layer, moisture column"),
    Stream("flux", "cerra", CERRA_SL, ["surface_sensible_heat_flux", "surface_latent_heat_flux",
                                       "surface_solar_radiation_downwards", "surface_thermal_radiation_downwards",
                                       "maximum_2m_temperature_since_previous_post_processing",
                                       "minimum_2m_temperature_since_previous_post_processing"], SURFACE, FORECAST,
           "surface heating (breeze), downward long-wave (fog), hourly T2m extremes"),
    Stream("hlt", "cerra", CERRA_HL, ["temperature", "relative_humidity"], {"height_level": HEIGHTS}, INSTANT,
           "lowest-500-m temperature/humidity profile: inversions, fog depth"),
    Stream("hlw", "cerra", CERRA_HL, ["wind_speed", "wind_direction"], {"height_level": HEIGHTS}, INSTANT,
           "lowest-500-m wind profile: shear, low-level jet, breeze depth"),
    Stream("hlq", "cerra", CERRA_HL, ["specific_cloud_liquid_water_content", "turbulent_kinetic_energy"],
           {"height_level": HEIGHTS}, FORECAST, "model fog/cloud water near the ground, turbulence"),
    Stream("plx", "cerra", CERRA_PL, ["temperature", "relative_humidity", "u_component_of_wind",
                                      "v_component_of_wind", "geopotential"],
           {"pressure_level": ["1000", "975", "950", "925", "900", "850", "800", "700", "500"]}, INSTANT,
           "deeper profile, thickness/geopotential for gradients"),
    Stream("plq", "cerra", CERRA_PL, ["specific_cloud_liquid_water_content", "cloud_cover"],
           {"pressure_level": ["1000", "975", "950", "925", "900", "850"]}, FORECAST, "low cloud/fog water"),
]

_PL_LOCAL = {"pressure_level": ["1000", "950", "925", "850", "700", "500"], "area": LOCAL_AREA}
ERA5_STREAMS = [
    Stream("era5_sl", "era5", ERA5_SL, [
        "2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
        "100m_u_component_of_wind", "100m_v_component_of_wind", "10m_wind_gust_since_previous_post_processing",
        "instantaneous_10m_wind_gust", "surface_pressure", "mean_sea_level_pressure", "low_cloud_cover",
        "total_cloud_cover", "boundary_layer_height", "cloud_base_height", "sea_surface_temperature",
        "skin_temperature", "surface_net_solar_radiation", "surface_net_thermal_radiation",
        "surface_sensible_heat_flux", "surface_latent_heat_flux", "surface_solar_radiation_downwards",
        "total_precipitation", "total_column_water_vapour", "convective_available_potential_energy"],
        {"area": LOCAL_AREA}, purpose="local box: ERA5 version of the predictors + ERA5-only diagnostics"),
    Stream("era5_plt", "era5", ERA5_PL, ["temperature", "specific_humidity"], _PL_LOCAL, purpose="local profile"),
    Stream("era5_plw", "era5", ERA5_PL, ["u_component_of_wind", "v_component_of_wind"], _PL_LOCAL,
           purpose="local profile"),
    Stream("era5_plz", "era5", ERA5_PL, ["geopotential", "relative_humidity"], _PL_LOCAL, purpose="local profile"),
    Stream("era5_pld", "era5", ERA5_PL, ["vorticity", "divergence"], _PL_LOCAL, purpose="local profile"),
    Stream("era5_syn850", "era5", ERA5_PL, ["temperature", "specific_humidity", "u_component_of_wind",
                                            "v_component_of_wind", "geopotential"],
           {"pressure_level": ["850"], "area": SYNOPTIC_AREA},
           purpose="synoptic box: 850-hPa theta_w front mask (d_f, G_f), Lamb weather types"),
    Stream("era5_synsl", "era5", ERA5_SL, ["mean_sea_level_pressure", "2m_temperature", "2m_dewpoint_temperature",
                                           "10m_u_component_of_wind", "10m_v_component_of_wind"],
           {"area": SYNOPTIC_AREA}, purpose="synoptic box: pressure pattern, surface fronts"),
]
# CERRA order of download: fog-relevant profiles first, the large pressure-level stream last
CERRA_STREAMS = [next(s for s in CERRA_STREAMS if s.name == n) for n in ("hlt", "hlq", "slx", "flux", "hlw", "plq", "plx")]
STREAMS = {s.name: s for s in CERRA_STREAMS + ERA5_STREAMS}

# Fixed fields, downloaded once (the CERRA invariant file of Phase 1 is reused).
ERA5_INVARIANT = {"product_type": ["reanalysis"], "variable": ["land_sea_mask", "geopotential"], "year": ["2014"],
                  "month": ["01"], "day": ["01"], "time": ["00:00"], "data_format": "netcdf",
                  "download_format": "unarchived"}


def lead_tag(lead: int | None) -> str:
    return "" if lead is None else ("an" if lead == 0 else f"fc{lead}")


def check() -> None:
    """Every stream fits one 31-day month under its cost limit."""
    for s in STREAMS.values():
        cost = COST_PER_FIELD * s.fields_per_day() * 31
        assert cost <= COST_LIMIT[s.dataset], (s.name, cost, COST_LIMIT[s.dataset])
