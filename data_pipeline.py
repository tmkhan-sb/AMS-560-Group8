import os
import time
import duckdb
import geopandas as gpd
import pandas as pd
from predicthq import Client
from predicthq.exceptions import ClientError, RetriableError

TLC_URLS = [
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-08.parquet",
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-09.parquet",
]
TAXI_ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"

EVENT_WINDOWS = [
    ("2026-08-27T00:00:00Z", "2026-08-31T23:59:59Z"),
    ("2026-09-01T00:00:00Z", "2026-09-30T23:59:59Z"),
]


def load_tlc_hourly_demand() -> pd.DataFrame:
    """Queries NYC TLC yellow taxi parquet files via DuckDB for Aug 27 - Sep 30, 2026."""
    query = f"""
    SELECT
        date_trunc('hour', tpep_pickup_datetime) AS pickup_hour,
        PULocationID AS pickup_location_id,
        COUNT(*) AS total_trips
    FROM read_parquet({TLC_URLS})
    WHERE tpep_pickup_datetime >= '2026-08-27 00:00:00'
      AND tpep_pickup_datetime < '2026-10-01 00:00:00'
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = duckdb.sql(query).df()
    print(f"Loaded {len(df):,} hourly TLC rows ({df['pickup_hour'].min()} to {df['pickup_hour'].max()}).")
    return df


def fetch_predicthq_events(access_token: str) -> pd.DataFrame:
    """Fetches major NYC events (attendance >= 300) from PredictHQ across the target window."""
    phq = Client(access_token=access_token)
    all_events = []

    for start_date, end_date in EVENT_WINDOWS:
        print(f"Fetching PredictHQ events from {start_date[:10]} to {end_date[:10]}...")
        limit = 50
        offset = 0

        while True:
            try:
                response = phq.events.search(
                    country="US",
                    within="20mi@40.7128,-74.0060",
                    category=["concerts", "sports", "festivals", "expos", "performing-arts"],
                    phq_attendance__gte=300,
                    active__gte=start_date,
                    active__lte=end_date,
                    limit=limit,
                    offset=offset,
                )

                events_batch = list(response)
                if not events_batch:
                    break

                for event in events_batch:
                    lon, lat = event.location if event.location else (None, None)
                    all_events.append({
                        "event_id": event.id,
                        "event_name": event.title,
                        "category": event.category,
                        "start_time": event.start,
                        "end_time": event.end,
                        "lat": lat,
                        "lon": lon,
                        "expected_attendance": event.phq_attendance,
                        "rank": event.rank,
                    })

                offset += limit
                time.sleep(1.0)

            except RetriableError:
                print("Hit rate limit. Sleeping 5 seconds before retrying...")
                time.sleep(5)
            except ClientError as e:
                print(f"Reached API limit/error at offset {offset}: {e}")
                break

    events_df = pd.DataFrame(all_events)
    print(f"Fetched {len(events_df):,} total events.")
    return events_df


def build_training_dataset(output_path: str = "training_data.csv") -> pd.DataFrame:
    """Runs the full ETL and feature engineering pipeline and writes training_data.csv."""
    token = os.getenv("PREDICTHQ_TOKEN")
    if not token:
        raise ValueError(
            "PREDICTHQ_TOKEN environment variable is not set. "
            "Run: export PREDICTHQ_TOKEN='your_token_here'"
        )

    # 1. Load TLC demand and NYC taxi zone geometries
    tlc_hourly_df = load_tlc_hourly_demand()
    zones = gpd.read_file(TAXI_ZONES_URL).to_crs("EPSG:4326")

    # 2. Fetch and clean PredictHQ events
    events_df = fetch_predicthq_events(token)
    events_df = events_df.dropna(subset=["lat", "lon", "start_time"]).copy()

    # Convert UTC timestamps to naive America/New_York time to match TLC data
    events_df["start_time"] = (
        pd.to_datetime(events_df["start_time"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
    )

    # 3. Spatial join events to NYC TLC zones
    events_geo = gpd.GeoDataFrame(
        events_df,
        geometry=gpd.points_from_xy(events_df.lon, events_df.lat),
        crs="EPSG:4326",
    )
    events_mapped = gpd.sjoin(events_geo, zones, how="left", predicate="within")
    events_mapped = events_mapped[["event_name", "start_time", "expected_attendance", "LocationID"]].copy()
    events_mapped["event_hour"] = events_mapped["start_time"].dt.floor("h")

    # Aggregate simultaneous events within the same zone and hour
    hourly_events = (
        events_mapped.groupby(["event_hour", "LocationID"])["expected_attendance"]
        .sum()
        .reset_index()
    )
    hourly_events["LocationID"] = pd.to_numeric(hourly_events["LocationID"], errors="coerce")
    hourly_events = hourly_events.dropna(subset=["LocationID"])
    hourly_events["LocationID"] = hourly_events["LocationID"].astype(int)

    # 4. Merge TLC demand with hourly events
    training_data = pd.merge(
        tlc_hourly_df,
        hourly_events,
        left_on=["pickup_hour", "pickup_location_id"],
        right_on=["event_hour", "LocationID"],
        how="left",
    )

    training_data["expected_attendance"] = training_data["expected_attendance"].fillna(0)
    training_data["has_event"] = (training_data["expected_attendance"] > 0).astype(int)
    training_data = training_data.drop(columns=["event_hour", "LocationID"])

    # 5. Feature engineering: lag/lead attendance and calendar features
    training_data = training_data.sort_values(["pickup_location_id", "pickup_hour"])

    training_data["event_lag_1h"] = training_data.groupby("pickup_location_id")["expected_attendance"].shift(1)
    training_data["event_lag_2h"] = training_data.groupby("pickup_location_id")["expected_attendance"].shift(2)
    training_data["event_lead_1h"] = training_data.groupby("pickup_location_id")["expected_attendance"].shift(-1)
    training_data["event_lead_2h"] = training_data.groupby("pickup_location_id")["expected_attendance"].shift(-2)

    lag_lead_cols = ["event_lag_1h", "event_lag_2h", "event_lead_1h", "event_lead_2h"]
    training_data[lag_lead_cols] = training_data[lag_lead_cols].fillna(0)

    training_data["is_pre_event_1h"] = (training_data["event_lead_1h"] > 0).astype(int)
    training_data["is_post_event_1h"] = (training_data["event_lag_1h"] > 0).astype(int)

    training_data["hour_of_day"] = training_data["pickup_hour"].dt.hour
    training_data["day_of_week"] = training_data["pickup_hour"].dt.dayofweek
    training_data["is_weekend"] = training_data["day_of_week"].isin([5, 6]).astype(int)

    training_data.to_csv(output_path, index=False)
    print(f"Saved {len(training_data):,} rows ({training_data['has_event'].sum():,} event hours) to {output_path}.")
    return training_data


if __name__ == "__main__":
    build_training_dataset()
