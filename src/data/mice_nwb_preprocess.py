import argparse
import logging
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from allensdk.core.brain_observatory_cache import BrainObservatoryCache
from allensdk.core.brain_observatory_nwb_data_set import (
    NoEyeTrackingException,
    EpochSeparationException,
)
from temporaldata import (
    Data,
    IrregularTimeSeries,
    Interval,
    ArrayDict,
)
from brainsets.descriptions import (
    BrainsetDescription,
    SessionDescription,
    SubjectDescription,
    DeviceDescription,
)
from brainsets.taxonomy import Species, Sex, Cre_line, RecordingTech
from brainsets.taxonomy.mice import BrainRegion
from brainsets.taxonomy.allen import (
    TEMPORAL_FREQ_5_map,
    SPATIAL_FREQ_5_map,
    ORIENTATION_12_CLASSES_map,
    ORIENTATION_8_CLASSES_map,
    PHASE_4_map,
)
from brainsets import serialize_fn_map
from brainsets.utils.split import generate_train_valid_test_splits

logging.basicConfig(level=logging.INFO)


def extract_calcium_events(events, sampling_rate):
    all_event_values = []

    for i in range(events.shape[0]):
        timeseries = events[i, :]
        for j in range(len(timeseries)):
            if timeseries[j] != 0:
                all_event_values.append(timeseries[j])
                events[i, j] = (j + 1) * (1 / sampling_rate)

    all_event_times = []
    all_unit_indices = []

    for i in range(events.shape[0]):
        timestamps = np.unique(events[i, :])[np.unique(events[i, :]) != 0]
        unit_index = np.ones(len(timestamps), dtype=int) * i
        all_event_times.extend(timestamps)
        all_unit_indices.extend(unit_index)

    all_event_times = np.array(all_event_times).astype(np.float64)
    all_unit_indices = np.array(all_unit_indices)
    all_event_values = np.array(all_event_values).astype(np.float32)

    sorted_idx = np.argsort(all_event_times)
    all_event_times = all_event_times[sorted_idx]
    all_unit_indices = all_unit_indices[sorted_idx]
    all_event_values = all_event_values[sorted_idx]

    calcium_events = IrregularTimeSeries(
        domain="auto",
        timestamps=all_event_times,
        values=all_event_values,
        unit_index=all_unit_indices,
    )

    return calcium_events


def extract_units(nwbfile):
    roi_ids = nwbfile.get_roi_ids()
    roi_masks = nwbfile.get_roi_mask()
    num_rois = len(roi_ids)

    unit_position = np.zeros((num_rois, 2))
    unit_area = np.zeros(num_rois)
    unit_height = np.zeros(num_rois)
    unit_width = np.zeros(num_rois)

    for i, roi_mask in enumerate(roi_masks):
        roi_mask_numpy = roi_mask.get_mask_plane()
        rows, cols = np.nonzero(roi_mask_numpy)
        unit_position[i] = [np.mean(rows), np.mean(cols)]
        unit_height[i] = np.max(rows) - np.min(rows) + 1
        unit_width[i] = np.max(cols) - np.min(cols) + 1
        unit_area[i] = len(rows)

    units = ArrayDict(
        id=roi_ids.astype(str),
        imaging_plane_xy=unit_position,
        imaging_plane_area=unit_area,
        imaging_plane_width=unit_width,
        imaging_plane_height=unit_height,
    )

    return units


def extract_drifting_gratings(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    drifting_gratings_df = nwbfile.get_stimulus_table("drifting_gratings")

    drifting_gratings_df = drifting_gratings_df[
        drifting_gratings_df["blank_sweep"] == 0.0
    ]

    drifting_gratings_df = drifting_gratings_df.loc[
        :, ["start", "end", "temporal_frequency", "orientation"]
    ]

    drifting_gratings_df["start"] = timestamps[drifting_gratings_df["start"].values]
    drifting_gratings_df["end"] = timestamps[drifting_gratings_df["end"].values]

    drifting_gratings = Interval.from_dataframe(drifting_gratings_df)
    drifting_gratings.timestamps = (drifting_gratings.start + drifting_gratings.end) / 2
    drifting_gratings.register_timekey("timestamps")

    drifting_gratings.orientation_id = np.array(
        [
            ORIENTATION_8_CLASSES_map[orientation]
            for orientation in drifting_gratings.orientation
        ],
        dtype=np.int64,
    )

    drifting_gratings.temporal_frequency_id = np.array(
        [
            TEMPORAL_FREQ_5_map[round(float(temporal_frequency), 0)]
            for temporal_frequency in drifting_gratings.temporal_frequency
        ],
        dtype=np.int64,
    )

    return drifting_gratings


def extract_static_grating(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    static_gratings_df = nwbfile.get_stimulus_table("static_gratings")

    static_gratings_df = static_gratings_df[~pd.isna(static_gratings_df["orientation"])]

    static_gratings_df = static_gratings_df.loc[
        :, ["start", "end", "orientation", "spatial_frequency", "phase"]
    ]

    static_gratings_df["start"] = timestamps[static_gratings_df["start"].values]
    static_gratings_df["end"] = timestamps[static_gratings_df["end"].values]

    static_gratings = Interval.from_dataframe(static_gratings_df)
    static_gratings.timestamps = (static_gratings.start + static_gratings.end) / 2
    static_gratings.register_timekey("timestamps")

    static_gratings.orientation_id = np.array(
        [
            ORIENTATION_12_CLASSES_map[orientation]
            for orientation in static_gratings.orientation
        ],
        dtype=np.int64,
    )

    static_gratings.spatial_frequency_id = np.array(
        [
            SPATIAL_FREQ_5_map[round(float(spatial_frequency), 2)]
            for spatial_frequency in static_gratings.spatial_frequency
        ],
        dtype=np.int64,
    )

    static_gratings.phase_id = np.array(
        [PHASE_4_map[phase * 360] for phase in static_gratings.phase], dtype=np.int64
    )

    return static_gratings


def extract_natural_movie_one(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    natural_movie_one_df = nwbfile.get_stimulus_table("natural_movie_one")

    natural_movie_one_df["start"] = timestamps[natural_movie_one_df["start"].values]
    natural_movie_one_df["end"] = timestamps[natural_movie_one_df["end"].values]

    natural_movie_one_df = natural_movie_one_df.loc[
        :, ["start", "end", "frame", "repeat"]
    ]

    natural_movie_one = Interval.from_dataframe(natural_movie_one_df)
    natural_movie_one.timestamps = (natural_movie_one.start + natural_movie_one.end) / 2
    natural_movie_one.register_timekey("timestamps")

    return natural_movie_one


def extract_natural_movie_two(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    natural_movie_two_df = nwbfile.get_stimulus_table("natural_movie_two")

    natural_movie_two_df["start"] = timestamps[natural_movie_two_df["start"].values]
    natural_movie_two_df["end"] = timestamps[natural_movie_two_df["end"].values]

    natural_movie_two_df = natural_movie_two_df.loc[
        :, ["start", "end", "frame", "repeat"]
    ]

    natural_movie_two = Interval.from_dataframe(natural_movie_two_df)
    natural_movie_two.timestamps = (natural_movie_two.start + natural_movie_two.end) / 2
    natural_movie_two.register_timekey("timestamps")

    return natural_movie_two


def extract_natural_movie_three(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    natural_movie_three_df = nwbfile.get_stimulus_table("natural_movie_three")

    natural_movie_three_df["start"] = timestamps[natural_movie_three_df["start"].values]
    natural_movie_three_df["end"] = timestamps[natural_movie_three_df["end"].values]

    natural_movie_three_df = natural_movie_three_df.loc[
        :, ["start", "end", "frame", "repeat"]
    ]

    natural_movie_three = Interval.from_dataframe(natural_movie_three_df)
    natural_movie_three.timestamps = (
        natural_movie_three.start + natural_movie_three.end
    ) / 2
    natural_movie_three.register_timekey("timestamps")

    return natural_movie_three


def extract_natural_scenes(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    natural_scenes_df = nwbfile.get_stimulus_table("natural_scenes")

    natural_scenes_df["start"] = timestamps[natural_scenes_df["start"].values]
    natural_scenes_df["end"] = timestamps[natural_scenes_df["end"].values]

    natural_scenes_df = natural_scenes_df.loc[:, ["start", "end", "frame"]]
    natural_scenes = Interval.from_dataframe(natural_scenes_df)

    natural_scenes.timestamps = (natural_scenes.start + natural_scenes.end) / 2
    natural_scenes.register_timekey("timestamps")

    natural_scenes.frame = (natural_scenes.frame + 1).astype(np.int64)

    return natural_scenes


def extract_locally_sparse_noise(nwbfile, session_type):
    timestamps, _ = nwbfile.get_dff_traces()
    if session_type == "three_session_C":
        locally_sparse_noise_df = nwbfile.get_stimulus_table("locally_sparse_noise")
        locally_sparse_noise_df["pixel_size"] = 4.65
    elif session_type == "three_session_C2":
        locally_sparse_noise_4deg_df = nwbfile.get_stimulus_table(
            "locally_sparse_noise_4deg"
        )
        locally_sparse_noise_4deg_df["pixel_size"] = 4.65
        locally_sparse_noise_8deg_df = nwbfile.get_stimulus_table(
            "locally_sparse_noise_8deg"
        )
        locally_sparse_noise_8deg_df["pixel_size"] = 9.3

        locally_sparse_noise_df = pd.concat(
            [locally_sparse_noise_4deg_df, locally_sparse_noise_8deg_df]
        )
    else:
        raise ValueError(f"Unexpected session_type: {session_type}")

    locally_sparse_noise_df["start"] = timestamps[
        locally_sparse_noise_df["start"].values
    ]
    locally_sparse_noise_df["end"] = timestamps[locally_sparse_noise_df["end"].values]

    locally_sparse_noise_df = locally_sparse_noise_df.loc[
        :, ["start", "end", "frame", "pixel_size"]
    ]
    locally_sparse_noise = Interval.from_dataframe(locally_sparse_noise_df)

    locally_sparse_noise.timestamps = (
        locally_sparse_noise.start + locally_sparse_noise.end
    ) / 2
    locally_sparse_noise.register_timekey("timestamps")

    locally_sparse_noise.sort()

    return locally_sparse_noise


def extract_running_speed(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    running_speed = nwbfile.get_running_speed()[1]

    running_speed = IrregularTimeSeries(
        timestamps=timestamps,
        running_speed=running_speed.astype(np.float32).reshape(-1, 1),
        domain="auto",
    )

    return running_speed


def extract_pupil_info(nwbfile):
    try:
        timestamps, pupil_location = nwbfile.get_pupil_location()
        _, pupil_size = nwbfile.get_pupil_size()
    except NoEyeTrackingException:
        return None

    nan_mask = np.logical_or(np.isnan(pupil_location).any(axis=1), np.isnan(pupil_size))

    pupil = IrregularTimeSeries(
        timestamps=timestamps[~nan_mask],
        location=pupil_location[~nan_mask].astype(np.float32),
        size=pupil_size[~nan_mask].astype(np.float32),
        domain="auto",
    )

    return pupil


def extract_stimulus_epochs(nwbfile):
    timestamps, _ = nwbfile.get_dff_traces()
    try:
        df = nwbfile.get_stimulus_epoch_table()
    except EpochSeparationException as exc:
        logging.warning("Failed to get stimulus epoch table: %s", exc)
        return None

    epoch_dict = (
        df.groupby("stimulus")
        .apply(lambda x: list(zip(timestamps[x.start], timestamps[x.end])))
        .to_dict()
    )

    epoch_dict = {f"{k}_domain": Interval.from_list(v) for k, v in epoch_dict.items()}

    return epoch_dict


def _infer_session_id(input_path: Path) -> int:
    match = re.search(r"(\d{9})", input_path.stem)
    if not match:
        raise ValueError(f"Could not infer session id from {input_path.name}")
    return int(match.group(1))


def preprocess_single_nwb(input_path: Path, output_dir: Path) -> None:
    brainset_description = BrainsetDescription(
        id="allen_visual_coding_ophys_2016_deconv",
        origin_version="unknown",
        derived_version="1.0.0",
        source="https://observatory.brain-map.org/visualcoding/",
        description="This dataset includes all experiments from "
        "Allen Institute Brain Observatory.",
    )

    manifest_path = input_path.parent / "manifest.json"
    boc = BrainObservatoryCache(manifest_file=str(manifest_path))
    session_id = _infer_session_id(input_path)

    nwbfile = boc.get_ophys_experiment_data(
        ophys_experiment_id=session_id, file_name=str(input_path)
    )

    events_path = input_path.with_name(f"{input_path.stem}_events.npz")
    events = boc.get_ophys_experiment_events(
        ophys_experiment_id=session_id, file_name=str(events_path)
    )

    session_meta_data = nwbfile.get_metadata()
    subject = SubjectDescription(
        id=str(session_meta_data["experiment_container_id"]),
        species=Species.MUS_MUSCULUS,
        age=session_meta_data["age_days"],
        sex=Sex.from_string(session_meta_data["sex"]),
        cre_line=Cre_line.from_string(
            session_meta_data["cre_line"].replace("-", "_").split("/")[0]
        ),
    )

    recording_date = session_meta_data["session_start_time"]
    session_type = session_meta_data["session_type"]

    session_description = SessionDescription(
        id=str(session_id),
        recording_date=recording_date,
    )

    device_description = DeviceDescription(
        id=str(session_id),
        recording_tech=RecordingTech.TWO_PHOTON_IMAGING,
        imaging_depth=session_meta_data["imaging_depth_um"],
        target_area=BrainRegion.from_string(session_meta_data["targeted_structure"]),
    )

    timestamps, _ = nwbfile.get_dff_traces()
    period = np.mean(np.diff(timestamps))
    sampling_rate = 1.0 / period

    calcium_events = extract_calcium_events(events, sampling_rate=sampling_rate)
    units = extract_units(nwbfile)

    stimuli_and_behavior_dict = {
        "running": extract_running_speed(nwbfile),
    }

    pupil = extract_pupil_info(nwbfile)
    if pupil is not None:
        stimuli_and_behavior_dict["pupil"] = pupil

    epoch_dict = extract_stimulus_epochs(nwbfile)
    if epoch_dict is None:
        logging.warning("Skipping session %s due to allensdk bug.", session_id)
        return

    if session_type == "three_session_A":
        stimuli_and_behavior_dict["drifting_gratings"] = extract_drifting_gratings(
            nwbfile
        )
        stimuli_and_behavior_dict["natural_movie_one"] = extract_natural_movie_one(
            nwbfile
        )
        stimuli_and_behavior_dict["natural_movie_three"] = extract_natural_movie_three(
            nwbfile
        )
    elif session_type == "three_session_B":
        stimuli_and_behavior_dict["natural_movie_one"] = extract_natural_movie_one(
            nwbfile
        )
        stimuli_and_behavior_dict["natural_scenes"] = extract_natural_scenes(nwbfile)
        stimuli_and_behavior_dict["static_gratings"] = extract_static_grating(nwbfile)
    elif session_type == "three_session_C" or session_type == "three_session_C2":
        stimuli_and_behavior_dict["natural_movie_one"] = extract_natural_movie_one(
            nwbfile
        )
        stimuli_and_behavior_dict["natural_movie_two"] = extract_natural_movie_two(
            nwbfile
        )
        stimuli_and_behavior_dict["locally_sparse_noise"] = (
            extract_locally_sparse_noise(nwbfile, session_type=session_type)
        )
    else:
        raise ValueError(f"Unidentified session type: {session_type}")

    data = Data(
        brainset=brainset_description,
        subject=subject,
        session=session_description,
        device=device_description,
        calcium_events=calcium_events,
        units=units,
        **stimuli_and_behavior_dict,
        domain=calcium_events.domain,
        **epoch_dict,
    )

    grid = Interval(np.array([]), np.array([]))
    for name, interval in stimuli_and_behavior_dict.items():
        if name != "running" and isinstance(interval, Interval):
            grid = grid | interval

    train_intervals, valid_intervals, test_intervals = generate_train_valid_test_splits(
        epoch_dict, grid
    )

    data.set_train_domain(train_intervals)
    data.set_valid_domain(valid_intervals)
    data.set_test_domain(test_intervals)

    output_dir.mkdir(exist_ok=True, parents=True)
    output_path = output_dir / f"{session_id}.h5"
    with h5py.File(output_path, "w") as f:
        data.to_hdf5(f, serialize_fn_map=serialize_fn_map)

    logging.info("Saved session data to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    nwb_files = sorted(input_dir.glob("*.nwb"))
    if not nwb_files:
        logging.warning("No .nwb files found in %s", input_dir)
        return

    logging.info("Found %d .nwb files in %s", len(nwb_files), input_dir)

    for input_path in nwb_files:
        try:
            session_id = _infer_session_id(input_path)
            output_path = output_dir / f"{session_id}.h5"
            if output_path.exists() and not args.overwrite:
                logging.info("Skipping %s (already processed)", input_path.name)
                continue

            logging.info("Processing %s", input_path.name)
            preprocess_single_nwb(input_path, output_dir)
        except Exception as exc:
            logging.exception("Failed to process %s: %s", input_path.name, exc)


if __name__ == "__main__":
    main()
