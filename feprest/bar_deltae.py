#!/usr/bin/env python3

import argparse
import collections
import csv
import io
import os
import pickle
import re
import sys
import tarfile

import numpy
import pymbar

SimEval = collections.namedtuple("SimEval", ["sim", "eval"])

GAS_CONSTANT_KJ = 0.008314472
KCAL_PER_KJ = 1.0 / 4.184


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Analyze neighboring-state FEP energies with BAR"
    )
    parser.add_argument(
        "--xvgs",
        metavar=".xvg",
        required=True,
        help='path pattern; "%%sim" and optionally "%%part" are replaced',
    )
    parser.add_argument("--nsim", metavar="N", type=int, required=True)
    parser.add_argument("--minpart", metavar="N", type=int)
    parser.add_argument("--maxpart", metavar="N", type=int)
    parser.add_argument("--temp", type=float, default=300.0, help="temperature in K")
    parser.add_argument("--save-dir", default=os.getcwd())
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--split", type=int, default=10, help="number of time chunks")
    parser.add_argument("--show-intermediate", action="store_true")
    parser.add_argument(
        "--equilibration-time",
        type=float,
        help="time to discard in ps; defaults to the first half",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        help="ignore samples after this time in ps",
    )
    parser.add_argument(
        "--tar-file",
        help="tar archive containing paths matched by --xvgs",
    )
    parser.add_argument(
        "--time-cutoffs",
        help="comma-separated end times for an additional convergence CSV",
    )
    parser.add_argument(
        "--time-series-csv",
        default="bar_time_series.csv",
        help="convergence CSV filename inside --save-dir",
    )
    parser.add_argument(
        "--min-chunk-frames",
        type=int,
        default=5,
        help="minimum frames per chunk for a cutoff to be marked ok",
    )

    opts = parser.parse_args(argv)
    if opts.time_cutoffs is not None and opts.max_time is not None:
        parser.error("--time-cutoffs and --max-time are mutually exclusive")
    return opts


_TIMESTAMP_CANDIDATE = re.compile(
    r"(?<![0-9.])[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?(?=\s)"
)


def _parse_deltae_record(line):
    fields = line.split()
    if len(fields) < 5 or len(fields) % 2 == 0:
        return None
    try:
        timestamp = float(fields[0])
        evaluations = [
            (int(fields[i]), float(fields[i + 1]))
            for i in range(1, len(fields), 2)
        ]
    except ValueError:
        return None
    states = [state for state, _ in evaluations]
    if len(states) != len(set(states)):
        return None
    return timestamp, evaluations


def _recover_deltae_record(line):
    """Return the last complete record embedded in a damaged line."""
    parsed = _parse_deltae_record(line)
    if parsed is not None:
        return parsed
    starts = [match.start() for match in _TIMESTAMP_CANDIDATE.finditer(line)]
    for start in reversed(starts):
        parsed = _parse_deltae_record(line[start:])
        if parsed is not None:
            return parsed
    return None


def parse_deltae(files, subsample=1, max_time=None):
    """Load deltae records, preferring the newest segment after a rollback.

    GROMACS output can contain a truncated line or an overlapping checkpoint
    restart.  Within each input file, records before the last non-monotonic
    timestamp are discarded.  Later files replace overlapping times from
    earlier parts.
    """
    if subsample < 1:
        raise ValueError("subsample must be at least 1")

    all_frames = []
    for source in files:
        if isinstance(source, (str, os.PathLike)):
            handle = open(source, encoding="utf-8")
            should_close = True
        else:
            handle = source
            should_close = False

        segment = []
        previous_time = None
        try:
            for raw_line in handle:
                if not raw_line or raw_line[0] in "#@":
                    continue
                parsed = _recover_deltae_record(raw_line.rstrip("\n"))
                if parsed is None:
                    continue
                timestamp, evaluations = parsed
                if previous_time is not None and timestamp <= previous_time:
                    segment = []
                segment.append((timestamp, evaluations))
                previous_time = timestamp
        finally:
            if should_close:
                handle.close()

        if not segment:
            continue
        first_time = segment[0][0]
        if all_frames and first_time <= all_frames[-1][0]:
            all_frames = [frame for frame in all_frames if frame[0] < first_time]
        all_frames.extend(segment)

    records = []
    for frame_index, (timestamp, evaluations) in enumerate(all_frames):
        if frame_index % subsample != 0:
            continue
        if max_time is not None and timestamp > max_time:
            continue
        records.extend(
            (timestamp, state, energy) for state, energy in evaluations
        )
    return records


def bar(emat, time_all, nsim, btime, etime, show_intermediate):
    dgtot = 0.0
    for isim in range(nsim - 1):
        left_self = SimEval(sim=isim, eval=isim)
        left_cross = SimEval(sim=isim, eval=isim + 1)
        right_cross = SimEval(sim=isim + 1, eval=isim)
        right_self = SimEval(sim=isim + 1, eval=isim + 1)
        required = (left_self, left_cross, right_cross, right_self)
        missing = [key for key in required if key not in emat or key not in time_all]
        if missing:
            raise ValueError(f"Missing neighboring-state energies: {missing}")

        left_mask = numpy.logical_and(
            time_all[left_self] > btime, time_all[left_self] <= etime
        )
        right_mask = numpy.logical_and(
            time_all[right_self] > btime, time_all[right_self] <= etime
        )
        nleft = int(numpy.sum(left_mask))
        nright = int(numpy.sum(right_mask))
        if nleft == 0 or nright == 0:
            raise ValueError(
                f"No frames for replicas {isim}/{isim + 1} in ({btime}, {etime}]"
            )
        if not numpy.array_equal(time_all[left_self], time_all[left_cross]):
            raise ValueError(f"Mismatched evaluation times for replica {isim}")
        if not numpy.array_equal(time_all[right_self], time_all[right_cross]):
            raise ValueError(f"Mismatched evaluation times for replica {isim + 1}")

        u = numpy.empty((2, nleft + nright))
        u[0, :nleft] = emat[left_self][left_mask]
        u[1, :nleft] = emat[left_cross][left_mask]
        u[0, nleft:] = emat[right_cross][right_mask]
        u[1, nleft:] = emat[right_self][right_mask]
        nk = numpy.array([nleft, nright])

        mb = pymbar.MBAR(u, nk, verbose=False)
        try:
            rettuple = mb.getFreeEnergyDifferences(
                compute_uncertainty=False, warning_cutoff=1
            )
            Deltaf = rettuple[0]
        except AttributeError:
            result = mb.compute_free_energy_differences(compute_uncertainty=False)
            Deltaf = result["Delta_f"]
        dgtot += Deltaf[0, 1]
        if show_intermediate:
            print("INT", isim, isim + 1, Deltaf[0, 1], dgtot)
    return dgtot


def common_time_bounds(time_all, nsim):
    base_states = [SimEval(sim=i, eval=i) for i in range(nsim)]
    missing = [state for state in base_states if state not in time_all]
    if missing:
        raise ValueError(f"Missing sampled-state energies: {missing}")
    empty = [state for state in base_states if len(time_all[state]) == 0]
    if empty:
        raise ValueError(f"No samples for states: {empty}")
    tmin = max(float(time_all[state][0]) for state in base_states)
    tmax = min(float(time_all[state][-1]) for state in base_states)
    if tmin >= tmax:
        raise ValueError(f"Replicas do not share a time range: {tmin} >= {tmax}")
    return tmin, tmax


def compute_final_estimate(energies, time_all, nsim, split, temp,
                           equilibration_time, tmax_cutoff):
    """Compute the chunked final estimate up to ``tmax_cutoff``."""
    if split < 1:
        raise ValueError("split must be at least 1")
    tmin, common_tmax = common_time_bounds(time_all, nsim)
    tmax = float(tmax_cutoff)
    if tmax > common_tmax:
        raise ValueError(
            f"tmax_cutoff ({tmax:g}) exceeds common replica end ({common_tmax:g})"
        )

    if equilibration_time is not None:
        tstart = float(equilibration_time)
        if tstart < tmin:
            tstart = tmin
        if tstart >= tmax:
            raise ValueError(
                "equilibration_time (%g ps) must be less than tmax_cutoff (%g ps)"
                % (tstart, tmax)
            )
    else:
        tstart = (tmin + tmax) / 2.0

    twidth = (tmax - tstart) / split
    per_chunk = []
    min_frames = None
    for i in range(split):
        t0 = tstart + twidth * i
        t1 = tstart + twidth * (i + 1)
        chunk_frames = min(
            int(numpy.sum(numpy.logical_and(
                time_all[SimEval(sim=isim, eval=isim)] > t0,
                time_all[SimEval(sim=isim, eval=isim)] <= t1,
            )))
            for isim in range(nsim)
        )
        if min_frames is None or chunk_frames < min_frames:
            min_frames = chunk_frames
        if chunk_frames == 0:
            raise ValueError(
                "split chunk %d (%g-%g ps) has 0 frames" % (i, t0, t1)
            )
        barres = bar(energies, time_all, nsim, t0, t1, False)
        per_chunk.append((t0, t1, barres * GAS_CONSTANT_KJ * temp * KCAL_PER_KJ))

    vals = [v for (_, _, v) in per_chunk]
    femean = float(numpy.mean(vals))
    festderr = 0.0
    if split > 2:
        festderr = float(numpy.std(vals, ddof=1) / numpy.sqrt(split - 1))

    return {
        "dG_kcal": femean,
        "dG_err_kcal": festderr,
        "t_start_ps": tstart,
        "t_end_ps": tmax,
        "n_split_chunks": int(split),
        "min_chunk_frames": int(min_frames if min_frames is not None else 0),
        "per_chunk": per_chunk,
    }


def _source_names(opts, simulation):
    pattern = opts.xvgs.replace("%sim", str(simulation))
    if opts.minpart is None:
        return [pattern]
    return [
        pattern.replace("%part", f"{part:04d}")
        for part in range(opts.minpart, opts.maxpart + 1)
    ]


def _load_sources(names, tar_handle=None):
    if tar_handle is None:
        return [name for name in names if os.path.exists(name)]
    sources = []
    for name in names:
        try:
            binary = tar_handle.extractfile(tar_handle.getmember(name))
        except KeyError:
            continue
        if binary is not None:
            sources.append(io.TextIOWrapper(binary, encoding="utf-8"))
    return sources


def _parse_cutoffs(value):
    if value is None:
        return []
    cutoffs = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if not cutoffs:
        raise ValueError("--time-cutoffs must contain at least one number")
    return cutoffs


def _write_pickle(path, value):
    with open(path, "wb") as handle:
        pickle.dump(value, handle)


def main(argv=None):
    opts = parse_args(argv)
    if opts.nsim < 2:
        raise ValueError("nsim must be at least 2")
    if opts.split < 1:
        raise ValueError("split must be at least 1")
    if opts.subsample < 1:
        raise ValueError("subsample must be at least 1")
    if (opts.minpart is None) != (opts.maxpart is None):
        raise ValueError("--minpart and --maxpart must be specified together")
    if opts.minpart is not None and opts.minpart > opts.maxpart:
        raise ValueError("minpart must not exceed maxpart")

    os.makedirs(opts.save_dir, exist_ok=True)
    beta = 1.0 / (GAS_CONSTANT_KJ * opts.temp)
    energies = {}
    time_all = {}
    tar_handle = None
    if opts.tar_file:
        tar_handle = tarfile.open(opts.tar_file, "r:*")
        print(f"Reading from tar file: {opts.tar_file}", file=sys.stderr)

    try:
        for simulation in range(opts.nsim):
            names = _source_names(opts, simulation)
            sources = _load_sources(names, tar_handle)
            if not sources:
                raise FileNotFoundError(
                    f"No deltae input found for simulation {simulation}: {names}"
                )
            try:
                data = parse_deltae(sources, opts.subsample, opts.max_time)
            finally:
                if tar_handle is not None:
                    for source in sources:
                        source.close()
            if not data:
                raise ValueError(f"No valid deltae records for simulation {simulation}")

            for timestamp, state, energy in data:
                key = SimEval(sim=simulation, eval=state)
                energies.setdefault(key, []).append(energy)
                time_all.setdefault(key, []).append(timestamp)
            self_key = SimEval(sim=simulation, eval=simulation)
            frame_count = len(time_all.get(self_key, []))
            print(
                f"Finished loading {', '.join(names)} with "
                f"{len(data)} points {frame_count} frames"
            )
    finally:
        if tar_handle is not None:
            tar_handle.close()

    for key in list(energies):
        energies[key] = numpy.asarray(energies[key]) * beta
        time_all[key] = numpy.asarray(time_all[key])

    tmin, tmax = common_time_bounds(time_all, opts.nsim)
    print("Performing sliding-window (time x to 2x) sectioned BAR [kcal/mol]")
    results_sliding = []
    twidth = (tmax - tmin) / opts.split
    for index in range(opts.split):
        tspan = (index + 1) * twidth
        t0 = tmin + 0.5 * tspan
        t1 = tmin + tspan
        reduced = bar(energies, time_all, opts.nsim, t0, t1, opts.show_intermediate)
        value = reduced * GAS_CONSTANT_KJ * opts.temp * KCAL_PER_KJ
        print(f"BAR SLIDE {t0:f}-{t1:f}: {value}")
        results_sliding.append((t0, t1, reduced))
    _write_pickle(os.path.join(opts.save_dir, "results-sliding.pickle"), results_sliding)

    if opts.equilibration_time is None:
        tstart = (tmin + tmax) / 2.0
        label = "equipartition of the latter half"
    else:
        tstart = max(float(opts.equilibration_time), tmin)
        if tstart >= tmax:
            raise ValueError(
                f"equilibration_time ({tstart:g}) must be less than simulation end ({tmax:g})"
            )
        label = "equipartition after equilibration"
    print(f"Performing time-split BAR ({label}, from {tstart:.1f} ps to {tmax:.1f} ps) [kcal/mol]")

    results_normalsplit = []
    twidth = (tmax - tstart) / opts.split
    for index in range(opts.split):
        t0 = tstart + twidth * index
        t1 = tstart + twidth * (index + 1)
        reduced = bar(energies, time_all, opts.nsim, t0, t1, opts.show_intermediate)
        value = reduced * GAS_CONSTANT_KJ * opts.temp * KCAL_PER_KJ
        print(f"BAR SPLIT {t0:f}-{t1:f}: {value}")
        results_normalsplit.append((t0, t1, reduced))
    _write_pickle(
        os.path.join(opts.save_dir, "results-normalsplit.pickle"),
        results_normalsplit,
    )

    values = [
        reduced * GAS_CONSTANT_KJ * opts.temp * KCAL_PER_KJ
        for _, _, reduced in results_normalsplit
    ]
    mean = float(numpy.mean(values))
    stderr = 0.0
    if opts.split > 2:
        stderr = float(numpy.std(values, ddof=1) / numpy.sqrt(opts.split - 1))
    print("Final estimate [kcal/mol]")
    print(f"BAR {mean:.2f} {stderr:.2f}")

    cutoffs = _parse_cutoffs(opts.time_cutoffs)
    if cutoffs:
        rows = []
        for cutoff in cutoffs:
            row = {
                "max_time_ps": cutoff,
                "dG_kcal": float("nan"),
                "dG_err_kcal": float("nan"),
                "t_start_ps": float("nan"),
                "t_end_ps": float("nan"),
                "n_split_chunks": opts.split,
                "min_chunk_frames": 0,
            }
            if cutoff <= tmin:
                rows.append({**row, "status": "below_tmin"})
                continue
            if cutoff > tmax:
                rows.append({**row, "t_end_ps": tmax, "status": "exceeds_tmax"})
                continue
            try:
                result = compute_final_estimate(
                    energies,
                    time_all,
                    opts.nsim,
                    opts.split,
                    opts.temp,
                    opts.equilibration_time,
                    cutoff,
                )
            except (ValueError, KeyError) as error:
                rows.append({**row, "status": f"error:{type(error).__name__}"})
                continue
            status = (
                "ok"
                if result["min_chunk_frames"] >= opts.min_chunk_frames
                else "too_short"
            )
            rows.append({
                "max_time_ps": cutoff,
                "dG_kcal": result["dG_kcal"],
                "dG_err_kcal": result["dG_err_kcal"],
                "t_start_ps": result["t_start_ps"],
                "t_end_ps": result["t_end_ps"],
                "n_split_chunks": result["n_split_chunks"],
                "min_chunk_frames": result["min_chunk_frames"],
                "status": status,
            })

        columns = [
            "max_time_ps", "dG_kcal", "dG_err_kcal", "t_start_ps",
            "t_end_ps", "n_split_chunks", "min_chunk_frames", "status",
        ]
        csv_path = os.path.join(opts.save_dir, opts.time_series_csv)
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
