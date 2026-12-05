"""Generate a synthetic fixture or pack the project's local Netflix Prize split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent
SHAPE = (1000, 2000)
SPLITS = ("train", "validation", "test")
SUPPORT_SIZES = (5, 10, 20)


def empty_ratings():
    return np.full(SHAPE, np.nan, dtype=np.float32)


def rating_keys():
    yield "train"
    for split in SPLITS[1:]:
        yield f"{split}_targets"
        for size in SUPPORT_SIZES:
            yield f"{split}_support_{size}"


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        yield from csv.DictReader(source)


def read_ratings(path, user_index, movie_index):
    ratings = empty_ratings()
    for record in read_rows(path):
        row = user_index[int(record["user_id"])]
        column = movie_index[int(record["movie_id"])]
        rating = int(record["rating"])
        if not 1 <= rating <= 5 or np.isfinite(ratings[row, column]):
            raise ValueError(f"Invalid or duplicated rating in {path.name}")
        ratings[row, column] = rating
    return ratings


def convert(source):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    groups = {
        int(record["user_id"]): SPLITS.index(record["group"])
        for record in read_rows(source / "user_groups.csv")
    }
    users = sorted(groups)
    movies = sorted(map(int, manifest["selected_movies"]))
    if (len(users), len(movies)) != SHAPE or len(set(movies)) != SHAPE[1]:
        raise ValueError("Expected 1,000 users and 2,000 distinct candidate movies")
    user_index = {user: i for i, user in enumerate(users)}
    movie_index = {movie: j for j, movie in enumerate(movies)}
    sample = read_ratings(source / "sample_ratings.csv", user_index, movie_index)
    counts = np.isfinite(sample).sum(axis=1)
    if len(counts) != SHAPE[0] or np.any((counts < 5) | (counts > 50)):
        raise ValueError("Expected 5 to 50 source ratings per user")
    arrays = {}
    for key in rating_keys():
        matrix = read_ratings(source / f"{key}.csv", user_index, movie_index)
        observed = np.isfinite(matrix)
        if not np.array_equal(matrix[observed], sample[observed]):
            raise ValueError(f"{key} contains ratings that differ from the sample")
        arrays[key] = matrix
    labels = np.array([groups[user] for user in users], dtype=np.uint8)
    if not np.array_equal(arrays["train"][labels == 0], sample[labels == 0], equal_nan=True):
        raise ValueError("Training split does not preserve all historical ratings")
    return arrays, labels, counts


def synthetic():
    rng = np.random.default_rng(514)
    user_count, movie_count = SHAPE
    groups = np.repeat(np.arange(3, dtype=np.uint8), [700, 150, 150])
    rng.shuffle(groups)
    user_factors = rng.normal(size=(user_count, 4))
    movie_factors = rng.normal(size=(movie_count, 4))
    user_bias = rng.normal(0, 0.45, user_count)
    movie_bias = rng.normal(0, 0.45, movie_count)
    ratings = {key: empty_ratings() for key in rating_keys()}
    coverage = iter(np.array_split(rng.permutation(movie_count), 700))
    counts = np.zeros(user_count, dtype=int)
    training_counts = iter(np.resize(np.arange(5, 50, 2), 700))

    for user, group in enumerate(groups):
        if group == 0:
            assigned = next(coverage)
            candidates = np.setdiff1d(np.arange(movie_count), assigned)
            extra = rng.choice(candidates, next(training_counts) - len(assigned), replace=False)
            movies = np.concatenate([assigned, extra])
        else:
            movies = rng.choice(movie_count, 30, replace=False)
        scores = (
            3 + user_bias[user] + movie_bias[movies]
            + 0.38 * (movie_factors[movies] @ user_factors[user])
            + rng.normal(0, 0.5, len(movies))
        )
        values = np.clip(np.rint(scores), 1, 5)
        counts[user] = len(movies)
        if group == 0:
            ratings["train"][user, movies] = values
            continue
        split = SPLITS[group]
        ratings[f"{split}_targets"][user, movies[20:]] = values[20:]
        for size in SUPPORT_SIZES:
            ratings[f"{split}_support_{size}"][user, movies[:size]] = values[:size]
    return ratings, groups, counts


def save(arrays, labels, counts, output):
    if np.bincount(labels, minlength=3).tolist() != [700, 150, 150]:
        raise ValueError("Expected 700 training, 150 validation, and 150 test users")
    train = np.isfinite(arrays["train"])
    covered = train.any(axis=0)
    if not np.array_equal(train.any(axis=1), labels == 0):
        raise ValueError("Training ratings must belong to all and only training users")
    for group, split in enumerate(SPLITS[1:], start=1):
        targets = np.isfinite(arrays[f"{split}_targets"])
        parts = [(targets, 10)]
        previous = np.zeros(SHAPE, dtype=bool)
        for size in SUPPORT_SIZES:
            support = np.isfinite(arrays[f"{split}_support_{size}"])
            if np.any(support & targets) or np.any(previous & ~support):
                raise ValueError(f"{split} support must be nested and disjoint from targets")
            parts.append((support, size))
            previous = support
        for mask, count in parts:
            if np.any(mask[:, ~covered]) or np.any(mask.sum(axis=1) != count * (labels == group)):
                raise ValueError(f"Invalid row or movie coverage in {split} ratings")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        np.savez_compressed(destination, **arrays, user_split=labels, train_movie_mask=covered)
    print(f"{output.name}: {SHAPE[0]} users x {SHAPE[1]} movies")
    print(f"Source ratings: {counts.sum()} (min/median/max per user: "
          f"{counts.min()}/{np.median(counts):g}/{counts.max()})")
    print(f"Training ratings: {train.sum()}, training-covered movies: {covered.sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generator = commands.add_parser("synthetic", help="Generate a synthetic development fixture")
    generator.add_argument(
        "--output", type=Path, default=DATA / "local" / "synthetic_1000x2000.npz"
    )
    converter = commands.add_parser("convert", help="Convert a local sparse subset")
    converter.add_argument("source", type=Path)
    args = parser.parse_args()
    if args.command == "synthetic":
        save(*synthetic(), args.output)
    else:
        save(*convert(args.source), DATA / "local" / f"{args.source.resolve().name}.npz")


if __name__ == "__main__":
    main()
