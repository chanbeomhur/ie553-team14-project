"""Load LIBSVM datasets and normalize their feature rows."""

import bz2
import hashlib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Dataset:
    features: csr_matrix
    labels: np.ndarray
    sha256: str
    raw_nonzeros: int
    zero_rows: int


class LibSVMDatasetLoader:
    def load(self, path: Path) -> Dataset:
        """Read one-based LIBSVM indices and normalize each nonzero row."""
        checksum = hashlib.sha256()
        values, columns, row_pointers, labels = [], [], [0], []
        feature_count = 0
        open_file = bz2.open if path.suffix == ".bz2" else open

        with open_file(path, "rb") as stream:
            for line_number, line in enumerate(stream, start=1):
                checksum.update(line)
                fields = line.split()

                try:
                    label = float(fields[0])
                    if label not in (-1, 1):
                        raise ValueError("expected a label of -1 or +1")

                    labels.append(label)
                    previous_column = 0

                    for field in fields[1:]:
                        index, value = field.split(b":")
                        column, value = int(index), float(value)

                        if column <= previous_column or not isfinite(value):
                            raise ValueError(
                                "expected increasing positive indices and finite values"
                            )

                        previous_column = column

                        if value != 0:
                            columns.append(column - 1)
                            values.append(value)

                    feature_count = max(feature_count, previous_column)
                    row_pointers.append(len(values))

                except (ValueError, IndexError) as error:
                    raise ValueError(
                        f"{path}:{line_number}: invalid LIBSVM row: {error}"
                    ) from error

        if not labels or not feature_count:
            raise ValueError(f"{path}: expected at least one row and one feature")

        features = csr_matrix(
            (values, columns, row_pointers),
            shape=(len(labels), feature_count),
            dtype=np.float64,
        )

        row_norms = np.sqrt(np.asarray(features.multiply(features).sum(axis=1)).ravel())

        inverse_norms = np.divide(
            1.0, row_norms, out=np.zeros_like(row_norms), where=row_norms > 0
        )

        features.data *= np.repeat(inverse_norms, np.diff(features.indptr))

        return Dataset(
            features,
            np.asarray(labels, dtype=np.float64),
            checksum.hexdigest(),
            len(values),
            int(np.count_nonzero(row_norms == 0)),
        )
