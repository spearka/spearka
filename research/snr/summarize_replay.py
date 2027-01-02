#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 REDS Institute (HEIG-VD)
"""Derive Figure 1 from aggregate scores. No worker or model required."""
import json
from pathlib import Path


def summarize(path):
    scores = json.loads(path.read_text())
    variants = ('same_as_first', 'same_as_fifo')
    totals = {key: [[0] * 3 for _ in range(3)] for key in variants}
    rows = scores['trials']
    expected = {(t, p) for t in range(3) for p in (1, 2, 3)}
    for row in rows:
        p = row['prefix_width']
        expected.remove((row['target'], p))
        if (row['compared'] != 27 + 8 * p or not 0 <= row['exact'] <= row['compared']
                or [x['width'] for x in row['replay']] != [1, 2, 3]):
            raise ValueError(row)
        for q, values in enumerate(row['replay']):
            for key in variants:
                if values[key] not in range(5):
                    raise ValueError(values)
                totals[key][p - 1][q] += values[key]
    if expected:
        raise ValueError(expected)
    print(path.name, scores['binary_sha256'])
    for key, matrix in totals.items():
        print(key, matrix, sum(map(sum, matrix)), '/ 108')
    print('all rows vs FIFO', sum(x['exact'] for x in rows), '/ 387')


if __name__ == '__main__':
    for v in (1, 3):
        summarize(Path(__file__).parent / 'data' / f'replay-v{v}.json')
