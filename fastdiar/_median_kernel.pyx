# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# cython: language_level=3

import cython


@cython.boundscheck(False)
@cython.wraparound(False)
def add_heap(
    float[:, ::1] lower,
    float[:, ::1] upper,
    float[::1] row,
    Py_ssize_t count,
):
    """Insert one float32 vector into per-axis max/min median heaps."""
    cdef Py_ssize_t size = count // 2
    cdef Py_ssize_t n_dims = row.shape[0]
    cdef Py_ssize_t axis, position, parent, child
    cdef float value, root, moving

    for axis in range(n_dims):
        value = row[axis]
        if count % 2 == 0:
            if size > 0 and value > upper[0, axis]:
                root = upper[0, axis]
                position = 0
                while 2 * position + 1 < size:
                    child = 2 * position + 1
                    if child + 1 < size and upper[child + 1, axis] < upper[child, axis]:
                        child += 1
                    if upper[child, axis] >= value:
                        break
                    upper[position, axis] = upper[child, axis]
                    position = child
                upper[position, axis] = value
                value = root
            position = size
            while position > 0:
                parent = (position - 1) // 2
                moving = lower[parent, axis]
                if moving >= value:
                    break
                lower[position, axis] = moving
                position = parent
            lower[position, axis] = value
        else:
            if value < lower[0, axis]:
                root = lower[0, axis]
                position = 0
                while 2 * position + 1 < size + 1:
                    child = 2 * position + 1
                    if child + 1 < size + 1 and lower[child + 1, axis] > lower[child, axis]:
                        child += 1
                    if lower[child, axis] <= value:
                        break
                    lower[position, axis] = lower[child, axis]
                    position = child
                lower[position, axis] = value
                value = root
            position = size
            while position > 0:
                parent = (position - 1) // 2
                moving = upper[parent, axis]
                if moving <= value:
                    break
                upper[position, axis] = moving
                position = parent
            upper[position, axis] = value
