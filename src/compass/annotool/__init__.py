# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Management of the annotation stores of many slides: list, remove (into a
trash folder, with restore), rename, merge, copy, export and compact, for
whole sets or single layers and groups.

- ``stores``  finding stores, reading their hierarchy, selecting by name
- ``trash``   the trash folders: restore and purge
- ``ops``     the operations
- ``geojson`` export for QuPath
- ``cli``     the ``compass-annot`` command (``python -m compass.annotool``)
- ``browse``  the terminal browser (extra ``annotool``: textual)

Importing this package and building the command's parser needs the standard
library only; ``compass.core`` is loaded when an operation needs it.

A project with its own conventions (protected sets, files that belong to a
set, a log of what was imported) passes a :class:`~compass.annotool.stores.Policy`
to :func:`compass.annotool.cli.main`.

Guide: docs/annotool.md.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

from .stores import Policy, Selection, StoreBusy, StoreError, StoreRef, find_stores, select

__all__ = ["Policy", "Selection", "StoreBusy", "StoreError", "StoreRef", "find_stores", "select"]
