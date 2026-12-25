# Managing annotation stores: `compass-annot`

`compass.annotool` cleans up and reorganizes annotation stores ([`annotations.md`](annotations.md)): it lists,
removes, renames, merges, copies and exports whole sets or single layers and groups, for one slide in a terminal
browser or for many slides with one command. Object by object editing is not its purpose.

```bash
compass-annot ls annotations/                                   # or: python -m compass.annotool ...
compass-annot browse 'annotations/S-0*'                         # needs: uv sync --extra annotool
compass-annot rm 'annotations/S-0*' --group 'test*'             # shows what would be removed
compass-annot rm 'annotations/S-0*' --group 'test*' --yes
```

## Names and selection

A store is `<slide>.<set>.ann.sqlite` (one file per slide and annotation set) or `<slide>.ann.sqlite` (unnamed set). PATHS are
store files, folders (searched with their subfolders), or slide ids, which may be globs and may have a folder in front;
an id is matched whole, so `S-1` does not select `S-10`. `--set`, `--layer` and `--group` take globs and can be repeated.
Without `--layer` and `--group` a command works on whole stores; a selection that covers every group counts as the whole store.

## Commands

| Command | |
|---|---|
| `ls` | sets with number of stores and size; for one slide, or with `--groups`, layers and groups with object counts |
| `info` | metadata recorded in the stores |
| `rm` | remove; an object that is also in a group that stays is kept, a layer left without groups goes |
| `rename --to NAME` | the groups if `--group` is given, else the layers, else the sets; `--merge` joins groups |
| `copy --to SET` | into a new set (ids and metadata stay), or into an existing one of the same image size and `mpp` |
| `export --out DIR` | GeoJSON for QuPath, or `--format sqlite` for a smaller store |
| `compact` | give unused space in the files back (SQLite `VACUUM`; `AnnotationStore.compact()`) |
| `trash`, `restore RUN`, `purge RUN` | see below |
| `browse` | the terminal browser: mark with space, stage with `d` `r` `c` `e`, apply with `w`, undo a run with `z` |

Every command that changes something only shows what it would do, unless `--yes` is given.

## Trash

What a run removes or replaces moves to `.annot-trash/<run>/` beside the stores, with a `manifest.json`. `restore` undoes the run, or
part of it (`--slide`, `--set`); it refuses for a store that was changed again later. Moving is instant, but the disk space is freed only by
`purge`. A changed store is built beside the old one, checked (object counts per group) and swapped in, so an interrupted run leaves
the old version. It is also compacted: deleting objects alone never makes an SQLite file smaller. Renaming without
`--merge` and `compact` work in place and have no trash entry.

A store that is locked, or has a temporary file `.<name>.tmp*` that changed within the last hour, is being written
and is skipped. An open viewer is no obstacle: it keeps the version it opened.

## GeoJSON coordinates

Stores hold pixels of the imported pyramid. `--coords source` (default) undoes the import transform recorded in the pyramid
(`--image`, `--image-dir`); `--coords qupath --origin X,Y` also subtracts QuPath's origin, which for MRXS is the
scanner's region (OpenSlide's `bounds-x`, `bounds-y`); `--coords pyramid` writes them as stored. Circles become polygons. The
points of a group become one multipoint object, without their names and scalars.

## Using it from a project

Subclass `compass.annotool.Policy` and pass an instance to `compass.annotool.cli.main(argv, policy)` to set where stores are looked for,
which sets are protected (`--include-protected`), which files and records belong to a set (trashed and restored with
it), where the pyramids are, and the viewer command of the browser. `cli` imports the standard library only.
