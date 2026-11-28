# History rewrite, 2026-11-28

## Why

Commits f9c8f7a and 6abcea8 added `docs/annotation/faces_01..05.jpg`, later moved to
`phase1_baseline/annotation_sheets/`. These are contact sheets of 60 real UTA-RLDD participants'
faces. Redistributing them breaches the dataset's terms. Both paths were removed from all history
with `git filter-repo --invert-paths`, and every branch was force-pushed. Every commit from f9c8f7a
onward got a new hash. Author and committer dates are unchanged. The sheets are kept off-repo for
the annotation re-check. See the CLAUDE.md invariant on real-participant data.

## Pre-registration provenance

Recorded **before** the rewrite, from the original commits. The rewrite touched only the two image
directories, so it does not change the git blob ids or the SHA-256 of the files below. Anyone can check
the chain: `git rev-parse <new-hash>:<file>` must print the blob id listed here, and the new commit
must keep the author date listed here. `added_sha256` is the SHA-256 of the lines the commit added to
PROJECT_TRACKER.md (from `git show --unified=0`, `+` lines without the marker, joined with `\n`).

### Subgroup collapse rules for the Phase 1.3 audit

- old commit: `843f080210ede6476248b434c05e006cfd677652`
- new commit: `bc99de6b1065a33c365beebf17855d378247bfca`  (verified after rewrite: author date, added_sha256 and blob ids all match)
- author date: 2026-11-28T13:32:08+00:00  (committer date 2026-11-28T13:32:08+00:00)
- subject: Fix subgroup collapse rules before running the Phase 1.3 audit
- added_sha256 (tracker lines added): `d9dfcd3b025a3f5e3bd09c90a8f25d1213cade2f5a3bb1f4eea9fd5593c7105e`
- `PROJECT_TRACKER.md` blob `3465a10989030e63e2b7f7c90cd0e039c5cba138`, sha256 `6423496f336ff812244263a6bc86c0befe634019bfb4d435192d37b540fd2683`
- `phase1_baseline/src/audit.py` blob `915939f81fbb560b6d0f2dcf6e025a77d6900ac8`, sha256 `46fe132d3e9123292df3c2cf48db656693c050bf9671cb820b2d17bfa5f2aa49`

### Phase 4 primary endpoint and skin-tone sensitivity check

- old commit: `e013f8cc0932b3b35815ba61636328fd95cecb99`
- new commit: `8dbe8fcf4087638be655f018086300ae8e2f36c5`  (verified after rewrite: author date, added_sha256 and blob ids all match)
- author date: 2026-11-28T13:41:02+00:00  (committer date 2026-11-28T13:41:02+00:00)
- subject: Tracker: fix Phase 4 primary endpoint and skin-tone sensitivity check before running
- added_sha256 (tracker lines added): `623642001f03616ac32fc8fa749e2c87e5615aeb980c58d96d8498a4436478bf`
- `PROJECT_TRACKER.md` blob `89ade7069f0405ed54f055096e474b502d378beb`, sha256 `993ac44a5864219db784c6db494e1f2f828357197fd1ca3d1ad8570ade12e519`

### Gate 4 criteria

- old commit: `9cde00ed47a31709c719ac4dc0394eeef8384bb2`
- new commit: `56e6f9ecbc274d33efbc3ffe3454a5c28e75055e`  (verified after rewrite: author date, added_sha256 and blob ids all match)
- author date: 2026-11-28T16:09:44+00:00  (committer date 2026-11-28T16:09:44+00:00)
- subject: Pre-register Gate 4 criteria before any correlation; Phase 2 pilot code
- added_sha256 (tracker lines added): `5b2c622922bdae2808a25ef0553ed5a5e8d720111ee8ff80cc63f04ba50b5973`
- `PROJECT_TRACKER.md` blob `95e96c2f2283efbb06310f0f316c619115fdad9b`, sha256 `41705b24427fb3cae06477f62c1d2f324242c3cd6b0262e18fed552828cafd29`

### Eye-retargeting test criteria (C1, C2)

- old commit: `2eff5aed0d76290a2229bf3f8688fa66cb2c9108`
- new commit: `e269b2114494a37b14777bb8d43fbabc087b5af7`  (verified after rewrite: author date, added_sha256 and blob ids all match)
- author date: 2026-11-28T19:55:12+00:00  (committer date 2026-11-28T19:55:12+00:00)
- subject: Pre-register eye-retargeting test (syn01 x 8 clips) before generating
- added_sha256 (tracker lines added): `ab139810b6685d88cc62300aea614e0ea8a4d0cf74a7e1e9648a53f35ba7a8e0`
- `PROJECT_TRACKER.md` blob `bf7bc57f5443fce8c45c10161b0ee9e42223efdc`, sha256 `f60dde8977bcd8a76e922e886524e41a457c36523ab24a27b7f676f773e2972d`

### Conditional two-pass test (C3)

- old commit: `f077a57f7cce261185134bce31d35053b3d833c3`
- new commit: `544f3196da1a7e8189b6d55c5314aefb9e13a72c`  (verified after rewrite: author date, added_sha256 and blob ids all match)
- author date: 2026-11-28T20:15:36+00:00  (committer date 2026-11-28T20:15:36+00:00)
- subject: Conditional pre-registration of the two-pass retargeting test
- added_sha256 (tracker lines added): `cd7705cd2c73ac7d477cbd83afbfc44943460d267fa0cd401068e4921abf9ab0`
- `PROJECT_TRACKER.md` blob `8b845d9ebf79c64e6c12368b9a498cf094c4ae65`, sha256 `8a6771e44f532144de9589c451ae1aab333cad5996be7b8a80d7c9c4f3f4e2a8`

### Final Phase 2 attempt, Stages A-D (incl. Stage A bars)

- old commit: `8bd22c1fa504cdc9f713faea70bd69c823a93bc3`
- new commit: `dbd9e0a5b01c8dbc1d998207d6efceb46b5ab6bc`  (verified after rewrite: author date, added_sha256 and blob ids all match)
- author date: 2026-11-28T20:40:57+00:00  (committer date 2026-11-28T20:40:57+00:00)
- subject: Pre-register the final Phase 2 attempt: calibrated eye targets (stages A-D)
- added_sha256 (tracker lines added): `23ecfde34e4d2a002900ad9381be73842eb41c4890a49f22346eb3fcf1877258`
- `PROJECT_TRACKER.md` blob `bc52c8e60c88df265b96272b6caabd42f25a2354`, sha256 `f56cff292cade5d13b777951d8798ea1ef1fe72188a47877fac63fdde8ad5b37`

## Old to new commit map (all branches)

The two commits that only added or moved the contact sheets (f9c8f7a, 6abcea8) became empty
and were dropped. Even the commits from before the sheets have new hashes, because the root
commit ab38353 ("Add files via upload", made in GitHub's web UI) carried GitHub's GPG signature.
filter-repo strips signatures, so that commit's hash changed. Its tree, 28d654e, is byte-identical,
and every descendant changed with it.

| old | new |
|---|---|
| f9c8f7a | (dropped: sheets only) |
| 6abcea8 | (dropped: sheets only) |
| ab38353 | 957918d |
| f05ddf8 | da95ec5 |
| 2a733ab | 7dfe789 |
| 6c819cc | fe037bb |
| cdff637 | 4773175 |
| e8da518 | 777c340 |
| 278c942 | 4798e39 |
| eaabae0 | 4cf3e58 |
| 4783738 | 28131db |
| 843f080 | bc99de6 |
| 423f4b5 | 88a09cf |
| e013f8c | 8dbe8fc |
| f3b23b5 | cd02ec6 |
| 9cde00e | 56e6f9e |
| f89075a | 395cf70 |
| 2eff5ae | e269b21 |
| f077a57 | 544f319 |
| 271f1f8 | c0348e3 |
| 8bd22c1 | dbd9e0a |
| dbb5c70 | f8c586e |
| 62f0037 | 3526040 |

## How to check

    git rev-parse <new>:PROJECT_TRACKER.md            # equals the blob id listed above
    git show -s --format=%aI <new>                    # equals the author date listed above
    git log --format='%h %aI %s' <new>..<results>     # each result commit comes after its pre-registration

Caveat: commit dates are author-asserted, in the rewritten history as in the original. The independent
timestamps are GitHub's push events for the original hashes, which GitHub may still hold.
