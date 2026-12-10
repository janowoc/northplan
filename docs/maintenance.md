<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Maintenance: pins and releases

Every version the image and CI install is pinned, so that two builds of one
commit install the same packages on the same base image. GitHub's runner
image, `ubuntu-24.04`, is not pinned, and neither are the system libraries
that `playwright install --with-deps` installs on it. This page lists each
pin and how it moves, and then how a release and a backport are made.

| Pin | Where | Updated by |
| --- | --- | --- |
| Python packages, runtime and dev | `uv.lock`, resolved from `pyproject.toml` | Dependabot (`uv`) |
| Python base image, tag and digest | `Dockerfile`, the `python` `FROM` | Dependabot (`docker`) |
| Python patch version | `.python-version` | by hand, with the base image |
| uv | `Dockerfile`, the `uv` stage | Dependabot (`docker`) |
| uv in CI | `setup-uv` `version` in the test and image jobs of `docker-image.yml` | by hand, with the `uv` stage |
| GitHub Actions | every workflow's `uses:` commits | Dependabot (`github-actions`) |
| setuptools, the build backend | `[tool.uv] build-constraint-dependencies` in `pyproject.toml` | by hand, with `uv.lock` |
| ruff | `pyproject.toml` and `uv.lock` | by hand, in a commit of its own that reformats the tree |
| Pyodide | `PYODIDE_VERSION` in `browser/worker.js`, and `tests/browser/package.json` with `package-lock.json` | by hand, all three together; `tests/browser/test_browser_page.py` fails when they differ. Dependabot makes no scheduled npm updates, but a security update may move `pyodide`, and `PYODIDE_VERSION` is then moved in that update's pull request |
| Node in CI | `setup-node` `node-version` in `docker-image.yml` | by hand |
| Playwright and its Chromium | `playwright` in `uv.lock`; the Chromium build is the one that Playwright release names | Dependabot (`uv`). CI installs the matching Chromium on every run; a checkout runs `playwright install --only-shell chromium` again after an update |
| Alpine.js and Plotly | the Alpine.js and Plotly `<script>` tags in `browser/index.html` and in `api/web/index.html`, `SCRIPT_URLS` in `tests/browser/test_browser_page.py`, `SCRIPTS` in `tests/api/test_api_page.py`, and `tests/browser/package.json` with `package-lock.json` | by hand, all together; `tests/api/test_api_page.py` fails when its `SCRIPTS` and `api/web/index.html` differ, and `tests/browser/test_browser_page.py` when any of the others differ. Dependabot makes no scheduled npm updates, but a security update may move `alpinejs` or `plotly.js-dist-min`, and that package's other pins in this row are then moved in that update's pull request |
| QEMU (binfmt), buildx, BuildKit | the image job's `with:` inputs | by hand, below |

`tests/test_pins.py` fails when a pin updated by hand has not followed the one
it goes with, and when a `FROM` or an action is not pinned to a digest or a
commit.

## Dependabot

`.github/dependabot.yml` opens at most one pull request per ecosystem a month,
grouping every update in it, and proposes a release only once it is seven days
old, when the registry gives the release's date. For `uv` it changes only
`uv.lock`; the lower bounds in `pyproject.toml` stay as they are, and ruff is
left alone. For `docker` it stays on Python 3.12: moving to a new minor version
is an issue of its own. Dependabot security updates, a repository setting, open
pull requests outside the monthly schedule and the seven-day wait. They cover
npm too, which has no entry in `.github/dependabot.yml` and so no scheduled
updates: a security update may change `tests/browser/package-lock.json`, and
`package.json` too when it moves one of the three packages that file lists,
`pyodide`, `alpinejs` and `plotly.js-dist-min`. That package's other pins in
the table above are then moved by hand in the same pull request. The lock's
other packages, `ws`, `@types/emscripten`, `@vue/reactivity` and `@vue/shared`,
are there only as direct or indirect dependencies of `pyodide` and `alpinejs`.
An update to one of them in the lock does not change what `browser/index.html`
or `api/web/index.html` loads: the first loads Pyodide, through its worker,
from jsDelivr's `pyodide/v…/full/`, and both load Alpine as its `cdn.min.js`,
which has the two `@vue` packages built in and imports nothing.

The verifier agent reviews every Dependabot pull request before it is merged.
When the pull request's CI fails at `tests/test_pins.py`, the failure names the
pin to bring along: `.python-version` after a base-image patch, the `setup-uv`
versions after a uv bump, the build constraint after a setuptools bump. That
change is committed to the pull request's branch. A new Python patch can be
newer than the pinned uv knows how to download; CI then fails at `uv sync`, not
at `tests/test_pins.py`, and the `uv` stage and the `setup-uv` versions move in
the same pull request.

Dependabot may fail to update setuptools, in a security update or a scheduled
one: the security update for GHSA-xmj3-9gf7-h52w failed in its job with `No
files have changed!`, for a reason not known, and opened no pull request. The
update is then made by hand, moving the build constraint and the lock
together: set `build-constraint-dependencies` in `pyproject.toml` to
`["setuptools==<version>"]`, and run
`uv lock --upgrade-package setuptools==<version>` with the same version. The
build constraint does not steer the lock:
`uv lock --upgrade-package setuptools` alone takes the newest release, a plain
`uv lock` keeps the old one, and `tests/test_pins.py` fails whenever the build
constraint and the lock differ.

ghcr.io, where the uv image lives, gives Dependabot no release date, so the
seven-day wait does not hold for the `uv` stage: Dependabot proposes a uv
release however recent it is, and says at the top of the pull request that the
cooldown could not be applied. Whenever a pull request says so, the review
reads each release's date from the release notes in the pull request, and the
pull request is merged only once every release in it is seven days old.

## By hand

### QEMU, buildx and BuildKit

Checked on the first of each month. For each, take the newest release that is
at least seven days old:

- QEMU: a `qemu-v…` tag of `docker.io/tonistiigi/binfmt`.
- buildx: a release of `docker/buildx`, set as the `version` input.
- BuildKit: a release of `moby/buildkit`, the image in `driver-opts`.

Look up an image's digest with
`docker buildx imagetools inspect <image>:<tag> --format '{{json .Manifest.Digest}}'`
and write it after the tag. The pull request's CI builds both architectures
with the new pins.

### A new lock

`uv lock` resolves the newest versions. To keep the seven-day wait when
resolving from scratch, lock with a cut-off and then once without; the second
run keeps every version and leaves no cut-off in the file:

    uv lock --exclude-newer <the date seven days ago>T00:00:00Z
    uv lock

## Releasing

The version is written once, as `version` in `pyproject.toml`. A release is
a commit and a tag on it, pushed together:

1. Set that version, run `uv lock`, and commit `pyproject.toml` and `uv.lock`
   on main as `chore(release): X.Y.Z`. The lock changes only northplan's own
   entry.
2. With no run of main or of a `v*` tag in progress or queued, tag that commit
   with an annotated tag, and push the commit and the tag in one atomic push.
   Until both runs that the push starts have finished, push nothing else to
   main or as a `v*` tag, and re-run no run:

       git tag -a vX.Y.Z -m "northplan X.Y.Z"
       git for-each-ref --points-at HEAD --format='%(objecttype) %(refname:strip=2)' refs/tags
       git push --atomic origin main vX.Y.Z

   The second command must print one line, `tag vX.Y.Z`, with X.Y.Z the
   version in `pyproject.toml`: an annotated tag of that name on this commit.
   If it prints anything else, or nothing, do not push. If it lists the tag of
   an earlier release, this commit is not the release commit: go back to step
   1 (step 3 of a backport). Otherwise delete each tag it lists, and any
   `vX.Y.Z` left on another commit, with `git tag -d`, then tag again and
   repeat the check. The push must name that tag.

   These list the commit's runs, which can take a few seconds to appear, and
   follow each by its id; `--commit` needs the full SHA:

       gh run list --workflow docker-image.yml --commit "$(git rev-parse HEAD)"
       gh run watch --exit-status <run-id>

   The push starts a run of main and a run of the tag, both of that commit.
   Once a run's tests pass, its pages-build job builds the root from the new
   tag and `main/` from the commit, and its pages-deploy job deploys that
   build. Both runs build the same trees, so the page serves the release
   whichever run deploys first. Push the tag with the commit, not after main's
   run: that run would deploy the commit with the root built from the previous
   release, and a later deploy of the same commit can pass and leave the page
   as it was, as the tag's run of v0.3.0 did.

   A run's pages-build job builds the root from the tags that exist when it
   checks out. Each of the two runs starts its pages-build job only after its
   own tests of the commit have passed; another run in progress could serve the
   new tag at the root before any run had tested it.

   The test job refuses a tag that is not `v` followed by the version in
   `pyproject.toml`. The tag's run publishes the image as `X.Y.Z`, and as
   `X.Y` and `latest` by the rule below. The `github-pages` environment allows
   deployments from `v*` tags as well as from main.
3. Once both runs have passed, check that the image and the page both report
   the new version; if either run failed, see the paragraphs after these
   steps. The status block of https://janowoc.github.io/northplan/ reads
   `northplan X.Y.Z`, and this prints `X.Y.Z`:

       docker run --rm --pull always ghcr.io/janowoc/northplan:latest python -c "import importlib.metadata as m; print(m.version('northplan'))"

   Pages serves the page's files with `cache-control: max-age=600`, so a check
   can see the previous files for up to ten minutes after a deploy. If the
   status block still reads the previous version ten minutes after both runs
   have passed, push a commit to main, an empty one if nothing else is ready.
   Its run deploys a commit that no run has deployed, with the root built from
   the highest annotated `vN.N.N` tag:

       git commit --allow-empty -m "ci(pages): redeploy so the root serves vX.Y.Z"
       git push origin main

4. Create the release page on GitHub from the tag.

The page's root and the image's `latest` both follow the highest annotated
`vN.N.N` tag, its three numbers compared as integers, so v0.10.0 is higher
than v0.9.1. The image's `X.Y` follows the highest annotated tag of the form
`vX.Y.N`. `browser/site.py` holds the rule: the pages-build job builds the root
from that tag, and a tag's image job asks it whether the tag gets `X.Y` and
`latest`. `main/` serves the head of main. The rule ignores a lightweight tag
and every other `v*` name; the image publishes a lightweight `vN.N.N` tag as
`X.Y.Z` only, so tags must be annotated, as step 2 shows. The pages-build job
fails, and does not fall back to another tag, when the highest tag's
`pyproject.toml` version is not the tag's, or when its tree has no
`browser/build.py`; nothing is then deployed.

If a tag's test job fails, wait until every run its push started has finished:
a release push starts a run of main as well, and a backport's starts only the
tag's run. Then delete the tag when its tag check failed, or when its tests
failed and no run of main passed them on the tagged commit, as when the commit
is broken or the tag is a backport's: nothing was then published or deployed
from it. Delete it before anything else is pushed to main or as a
`v*` tag, and before any run is re-run: if it is the highest annotated
`vN.N.N` tag, the next run's pages-build would otherwise build the root from
it, or fail on it. Delete it with:

    git push origin --delete refs/tags/vX.Y.Z
    git tag -d vX.Y.Z

Do not re-run the deleted tag's run. To release, make a new commit: the fix if
the tagged commit was broken, a commit that sets the version as in step 1 if
its version was wrong, and otherwise an empty one (`git commit --allow-empty`).
A new commit is needed because main's run may already have deployed the tagged
commit, and a second deploy of it can leave the page as it was. Tag it and push
the two as in step 2. It must reach main only in that push, for the reason step
2 gives, so a fix is committed on a local main rather than merged through a
pull request. For a backport, tag again as in its step 4; if its commit was
broken or its version wrong, tag the fix or a commit that sets the version,
committed and pushed to the branch as in its step 3.

If the tag check passed but the tests failed, and a run of main passed them on
the same commit, do not delete the tag: that run may already have deployed the
root from it. Re-run the tag run's failed jobs, under the rule below.

If a tag's test job passed and the image, pages-build or pages-deploy job
failed, do not delete the tag: another job may already have published or
deployed from it. Re-run the failed jobs, under the rule below:

    gh run rerun <run-id> --failed

A re-run that reaches pages-deploy, whether of pages-deploy alone, of
pages-build too, or of every job, deploys that run's build over the page,
except that a deploy of a commit that a run has already deployed can pass and
leave the page as it was: the tag's run of v0.3.0 did so for the commit that
main's run had deployed. A re-run keeps its run's commit, so a re-run of the
run that deployed the commit the page now serves is expected to leave the page
as it is. A re-run of pages-deploy alone does not rebuild: it deploys the
build that the run's pages-build uploaded, with the root chosen from the tags
that existed when pages-build checked out. A re-run of a main run's image job
publishes that run's commit as the `main` image. So re-run only the latest run
of main or of a `v*` tag, and only while no other run of main or of a `v*` tag
is in progress or queued. The two runs that one release push starts (step 2)
build the same trees, and either counts as the latest until another run of
main or of a `v*` tag starts. A failure in an older run is left to the next
push to main: once that push's run passes, it has deployed the page and
published the `main` image. If an older run of main published no image, its
commit gets no `sha-<short>` image. `gh run list --workflow docker-image.yml`
lists the runs, and `gh run view <run-id>` shows which of a run's jobs passed.

The one exception is an older tag run, of a version after 0.2.0, whose image
job failed: no later run publishes its `X.Y.Z`. While no other run of main or
of a `v*` tag is in progress or queued, re-run that job alone, which deploys
nothing, with the job's id from the first command:

    gh run view <run-id> --json jobs --jq '.jobs[] | {name, databaseId}'
    gh run rerun --job <job-id>

The build is kept for seven days after it is uploaded, and a re-run of
pages-deploy alone needs it. Once it has expired, leave the failed deploy: the
next run of main that passes deploys the page.

A re-run that runs pages-build again after an earlier attempt's upload finished
uploads another `github-pages` artifact, and pages-deploy then fails because it
finds more than one. That includes a re-run of every job, and a re-run of
failed jobs when pages-build failed after its upload. Before such a re-run,
delete the run's `github-pages` artifacts. If pages-deploy has already failed
that way, delete every one but the newest and re-run the failed jobs. The first
command lists them, oldest first:

    gh api repos/janowoc/northplan/actions/runs/<run-id>/artifacts --jq '.artifacts | sort_by(.created_at)[] | select(.name == "github-pages") | [.id, .created_at] | @tsv'
    gh api -X DELETE repos/janowoc/northplan/actions/artifacts/<artifact-id>

The image job decides `X.Y` and `latest` from the tags that exist when it
checks out, and pushes them when its build ends. Two tag runs that overlap can
therefore leave the image's `X.Y` or `latest` on the lower tag: for example,
when a lower tag's image job checks out before a higher tag exists and pushes
after the higher tag's run. Create and push one tag at a time, each after the
previous tag's run has finished, and check after each release (step 3, or
step 5 of a backport).

v0.1.0 and v0.2.0 predate this rule. Their own workflow, which a run of either
uses, publishes the tag as `X.Y` and `latest` whatever other tags exist. Once a
newer version is released, re-run no run of either, and backport no fix onto
either: release such a fix from main as the next version. Re-run no run of main
from before this rule at all: one that deploys the page chooses its root by an
older rule.

### A backport

A fix for an older series, such as v0.3.1 after v0.4.0, is released from a
branch named `release/X.Y`, so that main's version stays where it is. Pushing
the branch runs no workflow: its tree's workflows run for pushes only to main
and to `v*` tags.

1. The fix lands on main first, the usual way. Only when the code it fixes no
   longer exists on main is it written on the branch alone.
2. If `release/X.Y` does not exist yet, create it from the highest `vX.Y.N`
   tag and push it; otherwise switch to it and pull it:

       git switch -c release/X.Y vX.Y.N
       git push -u origin release/X.Y

3. On the branch, cherry-pick the fix with `git cherry-pick -x <commit>`. Then
   set the version, run `uv lock`, commit as in step 1 of Releasing above but
   on the branch, and push the branch. Main is not touched.
4. With no run of main or of a `v*` tag in progress or queued, tag that commit
   with an annotated tag and push the tag alone: no run of main deploys a
   backport's commit, so its tag's run is the first to deploy it. Until that
   run has finished, push nothing else to main or as a `v*` tag, and re-run no
   run:

       git tag -a vX.Y.Z -m "northplan X.Y.Z"
       git for-each-ref --points-at HEAD --format='%(objecttype) %(refname:strip=2)' refs/tags
       git push origin vX.Y.Z

   The second command must print one line, `tag vX.Y.Z`, as in step 2 of
   Releasing.

   Its run tests the branch's tree, publishes the image as `X.Y.Z` and `X.Y`
   but not `latest`, and deploys the page with the root unchanged.
5. Check that the image's `latest` and the page's root still report the newer
   version, and that the image's `X.Y` reports the backport. The status block
   of https://janowoc.github.io/northplan/ still reads the newer version, and
   this prints the newer version, then `X.Y.Z`:

       for tag in latest X.Y; do docker run --rm --pull always "ghcr.io/janowoc/northplan:$tag" python -c "import importlib.metadata as m; print(m.version('northplan'))"; done

6. Create the release page without marking it the latest release:

       gh release create vX.Y.Z --verify-tag --latest=false
