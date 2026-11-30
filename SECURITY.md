<!-- SPDX-FileCopyrightText: 2026 Jan Owoc -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Security policy

## Reporting a vulnerability

Report a vulnerability privately, through GitHub: on the repository's
**Security and quality** tab, click **Report a vulnerability**, and submit the
form. That opens a private thread with the maintainer. Do not open a public
issue or pull request about it, and do not include the details anywhere public
until a fix has been released.

This is the only channel. There is no security email address.

A useful report says what is affected (a file, an endpoint, the image or the
page), how to reproduce it, and what an attacker gains.

## Supported versions

The latest release and `main`. A fix is made on `main` and ships in the next
release. Whether a fix is also backported to an older release series is the
maintainer's decision, case by case.

## What is in scope

- The local server and its API, including its token check.
- The container image published to `ghcr.io`.
- The page published on GitHub Pages, including the scripts it loads.
- The GitHub Actions workflows and anything else that could let a change reach
  a release, the image or the page without the maintainer's review.
- The code that reads scenario and parameter files.

## What is not a security issue

- A wrong tax or benefit figure. Report it as an ordinary issue; for a tool
  like this one it is a serious bug, and it is handled as one.
- Opening the server to other machines. It speaks plain HTTP, and the README
  says so: the token and every scenario cross the network unencrypted. Open it
  to other devices only on a network you trust.

## What to expect

The maintainer answers as time allows; there is no promised response time.
Once a fix is released, the maintainer publishes an advisory and credits the
reporter, unless they would rather not be named. There is no bug bounty, and no
payment for reports.
