# Security

## Reporting a problem

Please do not open a public issue for a security problem. Report it privately through
[GitHub's private vulnerability reporting](https://github.com/inruth/sensorloom/security/advisories/new).
You should get a reply within a week.

## Supported versions

Fixes go into the next release. Only the latest release is supported.

## What to keep in mind

- Modules run code from this repository and the Python packages `setup.sh` installs, with your
  user's permissions. Review third-party modules (for example in someone else's `local/`) before
  running them.
- Sensorloom Studio's *Open in viewer* and *Open in SuperSplat* serve the files you open this way (in the viewer
  also the mesh or splat of the same run and the file it was converted from) on `127.0.0.1`, under a random
  address, while the app is open. Nothing else is served apart from the viewer page itself, which is built into
  the app and loads nothing from the internet, and other machines cannot reach it. Only files opened in
  SuperSplat can be read by another web page, and only by one that knows their random address. That address is
  not the viewer's, so SuperSplat never learns where the viewer's pages and files are.
