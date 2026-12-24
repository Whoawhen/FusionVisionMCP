# Security policy

## Reporting a vulnerability

Please report it privately: on the repository's **Security** tab, choose **Report a vulnerability**
([direct link](https://github.com/Whoawhen/FusionVisionMCP/security/advisories/new)). Don't open a public issue for it.

Say what an attacker could do, the version or commit, your operating system, and the smallest file or steps that show it.
This is a one-person project, so there is no guaranteed response time.

## Supported versions

Only the latest release and `main` get fixes.

## What the server protects against

- **Opening more than you allowed.** Only files on this computer, unless you added `--allow-urls` or
  `--allow-local-network`.
- **Hostile images and PDFs.** Few image formats, and size limits checked before decoding or rendering.
- **Changed models.** Default models load at fixed commits, and only Moondream2 runs code from its repository.
- **Web pages reaching a shared server.** On this computer's own address, foreign `Host` and `Origin` headers are refused.

A way past any of these is a vulnerability. So is an image or PDF that runs code.

## What it does not protect against

- **Your assistant opening any local image or PDF.** The server runs with your account's rights, and the assistant chooses
  the files. Use your client's permission prompts if that matters to you.
- **Instructions hidden in images.** Text read from an image can say "ignore your instructions and ...". The server returns
  it as text and cannot tell whether your assistant will obey it. Treat images from strangers like web pages from strangers.
- **Other programs on this computer using a shared server.** `--transport streamable-http` has no password. See
  [docs/shared_server.md](docs/shared_server.md#security).
- **Models being wrong.** See the measured figures in [README_DETAILED.md](README_DETAILED.md).
