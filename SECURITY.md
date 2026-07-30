# Security policy

## Supported deployment

This project is intended for a single trusted user on `127.0.0.1`. The launch
scripts and both server entry points reject non-loopback listener and Fish-worker
endpoints. Use an authenticated SSH tunnel if remote browser access is
necessary.

Reference audio may contain sensitive biometric or personal data. Keep it
local, use only voices you have permission to use, and remove it with the
uninstall tool when appropriate.

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability. Contact the
repository owner privately through GitHub security advisories with a concise
reproduction and impact description. Do not include private audio, tokens, or
model files in a report.
