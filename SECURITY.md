# Security policy

## Reporting a vulnerability

Please report security problems **privately**, by e-mail to **dev@mindtech.tokyo**.
Do not open a public issue for a vulnerability, and do not include working exploit details in a
public pull request.

It helps to include:

- what is affected (the package and its version from `orchelio version`, or the URL of the service),
- what an attacker could do, and what they need for it (network access, a key, a local account, …),
- the steps to reproduce it, as small as you can make them,
- whether the problem is already public anywhere.

What you can expect:

- an acknowledgement that we received your report,
- an assessment and, when we confirm the problem, a plan for the fix,
- credit in the release notes when the fix ships, unless you prefer not to be named.

Please give us reasonable time to release a fix before you publish the details.

## Scope

This policy covers:

- the packages in this repository (`orchelio`, `orchelio-core`, `orchelio-daemon`) and the Docker
  image built from it,
- the cloud service the daemon talks to (`api.orchelio.com`) and the website (`orchelio.com`).

Reports about the services are welcome at the same address. When you test a service, use only your
own account and your own keys, do not access other people's data, and do not run tests that degrade
the service for others (volume or denial-of-service tests).

## Supported versions

Security fixes are released for the latest published version. Please update before reporting, when
you can.

## Things worth knowing

- By default the daemon listens on loopback (`127.0.0.1`) only and asks for no key. When it is
  configured to listen on another address, it refuses to start without a Daemon API Key, and every
  request except `/healthz` must carry that key.
- The text of your requests never leaves your machine through the daemon's own traffic: Orchelio
  Cloud receives only what it needs to choose an LLM, such as the prompt's type and format and your
  User Priority, not the prompt. Requests the daemon
  routes to a commercial provider go to that provider, with your own key.
- Provider keys saved with `orchelio providers set` are stored in a file only its owner can read.
