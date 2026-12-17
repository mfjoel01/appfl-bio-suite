# Documentation

Organized by **audience first, experiment second**. Every document has exactly one
audience, and the audience is a directory boundary rather than a convention — which is
what makes "did I accidentally send a partner my internal notes" structurally impossible
rather than a judgment call.

---

## I am setting up a federation

**Experimental alternative:** [Single-user service-account trial](coordinator/service-account-trial.md)
and [design evaluation](coordinator/endpoint-sharing-evaluation.md). This opt-in prototype
avoids a privileged endpoint manager, but remains pending cross-machine and scheduler
validation. The guides below describe the established onboarding flow.

**In development:** [Browser federation](coordinator/browserfl/README.md) runs APPFL on a
hosted platform where sites train in the browser. The merge job, wire schema and JavaScript
SDK run end to end on one machine; nothing has run on a real platform yet.

For portable per-partner ZIPs and guided setup, see
[coordinator/onboarding.md](coordinator/onboarding.md). This flow currently supports MEP;
the single-user trial above remains separate.

Read in this order:

1. **[coordinator/new-federation.md](coordinator/new-federation.md)** — start here. Install
   to running experiment, assuming no prior contact with anyone who built this.
2. [coordinator/architecture.md](coordinator/architecture.md) — how the pieces fit and why
   it is built this way.
3. [coordinator/reference-deployment.md](coordinator/reference-deployment.md) — a complete
   working deployment, as an example. Not a requirement.
4. [coordinator/troubleshooting.md](coordinator/troubleshooting.md) — symptom-indexed,
   with mechanisms. Skim it once before you need it.
5. [coordinator/network-map.md](coordinator/network-map.md) — the page everyone in the
   federation can open: every site on a map, what they hold, and live runs on top of it.
   Built on [hivewatch](https://github.com/APPFL/hivewatch).
   [coordinator/live-map-aws.md](coordinator/live-map-aws.md) hosts it on AWS with live
   endpoint status, from one command.
6. [coordinator/ga4gh.md](coordinator/ga4gh.md) — the four GA4GH standards the
   fine-mapping experiment is assembled out of: who may use a site's data (DUO), which
   bytes it computed over (DRS), which tool version computed them (TRS), and how to
   dispatch that tool to a site that speaks TES.
7. [coordinator/releasing.md](coordinator/releasing.md) — upgrading pins without breaking
   the federation.
8. [coordinator/updating-sites.md](coordinator/updating-sites.md) — how new experiments
   and releases reach sites that are already set up, and the check `run` makes first.
9. [coordinator/synthetic-sites.md](coordinator/synthetic-sites.md) — sites that generate
   their own data from the federation's seed, so a new endpoint can run an experiment
   with nothing handed to it, and sites differ by as much as you choose.

## I am a partner site

For the guided ZIP workflow, start with [partner/onboarding.md](partner/onboarding.md)
and `appfl-bio-suite join partner.zip`. You may prepare your local YAML before joining.

You should have received a **generated bundle** containing setup and experiment documents
with coordinator values already filled in. Use those, not the templates here — the templates contain
unrendered placeholders.

If you did not receive a bundle, ask the coordinator for your onboarding ZIP
(`appfl-bio-suite experiment package <experiment> --site <you>`).

The sources live in [partner/](partner/): `onboarding.md` is the guided `join` setup;
`endpoint-setup.md` is the manual endpoint setup (Part 1), identical for every
experiment; `experiments/` holds what differs for yours.

## I want to understand or reproduce an experiment

For the completed fine-mapping extension, see the
[MultiSuSiE pipeline](experiments/fine-mapping/MULTISUSIE.md),
[matched-filter comparison results](experiments/fine-mapping/MATCHED_RESULTS.md), and
[artifact/archive guide](experiments/fine-mapping/MULTISUSIE_ARTIFACTS.md), and
[comparison figures](experiments/fine-mapping/COMPARISON_FIGURES.md).


Each experiment has the same four documents, always:

| | |
| --- | --- |
| `experiments/<name>/ABOUT.md` | What it is, how it is designed, and the record of runs |
| `experiments/<name>/DATA.md` | How the data comes into existence |
| `experiments/<name>/RUNBOOK.md` | How to run it, and what a healthy run looks like |
| `partner/experiments/<name>.md` | What a partner does (Part 2 of their setup) |

- [experiments/flamby-heart-disease/](experiments/flamby-heart-disease/)
- [experiments/gwas/](experiments/gwas/)
- [experiments/fine-mapping/](experiments/fine-mapping/) — federated cross-ancestry
  fine-mapping. Also carries [reference/](experiments/fine-mapping/reference/), the
  derivation and design notes it was ported with.
- [experiments/methylation/](experiments/methylation/) — **work in
  progress**: methylation subtype classification, simulated on one machine for now. Its
  partner document says so, and `partner-bundle` refuses it.

Uniform on purpose: no experiment gets a special extra document, and none is omitted. A
missing one is a test failure.

---

## Why one experiment's documentation lives in two trees

`docs/partner/` is a **closed set**. The bundle generator copies from that tree and
nowhere else — enforced in code, with a test — so nothing outside it can reach a partner.

The cost is that an experiment's documentation is split between `docs/partner/experiments/`
and `docs/experiments/`. That is the right trade: the failure it prevents is a
coordinator's internal notes, another partner's name, or the fact that a dataset is
simulated reaching someone who should not receive it. The inconvenience it creates is
following a cross-link.

A concrete example of why the boundary matters: a GWAS partner's own setup guide never
mentions that their data was simulated. That belongs in `experiments/gwas/DATA.md`, which
is coordinator- and reviewer-facing and is never bundled.
