# Featured examples for the write-up

Views of the replay site worth showing. Every number here traces to the file named under it;
links are relative to the site's root (`web/`, served by `npm run preview` or the deployed site).

## C plans for a world it cannot see coming (pipe failure 1001, decision on day 35)

Link: `#timeline/pipe_failure-1001-C/35/41/unmet` (Timeline explorer, essential demand unmet,
values read on day 41)

Caption: On day 35, search (C) simulated 32 plans over 80 futures on its own model of the
world. For each of the six plans shown, the median future has no unmet essential demand and
the p90 stays at or below 0.83 ML a day. The hidden pipe failure hits on day 38; from day 41
the actual history has essential shortfalls of up to 7.32 ML a day (36.49 ML from day 35 to the
end).

Source: `results/replay/grid-v04/episodes/pipe_failure-1001-C.json` (decision `day: 35`:
32 candidates, 80 samples, maximum unmet essential demand in any single future 4.15 ML;
`hidden_truth.failure.day: 38`; `actual.days[35:]`), as exported from run `grid-v04`
(commit 93136473) by the exporter at commit 937c2f4. The 0.83 ML is the largest p90 among the
six plans shown, from the site's slim file for the same episode.

Caveat for the caption: "no unmet demand" holds for the median futures, not every future; the
worst single future of those plans reaches 4.15 ML on one day.
