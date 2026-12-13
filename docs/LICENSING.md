# Choosing a licence for the dataset

The licence is about what *other people may do with your images and labels*. It does not make
publishing safe: the blur step and `docs/POPIA.md` do that. Not legal advice.

| Licence | Others may | Trade-offs |
|---|---|---|
| **CC BY 4.0** (recommended default) | Use, share, adapt, even commercially, if they credit you | Most reusable and the usual choice for research data. You cannot stop commercial use |
| CC BY-SA 4.0 | Same, but derivatives must use the same licence | Keeps derivatives open; some companies avoid it, so fewer people use the data |
| CC BY-NC 4.0 | Non-commercial use only, with credit | Keeps companies from selling it unasked, but "non-commercial" is vague, many tools/benchmarks cannot include it, and it still cannot be enforced against leaks |
| CC0 1.0 | Anything, no credit | Maximum reuse, no attribution at all; you lose the credit that helps a portfolio |

**Recommendation: CC BY 4.0.** You want people to use and cite the dataset (that is the portfolio value),
the personal information is already removed, and credit comes with it. Pick CC BY-NC 4.0 only if
you have a concrete reason to keep commercial use under your control.

Things to know whichever you pick:
- Creative Commons licences cannot be revoked once given for copies others already hold. That is why the blur
  gate is *before* publishing, and why the card describes a takedown process for future revisions.
- Models you train on it with Ultralytics code are a separate matter (AGPL-3.0, see README).
- Pass your choice to `build_release.py --license cc-by-4.0|cc-by-sa-4.0|cc-by-nc-4.0|cc0-1.0`.
